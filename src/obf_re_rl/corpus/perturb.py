"""Anti-memorization semantic perturbation of sliced C ground truth.

LLMs have seen the upstream GitHub sources. To stop a Blue/Red model from simply
regurgitating memorised code, each sampled task is *semantically perturbed*:
magic constants, multipliers, bit-shift amounts, comparison thresholds, character
literals and (optionally) binary operators are randomly changed, producing a
different-but-valid ground-truth function that is compiled into ``liborig.so``.
Upstream code therefore FAILS the differential test against the perturbed truth.

The engine is a composable pipeline of :class:`PerturbPass` plugins registered in
``PERTURBER_REGISTRY`` (``constant``, ``multiplier``, ``bitshift``, ``threshold``,
``charconst``, ``operator``). New passes drop in via ``@PERTURBER_REGISTRY.register``.
Candidate perturbations are validated (compile, sanitizers, behavioural divergence)
by a caller-supplied callback, retrying with a fresh RNG stream on rejection.
"""

from __future__ import annotations

import bisect
import hashlib
import random
import re
from abc import ABC, abstractmethod
from collections.abc import Callable, Collection
from dataclasses import dataclass, field

from ..protocol import PerturbationEdit, PerturbationSpec
from ..registry import PERTURBER_REGISTRY
from .slicer import KEEP_OFF, KEEP_ON, strip_comments

PROFILE_EDITS = {"none": 0, "light": 2, "medium": 4, "heavy": 6}
DEFAULT_PASSES = ["constant", "multiplier", "bitshift", "threshold", "charconst"]

_TOK = re.compile(
    r"""
    (?P<char>'(?:\\.[0-7a-fA-FxX]*|[^'\\])')
  | (?P<str>"(?:\\.|[^"\\])*")
  | (?P<flt>(?:0[xX](?:[0-9a-fA-F]+\.[0-9a-fA-F]*|\.[0-9a-fA-F]+|[0-9a-fA-F]+)[pP][+-]?\d+|(?:\d+\.\d*|\.\d+)(?:[eE][+-]?\d+)?|\d+[eE][+-]?\d+)[fFlL]?(?![\w.]))
  | (?P<hex>0[xX][0-9a-fA-F]+(?:[uU]?[lL]{0,2}|[lL]{1,2}[uU]?))
  | (?P<num>\d+(?:[uU]?[lL]{0,2}|[lL]{1,2}[uU]?)(?![\w.]))
  | (?P<id>[A-Za-z_]\w*)
  | (?P<op><<=|>>=|\+\+|--|->|<<|>>|<=|>=|==|!=|&&|\|\||[-+*/%&|^]=|[^\s\w])
    """,
    re.X,
)

_LINE_CONT_AFTER_RE = re.compile(r"[ \t\f\v]*\r?\n")
_C_TYPE_KEYWORDS = frozenset({
    "void",
    "char",
    "short",
    "int",
    "long",
    "float",
    "double",
    "signed",
    "unsigned",
    "bool",
    "_Bool",
    "const",
    "volatile",
    "restrict",
    "struct",
    "union",
    "enum",
    "size_t",
    "ssize_t",
    "ptrdiff_t",
    "intptr_t",
    "uintptr_t",
    "intmax_t",
    "uintmax_t",
    "wchar_t",
    "off_t",
    "int8_t",
    "uint8_t",
    "int16_t",
    "uint16_t",
    "int32_t",
    "uint32_t",
    "int64_t",
    "uint64_t",
})
_UNARY_PREV_KEYWORDS = frozenset({"return", "case", "sizeof", "else", "do"})
_CTRL_PAREN_KEYWORDS = frozenset({"if", "while", "for", "switch"})

COMPARE = {"<", ">", "<=", ">=", "==", "!="}
SHIFT = {"<<", ">>", "<<=", ">>="}
ASSIGN_OPS = {"=", "^=", "|=", "&=", "+=", "-=", "*=", "%="}

_INT_SPEC_RE = re.compile(r"^([+-]?)(0[xX][0-9a-fA-F]+|\d+)([uUlL]*)$")


@dataclass
class Tok:
    kind: str  # char|str|flt|hex|num|id|op
    text: str
    start: int
    end: int
    seg: int
    protected: bool
    pp: str = ""  # preprocessor directive this token belongs to ('' if none)
    in_bracket: bool = False
    call: str = ""  # enclosing call/macro identifier (innermost)
    line: int = 0
    col: int = 0
    pp_id: int = -1


@dataclass
class Site:
    kind: str
    index: int  # token index
    tok: Tok = field(repr=False, default=None)  # type: ignore[assignment]


@dataclass
class Segment:
    text: str
    protected: bool


def split_segments(marked: str) -> list[Segment]:
    segs: list[Segment] = []
    cur: list[str] = []
    prot = False
    for line in marked.split("\n"):
        s = line.strip()
        if s in (KEEP_OFF, KEEP_ON):
            if cur:
                segs.append(Segment("\n".join(cur) + "\n", prot))
                cur = []
            prot = s == KEEP_OFF
        else:
            cur.append(line)
    if cur:
        segs.append(Segment("\n".join(cur) + "\n", prot))
    return [Segment(strip_comments(sg.text) if sg.text.strip() else sg.text, sg.protected) for sg in segs]


def tokenize(segs: list[Segment]) -> list[Tok]:
    toks: list[Tok] = []
    next_pp_id = 0
    for si, sg in enumerate(segs):
        text = sg.text
        # map offsets of preprocessor lines (with continuations)
        pp_ranges: list[tuple[int, int, str, int]] = []
        for m in re.finditer(r"^[ \t\f\v]*#[ \t]*(\w+)", text, re.M):
            if pp_ranges and m.start() < pp_ranges[-1][1]:
                continue
            end = m.end()
            while True:
                eol = text.find("\n", end)
                eol = len(text) if eol == -1 else eol
                if text[end:eol].rstrip().endswith("\\") and eol < len(text):
                    end = eol + 1
                else:
                    end = eol
                    break
            pp_ranges.append((m.start(), end, m.group(1), next_pp_id))
            next_pp_id += 1
        stack: list[str] = []
        bracket = 0
        prev_sig = ""
        line_starts = [0] + [m.end() for m in re.finditer("\n", text)]
        pp_cur = 0

        for m in _TOK.finditer(text):
            kind = m.lastgroup or "op"
            t = m.group()
            if kind == "op" and t == "\\" and _LINE_CONT_AFTER_RE.match(text, m.end()):
                continue
            pos = m.start()
            while pp_cur < len(pp_ranges) and pp_ranges[pp_cur][1] <= pos:
                pp_cur += 1
            if pp_cur < len(pp_ranges) and pp_ranges[pp_cur][0] <= pos < pp_ranges[pp_cur][1]:
                pp, pp_id = pp_ranges[pp_cur][2], pp_ranges[pp_cur][3]
            else:
                pp, pp_id = "", -1
            li = bisect.bisect_right(line_starts, pos) - 1
            tok = Tok(
                kind,
                t,
                pos,
                m.end(),
                si,
                sg.protected,
                pp,
                bracket > 0,
                stack[-1] if stack else "",
                li + 1,
                pos - line_starts[li] + 1,
                pp_id,
            )
            toks.append(tok)
            if kind == "op":
                if t == "[":
                    bracket += 1
                elif t == "]":
                    bracket = max(0, bracket - 1)
                elif t == "(":
                    stack.append(prev_sig if re.fullmatch(r"[A-Za-z_]\w*", prev_sig or "") else "")
                elif t == ")" and stack:
                    stack.pop()
            prev_sig = t
    return toks


# ---------------------------------------------------------------------------
# literal helpers
# ---------------------------------------------------------------------------


def parse_int(text: str) -> tuple[int, str, str]:
    """Return (value, suffix, radix) for an integer literal."""
    m = re.fullmatch(r"(0[xX][0-9a-fA-F]+|\d+)([uUlL]*)", text)
    assert m
    body, suf = m.groups()
    if body.lower().startswith("0x"):
        return int(body, 16), suf, "hex"
    return int(body, 10), suf, "dec"


def fmt_int(v: int, suf: str, radix: str, orig: str) -> str:
    if radix == "hex":
        hex_body = orig[2:].rstrip("uUlL") if orig[:2].lower() == "0x" else orig.rstrip("uUlL")
        digits = max(1, len(hex_body))
        body = f"{v:0{digits}x}"
        if hex_body.isupper():
            body = body.upper()
        return "0x" + body + suf
    return f"{v}{suf}"


def _is_line_cont_tok(tok: Tok) -> bool:
    return tok.kind == "op" and tok.text == "\\"


def _nb_idx(toks: list[Tok], i: int, d: int) -> int | None:
    if d == 0:
        return i
    step = 1 if d > 0 else -1
    rem = abs(d)
    j = i
    cur = toks[i]
    while rem > 0:
        j += step
        if not (0 <= j < len(toks)) or toks[j].pp != cur.pp or toks[j].pp_id != cur.pp_id:
            return None
        if _is_line_cont_tok(toks[j]):
            continue
        rem -= 1
    return j


def _nb(toks: list[Tok], i: int, d: int) -> str:
    j = _nb_idx(toks, i, d)
    return toks[j].text if j is not None else ""


def _is_define_macro_head_before(toks: list[Tok], op_idx: int) -> bool:
    """Return True if ``toks[op_idx]`` is the first token of a ``#define`` replacement body."""
    if not (0 <= op_idx < len(toks)):
        return False
    tok = toks[op_idx]
    if tok.pp != "define":
        return False
    start = op_idx
    while (
        start > 0
        and toks[start - 1].seg == tok.seg
        and toks[start - 1].pp == "define"
        and toks[start - 1].pp_id == tok.pp_id
    ):
        start -= 1

    def _next_in_dir(k: int) -> int | None:
        while (
            k < len(toks)
            and toks[k].seg == tok.seg
            and toks[k].pp == "define"
            and toks[k].pp_id == tok.pp_id
        ):
            if not _is_line_cont_tok(toks[k]):
                return k
            k += 1
        return None

    h_idx = _next_in_dir(start)
    if h_idx is None or toks[h_idx].text != "#":
        return False
    d_idx = _next_in_dir(h_idx + 1)
    if d_idx is None or toks[d_idx].text != "define":
        return False
    name_idx = _next_in_dir(d_idx + 1)
    if name_idx is None or toks[name_idx].kind != "id":
        return False
    after_name = _next_in_dir(name_idx + 1)
    if after_name is None:
        return False

    # Function-like macro iff '(' is immediately adjacent to macro name (ISO C11 §6.10.3p3).
    if toks[after_name].text == "(" and toks[after_name].start == toks[name_idx].end:
        k = after_name + 1
        close_idx: int | None = None
        while (
            k < len(toks)
            and toks[k].seg == tok.seg
            and toks[k].pp == "define"
            and toks[k].pp_id == tok.pp_id
        ):
            if toks[k].text == ")":
                close_idx = k
                break
            k += 1
        if close_idx is None:
            return False
        return _next_in_dir(close_idx + 1) == op_idx

    return after_name == op_idx


def _is_cast_or_ctrl_paren(toks: list[Tok], close_idx: int) -> bool:
    """Return True if ``)`` at ``close_idx`` closes a C type cast or control-flow header."""
    if not (0 <= close_idx < len(toks)) or toks[close_idx].text != ")":
        return False
    ref = toks[close_idx]
    depth = 0
    open_idx = -1
    for k in range(close_idx, -1, -1):
        tk = toks[k]
        if tk.seg != ref.seg or tk.pp != ref.pp or tk.pp_id != ref.pp_id:
            break
        if tk.text == ")":
            depth += 1
        elif tk.text == "(":
            depth -= 1
            if depth == 0:
                open_idx = k
                break
    if open_idx < 0:
        return False

    before_idx = _nb_idx(toks, open_idx, -1)
    if before_idx is not None and toks[before_idx].seg == ref.seg:
        bt = toks[before_idx]
        if bt.kind == "id":
            if bt.text in _CTRL_PAREN_KEYWORDS:
                return True
            if bt.text in ("sizeof", "_Alignof", "alignof"):
                return False
            if bt.text not in ("return", "case", "else", "do") and not _is_define_macro_head_before(toks, open_idx):
                return False
        elif bt.text == "]":
            return False

    inner = [toks[k] for k in range(open_idx + 1, close_idx) if not _is_line_cont_tok(toks[k])]
    if not inner or inner[0].kind != "id":
        return False
    if not all(tk.kind == "id" or tk.text == "*" for tk in inner):
        return False
    if inner[-1].text == "*":
        return True
    if any(inner[j].kind == "id" and inner[j + 1].kind == "id" for j in range(len(inner) - 1)):
        return True
    return any(tk.kind == "id" and tk.text in _C_TYPE_KEYWORDS for tk in inner)


def _is_unary_op_at(toks: list[Tok], op_idx: int) -> bool:
    """Return True when ``toks[op_idx]`` (``-`` or ``+``) is a unary prefix operator."""
    if not (0 <= op_idx < len(toks)):
        return False
    tok = toks[op_idx]
    if tok.kind != "op" or tok.text not in ("-", "+"):
        return False
    prev_idx = _nb_idx(toks, op_idx, -1)
    if prev_idx is None:
        return True
    prev = toks[prev_idx]
    if prev.seg != tok.seg:
        return True
    if prev.pp == "define" and _is_define_macro_head_before(toks, op_idx):
        return True
    if prev.kind in ("num", "hex", "flt", "char", "str"):
        return False
    if prev.kind == "id":
        return prev.text in _UNARY_PREV_KEYWORDS
    if prev.text == ")":
        return _is_cast_or_ctrl_paren(toks, prev_idx)
    return prev.text not in ("]", "++", "--")


def _unary_sign_idx(toks: list[Tok], i: int, *, signs: tuple[str, ...] = ("-", "+")) -> int | None:
    sign_idx = _nb_idx(toks, i, -1)
    if sign_idx is None or toks[sign_idx].kind != "op" or toks[sign_idx].text not in signs:
        return None
    return sign_idx if _is_unary_op_at(toks, sign_idx) else None


def _is_unary_minus(toks: list[Tok], i: int) -> bool:
    """Return True when the token before ``toks[i]`` is a unary ``-`` rather than binary subtraction."""
    return _unary_sign_idx(toks, i, signs=("-",)) is not None


def _normalize_protected_constants(
    protect_constants: Collection[int | str] | None,
) -> tuple[frozenset[int], frozenset[int], frozenset[str]]:
    """Split ``protect_constants`` into positive ints, negative ints, and exact token strings."""
    if not protect_constants:
        return frozenset(), frozenset(), frozenset()
    pos_ints: set[int] = set()
    neg_ints: set[int] = set()
    exact_strs: set[str] = set()
    for item in protect_constants:
        if isinstance(item, bool):
            continue
        if isinstance(item, int):
            if item < 0:
                neg_ints.add(item)
            else:
                pos_ints.add(item)
        elif isinstance(item, str):
            s = item.strip()
            if not s:
                continue
            m = _INT_SPEC_RE.fullmatch(s)
            if m:
                sign, body, _suf = m.groups()
                val = int(body, 16) if body.lower().startswith("0x") else int(body, 10)
                if sign == "-":
                    neg_ints.add(-val)
                else:
                    pos_ints.add(val)
            else:
                exact_strs.add(s)
    return frozenset(pos_ints), frozenset(neg_ints), frozenset(exact_strs)


def _matches_protected_constant(
    toks: list[Tok],
    i: int,
    pos_ints: frozenset[int],
    neg_ints: frozenset[int],
    exact_strs: frozenset[str],
) -> bool:
    t = toks[i]
    if t.kind not in ("hex", "num", "char", "str"):
        return False
    if t.kind in ("hex", "num"):
        v, _, _ = parse_int(t.text)
        if _is_unary_minus(toks, i):
            return (-v in neg_ints) or (f"-{t.text}" in exact_strs)
        return (v in pos_ints) or (t.text in exact_strs)
    return t.text in exact_strs


def _apply_protected_constants(
    toks: list[Tok],
    protect_constants: Collection[int | str] | None,
) -> None:
    if not protect_constants:
        return
    pos_ints, neg_ints, exact_strs = _normalize_protected_constants(protect_constants)
    if not pos_ints and not neg_ints and not exact_strs:
        return
    for i, t in enumerate(toks):
        if _matches_protected_constant(toks, i, pos_ints, neg_ints, exact_strs):
            t.protected = True
            sign_idx = _unary_sign_idx(toks, i)
            if sign_idx is not None:
                toks[sign_idx].protected = True


def eligible_literal(
    toks: list[Tok],
    i: int,
    *,
    protect_constants: Collection[int | str] | None = None,
) -> bool:
    t = toks[i]
    if t.protected or t.pp not in ("", "define"):
        return False
    if t.in_bracket:
        return False
    prev1 = _nb(toks, i, -1)
    if prev1 == "case" or (prev1 in ("+", "-") and _nb(toks, i, -2) == "case"):
        return False
    if protect_constants:
        pos_ints, neg_ints, exact_strs = _normalize_protected_constants(protect_constants)
        if _matches_protected_constant(toks, i, pos_ints, neg_ints, exact_strs):
            return False
    if t.kind in ("hex", "num"):
        v, _, _ = parse_int(t.text)
        if v in (0, 1):
            return False
    return not (t.kind == "char" and t.text in ("'\\0'", "'\\000'"))


# ---------------------------------------------------------------------------
# passes
# ---------------------------------------------------------------------------


class PerturbPass(ABC):
    name = "abstract"
    edit_kind = "other"

    @abstractmethod
    def sites(self, toks: list[Tok]) -> list[Site]: ...

    @abstractmethod
    def rewrite(self, tok: Tok, rng: random.Random) -> str | None: ...


def _int_literals(toks: list[Tok]):
    for i, t in enumerate(toks):
        if t.kind in ("hex", "num") and eligible_literal(toks, i):
            yield i, t


def _mutate_int(tok: Tok, rng: random.Random, *, lo: int = 2, hi: int | None = None, small_delta: bool = False) -> str | None:
    v, suf, radix = parse_int(tok.text)
    bits = max(v.bit_length(), 1)
    for _ in range(16):
        if v >= 0x100 and not small_delta:
            nv = (v ^ (rng.getrandbits(bits) | 1)) | (1 << (bits - 1))
            if radix == "dec":
                nv = v + rng.choice([-1, 1]) * rng.randint(1, max(2, v // 8))
        else:
            if rng.random() < 0.5:
                nv = v + rng.choice([-3, -2, -1, 1, 2, 3])
            else:
                nv = v ^ (1 << rng.randrange(max(bits, 2)))
        if hi is not None:
            nv = min(nv, hi)
        if nv >= lo and nv != v and nv.bit_length() <= (bits + 1):
            return fmt_int(nv, suf, radix, tok.text)
    return None


@PERTURBER_REGISTRY.register("constant", overwrite=True)
class ConstantPass(PerturbPass):
    name, edit_kind = "constant", "constant"

    def sites(self, toks):
        out = []
        for i, t in _int_literals(toks):
            v, _, _ = parse_int(t.text)
            prev, nxt = _nb(toks, i, -1), _nb(toks, i, 1)
            if prev in SHIFT or prev == "*" or nxt == "*" or prev in COMPARE or nxt in COMPARE:
                continue
            if re.search(r"ROT[LR]", t.call, re.I):
                continue
            if t.kind == "hex" and len(t.text) >= 5 or v >= 0x100 or prev in ("%", "/") or prev in ("^", "&", "|", "+", "-", ",") or prev in ASSIGN_OPS:
                out.append(Site(self.edit_kind, i, t))
        return out

    def rewrite(self, tok, rng):
        return _mutate_int(tok, rng)


@PERTURBER_REGISTRY.register("multiplier", overwrite=True)
class MultiplierPass(PerturbPass):
    name, edit_kind = "multiplier", "multiplier"

    def sites(self, toks):
        return [
            Site(self.edit_kind, i, t)
            for i, t in _int_literals(toks)
            if _nb(toks, i, -1) == "*" or _nb(toks, i, 1) == "*"
        ]

    def rewrite(self, tok, rng):
        return _mutate_int(tok, rng)


@PERTURBER_REGISTRY.register("bitshift", overwrite=True)
class BitShiftPass(PerturbPass):
    name, edit_kind = "bitshift", "bitshift"

    def sites(self, toks):
        out = []
        for i, t in _int_literals(toks):
            if _nb(toks, i, -1) in SHIFT or (_nb(toks, i, -1) == "," and re.search(r"ROT[LR]", t.call, re.I)):
                out.append(Site(self.edit_kind, i, t))
        return out

    def rewrite(self, tok, rng):
        v, suf, radix = parse_int(tok.text)
        cap = 63 if v > 31 or re.search(r"ROT[LR]", tok.call, re.I) else 30
        for _ in range(12):
            nv = v + rng.choice([-3, -2, -1, 1, 2, 3])
            if 1 <= nv <= cap and nv != v:
                return fmt_int(nv, suf, radix, tok.text)
        return None


@PERTURBER_REGISTRY.register("threshold", overwrite=True)
class ThresholdPass(PerturbPass):
    name, edit_kind = "threshold", "threshold"

    def sites(self, toks):
        out = []
        for i, t in _int_literals(toks):
            prev, nxt = _nb(toks, i, -1), _nb(toks, i, 1)
            if (prev in COMPARE or nxt in COMPARE) and prev not in SHIFT and prev != "*" and nxt != "*":
                out.append(Site(self.edit_kind, i, t))
        return out

    def rewrite(self, tok, rng):
        v, _, _ = parse_int(tok.text)
        return _mutate_int(tok, rng, small_delta=v < 0x100)


@PERTURBER_REGISTRY.register("charconst", overwrite=True)
class CharConstPass(PerturbPass):
    name, edit_kind = "charconst", "constant"

    def sites(self, toks):
        return [
            Site(self.edit_kind, i, t)
            for i, t in enumerate(toks)
            if t.kind == "char" and eligible_literal(toks, i)
        ]

    def rewrite(self, tok, rng):
        body = tok.text[1:-1]
        letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
        if len(body) == 1 and body.isalpha():
            pool = letters if body.isupper() else letters.lower()
        elif len(body) == 1 and body.isdigit():
            pool = "0123456789"
        else:
            pool = "!#$%&()*+,-./:;<=>?@[]^_{|}~"
        choices = [c for c in pool if c != body and c not in "'\\"]
        return "'" + rng.choice(choices) + "'"


@PERTURBER_REGISTRY.register("operator", overwrite=True)
class OperatorPass(PerturbPass):
    name, edit_kind = "operator", "operator"
    SWAPS = {"+": ["^", "-"], "^": ["+", "|"], "|": ["^"], "-": ["+"]}

    def sites(self, toks):
        out = []
        for i, t in enumerate(toks):
            if t.kind != "op" or t.text not in self.SWAPS or t.protected or t.pp not in ("", "define"):
                continue
            pi, ni = _nb_idx(toks, i, -1), _nb_idx(toks, i, 1)
            if pi is None or ni is None:
                continue
            p, n = toks[pi], toks[ni]
            if p.seg != t.seg or n.seg != t.seg:
                continue
            if t.pp == "define" and _is_define_macro_head_before(toks, i):
                continue
            if t.text in ("+", "-") and _is_unary_op_at(toks, i):
                continue
            if (
                (p.kind in ("id", "num", "hex", "char") or p.text in (")", "]"))
                and (n.kind in ("id", "num", "hex", "char") or n.text in ("(", "~"))
                and p.text not in _UNARY_PREV_KEYWORDS
                and not (t.text in "+-" and n.text == t.text)
            ):
                out.append(Site(self.edit_kind, i, t))
        return out

    def rewrite(self, tok, rng):
        return rng.choice(self.SWAPS[tok.text])


# ---------------------------------------------------------------------------
# engine
# ---------------------------------------------------------------------------


def _apply_edits(segs: list[Segment], toks: list[Tok], repl: dict[int, str]) -> str:
    by_seg: dict[int, list[tuple[int, int, str]]] = {}
    for idx, new in repl.items():
        t = toks[idx]
        by_seg.setdefault(t.seg, []).append((t.start, t.end, new))
    out = []
    for si, sg in enumerate(segs):
        text = sg.text
        for a, b, new in sorted(by_seg.get(si, []), reverse=True):
            text = text[:a] + new + text[b:]
        out.append(text)
    return re.sub(r"\n{3,}", "\n\n", "".join(out)).strip() + "\n"


def perturb_once(
    marked_code: str,
    *,
    seed: int,
    task_id: str,
    attempt: int,
    n_edits: int,
    passes: list[str],
    protect_constants: Collection[int | str] | None = None,
) -> tuple[str, list[PerturbationEdit]]:
    rng = random.Random(f"{seed}:{task_id}:{attempt}")
    segs = split_segments(marked_code)
    toks = tokenize(segs)
    _apply_protected_constants(toks, protect_constants)
    plist = [PERTURBER_REGISTRY.create(p) for p in passes]
    all_sites: list[tuple[PerturbPass, Site]] = []
    for p in plist:
        all_sites += [(p, s) for s in p.sites(toks)]
    rng.shuffle(all_sites)
    # prefer covering distinct passes first, then fill
    chosen: list[tuple[PerturbPass, Site]] = []
    used_idx: set[int] = set()
    seen_passes: set[str] = set()
    for p, s in all_sites:
        if len(chosen) >= n_edits:
            break
        if p.name in seen_passes or s.index in used_idx:
            continue
        chosen.append((p, s))
        used_idx.add(s.index)
        seen_passes.add(p.name)
    for p, s in all_sites:
        if len(chosen) >= n_edits:
            break
        if s.index not in used_idx:
            chosen.append((p, s))
            used_idx.add(s.index)
    repl: dict[int, str] = {}
    edits: list[PerturbationEdit] = []
    for p, s in chosen:
        new = p.rewrite(s.tok, rng)
        if new is None or new == s.tok.text:
            continue
        repl[s.index] = new
        edits.append(
            PerturbationEdit(
                kind=p.edit_kind,
                pass_name=p.name,
                location=f"L{s.tok.line}:{s.tok.col}",
                original=s.tok.text,
                perturbed=new,
            )
        )
    return _apply_edits(segs, toks, repl), edits


def count_sites(
    marked_code: str,
    passes: list[str] | None = None,
    *,
    protect_constants: Collection[int | str] | None = None,
) -> dict[str, int]:
    toks = tokenize(split_segments(marked_code))
    _apply_protected_constants(toks, protect_constants)
    return {p: len(PERTURBER_REGISTRY.create(p).sites(toks)) for p in (passes or DEFAULT_PASSES)}


Validator = Callable[[str], tuple[bool, str]]


def _merge_protected_constants(
    explicit: Collection[int | str] | None,
    plugin_params: dict | None,
) -> list[int | str]:
    merged: list[int | str] = []
    if explicit:
        merged.extend(explicit)
    if isinstance(plugin_params, dict):
        extra = plugin_params.get("protect_constants")
        if isinstance(extra, Collection) and not isinstance(extra, (str, bytes)):
            merged.extend(extra)
    return merged


def perturb_source(
    marked_code: str,
    spec: PerturbationSpec,
    task_id: str,
    validate: Validator | None = None,
    max_attempts: int = 80,
    *,
    protect_constants: Collection[int | str] | None = None,
) -> tuple[str | None, PerturbationSpec, list[str]]:
    """Return (perturbed_code | None, filled spec, rejection_reasons)."""
    n = min(PROFILE_EDITS.get(spec.profile, 4), spec.max_edits)
    passes = list(spec.passes) or list(DEFAULT_PASSES)
    if spec.profile == "heavy" and "operator" not in passes and not spec.passes:
        passes.append("operator")
    if not spec.enabled or n == 0:
        return None, spec.model_copy(update={"applied_edits": []}), []
    merged_protect = _merge_protected_constants(protect_constants, spec.plugin_params)
    reasons: list[str] = []
    for attempt in range(max_attempts):
        code, edits = perturb_once(
            marked_code,
            seed=spec.seed,
            task_id=task_id,
            attempt=attempt,
            n_edits=n,
            passes=passes,
            protect_constants=merged_protect or None,
        )
        if not edits:
            reasons.append("no eligible perturbation sites")
            break
        if validate is not None:
            ok, why = validate(code)
            if not ok:
                reasons.append(f"attempt {attempt}: {why}")
                continue
        out = spec.model_copy(
            update={
                "applied_edits": edits,
                "perturbed_source_sha256": hashlib.sha256(code.encode()).hexdigest(),
                "passes": passes,
            }
        )
        return code, out, reasons
    return None, spec, reasons
