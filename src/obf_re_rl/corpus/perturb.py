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

import hashlib
import random
import re
from abc import ABC, abstractmethod
from collections.abc import Callable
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
  | (?P<hex>0[xX][0-9a-fA-F]+(?:[uU]?[lL]{0,2}|[lL]{1,2}[uU]?))
  | (?P<num>\d+(?:[uU]?[lL]{0,2}|[lL]{1,2}[uU]?)(?![\w.]))
  | (?P<id>[A-Za-z_]\w*)
  | (?P<op><<=|>>=|\+\+|--|->|<<|>>|<=|>=|==|!=|&&|\|\||[-+*/%&|^]=|[^\s\w])
    """,
    re.X,
)

COMPARE = {"<", ">", "<=", ">=", "==", "!="}
SHIFT = {"<<", ">>", "<<=", ">>="}
ASSIGN_OPS = {"=", "^=", "|=", "&=", "+=", "-=", "*=", "%="}


@dataclass
class Tok:
    kind: str  # char|str|hex|num|id|op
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
    for si, sg in enumerate(segs):
        text = sg.text
        # map offsets of preprocessor lines (with continuations)
        pp_ranges: list[tuple[int, int, str]] = []
        for m in re.finditer(r"^[ \t]*#[ \t]*(\w+)", text, re.M):
            end = m.end()
            while True:
                eol = text.find("\n", end)
                eol = len(text) if eol == -1 else eol
                if text[end:eol].rstrip().endswith("\\") and eol < len(text):
                    end = eol + 1
                else:
                    end = eol
                    break
            pp_ranges.append((m.start(), end, m.group(1)))
        stack: list[str] = []
        bracket = 0
        prev_sig = ""
        line_starts = [0] + [m.end() for m in re.finditer("\n", text)]
        import bisect

        for m in _TOK.finditer(text):
            kind = m.lastgroup or "op"
            t = m.group()
            pp = next((d for a, b, d in pp_ranges if a <= m.start() < b), "")
            li = bisect.bisect_right(line_starts, m.start()) - 1
            tok = Tok(kind, t, m.start(), m.end(), si, sg.protected, pp, bracket > 0,
                      stack[-1] if stack else "", li + 1, m.start() - line_starts[li] + 1)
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
        digits = len(orig.split("x")[-1].rstrip("uUlL")) if "x" in orig.lower() else 1
        body = f"{v:0{digits}x}"
        if orig[2:].rstrip("uUlL").isupper():
            body = body.upper()
        return "0x" + body + suf
    return f"{v}{suf}"


def _nb(toks: list[Tok], i: int, d: int) -> str:
    j = i + d
    return toks[j].text if 0 <= j < len(toks) and toks[j].pp == toks[i].pp else ""


def eligible_literal(toks: list[Tok], i: int) -> bool:
    t = toks[i]
    if t.protected or t.pp in ("include", "if", "ifdef", "ifndef", "elif", "else", "endif", "undef", "pragma", "error"):
        return False
    if t.in_bracket:
        return False
    if _nb(toks, i, -1) == "case":
        return False
    if t.kind in ("hex", "num"):
        v, _, _ = parse_int(t.text)
        if v in (0, 1):
            return False
    if t.kind == "char":
        if t.text in ("'\\0'", "'\\000'"):
            return False
    return True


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
        return [Site(self.edit_kind, i, t) for i, t in _int_literals(toks)
                if _nb(toks, i, -1) == "*" or _nb(toks, i, 1) == "*"]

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
        return [Site(self.edit_kind, i, t) for i, t in enumerate(toks)
                if t.kind == "char" and eligible_literal(toks, i)]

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
            p, n = toks[i - 1] if i else None, toks[i + 1] if i + 1 < len(toks) else None
            if p is None or n is None or p.pp != t.pp:
                continue
            if p.kind in ("id", "num", "hex", "char") or p.text in (")", "]"):
                if n.kind in ("id", "num", "hex", "char") or n.text in ("(", "~"):
                    if p.text not in ("return", "case", "sizeof") and not (t.text in "+-" and (n.text == t.text)):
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


def perturb_once(marked_code: str, *, seed: int, task_id: str, attempt: int, n_edits: int,
                 passes: list[str]) -> tuple[str, list[PerturbationEdit]]:
    rng = random.Random(f"{seed}:{task_id}:{attempt}")
    segs = split_segments(marked_code)
    toks = tokenize(segs)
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
        chosen.append((p, s)); used_idx.add(s.index); seen_passes.add(p.name)
    for p, s in all_sites:
        if len(chosen) >= n_edits:
            break
        if s.index not in used_idx:
            chosen.append((p, s)); used_idx.add(s.index)
    repl: dict[int, str] = {}
    edits: list[PerturbationEdit] = []
    for p, s in chosen:
        new = p.rewrite(s.tok, rng)
        if new is None or new == s.tok.text:
            continue
        repl[s.index] = new
        edits.append(PerturbationEdit(kind=p.edit_kind, pass_name=p.name, location=f"L{s.tok.line}:{s.tok.col}",
                                      original=s.tok.text, perturbed=new))
    return _apply_edits(segs, toks, repl), edits


def count_sites(marked_code: str, passes: list[str] | None = None) -> dict[str, int]:
    toks = tokenize(split_segments(marked_code))
    return {p: len(PERTURBER_REGISTRY.create(p).sites(toks)) for p in (passes or DEFAULT_PASSES)}


Validator = Callable[[str], tuple[bool, str]]


def perturb_source(marked_code: str, spec: PerturbationSpec, task_id: str,
                   validate: Validator | None = None, max_attempts: int = 80) -> tuple[str | None, PerturbationSpec, list[str]]:
    """Return (perturbed_code | None, filled spec, rejection_reasons)."""
    n = min(PROFILE_EDITS.get(spec.profile, 4), spec.max_edits)
    passes = list(spec.passes) or list(DEFAULT_PASSES)
    if spec.profile == "heavy" and "operator" not in passes and not spec.passes:
        passes.append("operator")
    if not spec.enabled or n == 0:
        return None, spec.model_copy(update={"applied_edits": []}), []
    reasons: list[str] = []
    for attempt in range(max_attempts):
        code, edits = perturb_once(marked_code, seed=spec.seed, task_id=task_id, attempt=attempt, n_edits=n, passes=passes)
        if not edits:
            reasons.append("no eligible perturbation sites")
            break
        if validate is not None:
            ok, why = validate(code)
            if not ok:
                reasons.append(f"attempt {attempt}: {why}")
                continue
        out = spec.model_copy(update={
            "applied_edits": edits,
            "perturbed_source_sha256": hashlib.sha256(code.encode()).hexdigest(),
            "passes": passes,
        })
        return code, out, reasons
    return None, spec, reasons
