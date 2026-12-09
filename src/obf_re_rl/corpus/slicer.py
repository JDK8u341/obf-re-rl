"""Slice self-contained C functions out of the vendored real open-source corpus.

``slicer`` turns a manifest task entry into a :class:`SlicedTask`: clean C
source (preamble + macros + declarations + static helpers + the target function
renamed to the exported ``target_fn``), the ABI header, the trusted test driver
and deterministic edge / fuzz input generators across all 30 structured alphabets.
"""

from __future__ import annotations

import base64
import bisect
import functools
import json
import os
import random
import re
import shutil
import struct
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from ..protocol import CorpusSplit
from . import fetch_corpus

KEEP_OFF = "//@perturb:off"
KEEP_ON = "//@perturb:on"

FUZZ_ALPHABETS: tuple[str, ...] = (
    # 5 existing
    "bytes",
    "hex",
    "json_esc",
    "http",
    "http_version",
    # 25 structured alphabets
    "ascii_text",
    "ascii_pair",
    "base64",
    "base32",
    "utf8",
    "u32_cp",
    "varint",
    "u32_array",
    "svb_stream",
    "json_doc",
    "json_str",
    "ini",
    "url",
    "dns_wire",
    "glob_pair",
    "regex_pair",
    "fix16_pair",
    "bitstream",
    "cbor",
    "asn1_der",
    "http_chunked",
    "fastlz_l1",
    "fastlz_l2",
    "hs_stream",
    "fse_counts",
)
_FUZZ_ALPHABET_SET = frozenset(FUZZ_ALPHABETS)

_FN_PREFIX_FORBIDDEN_WORDS = frozenset({
    "return",
    "else",
    "case",
    "goto",
    "sizeof",
    "if",
    "while",
    "for",
    "switch",
    "do",
    "typedef",
    "break",
    "continue",
})

_FN_STRIP_QUALIFIERS: tuple[str, ...] = (
    "inline",
    "__inline__",
    "__inline",
    "INLINE",
    "FORCE_INLINE",
    "extern",
    "XXH_PUBLIC_API",
    "XXH_FORCE_INLINE",
    "XXH_CONSTF",
    "JSMN_API",
    "CBOR_API",
    "CBOR_INLINE_API",
    "utf8_constexpr14_impl",
    "utf8_weak",
    "utf8_nonnull",
    "utf8_pure",
    "checkreturn",
)

_STATIC_LINKAGE_MACROS: frozenset[str] = frozenset({
    "INLINE",
    "FORCE_INLINE",
    "XXH_FORCE_INLINE",
    "CBOR_INLINE_API",
    "utf8_constexpr14_impl",
})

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
    "const",
    "volatile",
    "restrict",
    "__restrict",
    "__restrict__",
    "_Bool",
    "bool",
    "struct",
    "union",
    "enum",
    "register",
})

_C_PARAM_QUALIFIERS = frozenset({
    "const",
    "volatile",
    "restrict",
    "__restrict",
    "__restrict__",
    "register",
})


# ---------------------------------------------------------------------------
# C scanning & preprocessor helpers
# ---------------------------------------------------------------------------


def mask_c(src: str) -> str:
    """Return ``src`` with comments / string / char literals blanked (same length)."""
    out = list(src)
    i, n = 0, len(src)
    while i < n:
        c = src[i]
        nxt = src[i + 1] if i + 1 < n else ""
        if c == "/" and nxt == "*":
            j = src.find("*/", i + 2)
            j = n if j == -1 else j + 2
            for k in range(i, j):
                if out[k] != "\n":
                    out[k] = " "
            i = j
        elif c == "/" and nxt == "/":
            j = i
            while j < n:
                nl = src.find("\n", j)
                line_end = n if nl == -1 else nl
                for k in range(j, line_end):
                    out[k] = " "
                if nl == -1:
                    j = n
                    break
                before_nl = nl - 1
                if before_nl >= j and src[before_nl] == "\r":
                    before_nl -= 1
                if before_nl >= j and src[before_nl] == "\\":
                    j = nl + 1
                else:
                    j = nl
                    break
            i = j
        elif c in "\"'":
            j = i + 1
            while j < n and src[j] != c:
                j += 2 if src[j] == "\\" else 1
            j = min(j + 1, n)
            for k in range(i + 1, j - 1):
                if out[k] != "\n":
                    out[k] = " "
            i = j
        else:
            i += 1
    return "".join(out)


def _strip_outer_parens(s: str) -> str:
    """Strip balanced outer ``(...)`` only when the opening ``(`` matches the final ``)``."""
    s = s.strip()
    while len(s) >= 2 and s[0] == "(" and s[-1] == ")":
        depth = 0
        matched_end = True
        for i, ch in enumerate(s):
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0 and i < len(s) - 1:
                    matched_end = False
                    break
        if matched_end and depth == 0:
            s = s[1:-1].strip()
        else:
            break
    return s


def _eval_pp_const(expr: str) -> int | None:
    """Evaluate trivial constant ``#if`` expressions (``0``, ``(0)``, ``!1``, ``1``, ``!0``)."""
    s = _strip_outer_parens(expr)
    neg = False
    while s.startswith("!"):
        neg = not neg
        s = _strip_outer_parens(s[1:])
    if not re.fullmatch(r"(?:0[xX][0-9a-fA-F]+|0[bB][01]+|\d+)[uUlL]*", s):
        return None
    lit = re.sub(r"[uUlL]+$", "", s)
    if lit.startswith(("0x", "0X")):
        val = int(lit, 16)
    elif lit.startswith(("0b", "0B")):
        val = int(lit, 2)
    elif len(lit) > 1 and lit.startswith("0"):
        if not re.fullmatch(r"0[0-7]+", lit):
            return None
        val = int(lit, 8)
    else:
        val = int(lit, 10)
    res = 0 if val == 0 else 1
    return (1 - res) if neg else res


def _split_lines_nl(text: str) -> list[str]:
    """Split ``text`` strictly on ``\\n`` (keeping ``\\n`` endings).

    Unlike :meth:`str.splitlines`, never splits on ``\\x0c``, ``\\x0b``, bare ``\\r``,
    or Unicode line separators, keeping line indices 1-to-1 aligned with :func:`mask_c`
    and ``text.split("\\n")``.
    """
    if not text:
        return []
    parts = text.split("\n")
    lines = [p + "\n" for p in parts[:-1]]
    if parts[-1]:
        lines.append(parts[-1])
    return lines


def _line_offsets(lines: list[str]) -> list[int]:
    """Return 0-based byte start offsets for ``src.split("\\n")`` lines."""
    offs: list[int] = []
    pos = 0
    for ln in lines:
        offs.append(pos)
        pos += len(ln) + 1
    return offs


def _blank_line_preserve_nl(line: str) -> str:
    return "".join("\n" if ch == "\n" else " " for ch in line)


def mask_dead_if0(masked: str) -> str:
    """Blank statically-dead ``#if 0`` / ``#elif 0`` / post-``#if 1`` branches in ``masked``.

    Uses a 3-boolean stack frame ``[parent_dead, branch_dead, taken_definitely]``.
    Preserves exact string length and all ``\\n``, and leaves ``#if``/``#ifdef``/
    ``#ifndef``/``#elif``/``#else``/``#endif`` directive lines un-blanked so
    declaration walk-back stops cleanly at branch boundaries.
    """
    lines = _split_lines_nl(masked)
    out: list[str] = []
    stack: list[list[bool]] = []  # [parent_dead, branch_dead, taken_definitely]
    i, n = 0, len(lines)
    while i < n:
        line = lines[i]
        if line.lstrip(" \t\f\v").startswith("#"):
            j = i
            while lines[j].rstrip("\r\n").endswith("\\") and j + 1 < n:
                j += 1
            group = lines[i : j + 1]
            joined_parts: list[str] = []
            for k, part in enumerate(group):
                if k < len(group) - 1:
                    joined_parts.append(re.sub(r"\\\r?\n$", "", part))
                else:
                    joined_parts.append(part.rstrip("\r\n"))
            directive_text = "".join(joined_parts)
            m = re.match(r"^[ \t\f\v]*#[ \t]*([A-Za-z_]\w*)(.*)$", directive_text, re.S)
            kw = m.group(1) if m else ""
            arg = m.group(2).strip() if m else ""
            cur_dead = bool(stack and stack[-1][1])

            if kw in ("ifdef", "ifndef"):
                stack.append([cur_dead, cur_dead, False])
                out.extend(group)
            elif kw == "if":
                if cur_dead:
                    stack.append([True, True, False])
                else:
                    v = _eval_pp_const(arg)
                    stack.append([False, v == 0, v == 1])
                out.extend(group)
            elif kw in ("elif", "elifdef", "elifndef"):
                if stack:
                    parent_dead, _bdead, taken_def = stack[-1]
                    if parent_dead or taken_def:
                        stack[-1][1] = True
                    elif kw == "elif":
                        v = _eval_pp_const(arg)
                        if v == 0:
                            stack[-1][1] = True
                        elif v == 1:
                            stack[-1][1] = False
                            stack[-1][2] = True
                        else:
                            stack[-1][1] = False
                    else:
                        stack[-1][1] = False
                out.extend(group)
            elif kw == "else":
                if stack:
                    parent_dead, _bdead, taken_def = stack[-1]
                    stack[-1][1] = parent_dead or taken_def
                out.extend(group)
            elif kw == "endif":
                if stack:
                    stack.pop()
                out.extend(group)
            else:
                if cur_dead:
                    out.extend(_blank_line_preserve_nl(part) for part in group)
                else:
                    out.extend(group)
            i = j + 1
        else:
            cur_dead = bool(stack and stack[-1][1])
            out.append(_blank_line_preserve_nl(line) if cur_dead else line)
            i += 1
    return "".join(out)


def _match(masked: str, start: int, open_ch: str, close_ch: str) -> int:
    depth = 0
    for i in range(start, len(masked)):
        ch = masked[i]
        if ch == open_ch:
            depth += 1
        elif ch == close_ch:
            depth -= 1
            if depth == 0:
                return i
    raise ValueError(f"unbalanced {open_ch}{close_ch}")


def _scan_to_semicolon(active: str, start: int) -> int:
    """Scan from ``start`` to the first top-level ``;`` (outside ``{}`` and ``()``)."""
    brace = 0
    paren = 0
    for i in range(start, len(active)):
        ch = active[i]
        if ch == "{":
            brace += 1
        elif ch == "}":
            brace -= 1
            if brace < 0:
                raise ValueError("unbalanced }")
        elif ch == "(":
            paren += 1
        elif ch == ")":
            paren -= 1
            if paren < 0:
                raise ValueError("unbalanced )")
        elif ch == ";" and brace == 0 and paren == 0:
            return i + 1
    raise ValueError("missing terminating semicolon")


def _collapse_braces(text: str) -> str:
    """Replace top-level ``{...}`` blocks with ``{}``."""
    out: list[str] = []
    depth = 0
    for ch in text:
        if ch == "{":
            if depth == 0:
                out.append("{")
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                out.append("}")
        elif depth == 0:
            out.append(ch)
    return "".join(out)


def _split_top_level(text: str, sep: str = ",") -> list[str]:
    """Split ``text`` on ``sep`` outside ``()``, ``[]``, and ``{}``."""
    parts: list[str] = []
    buf: list[str] = []
    p = b = c = 0
    for ch in text:
        if ch == "(":
            p += 1
        elif ch == ")":
            p = max(0, p - 1)
        elif ch == "[":
            b += 1
        elif ch == "]":
            b = max(0, b - 1)
        elif ch == "{":
            c += 1
        elif ch == "}":
            c = max(0, c - 1)
        if ch == sep and p == 0 and b == 0 and c == 0:
            parts.append("".join(buf))
            buf = []
        else:
            buf.append(ch)
    parts.append("".join(buf))
    return parts


def _is_valid_fn_prefix(prefix: str) -> bool:
    """Validate qualifiers/return-type tokens preceding ``fn_name(`` on its line."""
    s = prefix.strip()
    if not s:
        return True
    if s.startswith("#"):
        return False
    depth = 0
    depth0_chars: list[str] = []
    prev_nonspace = ""
    for ch in s:
        if ch == "(":
            if depth == 0 and not (prev_nonspace.isalnum() or prev_nonspace in ("_", "(")):
                return False
            depth += 1
            depth0_chars.append(" ")
        elif ch == ")":
            depth -= 1
            if depth < 0:
                return False
            depth0_chars.append(" ")
        elif depth == 0:
            if not (ch.isalnum() or ch in "_* \t\r\n"):
                return False
            depth0_chars.append(ch)
        else:
            if not (ch.isalnum() or ch in "_*,\"' \t\r\n"):
                return False
        if not ch.isspace():
            prev_nonspace = ch
    if depth != 0:
        return False
    words = re.findall(r"[A-Za-z_]\w*", "".join(depth0_chars))
    return not any(w in _FN_PREFIX_FORBIDDEN_WORDS for w in words)


def _skip_trailing_attrs(active: str, pos: int) -> int:
    """Skip whitespace and optional trailing ``__attribute__((...))`` after ``)``."""
    k = pos
    n = len(active)
    while k < n:
        while k < n and active[k] in " \t\r\n":
            k += 1
        am = re.match(r"__attribute(?:__)?\s*\(", active[k:])
        if am:
            try:
                k = _match(active, k + am.end() - 1, "(", ")") + 1
            except ValueError:
                break
            continue
        break
    return k


def _pp_directive_line_indices(text: str) -> set[int]:
    """Return 0-based line indices belonging to ``#...`` directives (incl. ``\\`` continuations)."""
    lines = _split_lines_nl(text)
    pp_lines: set[int] = set()
    i, n = 0, len(lines)
    while i < n:
        if lines[i].lstrip(" \t\f\v").startswith("#"):
            j = i
            while lines[j].rstrip("\r\n").endswith("\\") and j + 1 < n:
                j += 1
            for k in range(i, j + 1):
                pp_lines.add(k)
            i = j + 1
        else:
            i += 1
    return pp_lines


def _blank_pp_directives(active: str) -> str:
    """Blank ``#...`` directive bodies (incl. ``\\`` continuations), keeping length/newlines.

    Preserves the leading ``#`` on each directive start line so walk-back checks still stop at ``#``.
    """
    lines = _split_lines_nl(active)
    out: list[str] = []
    i, n = 0, len(lines)
    while i < n:
        ln = lines[i]
        if ln.lstrip(" \t\f\v").startswith("#"):
            j = i
            while lines[j].rstrip("\r\n").endswith("\\") and j + 1 < n:
                j += 1
            hash_pos = ln.find("#")
            first_chars = ["\n" if ch == "\n" else ("#" if idx == hash_pos else " ") for idx, ch in enumerate(ln)]
            out.append("".join(first_chars))
            for k in range(i + 1, j + 1):
                out.append(_blank_line_preserve_nl(lines[k]))
            i = j + 1
        else:
            out.append(ln)
            i += 1
    return "".join(out)


def _match_back(text: str, close_pos: int, open_ch: str, close_ch: str) -> int:
    depth = 0
    for i in range(close_pos, -1, -1):
        ch = text[i]
        if ch == close_ch:
            depth += 1
        elif ch == open_ch:
            depth -= 1
            if depth == 0:
                return i
    return -1


def _is_extern_c_open(scan: str, brace_pos: int) -> bool:
    before = scan[max(0, brace_pos - 64) : brace_pos]
    return bool(re.search(r'(?<![A-Za-z0-9_])extern\s+"[^"]*"\s*$', before))


def _line_decl_prefix(scan: str, pos: int) -> str:
    """Return the portion of ``pos``'s line after any earlier ``;``, ``}``, or ``{``."""
    ls = scan.rfind("\n", 0, pos) + 1
    prefix = scan[ls:pos]
    last_sep = max(prefix.rfind(";"), prefix.rfind("}"), prefix.rfind("{"))
    return prefix[last_sep + 1 :] if last_sep != -1 else prefix


_KR_FORBIDDEN_DECL_WORDS = _FN_PREFIX_FORBIDDEN_WORDS | frozenset({
    "static",
    "extern",
    "auto",
    "inline",
    "__inline",
    "__inline__",
})


def _walk_back_kr_param_decls(scan: str, semi_pos: int) -> tuple[int, list[set[str]]] | None:
    """Walk back from a ``;`` before ``{`` over K&R parameter declarations to ``)``."""
    k = semi_pos
    decl_word_sets: list[set[str]] = []
    while k >= 0 and scan[k] == ";":
        decl_end = k
        p = k - 1
        seen_word = False
        while p >= 0:
            ch = scan[p]
            if ch in " \t\r\n\f\v":
                p -= 1
                continue
            if ch in "{}=#":
                return None
            if ch == ";":
                break
            if ch == ")":
                if seen_word:
                    op = _match_back(scan, p, "(", ")")
                    if op < 0:
                        return None
                    q = op - 1
                    while q >= 0 and scan[q] in " \t\r\n\f\v":
                        q -= 1
                    if q >= 0 and (scan[q].isalnum() or scan[q] == "_"):
                        we = q + 1
                        while q >= 0 and (scan[q].isalnum() or scan[q] == "_"):
                            q -= 1
                        if scan[q + 1 : we] in ("__attribute__", "__attribute"):
                            p = q
                            continue
                    break
                op = _match_back(scan, p, "(", ")")
                if op < 0:
                    return None
                p = op - 1
                continue
            if ch == "]":
                ob = _match_back(scan, p, "[", "]")
                if ob < 0:
                    return None
                p = ob - 1
                continue
            if ch.isalnum() or ch == "_":
                we = p + 1
                while p >= 0 and (scan[p].isalnum() or scan[p] == "_"):
                    p -= 1
                word = scan[p + 1 : we]
                if word in _KR_FORBIDDEN_DECL_WORDS:
                    return None
                if word not in ("__attribute__", "__attribute"):
                    seen_word = True
                continue
            if ch in "*,":
                p -= 1
                continue
            return None

        if p < 0 or not seen_word:
            return None
        decl_text = scan[p + 1 : decl_end].strip()
        if not decl_text:
            return None
        decl_words = re.findall(r"[A-Za-z_]\w*", _strip_attributes(decl_text))
        if len(decl_words) < 2:
            return None
        decl_word_sets.append(set(decl_words))
        if scan[p] == ")":
            return p, decl_word_sets
        k = p
    return None


def _is_fn_body_open(scan: str, brace_pos: int) -> bool:
    """Return True if a top-level ``{`` at ``brace_pos`` opens a C function body (ANSI or K&R)."""
    k = brace_pos - 1
    kr_decl_word_sets: list[set[str]] | None = None
    while True:
        while k >= 0 and scan[k] in " \t\r\n\f\v":
            k -= 1
        if k < 0:
            return False
        if scan[k] == ";" and kr_decl_word_sets is None:
            kr = _walk_back_kr_param_decls(scan, k)
            if kr is None:
                return False
            k, kr_decl_word_sets = kr
        if scan[k] != ")":
            return False
        open_p = _match_back(scan, k, "(", ")")
        if open_p < 0:
            return False
        j = open_p - 1
        while j >= 0 and scan[j] in " \t\r\n\f\v":
            j -= 1
        if j < 0:
            return False
        if scan[j].isalnum() or scan[j] == "_":
            w_end = j + 1
            while j >= 0 and (scan[j].isalnum() or scan[j] == "_"):
                j -= 1
            w_start = j + 1
            word = scan[w_start:w_end]
            if word in ("__attribute__", "__attribute"):
                k = w_start - 1
                continue
            if word in _FN_PREFIX_FORBIDDEN_WORDS:
                return False
            if kr_decl_word_sets is not None:
                kr_params = scan[open_p + 1 : k]
                if not re.fullmatch(r"\s*[A-Za-z_]\w*(?:\s*,\s*[A-Za-z_]\w*)*\s*", kr_params):
                    return False
                kr_names = re.findall(r"[A-Za-z_]\w*", kr_params)
                if any(nm in _C_TYPE_KEYWORDS for nm in kr_names):
                    return False
                kr_name_set = set(kr_names)
                if not all(dwords & kr_name_set for dwords in kr_decl_word_sets):
                    return False
            return _is_valid_fn_prefix(_line_decl_prefix(scan, w_start))
        if scan[j] == ")":
            if kr_decl_word_sets is not None:
                return False
            # Function returning a function pointer: `int (*fn(int))(int) {`
            inner_open = _match_back(scan, j, "(", ")")
            return inner_open >= 0 and "*" in scan[inner_open:j]
        return False


def _top_level_fn_body_spans(active: str) -> list[tuple[int, int]]:
    """Return sorted, non-overlapping ``(body_open, body_close)`` offsets of top-level function bodies.

    Ignores ``extern "C" { ... }`` linkage wrappers and preprocessor directive bodies
    (incl. ``\\`` continuations), and tracks ``#if/#elif/#else/#endif`` branch brace-depth
    restoration so conditional ``{`` inside functions remain balanced.
    """
    scan = _blank_pp_directives(active)
    lines = _split_lines_nl(active)
    spans: list[tuple[int, int]] = []
    depth = 0
    extern_c_depth = 0
    cur_body_open: int | None = None
    # pp_stack entries:
    # [entry_depth, entry_body, best_depth, best_body, best_span_idx, entry_closed, branch_start_body]
    pp_stack: list[list[Any]] = []

    offset = 0
    i, n = 0, len(lines)
    while i < n:
        ln = lines[i]
        if ln.lstrip(" \t\f\v").startswith("#"):
            j = i
            while lines[j].rstrip("\r\n").endswith("\\") and j + 1 < n:
                j += 1
            group = lines[i : j + 1]
            joined = "".join(
                re.sub(r"\\\r?\n$", "", p) if idx < len(group) - 1 else p.rstrip("\r\n")
                for idx, p in enumerate(group)
            )
            m = re.match(r"^[ \t\f\v]*#[ \t]*([A-Za-z_]\w*)", joined)
            kw = m.group(1) if m else ""
            if kw in ("if", "ifdef", "ifndef"):
                pp_stack.append([depth, cur_body_open, None, None, None, False, cur_body_open])
            elif kw in ("elif", "elifdef", "elifndef", "else"):
                if pp_stack:
                    (
                        entry_depth,
                        entry_body,
                        best_depth,
                        _best_body,
                        _best_span_idx,
                        entry_closed,
                        branch_start_body,
                    ) = pp_stack[-1]
                    tent_idx: int | None = None
                    if (
                        cur_body_open is not None
                        and cur_body_open != entry_body
                        and (cur_body_open != branch_start_body or re.search(r"[^\s#]", scan[cur_body_open:offset]))
                    ):
                        spans.append((cur_body_open, offset))
                        tent_idx = len(spans) - 1
                    if entry_body is not None and cur_body_open != entry_body:
                        entry_closed = True
                        pp_stack[-1][5] = True
                    if best_depth is None or depth != entry_depth:
                        pp_stack[-1][2] = depth
                        pp_stack[-1][3] = cur_body_open
                        pp_stack[-1][4] = tent_idx
                    depth = entry_depth
                    cur_body_open = offset if (entry_body is not None and entry_closed) else entry_body
                    pp_stack[-1][6] = cur_body_open
            elif kw == "endif" and pp_stack:
                entry_depth, entry_body, best_depth, best_body, best_span_idx, entry_closed, _bsb = pp_stack.pop()
                if best_depth is not None and depth == entry_depth and best_depth != entry_depth:
                    depth = best_depth
                    if best_body is None:
                        cur_body_open = None
                    elif best_body == entry_body:
                        cur_body_open = offset if entry_closed else entry_body
                    elif (
                        best_span_idx is not None
                        and best_span_idx == len(spans) - 1
                        and spans[best_span_idx][0] == best_body
                        and not re.search(r"[^\s#]", scan[spans[best_span_idx][1] : offset])
                    ):
                        spans.pop()
                        cur_body_open = best_body
                    else:
                        cur_body_open = offset
            for part in group:
                offset += len(part)
            i = j + 1
            continue

        line_len = len(ln)
        for rel in range(line_len):
            ch = ln[rel]
            pos = offset + rel
            if ch == "{":
                if depth == 0 and _is_extern_c_open(scan, pos):
                    extern_c_depth += 1
                    continue
                if depth == 0:
                    cur_body_open = pos if _is_fn_body_open(scan, pos) else None
                depth += 1
            elif ch == "}":
                if depth == 0:
                    if extern_c_depth > 0:
                        extern_c_depth -= 1
                    continue
                depth -= 1
                if depth == 0 and cur_body_open is not None:
                    spans.append((cur_body_open, pos))
                    cur_body_open = None
        offset += line_len
        i += 1
    return spans


def _in_spans(pos: int, spans: list[tuple[int, int]]) -> bool:
    """Return True if ``pos`` lies strictly inside any ``(open_pos, close_pos)`` span."""
    lo, hi = 0, len(spans) - 1
    while lo <= hi:
        mid = (lo + hi) // 2
        a, b = spans[mid]
        if pos <= a:
            hi = mid - 1
        elif pos >= b:
            lo = mid + 1
        else:
            return True
    return False


def _block_comment_spans(src: str) -> list[tuple[int, int]]:
    """Return sorted, non-overlapping ``(start, end)`` spans of all ``/* ... */`` comments in ``src``."""
    spans: list[tuple[int, int]] = []
    i, n = 0, len(src)
    while i < n:
        c = src[i]
        nxt = src[i + 1] if i + 1 < n else ""
        if c == "/" and nxt == "*":
            j = src.find("*/", i + 2)
            j = n if j == -1 else j + 2
            spans.append((i, j))
            i = j
        elif c == "/" and nxt == "/":
            j = i
            while j < n:
                nl = src.find("\n", j)
                if nl == -1:
                    j = n
                    break
                before_nl = nl - 1
                if before_nl >= j and src[before_nl] == "\r":
                    before_nl -= 1
                if before_nl >= j and src[before_nl] == "\\":
                    j = nl + 1
                else:
                    j = nl + 1
                    break
            i = j
        elif c in "\"'":
            j = i + 1
            while j < n and src[j] != c:
                j += 2 if src[j] == "\\" else 1
            i = min(j + 1, n)
        else:
            i += 1
    return spans


def _enclosing_block_comment(
    c_spans: list[tuple[int, int]], pos: int
) -> tuple[int, int] | None:
    """Return ``(start, end)`` if ``pos`` lies strictly inside a ``/* ... */`` comment."""
    lo, hi = 0, len(c_spans) - 1
    while lo <= hi:
        mid = (lo + hi) // 2
        a, b = c_spans[mid]
        if pos <= a:
            hi = mid - 1
        elif pos >= b:
            lo = mid + 1
        else:
            return a, b
    return None


def _walk_back_decl_header(
    src: str,
    masked: str,
    active: str,
    scan: str,
    pp_lines: set[int],
    c_spans: list[tuple[int, int]],
    lines: list[str],
    mlines: list[str],
    alines: list[str],
    line_offsets: list[int],
    pos: int,
    *,
    include_leading_comments: bool = False,
) -> int:
    """Return the byte offset in ``src`` where the declaration header of ``pos`` begins.

    - Steps cleanly across mid-header ``//`` (incl. ``\\`` continuations) and ``/* ... */``
      comments, including blank lines strictly inside an open ``/* ... */`` block.
    - Stops at real blank lines outside comments, preprocessor lines, dead ``#if 0`` lines,
      and ``;``/``}``/``{`` terminators.
    - Never splits a multi-line ``/* ... */`` comment starting after ``;``/``}``/``{`` or ``#...``:
      when ``include_leading_comments=True`` (`extract_function`), starts at ``c_start``
      (after ``;``/``}``/``{``) or ``c_end`` (after ``#...``); when ``False``
      (`parse_c_signature`, `rename_exported`, `extract_decl` Form 1), advances to ``c_end``
      when no header qualifier precedes the comment.
    """
    li = bisect.bisect_right(line_offsets, pos) - 1
    line_before = scan[line_offsets[li] : pos]
    same_line_sep = max(line_before.rfind(";"), line_before.rfind("}"), line_before.rfind("{"))
    if same_line_sep != -1:
        off = line_offsets[li] + same_line_sep + 1
        while off < pos and src[off] in " \t\f\v":
            off += 1
        return off

    def _line_is_comment_or_in_block(idx: int) -> bool:
        if idx < 0 or idx in pp_lines:
            return False
        if mlines[idx].strip() != "":
            return False
        if lines[idx].strip():
            return True
        return _enclosing_block_comment(c_spans, line_offsets[idx]) is not None

    def _has_preceding_header_code(from_idx: int) -> bool:
        look = from_idx
        while look >= 0:
            if look in pp_lines:
                return False
            if _line_is_comment_or_in_block(look):
                enc_l = _enclosing_block_comment(c_spans, line_offsets[look])
                if enc_l is not None:
                    c_li = bisect.bisect_right(line_offsets, enc_l[0]) - 1
                    if c_li in pp_lines:
                        return False
                    before_l = active[line_offsets[c_li] : enc_l[0]].rstrip()
                    if before_l:
                        return not before_l.lstrip().startswith("#") and not before_l.endswith((";", "}", "{"))
                    look = c_li - 1
                    continue
                look -= 1
                continue
            a = alines[look].rstrip()
            if not a.strip():
                return False
            return not (a.lstrip().startswith("#") or a.endswith((";", "}", "{")))
        return False

    start = li
    while start > 0:
        cur_off = line_offsets[start]
        enc = _enclosing_block_comment(c_spans, cur_off)
        if enc is not None:
            c_start, c_end = enc
            c_li = bisect.bisect_right(line_offsets, c_start) - 1
            if c_li in pp_lines:
                off = c_end
                while off < pos and src[off] in " \t\r\n\f\v":
                    off += 1
                return off
            before_c = active[line_offsets[c_li] : c_start].rstrip()
            if before_c:
                if before_c.lstrip().startswith("#") or before_c.endswith((";", "}", "{")):
                    if include_leading_comments:
                        return c_start
                    off = c_end
                    while off < pos and src[off] in " \t\r\n\f\v":
                        off += 1
                    return off
                # Header qualifiers precede `/*` on c_li
                start = c_li
                continue
            if include_leading_comments or _has_preceding_header_code(c_li - 1):
                start = c_li
                continue
            off = c_end
            while off < pos and src[off] in " \t\r\n\f\v":
                off += 1
            return off

        prev_idx = start - 1
        if prev_idx in pp_lines:
            break
        prev_a = alines[prev_idx].rstrip()
        prev_m = mlines[prev_idx].rstrip()
        prev_r = lines[prev_idx].strip()
        if not prev_r:
            break
        if prev_a.lstrip().startswith("#"):
            break
        if prev_m.strip() == "":
            if include_leading_comments or _has_preceding_header_code(prev_idx):
                start -= 1
                continue
            break
        if prev_a.strip() == "":
            break
        if prev_a.endswith((";", "}", "{")):
            break
        start -= 1

    hdr_start = line_offsets[start]
    m_hdr = scan[hdr_start:pos]
    last_sep = max(m_hdr.rfind(";"), m_hdr.rfind("}"), m_hdr.rfind("{"))
    if last_sep != -1:
        hdr_start += last_sep + 1
        while hdr_start < pos and src[hdr_start] in " \t\f\v":
            hdr_start += 1
    return hdr_start


def extract_macro(src: str, name: str, *, occurrence: int = 1, skip_if0: bool = True) -> str:
    if occurrence < 1:
        raise ValueError(f"occurrence must be >= 1, got {occurrence}")
    masked = mask_c(src)
    active = mask_dead_if0(masked) if skip_if0 else masked
    pat = re.compile(rf"^[ \t\f\v]*#[ \t]*define[ \t]+{re.escape(name)}(?![A-Za-z0-9_])", re.M)
    found = 0
    for m in pat.finditer(active):
        found += 1
        if found != occurrence:
            continue
        end = m.end()
        while True:
            eol = src.find("\n", end)
            eol = len(src) if eol == -1 else eol
            line = src[end:eol]
            if line.rstrip().endswith("\\") and eol < len(src):
                end = eol + 1
            else:
                end = eol
                break
        hash_pos = active.find("#", m.start())
        start_pos = hash_pos if (hash_pos != -1 and src[m.start() : hash_pos].strip()) else m.start()
        text = src[start_pos:end].rstrip() + "\n"
        return re.sub(r"[ \t]+\\\n", " \\\n", text)
    raise KeyError(f"macro {name!r} (occurrence={occurrence}) not found (found {found})")


def extract_function(src: str, name: str, *, occurrence: int = 1, skip_if0: bool = True) -> str:
    if occurrence < 1:
        raise ValueError(f"occurrence must be >= 1, got {occurrence}")
    masked = mask_c(src)
    active = mask_dead_if0(masked) if skip_if0 else masked
    scan = _blank_pp_directives(active)
    fn_body_spans = _top_level_fn_body_spans(active)
    body_close_map = {
        a: b
        for a, b in fn_body_spans
        if a < len(scan) and b < len(scan) and scan[a] == "{" and scan[b] == "}"
    }
    pp_lines = _pp_directive_line_indices(active)
    c_spans = _block_comment_spans(src)
    pat = re.compile(rf"(?<![A-Za-z0-9_.>]){re.escape(name)}\s*\(")
    lines = src.split("\n")
    mlines = masked.split("\n")
    alines = active.split("\n")
    line_offsets = _line_offsets(lines)
    found = 0
    for m in pat.finditer(scan):
        if _in_spans(m.start(), fn_body_spans):
            continue
        if not _is_valid_fn_prefix(_line_decl_prefix(scan, m.start())):
            continue
        try:
            close = _match(scan, m.end() - 1, "(", ")")
        except ValueError:
            continue
        k = _skip_trailing_attrs(scan, close + 1)
        if k >= len(scan) or scan[k] != "{":
            continue
        if k in body_close_map:
            end = body_close_map[k] + 1
        else:
            try:
                end = _match(scan, k, "{", "}") + 1
            except ValueError:
                continue
        found += 1
        if found != occurrence:
            continue
        offset = _walk_back_decl_header(
            src,
            masked,
            active,
            scan,
            pp_lines,
            c_spans,
            lines,
            mlines,
            alines,
            line_offsets,
            m.start(),
            include_leading_comments=True,
        )
        return src[offset:end].rstrip() + "\n"
    raise KeyError(f"function {name!r} (occurrence={occurrence}) not found (found {found})")


def _extract_enum_names(body: str) -> set[str]:
    clean = re.sub(r"^[ \t\f\v]*#[^\n]*", "", body, flags=re.M)
    names: set[str] = set()
    for part in _split_top_level(clean, ","):
        m = re.match(r"^\s*([A-Za-z_]\w*)", part)
        if m:
            names.add(m.group(1))
    return names


def _strip_attributes(text: str) -> str:
    s = text
    while True:
        m = re.search(r"\b__attribute(?:__)?\s*\(", s)
        if not m:
            return s
        try:
            close = _match(s, m.end() - 1, "(", ")")
        except ValueError:
            return s
        s = s[: m.start()] + " " + s[close + 1 :]


def extract_decl(src: str, name: str, *, occurrence: int = 1, skip_if0: bool = True) -> str:
    """Extract a C declaration (variable/table, struct/union/enum, typedef, or enum constant).

    Uses local-anchor scanning (immune to ``extern "C" {`` wrappers) across 4 forms:
      1. Initialized variables / ``static const`` tables (``=`` not ``==``)
      2. Named ``struct``/``union``/``enum`` definitions (``struct TAG { ... };``)
      3. ``typedef ... ;`` (braced, array, function-pointer, or typedef-enum member)
      4. Unnamed or named ``enum { ... };`` matched by an enumerator identifier
    """
    if occurrence < 1:
        raise ValueError(f"occurrence must be >= 1, got {occurrence}")
    m_kw = re.fullmatch(r"\s*(struct|union|enum|typedef)\s+([A-Za-z_]\w*)\s*", name)
    if m_kw:
        kw_hint: str | None = m_kw.group(1)
        sym = m_kw.group(2)
    else:
        kw_hint = None
        sym = name.strip()
    if not re.fullmatch(r"[A-Za-z_]\w*", sym):
        raise ValueError(f"invalid declaration name {name!r}")

    masked = mask_c(src)
    active = mask_dead_if0(masked) if skip_if0 else masked
    scan = _blank_pp_directives(active)
    fn_body_spans = _top_level_fn_body_spans(active)
    pp_lines = _pp_directive_line_indices(active)
    c_spans = _block_comment_spans(src)
    lines = src.split("\n")
    mlines = masked.split("\n")
    alines = active.split("\n")
    line_offsets = _line_offsets(lines)

    spans: list[tuple[int, int]] = []

    # Form 1: Initialized variable / static const table (`=` not `==`)
    if kw_hint is None:
        pat1 = re.compile(
            rf"(?<![A-Za-z0-9_.>]){re.escape(sym)}\b"
            r"(?:\s*\[[^\]]*\])*"
            r"(?:\s*__attribute(?:__)?\s*\(\((?:[^()]|\([^()]*\))*\)\))*"
            r"\s*="
        )
        for m in pat1.finditer(scan):
            if m.end() < len(scan) and scan[m.end()] == "=":
                continue
            if _in_spans(m.start(), fn_body_spans):
                continue
            start_off = _walk_back_decl_header(
                src,
                masked,
                active,
                scan,
                pp_lines,
                c_spans,
                lines,
                mlines,
                alines,
                line_offsets,
                m.start(),
                include_leading_comments=False,
            )
            full_prefix = _strip_attributes(scan[start_off : m.start()]).strip()
            if not full_prefix or not re.fullmatch(r"[A-Za-z_][\w\s\*]*", full_prefix):
                continue
            p_words = set(re.findall(r"[A-Za-z_]\w*", full_prefix))
            if p_words & _FN_PREFIX_FORBIDDEN_WORDS:
                continue
            try:
                end = _scan_to_semicolon(scan, m.end())
            except ValueError:
                continue
            spans.append((start_off, end))

    # Form 2: Named struct / union / enum definition
    if kw_hint in (None, "struct", "union", "enum"):
        kw_pat = kw_hint if kw_hint else r"(?:struct|union|enum)"
        pat2 = re.compile(rf"(?<![A-Za-z0-9_]){kw_pat}\s+{re.escape(sym)}\s*\{{")
        for m in pat2.finditer(scan):
            if _in_spans(m.start(), fn_body_spans):
                continue
            lookback = scan[max(0, m.start() - 64) : m.start()]
            if re.search(r"(?<![A-Za-z0-9_])typedef\s*$", lookback):
                continue
            open_brace = m.end() - 1
            try:
                end = _scan_to_semicolon(scan, open_brace)
            except ValueError:
                continue
            ls = scan.rfind("\n", 0, m.start()) + 1
            start_off = ls if not src[ls : m.start()].strip() else m.start()
            spans.append((start_off, end))

    # Form 3: typedef ... ;
    if kw_hint in (None, "typedef", "struct", "union", "enum"):
        for m in re.finditer(r"(?<![A-Za-z0-9_])typedef\b", scan):
            if _in_spans(m.start(), fn_body_spans):
                continue
            ls = scan.rfind("\n", 0, m.start()) + 1
            before = scan[ls : m.start()].strip()
            if before and not before.endswith((";", "}", "{")):
                continue
            try:
                end = _scan_to_semicolon(scan, m.end())
            except ValueError:
                continue
            decl_active = scan[m.start() : end]
            collapsed = _collapse_braces(decl_active)
            matched = False
            if kw_hint in ("struct", "union", "enum"):
                if re.search(rf"\btypedef\s+{kw_hint}\s+{re.escape(sym)}\s*\{{", collapsed):
                    matched = True
                elif kw_hint == "enum" and re.match(r"typedef\s+enum(?:\s+[A-Za-z_]\w*)?\s*\{", decl_active):
                    ob = decl_active.find("{")
                    try:
                        cb = _match(decl_active, ob, "{", "}")
                        matched = sym in _extract_enum_names(decl_active[ob + 1 : cb])
                    except ValueError:
                        matched = False
            else:
                if re.search(rf"\btypedef\s+(?:struct|union|enum)\s+{re.escape(sym)}\s*\{{", collapsed) or re.search(
                    rf"\(\s*\*+\s*(?:(?:const|volatile|restrict|__restrict__?)\s+)*{re.escape(sym)}\s*\)",
                    collapsed,
                ):
                    matched = True
                else:
                    body_no_kw = re.sub(r"^typedef\b", "", collapsed).rstrip("; \t\r\n")
                    for part in _split_top_level(body_no_kw, ","):
                        cleaned = _strip_attributes(part).strip()
                        cleaned = re.sub(r"(?:\s*\[[^\]]*\])+\s*$", "", cleaned).strip()
                        m_id = re.search(r"([A-Za-z_]\w*)\s*$", cleaned)
                        if m_id and m_id.group(1) == sym:
                            matched = True
                            break
                if not matched and re.match(r"typedef\s+enum(?:\s+[A-Za-z_]\w*)?\s*\{", decl_active):
                    ob = decl_active.find("{")
                    try:
                        cb = _match(decl_active, ob, "{", "}")
                        matched = sym in _extract_enum_names(decl_active[ob + 1 : cb])
                    except ValueError:
                        matched = False
            if matched:
                start_off = ls if not src[ls : m.start()].strip() else m.start()
                spans.append((start_off, end))

    # Form 4: Unnamed or named enum { ... }; matched by enumerator name
    if kw_hint in (None, "enum"):
        for m in re.finditer(r"(?<![A-Za-z0-9_])enum(?:\s+[A-Za-z_]\w*)?\s*\{", scan):
            if _in_spans(m.start(), fn_body_spans):
                continue
            lookback = scan[max(0, m.start() - 64) : m.start()]
            if re.search(r"(?<![A-Za-z0-9_])typedef\s*$", lookback):
                continue
            open_brace = m.end() - 1
            try:
                close_brace = _match(scan, open_brace, "{", "}")
                end = _scan_to_semicolon(scan, open_brace)
            except ValueError:
                continue
            if sym in _extract_enum_names(scan[open_brace + 1 : close_brace]):
                ls = scan.rfind("\n", 0, m.start()) + 1
                start_off = ls if not src[ls : m.start()].strip() else m.start()
                spans.append((start_off, end))

    # Deduplicate and drop spans strictly contained in a larger matched span
    uniq_spans = sorted(set(spans))
    filtered: list[tuple[int, int]] = []
    for a, b in uniq_spans:
        if any(a >= outer_a and b <= outer_b and (a, b) != (outer_a, outer_b) for outer_a, outer_b in uniq_spans):
            continue
        filtered.append((a, b))

    if len(filtered) < occurrence:
        raise KeyError(f"declaration {name!r} (occurrence={occurrence}) not found (found {len(filtered)})")
    a, b = filtered[occurrence - 1]
    return src[a:b].rstrip() + "\n"


def _extract_pp_defines(text: str, *, skip_if0: bool = True) -> str:
    """Extract only active ``#define`` and ``#undef`` lines (never ``#include``)."""
    active = mask_dead_if0(mask_c(text)) if skip_if0 else mask_c(text)
    raw_lines = _split_lines_nl(text)
    act_lines = _split_lines_nl(active)
    out: list[str] = []
    i, n = 0, len(act_lines)
    while i < n:
        ln = act_lines[i]
        m = re.match(r"^[ \t\f\v]*#[ \t]*(define|undef)\b", ln)
        if m:
            j = i
            while raw_lines[j].rstrip("\r\n").endswith("\\") and j + 1 < n:
                j += 1
            hash_col = ln.find("#")
            first_raw = raw_lines[i]
            if hash_col > 0 and first_raw[:hash_col].strip():
                first_raw = first_raw[hash_col:]
            out.append(first_raw)
            out.extend(raw_lines[i + 1 : j + 1])
            i = j + 1
        else:
            i += 1
    return "".join(out)


def _format_expanded_c(raw: str) -> str:
    """Break collapsed single-line ``clang -E -P`` output into multi-line C."""
    masked = mask_c(raw)
    out: list[str] = []
    paren = 0
    brace = 0
    for i, ch in enumerate(raw):
        mch = masked[i]
        if mch == "(":
            paren += 1
            out.append(ch)
        elif mch == ")":
            paren = max(0, paren - 1)
            out.append(ch)
        elif mch == "{":
            brace += 1
            out.append("{\n")
        elif mch == "}":
            brace = max(0, brace - 1)
            out.append("\n}\n\n" if brace == 0 else "\n}\n")
        elif mch == ";" and paren == 0:
            out.append(";\n")
        else:
            out.append(ch)
    formatted = "\n".join(ln.strip() for ln in "".join(out).split("\n"))
    formatted = re.sub(r"\n{3,}", "\n\n", formatted)
    return formatted.strip() + "\n"


def expand_macro_functions(
    src: str,
    *,
    call: str,
    funcs: list[str],
    macros: list[str] | None = None,
    prior_defs: str = "",
) -> list[tuple[str, str]]:
    """Expand a macro invocation with ``clang -E -P -nostdinc`` on stdin and extract ``funcs``."""
    if not isinstance(call, str) or not call.strip():
        raise ValueError("macro_fn requires a non-empty 'call' (or 'invoke') string")
    if not isinstance(funcs, list) or not funcs:
        raise ValueError("macro_fn requires a non-empty 'funcs' list")

    parts: list[str] = []
    prior_pp = _extract_pp_defines(prior_defs)
    if prior_pp:
        parts.append(prior_pp)
    if macros:
        for mname in macros:
            parts.append(extract_macro(src, mname))
    else:
        src_pp = _extract_pp_defines(src)
        if src_pp:
            parts.append(src_pp)
    parts.append(call.strip() + "\n")
    pp_input = "\n".join(parts)

    clang = os.environ.get("OBF_RE_RL_CLANG") or shutil.which("clang") or "clang"
    proc = subprocess.run(
        [clang, "-E", "-P", "-nostdinc", "-std=gnu11", "-w", "-x", "c", "-"],
        input=pp_input,
        text=True,
        capture_output=True,
        timeout=15.0,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"macro_fn preprocessing failed: {proc.stderr[-1000:]}")
    formatted = _format_expanded_c(proc.stdout)
    return [(fn_name, extract_function(formatted, fn_name, occurrence=1, skip_if0=False)) for fn_name in funcs]


def _apply_replacements(text: str, replacements: list[Any] | None, *, ctx: str = "") -> str:
    """Apply auditable exact-match ``[[old, new], ...]`` replacements (strict ``count == 1``)."""
    if not replacements:
        return text
    if not isinstance(replacements, list):
        raise ValueError(f"replace in {ctx}: expected list of [old, new] pairs")
    for pair in replacements:
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            raise ValueError(f"replace in {ctx}: expected [old, new] pair, got {pair!r}")
        old, new = pair
        if not isinstance(old, str) or not isinstance(new, str) or not old:
            raise ValueError(f"replace in {ctx}: old/new must be strings with non-empty old, got {pair!r}")
        count = text.count(old)
        if count != 1:
            raise ValueError(f"replace in {ctx}: expected exactly 1 match for {old!r}, found {count}")
        text = text.replace(old, new, 1)
    return text


# ---------------------------------------------------------------------------
# C signature parsing & baselines.py-safe export renaming
# ---------------------------------------------------------------------------


def _strip_fn_qualifiers(
    header: str,
    *,
    keep_static: bool = False,
    extra_qualifiers: set[str] | frozenset[str] | None = None,
) -> str:
    """Strip API/visibility/inline/storage macros & attributes, unwrapping ``CJSON_PUBLIC(T)``."""
    s = header
    while True:
        m = re.search(r"\bCJSON_PUBLIC\s*\(", s)
        if not m:
            break
        try:
            close = _match(s, m.end() - 1, "(", ")")
        except ValueError:
            break
        inner = s[m.end() : close].strip()
        s = s[: m.start()] + " " + inner + " " + s[close + 1 :]
    s = _strip_attributes(s)
    tokens = list(_FN_STRIP_QUALIFIERS)
    if not keep_static:
        tokens.append("static")
    if extra_qualifiers:
        for q in sorted(extra_qualifiers):
            if q and q not in tokens:
                tokens.append(q)
    s = re.sub(r"\b(?:" + "|".join(re.escape(t) for t in tokens) + r")\b", " ", s)
    return re.sub(r"[ \t]+", " ", s).strip()


def _collect_static_linkage_macros(defs_text: str) -> set[str]:
    """Collect macro names defined in ``defs_text`` whose expansion implies ``static`` linkage."""
    active = mask_dead_if0(mask_c(defs_text))
    lines = _split_lines_nl(active)
    defines: dict[str, str] = {}
    i, n = 0, len(lines)
    while i < n:
        ln = lines[i]
        if ln.lstrip(" \t\f\v").startswith("#"):
            j = i
            while lines[j].rstrip("\r\n").endswith("\\") and j + 1 < n:
                j += 1
            group = lines[i : j + 1]
            joined = "".join(
                re.sub(r"\\\r?\n$", "", p) if idx < len(group) - 1 else p.rstrip("\r\n")
                for idx, p in enumerate(group)
            )
            m_def = re.match(r"^[ \t\f\v]*#[ \t]*define[ \t]+([A-Za-z_]\w*)(?:\([^)]*\))?(.*)$", joined, re.S)
            if m_def:
                defines[m_def.group(1)] = m_def.group(2)
            else:
                m_undef = re.match(r"^[ \t\f\v]*#[ \t]*undef[ \t]+([A-Za-z_]\w*)\b", joined)
                if m_undef:
                    defines.pop(m_undef.group(1), None)
            i = j + 1
        else:
            i += 1

    known: set[str] = {"static", *_STATIC_LINKAGE_MACROS}
    discovered: set[str] = set()
    changed = True
    while changed:
        changed = False
        pat = re.compile(r"\b(?:" + "|".join(re.escape(t) for t in sorted(known)) + r")\b")
        for name, body in defines.items():
            if name not in known and pat.search(body):
                known.add(name)
                discovered.add(name)
                changed = True
    return discovered


def _parse_single_param(p: str, idx: int) -> tuple[str, str]:
    p = p.strip()
    if p == "...":
        return p, ""
    m_fp = re.search(
        r"\(\s*\*+\s*(?:(?:const|volatile|restrict|__restrict__?)\s+)*([A-Za-z_]\w*)\s*\)",
        p,
    )
    if m_fp:
        return p, m_fp.group(1)
    m_fp_anon = re.search(
        r"(\(\s*\*+\s*(?:(?:const|volatile|restrict|__restrict__?)\s+)*)\)",
        p,
    )
    if m_fp_anon:
        pname = f"_arg{idx}"
        return p[: m_fp_anon.end(1)] + pname + p[m_fp_anon.end(1) :], pname
    m_arr = re.search(r"((?:\s*\[[^\]]*\])+)\s*$", p)
    arr_suffix = m_arr.group(1).lstrip() if m_arr else ""
    base = p[: m_arr.start()].rstrip() if m_arr else p.rstrip()
    if "*" in base:
        after_star = base.rsplit("*", 1)[1].strip()
        words = re.findall(r"[A-Za-z_]\w*", after_star)
        if words and words[-1] not in _C_TYPE_KEYWORDS:
            return p, words[-1]
        pname = f"_arg{idx}"
        sep = "" if base.endswith("*") else " "
        return f"{base}{sep}{pname}{arr_suffix}", pname
    words = re.findall(r"[A-Za-z_]\w*", base)
    non_qual = [w for w in words if w not in _C_PARAM_QUALIFIERS]
    if (
        len(non_qual) >= 2
        and words[-1] not in _C_TYPE_KEYWORDS
        and not (len(non_qual) == 2 and non_qual[0] in ("struct", "union", "enum"))
    ):
        return p, words[-1]
    pname = f"_arg{idx}"
    return f"{base} {pname}{arr_suffix}", pname


def _format_return_decl(ret: str, fn_and_params: str) -> str:
    ret_clean = ret.strip()
    if not ret_clean:
        return fn_and_params
    if ret_clean.endswith("*"):
        return f"{ret_clean}{fn_and_params}"
    return f"{ret_clean} {fn_and_params}"


def _build_forwarding_wrapper(orig_name: str, ret: str, params_str: str, arg_names: list[str]) -> str:
    call = f"{orig_name}({', '.join(arg_names)})"
    sig = _format_return_decl(ret, f"target_fn({params_str})")
    if ret.strip() == "void":
        return f"{sig} {{ {call}; }}\n"
    return f"{sig} {{ return {call}; }}\n"


def parse_c_signature(
    text: str,
    fn_name: str,
    *,
    extra_qualifiers: set[str] | frozenset[str] | None = None,
) -> tuple[str, str, list[str]]:
    """Parse ``(return_type, params_str, arg_names)`` for a C prototype or definition."""
    masked = mask_c(text)
    scan = _blank_pp_directives(masked)
    fn_body_spans = _top_level_fn_body_spans(masked)
    pp_lines = _pp_directive_line_indices(masked)
    c_spans = _block_comment_spans(text)
    pat = re.compile(rf"(?<![A-Za-z0-9_.>]){re.escape(fn_name)}\s*\(")
    lines = text.split("\n")
    mlines = masked.split("\n")
    line_offsets = _line_offsets(lines)
    for m in pat.finditer(scan):
        if _in_spans(m.start(), fn_body_spans):
            continue
        if not _is_valid_fn_prefix(_line_decl_prefix(scan, m.start())):
            continue
        try:
            close = _match(scan, m.end() - 1, "(", ")")
        except ValueError:
            continue
        k = _skip_trailing_attrs(scan, close + 1)
        if k >= len(scan) or scan[k] not in ("{", ";"):
            continue

        # Walk back to capture full multi-line return type (stepping across comments)
        start_off = _walk_back_decl_header(
            text,
            masked,
            masked,
            scan,
            pp_lines,
            c_spans,
            lines,
            mlines,
            mlines,
            line_offsets,
            m.start(),
            include_leading_comments=False,
        )
        raw_ret_clean = scan[start_off : m.start()]
        for sep_ch in (";", "}", "{"):
            if sep_ch in raw_ret_clean:
                raw_ret_clean = raw_ret_clean.rsplit(sep_ch, 1)[1]
        ret = re.sub(
            r"\s+",
            " ",
            _strip_fn_qualifiers(raw_ret_clean, keep_static=False, extra_qualifiers=extra_qualifiers),
        ).strip()

        raw_params = strip_comments(text[m.end() : close])
        clean_params = re.sub(r"\s+", " ", raw_params).strip()
        if not clean_params or clean_params == "void":
            return ret, "void", []
        param_decls: list[str] = []
        arg_names: list[str] = []
        for idx, raw_p in enumerate(_split_top_level(clean_params, ",")):
            p_decl, p_name = _parse_single_param(raw_p, idx)
            param_decls.append(p_decl)
            if p_name:
                arg_names.append(p_name)
        return ret, ", ".join(param_decls), arg_names
    raise KeyError(f"signature for {fn_name!r} not found")


def _split_leading_comments(head: str) -> tuple[str, str]:
    """Split ``head`` into preserved leading comments and the C declaration header."""
    masked_head = mask_c(head)
    idx = 0
    n = len(masked_head)
    while idx < n and masked_head[idx].isspace():
        idx += 1
    if idx == 0:
        return "", head
    leading = head[:idx]
    decl = head[idx:]
    if leading.strip():
        leading = leading.rstrip(" \t")
        if not leading.endswith("\n"):
            leading += "\n"
    else:
        leading = ""
    return leading, decl


def rename_exported(
    code: str,
    name: str,
    *,
    abi_header: str | None = None,
    recursive: bool | None = None,
    emit_wrapper: bool = True,
    extra_qualifiers: set[str] | frozenset[str] | None = None,
) -> str:
    """Rename exported ``name`` to ``target_fn`` (Strategy A wrapper when recursive)."""
    masked = mask_c(code)
    scan = _blank_pp_directives(masked)
    fn_body_spans = _top_level_fn_body_spans(masked)
    pp_lines = _pp_directive_line_indices(masked)
    c_spans = _block_comment_spans(code)
    pat = re.compile(rf"(?<![A-Za-z0-9_.>]){re.escape(name)}\s*\(")
    all_matches = list(pat.finditer(scan))
    def_m: re.Match[str] | None = None
    def_close: int | None = None
    def_brace: int | None = None
    proto_matches: list[tuple[re.Match[str], int, int]] = []
    proto_starts: set[int] = set()
    for m in all_matches:
        if _in_spans(m.start(), fn_body_spans):
            continue
        if not _is_valid_fn_prefix(_line_decl_prefix(scan, m.start())):
            continue
        try:
            close = _match(scan, m.end() - 1, "(", ")")
        except ValueError:
            continue
        k = _skip_trailing_attrs(scan, close + 1)
        if k < len(scan) and scan[k] == "{" and def_m is None:
            def_m = m
            def_close = close
            def_brace = k
        elif k < len(scan) and scan[k] == ";":
            proto_matches.append((m, close, k))
            proto_starts.add(m.start())
    if def_m is None:
        if not all_matches:
            raise KeyError(name)
        def_m = all_matches[0]
        proto_matches = [(pm, pc, ps) for pm, pc, ps in proto_matches if pm.start() != def_m.start()]
        proto_starts.discard(def_m.start())

    ref_matches = [m for m in all_matches if m.start() != def_m.start() and m.start() not in proto_starts]
    is_recursive = recursive if recursive is not None else bool(ref_matches)

    lines = code.split("\n")
    mlines = masked.split("\n")
    line_offsets = _line_offsets(lines)
    use_static = is_recursive and name != "target_fn"
    edits: list[tuple[int, int, str]] = []

    def _build_hdr_edit(m_obj: re.Match[str], target_name: str, make_static: bool) -> tuple[int, int, str]:
        hdr_start = _walk_back_decl_header(
            code,
            masked,
            masked,
            scan,
            pp_lines,
            c_spans,
            lines,
            mlines,
            mlines,
            line_offsets,
            m_obj.start(),
            include_leading_comments=False,
        )
        fn_head = code[hdr_start : m_obj.start()]
        leading_comments, decl_head = _split_leading_comments(fn_head)
        decl_no_comments = mask_c(decl_head)
        clean_ret = re.sub(
            r"\s+",
            " ",
            _strip_fn_qualifiers(decl_no_comments, keep_static=False, extra_qualifiers=extra_qualifiers),
        ).strip()
        prefix_nl = "\n" if (hdr_start > 0 and code[hdr_start - 1] != "\n") else ""
        if make_static:
            sig = _format_return_decl(f"static {clean_ret}" if clean_ret else "static", f"{target_name}(")
        else:
            sig = _format_return_decl(clean_ret, f"{target_name}(")
        return (hdr_start, m_obj.end(), f"{prefix_nl}{leading_comments}{sig}")

    for pm, p_close, p_semi in proto_matches:
        if is_recursive:
            edits.append(_build_hdr_edit(pm, name if use_static else "target_fn", use_static))
            if "__attribute" in code[p_close + 1 : p_semi]:
                edits.append((p_close + 1, p_semi, ""))
        else:
            p_hdr_start = _walk_back_decl_header(
                code,
                masked,
                masked,
                scan,
                pp_lines,
                c_spans,
                lines,
                mlines,
                mlines,
                line_offsets,
                pm.start(),
                include_leading_comments=False,
            )
            del_end = p_semi + 1
            if p_hdr_start == 0 or code[p_hdr_start - 1] == "\n":
                trail_m = re.match(r"[ \t\r]*\n", code[del_end:])
                if trail_m:
                    del_end += trail_m.end()
            edits.append((p_hdr_start, del_end, ""))

    edits.append(_build_hdr_edit(def_m, name if use_static else "target_fn", use_static))
    if def_close is not None and def_brace is not None and "__attribute" in code[def_close + 1 : def_brace]:
        edits.append((def_close + 1, def_brace, " "))

    out_code = code
    for a, b, repl in sorted(edits, key=lambda x: (x[0], x[1]), reverse=True):
        out_code = out_code[:a] + repl + out_code[b:]

    if use_static:
        if not emit_wrapper:
            return out_code
        if abi_header:
            try:
                ret, params_str, arg_names = parse_c_signature(abi_header, "target_fn")
            except KeyError:
                ret, params_str, arg_names = parse_c_signature(code, name, extra_qualifiers=extra_qualifiers)
        else:
            ret, params_str, arg_names = parse_c_signature(code, name, extra_qualifiers=extra_qualifiers)
        wrapper = _build_forwarding_wrapper(name, ret, params_str, arg_names)
        return out_code.rstrip() + "\n\n" + wrapper

    return out_code


def strip_comments(code: str) -> str:
    """Remove comments (separating tokens across ``/*...*/`` per C11 phase 3) while keeping strings/chars intact."""
    out: list[str] = []
    i = 0
    n = len(code)
    while i < n:
        c = code[i]
        nxt = code[i + 1] if i + 1 < n else ""
        if c == "/" and nxt == "*":
            j = code.find("*/", i + 2)
            j = n if j == -1 else j + 2
            prev_ws = (not out) or (out[-1][-1] in " \t\n\r\f\v")
            next_ws = (j >= n) or (code[j] in " \t\n\r\f\v")
            if not prev_ws and not next_ws:
                out.append(" ")
            i = j
        elif c == "/" and nxt == "/":
            j = i
            while j < n:
                nl = code.find("\n", j)
                if nl == -1:
                    j = n
                    break
                before_nl = nl - 1
                if before_nl >= j and code[before_nl] == "\r":
                    before_nl -= 1
                if before_nl >= j and code[before_nl] == "\\":
                    j = nl + 1
                else:
                    j = nl
                    break
            i = j
        elif c in "\"'":
            j = i + 1
            while j < n and code[j] != c:
                j += 2 if code[j] == "\\" else 1
            j = min(j + 1, n)
            out.append(code[i:j])
            i = j
        else:
            out.append(c)
            i += 1
    text = "".join(out)
    text = re.sub(r"[ \t]+\n", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip() + "\n"


def count_code_lines(code: str) -> int:
    return sum(1 for ln in strip_comments(code).split("\n") if ln.strip())


# ---------------------------------------------------------------------------
# Dual-manifest loading (public cached by stat; held-out NEVER cached!)
# ---------------------------------------------------------------------------


@dataclass
class SlicedTask:
    task_id: str
    project: str
    license: str
    source_file: str
    source_commit: str
    function_name: str
    harness: str
    abi_header: str
    driver_c: str
    original_c: str  # clean, with upstream comments
    marked_c: str  # same code with perturb:off/on markers
    fuzz: dict[str, Any]
    perturb_hints: dict[str, Any]
    kats: list[dict[str, str]] = field(default_factory=list)
    source_lines: int = 0
    split: CorpusSplit = "train"
    repo_group: str = ""
    author_group: str = ""
    algorithm_family: str = ""
    base_function: str = ""
    tags: list[str] = field(default_factory=list)
    recursive: bool = False
    protect_constants: list[int | str] = field(default_factory=list)
    origin: str = "real"


@functools.lru_cache(maxsize=4)
def _load_public_manifest_cached(path_str: str, mtime_ns: int, size: int) -> dict[str, Any]:
    return fetch_corpus.load_manifest(Path(path_str))


def _public_manifest() -> dict[str, Any]:
    """Load public ``manifest.yaml`` (``train`` + ``val`` ONLY), invalidated on path/mtime/size."""
    path = fetch_corpus.MANIFEST_PATH
    st = path.stat()
    return _load_public_manifest_cached(str(path), st.st_mtime_ns, st.st_size)


def _manifest() -> dict[str, Any]:
    """Backward-compatible alias returning the public (``train`` + ``val``) manifest ONLY."""
    return _public_manifest()


def _held_out_manifest(*, require_opt_in: bool = True) -> dict[str, Any]:
    """Live-gated held-out manifest loader (NEVER cached across lock/unlock/tamper transitions)."""
    return fetch_corpus.load_held_out_manifest(require_opt_in=require_opt_in)


def _held_out_task_id_set() -> frozenset[str]:
    """Return known held-out task IDs strictly for membership checks (no content exposure).

    Reads only task IDs from ``HELD_OUT_LOCK_PATH`` / ``HELD_OUT_MANIFEST_PATH`` so direct
    probes of a held-out ``task_id`` while locked raise ``PermissionError`` (HTTP 403)
    instead of ``KeyError`` (HTTP 404).
    """
    ids: set[str] = set()
    lpath = fetch_corpus.HELD_OUT_LOCK_PATH
    try:
        if lpath.exists():
            lock = json.loads(lpath.read_text(encoding="utf-8"))
            if isinstance(lock, dict) and isinstance(lock.get("task_ids"), list):
                ids.update(x for x in lock["task_ids"] if isinstance(x, str) and x)
    except (OSError, ValueError):
        pass
    mpath = fetch_corpus.HELD_OUT_MANIFEST_PATH
    try:
        if mpath.exists():
            manifest = fetch_corpus.load_manifest(mpath)
            tasks = manifest.get("tasks", [])
            if isinstance(tasks, list):
                for t in tasks:
                    if isinstance(t, dict) and isinstance(t.get("id"), str) and t["id"]:
                        ids.add(t["id"])
    except (OSError, ValueError, TypeError, yaml.YAMLError):
        pass
    return frozenset(ids)


def project_info(name: str, *, include_held_out: bool = False) -> dict[str, Any]:
    for p in _public_manifest().get("projects", []):
        if p["name"] == name:
            return p
    if include_held_out:
        for p in _held_out_manifest(require_opt_in=True).get("projects", []):
            if p["name"] == name:
                return p
    raise KeyError(name)


def task_entries(*, include_held_out: bool = False) -> list[dict[str, Any]]:
    entries = list(_public_manifest().get("tasks", []))
    if include_held_out:
        entries.extend(_held_out_manifest(require_opt_in=True).get("tasks", []))
    return entries


def task_entry(task_id: str, *, include_held_out: bool = False) -> dict[str, Any]:
    for t in _public_manifest().get("tasks", []):
        if t["id"] == task_id:
            return t
    if include_held_out or task_id in _held_out_task_id_set():
        for t in _held_out_manifest(require_opt_in=True).get("tasks", []):
            if t["id"] == task_id:
                return t
    raise KeyError(f"unknown task_id {task_id!r}")


def _resolve_task_record(task_id: str) -> tuple[dict[str, Any], dict[str, Any], CorpusSplit]:
    pub = _public_manifest()
    for t in pub.get("tasks", []):
        if t["id"] == task_id:
            return pub, t, "train"
    if task_id in _held_out_task_id_set():
        ho = _held_out_manifest(require_opt_in=True)
        for t in ho.get("tasks", []):
            if t["id"] == task_id:
                return ho, t, "final_held_out"
    raise KeyError(f"unknown task_id {task_id!r}")


def _merge_protect_list(*groups: Any) -> list[int | str]:
    out: list[int | str] = []
    seen: set[tuple[type, int | str]] = set()
    for grp in groups:
        if not grp or isinstance(grp, (str, bytes)):
            continue
        for item in grp:
            if isinstance(item, bool) or not isinstance(item, (int, str)):
                continue
            key = (type(item), item)
            if key not in seen:
                seen.add(key)
                out.append(item)
    return out


def slice_task(task_id: str) -> SlicedTask:
    manifest, entry, default_split = _resolve_task_record(task_id)
    proj_map = {p["name"]: p for p in manifest.get("projects", [])}
    proj = proj_map[entry["project"]]
    pdir = fetch_corpus.project_dir(proj["name"])

    src_cache: dict[str, str] = {}

    def _read_src(relpath: str) -> str:
        if relpath not in src_cache:
            src_cache[relpath] = (pdir / relpath).read_text(encoding="utf-8", errors="replace")
        return src_cache[relpath]

    default_file = entry["source_file"]
    export_name = entry["export"]
    preamble = entry.get("preamble", "").rstrip() + "\n"
    abi_header = entry["abi"].rstrip() + "\n"
    header = f"/* sliced from {proj['name']} ({proj['spdx']}) {default_file} @ {proj['commit'][:10]} */"

    units: list[dict[str, Any]] = []
    prior_defs_parts: list[str] = [preamble]

    for idx, item in enumerate(entry["extract"]):
        kind = item["kind"]
        relpath = item.get("file") or default_file
        occ = int(item.get("occurrence", 1))
        skip_if0 = bool(item.get("skip_if0", True))
        repls = item.get("replace")
        ctx = f"{task_id}.extract[{idx}]({kind})"

        if kind == "verbatim":
            text = _apply_replacements(item["text"].rstrip() + "\n", repls, ctx=ctx)
            protect = bool(item.get("protect", True))
            units.append({"kind": "verbatim", "name": None, "text": text, "protect": protect, "is_export": False})
            prior_defs_parts.append(text)
        elif kind == "macro":
            item_src = _read_src(relpath)
            text = extract_macro(item_src, item["name"], occurrence=occ, skip_if0=skip_if0)
            text = _apply_replacements(text, repls, ctx=f"{ctx}:{item['name']}")
            protect = bool(item.get("protect", False))
            units.append({"kind": "macro", "name": item["name"], "text": text, "protect": protect, "is_export": False})
            prior_defs_parts.append(text)
        elif kind == "decl":
            item_src = _read_src(relpath)
            text = extract_decl(item_src, item["name"], occurrence=occ, skip_if0=skip_if0)
            text = _apply_replacements(text, repls, ctx=f"{ctx}:{item['name']}")
            protect = bool(item.get("protect", False))
            units.append({"kind": "decl", "name": item["name"], "text": text, "protect": protect, "is_export": False})
        elif kind == "function":
            item_src = _read_src(relpath)
            text = extract_function(item_src, item["name"], occurrence=occ, skip_if0=skip_if0)
            text = _apply_replacements(text, repls, ctx=f"{ctx}:{item['name']}")
            protect = bool(item.get("protect", False))
            units.append({
                "kind": "function",
                "name": item["name"],
                "text": text,
                "protect": protect,
                "is_export": item["name"] == export_name,
            })
        elif kind == "macro_fn":
            item_src = _read_src(relpath)
            call_expr = item.get("call") or item.get("invoke") or ""
            expanded = expand_macro_functions(
                item_src,
                call=call_expr,
                funcs=list(item.get("funcs") or []),
                macros=list(item["macros"]) if item.get("macros") is not None else None,
                prior_defs="\n".join(prior_defs_parts),
            )
            if repls:
                sentinel = "\n/*__OBF_MACRO_FN_SPLIT__*/\n"
                joined = sentinel.join(fn_text for _, fn_text in expanded)
                joined = _apply_replacements(joined, repls, ctx=ctx)
                split_texts = joined.split(sentinel)
                expanded = [(fn_name, fn_text) for (fn_name, _), fn_text in zip(expanded, split_texts, strict=True)]
            protect = bool(item.get("protect", False))
            for fn_name, fn_text in expanded:
                units.append({
                    "kind": "function",
                    "name": fn_name,
                    "text": fn_text,
                    "protect": protect,
                    "is_export": fn_name == export_name,
                })
        else:
            raise ValueError(f"bad extract kind {kind!r}")

    # Detect recursion & mutual recursion across all extracted function units
    fn_indices = [i for i, u in enumerate(units) if u["kind"] == "function"]
    export_pat = re.compile(rf"(?<![A-Za-z0-9_.>]){re.escape(export_name)}\s*\(")
    export_occ_total = sum(len(export_pat.findall(mask_c(units[i]["text"]))) for i in fn_indices)
    is_recursive = bool(entry.get("recursive", False)) or (export_occ_total > 1)

    # Detect forward-referenced functions called by earlier helpers
    custom_static_macros = _collect_static_linkage_macros("\n".join(prior_defs_parts))
    static_linkage_tokens = {"static", *_STATIC_LINKAGE_MACROS, *custom_static_macros}
    static_linkage_re = re.compile(
        r"\b(?:" + "|".join(re.escape(tok) for tok in sorted(static_linkage_tokens)) + r")\b"
    )
    non_fn_masked = mask_c(preamble + "\n" + "\n".join(u["text"] for u in units if u["kind"] != "function"))
    forward_protos: list[str] = []
    seen_proto: set[str] = set()
    for pos_in_fns, ui in enumerate(fn_indices):
        uf = units[ui]
        fname = uf["name"]
        if not fname or fname in seen_proto:
            continue
        fpat = re.compile(rf"(?<![A-Za-z0-9_.>]){re.escape(fname)}\s*\(")
        called_earlier = any(fpat.search(mask_c(units[fn_indices[e]]["text"])) for e in range(pos_in_fns))
        if not called_earlier:
            continue
        if re.search(rf"(?<![A-Za-z0-9_.>]){re.escape(fname)}\s*\([^;{{}}]*\)\s*;", non_fn_masked):
            continue
        try:
            ret, params_str, _ = parse_c_signature(uf["text"], fname, extra_qualifiers=custom_static_macros)
        except KeyError:
            if uf["is_export"]:
                ret, params_str, _ = parse_c_signature(abi_header, "target_fn")
            else:
                continue
        if uf["is_export"] and is_recursive:
            linkage = "static "
        else:
            mtxt = mask_c(uf["text"])
            m_def = None
            for cand in fpat.finditer(mtxt):
                if not _is_valid_fn_prefix(_line_decl_prefix(mtxt, cand.start())):
                    continue
                try:
                    c_close = _match(mtxt, cand.end() - 1, "(", ")")
                except ValueError:
                    continue
                c_k = _skip_trailing_attrs(mtxt, c_close + 1)
                if c_k < len(mtxt) and mtxt[c_k] == "{":
                    m_def = cand
                    break
            if m_def is None:
                m_def = fpat.search(mtxt)
            head_txt = mtxt[: m_def.start()] if m_def else ""
            linkage = "static " if static_linkage_re.search(head_txt) else ""
        proto = f"{linkage}{_format_return_decl(ret, f'{fname}({params_str})')};"
        forward_protos.append(proto)
        seen_proto.add(fname)

    # Rename exported function (Strategy A single-line forwarding wrapper when recursive)
    wrapper_text: str | None = None
    for u in units:
        if u["is_export"]:
            if is_recursive and export_name != "target_fn":
                u["text"] = rename_exported(
                    u["text"],
                    export_name,
                    abi_header=abi_header,
                    recursive=True,
                    emit_wrapper=False,
                    extra_qualifiers=custom_static_macros,
                )
                try:
                    w_ret, w_params, w_args = parse_c_signature(abi_header, "target_fn")
                except KeyError:
                    w_ret, w_params, w_args = parse_c_signature(
                        u["text"], export_name, extra_qualifiers=custom_static_macros
                    )
                wrapper_text = _build_forwarding_wrapper(export_name, w_ret, w_params, w_args)
            else:
                u["text"] = rename_exported(
                    u["text"],
                    export_name,
                    abi_header=abi_header,
                    recursive=False,
                    extra_qualifiers=custom_static_macros,
                )

    clean_parts: list[str] = [preamble, header]
    marked_parts: list[str] = [KEEP_OFF, preamble, KEEP_ON, header]
    first_fn_idx = fn_indices[0] if fn_indices else -1
    protos_inserted = False

    for idx, u in enumerate(units):
        if forward_protos and not protos_inserted and idx == first_fn_idx:
            proto_block = "\n".join(forward_protos) + "\n"
            clean_parts.append(proto_block)
            marked_parts += [KEEP_OFF, proto_block, KEEP_ON]
            protos_inserted = True
        text = u["text"]
        clean_parts.append(text)
        if u["protect"]:
            marked_parts += [KEEP_OFF, text, KEEP_ON]
        else:
            marked_parts.append(text)

    if wrapper_text is not None:
        clean_parts.append(wrapper_text)
        marked_parts += [KEEP_OFF, wrapper_text, KEEP_ON]

    marked_code = "\n".join(marked_parts)
    original = "\n".join(p.rstrip("\n") + "\n" for p in clean_parts)
    original = re.sub(r"\n{3,}", "\n\n", original)

    perturb_hints = dict(entry.get("perturb") or {})
    protect_constants = _merge_protect_list(entry.get("protect_constants"), perturb_hints.get("protect_constants"))
    split_val: CorpusSplit = entry.get("split") or default_split

    return SlicedTask(
        task_id=task_id,
        project=proj["name"],
        license=proj["spdx"],
        source_file=f"{default_file}",
        source_commit=proj["commit"],
        function_name=entry["function"],
        harness=entry["harness"],
        abi_header=abi_header,
        driver_c=entry["driver"].rstrip() + "\n",
        original_c=original.strip() + "\n",
        marked_c=marked_code,
        fuzz=dict(entry.get("fuzz") or {}),
        perturb_hints=perturb_hints,
        kats=list(manifest.get("kats", {}).get(task_id, [])),
        source_lines=count_code_lines(original),
        split=split_val,
        repo_group=str(entry.get("repo_group") or proj.get("repo_group") or ""),
        author_group=str(entry.get("author_group") or proj.get("author_group") or ""),
        algorithm_family=str(entry.get("algorithm_family") or ""),
        base_function=str(entry.get("base_function") or ""),
        tags=list(entry.get("tags") or []),
        recursive=is_recursive,
        protect_constants=protect_constants,
        origin=str(entry.get("origin") or "real"),
    )


# ---------------------------------------------------------------------------
# Structured test input generation (30 alphabets; bytes in -> driver -> bytes out)
# ---------------------------------------------------------------------------

_HEX = b"0123456789abcdefABCDEF"
_PRINT = bytes(range(0x20, 0x7F))
_B32_UPPER = b"ABCDEFGHIJKLMNOPQRSTUVWXYZ234567"
_B32_MIXED = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz234567018- \t"
_ASCII_WORD = b"abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_"
_JSON_SAFE = b"abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 _-.:/"


def _clip(b: bytes, lo: int, hi: int, rng: random.Random) -> bytes:
    if hi <= 0:
        return b""
    if len(b) > hi:
        b = b[:hi]
    if len(b) < lo:
        b = b + bytes(rng.randrange(256) for _ in range(lo - len(b)))
    return b


def _clip_ascii(b: bytes, lo: int, hi: int, rng: random.Random, pad_pool: bytes = _ASCII_WORD) -> bytes:
    if hi <= 0:
        return b""
    if len(b) > hi:
        b = b[:hi]
    if len(b) < lo:
        b = b + bytes(rng.choice(pad_pool) for _ in range(lo - len(b)))
    return b


def _encode_varint(v: int) -> bytes:
    out = bytearray()
    v &= (1 << 64) - 1
    while True:
        b = v & 0x7F
        v >>= 7
        if v:
            out.append(b | 0x80)
        else:
            out.append(b)
            break
    return bytes(out)


def _encode_svb(vals: list[int]) -> bytes:
    count = len(vals)
    keys = bytearray((count + 3) // 4)
    data = bytearray()
    for i, raw_v in enumerate(vals):
        v = raw_v & 0xFFFFFFFF
        if v < (1 << 8):
            code = 0
            data.extend(v.to_bytes(1, "little"))
        elif v < (1 << 16):
            code = 1
            data.extend(v.to_bytes(2, "little"))
        elif v < (1 << 24):
            code = 2
            data.extend(v.to_bytes(3, "little"))
        else:
            code = 3
            data.extend(v.to_bytes(4, "little"))
        keys[i // 4] |= code << (2 * (i % 4))
    return struct.pack("<H", count) + bytes(keys) + bytes(data)


def _pack_pair(a: bytes, b: bytes, hi: int | None = None) -> bytes:
    if hi is not None:
        if hi <= 0:
            return b""
        if hi == 1:
            return b"\x00"
        a = a[: min(255, hi - 1)]
        b = b[: max(0, hi - 1 - len(a))]
    else:
        a = a[:255]
    return bytes([len(a)]) + a + b


def _encode_cbor_uint(major: int, val: int) -> bytes:
    hdr = (major & 7) << 5
    if val < 24:
        return bytes([hdr | val])
    if val < (1 << 8):
        return bytes([hdr | 24, val])
    if val < (1 << 16):
        return bytes([hdr | 25]) + struct.pack(">H", val)
    if val < (1 << 32):
        return bytes([hdr | 26]) + struct.pack(">I", val)
    return bytes([hdr | 27]) + struct.pack(">Q", val & 0xFFFFFFFFFFFFFFFF)


def _encode_fastlz_l1_stream(rng: random.Random, max_len: int) -> bytes:
    if max_len < 2:
        return b"\x00"[:max_len]
    out = bytearray()
    decoded_len = 0
    # Start with a literal run so backrefs have valid history
    lit_n = rng.randint(1, min(16, max(1, max_len - 1)))
    lit = bytes(rng.choice(b"abcdef0123456789") for _ in range(lit_n))
    out.append(lit_n - 1)
    out.extend(lit)
    decoded_len += lit_n
    for _ in range(rng.randint(1, 5)):
        rem = max_len - len(out)
        if rem < 2:
            break
        kind = rng.random()
        if kind < 0.35:
            n = rng.randint(1, min(32, rem - 1))
            out.append(n - 1)
            out.extend(bytes(rng.randrange(256) for _ in range(n)))
            decoded_len += n
        elif kind < 0.75 or rem < 3:
            dist = rng.randint(1, min(decoded_len, 8192))
            ofs = dist - 1
            mlen = rng.randint(3, 8)
            out.append(((mlen - 2) << 5) | ((ofs >> 8) & 0x1F))
            out.append(ofs & 0xFF)
            decoded_len += mlen
        else:
            dist = rng.randint(1, min(decoded_len, 8192))
            ofs = dist - 1
            ext = rng.randint(0, 32)
            out.append((7 << 5) | ((ofs >> 8) & 0x1F))
            out.append(ext)
            out.append(ofs & 0xFF)
            decoded_len += ext + 9
    return bytes(out[:max_len])


def _encode_fastlz_l2_stream(rng: random.Random, max_len: int) -> bytes:
    if max_len < 2:
        return b"\x20"[:max_len]
    out = bytearray()
    decoded_len = 0
    lit_n = rng.randint(1, min(16, max(1, max_len - 1)))
    lit = bytes(rng.choice(b"abcdefxyz0123456") for _ in range(lit_n))
    out.append(0x20 | (lit_n - 1))  # Level 2 header bit5=1
    out.extend(lit)
    decoded_len += lit_n
    for _ in range(rng.randint(1, 5)):
        rem = max_len - len(out)
        if rem < 2:
            break
        kind = rng.random()
        if kind < 0.35:
            n = rng.randint(1, min(32, rem - 1))
            out.append(n - 1)
            out.extend(bytes(rng.randrange(256) for _ in range(n)))
            decoded_len += n
        elif kind < 0.75 or rem < 3:
            dist = rng.randint(1, min(decoded_len, 8191))
            mlen = rng.randint(3, 8)
            out.append(((mlen - 2) << 5) | ((dist >> 8) & 0x1F))
            out.append(dist & 0xFF)
            decoded_len += mlen
        else:
            dist = rng.randint(1, min(decoded_len, 8191))
            ext = rng.randint(0, 20)
            out.append((7 << 5) | ((dist >> 8) & 0x1F))
            out.append(ext)
            out.append(dist & 0xFF)
            decoded_len += ext + 9
    return bytes(out[:max_len])


class _MSBWriter:
    """MSB-first bit packer for Heatshrink (W=8, L=4) streams."""

    def __init__(self) -> None:
        self.buf = bytearray()
        self.cur = 0
        self.bits = 0

    def push(self, val: int, count: int) -> None:
        for shift in range(count - 1, -1, -1):
            self.cur = (self.cur << 1) | ((val >> shift) & 1)
            self.bits += 1
            if self.bits == 8:
                self.buf.append(self.cur)
                self.cur = 0
                self.bits = 0

    def finish(self) -> bytes:
        if self.bits:
            self.buf.append(self.cur << (8 - self.bits))
            self.cur = 0
            self.bits = 0
        return bytes(self.buf)


def _encode_hs_tokens(tokens: list[tuple[str, int, int]]) -> bytes:
    """Encode Heatshrink (W=8, L=4) literal/backref tokens."""
    w = _MSBWriter()
    for kind, a, b in tokens:
        if kind == "lit":
            w.push(1, 1)
            w.push(a & 0xFF, 8)
        else:
            w.push(0, 1)
            w.push((a - 1) & 0xFF, 8)  # dist 1..256
            w.push((b - 1) & 0x0F, 4)  # count 1..16
    return w.finish()


def _encode_fse_counts_table(table_log: int, counts: list[int]) -> bytes:
    max_sym = max(0, len(counts) - 1)
    hdr = struct.pack("<BB", table_log & 0xFF, max_sym & 0xFF)
    body = b"".join(struct.pack("<h", c) for c in counts)
    return hdr + body


def _make_valid_fse_counts(rng: random.Random, max_bytes: int) -> bytes:
    if max_bytes < 4:
        return b"\x05\x00"[:max_bytes]
    max_possible_syms = min(64, max(2, (max_bytes - 2) // 2))
    t_log = rng.randint(5, 11)
    total = 1 << t_log
    n_syms = rng.randint(2, min(max_possible_syms, max(2, total // 2)))
    counts = [0] * n_syms
    rem = total
    # Optionally include a couple of -1 low-probability entries
    if n_syms >= 3 and rng.random() < 0.4:
        n_neg = rng.randint(1, min(3, n_syms - 1))
        for i in range(n_syms - n_neg, n_syms):
            counts[i] = -1
            rem -= 1
        active = n_syms - n_neg
    else:
        active = n_syms
    for i in range(active - 1):
        if rem <= 1:
            break
        if rng.random() < 0.2:
            counts[i] = 0
        else:
            take = rng.randint(1, max(1, rem - (active - 1 - i) if rem > active - i else rem - 1))
            counts[i] = take
            rem -= take
    counts[active - 1] = rem
    return _encode_fse_counts_table(t_log, counts)


def _encode_fse_bitstream_header(table_log: int, norm_counts: list[int]) -> bytes:
    """Synthesize a compact LSB-first FSE header bitstream (tableLog-5 + VLC counts)."""
    bits = 0
    nbits = 0
    out = bytearray()

    def _put(val: int, width: int) -> None:
        nonlocal bits, nbits
        bits |= (val & ((1 << width) - 1)) << nbits
        nbits += width
        while nbits >= 8:
            out.append(bits & 0xFF)
            bits >>= 8
            nbits -= 8

    _put(max(0, table_log - 5) & 0xF, 4)
    remaining = (1 << table_log) + 1
    threshold = 1 << table_log
    nb = table_log + 1
    zero_run = 0
    for c in norm_counts:
        if remaining <= 1:
            break
        if c == 0 and zero_run > 0:
            zero_run += 1
            if zero_run == 3:
                _put(3, 2)
                zero_run = 0
            continue
        if zero_run > 0:
            _put(zero_run, 2)
            zero_run = 0
        code = 0 if c == -1 else (c + 1)
        max_val = 2 * threshold - 1 - remaining
        if code < max_val:
            _put(code, max(1, nb - 1))
        else:
            _put(code + max_val, max(1, nb))
        remaining -= abs(c)
        if c == 0:
            zero_run = 1
        while remaining < threshold and threshold > 1:
            nb -= 1
            threshold >>= 1
    if zero_run > 0:
        _put(zero_run, 2)
    if nbits > 0:
        out.append(bits & 0xFF)
    return bytes(out)


_REGEX_ATOMS: tuple[tuple[str, str, str], ...] = (
    # (pattern_piece, matching_chars, mismatching_chars)
    ("\\d", "0123456789", "abcXYZ_!"),
    ("\\D", "abcXYZ_!@", "0123456789"),
    ("\\w", "abcxyz019_", " !@#-:"),
    ("\\W", " !@#-:;", "abcxyz019_"),
    ("\\s", " \t", "abc123!"),
    ("\\S", "abc123!@#", " \t"),
    (".", "abxy019_!#", ""),
    ("[a-z]", "abcdefghmnopxyz", "0129AB!_"),
    ("[a-f]", "abcdef", "ghxyz09!"),
    ("[0-5]", "012345", "6789ab!"),
    ("[^0-9]", "abcXYZ_!@", "0123456789"),
    ("[^a-z]", "0129AB!@#", "abcdefxyz"),
    ("[aeiou]", "aeiou", "bcdfg09!"),
)
_REGEX_LIT_CHARS = "abcdefghjkmnpqrstxyz0123456789_-:"


def _gen_regex_pair(rng: random.Random, max_p: int, max_t: int = 48) -> tuple[bytes, bytes]:
    """Synthesize a safe, non-backtracking tiny-regex-c ``(pattern, text)`` pair."""
    if max_p <= 0:
        return b"", b""

    start_anchor = rng.random() < 0.35 and max_p >= 3
    end_anchor = rng.random() < 0.35 and max_p >= (4 if start_anchor else 3)
    budget = max_p - (1 if start_anchor else 0) - (1 if end_anchor else 0)

    n_atoms = rng.randint(2, 5)
    atoms: list[tuple[str, str, str, str]] = []  # (piece, match_chars, mismatch_chars, quant)
    used_quant = 0
    prev_quant = False
    prev_match_set: set[str] = set()

    for _ in range(n_atoms):
        if budget <= 0:
            break
        if prev_quant:
            # Force an unquantified atom whose matching set is strictly disjoint from prev_match_set
            disjoint_atoms = [
                a
                for a in _REGEX_ATOMS
                if len(a[0]) <= budget and a[0] != "." and not (set(a[1]) & prev_match_set)
            ]
            disjoint_lits = [ch for ch in _REGEX_LIT_CHARS if ch not in prev_match_set]
            if disjoint_atoms and rng.random() < 0.45:
                piece, mchars, nmchars = rng.choice(disjoint_atoms)
            elif disjoint_lits:
                ch = rng.choice(disjoint_lits)
                piece, mchars, nmchars = ch, ch, "".join(c for c in "xyz09!_" if c != ch)
            else:
                break
            quant = ""
        else:
            if rng.random() < 0.40:
                ch = rng.choice(_REGEX_LIT_CHARS)
                piece, mchars, nmchars = ch, ch, "".join(c for c in "xyz09!_" if c != ch)
            else:
                avail = [a for a in _REGEX_ATOMS if len(a[0]) <= budget]
                if not avail:
                    ch = rng.choice(_REGEX_LIT_CHARS)
                    piece, mchars, nmchars = ch, ch, "".join(c for c in "xyz09!_" if c != ch)
                else:
                    piece, mchars, nmchars = rng.choice(avail)

            can_quant = (used_quant < 2) and (len(piece) + 1 <= budget)
            if can_quant and rng.random() < 0.45:
                if piece == ".":
                    # Avoid `.*` + another quantifier; allow single `.*` or `.?` safely
                    quant = rng.choice(["?", "*"]) if used_quant == 0 else "?"
                else:
                    quant = rng.choice(["*", "+", "?"])
                used_quant += 1
            else:
                quant = ""

        if len(piece) + len(quant) > budget:
            break
        atoms.append((piece, mchars, nmchars, quant))
        budget -= len(piece) + len(quant)
        prev_quant = bool(quant)
        prev_match_set = set(mchars) if piece != "." else set()
        if piece == "." and quant == "*":
            # Keep `.*` safe: only one optional trailing literal/anchor after it
            used_quant = 2
            prev_match_set = set()

    if not atoms:
        ch = rng.choice(_REGEX_LIT_CHARS)
        atoms.append((ch, ch, "!", ""))

    pat_str = ("^" if start_anchor else "") + "".join(p + q for p, _, _, q in atoms) + ("$" if end_anchor else "")

    seg_texts: list[str] = []
    for _piece, mchars, _nmchars, quant in atoms:
        if quant == "":
            cnt = 1
        elif quant == "?":
            cnt = rng.choice([0, 1])
        elif quant == "+":
            cnt = rng.randint(1, 4)
        else:
            cnt = rng.randint(0, 4)
        seg_texts.append("".join(rng.choice(mchars) for _ in range(cnt)))

    if rng.random() < 0.65:
        prefix = (
            "".join(rng.choice(_REGEX_LIT_CHARS) for _ in range(rng.randint(1, 4)))
            if (not start_anchor and rng.random() < 0.45)
            else ""
        )
        suffix = (
            "".join(rng.choice(_REGEX_LIT_CHARS) for _ in range(rng.randint(1, 4)))
            if (not end_anchor and rng.random() < 0.45)
            else ""
        )
        txt_str = prefix + "".join(seg_texts) + suffix
    else:
        mode = rng.random()
        corruptible = [idx for idx, (_, _, nm, q) in enumerate(atoms) if q in ("", "+") and nm]
        if mode < 0.40 and corruptible:
            ci = rng.choice(corruptible)
            nm = atoms[ci][2]
            seg_texts[ci] = "".join(rng.choice(nm) for _ in range(max(1, len(seg_texts[ci]))))
            txt_str = "".join(seg_texts)
        elif mode < 0.65:
            joined = "".join(seg_texts)
            drop = rng.randint(1, max(1, min(3, len(joined))))
            txt_str = joined[:-drop] if len(joined) > drop else ""
        elif mode < 0.85 and (start_anchor or end_anchor):
            joined = "".join(seg_texts)
            txt_str = rng.choice("!@#Z") + joined if start_anchor else joined + rng.choice("!@#Z")
        else:
            edge_kind = rng.choice(["empty_pat", "empty_txt", "mismatch_lit"])
            if edge_kind == "empty_pat":
                pat_str = ""
                txt_str = "".join(rng.choice(_REGEX_LIT_CHARS) for _ in range(rng.randint(0, 10)))
            elif edge_kind == "empty_txt":
                txt_str = ""
            else:
                lit_len = rng.randint(1, min(8, max_p))
                lit = "".join(rng.choice("abcdef0123") for _ in range(lit_len))
                pat_str = lit
                txt_str = lit[:-1] + ("z" if lit[-1] != "z" else "y")

    return pat_str.encode("ascii")[:max_p], txt_str.encode("ascii")[:max_t]


def _gen_one(alphabet: str, lo: int, hi: int, rng: random.Random) -> bytes:
    if alphabet not in _FUZZ_ALPHABET_SET:
        raise ValueError(f"unknown alphabet {alphabet!r}")
    lo = max(0, int(lo))
    hi = max(lo, int(hi))
    if hi == 0:
        return b""

    if alphabet == "bytes":
        n = rng.choice([lo, hi, rng.randint(lo, hi), rng.randint(lo, min(hi, lo + 24))])
        mode = rng.random()
        if mode < 0.15:
            return bytes([rng.randrange(256)]) * n
        if mode < 0.30:
            return bytes(rng.choice(_PRINT) for _ in range(n))
        return bytes(rng.randrange(256) for _ in range(n))

    if alphabet == "hex":
        n = rng.randint(lo, hi)
        s = bytearray(rng.choice(_HEX) for _ in range(n))
        if s and rng.random() < 0.2:
            s[rng.randrange(len(s))] = rng.choice(b"gG-xz /\x00\xff@`:")
        return bytes(s)

    if alphabet == "json_esc":
        parts: list[bytes] = []
        for _ in range(rng.randint(0, 3)):
            r = rng.random()
            if r < 0.40:
                parts.append(b"\\u%04x" % rng.randrange(0, 0xD800))
            elif r < 0.60:
                parts.append(b"\\u%04X" % rng.randrange(0xE000, 0x10000))
            elif r < 0.80:
                parts.append(b"\\u%04x\\u%04x" % (rng.randrange(0xD800, 0xDC00), rng.randrange(0xDC00, 0xE000)))
            elif r < 0.88:
                parts.append(b"\\u%04x" % rng.randrange(0xD800, 0xE000))
            elif r < 0.94:
                parts.append(b"\\u%03x" % rng.randrange(0x1000))
            else:
                parts.append(bytes(rng.choice(_PRINT) for _ in range(rng.randint(1, 5))))
        return _clip(b"".join(parts), lo, hi, rng)

    if alphabet == "http":
        last = rng.choice([0, 0, 0, 1, 2, 3, 4, 7, rng.randrange(256)])
        pieces = [b"GET / HTTP/1.1", b"\r\n", b"\n", b"\r", b"Host: a", b"\r\n\r\n", b"\n\n", b"x", b"\x00"]
        body = b"".join(rng.choice(pieces) for _ in range(rng.randint(0, 7)))
        if rng.random() < 0.5:
            body += rng.choice([b"\r\n\r\n", b"\n\n", b"\r\n\n", b"\n\r\n", b"\r\r\n"])
        if rng.random() < 0.15:
            body += bytes(rng.randrange(256) for _ in range(rng.randint(1, 4)))
        return _clip(bytes([last]) + body, lo, hi, rng)

    if alphabet == "http_version":
        base = bytearray(b"HTTP/1.%d\r\n" % rng.randrange(10))
        r = rng.random()
        if r < 0.25 and base:
            base[rng.randrange(len(base))] = rng.choice(_PRINT + b"\x00\xff")
        elif r < 0.35:
            base = base[: rng.randint(0, len(base))]
        elif r < 0.5:
            base = bytearray(b"HTTP/1.%c\r\n" % rng.choice(b"0123456789:/ aA"))
        elif r < 0.6:
            base = bytearray(b"HTTP/1.%dx" % rng.randrange(10)) + bytes(
                rng.randrange(256) for _ in range(rng.randint(0, 5))
            )
        return _clip(bytes(base), lo, hi, rng)

    if alphabet == "ascii_text":
        r = rng.random()
        if r < 0.40:
            sep = rng.choice([b" ", b"\t", b",", b":", b"\r\n", b"\n"])
            toks = [bytes(rng.choice(_ASCII_WORD) for _ in range(rng.randint(1, 8))) for _ in range(rng.randint(1, 8))]
            raw = sep.join(toks)
        elif r < 0.70:
            core = bytes(rng.choice(_ASCII_WORD) for _ in range(rng.randint(0, 16)))
            ws = bytes(rng.choice(b" \t\r\n\v\f") for _ in range(rng.randint(1, 10)))
            raw = (b"  " if rng.random() < 0.4 else b"") + core + ws
        elif r < 0.85:
            delim = rng.choice([b",", b"\t", b" ", b";"])
            raw = delim.join(
                b"" if rng.random() < 0.45 else bytes(rng.choice(_ASCII_WORD) for _ in range(rng.randint(1, 4)))
                for _ in range(rng.randint(2, 10))
            )
        else:
            raw = bytes(rng.choice(b"\x01\x02\x07\x0b\x0c\x1f\x7f\x80\xff \t\r\nabc") for _ in range(rng.randint(1, 20)))
        return _clip_ascii(raw, lo, hi, rng)

    if alphabet == "ascii_pair":
        if hi == 1:
            return b"\x00"
        budget = hi - 1
        r = rng.random()
        if r < 0.35:
            n1 = rng.randint(1, max(1, min(20, budget // 2)))
            s1 = bytes(rng.choice(_ASCII_WORD) for _ in range(n1))
            s2 = bytes(c ^ 0x20 if (65 <= c <= 90 or 97 <= c <= 122) and rng.random() < 0.5 else c for c in s1)
        elif r < 0.70:
            n2 = rng.randint(1, max(1, min(8, budget // 3)))
            s2 = bytes(rng.choice(_ASCII_WORD) for _ in range(n2))
            pre = bytes(rng.choice(_ASCII_WORD) for _ in range(rng.randint(0, max(0, min(10, budget - n2)))))
            suf = bytes(rng.choice(_ASCII_WORD) for _ in range(rng.randint(0, max(0, min(10, budget - n2 - len(pre))))))
            s1 = pre + s2 + suf
        elif r < 0.90:
            n1 = rng.randint(1, max(1, min(16, budget // 2)))
            s1 = bytes(rng.choice(_ASCII_WORD) for _ in range(n1))
            s2_arr = bytearray(s1)
            s2_arr[-1] = rng.choice(_ASCII_WORD)
            s2 = bytes(s2_arr)
        else:
            s1 = b"" if rng.random() < 0.5 else bytes(rng.choice(b"\x80\xfe\xffaA") for _ in range(rng.randint(1, 6)))
            s2 = b"" if rng.random() < 0.5 else bytes(rng.choice(b"\x80\xfe\xffaA") for _ in range(rng.randint(1, 6)))
        return _clip(_pack_pair(s1, s2, hi), lo, hi, rng)

    if alphabet == "base64":
        r = rng.random()
        if r < 0.60:
            raw_len = rng.randint(0, max(0, (hi * 3) // 4))
            enc = base64.b64encode(bytes(rng.randrange(256) for _ in range(raw_len)))
            if rng.random() < 0.25 and len(enc) > 8:
                pos = rng.randint(1, len(enc) - 1)
                enc = enc[:pos] + b"\n" + enc[pos:]
        elif r < 0.85:
            enc = bytes(
                rng.choice(b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/")
                for _ in range(rng.randint(max(lo, 1), min(hi, max(lo, 24))))
            )
        else:
            enc = bytes(
                rng.choice(b"ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789+/= \r\n\t!@#-")
                for _ in range(rng.randint(max(lo, 1), min(hi, max(lo, 24))))
            )
        return _clip_ascii(enc, lo, hi, rng, pad_pool=b"ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789+/")

    if alphabet == "base32":
        r = rng.random()
        if r < 0.55:
            pool = _B32_UPPER if rng.random() < 0.6 else _B32_MIXED
            n = rng.randint(lo, min(hi, max(lo, 32)))
            raw = bytes(rng.choice(pool) for _ in range(n))
        elif r < 0.80:
            n = rng.randint(lo, min(hi, max(lo, 6)))
            raw = bytes(rng.choice(_B32_UPPER) for _ in range(n))
        else:
            n = rng.randint(max(lo, 1), min(hi, max(lo, 16)))
            raw = bytes(rng.choice(_B32_UPPER + b"9!@#$= \x00") for _ in range(n))
        return _clip_ascii(raw, lo, hi, rng, pad_pool=_B32_UPPER)

    if alphabet == "utf8":
        r = rng.random()
        chunks: list[bytes] = []
        if r < 0.50:
            for _ in range(rng.randint(1, 10)):
                band = rng.random()
                if band < 0.30:
                    cp = rng.choice([0x01, 0x41, 0x7F, rng.randint(1, 0x7F)])
                elif band < 0.55:
                    cp = rng.choice([0x80, 0x07FF, rng.randint(0x80, 0x07FF)])
                elif band < 0.80:
                    cp = rng.choice([0x0800, 0xD7FF, 0xE000, 0xFFFF, rng.randint(0x0800, 0xD7FF)])
                else:
                    cp = rng.choice([0x10000, 0x10FFFF, rng.randint(0x10000, 0x10FFFF)])
                chunks.append(chr(cp).encode("utf-8"))
        else:
            bad_samples = [
                b"\xc0\xaf",
                b"\xc1\xbf",
                b"\xe0\x80\xaf",
                b"\xf0\x80\x80\xaf",
                b"\x80",
                b"\xbf",
                b"\xed\xa0\x80",
                b"\xed\xbf\xbf",
                b"\xf4\x90\x80\x80",
                b"\xf8\x88\x80\x80\x80",
                b"\xfe\xff",
                b"\xe2\x82",
                b"\xf0\x90\x80",
            ]
            if rng.random() < 0.5:
                chunks.append(b"ok")
            chunks.append(rng.choice(bad_samples))
            if rng.random() < 0.5:
                chunks.append(b"tail")
        return _clip(b"".join(chunks), lo, hi, rng)

    if alphabet == "u32_cp":
        band = rng.random()
        if band < 0.22:
            cp = rng.choice([0, 0x41, 0x7F, rng.randint(0, 0x7F)])
        elif band < 0.44:
            cp = rng.choice([0x80, 0x7FF, rng.randint(0x80, 0x7FF)])
        elif band < 0.66:
            cp = rng.choice([0x800, 0xD7FF, 0xE000, 0xFFFF, rng.randint(0x800, 0xFFFF)])
        elif band < 0.85:
            cp = rng.choice([0x10000, 0x10FFFF, rng.randint(0x10000, 0x10FFFF)])
        else:
            cp = rng.choice([0xD800, 0xDFFF, 0x110000, 0x7FFFFFFF, 0x80000000, 0xFFFFFFFF])
        cap = rng.randint(0, 8)
        return _clip(struct.pack("<IB", cp, cap), lo, hi, rng)

    if alphabet == "varint":
        r = rng.random()
        if r < 0.60:
            v = rng.choice([
                0,
                1,
                127,
                128,
                16383,
                16384,
                (1 << 32) - 1,
                (1 << 63) - 1,
                (1 << 64) - 1,
                rng.getrandbits(rng.choice([7, 14, 21, 28, 32, 48, 63, 64])),
            ])
            raw = _encode_varint(v)
        elif r < 0.80:
            raw = bytes(rng.randint(0x80, 0xFF) for _ in range(9)) + bytes([rng.choice([0x02, 0x7F, 0x80, 0xFF])])
            if rng.random() < 0.5:
                raw += b"\x01"
        else:
            raw = bytes(rng.randint(0x80, 0xFF) for _ in range(rng.randint(1, min(12, max(1, hi)))))
        return _clip(raw, lo, hi, rng)

    if alphabet == "u32_array":
        max_k = hi // 4
        if max_k == 0:
            return _clip(b"", lo, hi, rng)
        min_k = min(max_k, (lo + 3) // 4)
        k = rng.randint(min_k, min(max_k, max(min_k, 48)))
        mode = rng.random()
        if mode < 0.30:
            vals = [rng.getrandbits(rng.choice([4, 8, 16, 24, 32])) for _ in range(k)]
        elif mode < 0.50:
            vals = sorted(rng.getrandbits(rng.choice([8, 16, 32])) for _ in range(k))
            if rng.random() < 0.5:
                vals.reverse()
        elif mode < 0.70:
            v = rng.getrandbits(rng.choice([8, 16, 32]))
            vals = [v] * k
        else:
            vals = [max(0, int(1000 // (i + 1))) if rng.random() < 0.7 else 0 for i in range(k)]
        raw = b"".join(struct.pack("<I", v & 0xFFFFFFFF) for v in vals)
        return _clip(raw, lo, hi, rng)

    if alphabet == "svb_stream":
        if hi < 2:
            return _clip(b"", lo, hi, rng)
        # Conservative count cap so key+data fits inside `hi`
        r = rng.random()
        if r < 0.75:
            mode = rng.random()
            if mode < 0.25 and hi >= 2 + 8 + 32:
                vals = [rng.randrange(256) for _ in range(32)]  # uniform 0x00 fast path
            elif mode < 0.45 and hi >= 2 + 8 + 128:
                vals = [rng.randint(1 << 24, 0xFFFFFFFF) for _ in range(32)]  # uniform 0xFF fast path
            else:
                max_cnt = min(64, max(0, (hi - 2) * 4 // 17))
                cnt = rng.choice([0, 1, min(4, max_cnt), min(15, max_cnt), rng.randint(0, max_cnt)])
                vals = [rng.getrandbits(rng.choice([8, 16, 24, 32])) for _ in range(cnt)]
            raw = _encode_svb(vals)
            while len(raw) > hi and vals:
                vals.pop()
                raw = _encode_svb(vals)
        else:
            cnt = rng.randint(0, min(8, max(0, (hi - 2) // 2)))
            vals = [rng.choice([0, 255, 256, 65535, 65536, 0xFFFFFF, 0xFFFFFFFF]) for _ in range(cnt)]
            raw = _encode_svb(vals)
        return _clip(raw, lo, hi, rng)

    if alphabet == "json_doc":
        r = rng.random()
        if r < 0.50:
            items = []
            for idx in range(rng.randint(0, 4)):
                val = rng.choice([
                    b"true",
                    b"false",
                    b"null",
                    str(rng.randint(-1000, 1000)).encode(),
                    b'"' + bytes(rng.choice(_JSON_SAFE) for _ in range(rng.randint(0, 6))) + b'"',
                    b"[1, 2, 3]",
                    b'{"n": 0}',
                ])
                items.append(b'"k%d": %s' % (idx, val))
            raw = b"{" + b", ".join(items) + b"}" if rng.random() < 0.7 else b"[" + b", ".join(
                rng.choice([b"1", b"-2.5e3", b'"ab"', b"true", b"null"]) for _ in range(rng.randint(0, 5))
            ) + b"]"
        elif r < 0.75:
            raw = rng.choice([
                b'/* head */ { "a" : 1 , "b" : "x // y" } // tail\n',
                b'  [ 1, /* mid */ 2, 3 ]  \r\n',
                b'// line1\n{"k": [true, false, null]}/* end */',
            ])
        else:
            raw = rng.choice([
                b'{"unclosed": [1, 2',
                b'/* unterminated comment',
                b'{"bad": "\\x41"}',
                b'{"a":}',
                b'[1, 2,]',
                b'"unterminated',
            ])
        return _clip_ascii(raw, lo, hi, rng)

    if alphabet == "json_str":
        r = rng.random()
        if r < 0.60:
            body: list[bytes] = []
            for _ in range(rng.randint(0, 6)):
                piece = rng.choice([
                    b"abc",
                    b"123",
                    b'\\"',
                    b"\\\\",
                    b"\\/",
                    b"\\b",
                    b"\\f",
                    b"\\n",
                    b"\\r",
                    b"\\t",
                    b"\\u%04x" % rng.randrange(0, 0x10000),
                ])
                body.append(piece)
            raw = b"".join(body) + b'"'
        else:
            raw = rng.choice([
                b'\\x41"',
                b'\\u123G"',
                b'\\u12"',
                b"unclosed",
                b'abc\\"',
                b'\x01\x02"',
                b'\\a"',
            ])
        return _clip_ascii(raw, lo, hi, rng)

    if alphabet == "ini":
        r = rng.random()
        if r < 0.60:
            lines_ini = [b"[sec%d]" % rng.randint(0, 9)]
            for idx in range(rng.randint(1, 4)):
                sep = rng.choice([b" = ", b"=", b": "])
                cmt = rng.choice([b"", b" ; note", b" # hash"])
                lines_ini.append(b"k%d%sval%d%s" % (idx, sep, rng.randint(0, 99), cmt))
            raw = b"\n".join(lines_ini) + b"\n"
        elif r < 0.80:
            raw = b"[s]\nk = line1\n  cont2\n  cont3\nb: 42\n"
        else:
            raw = rng.choice([
                b"[unclosed\nk=v\n",
                b"=empty_key\n",
                b"no_delim_line\n",
                b"k=v;nospace\r\n",
                b"   \t  \r\n",
                b"k=" + b"x" * min(220, max(1, hi)),
            ])
        return _clip_ascii(raw, lo, hi, rng)

    if alphabet == "url":
        r = rng.random()
        if r < 0.55:
            scheme = rng.choice([b"http://", b"https://"])
            user = rng.choice([b"", b"u:p@", b"user@"])
            host = rng.choice([b"example.com", b"127.0.0.1", b"[::1]", b"[2001:db8::1]"])
            port = rng.choice([b"", b":80", b":8080", b":443"])
            path = rng.choice([b"/", b"/a/b/c", b"/p?q=1&r=2#frag"])
            raw = b"\x00" + scheme + user + host + port + path
        elif r < 0.75:
            raw = b"\x01" + rng.choice([b"example.com:443", b"[::1]:8443", b"10.0.0.1:80"])
        else:
            raw = b"\x00" + rng.choice([
                b"http://bad:99999/",
                b"http://[::1/",
                b"http://a@b@c/",
                b"/rel/path?x=1",
                b"*",
                b"http://\x01bad/",
                b"",
            ])
        return _clip(raw, lo, hi, rng)

    if alphabet == "dns_wire":
        if hi < 3:
            return _clip(b"\x00\x00\x00", lo, hi, rng)
        flags = rng.choice([0, 1])
        r = rng.random()
        if r < 0.60:
            labels = [
                bytes(rng.choice(b"abcdefghijklmnopqrstuvwxyz0123456789-") for _ in range(rng.randint(1, 8)))
                for _ in range(rng.randint(1, 3))
            ]
            pkt = b"".join(bytes([len(lb)]) + lb for lb in labels) + b"\x00"
            if rng.random() < 0.45 and len(pkt) + 8 <= hi - 2:
                off = len(pkt)
                prefix = b"\x03www" + bytes([0xC0, 0x00])
                raw = bytes([flags, off]) + pkt + prefix
            else:
                raw = bytes([flags, 0]) + pkt
        elif r < 0.80:
            raw = bytes([flags, 0]) + rng.choice([
                b"\x05a.b\\c\x00",
                b"\x03\x01\x02\x7f\x00",
                b"\x05a b c\x00",
            ])
        else:
            raw = bytes([flags, 0]) + rng.choice([
                b"\xc0\x00",  # self loop
                b"\xc0\xff",  # OOB pointer
                b"\x80abc\x00",  # invalid label type
                b"\x05ab",  # truncated label
                b"\x00",  # root
            ])
        return _clip(raw, lo, hi, rng)

    if alphabet == "glob_pair":
        if hi == 1:
            return b"\x00"
        max_p = min(48, hi - 1)
        r = rng.random()
        if r < 0.65:
            text = bytes(rng.choice(b"abcdef0123_/") for _ in range(rng.randint(0, min(20, max_p))))
            pat = bytearray()
            i = 0
            while i < len(text) and len(pat) < max_p - 2:
                m = rng.random()
                if m < 0.25:
                    pat.append(ord("*"))
                    i += rng.randint(0, min(4, len(text) - i))
                elif m < 0.45:
                    pat.append(ord("?"))
                    i += 1
                else:
                    pat.append(text[i])
                    i += 1
            if i < len(text) and len(pat) < max_p:
                pat.append(ord("*"))
            return _clip(_pack_pair(bytes(pat), text, hi), lo, hi, rng)
        pat_b = rng.choice([b"", b"*", b"a\\*b", b"a\\?b", b"a**b", b"bad\\", b"xyz"])
        txt_b = rng.choice([b"", b"a*b", b"axb", b"hello", b"bad\\"])
        return _clip(_pack_pair(pat_b, txt_b, hi), lo, hi, rng)

    if alphabet == "regex_pair":
        if hi == 1:
            return b"\x00"
        max_p = min(24, hi - 1)
        pat_b, txt_b = _gen_regex_pair(rng, max_p, max_t=48)
        return _clip(_pack_pair(pat_b, txt_b, hi), lo, hi, rng)

    if alphabet == "fix16_pair":
        pool = [
            0,
            1,
            -1,
            255,
            -255,
            0x00010000,
            -0x00010000,
            0x00020000,
            -0x00030000,
            0x0000FFFF,
            0x7FFFFFFF,
            -0x80000000,
            rng.randint(-0x01000000, 0x01000000),
            rng.randint(-0x80000000, 0x7FFFFFFF),
        ]
        a = rng.choice(pool)
        b = rng.choice(pool)
        return _clip(struct.pack("<ii", a, b), lo, hi, rng)

    if alphabet == "bitstream":
        r = rng.random()
        if r < 0.60:
            t_log = rng.randint(5, 10)
            total = 1 << t_log
            if rng.random() < 0.5:
                half = total // 2
                counts = [half, half]
            else:
                counts = [total - 4, 2, 0, 0, -1, -1]
            raw = _encode_fse_bitstream_header(t_log, counts)
            if len(raw) < 4 and hi >= 4:
                raw += b"\x00" * (4 - len(raw))
        elif r < 0.80:
            raw = bytes(rng.randrange(256) for _ in range(rng.randint(1, min(3, hi))))
        else:
            raw = bytes(rng.randrange(256) for _ in range(rng.randint(1, min(24, hi))))
        return _clip(raw, lo, hi, rng)

    if alphabet == "cbor":
        r = rng.random()
        if r < 0.75:
            major = rng.randint(0, 7)
            val = rng.choice([
                rng.randint(0, 23),
                rng.randint(24, 255),
                rng.randint(256, 65535),
                rng.randint(65536, 0xFFFFFFFF),
                rng.getrandbits(64),
            ])
            raw = _encode_cbor_uint(major, val)
        else:
            raw = rng.choice([
                bytes([(rng.randint(0, 7) << 5) | rng.choice([28, 29, 30, 31])]),
                b"\x18",  # truncated 1-byte
                b"\x19\x01",  # truncated 2-byte
                b"\x1a\x00\x01",  # truncated 4-byte
                b"\x1b\x00\x01\x02\x03",  # truncated 8-byte
            ])
        return _clip(raw, lo, hi, rng)

    if alphabet == "asn1_der":
        r = rng.random()
        if r < 0.60:
            nbytes = rng.choice([1, 1, 2, 3, 4])
            val = bytes(rng.randrange(256) for _ in range(nbytes))
            if val[0] & 0x80:
                val = b"\x00" + val
            hdr = bytes([0x02, 0x81, len(val)]) if rng.random() < 0.25 else bytes([0x02, len(val)])
            raw = hdr + val
        else:
            raw = rng.choice([
                b"\x02\x00",
                b"\x02\x01\x80",
                b"\x02\x80\x01\x00",
                b"\x02\x85\x00\x00\x00\x00\x01",
                b"\x02\x05\x00\x80\x00\x00\x00",
                b"\x04\x01\x00",
                b"\x02\x04\x01\x02",  # truncated
            ])
        return _clip(raw, lo, hi, rng)

    if alphabet == "http_chunked":
        flag = rng.choice([0, 1])
        r = rng.random()
        if r < 0.55:
            chunks_b: list[bytes] = []
            for _ in range(rng.randint(0, 3)):
                clen = rng.randint(1, 12)
                ext = b";ext=1" if rng.random() < 0.25 else b""
                hstr = (f"{clen:x}" if rng.random() < 0.5 else f"{clen:X}").encode()
                chunks_b.append(hstr + ext + b"\r\n" + bytes(rng.choice(_ASCII_WORD) for _ in range(clen)) + b"\r\n")
            trailer = b"X-T: 1\r\n\r\n" if (flag and rng.random() < 0.4) else b"\r\n"
            raw = bytes([flag]) + b"".join(chunks_b) + b"0\r\n" + trailer
        elif r < 0.80:
            raw = bytes([flag]) + rng.choice([b"5\r\nhel", b"0\r\n", b"a\r\n12345", b""])
        else:
            raw = bytes([flag]) + rng.choice([b"G\r\n", b"5\nhello\n", b"12345678901234567\r\n", b"-1\r\n"])
        return _clip(raw, lo, hi, rng)

    if alphabet == "fastlz_l1":
        if rng.random() < 0.70:
            raw = _encode_fastlz_l1_stream(rng, hi)
        else:
            raw = rng.choice([b"", b"\x10ab", b"\x20\xff", b"\xe0\x05\xff", bytes(rng.randrange(256) for _ in range(rng.randint(1, min(16, hi))))])
        return _clip(raw, lo, hi, rng)

    if alphabet == "fastlz_l2":
        if rng.random() < 0.70:
            raw = _encode_fastlz_l2_stream(rng, hi)
        else:
            raw = rng.choice([b"", b"\x30ab", b"\x20\x00\x40\xff", b"\x20A\xff\xff\xff", bytes(rng.randrange(256) for _ in range(rng.randint(1, min(16, hi))))])
        return _clip(raw, lo, hi, rng)

    if alphabet == "hs_stream":
        if rng.random() < 0.70:
            toks: list[tuple[str, int, int]] = [("lit", rng.choice(b"abcdef0123"), 0) for _ in range(rng.randint(1, 6))]
            produced = len(toks)
            for _ in range(rng.randint(0, 6)):
                if rng.random() < 0.5:
                    toks.append(("lit", rng.randrange(256), 0))
                    produced += 1
                else:
                    dist = rng.randint(1, min(produced, 256))
                    cnt = rng.randint(1, 16)
                    toks.append(("ref", dist, cnt))
                    produced += cnt
            raw = _encode_hs_tokens(toks)
        else:
            raw = rng.choice([b"", b"\x80", b"\x00", b"\x00\x00\x00\x00", b"\xff\xff\xff\xff", bytes(rng.randrange(256) for _ in range(rng.randint(1, min(12, hi))))])
        return _clip(raw, lo, hi, rng)

    if alphabet == "fse_counts":
        if rng.random() < 0.75:
            raw = _make_valid_fse_counts(rng, hi)
        else:
            raw = rng.choice([
                _encode_fse_counts_table(5, [10, 10]),  # invalid sum != 32
                _encode_fse_counts_table(15, [16384, 16384]),  # tableLog > max
                _encode_fse_counts_table(4, [8, 8]),  # tableLog < min
                b"\x05\x10\x10\x00",  # truncated counts
                b"",
            ])
        return _clip(raw, lo, hi, rng)

    raise ValueError(f"unknown alphabet {alphabet!r}")


def fuzz_inputs(fuzz: dict[str, Any], count: int, seed: int) -> list[bytes]:
    alphabet = fuzz.get("alphabet", "bytes")
    if alphabet not in _FUZZ_ALPHABET_SET:
        raise ValueError(f"unknown alphabet {alphabet!r}")
    lo = max(0, int(fuzz.get("min_len", 0)))
    hi = max(lo, int(fuzz.get("max_len", 64)))
    rng = random.Random(seed)
    return [_gen_one(alphabet, lo, hi, rng) for _ in range(count)]


def _bytes_extra_patterns(n: int) -> list[tuple[str, bytes]]:
    if n <= 0:
        return []
    pats: list[tuple[str, bytes]] = [
        (f"rev_ramp_{n}", bytes((255 - i) & 0xFF for i in range(n))),
        (f"alt55_{n}", bytes(0x55 if i % 2 == 0 else 0xAA for i in range(n))),
        (f"altaa_{n}", bytes(0xAA if i % 2 == 0 else 0x55 for i in range(n))),
        (f"bit0_{n}", b"\x01" + bytes(n - 1)),
        (f"msb0_{n}", b"\x80" + bytes(n - 1)),
        (f"msblast_{n}", bytes(n - 1) + b"\x80"),
        (f"smax_{n}", bytes(0x7F if i % 2 == 0 else 0x80 for i in range(n))),
        (f"ascii_{n}", bytes(0x21 + (i % 94) for i in range(n))),
        (f"stride7_{n}", bytes((i * 7 + 3) & 0xFF for i in range(n))),
        (f"stride31_{n}", bytes((i * 31 + 17) & 0xFF for i in range(n))),
    ]
    for k in range(1, 20):
        state = (0x9E3779B9 * k + n) & 0xFFFFFFFF
        buf = bytearray(n)
        for i in range(n):
            state = (state * 1664525 + 1013904223) & 0xFFFFFFFF
            buf[i] = (state >> 24) & 0xFF
        pats.append((f"pat{k}_{n}", bytes(buf)))
    return pats


def _curated_edge_vectors(alphabet: str) -> list[tuple[str, bytes]]:
    if alphabet == "hex":
        vecs = [
            b"0000", b"ffff", b"FFFF", b"09AZ", b"a0a0",
            b"G000", b"000G", b"d800", b"1234", b"\x00\x00\x00\x00",
            b"1aF0", b"zzzz",
        ]
        return [(f"hex_{s.hex()}", s) for s in vecs]

    if alphabet == "json_esc":
        vecs = [
            b"", b"\\u0041", b"\\u007f", b"\\u0080", b"\\u07ff", b"\\u0800", b"\\uffff",
            b"\\ud800\\udc00", b"\\udbff\\udfff", b"\\ud800\\u0041", b"\\ud800", b"\\udc00",
            b"\\u12", b"\\x0041", b"\\u00e9tail",
        ]
        return [(f"esc_{s.hex()}", s) for s in vecs]

    if alphabet == "http":
        vecs = [
            b"\x00\r\n\r\n", b"\x00\n\n", b"\x00\r\n", b"\x00\r\nX", b"\x00",
            b"\x03\r\n\r\n", b"\x00\r\n\rX", b"\x00GET / HTTP/1.1\r\nA: b\r\n\r\n",
            b"\x02a\n\r\n", b"\x00\r\r\n\r\n",
            b"\x00POST / HTTP/1.0\r\nContent-Length: 0\r\n\r\n",
            b"\x01\n\r\n\r\n",
        ]
        return [(f"http_{s.hex()}", s) for s in vecs]

    if alphabet == "http_version":
        vecs = [
            b"HTTP/1.0\r\n", b"HTTP/1.9\r\n", b"HTTP/1.:\r\n", b"HTTP/2.0\r\n",
            b"HTTP/1.1", b"HTTP/1.", b"", b"http/1.1\r\n", b"HTTP/1.1 200", b"HTTX/1.1\r\n",
            b"HTTP/1.5\r\n", b"HTTP/1.1\n",
        ]
        return [(f"ver_{s.hex()}", s) for s in vecs]

    if alphabet == "ascii_text":
        vecs = [
            b"", b" ", b"\t\r\n", b"a", b"abc   \t\r\n", b"  lead  trail  ",
            b"a,b,c", b",,,a,,b,", b"one\ttwo\tthree", b"x\n\ry\t",
            b"\x7f\x01  ", b"a" * 40 + b"   ",
        ]
        return [(f"txt_{i}", s) for i, s in enumerate(vecs)]

    if alphabet == "ascii_pair":
        pairs = [
            (b"", b""), (b"abc", b"ABC"), (b"abc", b"abd"), (b"abc", b"abcd"),
            (b"abcd", b"abc"), (b"AbC123", b"aBc123"), (b"aaaaa", b"aaa"),
            (b"abacabacaba", b"acaba"), (b"xyz", b"w"), (b"A", b"a"),
            (b"hello world", b"world"), (b"\x80\xff", b"\x80\xfe"),
        ]
        return [(f"pair_{i}", _pack_pair(a, b)) for i, (a, b) in enumerate(pairs)]

    if alphabet == "base64":
        vecs = [
            b"AA==", b"Zg==", b"Zm8=", b"Zm9v", b"Zm9vYg==", b"Zm9vYmE=",
            b"Zm9vYmFy", b"////", b"++++", b"YWJj\nZGVm", b"SGVsbG8gV29ybGQh", b"======",
        ]
        return [(f"b64_{i}", s) for i, s in enumerate(vecs)]

    if alphabet == "base32":
        vecs = [
            b"", b"MY", b"MZXQ", b"MZXW6", b"MZXW6YQ", b"mzxw6ytb",
            b"018-A B\tC", b"234567", b"AAAAAAA", b"MZXW6!", b"9999", b"JBSWY3DPEHPK3PXP",
        ]
        return [(f"b32_{i}", s) for i, s in enumerate(vecs)]

    if alphabet == "utf8":
        vecs = [
            b"", b"ASCII", b"\x7f", b"\xc2\x80", b"\xdf\xbf", b"\xe0\xa0\x80",
            b"\xf0\x90\x80\x80", b"\xf4\x8f\xbf\xbf", b"\xc0\xaf", b"\xed\xa0\x80",
            b"\xf4\x90\x80\x80", b"\xe2\x82",
        ]
        return [(f"utf8_{i}", s) for i, s in enumerate(vecs)]

    if alphabet == "u32_cp":
        items = [
            (0, 4), (0x41, 4), (0x7F, 1), (0x80, 2), (0x7FF, 1), (0x800, 3),
            (0xD800, 4), (0xFFFF, 3), (0x10000, 4), (0x10FFFF, 4), (0x110000, 4), (0xFFFFFFFF, 4),
        ]
        return [(f"cp_{i}", struct.pack("<IB", cp, cap)) for i, (cp, cap) in enumerate(items)]

    if alphabet == "varint":
        vecs = [
            b"", b"\x00", b"\x01", b"\x7f", b"\x80\x01", b"\xff\x7f",
            b"\xff\xff\xff\xff\x0f", b"\xff" * 9 + b"\x01", b"\xff" * 9 + b"\x02",
            b"\x80" * 10 + b"\x01", b"\x80\x80", b"\xfe" + b"\xff" * 8 + b"\x01",
        ]
        return [(f"varint_{i}", s) for i, s in enumerate(vecs)]

    if alphabet == "u32_array":
        arrays = [
            [],
            [0],
            [1, 2, 3, 4],
            [4, 3, 2, 1],
            [0, 255, 256, 65535, 65536, 16777215, 16777216, 0xFFFFFFFF],
            [7] * 16,
            [100, 50, 25, 12, 6, 3, 1, 1],
            [5, 0, 0, 0, 10, 0, 20, 0],
            list(range(32)),
            list(range(31, -1, -1)),
            [(i * 2654435761) & 0xFFFFFFFF for i in range(36)],
            [0x80000000, 0x7FFFFFFF, 0, 1],
        ]
        return [(f"u32arr_{i}", b"".join(struct.pack("<I", v) for v in arr)) for i, arr in enumerate(arrays)]

    if alphabet == "svb_stream":
        streams = [
            _encode_svb([]),
            _encode_svb([42]),
            _encode_svb([0x12345678]),
            _encode_svb([1, 300, 70000, 0x20000000]),
            _encode_svb([0, 1, 2, 3, 4]),
            _encode_svb(list(range(16))),
            _encode_svb([i & 0xFF for i in range(32)]),
            _encode_svb([0x10000000 + i for i in range(32)]),
            _encode_svb([i * 100000 for i in range(32)]),
            _encode_svb(list(range(33))),
            _encode_svb([i & 0xFF for i in range(32)] + [0x20000000 + i for i in range(32)]),
            _encode_svb([0xFFFFFFFF] * 7),
        ]
        return [(f"svb_{i}", s) for i, s in enumerate(streams)]

    if alphabet == "json_doc":
        vecs = [
            b"", b"{}", b"[]", b'{"a":1,"b":[true,false,null,-3.14]}',
            b'  { "k" : "v\\n\\"q\\"" }  ', b'/* c1 */ {"x": 1} // c2\n',
            b'{"a":{"b":{"c":[1,2,3]}}}', b"12345", b"-0.5e+10",
            b'{"unclosed": [1, 2', b"/* unterminated", b'"str // not comment /*x*/"',
        ]
        return [(f"jdoc_{i}", s) for i, s in enumerate(vecs)]

    if alphabet == "json_str":
        vecs = [
            b'"', b'hello"', b'a\\"b\\\\c"', b'\\b\\f\\n\\r\\t\\/"',
            b'\\u0041\\uBEEF"', b'\\u123G"', b'\\u12"', b'\\x"',
            b"unclosed", b'a\\"', b'""', b'\x01"',
        ]
        return [(f"jstr_{i}", s) for i, s in enumerate(vecs)]

    if alphabet == "ini":
        vecs = [
            b"", b"[sec]\nk=v\n", b"[s1]\na = 1 ; cmt\nb: 2\n",
            b"# top cmt\n; cmt2\nx=y", b"[bad\nk=v", b"k=v1\n  v2\n",
            b"no_equals_line", b"k=  val  ; inline", b"k=val;not_space",
            b"[a]\r\nk=v\r\n", b"   \t  \n", b"k=" + b"x" * 220,
        ]
        return [(f"ini_{i}", s) for i, s in enumerate(vecs)]

    if alphabet == "url":
        vecs = [
            b"\x00http://example.com/", b"\x00https://u:p@host:8080/p?q=1#f",
            b"\x00http://[::1]:443/a", b"\x00http://[2001:db8::1]/x",
            b"\x01example.com:443", b"\x01[::1]:8443", b"\x00/rel/path?a=b",
            b"\x00*", b"\x00http://bad:99999/", b"\x00http://[::1/",
            b"\x00", b"\x00http://a@b@c/",
        ]
        return [(f"url_{i}", s) for i, s in enumerate(vecs)]

    if alphabet == "dns_wire":
        vecs = [
            b"\x00\x00\x00",
            b"\x00\x00\x03www\x07example\x03com\x00",
            b"\x00\x05\x03com\x00\x03www\xc0\x00",
            b"\x00\x0b\x03com\x00\x04test\xc0\x00\x01a\xc0\x05",
            b"\x01\x00\x05a-b_c\x03com\x00",
            b"\x01\x00\x03a b\x03com\x00",
            b"\x00\x00\x03\x01\x02\x03\x00",
            b"\x00\x00\x04a.b\\\x00",
            b"\x00\x00\xc0\x00",
            b"\x00\x00\xc0\xff",
            b"\x00\x00\x80abc\x00",
            b"\x00\x00\x05ab",
        ]
        return [(f"dns_{i}", s) for i, s in enumerate(vecs)]

    if alphabet == "glob_pair":
        pairs = [
            (b"", b""), (b"*", b""), (b"", b"a"), (b"*", b"hello"),
            (b"h?llo*", b"hello world"), (b"a**b", b"axxxb"), (b"a\\*b", b"a*b"),
            (b"a\\*b", b"axb"), (b"a\\?b", b"a?b"), (b"a\\\\", b"a\\"),
            (b"bad\\", b"bad\\"), (b"*a*b*c*", b"xxayybzzc"),
        ]
        return [(f"glob_{i}", _pack_pair(p, s)) for i, (p, s) in enumerate(pairs)]

    if alphabet == "regex_pair":
        pairs = [
            (b"abc", b"abc"), (b"a.c", b"axc"), (b"a*b", b"aaab"), (b"a+b", b"b"),
            (b"a+b", b"ab"), (b"a?b", b"b"), (b"\\d+", b"12345"),
            (b"\\w+\\s\\w+", b"hi there"), (b"[a-f]+$", b"cafe"),
            (b"[^0-9]+", b"abc9"), (b".*end$", b"start_end"), (b"x", b"y"),
        ]
        return [(f"re_{i}", _pack_pair(p, s)) for i, (p, s) in enumerate(pairs)]

    if alphabet == "fix16_pair":
        pairs = [
            (0, 0), (0x10000, 0x10000), (-0x10000, 0x10000), (0x20000, 0x30000),
            (0x18000, 0x08000), (1, 1), (0x7FFFFFFF, 0x20000), (-0x80000000, 0x10000),
            (0x10000, 0), (0, 0x10000), (-0x7FFFFFFF, -0x7FFFFFFF), (0x0000FFFF, -0x00010001),
        ]
        return [(f"fix16_{i}", struct.pack("<ii", a, b)) for i, (a, b) in enumerate(pairs)]

    if alphabet == "bitstream":
        vecs = [
            b"",
            b"\x00",
            b"\x01\x02",
            b"\x10\x00\x00\x00",
            _encode_fse_bitstream_header(5, [16, 16]) + b"\x00\x00",
            _encode_fse_bitstream_header(6, [32, 16, 0, 0, 0, 8, 4, 4]) + b"\x00\x00",
            _encode_fse_bitstream_header(5, [30, -1, -1]) + b"\x00\x00",
            b"\x0f\x00\x00\x00",
            b"\x00\x80",
            b"\xff" * 8,
            b"\x00" * 8,
            b"\x55\xaa" * 8,
        ]
        return [(f"bits_{i}", s) for i, s in enumerate(vecs)]

    if alphabet == "cbor":
        vecs = [
            b"\x00", b"\x17", b"\x18\x18", b"\x18\xff", b"\x19\x01\x00", b"\x19\xff\xff",
            b"\x1a\x00\x01\x00\x00", b"\x1b\x00\x00\x00\x01\x00\x00\x00\x00",
            b"\x1b\xff\xff\xff\xff\xff\xff\xff\xff", b"\x38\x63", b"\x58\x10", b"\x7a\x12\x34\x56\x78",
        ]
        return [(f"cbor_{i}", s) for i, s in enumerate(vecs)]

    if alphabet == "asn1_der":
        vecs = [
            b"", b"\x02\x01\x00", b"\x02\x01\x7f", b"\x02\x02\x00\x80",
            b"\x02\x04\x7f\xff\xff\xff", b"\x02\x05\x00\x80\x00\x00\x00",
            b"\x02\x01\x80", b"\x02\x00", b"\x02\x81\x01\x05",
            b"\x02\x80\x01\x00", b"\x02\x85\x00\x00\x00\x00\x01", b"\x04\x01\x00",
        ]
        return [(f"der_{i}", s) for i, s in enumerate(vecs)]

    if alphabet == "http_chunked":
        vecs = [
            b"\x000\r\n\r\n", b"\x010\r\n\r\n", b"\x005\r\nhello\r\n0\r\n\r\n",
            b"\x00a;ext=1\r\n0123456789\r\n0\r\n\r\n",
            b"\x013\r\nabc\r\n2\r\nde\r\n0\r\nX: 1\r\n\r\n",
            b"\x005\r\nhel", b"\x001F\r\n" + b"a" * 31 + b"\r\n0\r\n\r\n",
            b"\x00G\r\n", b"\x005\nhello\n", b"\x00",
            b"\x0012345678901234567\r\n", b"\x000\r\n",
        ]
        return [(f"chunk_{i}", s) for i, s in enumerate(vecs)]

    if alphabet == "fastlz_l1":
        vecs = [
            b"",
            b"\x00A",
            b"\x04hello",
            b"\x02abc\x20\x02",  # "abcabc" (len=3, dist=3)
            b"\x00a\xe0\x0a\x00",  # RLE "a"*20 (1 + 19)
            b"\x03abcd\xe0\x06\x03",  # long match len=15, dist=4
            b"\x1f" + bytes(range(65, 97)) + b"\x60\x0f",  # 32B literal + backref
            b"\x10ab",  # truncated literal
            b"\x00A\x20\xff",  # OOB backref after initial literal
            b"\x05abcdef\x40\x05",  # match len=4, dist=6
            b"\x00\x00",
            b"\x0701234567\x80\x07\x03tail\x60\x03",  # mixed stream
        ]
        return [(f"flz1_{i}", s) for i, s in enumerate(vecs)]

    if alphabet == "fastlz_l2":
        vecs = [
            b"",
            b"\x20A",
            b"\x24hello",
            b"\x22abc\x20\x03",  # L2 literal + short match
            b"\x20z\xe0\x0e\x01",  # L2 RLE "z"*24
            b"\x20q\xe0\xff\x01\x01",  # L2 extended 0xFF length chain
            b"\x23abcd\x5f\xff\x00\x01",  # L2 far-distance marker
            b"\x30ab",  # truncated literal
            b"\x20A\x40\xff",  # OOB backref
            b"\x20\x00",
            b"\x3f" + bytes(range(65, 97)) + b"\x60\x10",  # 32B literal + match
            b"\x2701234567\x80\x08\x03tail\x60\x04",  # mixed L2 stream
        ]
        return [(f"flz2_{i}", s) for i, s in enumerate(vecs)]

    if alphabet == "hs_stream":
        vecs = [
            b"",
            _encode_hs_tokens([("lit", ord("A"), 0)]),
            _encode_hs_tokens([("lit", c, 0) for c in b"test"]),
            _encode_hs_tokens([("lit", ord("a"), 0), ("ref", 1, 6)]),
            _encode_hs_tokens([("lit", ord("a"), 0), ("lit", ord("b"), 0), ("ref", 2, 8)]),
            _encode_hs_tokens([("lit", ord("x"), 0), ("ref", 1, 15)]),
            _encode_hs_tokens([("lit", c, 0) for c in b"hello "] + [("ref", 6, 6), ("lit", ord("!"), 0)]),
            b"\x00\x00\x00\x00",
            b"\xff\xff\xff\xff",
            b"\x80",
            b"\x00",
            b"\xaa" * 8,
        ]
        return [(f"hs_{i}", s) for i, s in enumerate(vecs)]

    if alphabet == "fse_counts":
        vecs = [
            _encode_fse_counts_table(5, [16, 16]),
            _encode_fse_counts_table(5, [8, 8, 8, 8]),
            _encode_fse_counts_table(5, [30, -1, -1]),
            _encode_fse_counts_table(5, [16, 0, 0, 16]),
            _encode_fse_counts_table(6, [40, 12, 6, 3, 2, -1]),
            _encode_fse_counts_table(7, [8] * 16),
            _encode_fse_counts_table(8, [128, 64, 32, 16, 8, 4, 0, 0, 2, -1, -1]),
            _encode_fse_counts_table(11, [1024, 512, 256, 128, 64, 32, 16, 8, 4, 2, -1, -1]),
            _encode_fse_counts_table(5, [10, 10]),
            _encode_fse_counts_table(15, [16384, 16384]),
            _encode_fse_counts_table(4, [8, 8]),
            b"",
        ]
        return [(f"fse_{i}", s) for i, s in enumerate(vecs)]

    raise ValueError(f"unknown alphabet {alphabet!r}")


def edge_inputs(fuzz: dict[str, Any], kats: list[dict[str, str]]) -> list[tuple[str, bytes]]:
    """Deterministic stratified visible edge vectors (always >= 12 unique unless domain < 12)."""
    alphabet = fuzz.get("alphabet", "bytes")
    if alphabet not in _FUZZ_ALPHABET_SET:
        raise ValueError(f"unknown alphabet {alphabet!r}")
    lo = max(0, int(fuzz.get("min_len", 0)))
    hi = max(lo, int(fuzz.get("max_len", 64)))

    out: list[tuple[str, bytes]] = []
    for i, k in enumerate(kats):
        out.append((f"unit_{i}", bytes.fromhex(k["in_hex"])))

    if alphabet == "bytes":
        lens = sorted({lo, lo + 1, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 255, 256, hi})
        for n in lens:
            if lo <= n <= hi:
                out.append((f"zeros_{n}", bytes(n)))
                out.append((f"ones_{n}", b"\xff" * n))
                out.append((f"ramp_{n}", bytes(i & 0xFF for i in range(n))))
    else:
        out.extend(_curated_edge_vectors(alphabet))

    seen: set[bytes] = set()
    uniq: list[tuple[str, bytes]] = []
    for name, b in out:
        if b not in seen:
            seen.add(b)
            uniq.append((name, b))

    # Guarantee >= 12 unique stratified vectors for fixed/narrow `bytes` domains (e.g. tinyaes_mixcolumns)
    if alphabet == "bytes" and len(uniq) < 12 and hi >= 1:
        extra_lens = [max(1, lo)]
        if hi > extra_lens[0]:
            extra_lens.append(hi)
        for n in extra_lens:
            for name, b in _bytes_extra_patterns(n):
                if b not in seen:
                    seen.add(b)
                    uniq.append((name, b))
                    if len(uniq) >= 12:
                        break
            if len(uniq) >= 12:
                break

    return uniq


def list_task_ids(*, include_held_out: bool = False) -> list[str]:
    return [t["id"] for t in task_entries(include_held_out=include_held_out)]


__all__ = [
    "SlicedTask",
    "slice_task",
    "task_entries",
    "task_entry",
    "project_info",
    "list_task_ids",
    "fuzz_inputs",
    "edge_inputs",
    "FUZZ_ALPHABETS",
    "extract_function",
    "extract_macro",
    "extract_decl",
    "expand_macro_functions",
    "parse_c_signature",
    "rename_exported",
    "strip_comments",
    "mask_c",
    "mask_dead_if0",
    "count_code_lines",
    "KEEP_OFF",
    "KEEP_ON",
    "_manifest",
    "_public_manifest",
    "_held_out_manifest",
    "_held_out_task_id_set",
]
