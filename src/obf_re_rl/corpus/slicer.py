"""Slice self-contained C functions out of the vendored real open-source corpus.

``slicer`` turns a manifest task entry into a :class:`SlicedTask`: clean C
source (preamble + macros + static helpers + the target function renamed to the
exported ``target_fn``), the ABI header, the trusted test driver and
deterministic edge / fuzz input generators.
"""

from __future__ import annotations

import functools
import random
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .fetch_corpus import load_manifest, project_dir

KEEP_OFF = "//@perturb:off"
KEEP_ON = "//@perturb:on"


# ---------------------------------------------------------------------------
# C scanning helpers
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
            j = src.find("\n", i)
            j = n if j == -1 else j
            for k in range(i, j):
                out[k] = " "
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


def extract_macro(src: str, name: str) -> str:
    pat = re.compile(rf"^[ \t]*#[ \t]*define[ \t]+{re.escape(name)}(?![A-Za-z0-9_])", re.M)
    m = pat.search(src)
    if not m:
        raise KeyError(f"macro {name} not found")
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
    text = src[m.start() : end].rstrip() + "\n"
    return re.sub(r"[ \t]+\\\n", " \\\n", text)  # squeeze upstream's wide line-continuation padding


def extract_function(src: str, name: str) -> str:
    masked = mask_c(src)
    pat = re.compile(rf"(?<![A-Za-z0-9_.>]){re.escape(name)}\s*\(")
    for m in pat.finditer(masked):
        # definition: only return-type tokens may precede the name on its line
        ls = masked.rfind("\n", 0, m.start()) + 1
        prefix = masked[ls : m.start()]
        if prefix.strip() and not re.fullmatch(r"[A-Za-z_][\w\s\*]*", prefix.strip()):
            continue
        if prefix.strip().split(" ")[0] in ("return", "else", "case", "goto", "sizeof"):
            continue
        try:
            close = _match(masked, m.end() - 1, "(", ")")
        except ValueError:
            continue
        k = close + 1
        while k < len(masked) and masked[k] in " \t\r\n":
            k += 1
        if k >= len(masked) or masked[k] != "{":
            continue
        end = _match(masked, k, "{", "}") + 1
        # walk back over declaration lines + leading comment block
        lines = src.split("\n")
        mlines = masked.split("\n")
        li = masked.count("\n", 0, m.start())
        start = li
        while start > 0:
            prev_m = mlines[start - 1].rstrip()
            prev_r = lines[start - 1].strip()
            if not prev_r:
                break
            if prev_m.strip() == "":  # comment-only line
                start -= 1
                continue
            if prev_m.endswith((";", "}", "{")) or prev_m.lstrip().startswith("#"):
                break
            start -= 1
        offset = sum(len(x) + 1 for x in lines[:start])
        return src[offset:end].rstrip() + "\n"
    raise KeyError(f"function {name} not found")


def rename_exported(code: str, name: str) -> str:
    """Rename the definition of ``name`` to ``target_fn`` and drop ``static``/``inline``."""
    masked = mask_c(code)
    pat = re.compile(rf"(?<![A-Za-z0-9_.>]){re.escape(name)}\s*\(")
    m = pat.search(masked)
    if not m:
        raise KeyError(name)
    head = code[: m.start()]
    head = re.sub(r"\b(static|inline|__inline__|__inline)\b[ \t]*", "", head)
    return head + "target_fn(" + code[m.end() :]


def strip_comments(code: str) -> str:
    """Remove comments but keep strings / char literals intact."""
    masked = mask_c(code)
    out = []
    i = 0
    n = len(code)
    while i < n:
        if code.startswith("/*", i) and masked[i] == " ":
            j = code.find("*/", i + 2)
            j = n if j == -1 else j + 2
            out.append(" " * 0)
            i = j
        elif code.startswith("//", i) and masked[i] == " ":
            j = code.find("\n", i)
            i = n if j == -1 else j
        else:
            out.append(code[i])
            i += 1
    text = "".join(out)
    text = re.sub(r"[ \t]+\n", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip() + "\n"


def count_code_lines(code: str) -> int:
    return sum(1 for ln in strip_comments(code).split("\n") if ln.strip())


# ---------------------------------------------------------------------------
# Manifest -> sliced task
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


@functools.lru_cache(maxsize=1)
def _manifest() -> dict:
    return load_manifest()


def project_info(name: str) -> dict:
    for p in _manifest()["projects"]:
        if p["name"] == name:
            return p
    raise KeyError(name)


def task_entries() -> list[dict]:
    return list(_manifest()["tasks"])


def task_entry(task_id: str) -> dict:
    for t in task_entries():
        if t["id"] == task_id:
            return t
    raise KeyError(f"unknown task_id {task_id!r}")


def slice_task(task_id: str) -> SlicedTask:
    entry = task_entry(task_id)
    proj = project_info(entry["project"])
    src = (project_dir(proj["name"]) / entry["source_file"]).read_text(encoding="utf-8", errors="replace")

    preamble = entry.get("preamble", "").rstrip() + "\n"
    header = f"/* sliced from {proj['name']} ({proj['spdx']}) {entry['source_file']} @ {proj['commit'][:10]} */"
    clean_parts: list[str] = [preamble, header]
    marked_parts: list[str] = [KEEP_OFF, preamble, KEEP_ON, header]
    for item in entry["extract"]:
        kind = item["kind"]
        if kind == "verbatim":
            text = item["text"].rstrip() + "\n"
            marked_parts += [KEEP_OFF, text, KEEP_ON]
        elif kind == "macro":
            text = extract_macro(src, item["name"])
            marked_parts.append(text)
        elif kind == "function":
            text = extract_function(src, item["name"])
            if item["name"] == entry["export"]:
                text = rename_exported(text, item["name"])
            marked_parts.append(text)
        else:
            raise ValueError(f"bad extract kind {kind}")
        clean_parts.append(text)
    marked_code = "\n".join(marked_parts)
    original = "\n".join(p.rstrip("\n") + "\n" for p in clean_parts)
    original = re.sub(r"\n{3,}", "\n\n", original)
    return SlicedTask(
        task_id=task_id,
        project=proj["name"],
        license=proj["spdx"],
        source_file=f"{entry['source_file']}",
        source_commit=proj["commit"],
        function_name=entry["function"],
        harness=entry["harness"],
        abi_header=entry["abi"].rstrip() + "\n",
        driver_c=entry["driver"].rstrip() + "\n",
        original_c=original.strip() + "\n",
        marked_c=marked_code,
        fuzz=dict(entry.get("fuzz", {})),
        perturb_hints=dict(entry.get("perturb", {})),
        kats=list(_manifest().get("kats", {}).get(task_id, [])),
        source_lines=count_code_lines(original),
    )


# ---------------------------------------------------------------------------
# Test input generation (bytes in -> driver -> bytes out)
# ---------------------------------------------------------------------------

_HEX = b"0123456789abcdefABCDEF"
_PRINT = bytes(range(0x20, 0x7F))


def _clip(b: bytes, lo: int, hi: int, rng: random.Random) -> bytes:
    if len(b) > hi:
        b = b[:hi]
    if len(b) < lo:
        b = b + bytes(rng.randrange(256) for _ in range(lo - len(b)))
    return b


def _gen_one(alphabet: str, lo: int, hi: int, rng: random.Random) -> bytes:
    if alphabet == "bytes":
        n = rng.choice([lo, hi, rng.randint(lo, hi), rng.randint(lo, min(hi, lo + 24))])
        mode = rng.random()
        if mode < 0.15:
            return bytes([rng.randrange(256)]) * n
        if mode < 0.30:
            return bytes(rng.choice(_PRINT) for _ in range(n))
        return bytes(rng.randrange(256) for _ in range(n))
    if alphabet == "hex":
        s = bytearray(rng.choice(_HEX) for _ in range(rng.randint(lo, hi)))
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
                parts.append(b"\\u%04x" % rng.randrange(0xD800, 0xE000))  # lone surrogate
            elif r < 0.94:
                parts.append(b"\\u%03x" % rng.randrange(0x1000))  # truncated
            else:
                parts.append(bytes(rng.choice(_PRINT) for _ in range(rng.randint(1, 5))))
        return _clip(b"".join(parts), lo, hi, rng)[: max(hi, 0)] if hi else b""
    if alphabet == "http":
        last = rng.choice([0, 0, 0, 1, 2, 3, 4, 7, rng.randrange(256)])
        pieces = [b"GET / HTTP/1.1", b"\r\n", b"\n", b"\r", b"Host: a", b"\r\n\r\n", b"\n\n", b"x", b"\x00"]
        body = b"".join(rng.choice(pieces) for _ in range(rng.randint(0, 7)))
        if rng.random() < 0.5:
            body += rng.choice([b"\r\n\r\n", b"\n\n", b"\r\n\n", b"\n\r\n", b"\r\r\n"])
        if rng.random() < 0.15:
            body += bytes(rng.randrange(256) for _ in range(rng.randint(1, 4)))
        return bytes([last]) + body[: hi - 1]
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
            base = bytearray(b"HTTP/1.%dx" % rng.randrange(10)) + bytes(rng.randrange(256) for _ in range(rng.randint(0, 5)))
        return _clip(bytes(base), lo, hi, rng)[:hi]
    raise ValueError(f"unknown alphabet {alphabet}")


def fuzz_inputs(fuzz: dict[str, Any], count: int, seed: int) -> list[bytes]:
    rng = random.Random(seed)
    alphabet = fuzz.get("alphabet", "bytes")
    lo, hi = int(fuzz.get("min_len", 0)), int(fuzz.get("max_len", 64))
    return [_gen_one(alphabet, lo, hi, rng) for _ in range(count)]


def edge_inputs(fuzz: dict[str, Any], kats: list[dict[str, str]]) -> list[tuple[str, bytes]]:
    """Deterministic structured vectors (visible unit/edge tests)."""
    alphabet = fuzz.get("alphabet", "bytes")
    lo, hi = int(fuzz.get("min_len", 0)), int(fuzz.get("max_len", 64))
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
    elif alphabet == "hex":
        for s in [b"0000", b"ffff", b"FFFF", b"09AZ", b"a0a0", b"G000", b"000G", b"d800", b"1234", b"\x00\x00\x00\x00"]:
            out.append((f"hex_{s.hex()}", s))
    elif alphabet == "json_esc":
        for s in [b"", b"\\u0041", b"\\u007f", b"\\u0080", b"\\u07ff", b"\\u0800", b"\\uffff", b"\\ud800\\udc00",
                  b"\\udbff\\udfff", b"\\ud800\\u0041", b"\\ud800", b"\\udc00", b"\\u12", b"\\x0041", b"\\u00e9tail"]:
            out.append((f"esc_{s.hex()}", s))
    elif alphabet == "http":
        for s in [b"\x00\r\n\r\n", b"\x00\n\n", b"\x00\r\n", b"\x00\r\nX", b"\x00", b"\x03\r\n\r\n", b"\x00\r\n\rX",
                  b"\x00GET / HTTP/1.1\r\nA: b\r\n\r\n", b"\x02a\n\r\n", b"\x00\r\r\n\r\n"]:
            out.append((f"http_{s.hex()}", s))
    elif alphabet == "http_version":
        for s in [b"HTTP/1.0\r\n", b"HTTP/1.9\r\n", b"HTTP/1.:\r\n", b"HTTP/2.0\r\n", b"HTTP/1.1", b"HTTP/1.", b"", b"http/1.1\r\n",
                  b"HTTP/1.1 200", b"HTTX/1.1\r\n"]:
            out.append((f"ver_{s.hex()}", s))
    # de-duplicate, keep order, enforce driver lower bound loosely
    seen: set[bytes] = set()
    uniq = []
    for name, b in out:
        if b not in seen:
            seen.add(b)
            uniq.append((name, b))
    return uniq


def list_task_ids() -> list[str]:
    return [t["id"] for t in task_entries()]


__all__ = [
    "SlicedTask",
    "slice_task",
    "task_entries",
    "task_entry",
    "list_task_ids",
    "fuzz_inputs",
    "edge_inputs",
    "extract_function",
    "extract_macro",
    "strip_comments",
    "mask_c",
    "count_code_lines",
    "KEEP_OFF",
    "KEEP_ON",
]
