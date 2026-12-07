"""Deterministic baseline agents used by tests, mock backends and the selftest.

* :func:`junk_obfuscate` - a generic Blue baseline: keeps the ground-truth logic
  verbatim as a ``static noinline`` implementation and adds an opaque-predicate
  guarded junk block to the exported wrapper. Works for ANY task ABI because the
  wrapper is generated from the ABI prototype. The junk survives ``-O2`` (guarded
  by a ``volatile`` global) and is trivially removable by a competent Red.
* :func:`identity_source` - the ground truth itself (a perfect Red answer / a
  no-op, collapsing Blue answer).
"""

from __future__ import annotations

import re

from ..protocol import TargetFunctionSpec

_PROTO_RE = re.compile(r"(?P<ret>[^;{}()]*?)\btarget_fn\s*\((?P<params>[^)]*)\)\s*;", re.S)


def parse_prototype(abi_header: str) -> tuple[str, list[tuple[str, str]]]:
    """Return (return type, [(param declaration, param name)])."""
    text = re.sub(r"/\*.*?\*/|//[^\n]*", "", abi_header, flags=re.S)
    m = _PROTO_RE.search(text)
    if not m:
        raise ValueError("no target_fn prototype in ABI header")
    ret = m.group("ret").strip().split("\n")[-1].strip()
    ret = re.sub(r"^.*;\s*", "", ret)
    params = []
    raw = m.group("params").strip()
    if raw and raw != "void":
        for p in [x.strip() for x in raw.split(",")]:
            name = re.search(r"([A-Za-z_]\w*)\s*(?:\[[^\]]*\])*\s*$", p)
            params.append((p, name.group(1) if name else ""))
    return ret, params


def identity_source(task: TargetFunctionSpec) -> str:
    return task.ground_truth_c_code


def junk_obfuscate(task: TargetFunctionSpec, expansion: float = 0.6, junk_stmts: int | None = None) -> str:
    """Wrap ground truth in an opaque-predicate junk dispatcher (>= ``expansion`` extra .text)."""
    ret, params = parse_prototype(task.abi_header)
    code = task.ground_truth_c_code
    # rename the (single) definition of target_fn to a static noinline implementation
    code = re.sub(r"\btarget_fn\s*\(", "real_impl(", code, count=1)
    code = re.sub(r"^([^\n]*\breal_impl\s*\()", r"static __attribute__((noinline)) \1", code, count=1, flags=re.M)
    orig_text = (task.orig_metrics.text_bytes if task.orig_metrics else 200)
    n = junk_stmts if junk_stmts is not None else max(6, int(orig_text * expansion / 7))
    args = ", ".join(n_ for _, n_ in params)
    plist = ", ".join(d for d, _ in params) or "void"
    junk = ["    volatile unsigned long acc = (unsigned long)g_opq_a ^ 0x9e3779b97f4a7c15UL;"]
    junk += [f"    acc = acc * {2 * i + 3}UL + (acc >> {i % 13 + 1}) + g_opq_b + {i * 977 + 5};" for i in range(n)]
    junk.append("    g_opq_b = (unsigned)acc;")
    call = f"real_impl({args})"
    body = (
        f"    if (g_opq_a == 0x5eedbeefU) {{\n" + "\n".join(junk) + "\n    }\n"
        + (f"    {call};\n" if ret.strip() == "void" else f"    return {call};\n")
    )
    wrapper = (
        "\nstatic volatile unsigned g_opq_a;\nstatic volatile unsigned g_opq_b;\n"
        f"{ret} target_fn({plist}) {{\n{body}}}\n"
    )
    return code.rstrip() + "\n" + wrapper
