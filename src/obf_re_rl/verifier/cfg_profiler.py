"""Zero-CU post-``-O2`` LLVM-18 IR / CFG static profiler.

Pure-Python parser over textual LLVM-18 IR (``.ll``) emitted by
``clang -O2 -S -emit-llvm`` plus ELF/x86 metrics from :class:`StaticMetrics`.
Requires zero external LLVM tools (no ``opt-18``, ``llvm-dis-18``, or
``llvmlite``), so it works identically on host and inside air-gapped Docker.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping
from typing import Any
from xml.sax.saxutils import escape, quoteattr

from ..protocol import TargetFunctionSpec
from .compiler import Toolchain, ToolError, get_toolchain

MANDATORY_PROFILE_KEYS: tuple[str, ...] = (
    "bb_count",
    "edge_count",
    "cyclomatic_complexity",
    "loop_count",
    "max_loop_depth",
    "arith_ops",
    "branch_ops",
    "const_count",
    "orig_text_bytes",
    "orig_rodata_bytes",
)

EXTENDED_PROFILE_KEYS: tuple[str, ...] = (
    "ir_inst_count",
    "cond_br_count",
    "uncond_br_count",
    "switch_count",
    "indirectbr_count",
    "phi_count",
    "select_count",
    "call_count",
    "alloca_count",
    "load_count",
    "store_count",
    "gep_count",
    "add_sub_count",
    "mul_div_count",
    "bitwise_count",
    "shift_count",
    "icmp_count",
    "int_const_count",
    "vector_op_count",
    "text_bytes",
    "rodata_bytes",
    "x86_insn_count",
    "x86_bb_count",
)

CANONICAL_PROFILE_KEYS: tuple[str, ...] = MANDATORY_PROFILE_KEYS + EXTENDED_PROFILE_KEYS

_DEFINE_RE = re.compile(r'^define\b[^@]*@(?:(?:"((?:[^"\\]|\\.)+)")|([^\s(]+))\s*\(')
_LABEL_LINE_RE = re.compile(r'^(?:"((?:[^"\\]|\\.)+)"|([A-Za-z0-9$._-]+)):$')
_ASSIGN_RE = re.compile(r'^(?:%(?:"(?:[^"\\]|\\.)+"|[A-Za-z0-9$._-]+))\s*=\s*(.+)$')
_LABEL_REF_RE = re.compile(r'\blabel\s+%(?:"((?:[^"\\]|\\.)+)"|([A-Za-z0-9$._-]+))')
_UNNAMED_ARG_RE = re.compile(r"(?<![A-Za-z0-9_$.])%(\d+)\b")
_QUOTED_STR_RE = re.compile(r'"(?:[^"\\]|\\.)*"')
_VECTOR_TYPE_RE = re.compile(r"<\s*(?:vscale\s+x\s+)?\d+\s+x\s+")

# Constant-counting cleanup regexes (applied after stripping quoted strings)
_TRAILING_META_RE = re.compile(r",\s*![A-Za-z0-9_.-]+\s+![A-Za-z0-9_.-]+")
_ATTR_GROUP_RE = re.compile(r"#\d+")
_ALIGN_RE = re.compile(r"\balign\s+\d+\b")
_ADDRSPACE_RE = re.compile(r"\baddrspace\s*\(\s*\d+\s*\)")
_DEREF_RE = re.compile(r"\bdereferenceable(?:_or_null)?\s*\(\s*\d+\s*\)")
_ARRAY_DIM_RE = re.compile(r"\[\s*\d+\s+x\b")
_VEC_DIM_RE = re.compile(r"<\s*(?:vscale\s+x\s+)?\d+\s+x\b")

_INT_ATTR_WORDS = (
    r"(?:(?:noundef|zeroext|signext|nonnull|readonly|writeonly|nocapture|inreg|"
    r"byval|sret|immarg|returned|nofree|noalias|nsw|nuw|exact|disjoint)\s+)*"
)
_TYPED_INT_CONST_RE = re.compile(rf"\bi\d+\s+{_INT_ATTR_WORDS}(-?\d+)\b")
_PHI_INT_CONST_RE = re.compile(r"\[\s*(-?\d+)\s*,")
_BINOP_RHS_INT_CONST_RE = re.compile(r",\s*(-?\d+)\b")

_ADD_SUB_OPS = frozenset({"add", "sub", "fadd", "fsub"})
_MUL_DIV_OPS = frozenset({"mul", "udiv", "sdiv", "urem", "srem", "fmul", "fdiv", "frem"})
_BITWISE_OPS = frozenset({"and", "or", "xor"})
_SHIFT_OPS = frozenset({"shl", "lshr", "ashr"})
_BINOP_OR_ICMP_OPS = _ADD_SUB_OPS | _MUL_DIV_OPS | _BITWISE_OPS | _SHIFT_OPS | {"icmp"}
_VECTOR_EXPLICIT_OPS = frozenset({"insertelement", "extractelement", "shufflevector"})
_TERMINATOR_EDGE_OPS = frozenset(
    {"br", "switch", "indirectbr", "invoke", "callbr", "catchswitch", "catchret", "cleanupret"}
)

_INVALID_XML_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\ud800-\udfff\ufffe\uffff]")
_VALID_TAG_RE = re.compile(r"\A[A-Za-z_][A-Za-z0-9_.-]*\Z")


def _strip_ir_comment(line: str) -> str:
    """Strip LLVM IR ``; ...`` comment outside double-quoted strings."""
    in_str = False
    i = 0
    n = len(line)
    while i < n:
        ch = line[i]
        if in_str:
            if ch == "\\" and i + 1 < n:
                i += 2
                continue
            if ch == '"':
                in_str = False
        else:
            if ch == '"':
                in_str = True
            elif ch == ";":
                return line[:i]
        i += 1
    return line


def _unquoted_delta(text: str, open_ch: str, close_ch: str) -> int:
    """Count net ``open_ch - close_ch`` outside double-quoted strings."""
    delta = 0
    in_str = False
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if in_str:
            if ch == "\\" and i + 1 < n:
                i += 2
                continue
            if ch == '"':
                in_str = False
        else:
            if ch == '"':
                in_str = True
            elif ch == open_ch:
                delta += 1
            elif ch == close_ch:
                delta -= 1
        i += 1
    return delta


_HEADER_CONT_PREFIXES = (
    "{",
    "#",
    "unnamed_addr",
    "local_unnamed_addr",
    "addrspace(",
    "section ",
    "partition ",
    "comdat",
    "align ",
    "gc ",
    "prefix ",
    "prologue ",
    "personality ",
)


def _scan_paren_close(text: str, start: int, depth: int) -> tuple[int, int]:
    """Scan unquoted ``(`` / ``)`` from ``start``; return ``(close_idx_or_-1, new_depth)``."""
    in_str = False
    i = start
    n = len(text)
    while i < n:
        ch = text[i]
        if in_str:
            if ch == "\\" and i + 1 < n:
                i += 2
                continue
            if ch == '"':
                in_str = False
        else:
            if ch == '"':
                in_str = True
            elif ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0:
                    return i, 0
        i += 1
    return -1, depth


def _scan_top_level_braces(text: str, start: int = 0) -> tuple[list[tuple[int, int]], int]:
    """Scan unquoted ``{`` / ``}`` from ``start``; return ``(closed_spans, unclosed_open_idx)``."""
    closed_spans: list[tuple[int, int]] = []
    depth = 0
    cur_open = -1
    in_str = False
    i = start
    n = len(text)
    while i < n:
        ch = text[i]
        if in_str:
            if ch == "\\" and i + 1 < n:
                i += 2
                continue
            if ch == '"':
                in_str = False
        else:
            if ch == '"':
                in_str = True
            elif ch == "{":
                if depth == 0:
                    cur_open = i
                depth += 1
            elif ch == "}" and depth > 0:
                depth -= 1
                if depth == 0 and cur_open != -1:
                    closed_spans.append((cur_open, i))
                    cur_open = -1
        i += 1
    return closed_spans, cur_open


def _peek_next_nonempty(lines: list[str], start_idx: int) -> str | None:
    """Return the next non-empty comment-stripped line at or after ``start_idx``, or ``None``."""
    for idx in range(start_idx, len(lines)):
        clean = _strip_ir_comment(lines[idx]).strip()
        if clean:
            return clean
    return None


def _is_header_continuation(line: str) -> bool:
    """Return True if ``line`` continues a ``define`` header or opens its body block."""
    if line.startswith(_HEADER_CONT_PREFIXES):
        return True
    return line.startswith("!") and "=" not in line


def _scan_body_until_close(text: str, depth: int) -> tuple[str, int]:
    """Scan ``text`` tracking unquoted ``{`` / ``}``; return ``(body_slice, new_depth)``."""
    in_str = False
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if in_str:
            if ch == "\\" and i + 1 < n:
                i += 2
                continue
            if ch == '"':
                in_str = False
        else:
            if ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    return text[:i], 0
        i += 1
    return text, depth


def _extract_function_body(ir_text: str, func_name: str) -> tuple[list[str], str] | None:
    """Locate ``define ... @<func_name>(...) { ... }`` and return ``(body_lines, default_entry_label)``."""
    lines = ir_text.splitlines()
    n = len(lines)
    i = 0
    while i < n:
        raw_clean = _strip_ir_comment(lines[i]).strip()
        if not raw_clean.startswith("define"):
            i += 1
            continue
        m = _DEFINE_RE.match(raw_clean)
        if not m:
            i += 1
            continue
        found_name = m.group(1) if m.group(1) is not None else m.group(2)
        if found_name != func_name:
            i += 1
            continue

        # 1. Scan balanced parameter list (...) anchored at the '(' matched after @func_name
        open_paren = m.end() - 1
        param_parts: list[str] = []
        j = i
        cur_line = raw_clean
        close_paren, paren_depth = _scan_paren_close(cur_line, open_paren, 0)
        if close_paren != -1:
            param_parts.append(cur_line[open_paren + 1 : close_paren])
        else:
            param_parts.append(cur_line[open_paren + 1 :])
            while paren_depth > 0 and j + 1 < n:
                j += 1
                cur_line = _strip_ir_comment(lines[j]).strip()
                if cur_line.startswith(("define ", "declare ")):
                    return None
                close_paren, paren_depth = _scan_paren_close(cur_line, 0, paren_depth)
                if close_paren != -1:
                    param_parts.append(cur_line[:close_paren])
                else:
                    param_parts.append(cur_line)
            if close_paren == -1:
                return None

        params_text = " ".join(param_parts)
        arg_nums = [int(x) for x in _UNNAMED_ARG_RE.findall(params_text)]
        default_entry = str(max(arg_nums) + 1) if arg_nums else "0"

        # 2. Scan strictly after close_paren for the real function-body opening '{',
        # skipping balanced '{ ... }' struct types/constants in prefix/prologue/personality clauses
        brace_pos = -1
        scan_start = close_paren + 1
        while True:
            closed_spans, unclosed_open = _scan_top_level_braces(cur_line, scan_start)
            if unclosed_open != -1:
                brace_pos = unclosed_open
                break
            if closed_spans:
                peek = _peek_next_nonempty(lines, j + 1)
                if peek is None or not _is_header_continuation(peek):
                    brace_pos = closed_spans[-1][0]
                    break
            if j + 1 >= n:
                break
            j += 1
            cur_line = _strip_ir_comment(lines[j]).strip()
            scan_start = 0
            if cur_line.startswith(("define ", "declare ")):
                break

        if brace_pos == -1:
            return None

        # Extract body lines starting after the opening '{'
        body_lines: list[str] = []
        depth = 1
        tail_after_brace = cur_line[brace_pos + 1 :]
        if tail_after_brace.strip():
            body_part, depth = _scan_body_until_close(tail_after_brace, depth)
            if body_part.strip():
                body_lines.append(body_part.strip())

        k = j + 1
        while depth > 0 and k < n:
            clean_line = _strip_ir_comment(lines[k]).strip()
            if clean_line:
                body_part, depth = _scan_body_until_close(clean_line, depth)
                if body_part.strip():
                    body_lines.append(body_part.strip())
            k += 1

        return body_lines, default_entry
    return None


def _parse_blocks(body_lines: list[str], default_entry: str) -> list[tuple[str, list[str]]]:
    """Parse stripped function body lines into ``[(label, [coalesced_instructions])]``."""
    # Pre-scan explicit labels to guard against hypothetical implicit-entry collision
    explicit_labels: set[str] = set()
    for line in body_lines:
        lm = _LABEL_LINE_RE.match(line)
        if lm:
            explicit_labels.add(lm.group(1) if lm.group(1) is not None else lm.group(2))

    entry_label = default_entry if default_entry not in explicit_labels else "__entry__"

    blocks: list[tuple[str, list[str]]] = []
    cur_insts: list[str] | None = None
    accum: list[str] = []
    bracket_depth = 0

    def _ensure_entry_block() -> list[str]:
        nonlocal cur_insts
        if cur_insts is None:
            cur_insts = []
            blocks.append((entry_label, cur_insts))
        return cur_insts

    def _flush_accum() -> None:
        nonlocal bracket_depth
        if accum:
            _ensure_entry_block().append(" ".join(accum))
            accum.clear()
            bracket_depth = 0

    for line in body_lines:
        if not line:
            continue
        lm = _LABEL_LINE_RE.match(line)
        if lm:
            if accum:
                _flush_accum()
            lbl = lm.group(1) if lm.group(1) is not None else lm.group(2)
            cur_insts = []
            blocks.append((lbl, cur_insts))
            continue

        if bracket_depth > 0:
            accum.append(line)
            bracket_depth += _unquoted_delta(line, "[", "]")
            if bracket_depth <= 0:
                _flush_accum()
            continue

        delta = _unquoted_delta(line, "[", "]")
        if delta > 0:
            _ensure_entry_block()
            accum.append(line)
            bracket_depth = delta
        else:
            _ensure_entry_block().append(line)

    if accum:
        _flush_accum()
    return blocks


def _extract_label_targets(rhs: str) -> list[str]:
    targets: list[str] = []
    for m in _LABEL_REF_RE.finditer(rhs):
        lbl = m.group(1) if m.group(1) is not None else m.group(2)
        if lbl is not None:
            targets.append(lbl)
    return targets


def _count_int_constants(op: str, rhs_no_str: str) -> int:
    """Count integer literal constants in an LLVM-18 IR instruction RHS (strings pre-stripped)."""
    cleaned = _TRAILING_META_RE.sub("", rhs_no_str)
    cleaned = _ATTR_GROUP_RE.sub("", cleaned)
    cleaned = _ALIGN_RE.sub("", cleaned)
    cleaned = _ADDRSPACE_RE.sub("", cleaned)
    cleaned = _DEREF_RE.sub("", cleaned)
    cleaned = _ARRAY_DIM_RE.sub("[", cleaned)
    cleaned = _VEC_DIM_RE.sub("<", cleaned)

    count = len(_TYPED_INT_CONST_RE.findall(cleaned))
    if op == "phi":
        count += len(_PHI_INT_CONST_RE.findall(cleaned))
    elif op in _BINOP_OR_ICMP_OPS:
        count += len(_BINOP_RHS_INT_CONST_RE.findall(cleaned))
    return count


def _compute_loops(
    block_order: list[str],
    succs: dict[str, list[str]],
) -> tuple[int, int]:
    """Compute ``(loop_count, max_loop_depth)`` via non-recursive RPO dominators & natural loops."""
    if not block_order:
        return 0, 0

    entry = block_order[0]
    visited: set[str] = {entry}
    postorder: list[str] = []
    stack: list[tuple[str, int]] = [(entry, 0)]
    while stack:
        u, idx = stack[-1]
        nbrs = succs[u]
        if idx < len(nbrs):
            stack[-1] = (u, idx + 1)
            v = nbrs[idx]
            if v not in visited:
                visited.add(v)
                stack.append((v, 0))
        else:
            stack.pop()
            postorder.append(u)

    rpo = list(reversed(postorder))
    reach = set(rpo)

    preds: dict[str, list[str]] = {u: [] for u in rpo}
    for u in rpo:
        for v in succs[u]:
            if v in reach:
                preds[v].append(u)

    dom: dict[str, set[str]] = {u: set(reach) for u in rpo}
    dom[entry] = {entry}
    changed = True
    while changed:
        changed = False
        for u in rpo:
            if u == entry:
                continue
            ps = preds[u]
            new_dom = (set.intersection(*(dom[p] for p in ps)) | {u}) if ps else {u}
            if new_dom != dom[u]:
                dom[u] = new_dom
                changed = True

    loops_by_header: dict[str, set[str]] = {}
    for u in rpo:
        for h in succs[u]:
            if h in reach and h in dom[u]:
                body = loops_by_header.setdefault(h, {h})
                if u not in body:
                    body.add(u)
                    work = [u]
                    while work:
                        cur = work.pop()
                        for p in preds[cur]:
                            if p not in body:
                                body.add(p)
                                work.append(p)

    loop_count = len(loops_by_header)
    max_loop_depth = max(
        (sum(1 for body in loops_by_header.values() if n in body) for n in rpo),
        default=0,
    )
    return loop_count, max_loop_depth


def profile_llvm_ir(
    ir_text: str,
    *,
    func_name: str = "target_fn",
    text_bytes: int = 0,
    rodata_bytes: int = 0,
    x86_insn_count: int = 0,
    x86_bb_count: int = 0,
) -> dict[str, Any]:
    """Parse textual LLVM-18 IR for ``func_name`` and return the canonical 33-key CFG profile."""
    tb = max(0, int(text_bytes))
    rb = max(0, int(rodata_bytes))
    xi = max(0, int(x86_insn_count))
    xb = max(0, int(x86_bb_count))

    extracted = _extract_function_body(ir_text or "", func_name)
    blocks = _parse_blocks(extracted[0], extracted[1]) if extracted is not None else []

    ir_inst_count = 0
    cond_br_count = 0
    uncond_br_count = 0
    switch_count = 0
    indirectbr_count = 0
    phi_count = 0
    select_count = 0
    call_count = 0
    alloca_count = 0
    load_count = 0
    store_count = 0
    gep_count = 0
    add_sub_count = 0
    mul_div_count = 0
    bitwise_count = 0
    shift_count = 0
    icmp_count = 0
    int_const_count = 0
    vector_op_count = 0

    block_order: list[str] = []
    block_set: set[str] = set()
    raw_succs: dict[str, list[str]] = {}
    for lbl, _insts in blocks:
        if lbl not in block_set:
            block_set.add(lbl)
            block_order.append(lbl)
            raw_succs[lbl] = []

    for lbl, insts in blocks:
        succ_list = raw_succs[lbl]
        for inst in insts:
            am = _ASSIGN_RE.match(inst)
            rhs = am.group(1).strip() if am else inst.strip()
            if not rhs:
                continue

            parts = rhs.split(None, 2)
            op = parts[0]
            if op in ("tail", "musttail", "notail") and len(parts) >= 2 and parts[1] == "call":
                op = "call"

            is_dbg_call = op == "call" and "@llvm.dbg." in rhs
            if is_dbg_call:
                continue

            ir_inst_count += 1

            if op in _TERMINATOR_EDGE_OPS:
                targets = _extract_label_targets(rhs)
                if op == "br":
                    if len(targets) >= 2:
                        cond_br_count += 1
                    elif len(targets) == 1:
                        uncond_br_count += 1
                elif op == "switch":
                    switch_count += 1
                elif op == "indirectbr":
                    indirectbr_count += 1
                elif op in ("invoke", "callbr") and "@llvm.dbg." not in rhs:
                    call_count += 1
                for t in targets:
                    if t in block_set and t not in succ_list:
                        succ_list.append(t)
            elif op == "call":
                call_count += 1
            elif op == "phi":
                phi_count += 1
            elif op == "select":
                select_count += 1
            elif op == "alloca":
                alloca_count += 1
            elif op == "load":
                load_count += 1
            elif op == "store":
                store_count += 1
            elif op == "getelementptr":
                gep_count += 1
            elif op in _ADD_SUB_OPS:
                add_sub_count += 1
            elif op in _MUL_DIV_OPS:
                mul_div_count += 1
            elif op in _BITWISE_OPS:
                bitwise_count += 1
            elif op in _SHIFT_OPS:
                shift_count += 1
            elif op == "icmp":
                icmp_count += 1

            rhs_no_str = _QUOTED_STR_RE.sub('""', rhs)
            if op in _VECTOR_EXPLICIT_OPS or _VECTOR_TYPE_RE.search(rhs_no_str):
                vector_op_count += 1
            int_const_count += _count_int_constants(op, rhs_no_str)

    bb_count = len(block_order)
    edge_count = sum(len(v) for v in raw_succs.values())
    cyclomatic_complexity = max(1, edge_count - bb_count + 2) if bb_count > 0 else 1
    loop_count, max_loop_depth = _compute_loops(block_order, raw_succs)

    arith_ops = add_sub_count + mul_div_count + bitwise_count + shift_count
    branch_ops = cond_br_count + uncond_br_count + switch_count + indirectbr_count

    return {
        # Mandatory keys (10)
        "bb_count": bb_count,
        "edge_count": edge_count,
        "cyclomatic_complexity": cyclomatic_complexity,
        "loop_count": loop_count,
        "max_loop_depth": max_loop_depth,
        "arith_ops": arith_ops,
        "branch_ops": branch_ops,
        "const_count": int_const_count,
        "orig_text_bytes": tb,
        "orig_rodata_bytes": rb,
        # Extended ARCH-6 keys (23)
        "ir_inst_count": ir_inst_count,
        "cond_br_count": cond_br_count,
        "uncond_br_count": uncond_br_count,
        "switch_count": switch_count,
        "indirectbr_count": indirectbr_count,
        "phi_count": phi_count,
        "select_count": select_count,
        "call_count": call_count,
        "alloca_count": alloca_count,
        "load_count": load_count,
        "store_count": store_count,
        "gep_count": gep_count,
        "add_sub_count": add_sub_count,
        "mul_div_count": mul_div_count,
        "bitwise_count": bitwise_count,
        "shift_count": shift_count,
        "icmp_count": icmp_count,
        "int_const_count": int_const_count,
        "vector_op_count": vector_op_count,
        "text_bytes": tb,
        "rodata_bytes": rb,
        "x86_insn_count": xi,
        "x86_bb_count": xb,
    }


def profile_function(
    task: TargetFunctionSpec,
    toolchain: Toolchain | None = None,
) -> dict[str, Any]:
    """Emit post-``-O2`` LLVM-18 IR for ``task`` and return its canonical CFG/IR/ELF profile."""
    tc = toolchain if toolchain is not None else get_toolchain(task.toolchain or "x86_64_clang")
    source = task.ground_truth_c_code
    func_name = task.exported_symbol or "target_fn"

    metrics = task.orig_metrics
    if metrics is None:
        try:
            from .diff_harness import orig_shared_object

            so_path = orig_shared_object(task, tc)
            metrics = tc.static_metrics(source, so_path)
        except (ToolError, OSError, ValueError, RuntimeError):
            metrics = None

    text_bytes = int(metrics.text_bytes) if metrics is not None else 0
    rodata_bytes = int(metrics.rodata_bytes) if metrics is not None else 0
    x86_insn_count = int(metrics.instruction_count) if metrics is not None else 0
    x86_bb_count = int(metrics.basic_block_count) if metrics is not None else 0

    ok, ir_text, _stderr = tc.emit_llvm_ir(source, task.abi_header)
    return profile_llvm_ir(
        ir_text if ok else "",
        func_name=func_name,
        text_bytes=text_bytes,
        rodata_bytes=rodata_bytes,
        x86_insn_count=x86_insn_count,
        x86_bb_count=x86_bb_count,
    )


def _xml_clean(text: str) -> str:
    return _INVALID_XML_RE.sub("", text)


def _format_profile_value(val: Any) -> str:
    if val is None:
        return ""
    if isinstance(val, bool):
        return "true" if val else "false"
    if isinstance(val, int):
        return str(val)
    if isinstance(val, float):
        return f"{val:.6g}" if math.isfinite(val) else str(val)
    if isinstance(val, (dict, list, tuple)):
        try:
            return json.dumps(val, sort_keys=True, ensure_ascii=True, default=str)
        except TypeError:
            try:
                return json.dumps(val, sort_keys=False, ensure_ascii=True, default=str)
            except (TypeError, ValueError):
                return str(val)
        except ValueError:
            return str(val)
    return str(val)


def format_cfg_profile_xml(profile: Mapping[str, Any]) -> str:
    """Format a CFG profile dict as a well-formed ``<cfg_profile>...</cfg_profile>`` XML block."""
    if not profile:
        return "<cfg_profile></cfg_profile>"
    ordered_keys = [k for k in CANONICAL_PROFILE_KEYS if k in profile]
    seen = set(ordered_keys)
    ordered_keys.extend(sorted((k for k in profile if k not in seen), key=str))
    lines = ["<cfg_profile>"]
    for k in ordered_keys:
        ks = _xml_clean(str(k))
        vs = escape(_xml_clean(_format_profile_value(profile[k])))
        if _VALID_TAG_RE.match(ks) and not ks.lower().startswith("xml"):
            lines.append(f"  <{ks}>{vs}</{ks}>")
        else:
            lines.append(f"  <metric name={quoteattr(ks)}>{vs}</metric>")
    lines.append("</cfg_profile>")
    return "\n".join(lines)


__all__ = [
    "MANDATORY_PROFILE_KEYS",
    "EXTENDED_PROFILE_KEYS",
    "CANONICAL_PROFILE_KEYS",
    "profile_llvm_ir",
    "profile_function",
    "format_cfg_profile_xml",
]
