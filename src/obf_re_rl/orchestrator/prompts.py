"""Prompt templates, model-family PromptStrategy plugins, tool-call & C extraction.

Every prompt adapter is registered in :data:`obf_re_rl.registry.PROMPT_STRATEGY_REGISTRY`
so model-specific reasoning/thinking-budget and tool-calling conventions
(``default``, ``spark``, ``qwen3``, ``qwen3_coder``, ``deepseek_r1``, ``gemma``,
``gemma4``, ``phi4``, ``gpt_oss``, ``llm4decompile``) plug in via YAML without
modifying the core orchestration loop.
"""

from __future__ import annotations

import json
import re
from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from obf_re_rl.cloud.base import split_reasoning_and_content
from obf_re_rl.protocol import (
    ModelSpec,
    PassPipelineSpec,
    RedToolCallResponse,
    StartRedSessionResponse,
    TargetFunctionSpec,
)
from obf_re_rl.registry import PROMPT_STRATEGY_REGISTRY

_FENCED_CODE_RE = re.compile(
    r"```(?P<lang>[A-Za-z0-9_+-]*)\s*\n(?P<code>.*?)```",
    re.DOTALL,
)
_TOOL_CALL_TAG_RE = re.compile(
    r"<tool_call\b[^>]*>(.*?)</tool_call>",
    re.DOTALL | re.IGNORECASE,
)
_QWEN_XML_FUNC_RE = re.compile(
    r"<function\s*=\s*([A-Za-z_][A-Za-z0-9_-]*)\s*>(.*?)</function>",
    re.DOTALL | re.IGNORECASE,
)
_QWEN_XML_PARAM_RE = re.compile(
    r"<parameter\s*=\s*([A-Za-z_][A-Za-z0-9_-]*)\s*>(.*?)</parameter>",
    re.DOTALL | re.IGNORECASE,
)
_GEMMA4_CALL_RE = re.compile(
    r"<\|call:([A-Za-z_][A-Za-z0-9_-]*)\s*(\{.*?\})\s*(?:<call\|>|$)",
    re.DOTALL,
)
_HARMONY_TOOL_RE = re.compile(
    r"<\|channel\|>commentary\s+to=(?:functions\.)?([A-Za-z_][A-Za-z0-9_.-]*)\s*"
    r"(?:<\|constrain\|>[^\s<]+)?\s*<\|message\|>(.*?)(?:<\|call\|>|<\|end\|>|$)",
    re.DOTALL | re.IGNORECASE,
)
_OBF_PIPELINE_TAG_RE = re.compile(
    r"<obf_pipeline\b[^>]*>(.*?)</obf_pipeline>",
    re.DOTALL | re.IGNORECASE,
)

BLUE_SYSTEM_PROMPT = (
    "You are Blue, an expert C compiler-resistant binary obfuscation engineer.\n"
    "Your objective is to rewrite the provided C function into semantically IDENTICAL C code "
    "that remains structurally complex and hard to statically reverse engineer AFTER compilation "
    "with `clang -O2 -fPIC -shared` and symbol stripping.\n\n"
    "Hard SLA rules (violating ANY rule yields severe penalty):\n"
    "1. Preserve the EXACT exported symbol name (`target_fn`) and C ABI signature from the ABI header "
    "(the verifier provides `#include \"abi.h\"`).\n"
    "2. Output 100% functionally equivalent, deterministic, UB-free C11 code (must pass ASan/UBSan "
    "and differential fuzz testing on all edge cases).\n"
    "3. Allowed `#include` headers ONLY: `stdint.h`, `stddef.h`, `stdbool.h`, `limits.h`, "
    "`string.h`, `stdlib.h`, `ctype.h`, `assert.h`, `inttypes.h`, `stdalign.h`, `stdarg.h`, "
    "`math.h`, and `\"abi.h\"`. STRICTLY FORBIDDEN (anti-cheat): inline assembly (`asm`/`__asm__`), "
    "`#pragma`, `constructor`/`alias`/`section`/`optnone` attributes, include path/macro tricks, "
    "or any I/O, socket, exec, `dl*`, or `mmap` symbols.\n"
    "4. Resist `clang -O2` dead-code elimination so compiled `.text` expands meaningfully "
    "(e.g. data-dependent predicates, state machines, MBA identities, control-flow flattening), "
    "while staying within the binary size and runtime overhead budgets.\n"
    "5. Respond with ONE complete, self-contained C code block fenced with ```c ... ```."
)

BLUE_PASS_PIPELINE_SYSTEM_PROMPT = (
    "You are Blue (Level 2), an expert LLVM-18 IR obfuscation pass-pipeline architect.\n"
    "Instead of rewriting C manually, compose an ordered LLVM-18 New-Pass-Manager obfuscation "
    "pipeline JSON (`PassPipelineSpec`) that compiles the target C function through "
    "`clang -O2 -fpass-plugin=libObfPass.so` at `pipeline_stage=\"optimizer_last\"` so passes "
    "survive `-O2` while preserving 100% functional equivalence and staying within `.text` "
    "and runtime overhead budgets.\n\n"
    "Available LLVM-18 obfuscation passes (`OBF_PASS_REGISTRY`):\n"
    "- `mba_sub`: Mixed Boolean-Arithmetic substitution of `add`/`sub`/`xor` "
    "(params: `prob` 0..1, `depth` 1..3, `ops` e.g. `\"add,sub,xor\"`, `opaque_zero` 0|1, `seed`)\n"
    "- `const_enc`: Opaque multi-step integer constant encoding "
    "(params: `prob` 0..1, `steps` 1..6, `min_abs` int, `seed`)\n"
    "- `bcf`: Bogus control flow & invariant opaque predicates "
    "(params: `prob` 0..1, `junk` 1..24, `loop` 0|1, `seed`)\n"
    "- `cff`: Control-flow flattening into a state-variable dispatcher loop "
    "(params: `prob` 0..1, `min_blocks` int, `split_straight` 0|1, `seed`)\n\n"
    "Output ONE JSON object wrapped in `<obf_pipeline>...</obf_pipeline>` (or ```json ... ```):\n"
    "<obf_pipeline>\n"
    "{\n"
    "  \"toolchain\": \"x86_64_clang18_obfpass\",\n"
    "  \"pipeline_stage\": \"optimizer_last\",\n"
    "  \"seed\": 42,\n"
    "  \"max_text_ratio\": 8.0,\n"
    "  \"passes\": [\n"
    "    {\"name\": \"mba_sub\", \"enabled\": true, \"params\": {\"prob\": 0.35, \"depth\": 1, \"opaque_zero\": 1}},\n"
    "    {\"name\": \"const_enc\", \"enabled\": true, \"params\": {\"prob\": 0.4, \"steps\": 1}},\n"
    "    {\"name\": \"bcf\", \"enabled\": true, \"params\": {\"prob\": 0.2, \"junk\": 3}},\n"
    "    {\"name\": \"cff\", \"enabled\": true, \"params\": {\"prob\": 1.0, \"min_blocks\": 2, \"split_straight\": 1}}\n"
    "  ]\n"
    "}\n"
    "</obf_pipeline>"
)

RED_SYSTEM_PROMPT = (
    "You are Red, an expert static binary reverse engineer and C deobfuscator.\n"
    "You are given ONLY a C ABI header and stripped x86-64 disassembly of a compiled function.\n"
    "Your objective is to recover clean, minimal, idiomatic C11 source code that is 100% "
    "functionally equivalent to the disassembly.\n\n"
    "Hard SLA rules:\n"
    "1. Preserve the EXACT exported symbol name (`target_fn`) and C ABI signature from the ABI header "
    "(the verifier provides `#include \"abi.h\"`).\n"
    "2. Match the EXACT constants, bit-shifts, multipliers, thresholds, and semantics visible in "
    "the disassembly. NEVER guess constants from memorized open-source libraries — constants may "
    "have been perturbed.\n"
    "3. Simplify obfuscated control flow, dead branches, opaque predicates, and redundant state "
    "to maximize code compression and readability (1:1 bloated translations are penalized).\n"
    "4. Allowed `#include` headers ONLY: `stdint.h`, `stddef.h`, `stdbool.h`, `limits.h`, "
    "`string.h`, `stdlib.h`, `ctype.h`, `assert.h`, `inttypes.h`, `stdalign.h`, `stdarg.h`, "
    "`math.h`, and `\"abi.h\"`. STRICTLY FORBIDDEN (anti-cheat): inline assembly (`asm`/`__asm__`), "
    "`#pragma`, `constructor`/`alias`/`section`/`optnone` attributes, or I/O/socket/exec/dl*/mmap.\n"
    "5. Respond with ONE complete, self-contained C code block fenced with ```c ... ```."
)

COMPACT_CONTEXT_TOOL_NAME = "compact_context"
AGENTIC_RED_TOOLS: tuple[str, ...] = (
    "inspect_binary",
    "run_python_analysis",
    "probe_emulate",
    "compile_and_check_c",
    "submit_final_c",
    COMPACT_CONTEXT_TOOL_NAME,
)
URGENT_TIME_FRACTION_THRESHOLD: float = 0.25
URGENT_TIME_SEC_THRESHOLD: float = 60.0
CONTEXT_PRESSURE_RATIO: float = 0.65

AGENTIC_RED_SYSTEM_PROMPT = (
    "You are Red, an expert reverse engineer working at an air-gapped Linux RE workstation.\n"
    "Your session workspace contains the stripped obfuscated binary `libobf.so`, the target C ABI "
    "header `abi.h`, and persistent scratchpad files (`notes.md`, `draft.c`) that survive across "
    "turns within this session. Your goal is to recover clean, simplified, idiomatic, 100% "
    "functionally equivalent C11 source code for `target_fn` within your wall-clock time budget.\n\n"
    "Wall-Clock Governance & Iterative Workflow:\n"
    "- You are governed by a difficulty-aware wall-clock deadline (NOT an artificial tiny step or "
    "token cap). Every turn begins with a live `[WORKSTATION CLOCK: ...]` status header showing "
    "exact remaining wall-clock seconds, difficulty tier, context token utilization, workspace files, "
    "and best compiled draft status.\n"
    "- Fast Diff-Driven RE Workflow (CRITICAL — avoid wasted turns):\n"
    "  1. Turn 0 ALREADY contains the ABI header and initial disassembly preview. Do NOT repeat "
    "`inspect_binary(mode=\"disasm\")` if all lines are already shown, and avoid `mode=\"decompile\"` "
    "or `mode=\"cfg\"` (they emit noisy pseudo-code/JSON). Only call `inspect_binary` to fetch "
    "truncated disasm offsets or `.rodata` tables.\n"
    "  2. Trace x86-64 registers symbolically (`rdi, rsi, rdx, rcx, r8, r9`, return in `rax`). "
    "Recognize `clang -O2` magic-multiplier division/modulo idioms (`imul` + `shr`, e.g., "
    "`0x80078071` -> `% 65521`, `0x179baa6bb6398b7` -> `/ 5552`) instead of copying magic constants "
    "literally. Check exact perturbed constants, thresholds, shifts, and negative error codes "
    "(`0xfffffffd == -3`, `0xffffffff == -1`).\n"
    "  3. Skip `run_python_analysis`/Z3 unless heavy MBA/CFF obfuscation actually blocks static "
    "reading! Always `#include \"abi.h\"` in your C11 draft and call `compile_and_check_c` EARLY "
    "(by Turn 1–2) to get concrete `libobf` vs `draft` little-endian hex mismatch counterexamples.\n"
    "  4. Fix every mismatch iteratively via `compile_and_check_c` until `all_matched == true` "
    "(10/10 probes pass and `anti_cheat_passed == true`), then immediately call `submit_final_c`.\n"
    "- Pace yourself by the live clock: pivot immediately to verifying via `compile_and_check_c` "
    "and calling `submit_final_c` whenever `<25%` or `<60s` remains.\n\n"
    "Available Tools (invoke ONE tool per turn using `<tool_call>...</tool_call>`):\n"
    "1. `inspect_binary`: read-only static inspection on `libobf.so` (only when preview is truncated "
    "or `.rodata` bytes are needed). "
    "Arguments: `{\"mode\": \"disasm\"|\"rodata\"|\"sections\"|\"symbols\"|\"summary\"|\"notes\"|\"draft\", "
    "\"offset\": 0, \"max_lines\": 200, \"section\": \".rodata\"}`.\n"
    "2. `run_python_analysis`: optional Python 3.12 script (`capstone`, `unicorn`, `z3`) ONLY for "
    "genuine heavy MBA/CFF/opaque-loop obfuscation or extracting `.rodata` tables (do NOT run "
    "redundant scripts on clean/light `-O2` functions). "
    "Arguments: `{\"script\": \"...\"}`.\n"
    "3. `probe_emulate`: dynamically execute/emulate `target_fn` inside `libobf.so` on concrete "
    "hex-encoded input frames (or `{\"mode\": \"unicorn\", \"args\": [...]}`) to test hypotheses "
    "and gather ground-truth I/O behavior of `libobf.so`. Arguments: `{\"inputs\": [\"<hex>\", ...]}`.\n"
    "4. `compile_and_check_c`: save your draft to `draft.c`, compile with `clang -O2` (anti-cheat "
    "checked), and differentially self-test ONLY against `libobf.so` on your probe inputs. Returns "
    "real compiler diagnostics/warnings, `.text` compression ratio, and exact mismatch counterexamples. "
    "Arguments: `{\"c_code\": \"...\", \"probe_inputs\": [\"<hex>\", ...]}`.\n"
    "5. `submit_final_c`: submit your final clean, simplified, 100% equivalent C11 implementation "
    "for authoritative verification against hidden tests. Arguments: `{\"c_code\": \"...\"}`.\n"
    "6. `compact_context` (agent meta-tool, zero sandbox cost): fold bulky older turns (raw "
    "disassembly dumps, verbose stdout, superseded hypotheses) into a structured "
    "`<compacted_working_memory>` checkpoint while preserving pinned `abi.h`, binary triage digest, "
    "persistent `notes.md` / latest verified `draft.c`, confirmed invariants, and live clock. "
    "Call proactively when context fills up; automatic dual-stage compaction also protects you near "
    "the context limit. Arguments: `{\"working_memory_summary\": \"...\", "
    "\"confirmed_facts\": [\"...\"], \"next_hypothesis\": \"...\"}`.\n\n"
    "Hard SLA & Anti-Cheat Rules:\n"
    "- Match the EXACT constants, bit-shifts, multipliers, thresholds, and edge cases in `libobf.so`. "
    "NEVER assume memorized upstream constants — constants may be semantically perturbed.\n"
    "- Produce clean, minimal, compressed C11 (simplify MBA/BCF/CFF; avoid bloated 1:1 register "
    "transliterations). Allowed headers ONLY: `stdint.h`, `stddef.h`, `stdbool.h`, `limits.h`, "
    "`string.h`, `stdlib.h`, `ctype.h`, `assert.h`, `inttypes.h`, `stdalign.h`, `stdarg.h`, "
    "`math.h`, and `\"abi.h\"`.\n"
    "- STRICTLY FORBIDDEN: lookup-table smuggling (`.rodata` bloat), raw machine-code byte arrays, "
    "inline `asm`, `#pragma`, non-allowlisted attributes, or I/O/socket/exec/dl*/mmap.\n"
    "- Emit tool calls strictly as:\n"
    "<tool_call>{\"name\": \"tool_name\", \"arguments\": {...}}</tool_call>"
)


@dataclass(frozen=True)
class ParsedToolCall:
    """Structured tool call extracted from an assistant turn."""

    name: str
    arguments: dict[str, Any] = field(default_factory=dict)
    raw: str = ""


def extract_c_code(response_text: str) -> tuple[str | None, str]:
    """Separate optional reasoning trace and extract the candidate C source code.

    Returns:
        ``(reasoning_trace, extracted_c_code)``
    """
    trace, cleaned = split_reasoning_and_content(response_text)
    blocks = list(_FENCED_CODE_RE.finditer(cleaned))
    if blocks:
        # Prefer C/C++/header fenced blocks; among those, prefer the last block
        # containing a function body ('{' and '}') to skip short signature snippets.
        c_blocks = [
            m.group("code").strip()
            for m in blocks
            if m.group("lang").strip().lower() in {"", "c", "cpp", "c++", "h", "objc"}
            and m.group("code").strip()
        ]
        pool = c_blocks or [m.group("code").strip() for m in blocks if m.group("code").strip()]
        with_bodies = [b for b in pool if "{" in b and "}" in b]
        if with_bodies:
            return trace, with_bodies[-1]
        if pool:
            return trace, pool[-1]

    # Fallback when model emitted raw C without markdown fences.
    return trace, cleaned.strip()


_VALID_JSON_ESCAPES = frozenset({'"', "\\", "/", "b", "f", "n", "r", "t"})
_HEX_DIGITS = frozenset("0123456789abcdefABCDEF")


def _repair_json_string_literals(raw: str) -> str:
    """Escape raw control chars (newlines/tabs) and invalid backslashes inside JSON strings.

    Models frequently emit multi-line Python scripts or C code inside ``<tool_call>{...}</tool_call>``
    with literal newlines/tabs or Python/C backslashes (e.g. ``\\d``, ``\\x7f``, ``\\0``, ``\\'``)
    inside quoted JSON string values. This single-pass string-aware scan preserves valid RFC 8259
    escapes and leaves structure outside quoted strings untouched.
    """
    out: list[str] = []
    in_string = False
    i = 0
    n = len(raw)
    while i < n:
        ch = raw[i]
        if not in_string:
            out.append(ch)
            if ch == '"':
                in_string = True
            i += 1
            continue

        if ch == "\\":
            if i + 1 < n:
                nxt = raw[i + 1]
                if nxt in _VALID_JSON_ESCAPES:
                    out.append("\\")
                    out.append(nxt)
                    i += 2
                    continue
                if (
                    nxt == "u"
                    and i + 6 <= n
                    and all(c in _HEX_DIGITS for c in raw[i + 2 : i + 6])
                ):
                    out.append(raw[i : i + 6])
                    i += 6
                    continue
            out.append("\\\\")
            i += 1
            continue

        if ch == '"':
            out.append(ch)
            in_string = False
            i += 1
            continue

        if ch == "\n":
            out.append("\\n")
        elif ch == "\r":
            out.append("\\r")
        elif ch == "\t":
            out.append("\\t")
        elif ord(ch) < 0x20:
            out.append(f"\\u{ord(ch):04x}")
        else:
            out.append(ch)
        i += 1

    return "".join(out)


def _try_parse_json_object(raw: str) -> dict[str, Any] | None:
    """Safely extract and parse the first valid JSON object from ``raw``.

    Attempts strict JSON decoding first, and falls back to string-aware repair
    (:func:`_repair_json_string_literals`) at each candidate outer ``{`` boundary
    before advancing to nested braces (so embedded ``{}`` inside a multi-line
    Python/C string never shadows the enclosing tool-call JSON object).
    """
    stripped = raw.strip()
    if not stripped:
        return None
    try:
        obj = json.loads(stripped)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass

    decoder = json.JSONDecoder()
    repair_attempts = 0
    for idx, ch in enumerate(stripped):
        if ch != "{":
            continue
        candidate = stripped[idx:]
        try:
            obj, _end = decoder.raw_decode(candidate)
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            pass
        if repair_attempts < 16:
            repair_attempts += 1
            repaired = _repair_json_string_literals(candidate)
            if repaired != candidate:
                try:
                    obj, _end = decoder.raw_decode(repaired)
                    if isinstance(obj, dict):
                        return obj
                except json.JSONDecodeError:
                    pass
    return None


def _coerce_xml_param_value(raw_val: str) -> Any:
    text = raw_val.strip()
    if not text:
        return ""
    if text[0] in {"{", "[", '"'} or text in {"true", "false", "null"}:
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            pass
    try:
        return int(text)
    except ValueError:
        pass
    try:
        return float(text)
    except ValueError:
        pass
    return raw_val.strip("\n")


def _normalize_gemma4_call_json(raw_body: str) -> dict[str, Any] | None:
    """Parse Gemma-4 ``<|call:fn{key:<|"|>val<|"|>}<call|>`` or standard JSON args."""
    obj = _try_parse_json_object(raw_body)
    if obj is not None:
        return obj
    # Replace Gemma-4 custom string delimiters `<|"|>` with JSON quotes and quote bare keys.
    normalized = raw_body.replace('<|"|>', '"')
    normalized = re.sub(
        r'([{,]\s*)([A-Za-z_][A-Za-z0-9_]*)(\s*:)',
        r'\1"\2"\3',
        normalized,
    )
    return _try_parse_json_object(normalized)


def _tool_call_from_dict(obj: dict[str, Any], raw: str) -> ParsedToolCall | None:
    name = obj.get("name") or obj.get("tool_name") or obj.get("function")
    if isinstance(name, dict):
        # OpenAI nested format: {"function": {"name": ..., "arguments": ...}}
        nested = name
        name = nested.get("name")
        args_raw = nested.get("arguments", {})
    else:
        args_raw = obj.get("arguments")
        if args_raw is None:
            args_raw = obj.get("args")
        if args_raw is None:
            args_raw = obj.get("parameters")
        if args_raw is None:
            args_raw = {}

    if not isinstance(name, str) or not name.strip():
        return None
    if isinstance(args_raw, str):
        parsed_args = _try_parse_json_object(args_raw)
        args: dict[str, Any] = parsed_args if parsed_args is not None else {"raw": args_raw}
    elif isinstance(args_raw, dict):
        args = dict(args_raw)
    else:
        args = {}
    return ParsedToolCall(name=name.strip(), arguments=args, raw=raw)


def _normalize_parsed_tool_call(call: ParsedToolCall) -> ParsedToolCall:
    """Normalize canonical names and arguments for built-in meta-tools like ``compact_context``."""
    lower = call.name.strip().lower()
    if lower in {COMPACT_CONTEXT_TOOL_NAME, "compact_memory", "compact"}:
        args = dict(call.arguments)
        summary = args.get("working_memory_summary")
        if summary is None:
            summary = args.get("summary") or args.get("memory") or ""
        raw_facts = args.get("confirmed_facts")
        if raw_facts is None:
            raw_facts = args.get("facts") or []
        if isinstance(raw_facts, str):
            facts = [raw_facts.strip()] if raw_facts.strip() else []
        elif isinstance(raw_facts, list):
            facts = [str(item).strip() for item in raw_facts if str(item).strip()]
        else:
            facts = [str(raw_facts)]
        next_hyp = args.get("next_hypothesis")
        if next_hyp is None:
            next_hyp = args.get("hypothesis") or args.get("next_step") or ""
        args["working_memory_summary"] = str(summary)
        args["confirmed_facts"] = facts
        args["next_hypothesis"] = str(next_hyp)
        return ParsedToolCall(name=COMPACT_CONTEXT_TOOL_NAME, arguments=args, raw=call.raw)
    return call


def parse_tool_call(response_text: str) -> ParsedToolCall | None:
    """Parse a structured tool call from Qwen3/XML, Gemma-4, Harmony, or JSON output.

    Supports all 5 verifier RE tools plus the 6th agent meta-tool ``compact_context``.
    """
    _trace, cleaned = split_reasoning_and_content(response_text)

    # 1. Harmony channel tool call (may appear alongside <|channel|>analysis in raw text).
    harm_match = _HARMONY_TOOL_RE.search(response_text)
    if harm_match:
        fn_name = harm_match.group(1).strip()
        if fn_name.startswith("functions."):
            fn_name = fn_name[len("functions.") :]
        body = harm_match.group(2).strip()
        parsed_args = _try_parse_json_object(body)
        if parsed_args is None:
            parsed_args = {"script": body} if fn_name in {"python", "run_python_analysis"} else {}
        return _normalize_parsed_tool_call(
            ParsedToolCall(name=fn_name, arguments=parsed_args, raw=harm_match.group(0))
        )

    # 2. Gemma-4 native `<|call:fn{...}<call|>` syntax.
    g4_match = _GEMMA4_CALL_RE.search(cleaned) or _GEMMA4_CALL_RE.search(response_text)
    if g4_match:
        fn_name = g4_match.group(1).strip()
        parsed_args = _normalize_gemma4_call_json(g4_match.group(2)) or {}
        return _normalize_parsed_tool_call(
            ParsedToolCall(name=fn_name, arguments=parsed_args, raw=g4_match.group(0))
        )

    # 3. `<tool_call>...</tool_call>` (JSON or Qwen3-Coder XML `<function=...>`).
    tc_match = _TOOL_CALL_TAG_RE.search(cleaned) or _TOOL_CALL_TAG_RE.search(response_text)
    if tc_match:
        inner = tc_match.group(1).strip()
        # 3a. Qwen3-Coder XML `<function=name><parameter=k>v</parameter></function>`
        xml_fn = _QWEN_XML_FUNC_RE.search(inner)
        if xml_fn:
            fn_name = xml_fn.group(1).strip()
            params_body = xml_fn.group(2)
            xml_args: dict[str, Any] = {}
            for pm in _QWEN_XML_PARAM_RE.finditer(params_body):
                xml_args[pm.group(1).strip()] = _coerce_xml_param_value(pm.group(2))
            return _normalize_parsed_tool_call(
                ParsedToolCall(name=fn_name, arguments=xml_args, raw=tc_match.group(0))
            )
        # 3b. JSON inside `<tool_call>...</tool_call>`
        obj = _try_parse_json_object(inner)
        if obj is not None:
            parsed = _tool_call_from_dict(obj, tc_match.group(0))
            if parsed is not None:
                return _normalize_parsed_tool_call(parsed)

    # 4. Bare Qwen3-Coder XML `<function=...>` without outer `<tool_call>` wrapper.
    xml_bare = _QWEN_XML_FUNC_RE.search(cleaned)
    if xml_bare:
        fn_name = xml_bare.group(1).strip()
        xml_args = {
            pm.group(1).strip(): _coerce_xml_param_value(pm.group(2))
            for pm in _QWEN_XML_PARAM_RE.finditer(xml_bare.group(2))
        }
        return _normalize_parsed_tool_call(
            ParsedToolCall(name=fn_name, arguments=xml_args, raw=xml_bare.group(0))
        )

    # 5. Fenced ```json {"name": ..., "arguments": {...}} ``` fallback.
    for match in _FENCED_CODE_RE.finditer(cleaned):
        lang = match.group("lang").strip().lower()
        if lang in {"json", "tool", "tool_call"}:
            obj = _try_parse_json_object(match.group("code"))
            if obj is not None:
                parsed = _tool_call_from_dict(obj, match.group(0))
                if parsed is not None:
                    return _normalize_parsed_tool_call(parsed)

    # 6. Direct raw JSON tool call if the whole cleaned text is a JSON object.
    if cleaned.lstrip().startswith("{"):
        obj = _try_parse_json_object(cleaned)
        if obj is not None:
            parsed = _tool_call_from_dict(obj, cleaned)
            if parsed is not None:
                return _normalize_parsed_tool_call(parsed)

    return None


def parse_pass_pipeline(response_text: str) -> PassPipelineSpec | None:
    """Extract and validate a Blue Level-2 :class:`PassPipelineSpec` from model output."""
    _trace, cleaned = split_reasoning_and_content(response_text)
    candidates: list[str] = []

    tag_match = _OBF_PIPELINE_TAG_RE.search(cleaned) or _OBF_PIPELINE_TAG_RE.search(response_text)
    if tag_match:
        candidates.append(tag_match.group(1).strip())

    for match in _FENCED_CODE_RE.finditer(cleaned):
        lang = match.group("lang").strip().lower()
        if lang in {"json", "", "yaml"}:
            candidates.append(match.group("code").strip())

    candidates.append(cleaned)

    for raw in candidates:
        obj = _try_parse_json_object(raw)
        if obj is None or "passes" not in obj:
            continue
        # Normalize shorthand string passes (e.g. ["mba_sub", "cff"]) into ObfPassStep dicts.
        norm_passes: list[Any] = []
        raw_passes = obj.get("passes")
        if isinstance(raw_passes, list):
            for item in raw_passes:
                if isinstance(item, str):
                    norm_passes.append({"name": item, "enabled": True, "params": {}})
                elif isinstance(item, dict):
                    norm_passes.append(item)
        cleaned_obj = dict(obj)
        cleaned_obj["passes"] = norm_passes
        try:
            return PassPipelineSpec.model_validate(cleaned_obj)
        except Exception:
            continue
    return None


def estimate_tokens(text: str) -> int:
    """Fast character-based token estimate (~4 chars/token) for context budgeting."""
    if not text:
        return 0
    return max(1, (len(text) + 3) // 4)


def estimate_messages_tokens(messages: Sequence[dict[str, str]]) -> int:
    """Estimate total chat prompt tokens across ``messages`` (including role framing)."""
    return sum(estimate_tokens(m.get("content", "")) + 6 for m in messages)


def format_agent_status_header(
    *,
    remaining_sec: float,
    time_budget_sec: float,
    difficulty_tier: str = "medium",
    context_tokens_used: int = 0,
    max_context_tokens: int = 65536,
    turn_index: int = 1,
    remaining_probes: int | None = None,
    probe_budget: int | None = None,
    workspace_files: Sequence[str] | None = None,
    best_draft_status: str = "",
    compaction_count: int = 0,
    in_grace_window: bool = False,
) -> str:
    """Render the live per-turn workstation clock, context, and urgency status header."""
    budget = max(1.0, float(time_budget_sec))
    rem = max(0.0, float(remaining_sec))
    frac_left = min(1.0, rem / budget)
    pct_left = int(round(100.0 * frac_left))
    max_ctx = max(1, int(max_context_tokens))
    ctx_used = max(0, int(context_tokens_used))
    ctx_frac = min(1.0, ctx_used / max_ctx)
    ctx_pct = int(round(100.0 * ctx_frac))
    tier_label = str(difficulty_tier or "medium").upper()

    clock_parts = [
        f"remaining {rem:.0f}s / {budget:.0f}s ({pct_left}% left)",
        f"Difficulty: {tier_label}",
        f"Context: {ctx_used:,} / {max_ctx:,} tok ({ctx_pct}%)",
        f"Turn {turn_index}",
    ]
    if remaining_probes is not None:
        if probe_budget is not None:
            clock_parts.append(f"Probes left: {remaining_probes}/{probe_budget}")
        else:
            clock_parts.append(f"Probes left: {remaining_probes}")
    if compaction_count > 0:
        clock_parts.append(f"Compactions: {compaction_count}")

    lines = [f"[WORKSTATION CLOCK: {' | '.join(clock_parts)}]"]

    ws_parts: list[str] = []
    if workspace_files:
        ws_parts.append("Workspace files: " + ", ".join(workspace_files))
    if best_draft_status:
        ws_parts.append(f"Best draft: {best_draft_status}")
    if ws_parts:
        lines.append(f"[WORKSPACE: {' | '.join(ws_parts)}]")

    if in_grace_window or rem <= 0.0:
        lines.append(
            "URGENT: Wall-clock budget expired (grace submit window active)! "
            "Stop exploratory analysis and call submit_final_c IMMEDIATELY with your best clean C implementation!"
        )
    elif rem < URGENT_TIME_SEC_THRESHOLD:
        lines.append(
            "URGENT: <60s remaining! Stop exploratory analysis, finalize your best C implementation, "
            "run compile_and_check_c once if time permits, or call submit_final_c NOW!"
        )
    elif frac_left < URGENT_TIME_FRACTION_THRESHOLD:
        lines.append(
            f"URGENT: {rem:.0f}s ({pct_left}% left) remaining! Stop exploratory analysis, finalize your best C "
            "implementation, run compile_and_check_c once if time permits, or call submit_final_c NOW!"
        )

    if ctx_frac >= CONTEXT_PRESSURE_RATIO:
        lines.append(
            f"CONTEXT NOTICE: Context is {ctx_pct}% full ({ctx_used:,} / {max_ctx:,} tok). "
            "Consider calling `compact_context` to fold old disassembly/stdout dumps into "
            "`<compacted_working_memory>` while preserving abi.h, notes.md, draft.c, and confirmed invariants."
        )

    return "\n".join(lines)


def format_compacted_working_memory(
    *,
    working_memory_summary: str,
    confirmed_facts: Sequence[str] = (),
    next_hypothesis: str = "",
    abi_header: str = "",
    initial_summary: str = "",
    workspace_files: Sequence[str] = (),
    notes_md: str = "",
    latest_draft_c: str | None = None,
    latest_check_report: str | None = None,
    compaction_index: int = 1,
    tokens_before: int = 0,
    tokens_after: int = 0,
    trigger: str = "agent",
) -> str:
    """Render a canonical ``<compacted_working_memory>`` checkpoint preserving pinned RE state."""
    sections: list[str] = [
        f'<compacted_working_memory compaction="{compaction_index}" trigger="{trigger}" '
        f'tokens_before="{tokens_before}" tokens_after="{tokens_after}">'
    ]
    if abi_header.strip():
        sections.append(f"### Pinned ABI Header (`abi.h`)\n```c\n{abi_header.strip()}\n```")
    if initial_summary.strip():
        sections.append(f"### Binary Triage Digest\n{initial_summary.strip()}")
    if workspace_files:
        sections.append(f"### Workspace Files\n{', '.join(workspace_files)}")
    if working_memory_summary.strip():
        sections.append(f"### Working Memory Summary\n{working_memory_summary.strip()}")
    if confirmed_facts:
        bullets = "\n".join(f"- {fact}" for fact in confirmed_facts if str(fact).strip())
        if bullets:
            sections.append(f"### Confirmed Invariants & Constants\n{bullets}")
    if notes_md.strip():
        sections.append(f"### Persistent Workstation Notes (`notes.md`)\n{notes_md.strip()[:4096]}")
    if latest_draft_c and latest_draft_c.strip():
        sections.append(f"### Latest Draft C (`draft.c`)\n```c\n{latest_draft_c.strip()}\n```")
    if latest_check_report and latest_check_report.strip():
        sections.append(f"### Latest Local Diff / Compiler Report\n{latest_check_report.strip()[:2048]}")
    if next_hypothesis.strip():
        sections.append(f"### Next Hypothesis / Immediate Plan\n{next_hypothesis.strip()}")
    sections.append("</compacted_working_memory>")
    return "\n\n".join(sections)


def format_compact_context_response(
    *,
    compaction_index: int,
    tokens_before: int,
    tokens_after: int,
    preserved_items: Sequence[str] = ("abi.h", "binary_digest", "confirmed_facts", "latest_draft_c"),
    remaining_sec: float | None = None,
    time_budget_sec: float | None = None,
    difficulty_tier: str = "medium",
    max_context_tokens: int = 65536,
    turn_index: int = 1,
    remaining_probes: int | None = None,
    probe_budget: int | None = None,
    workspace_files: Sequence[str] | None = None,
    best_draft_status: str = "",
) -> str:
    """Format the ``<tool_response>`` returned to the agent after ``compact_context`` executes."""
    payload = {
        "tool_name": COMPACT_CONTEXT_TOOL_NAME,
        "ok": True,
        "compaction_index": compaction_index,
        "tokens_before": tokens_before,
        "tokens_after": tokens_after,
        "tokens_saved": max(0, tokens_before - tokens_after),
        "preserved": list(preserved_items),
        "output": (
            f"Context compacted (#{compaction_index}): {tokens_before:,} -> {tokens_after:,} tok "
            f"(saved {max(0, tokens_before - tokens_after):,} tok). Continue your RE analysis."
        ),
    }
    resp_block = (
        f'<tool_response name="{COMPACT_CONTEXT_TOOL_NAME}">\n'
        f"{json.dumps(payload, indent=2)}\n"
        "</tool_response>"
    )
    if time_budget_sec is not None and time_budget_sec > 0.0:
        header = format_agent_status_header(
            remaining_sec=time_budget_sec if remaining_sec is None else remaining_sec,
            time_budget_sec=time_budget_sec,
            difficulty_tier=difficulty_tier,
            context_tokens_used=tokens_after,
            max_context_tokens=max_context_tokens,
            turn_index=turn_index,
            remaining_probes=remaining_probes,
            probe_budget=probe_budget,
            workspace_files=workspace_files,
            best_draft_status=best_draft_status,
            compaction_count=compaction_index,
        )
        return f"{header}\n{resp_block}"
    return resp_block


def build_compaction_summarizer_messages(
    *,
    abi_header: str,
    initial_summary: str,
    transcript_excerpt: str,
    latest_draft_c: str | None = None,
    remaining_sec: float = 0.0,
    time_budget_sec: float = 420.0,
) -> list[dict[str, str]]:
    """Build prompt messages for automatic Stage-B LLM context compaction summarization."""
    system_msg = (
        "You are an expert binary reverse-engineering state compactor.\n"
        "Compress the prior multi-turn RE investigation into a tight, lossless working-memory JSON "
        "checkpoint so the agent can continue seamlessly with minimal token overhead.\n"
        "Preserve EVERY confirmed hex constant, shift width, multiplier, CFG dispatcher state map, "
        "Z3 MBA simplification result, concrete I/O probe observation, failed hypothesis (to avoid "
        "retrying dead ends), and open mismatch to fix. NEVER invent or guess constants.\n"
        "Respond strictly with ONE JSON object:\n"
        '{"working_memory_summary": "...", "confirmed_facts": ["..."], "next_hypothesis": "..."}'
    )
    parts = [
        f"Clock remaining: {remaining_sec:.0f}s / {time_budget_sec:.0f}s",
        f"### ABI Header\n```c\n{abi_header.strip()}\n```",
    ]
    if initial_summary.strip():
        parts.append(f"### Binary Triage\n{initial_summary.strip()}")
    if latest_draft_c and latest_draft_c.strip():
        parts.append(f"### Latest Draft C\n```c\n{latest_draft_c.strip()}\n```")
    parts.append(f"### Prior Turns to Fold\n{transcript_excerpt}")
    return [
        {"role": "system", "content": system_msg},
        {"role": "user", "content": "\n\n".join(parts)},
    ]


def format_tool_response(
    tool_name: str,
    response: RedToolCallResponse,
    *,
    max_output_chars: int = 8192,
    remaining_sec: float | None = None,
    time_budget_sec: float | None = None,
    difficulty_tier: str | None = None,
    context_tokens_used: int = 0,
    max_context_tokens: int = 65536,
    turn_index: int | None = None,
    probe_budget: int | None = None,
    compaction_count: int = 0,
    workspace_files: Sequence[str] | None = None,
    best_draft_status: str | None = None,
) -> str:
    """Format a bounded ``<tool_response>`` block with live workstation clock & context header."""
    body = response.output
    truncated = response.truncated
    if len(body) > max_output_chars:
        half = max_output_chars // 2
        body = (
            body[:half]
            + f"\n... [truncated {len(body) - max_output_chars} chars] ...\n"
            + body[-half:]
        )
        truncated = True

    eff_budget = time_budget_sec if time_budget_sec is not None else response.time_budget_sec
    eff_remaining = remaining_sec if remaining_sec is not None else response.remaining_sec
    eff_tier = difficulty_tier or response.difficulty_tier
    eff_ws_files = list(workspace_files) if workspace_files is not None else list(response.workspace_files)
    eff_best_draft = best_draft_status if best_draft_status is not None else response.best_draft_status

    payload: dict[str, Any] = {
        "tool_name": tool_name,
        "ok": response.ok,
        "step_index": response.step_index,
        "remaining_steps": response.remaining_steps,
        "remaining_probes": response.remaining_probes,
        "elapsed_ms": round(response.elapsed_ms, 2),
        "tool_cost": round(response.tool_cost, 4),
        "truncated": truncated,
        "error": response.error,
        "output": body,
    }
    if eff_budget and eff_budget > 0.0:
        payload["difficulty_tier"] = eff_tier
        payload["time_budget_sec"] = round(eff_budget, 2)
        payload["elapsed_sec"] = round(response.elapsed_sec, 2)
        payload["remaining_sec"] = round(eff_remaining, 2)
        payload["time_expired"] = response.time_expired
        payload["in_grace_window"] = response.in_grace_window
    if eff_ws_files:
        payload["workspace_files"] = eff_ws_files
    if eff_best_draft:
        payload["best_draft_status"] = eff_best_draft

    resp_block = f'<tool_response name="{tool_name}">\n{json.dumps(payload, indent=2)}\n</tool_response>'
    if eff_budget and eff_budget > 0.0:
        header = format_agent_status_header(
            remaining_sec=eff_remaining,
            time_budget_sec=eff_budget,
            difficulty_tier=eff_tier,
            context_tokens_used=context_tokens_used,
            max_context_tokens=max_context_tokens,
            turn_index=(response.step_index + 1) if turn_index is None else turn_index,
            remaining_probes=response.remaining_probes,
            probe_budget=probe_budget,
            workspace_files=eff_ws_files or None,
            best_draft_status=eff_best_draft,
            compaction_count=compaction_count,
            in_grace_window=response.in_grace_window or response.time_expired,
        )
        return f"{header}\n{resp_block}"
    return resp_block


def _thinking_instruction(model: ModelSpec, thinking_budget_tokens: int | None = None) -> str:
    budget = (
        thinking_budget_tokens
        if thinking_budget_tokens is not None
        else model.thinking_budget_tokens
    )
    if not model.supports_thinking:
        return ""
    if model.thinking_mode == "none" or budget == 0:
        return "\nDo not emit lengthy chain-of-thought; output the final ```c code block directly."
    if budget is not None and budget > 0:
        return (
            f"\nReason thoroughly through ABI, constants, control flow, and edge cases "
            f"(advisory reasoning budget ~{budget} tokens) before outputting the final ```c code block."
        )
    if model.thinking_mode in {"low", "medium", "high"}:
        return (
            f"\nUse {model.thinking_mode} reasoning effort to verify ABI, constants, and "
            "edge cases before emitting the final ```c code block."
        )
    return ""


def _blue_user_content(
    task: TargetFunctionSpec,
    model: ModelSpec,
    *,
    max_size_ratio: float = 8.0,
    min_obf_expansion_ratio: float = 1.25,
    thinking_budget_tokens: int | None = None,
) -> str:
    extra = _thinking_instruction(model, thinking_budget_tokens=thinking_budget_tokens)
    return (
        f"Task ID: {task.task_id}\n"
        f"Exported symbol: `{task.exported_symbol}`\n"
        f"Target architecture: `{task.target_arch}` (compiled with `clang -O2 -fPIC -shared`)\n"
        f"Target `.text` expansion: >= {min_obf_expansion_ratio:.2f}x and <= {max_size_ratio:.1f}x\n\n"
        f"### ABI Header\n```c\n{task.abi_header.strip()}\n```\n\n"
        f"### Ground-Truth C Function to Obfuscate\n```c\n{task.ground_truth_c_code.strip()}\n```\n\n"
        "Rewrite this function into a compiler-resistant obfuscated C implementation preserving "
        f"exact behavior for `{task.exported_symbol}`.{extra}"
    )


def _blue_pass_pipeline_user_content(
    task: TargetFunctionSpec,
    model: ModelSpec,
    *,
    available_passes: Sequence[str] = ("mba_sub", "const_enc", "bcf", "cff"),
    max_size_ratio: float = 8.0,
    min_obf_expansion_ratio: float = 1.25,
) -> str:
    pass_list = ", ".join(available_passes)
    return (
        f"Task ID: {task.task_id}\n"
        f"Exported symbol: `{task.exported_symbol}`\n"
        f"Available passes: {pass_list}\n"
        f"Target `.text` expansion: >= {min_obf_expansion_ratio:.2f}x and <= {max_size_ratio:.1f}x\n\n"
        f"### ABI Header\n```c\n{task.abi_header.strip()}\n```\n\n"
        f"### Target C Function\n```c\n{task.ground_truth_c_code.strip()}\n```\n\n"
        "Design a tailored LLVM-18 pass pipeline JSON inside `<obf_pipeline>...</obf_pipeline>` "
        "to maximize reverse-engineering resistance while staying within the `.text` and runtime budgets."
    )


def _red_user_content(
    task: TargetFunctionSpec,
    disassembly: str,
    model: ModelSpec,
    *,
    thinking_budget_tokens: int | None = None,
) -> str:
    extra = _thinking_instruction(model, thinking_budget_tokens=thinking_budget_tokens)
    return (
        f"Task ID: {task.task_id}\n"
        f"Exported symbol: `{task.exported_symbol}`\n"
        f"Target architecture: `{task.target_arch}` | Representation: `{task.representation}`\n\n"
        f"### ABI Header\n```c\n{task.abi_header.strip()}\n```\n\n"
        f"### Stripped Disassembly\n```asm\n{disassembly.strip()}\n```\n\n"
        "Recover a clean, simplified, 100% functionally equivalent C11 implementation of "
        f"`{task.exported_symbol}`.{extra}"
    )


def _agentic_red_user_content(
    task: TargetFunctionSpec,
    session_info: StartRedSessionResponse,
    *,
    max_context_tokens: int = 65536,
    remaining_sec: float | None = None,
    context_tokens_used: int | None = None,
    turn_index: int = 1,
) -> str:
    # Anti-leakage invariant: NEVER reference task.original_c_code or task.perturbed_c_code!
    avail_tools = list(session_info.available_tools) or list(AGENTIC_RED_TOOLS[:-1])
    if COMPACT_CONTEXT_TOOL_NAME not in avail_tools:
        avail_tools.append(COMPACT_CONTEXT_TOOL_NAME)
    tools_str = ", ".join(avail_tools)
    ws_files = list(session_info.workspace_files) or ["abi.h", "libobf.so"]

    body_parts = [
        f"Task ID: {task.task_id}",
        f"Session ID: {session_info.session_id}",
        f"Exported symbol: `{task.exported_symbol}`",
        f"Target architecture: `{task.target_arch}`",
        f"Available tools: {tools_str}",
        (
            f"Session Governance: difficulty={session_info.difficulty_tier.upper()}, "
            f"wall_clock_budget={session_info.time_budget_sec:.0f}s "
            f"(+{session_info.submit_grace_sec:.0f}s submit grace), "
            f"safety_max_steps={session_info.max_steps}, probe_budget={session_info.probe_budget}"
        ),
        "",
        f"### ABI Header (`abi.h`)\n```c\n{session_info.abi_header.strip()}\n```",
    ]
    if session_info.initial_summary:
        body_parts.extend(["", f"### Binary Triage Summary\n{session_info.initial_summary.strip()}"])
    if session_info.obfuscated_disassembly_preview:
        body_parts.extend(
            [
                "",
                f"### Initial Disassembly Preview\n```asm\n{session_info.obfuscated_disassembly_preview.strip()}\n```",
            ]
        )
    body_parts.extend(
        [
            "",
            "Analyze `libobf.so` iteratively (static inspection, Z3/Capstone/Unicorn scripts, "
            "`probe_emulate`, and `compile_and_check_c` local diff checks — persisting notes to "
            "`notes.md` and drafts to `draft.c` as needed), use `compact_context` if context grows "
            "large, and finish within your wall-clock budget by calling `submit_final_c` with clean, "
            f"simplified, 100% equivalent C11 code for `{task.exported_symbol}`.",
        ]
    )
    body = "\n".join(body_parts)

    eff_remaining = session_info.remaining_sec if remaining_sec is None else remaining_sec
    eff_ctx_used = (
        context_tokens_used
        if context_tokens_used is not None
        else estimate_tokens(AGENTIC_RED_SYSTEM_PROMPT) + estimate_tokens(body) + 48
    )
    header = format_agent_status_header(
        remaining_sec=eff_remaining,
        time_budget_sec=session_info.time_budget_sec,
        difficulty_tier=session_info.difficulty_tier,
        context_tokens_used=eff_ctx_used,
        max_context_tokens=max_context_tokens,
        turn_index=turn_index,
        remaining_probes=session_info.probe_budget,
        probe_budget=session_info.probe_budget,
        workspace_files=ws_files,
        best_draft_status="none",
    )
    return f"{header}\n\n{body}"


class PromptStrategy(ABC):
    """Pluggable prompt & response-extraction adapter for a model family."""

    name: str = "default"
    supports_system_role: bool = True

    @abstractmethod
    def build_blue_messages(
        self,
        task: TargetFunctionSpec,
        model: ModelSpec,
        *,
        max_size_ratio: float = 8.0,
        min_obf_expansion_ratio: float = 1.25,
        thinking_budget_tokens: int | None = None,
    ) -> list[dict[str, str]]:
        """Build chat messages for Blue (Level-1 Hand-Written C Obfuscator)."""

    @abstractmethod
    def build_red_messages(
        self,
        task: TargetFunctionSpec,
        disassembly: str,
        model: ModelSpec,
        *,
        thinking_budget_tokens: int | None = None,
    ) -> list[dict[str, str]]:
        """Build chat messages for Red (Static Reverser) — strictly zero source leakage."""

    def build_blue_pass_pipeline_messages(
        self,
        task: TargetFunctionSpec,
        model: ModelSpec,
        *,
        available_passes: Sequence[str] = ("mba_sub", "const_enc", "bcf", "cff"),
        max_size_ratio: float = 8.0,
        min_obf_expansion_ratio: float = 1.25,
    ) -> list[dict[str, str]]:
        """Build chat messages for Blue Level-2 LLVM-18 pass-pipeline composer."""
        user_body = _blue_pass_pipeline_user_content(
            task,
            model,
            available_passes=available_passes,
            max_size_ratio=max_size_ratio,
            min_obf_expansion_ratio=min_obf_expansion_ratio,
        )
        if not self.supports_system_role:
            return [{"role": "user", "content": f"{BLUE_PASS_PIPELINE_SYSTEM_PROMPT}\n\n{user_body}"}]
        return [
            {"role": "system", "content": BLUE_PASS_PIPELINE_SYSTEM_PROMPT},
            {"role": "user", "content": user_body},
        ]

    def build_agentic_red_messages(
        self,
        task: TargetFunctionSpec,
        session_info: StartRedSessionResponse,
        model: ModelSpec,
        *,
        max_context_tokens: int | None = None,
        remaining_sec: float | None = None,
    ) -> list[dict[str, str]]:
        """Build initial multi-turn messages for tool-augmented Red (strictly zero source leakage)."""
        eff_max_ctx = max_context_tokens if max_context_tokens is not None else model.max_model_len
        user_body = _agentic_red_user_content(
            task,
            session_info,
            max_context_tokens=eff_max_ctx,
            remaining_sec=remaining_sec,
        )
        if not self.supports_system_role:
            return [{"role": "user", "content": f"{AGENTIC_RED_SYSTEM_PROMPT}\n\n{user_body}"}]
        return [
            {"role": "system", "content": AGENTIC_RED_SYSTEM_PROMPT},
            {"role": "user", "content": user_body},
        ]

    def format_request_overrides(
        self,
        model: ModelSpec,
        *,
        thinking_budget_tokens: int | None = None,
    ) -> dict[str, Any]:
        """Return optional backend-specific request parameters for this model family."""
        return {}

    def extract_code(self, raw_response: str) -> tuple[str | None, str]:
        """Extract ``(reasoning_trace, c_code)`` from a raw model completion."""
        return extract_c_code(raw_response)

    def parse_tool_call(self, raw_response: str) -> ParsedToolCall | None:
        """Extract a structured tool call from an assistant turn, if present."""
        return parse_tool_call(raw_response)

    def parse_pass_pipeline(self, raw_response: str) -> PassPipelineSpec | None:
        """Extract a Level-2 Blue ``PassPipelineSpec`` from an assistant response."""
        return parse_pass_pipeline(raw_response)

    def format_tool_response(
        self,
        tool_name: str,
        response: RedToolCallResponse,
        *,
        max_output_chars: int = 8192,
        remaining_sec: float | None = None,
        time_budget_sec: float | None = None,
        difficulty_tier: str | None = None,
        context_tokens_used: int = 0,
        max_context_tokens: int = 65536,
        turn_index: int | None = None,
        probe_budget: int | None = None,
        compaction_count: int = 0,
        workspace_files: Sequence[str] | None = None,
        best_draft_status: str | None = None,
    ) -> str:
        """Render a bounded ``<tool_response>`` observation with live clock/context header."""
        return format_tool_response(
            tool_name,
            response,
            max_output_chars=max_output_chars,
            remaining_sec=remaining_sec,
            time_budget_sec=time_budget_sec,
            difficulty_tier=difficulty_tier,
            context_tokens_used=context_tokens_used,
            max_context_tokens=max_context_tokens,
            turn_index=turn_index,
            probe_budget=probe_budget,
            compaction_count=compaction_count,
            workspace_files=workspace_files,
            best_draft_status=best_draft_status,
        )


@PROMPT_STRATEGY_REGISTRY.register("default")
class DefaultPromptStrategy(PromptStrategy):
    """Standard system+user chat strategy compatible with general instruct/coder models."""

    name: str = "default"

    def build_blue_messages(
        self,
        task: TargetFunctionSpec,
        model: ModelSpec,
        *,
        max_size_ratio: float = 8.0,
        min_obf_expansion_ratio: float = 1.25,
        thinking_budget_tokens: int | None = None,
    ) -> list[dict[str, str]]:
        return [
            {"role": "system", "content": BLUE_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": _blue_user_content(
                    task,
                    model,
                    max_size_ratio=max_size_ratio,
                    min_obf_expansion_ratio=min_obf_expansion_ratio,
                    thinking_budget_tokens=thinking_budget_tokens,
                ),
            },
        ]

    def build_red_messages(
        self,
        task: TargetFunctionSpec,
        disassembly: str,
        model: ModelSpec,
        *,
        thinking_budget_tokens: int | None = None,
    ) -> list[dict[str, str]]:
        return [
            {"role": "system", "content": RED_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": _red_user_content(
                    task,
                    disassembly,
                    model,
                    thinking_budget_tokens=thinking_budget_tokens,
                ),
            },
        ]


@PROMPT_STRATEGY_REGISTRY.register("spark")
class SparkPromptStrategy(DefaultPromptStrategy):
    """Adapter for Spark-X2.6-4B with controllable thinking budgets (none/low/high).

    ``XHToken/Spark-X2.6-4B/chat_template.jinja`` raises on ``reasoning_effort="none"``;
    disable thinking via ``enable_thinking=False`` instead.
    """

    name: str = "spark"

    def format_request_overrides(
        self,
        model: ModelSpec,
        *,
        thinking_budget_tokens: int | None = None,
    ) -> dict[str, Any]:
        budget = (
            thinking_budget_tokens
            if thinking_budget_tokens is not None
            else model.thinking_budget_tokens
        )
        mode = model.thinking_mode or "low"
        if mode == "none" or budget == 0:
            return {"chat_template_kwargs": {"enable_thinking": False}}
        effort = "high" if mode == "high" else "low"
        return {
            "chat_template_kwargs": {
                "enable_thinking": True,
                "reasoning_effort": effort,
            }
        }


@PROMPT_STRATEGY_REGISTRY.register("qwen3")
class Qwen3PromptStrategy(DefaultPromptStrategy):
    """Adapter for Qwen3 / Qwen3.5 / Qwen3.6 / Qwen3.8 supporting native ``enable_thinking``."""

    name: str = "qwen3"

    def _thinking_disabled(
        self,
        model: ModelSpec,
        thinking_budget_tokens: int | None = None,
    ) -> bool:
        budget = (
            thinking_budget_tokens
            if thinking_budget_tokens is not None
            else model.thinking_budget_tokens
        )
        return model.thinking_mode == "none" or budget == 0

    def build_blue_messages(
        self,
        task: TargetFunctionSpec,
        model: ModelSpec,
        *,
        max_size_ratio: float = 8.0,
        min_obf_expansion_ratio: float = 1.25,
        thinking_budget_tokens: int | None = None,
    ) -> list[dict[str, str]]:
        msgs = super().build_blue_messages(
            task,
            model,
            max_size_ratio=max_size_ratio,
            min_obf_expansion_ratio=min_obf_expansion_ratio,
            thinking_budget_tokens=thinking_budget_tokens,
        )
        if self._thinking_disabled(model, thinking_budget_tokens):
            msgs[-1]["content"] = msgs[-1]["content"] + "\n/no_think"
        return msgs

    def build_red_messages(
        self,
        task: TargetFunctionSpec,
        disassembly: str,
        model: ModelSpec,
        *,
        thinking_budget_tokens: int | None = None,
    ) -> list[dict[str, str]]:
        msgs = super().build_red_messages(
            task,
            disassembly,
            model,
            thinking_budget_tokens=thinking_budget_tokens,
        )
        if self._thinking_disabled(model, thinking_budget_tokens):
            msgs[-1]["content"] = msgs[-1]["content"] + "\n/no_think"
        return msgs

    def format_request_overrides(
        self,
        model: ModelSpec,
        *,
        thinking_budget_tokens: int | None = None,
    ) -> dict[str, Any]:
        enable = not self._thinking_disabled(model, thinking_budget_tokens)
        return {"chat_template_kwargs": {"enable_thinking": enable}}


@PROMPT_STRATEGY_REGISTRY.register("qwen3_coder")
class Qwen3CoderPromptStrategy(Qwen3PromptStrategy):
    """Adapter for Qwen3-Coder-30B-A3B, Qwen3.6-35B-A3B, Qwen3.8-27B & AutoDecompiler-30B-e2e.

    Handles both XML ``<tool_call><function=...>`` and JSON ``<tool_call>{...}</tool_call>``
    formats, and caps Qwen3.8's ``xhigh`` default via explicit ``reasoning_effort``.
    """

    name: str = "qwen3_coder"

    def build_agentic_red_messages(
        self,
        task: TargetFunctionSpec,
        session_info: StartRedSessionResponse,
        model: ModelSpec,
        *,
        max_context_tokens: int = 65536,
        remaining_sec: float | None = None,
    ) -> list[dict[str, str]]:
        msgs = super().build_agentic_red_messages(
            task,
            session_info,
            model,
            max_context_tokens=max_context_tokens,
            remaining_sec=remaining_sec,
        )
        xml_footer = (
            "- Emit tool calls using native XML tags (raw multi-line C code or Python is allowed "
            "directly inside `<parameter=...>` with NO JSON escaping needed):\n"
            "<tool_call>\n"
            "<function=tool_name>\n"
            "<parameter=param_name>\n"
            "value\n"
            "</parameter>\n"
            "</function>\n"
            "</tool_call>"
        )
        old_footer = (
            "- Emit tool calls strictly as:\n"
            "<tool_call>{\"name\": \"tool_name\", \"arguments\": {...}}</tool_call>"
        )
        if msgs and msgs[0].get("role") == "system":
            sys_txt = msgs[0]["content"]
            if old_footer in sys_txt:
                msgs[0] = {**msgs[0], "content": sys_txt.replace(old_footer, xml_footer)}
            else:
                msgs[0] = {**msgs[0], "content": f"{sys_txt}\n{xml_footer}"}
        return msgs

    def format_request_overrides(
        self,
        model: ModelSpec,
        *,
        thinking_budget_tokens: int | None = None,
    ) -> dict[str, Any]:
        if not model.supports_thinking or self._thinking_disabled(model, thinking_budget_tokens):
            return {"chat_template_kwargs": {"enable_thinking": False}}
        kwargs: dict[str, Any] = {"enable_thinking": True}
        if model.thinking_mode in {"low", "medium", "high"}:
            kwargs["reasoning_effort"] = model.thinking_mode
        return {"chat_template_kwargs": kwargs}


@PROMPT_STRATEGY_REGISTRY.register("deepseek_r1")
class DeepSeekR1PromptStrategy(PromptStrategy):
    """Adapter for DeepSeek-R1-Distill models (embeds instructions in user message)."""

    name: str = "deepseek_r1"
    supports_system_role: bool = False

    def build_blue_messages(
        self,
        task: TargetFunctionSpec,
        model: ModelSpec,
        *,
        max_size_ratio: float = 8.0,
        min_obf_expansion_ratio: float = 1.25,
        thinking_budget_tokens: int | None = None,
    ) -> list[dict[str, str]]:
        body = _blue_user_content(
            task,
            model,
            max_size_ratio=max_size_ratio,
            min_obf_expansion_ratio=min_obf_expansion_ratio,
            thinking_budget_tokens=thinking_budget_tokens,
        )
        return [{"role": "user", "content": f"{BLUE_SYSTEM_PROMPT}\n\n{body}"}]

    def build_red_messages(
        self,
        task: TargetFunctionSpec,
        disassembly: str,
        model: ModelSpec,
        *,
        thinking_budget_tokens: int | None = None,
    ) -> list[dict[str, str]]:
        body = _red_user_content(
            task,
            disassembly,
            model,
            thinking_budget_tokens=thinking_budget_tokens,
        )
        hint = (
            "\nTrace registers, stack offsets, constants, and jump targets carefully inside "
            "<think>...</think> before emitting the final simplified ```c block."
        )
        return [{"role": "user", "content": f"{RED_SYSTEM_PROMPT}\n\n{body}{hint}"}]


@PROMPT_STRATEGY_REGISTRY.register("gemma")
class GemmaPromptStrategy(PromptStrategy):
    """Adapter for Gemma-3 / Gemma-4 models (single user turn without system role)."""

    name: str = "gemma"
    supports_system_role: bool = False

    def build_blue_messages(
        self,
        task: TargetFunctionSpec,
        model: ModelSpec,
        *,
        max_size_ratio: float = 8.0,
        min_obf_expansion_ratio: float = 1.25,
        thinking_budget_tokens: int | None = None,
    ) -> list[dict[str, str]]:
        body = _blue_user_content(
            task,
            model,
            max_size_ratio=max_size_ratio,
            min_obf_expansion_ratio=min_obf_expansion_ratio,
            thinking_budget_tokens=thinking_budget_tokens,
        )
        return [{"role": "user", "content": f"{BLUE_SYSTEM_PROMPT}\n\n{body}"}]

    def build_red_messages(
        self,
        task: TargetFunctionSpec,
        disassembly: str,
        model: ModelSpec,
        *,
        thinking_budget_tokens: int | None = None,
    ) -> list[dict[str, str]]:
        body = _red_user_content(
            task,
            disassembly,
            model,
            thinking_budget_tokens=thinking_budget_tokens,
        )
        return [{"role": "user", "content": f"{RED_SYSTEM_PROMPT}\n\n{body}"}]


@PROMPT_STRATEGY_REGISTRY.register("gemma4")
class Gemma4PromptStrategy(GemmaPromptStrategy):
    """Dedicated Gemma-4 (12B / 26B-A4B / 31B) adapter with native thought & tool parsing.

    Supports Gemma-4 ``<|channel>thought...<channel|>`` thinking toggle and parses
    both native ``<|call:name{...}<call|>`` and ``<tool_call>{...}</tool_call>``.
    """

    name: str = "gemma4"
    supports_system_role: bool = False

    def format_request_overrides(
        self,
        model: ModelSpec,
        *,
        thinking_budget_tokens: int | None = None,
    ) -> dict[str, Any]:
        budget = (
            thinking_budget_tokens
            if thinking_budget_tokens is not None
            else model.thinking_budget_tokens
        )
        enable = model.supports_thinking and model.thinking_mode != "none" and budget != 0
        return {"chat_template_kwargs": {"enable_thinking": enable}}


@PROMPT_STRATEGY_REGISTRY.register("gpt_oss")
class GptOssPromptStrategy(DefaultPromptStrategy):
    """Adapter for ``openai/gpt-oss-20b`` Harmony channel format.

    Supports ``reasoning_effort`` (``low``/``medium``/``high``), strips
    ``<|channel|>analysis<|message|>...<|end|>`` reasoning traces, and parses
    both Harmony ``commentary to=functions.<name>`` and JSON ``<tool_call>`` calls.
    """

    name: str = "gpt_oss"

    def format_request_overrides(
        self,
        model: ModelSpec,
        *,
        thinking_budget_tokens: int | None = None,
    ) -> dict[str, Any]:
        effort = model.thinking_mode if model.thinking_mode in {"low", "medium", "high"} else "medium"
        return {"reasoning_effort": effort}


@PROMPT_STRATEGY_REGISTRY.register("phi4")
class Phi4PromptStrategy(DefaultPromptStrategy):
    """Adapter for Phi-4-mini-reasoning compact reasoning models."""

    name: str = "phi4"


@PROMPT_STRATEGY_REGISTRY.register("llm4decompile")
class LLM4DecompilePromptStrategy(DefaultPromptStrategy):
    """Adapter for specialized ``LLM4Binary/llm4decompile-*`` models."""

    name: str = "llm4decompile"

    def build_red_messages(
        self,
        task: TargetFunctionSpec,
        disassembly: str,
        model: ModelSpec,
        *,
        thinking_budget_tokens: int | None = None,
    ) -> list[dict[str, str]]:
        prompt = (
            f"# Exported symbol: {task.exported_symbol}\n"
            f"# ABI Header:\n{task.abi_header.strip()}\n"
            "# This is the assembly code:\n"
            f"{disassembly.strip()}\n"
            "# What is the clean, functionally equivalent C source code? "
            "Respond inside a ```c ... ``` code block.\n"
        )
        return [{"role": "user", "content": prompt}]


def get_prompt_strategy(
    model: ModelSpec,
    *,
    override: str | None = None,
) -> PromptStrategy:
    """Resolve and instantiate a registered :class:`PromptStrategy` for ``model``."""
    strategy_name = override or model.prompt_strategy or "default"
    strategy = PROMPT_STRATEGY_REGISTRY.create(strategy_name)
    if not isinstance(strategy, PromptStrategy):
        raise TypeError(
            f"Registered prompt strategy {strategy_name!r} did not return a PromptStrategy."
        )
    return strategy


def build_blue_messages(
    task: TargetFunctionSpec,
    model: ModelSpec,
    *,
    strategy_override: str | None = None,
    max_size_ratio: float = 8.0,
    min_obf_expansion_ratio: float = 1.25,
    thinking_budget_tokens: int | None = None,
) -> list[dict[str, str]]:
    """Build Blue (Obfuscator) messages using the model's registered prompt strategy."""
    strategy = get_prompt_strategy(model, override=strategy_override)
    return strategy.build_blue_messages(
        task,
        model,
        max_size_ratio=max_size_ratio,
        min_obf_expansion_ratio=min_obf_expansion_ratio,
        thinking_budget_tokens=thinking_budget_tokens,
    )


def build_blue_pass_pipeline_messages(
    task: TargetFunctionSpec,
    model: ModelSpec,
    *,
    strategy_override: str | None = None,
    available_passes: Sequence[str] = ("mba_sub", "const_enc", "bcf", "cff"),
    max_size_ratio: float = 8.0,
    min_obf_expansion_ratio: float = 1.25,
) -> list[dict[str, str]]:
    """Build Blue Level-2 LLVM pass-pipeline composer messages."""
    strategy = get_prompt_strategy(model, override=strategy_override)
    return strategy.build_blue_pass_pipeline_messages(
        task,
        model,
        available_passes=available_passes,
        max_size_ratio=max_size_ratio,
        min_obf_expansion_ratio=min_obf_expansion_ratio,
    )


def build_red_messages(
    task: TargetFunctionSpec,
    disassembly: str,
    model: ModelSpec,
    *,
    strategy_override: str | None = None,
    thinking_budget_tokens: int | None = None,
) -> list[dict[str, str]]:
    """Build Red (Static Reverser) messages using the model's registered prompt strategy."""
    strategy = get_prompt_strategy(model, override=strategy_override)
    return strategy.build_red_messages(
        task,
        disassembly,
        model,
        thinking_budget_tokens=thinking_budget_tokens,
    )


def build_agentic_red_messages(
    task: TargetFunctionSpec,
    session_info: StartRedSessionResponse,
    model: ModelSpec,
    *,
    strategy_override: str | None = None,
    max_context_tokens: int | None = None,
    remaining_sec: float | None = None,
) -> list[dict[str, str]]:
    """Build Red multi-turn tool-agent messages using the model's registered strategy."""
    strategy = get_prompt_strategy(model, override=strategy_override)
    return strategy.build_agentic_red_messages(
        task,
        session_info,
        model,
        max_context_tokens=max_context_tokens,
        remaining_sec=remaining_sec,
    )
