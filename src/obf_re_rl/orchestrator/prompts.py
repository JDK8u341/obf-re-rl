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

AGENTIC_RED_SYSTEM_PROMPT = (
    "You are Red, an expert tool-augmented binary reverse engineer and C deobfuscator.\n"
    "You operate inside an air-gapped offline RE sandbox containing ONLY the stripped "
    "`libobf.so` binary and `abi.h`. Your objective is to recover clean, simplified, 100% "
    "functionally equivalent C11 source code for `target_fn`.\n\n"
    "Available offline RE tools (invoke ONE tool per turn using `<tool_call>...</tool_call>`):\n"
    "1. `inspect_binary` (cost 0.15): static analysis on `libobf.so`. Arguments: "
    "`{\"mode\": \"disasm\"|\"cfg\"|\"sections\"|\"rodata\"|\"symbols\"|\"decompile\"|\"summary\", "
    "\"offset\": 0, \"max_lines\": 200, \"section\": \".rodata\"}`.\n"
    "2. `run_python_analysis` (cost 0.35): run an offline Python 3.12 script in the sandbox "
    "(`capstone`, `unicorn`, `z3` are pre-installed; `libobf.so` and `abi.h` are in cwd). "
    "Use this to simplify MBA expressions with Z3, decode CFG dispatchers, or inspect bytes. "
    "Arguments: `{\"script\": \"...\"}`.\n"
    "3. `probe_emulate` (cost 0.25, budgeted): dynamically execute/emulate `target_fn` in "
    "`libobf.so` on bounded hex-encoded inputs to verify hypotheses. "
    "Arguments: `{\"inputs\": [\"<hex>\", ...]}`.\n"
    "4. `compile_and_check_c` (cost 0.25): compile a draft C candidate with `clang -O2` "
    "(anti-cheat checked) and self-test it ONLY against `libobf.so` on your probe inputs. "
    "Arguments: `{\"c_code\": \"...\", \"probe_inputs\": [\"<hex>\", ...]}`.\n"
    "5. `submit_final_c` (cost 0.0): submit your final clean, compressed C11 implementation "
    "for authoritative verification. Arguments: `{\"c_code\": \"...\"}`.\n\n"
    "Cognitive-economy & anti-cheat rules:\n"
    "- Correctness + structural compression strictly dominate. Solve trivial code directly if "
    "certain, or escalate surgically to `inspect_binary`, `run_python_analysis` (`z3`/`capstone`), "
    "`probe_emulate`, and `compile_and_check_c` when facing MBA, BCF, or CFF obfuscation.\n"
    "- NEVER hardcode lookup tables (`.rodata` bloat guard), raw machine-code byte arrays, "
    "inline `asm`, or 1:1 register transliterations.\n"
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


def _try_parse_json_object(raw: str) -> dict[str, Any] | None:
    """Safely extract and parse the first valid JSON object from ``raw``."""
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
    for idx, ch in enumerate(stripped):
        if ch != "{":
            continue
        try:
            obj, _end = decoder.raw_decode(stripped[idx:])
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            continue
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


def parse_tool_call(response_text: str) -> ParsedToolCall | None:
    """Parse a structured tool call from Qwen3/XML, Gemma-4, Harmony, or JSON output."""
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
        return ParsedToolCall(name=fn_name, arguments=parsed_args, raw=harm_match.group(0))

    # 2. Gemma-4 native `<|call:fn{...}<call|>` syntax.
    g4_match = _GEMMA4_CALL_RE.search(cleaned) or _GEMMA4_CALL_RE.search(response_text)
    if g4_match:
        fn_name = g4_match.group(1).strip()
        parsed_args = _normalize_gemma4_call_json(g4_match.group(2)) or {}
        return ParsedToolCall(name=fn_name, arguments=parsed_args, raw=g4_match.group(0))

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
            return ParsedToolCall(name=fn_name, arguments=xml_args, raw=tc_match.group(0))
        # 3b. JSON inside `<tool_call>...</tool_call>`
        obj = _try_parse_json_object(inner)
        if obj is not None:
            parsed = _tool_call_from_dict(obj, tc_match.group(0))
            if parsed is not None:
                return parsed

    # 4. Bare Qwen3-Coder XML `<function=...>` without outer `<tool_call>` wrapper.
    xml_bare = _QWEN_XML_FUNC_RE.search(cleaned)
    if xml_bare:
        fn_name = xml_bare.group(1).strip()
        xml_args = {
            pm.group(1).strip(): _coerce_xml_param_value(pm.group(2))
            for pm in _QWEN_XML_PARAM_RE.finditer(xml_bare.group(2))
        }
        return ParsedToolCall(name=fn_name, arguments=xml_args, raw=xml_bare.group(0))

    # 5. Fenced ```json {"name": ..., "arguments": {...}} ``` fallback.
    for match in _FENCED_CODE_RE.finditer(cleaned):
        lang = match.group("lang").strip().lower()
        if lang in {"json", "tool", "tool_call"}:
            obj = _try_parse_json_object(match.group("code"))
            if obj is not None:
                parsed = _tool_call_from_dict(obj, match.group(0))
                if parsed is not None:
                    return parsed

    # 6. Direct raw JSON tool call if the whole cleaned text is a JSON object.
    if cleaned.lstrip().startswith("{"):
        obj = _try_parse_json_object(cleaned)
        if obj is not None:
            parsed = _tool_call_from_dict(obj, cleaned)
            if parsed is not None:
                return parsed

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


def format_tool_response(
    tool_name: str,
    response: RedToolCallResponse,
    *,
    max_output_chars: int = 4096,
) -> str:
    """Format a bounded ``<tool_response>`` block (masked to 0 during RL training)."""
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
    payload = {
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
    return f"<tool_response name=\"{tool_name}\">\n{json.dumps(payload, indent=2)}\n</tool_response>"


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
            f"\nKeep your internal reasoning concise (target <= {budget} tokens) before "
            "outputting the final ```c code block."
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
) -> str:
    # Anti-leakage invariant: NEVER reference task.original_c_code or task.perturbed_c_code!
    tools_str = ", ".join(session_info.available_tools) or (
        "inspect_binary, run_python_analysis, probe_emulate, compile_and_check_c, submit_final_c"
    )
    parts = [
        f"Task ID: {task.task_id}",
        f"Session ID: {session_info.session_id}",
        f"Exported symbol: `{task.exported_symbol}`",
        f"Target architecture: `{task.target_arch}`",
        f"Available tools: {tools_str}",
        f"Budgets: max_steps={session_info.max_steps}, probe_budget={session_info.probe_budget}",
        "",
        f"### ABI Header\n```c\n{session_info.abi_header.strip()}\n```",
    ]
    if session_info.initial_summary:
        parts.extend(["", f"### Binary Triage Summary\n{session_info.initial_summary.strip()}"])
    if session_info.obfuscated_disassembly_preview:
        parts.extend(
            [
                "",
                f"### Initial Disassembly Preview\n```asm\n{session_info.obfuscated_disassembly_preview.strip()}\n```",
            ]
        )
    parts.extend(
        [
            "",
            "Analyze `libobf.so` using tools as needed (or directly if simple), and finish by "
            "calling `submit_final_c` with clean, simplified, 100% equivalent C11 code for "
            f"`{task.exported_symbol}`.",
        ]
    )
    return "\n".join(parts)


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
    ) -> list[dict[str, str]]:
        """Build initial multi-turn messages for tool-augmented Red (strictly zero source leakage)."""
        user_body = _agentic_red_user_content(task, session_info)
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
        max_output_chars: int = 4096,
    ) -> str:
        """Render a bounded ``<tool_response>`` observation for the next turn."""
        return format_tool_response(tool_name, response, max_output_chars=max_output_chars)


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
) -> list[dict[str, str]]:
    """Build Red multi-turn tool-agent messages using the model's registered strategy."""
    strategy = get_prompt_strategy(model, override=strategy_override)
    return strategy.build_agentic_red_messages(task, session_info, model)
