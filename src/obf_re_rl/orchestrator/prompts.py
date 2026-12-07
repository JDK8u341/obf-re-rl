"""Prompt templates, model-family PromptStrategy plugins, and C code extraction.

Every prompt adapter is registered in :data:`obf_re_rl.registry.PROMPT_STRATEGY_REGISTRY`
so model-specific reasoning/thinking-budget conventions (Spark-X2.6-4B, Qwen3/3.5,
DeepSeek-R1, Gemma, Phi-4, LLM4Decompile) plug in via YAML without modifying the
core orchestration loop.
"""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from typing import Any

from obf_re_rl.cloud.base import split_reasoning_and_content
from obf_re_rl.protocol import ModelSpec, TargetFunctionSpec
from obf_re_rl.registry import PROMPT_STRATEGY_REGISTRY

_FENCED_CODE_RE = re.compile(
    r"```(?P<lang>[A-Za-z0-9_+-]*)\s*\n(?P<code>.*?)```",
    re.DOTALL,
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


class PromptStrategy(ABC):
    """Pluggable prompt & response-extraction adapter for a model family."""

    name: str = "default"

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
        """Build chat messages for Blue (Obfuscator)."""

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
    """Adapter for Qwen3 / Qwen3.5 supporting native ``enable_thinking`` toggle."""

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


@PROMPT_STRATEGY_REGISTRY.register("deepseek_r1")
class DeepSeekR1PromptStrategy(PromptStrategy):
    """Adapter for DeepSeek-R1-Distill models (embeds instructions in user message)."""

    name: str = "deepseek_r1"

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
