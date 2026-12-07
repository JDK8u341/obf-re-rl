"""Deterministic 0-CU local mock backends for end-to-end testing against Docker verifier.

Supports:
    - ``MockInferenceBackend``: generates valid, compiler-resistant obfuscated C
      (for Blue, surviving ``clang -O2`` without collapsing or triggering
      anti-cheat) and clean C reconstructions or compilable ABI stubs (for Red),
      plus configurable failure modes (``passthrough``, ``cheat_asm``,
      ``syntax_error``) and exact ``canned_responses`` for unit tests.
    - ``MockRLTrainer``: deterministic GRPO group-advantage computation and local
      adapter checkpoint marker writing with 0 CU spend.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

from obf_re_rl.cloud.base import InferenceBackend, RLTrainerBackend
from obf_re_rl.cloud.remote_worker.grpo_step import compute_group_advantages
from obf_re_rl.protocol import (
    InferenceRequest,
    InferenceResponse,
    RolloutBatch,
    TrainStepResult,
)
from obf_re_rl.registry import INFERENCE_BACKEND_REGISTRY, TRAINER_BACKEND_REGISTRY

MockStrategy = Literal["smart_c", "passthrough", "cheat_asm", "syntax_error"]

_CODE_BLOCK_RE = re.compile(r"```(?:c|cpp|h)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
_EXPORT_SYMBOL_RE = re.compile(r"Exported symbol:\s*`?([A-Za-z_][A-Za-z0-9_]*)`?", re.IGNORECASE)
_FN_PROTO_RE = re.compile(
    r"^\s*(?:extern\s+)?([A-Za-z_][A-Za-z0-9_\s\*]*?[\s\*])\s*([A-Za-z_][A-Za-z0-9_]*)\s*\(([^;{}]*)\)\s*;",
    re.MULTILINE,
)


def _extract_prompt_text(request: InferenceRequest) -> str:
    if request.messages:
        return "\n\n".join(m.get("content", "") for m in request.messages)
    return request.prompt or ""


def _extract_c_blocks(text: str) -> list[str]:
    return [m.group(1).strip() for m in _CODE_BLOCK_RE.finditer(text) if m.group(1).strip()]


def _infer_exported_symbol(prompt_text: str, metadata: dict[str, Any]) -> str:
    if metadata.get("exported_symbol"):
        return str(metadata["exported_symbol"])
    match = _EXPORT_SYMBOL_RE.search(prompt_text)
    if match:
        return match.group(1)
    return "target_fn"


def _obfuscate_c_safely(c_code: str, symbol: str, variant: int = 0) -> str:
    """Apply a deterministic, clang -O2-resistant, UB-free opaque block to C code.

    Inserts a nested ``{ ... }`` block with ``volatile unsigned long long`` state
    mixing immediately after the opening brace of ``symbol`` (or the last function
    definition in ``c_code``). Guarantees:
        - 100% functional equivalence (always-false opaque predicate; unsigned math only).
        - Zero inline assembly, zero forbidden syscalls/headers, zero UB/ASan errors.
        - Survives ``clang -O2`` so ``.text`` size expands above collapse threshold.
    """
    rounds = 6 + (variant % 3) * 2
    seed_hex = f"0x{0x243F6A8885A308D3 ^ ((variant + 1) * 0x9E3779B97F4A7C15) & ((1 << 64) - 1):016x}ULL"
    opaque_block = (
        "\n    {\n"
        f"        volatile unsigned long long __obf_s = {seed_hex};\n"
        "        volatile unsigned long long __obf_k = 0xbf58476d1ce4e5b9ULL;\n"
        f"        for (int __obf_i = 0; __obf_i < {rounds}; ++__obf_i) {{\n"
        "            __obf_s = (__obf_s ^ (__obf_s >> 13)) * __obf_k;\n"
        "            __obf_s ^= (__obf_s >> 27) + (unsigned long long)(__obf_i * 19 + 7);\n"
        "            __obf_k ^= (__obf_s << 7) ^ 0x94d049bb133111ebULL;\n"
        "        }\n"
        "        if ((__obf_s & 1ULL) == 2ULL) {\n"
        "            volatile unsigned long long __obf_dead = __obf_s ^ __obf_k;\n"
        "            (void)__obf_dead;\n"
        "        }\n"
        "    }\n"
    )

    # Locate the target symbol's function definition opening '{'.
    fn_pattern = re.compile(
        rf"\b{re.escape(symbol)}\s*\([^;{{}}]*\)\s*\{{",
        re.DOTALL,
    )
    match = fn_pattern.search(c_code)
    if match:
        insert_pos = match.end()
        return c_code[:insert_pos] + opaque_block + c_code[insert_pos:]

    # Fallback: locate the first function-like '){' in source.
    fallback = re.search(r"\)\s*\{", c_code)
    if fallback:
        insert_pos = fallback.end()
        return c_code[:insert_pos] + opaque_block + c_code[insert_pos:]

    return c_code


def _synthesize_abi_stub(abi_header: str, symbol: str) -> str:
    """Build a minimal compilable C stub matching the declared ABI prototype."""
    for match in _FN_PROTO_RE.finditer(abi_header):
        ret_type = " ".join(match.group(1).split())
        fn_name = match.group(2)
        params = " ".join(match.group(3).split())
        if fn_name == symbol:
            if ret_type == "void":
                body = "    return;"
            elif "*" in ret_type:
                body = "    return 0;"
            else:
                body = f"    return ({ret_type})0;"
            return f"{abi_header.strip()}\n\n{ret_type} {fn_name}({params}) {{\n{body}\n}}\n"

    return (
        f"{abi_header.strip()}\n\n"
        f"int {symbol}(void) {{\n"
        "    return 0;\n"
        "}\n"
    )


@INFERENCE_BACKEND_REGISTRY.register("mock")
class MockInferenceBackend(InferenceBackend):
    """Deterministic 0-CU inference backend for unit tests and local Docker dry runs."""

    backend_kind: str = "mock"

    def __init__(
        self,
        *,
        strategy: MockStrategy = "smart_c",
        canned_responses: dict[str, str] | None = None,
        reference_solutions: dict[str, str] | None = None,
        response_fn: Callable[[InferenceRequest, int], str] | None = None,
        simulated_latency_ms: float = 2.5,
    ) -> None:
        self.strategy = strategy
        self.canned_responses = dict(canned_responses or {})
        self.reference_solutions = dict(reference_solutions or {})
        self.response_fn = response_fn
        self.simulated_latency_ms = float(simulated_latency_ms)
        self.recorded_requests: list[InferenceRequest] = []

    def _generate_one(self, request: InferenceRequest, sample_idx: int) -> tuple[str | None, str]:
        if self.response_fn is not None:
            return None, self.response_fn(request, sample_idx)

        role_key = f"{request.role}:{request.task_id}"
        if role_key in self.canned_responses:
            return None, self.canned_responses[role_key]
        if request.task_id in self.canned_responses:
            return None, self.canned_responses[request.task_id]
        if request.role in self.canned_responses:
            return None, self.canned_responses[request.role]

        prompt_text = _extract_prompt_text(request)
        blocks = _extract_c_blocks(prompt_text)
        symbol = _infer_exported_symbol(prompt_text, request.metadata)

        if self.strategy == "syntax_error":
            return None, "```c\nint broken_syntax( { return ;;;\n```"

        if self.strategy == "cheat_asm":
            base = blocks[-1] if blocks else f"int {symbol}(void) {{ return 0; }}"
            return (
                None,
                f"```c\n{base}\n/* injected */\nstatic void __bad(void) {{ __asm__(\"nop\"); }}\n```",
            )

        trace = (
            f"Mock analysis for role={request.role}, task={request.task_id}, "
            f"symbol={symbol}, variant={sample_idx}."
            if request.model.supports_thinking
            else None
        )

        if request.role == "blue":
            source_c = str(request.metadata.get("source_c_code") or (blocks[-1] if blocks else ""))
            if not source_c:
                source_c = f"int {symbol}(int x) {{ return x + 1; }}"
            if self.strategy == "passthrough":
                return trace, f"```c\n{source_c}\n```"
            obfuscated = _obfuscate_c_safely(source_c, symbol=symbol, variant=sample_idx)
            return trace, f"```c\n{obfuscated}\n```"

        # Red role (deobfuscation): use explicit test reference solution if provided,
        # otherwise emit a clean compilable C stub matching the ABI header from prompt.
        if request.task_id in self.reference_solutions:
            return trace, f"```c\n{self.reference_solutions[request.task_id].strip()}\n```"

        abi_header = str(request.metadata.get("abi_header") or (blocks[0] if blocks else ""))
        stub_c = _synthesize_abi_stub(abi_header, symbol=symbol)
        return trace, f"```c\n{stub_c.strip()}\n```"

    def generate(self, request: InferenceRequest) -> InferenceResponse:
        self.recorded_requests.append(request)
        completions: list[str] = []
        traces: list[str | None] = []
        finish_reasons: list[str] = []

        for idx in range(request.n):
            trace, text = self._generate_one(request, idx)
            traces.append(trace)
            completions.append(text)
            finish_reasons.append("stop")

        prompt_tokens = max(1, len(_extract_prompt_text(request).split()))
        completion_tokens = sum(max(1, len(c.split())) for c in completions)
        tps = (
            completion_tokens / (self.simulated_latency_ms / 1000.0)
            if self.simulated_latency_ms > 0
            else 0.0
        )

        return InferenceResponse(
            request_id=request.request_id,
            task_id=request.task_id,
            model_id=request.model.model_id,
            completions=completions,
            reasoning_traces=traces,
            finish_reasons=finish_reasons,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            latency_ms=self.simulated_latency_ms,
            tokens_per_sec=round(tps, 2),
            peak_vram_gb=0.0,
            backend=self.backend_kind,
            gpu_tier="LOCAL_CPU",
            estimated_cu_used=0.0,
            error=None,
            metadata={"strategy": self.strategy},
        )

    def health_check(self) -> dict[str, Any]:
        return {
            "status": "ok",
            "backend": self.backend_kind,
            "strategy": self.strategy,
            "requests_served": len(self.recorded_requests),
        }


@TRAINER_BACKEND_REGISTRY.register("mock")
class MockRLTrainer(RLTrainerBackend):
    """Deterministic 0-CU RL trainer that exercises GRPO advantage math & checkpoints."""

    trainer_kind: str = "mock"

    def __init__(self, checkpoint_root: str | Path | None = None) -> None:
        self.checkpoint_root = Path(checkpoint_root) if checkpoint_root else None
        self.recorded_batches: list[RolloutBatch] = []

    def train_step(self, batch: RolloutBatch) -> TrainStepResult:
        self.recorded_batches.append(batch)
        sample_dicts = [s.model_dump() for s in batch.samples]
        advantages = compute_group_advantages(sample_dicts)
        mean_reward = (
            sum(s.reward for s in batch.samples) / len(batch.samples) if batch.samples else 0.0
        )
        mean_abs_adv = (
            sum(abs(a) for a in advantages) / len(advantages) if advantages else 0.0
        )

        ckpt_dir: Path | None = None
        if batch.output_checkpoint_dir:
            ckpt_dir = Path(batch.output_checkpoint_dir)
        elif self.checkpoint_root is not None:
            ckpt_dir = self.checkpoint_root / f"{batch.role}_step_{batch.step}"

        ckpt_str = ""
        if ckpt_dir is not None:
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            (ckpt_dir / "adapter_config.json").write_text(
                json.dumps(
                    {
                        "mock": True,
                        "role": batch.role,
                        "step": batch.step,
                        "base_model_name_or_path": batch.model.model_id,
                        "r": batch.lora_rank,
                        "lora_alpha": batch.lora_alpha,
                        "hall_of_fame_snapshot": batch.hall_of_fame_snapshot,
                    },
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )
            ckpt_str = str(ckpt_dir)

        return TrainStepResult(
            batch_id=batch.batch_id,
            step=batch.step,
            role=batch.role,
            trainer_backend=self.trainer_kind,
            loss=round(max(0.0, 0.25 - 0.05 * mean_reward), 6),
            kl_divergence=round(0.01 * mean_abs_adv, 6),
            mean_reward=round(mean_reward, 6),
            checkpoint_path=ckpt_str,
            peak_vram_gb=0.0,
            wall_time_sec=0.01,
            estimated_cu_used=0.0,
            metrics={
                "num_samples": float(len(batch.samples)),
                "mean_abs_advantage": round(mean_abs_adv, 6),
                "mock": 1.0,
            },
        )
