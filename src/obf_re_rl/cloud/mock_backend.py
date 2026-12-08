"""Deterministic 0-CU local mock backends for end-to-end testing against Docker verifier.

Supports:
    - ``MockInferenceBackend``:
      * ``smart_c``: compiler-resistant obfuscated C (Blue) and clean C stubs or
        reference solutions (Red).
      * ``agentic``: emits valid Blue Level-2 ``PassPipelineSpec`` JSON
        (``mba_sub`` + ``const_enc`` + ``bcf`` + ``cff``) AND multi-turn Red
        tool calls (``inspect_binary`` -> ``run_python_analysis`` with ``z3`` +
        ``capstone`` -> ``submit_final_c``) so 0-CU E2E tests exercise the REAL
        LLVM-18 pass plugin & offline Docker RE tool sandbox!
      * ``passthrough``, ``cheat_asm``, ``syntax_error``, and ``canned_responses``.
    - ``MockRLTrainer``: deterministic GRPO/GSPO/DAPO group-advantage computation,
      ``arch_mods_manifest.json`` persistence, and adapter checkpoint markers at 0 CU.
"""

from __future__ import annotations

import asyncio
import json
import re
import threading
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, Literal

from obf_re_rl.cloud.arch_mods import save_arch_mod_manifest
from obf_re_rl.cloud.base import InferenceBackend, RLTrainerBackend
from obf_re_rl.cloud.remote_worker.grpo_step import (
    compute_group_advantages,
    filter_zero_variance_groups,
)
from obf_re_rl.protocol import (
    ArchModReport,
    InferenceRequest,
    InferenceResponse,
    RolloutBatch,
    TrainStepResult,
)
from obf_re_rl.registry import INFERENCE_BACKEND_REGISTRY, TRAINER_BACKEND_REGISTRY

MockStrategy = Literal[
    "smart_c",
    "passthrough",
    "cheat_asm",
    "syntax_error",
    "agentic",
    "agentic_compact",
    "agentic_draft_timeout",
]

_CODE_BLOCK_RE = re.compile(r"```(?:c|cpp|h)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
_EXPORT_SYMBOL_RE = re.compile(r"Exported symbol:\s*`?([A-Za-z_][A-Za-z0-9_]*)`?", re.IGNORECASE)
_FN_PROTO_RE = re.compile(
    r"^\s*(?:extern\s+)?([A-Za-z_][A-Za-z0-9_\s\*]*?[\s\*])\s*([A-Za-z_][A-Za-z0-9_]*)\s*\(([^;{}]*)\)\s*;",
    re.MULTILINE,
)

_MOCK_Z3_CAPSTONE_SCRIPT = (
    "import os, z3, capstone\n"
    "x = z3.BitVec('x', 32)\n"
    "y = z3.BitVec('y', 32)\n"
    "s = z3.Solver()\n"
    "s.add(((x ^ y) + 2 * (x & y)) != (x + y))\n"
    "print('z3_mba_identity_verified:', s.check() == z3.unsat)\n"
    "cs = capstone.Cs(capstone.CS_ARCH_X86, capstone.CS_MODE_64)\n"
    "print('capstone_ready:', cs is not None, 'libobf_exists:', os.path.exists('libobf.so'))\n"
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

    fn_pattern = re.compile(
        rf"\b{re.escape(symbol)}\s*\([^;{{}}]*\)\s*\{{",
        re.DOTALL,
    )
    match = fn_pattern.search(c_code)
    if match:
        insert_pos = match.end()
        return c_code[:insert_pos] + opaque_block + c_code[insert_pos:]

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


def _synthesize_mock_pass_pipeline(variant: int = 0) -> str:
    """Emit a deterministic Blue Level-2 LLVM-18 PassPipelineSpec JSON calibrated within budgets."""
    seed = 1337 + variant * 17
    pipelines = [
        {
            "toolchain": "x86_64_clang18_obfpass",
            "pipeline_stage": "optimizer_last",
            "seed": seed,
            "max_text_ratio": 8.0,
            "passes": [
                {"name": "mba_sub", "enabled": True, "params": {"prob": 0.5, "depth": 1, "opaque_zero": 1, "seed": seed}},
                {"name": "const_enc", "enabled": True, "params": {"prob": 0.6, "steps": 1, "seed": seed + 1}},
            ],
        },
        {
            "toolchain": "x86_64_clang18_obfpass",
            "pipeline_stage": "optimizer_last",
            "seed": seed,
            "max_text_ratio": 8.0,
            "passes": [
                {"name": "mba_sub", "enabled": True, "params": {"prob": 0.35, "depth": 1, "opaque_zero": 1, "seed": seed}},
                {"name": "const_enc", "enabled": True, "params": {"prob": 0.4, "steps": 1, "seed": seed + 1}},
                {"name": "bcf", "enabled": True, "params": {"prob": 0.2, "junk": 3, "seed": seed + 2}},
                {"name": "cff", "enabled": True, "params": {"prob": 1.0, "min_blocks": 2, "split_straight": 1, "seed": seed + 3}},
            ],
        },
    ]
    spec = pipelines[variant % len(pipelines)]
    return f"<obf_pipeline>\n{json.dumps(spec, indent=2)}\n</obf_pipeline>"


def _count_tool_responses(messages: list[dict[str, str]]) -> int:
    count = 0
    for msg in messages:
        role = str(msg.get("role", "")).lower()
        content = str(msg.get("content", ""))
        if role == "tool" or "<tool_response" in content.lower():
            count += 1
    return count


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
        per_task_delay_sec: dict[str, float] | None = None,
        per_turn_delay_sec: float = 0.0,
        auto_finalize_on_urgent: bool = False,
    ) -> None:
        self.strategy = strategy
        self.canned_responses = dict(canned_responses or {})
        self.reference_solutions = dict(reference_solutions or {})
        self.response_fn = response_fn
        self.simulated_latency_ms = float(simulated_latency_ms)
        self.per_task_delay_sec = dict(per_task_delay_sec or {})
        self.per_turn_delay_sec = max(0.0, float(per_turn_delay_sec))
        self.auto_finalize_on_urgent = bool(auto_finalize_on_urgent)
        self.recorded_requests: list[InferenceRequest] = []
        self._lock = threading.Lock()
        self._in_flight: int = 0
        self.concurrent_in_flight_peak: int = 0

    def _resolve_candidate_c(
        self,
        request: InferenceRequest,
        blocks: list[str],
        symbol: str,
    ) -> str:
        if request.task_id in self.reference_solutions:
            return self.reference_solutions[request.task_id].strip()
        abi_header = str(request.metadata.get("abi_header") or (blocks[0] if blocks else ""))
        return _synthesize_abi_stub(abi_header, symbol=symbol).strip()

    def _generate_one(self, request: InferenceRequest, sample_idx: int) -> tuple[str | None, str]:
        # Handle Automatic Stage-B LLM Context Compaction Fold cleanly under ANY strategy.
        if bool(request.metadata.get("compaction_fold")):
            symbol = _infer_exported_symbol(_extract_prompt_text(request), request.metadata)
            fold_obj = {
                "working_memory_summary": (
                    f"Compacted RE working memory for `{symbol}` ({request.task_id}): "
                    "ABI header, binary triage digest, and prior tool observations folded cleanly."
                ),
                "confirmed_facts": [
                    f"target_symbol={symbol}",
                    f"task_id={request.task_id}",
                    "Prior bulky tool stdout folded to reclaim context window.",
                ],
                "next_hypothesis": (
                    "Validate candidate C with compile_and_check_c against libobf.so and call submit_final_c."
                ),
            }
            return None, json.dumps(fold_obj)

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
            wants_pipeline = (
                self.strategy in {"agentic", "agentic_compact", "agentic_draft_timeout"}
                and (
                    request.metadata.get("blue_mode") == "pass_pipeline"
                    or "<obf_pipeline>" in prompt_text
                    or "mba_sub" in prompt_text
                )
            )
            if wants_pipeline:
                return trace, _synthesize_mock_pass_pipeline(variant=sample_idx)

            source_c = str(request.metadata.get("source_c_code") or (blocks[-1] if blocks else ""))
            if not source_c:
                source_c = f"int {symbol}(int x) {{ return x + 1; }}"
            if self.strategy == "passthrough":
                return trace, f"```c\n{source_c}\n```"
            obfuscated = _obfuscate_c_safely(source_c, symbol=symbol, variant=sample_idx)
            return trace, f"```c\n{obfuscated}\n```"

        # Agentic multi-turn Red modes
        is_agentic_red = self.strategy in {
            "agentic",
            "agentic_compact",
            "agentic_draft_timeout",
        } and (
            bool(request.metadata.get("agentic"))
            or "inspect_binary" in prompt_text
            or "submit_final_c" in prompt_text
        )
        if is_agentic_red:
            raw_turn = request.metadata.get("turn_index")
            turn_idx = int(raw_turn) if raw_turn is not None else _count_tool_responses(request.messages)
            candidate_c = self._resolve_candidate_c(request, blocks, symbol)

            if self.auto_finalize_on_urgent and "URGENT:" in prompt_text:
                call = {"name": "submit_final_c", "arguments": {"c_code": candidate_c}}
                return trace, f"<tool_call>{json.dumps(call)}</tool_call>"

            if self.strategy == "agentic_compact":
                if turn_idx == 0:
                    call = {
                        "name": "inspect_binary",
                        "arguments": {"mode": "disasm", "max_lines": 120},
                    }
                    return trace, f"<tool_call>{json.dumps(call)}</tool_call>"
                if turn_idx == 1:
                    call = {
                        "name": "compact_context",
                        "arguments": {
                            "working_memory_summary": f"Disassembled {symbol}; ready to verify C draft.",
                            "confirmed_facts": [f"symbol={symbol}", "disassembly inspected"],
                            "next_hypothesis": "Compile and diff candidate C against libobf.so.",
                        },
                    }
                    return trace, f"<tool_call>{json.dumps(call)}</tool_call>"
                if turn_idx == 2:
                    call = {
                        "name": "compile_and_check_c",
                        "arguments": {"c_code": candidate_c},
                    }
                    return trace, f"<tool_call>{json.dumps(call)}</tool_call>"
                call = {"name": "submit_final_c", "arguments": {"c_code": candidate_c}}
                return trace, f"<tool_call>{json.dumps(call)}</tool_call>"

            if self.strategy == "agentic_draft_timeout":
                if turn_idx == 0:
                    call = {
                        "name": "compile_and_check_c",
                        "arguments": {"c_code": candidate_c},
                    }
                    return trace, f"<tool_call>{json.dumps(call)}</tool_call>"
                # Keep probing without submitting so grace-period auto-submit fires on verified draft.
                call = {
                    "name": "inspect_binary",
                    "arguments": {"mode": "summary"},
                }
                return trace, f"<tool_call>{json.dumps(call)}</tool_call>"

            # Default "agentic": inspect_binary -> run_python_analysis -> submit_final_c (2 tool steps)
            if turn_idx == 0:
                call = {
                    "name": "inspect_binary",
                    "arguments": {"mode": "disasm", "max_lines": 120},
                }
                return trace, f"<tool_call>{json.dumps(call)}</tool_call>"
            if turn_idx == 1:
                call = {
                    "name": "run_python_analysis",
                    "arguments": {"script": _MOCK_Z3_CAPSTONE_SCRIPT},
                }
                return trace, f"<tool_call>{json.dumps(call)}</tool_call>"

            call = {
                "name": "submit_final_c",
                "arguments": {"c_code": candidate_c},
            }
            return trace, f"<tool_call>{json.dumps(call)}</tool_call>"

        # Single-turn Red role: use explicit test reference solution if provided,
        # otherwise emit a clean compilable C stub matching the ABI header from prompt.
        if request.task_id in self.reference_solutions:
            return trace, f"```c\n{self.reference_solutions[request.task_id].strip()}\n```"

        abi_header = str(request.metadata.get("abi_header") or (blocks[0] if blocks else ""))
        stub_c = _synthesize_abi_stub(abi_header, symbol=symbol)
        return trace, f"```c\n{stub_c.strip()}\n```"

    def _build_response(self, request: InferenceRequest) -> InferenceResponse:
        with self._lock:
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

    def generate(self, request: InferenceRequest) -> InferenceResponse:
        return self._build_response(request)

    async def agenerate(self, request: InferenceRequest) -> InferenceResponse:
        """Async mock generation exercising true concurrent multi-instance scheduling."""
        with self._lock:
            self._in_flight += 1
            if self._in_flight > self.concurrent_in_flight_peak:
                self.concurrent_in_flight_peak = self._in_flight
        try:
            delay = self.per_task_delay_sec.get(request.task_id, self.per_turn_delay_sec)
            if delay > 0.0:
                await asyncio.sleep(delay)
            else:
                await asyncio.sleep(0)
            return self._build_response(request)
        finally:
            with self._lock:
                self._in_flight = max(0, self._in_flight - 1)

    async def agenerate_batch(self, requests: Sequence[InferenceRequest]) -> list[InferenceResponse]:
        """Run all mock requests concurrently via ``asyncio.gather``."""
        return list(await asyncio.gather(*(self.agenerate(req) for req in requests)))

    def health_check(self) -> dict[str, Any]:
        return {
            "status": "ok",
            "backend": self.backend_kind,
            "strategy": self.strategy,
            "requests_served": len(self.recorded_requests),
            "concurrent_in_flight_peak": self.concurrent_in_flight_peak,
        }


@TRAINER_BACKEND_REGISTRY.register("mock")
class MockRLTrainer(RLTrainerBackend):
    """Deterministic 0-CU RL trainer exercising GRPO/GSPO/DAPO math & checkpoints."""

    trainer_kind: str = "mock"

    def __init__(self, checkpoint_root: str | Path | None = None) -> None:
        self.checkpoint_root = Path(checkpoint_root) if checkpoint_root else None
        self.recorded_batches: list[RolloutBatch] = []

    def train_step(self, batch: RolloutBatch) -> TrainStepResult:
        self.recorded_batches.append(batch)
        sample_dicts = [s.model_dump() for s in batch.samples]
        scale_by_std = batch.algorithm != "dr_grpo" and batch.length_norm_mode != "dr_grpo"
        advantages = compute_group_advantages(sample_dicts, scale_by_std=scale_by_std)

        dropped_zero_var = 0
        kept_advs = advantages
        if batch.filter_zero_variance_groups or batch.algorithm == "dapo":
            _kept_s, kept_advs, dropped_zero_var = filter_zero_variance_groups(
                sample_dicts, advantages
            )

        mean_reward = (
            sum(s.reward for s in batch.samples) / len(batch.samples) if batch.samples else 0.0
        )
        mean_abs_adv = (
            sum(abs(a) for a in kept_advs) / len(kept_advs) if kept_advs else 0.0
        )

        arch_reports = [
            ArchModReport(
                name=spec.name,
                applied=spec.enabled,
                added_params=0,
                trainable_params=0,
                identity_verified=spec.enabled,
                details={"mock": True, "params": dict(spec.params)},
            )
            for spec in batch.model.arch_mods
        ]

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
                        "algorithm": batch.algorithm,
                        "importance_sampling_level": batch.importance_sampling_level,
                        "eps_low": batch.eps_low,
                        "eps_high": batch.eps_high,
                        "freeze_routers": batch.freeze_routers,
                        "aux_loss_coef": batch.aux_loss_coef,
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
            if batch.model.arch_mods:
                save_arch_mod_manifest(ckpt_dir, batch.model.arch_mods, arch_reports)
            ckpt_str = str(ckpt_dir)

        return TrainStepResult(
            batch_id=batch.batch_id,
            step=batch.step,
            role=batch.role,
            trainer_backend=self.trainer_kind,
            algorithm=batch.algorithm,
            importance_sampling_level=batch.importance_sampling_level,
            eps_low=batch.eps_low,
            eps_high=batch.eps_high,
            freeze_routers=batch.freeze_routers,
            aux_loss_coef=batch.aux_loss_coef,
            loss=round(max(0.0, 0.25 - 0.05 * mean_reward), 6),
            kl_divergence=round(0.01 * mean_abs_adv, 6),
            mean_reward=round(mean_reward, 6),
            checkpoint_path=ckpt_str,
            peak_vram_gb=0.0,
            wall_time_sec=0.01,
            estimated_cu_used=0.0,
            arch_mod_reports=arch_reports,
            metrics={
                "num_samples": float(len(kept_advs)),
                "dropped_zero_variance_samples": float(dropped_zero_var),
                "mean_abs_advantage": round(mean_abs_adv, 6),
                "mock": 1.0,
            },
        )
