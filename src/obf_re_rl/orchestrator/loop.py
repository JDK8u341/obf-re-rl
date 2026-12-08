"""Decoupled episode orchestrator for static & agentic probing and RL self-play.

Strict separation of concerns:
    - Local Docker Verifier HTTP API (``VerifierClient``): corpus sampling,
      anti-memorization perturbation, ``clang -O2`` + LLVM-18 pass compilation
      & stripping, ``objdump``/``r2``/``capstone``/``unicorn``/``z3`` offline
      Red tool sandbox (``/v1/session/red/{start,tool,submit}``), seccomp/rlimit
      differential ``.so`` verification, anti-cheat checks, and reward scoring.
    - Cloud Inference & RL Backends: ONLY prompt -> completion inference and
      optional decoupled GPU LoRA GRPO/GSPO weight updates on locally-scored rollouts.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import threading
import uuid
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import httpx

from obf_re_rl.cloud import (
    InferenceBackend,
    RLTrainerBackend,
)
from obf_re_rl.orchestrator.agent_harness import AgentEpisodeSpec, AsyncREAgentRunner
from obf_re_rl.orchestrator.config import (
    OrchestratorConfig,
    build_inference_backend_from_config,
    build_trainer_backend_from_config,
    load_config,
    parse_override_value,
    resolve_model_for_hardware,
    resolve_model_spec,
)
from obf_re_rl.orchestrator.prompts import get_prompt_strategy
from obf_re_rl.protocol import (
    VERIFIER_ENDPOINTS,
    DeobfuscationSubmission,
    DifficultyTier,
    EpisodeRecord,
    HealthResponse,
    InferenceRequest,
    InferenceResponse,
    ListTasksResponse,
    ModelSpec,
    ObfuscationSubmission,
    PassPipelineSpec,
    PerturbationSpec,
    RedToolCallRequest,
    RedToolCallResponse,
    RewardBreakdown,
    Role,
    RolloutBatch,
    RolloutSample,
    SampleTaskRequest,
    SampleTaskResponse,
    ScoreEpisodeRequest,
    ScoreEpisodeResponse,
    StartRedSessionRequest,
    StartRedSessionResponse,
    SubmitRedSessionRequest,
    TargetFunctionSpec,
    TrainStepResult,
    VerificationResult,
    VerifyDeobfuscationRequest,
    VerifyDeobfuscationResponse,
    VerifyObfuscationRequest,
    VerifyObfuscationResponse,
)
from obf_re_rl.registry import WORKFLOW_REGISTRY, describe_registries

logger = logging.getLogger(__name__)


class VerifierClient:
    """Typed HTTP/UDS client for the portable local Docker verifier service."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8787",
        *,
        timeout_sec: float = 120.0,
        uds_path: str | None = None,
        token: str | None = None,
        token_env: str = "OBF_RE_RL_TOKEN",
        client: httpx.Client | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.uds_path = uds_path
        resolved_token = token if token is not None else os.environ.get(token_env)
        headers: dict[str, str] = {}
        if resolved_token:
            headers["X-Verifier-Token"] = resolved_token
        self._owns_client = client is None
        if client is not None:
            self._client = client
        else:
            transport = httpx.HTTPTransport(uds=uds_path) if uds_path else None
            effective_base = "http://verifier.local" if uds_path else self.base_url
            self._client = httpx.Client(
                base_url=effective_base,
                headers=headers,
                timeout=httpx.Timeout(timeout_sec),
                transport=transport,
            )

    def _url(self, endpoint_key: str) -> str:
        path = VERIFIER_ENDPOINTS[endpoint_key]
        if self._client.base_url and str(self._client.base_url):
            return path
        return f"{self.base_url}{path}"

    def health(self) -> HealthResponse:
        resp = self._client.get(self._url("health"))
        resp.raise_for_status()
        return HealthResponse.model_validate(resp.json())

    def list_tasks(self) -> ListTasksResponse:
        resp = self._client.get(self._url("list_tasks"))
        resp.raise_for_status()
        return ListTasksResponse.model_validate(resp.json())

    def sample_task(self, request: SampleTaskRequest | None = None) -> SampleTaskResponse:
        payload = (request or SampleTaskRequest()).model_dump(mode="json")
        resp = self._client.post(self._url("sample_task"), json=payload)
        resp.raise_for_status()
        return SampleTaskResponse.model_validate(resp.json())

    def verify_obfuscation(
        self,
        request: VerifyObfuscationRequest,
    ) -> VerifyObfuscationResponse:
        resp = self._client.post(
            self._url("verify_obfuscation"),
            json=request.model_dump(mode="json"),
        )
        resp.raise_for_status()
        return VerifyObfuscationResponse.model_validate(resp.json())

    def verify_deobfuscation(
        self,
        request: VerifyDeobfuscationRequest,
    ) -> VerifyDeobfuscationResponse:
        resp = self._client.post(
            self._url("verify_deobfuscation"),
            json=request.model_dump(mode="json"),
        )
        resp.raise_for_status()
        return VerifyDeobfuscationResponse.model_validate(resp.json())

    def score_episode(self, request: ScoreEpisodeRequest) -> ScoreEpisodeResponse:
        resp = self._client.post(
            self._url("score_episode"),
            json=request.model_dump(mode="json"),
        )
        resp.raise_for_status()
        return ScoreEpisodeResponse.model_validate(resp.json())

    def start_red_session(
        self,
        request: StartRedSessionRequest,
    ) -> StartRedSessionResponse:
        """POST /v1/session/red/start to provision an isolated offline Red tool sandbox."""
        resp = self._client.post(
            self._url("red_session_start"),
            json=request.model_dump(mode="json"),
        )
        resp.raise_for_status()
        return StartRedSessionResponse.model_validate(resp.json())

    def call_red_tool(
        self,
        request: RedToolCallRequest,
    ) -> RedToolCallResponse:
        """POST /v1/session/red/tool to run one bounded offline RE tool step."""
        resp = self._client.post(
            self._url("red_session_tool"),
            json=request.model_dump(mode="json"),
        )
        resp.raise_for_status()
        return RedToolCallResponse.model_validate(resp.json())

    def submit_red_session(
        self,
        request: SubmitRedSessionRequest,
    ) -> VerifyDeobfuscationResponse:
        """POST /v1/session/red/submit to grade recovered C and clean up the session."""
        resp = self._client.post(
            self._url("red_session_submit"),
            json=request.model_dump(mode="json"),
        )
        resp.raise_for_status()
        return VerifyDeobfuscationResponse.model_validate(resp.json())

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    def __enter__(self) -> VerifierClient:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


def _write_jsonl(path: Path, records: Sequence[EpisodeRecord]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fp:
        for rec in records:
            fp.write(rec.model_dump_json() + "\n")


def _summarize_probe_metrics(
    model_id: str,
    role: Role,
    records: Sequence[EpisodeRecord],
) -> dict[str, Any]:
    total = len(records)
    if total == 0:
        return {
            "model_id": model_id,
            "role": role,
            "episodes": 0,
            "compile_rate": 0.0,
            "functional_pass_rate": 0.0,
            "sla_pass_rate": 0.0,
            "mean_reward": 0.0,
            "mean_size_ratio": None,
            "mean_compression_ratio": None,
            "mean_tool_steps": 0.0,
            "mean_tool_cost": 0.0,
            "mean_elapsed_sec": 0.0,
            "mean_compactions": 0.0,
            "auto_submit_rate": 0.0,
            "mean_tokens_per_sec": 0.0,
            "peak_vram_gb": None,
            "estimated_cu_used": 0.0,
        }

    compiled = 0
    func_ok = 0
    sla_ok = 0
    auto_sub = 0
    rewards: list[float] = []
    size_ratios: list[float] = []
    comp_ratios: list[float] = []
    tool_steps_list: list[int] = []
    tool_costs: list[float] = []
    elapsed_vals: list[float] = []
    compaction_vals: list[int] = []
    tps_vals: list[float] = []
    vrams: list[float] = []
    cu_total = 0.0

    for rec in records:
        ver = rec.blue_verification if role == "blue" else rec.red_verification
        rew = rec.blue_reward if role == "blue" else rec.red_reward
        if ver is not None:
            if ver.compiled:
                compiled += 1
            if ver.functional_equivalence:
                func_ok += 1
            if ver.size_ratio is not None:
                size_ratios.append(ver.size_ratio)
            if ver.compression_ratio is not None:
                comp_ratios.append(ver.compression_ratio)
        if rew is not None:
            if rew.sla_passed:
                sla_ok += 1
            rewards.append(rew.total_reward)

        tool_steps_list.append(int(rec.tool_steps))
        tool_costs.append(float(rec.tool_cost))
        elapsed_vals.append(float(rec.elapsed_sec))
        compaction_vals.append(int(rec.compaction_count))
        if rec.auto_submitted:
            auto_sub += 1

        tel = rec.inference_telemetry
        if tel.get("tokens_per_sec"):
            tps_vals.append(float(tel["tokens_per_sec"]))
        if tel.get("peak_vram_gb") is not None:
            vrams.append(float(tel["peak_vram_gb"]))
        cu_total += float(tel.get("estimated_cu_used", 0.0))

    return {
        "model_id": model_id,
        "role": role,
        "episodes": total,
        "compile_rate": round(compiled / total, 4),
        "functional_pass_rate": round(func_ok / total, 4),
        "sla_pass_rate": round(sla_ok / total, 4),
        "mean_reward": round(sum(rewards) / len(rewards), 4) if rewards else 0.0,
        "mean_size_ratio": round(sum(size_ratios) / len(size_ratios), 4) if size_ratios else None,
        "mean_compression_ratio": round(sum(comp_ratios) / len(comp_ratios), 4)
        if comp_ratios
        else None,
        "mean_tool_steps": round(sum(tool_steps_list) / total, 3),
        "mean_tool_cost": round(sum(tool_costs) / total, 4),
        "mean_elapsed_sec": round(sum(elapsed_vals) / total, 3),
        "mean_compactions": round(sum(compaction_vals) / total, 3),
        "auto_submit_rate": round(auto_sub / total, 4),
        "mean_tokens_per_sec": round(sum(tps_vals) / len(tps_vals), 2) if tps_vals else 0.0,
        "peak_vram_gb": round(max(vrams), 3) if vrams else None,
        "estimated_cu_used": round(cu_total, 5),
    }


class EpisodeOrchestrator:
    """Coordinates cloud inference/GRPO/GSPO backends with the local Docker verifier."""

    def __init__(
        self,
        config: OrchestratorConfig,
        *,
        verifier: VerifierClient,
        blue_backend: InferenceBackend,
        red_backend: InferenceBackend | None = None,
        trainer: RLTrainerBackend | None = None,
    ) -> None:
        self.config = config
        self.verifier = verifier
        self.blue_backend = blue_backend
        self.red_backend = red_backend if red_backend is not None else blue_backend
        self.trainer = trainer
        self.cumulative_cu_used: float = 0.0
        self._telemetry_lock = threading.Lock()

    def _sample_tasks(
        self,
        *,
        count: int,
        project: str | None,
        task_ids: Sequence[str] = (),
        seed_offset: int = 0,
        fuzz_count: int = 32,
    ) -> list[TargetFunctionSpec]:
        base_pert = self.config.perturbation
        selected_ids: list[str | None] = list(task_ids) if task_ids else []

        if not selected_ids:
            listing = self.verifier.list_tasks()
            available = [
                t.task_id
                for t in listing.tasks
                if project is None or t.project == project
            ]
            if available:
                selected_ids = [available[(seed_offset + i) % len(available)] for i in range(count)]
            else:
                selected_ids = [None] * count

        tasks: list[TargetFunctionSpec] = []
        for idx, tid in enumerate(selected_ids[:count]):
            pert = PerturbationSpec(
                enabled=base_pert.enabled,
                seed=base_pert.seed + seed_offset + idx,
                profile=base_pert.profile,
                max_edits=base_pert.max_edits,
                passes=list(base_pert.passes),
                plugin_params=dict(base_pert.plugin_params),
            )
            req = SampleTaskRequest(
                project=project if tid is None else None,
                task_id=tid,
                toolchain=self.config.verifier.toolchain,
                perturbation=pert,
                include_orig_disassembly=True,
                fuzz_count=fuzz_count,
                fuzz_seed=1337 + seed_offset + idx,
                plugin_params=dict(self.config.verifier.plugin_params),
            )
            tasks.append(self.verifier.sample_task(req).task)
        return tasks

    def _build_blue_request(
        self,
        task: TargetFunctionSpec,
        model: ModelSpec,
        *,
        n: int = 1,
        request_id: str | None = None,
        seed: int | None = None,
        blue_mode: str = "c_source",
    ) -> InferenceRequest:
        strategy = get_prompt_strategy(model)
        if blue_mode == "pass_pipeline":
            messages = strategy.build_blue_pass_pipeline_messages(
                task,
                model,
                max_size_ratio=self.config.self_play.max_size_ratio,
                min_obf_expansion_ratio=self.config.self_play.min_obf_expansion_ratio,
            )
        else:
            messages = strategy.build_blue_messages(
                task,
                model,
                max_size_ratio=self.config.self_play.max_size_ratio,
                min_obf_expansion_ratio=self.config.self_play.min_obf_expansion_ratio,
            )
        plugin_params = strategy.format_request_overrides(model)
        metadata: dict[str, Any] = {
            "exported_symbol": task.exported_symbol,
            "blue_mode": blue_mode,
        }
        if self.blue_backend.backend_kind == "mock":
            metadata["source_c_code"] = task.ground_truth_c_code
        return InferenceRequest(
            request_id=request_id or f"blue-{uuid.uuid4().hex[:8]}",
            task_id=task.task_id,
            role="blue",
            model=model,
            prompt_strategy=strategy.name,
            messages=messages,
            temperature=self.config.generation.temperature,
            top_p=self.config.generation.top_p,
            max_tokens=self.config.generation.max_tokens,
            n=n,
            seed=seed if seed is not None else self.config.generation.seed,
            stop=list(self.config.generation.stop),
            thinking_budget_tokens=model.thinking_budget_tokens,
            budget_forcing_tokens=(
                model.budget_forcing_tokens
                if model.budget_forcing_tokens is not None
                else self.config.generation.budget_forcing_tokens
            ),
            plugin_params=plugin_params,
            metadata=metadata,
        )

    def _build_red_request(
        self,
        task: TargetFunctionSpec,
        disassembly: str,
        model: ModelSpec,
        *,
        n: int = 1,
        request_id: str | None = None,
        seed: int | None = None,
    ) -> InferenceRequest:
        strategy = get_prompt_strategy(model)
        messages = strategy.build_red_messages(task, disassembly, model)
        plugin_params = strategy.format_request_overrides(model)
        # Anti-leakage invariant: NEVER include original_c_code or perturbed_c_code in Red request.
        metadata: dict[str, Any] = {
            "exported_symbol": task.exported_symbol,
            "abi_header": task.abi_header,
        }
        return InferenceRequest(
            request_id=request_id or f"red-{uuid.uuid4().hex[:8]}",
            task_id=task.task_id,
            role="red",
            model=model,
            prompt_strategy=strategy.name,
            messages=messages,
            temperature=self.config.generation.temperature,
            top_p=self.config.generation.top_p,
            max_tokens=self.config.generation.max_tokens,
            n=n,
            seed=seed if seed is not None else self.config.generation.seed,
            stop=list(self.config.generation.stop),
            thinking_budget_tokens=model.thinking_budget_tokens,
            budget_forcing_tokens=(
                model.budget_forcing_tokens
                if model.budget_forcing_tokens is not None
                else self.config.generation.budget_forcing_tokens
            ),
            plugin_params=plugin_params,
            metadata=metadata,
        )

    def _build_rollout_batch(
        self,
        *,
        step: int,
        role: Role,
        model: ModelSpec,
        samples: list[RolloutSample],
        ckpt_dir: str,
        hof_snap: bool,
    ) -> RolloutBatch:
        grpo = self.config.grpo
        batch_kwargs: dict[str, Any] = {
            "batch_id": f"{role}-step{step}-{uuid.uuid4().hex[:6]}",
            "step": step,
            "role": role,
            "model": model,
            "hardware": self.config.hardware,
            "trainer_backend": grpo.trainer_backend,
            "algorithm": grpo.algorithm,
            "freeze_routers": grpo.freeze_routers,
            "aux_loss_coef": grpo.aux_loss_coef,
            "filter_zero_variance_groups": grpo.filter_zero_variance_groups,
            "length_norm_mode": grpo.length_norm_mode,
            "chunk_size_tokens": grpo.chunk_size_tokens,
            "mask_tool_tokens": grpo.mask_tool_tokens,
            "samples": samples,
            "kl_coef": grpo.kl_coef,
            "learning_rate": grpo.learning_rate,
            "lora_rank": grpo.lora_rank,
            "lora_alpha": grpo.lora_alpha,
            "output_checkpoint_dir": ckpt_dir,
            "hall_of_fame_snapshot": hof_snap,
            "plugin_params": dict(grpo.plugin_params),
        }
        if grpo.importance_sampling_level is not None:
            batch_kwargs["importance_sampling_level"] = grpo.importance_sampling_level
        if grpo.eps_low is not None:
            batch_kwargs["eps_low"] = grpo.eps_low
        if grpo.eps_high is not None:
            batch_kwargs["eps_high"] = grpo.eps_high
        return RolloutBatch(**batch_kwargs)

    def _telemetry_from_response(self, resp: InferenceResponse) -> dict[str, Any]:
        with self._telemetry_lock:
            self.cumulative_cu_used = round(self.cumulative_cu_used + resp.estimated_cu_used, 6)
        return {
            "request_id": resp.request_id,
            "backend": resp.backend,
            "gpu_tier": resp.gpu_tier,
            "prompt_tokens": resp.prompt_tokens,
            "completion_tokens": resp.completion_tokens,
            "latency_ms": resp.latency_ms,
            "tokens_per_sec": resp.tokens_per_sec,
            "peak_vram_gb": resp.peak_vram_gb,
            "estimated_cu_used": resp.estimated_cu_used,
        }

    def _make_agent_runner(
        self,
        *,
        max_concurrent_episodes: int | None = None,
    ) -> AsyncREAgentRunner:
        """Instantiate an :class:`AsyncREAgentRunner` bound to this orchestrator's verifier & backend."""
        return AsyncREAgentRunner(
            self.config,
            verifier=self.verifier,
            red_backend=self.red_backend,
            on_response_telemetry=self._telemetry_from_response,
            max_concurrent_episodes=max_concurrent_episodes,
        )

    def _run_agentic_red_episode(
        self,
        *,
        task: TargetFunctionSpec,
        red_model: ModelSpec,
        episode_id: str,
        blue_submission: ObfuscationSubmission | None = None,
        blue_verification: VerificationResult | None = None,
        pass_pipeline: PassPipelineSpec | None = None,
        seed: int | None = None,
        session_ttl_sec: float | None = None,
        time_budget_sec: float | None = None,
        difficulty_tier: DifficultyTier | None = None,
        max_context_tokens: int | None = None,
    ) -> dict[str, Any]:
        """Run one time-budgeted, context-compacting Red episode via :class:`AsyncREAgentRunner`."""
        spec = AgentEpisodeSpec(
            task=task,
            red_model=red_model,
            episode_id=episode_id,
            blue_submission=blue_submission,
            blue_verification=blue_verification,
            pass_pipeline=pass_pipeline,
            seed=seed,
            time_budget_sec=time_budget_sec,
            difficulty_tier=difficulty_tier,
            session_ttl_sec=session_ttl_sec,
            max_context_tokens=max_context_tokens,
        )
        return self._make_agent_runner(max_concurrent_episodes=1).run_one(spec)

    def run_workflow(self, workflow_name: str | None = None, **kwargs: Any) -> dict[str, Any]:
        """Dispatch an episode workflow by registered name in ``WORKFLOW_REGISTRY``."""
        name = workflow_name or self.config.workflow
        wf_fn = WORKFLOW_REGISTRY.get(name)
        return dict(wf_fn(self, **kwargs))

    def run_probe(
        self,
        *,
        models: Sequence[ModelSpec] | None = None,
        roles: Sequence[Role] | None = None,
        num_tasks: int | None = None,
        output_dir: str | Path | None = None,
    ) -> dict[str, Any]:
        """Benchmark candidate models via batched cloud inference & 100% local verification."""
        probe_cfg = self.config.probe
        target_roles: list[Role] = list(roles) if roles is not None else list(probe_cfg.roles)
        count = num_tasks if num_tasks is not None else probe_cfg.num_tasks
        out_dir = Path(output_dir if output_dir is not None else probe_cfg.output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        episodes_path = out_dir / "episodes.jsonl"

        candidate_models = (
            list(models)
            if models is not None
            else (list(probe_cfg.candidates) if probe_cfg.candidates else [self.config.blue_model])
        )

        tasks = self._sample_tasks(
            count=count,
            project=probe_cfg.project,
            task_ids=probe_cfg.task_ids,
            seed_offset=0,
            fuzz_count=probe_cfg.fuzz_count,
        )

        leaderboard: list[dict[str, Any]] = []
        all_records: list[EpisodeRecord] = []

        for raw_model in candidate_models:
            model = resolve_model_for_hardware(raw_model, self.config.hardware)
            strategy = get_prompt_strategy(model)
            verified_blue_by_task: dict[str, VerificationResult] = {}

            if "blue" in target_roles:
                blue_reqs = [
                    self._build_blue_request(
                        task,
                        model,
                        n=probe_cfg.samples_per_task,
                        request_id=f"probe-blue-{idx}-{uuid.uuid4().hex[:6]}",
                    )
                    for idx, task in enumerate(tasks)
                ]
                blue_resps = self.blue_backend.generate_batch(blue_reqs)
                blue_records: list[EpisodeRecord] = []

                for task, resp in zip(tasks, blue_resps, strict=True):
                    tel = self._telemetry_from_response(resp)
                    for s_idx, completion in enumerate(resp.completions):
                        ep_id = f"probe-blue-{task.task_id}-{s_idx}-{uuid.uuid4().hex[:6]}"
                        trace_from_code, c_code = strategy.extract_code(completion)
                        trace = (
                            resp.reasoning_traces[s_idx]
                            if s_idx < len(resp.reasoning_traces) and resp.reasoning_traces[s_idx]
                            else trace_from_code
                        )
                        submission = ObfuscationSubmission(
                            task_id=task.task_id,
                            episode_id=ep_id,
                            model_id=model.model_id,
                            c_code=c_code,
                            abi_header=task.abi_header,
                            raw_response=completion,
                            reasoning_trace=trace,
                            max_size_ratio=self.config.self_play.max_size_ratio,
                            max_runtime_ratio=self.config.self_play.max_runtime_ratio,
                            min_obf_expansion_ratio=self.config.self_play.min_obf_expansion_ratio,
                        )
                        ver_resp = self.verifier.verify_obfuscation(
                            VerifyObfuscationRequest(
                                task=task,
                                submission=submission,
                                toolchain=self.config.verifier.toolchain,
                                sandbox_backend=self.config.verifier.sandbox_backend,
                                enable_sanitizers=self.config.verifier.enable_sanitizers,
                                timeout_sec=self.config.verifier.verify_timeout_sec,
                                plugin_params=dict(self.config.verifier.plugin_params),
                            )
                        )
                        if (
                            ver_resp.verification.passed
                            and ver_resp.verification.disassembly
                            and task.task_id not in verified_blue_by_task
                        ):
                            verified_blue_by_task[task.task_id] = ver_resp.verification
                        rec = EpisodeRecord(
                            episode_id=ep_id,
                            mode="probe_blue",
                            workflow="probe",
                            task_mode=task.task_mode,
                            step=0,
                            task=task,
                            blue_model=model,
                            blue_submission=submission,
                            blue_verification=ver_resp.verification,
                            blue_reward=ver_resp.reward,
                            inference_telemetry=tel,
                        )
                        blue_records.append(rec)

                _write_jsonl(episodes_path, blue_records)
                all_records.extend(blue_records)
                leaderboard.append(_summarize_probe_metrics(model.model_id, "blue", blue_records))

            if "red" in target_roles:
                red_inputs: list[tuple[TargetFunctionSpec, str, VerificationResult | None]] = []
                for task in tasks:
                    bver = verified_blue_by_task.get(task.task_id)
                    if bver is not None and bver.disassembly:
                        red_inputs.append((task, bver.disassembly, bver))
                    elif task.orig_disassembly:
                        red_inputs.append((task, task.orig_disassembly, None))

                red_reqs = [
                    self._build_red_request(
                        task,
                        disasm,
                        model,
                        n=probe_cfg.samples_per_task,
                        request_id=f"probe-red-{idx}-{uuid.uuid4().hex[:6]}",
                    )
                    for idx, (task, disasm, _bver) in enumerate(red_inputs)
                ]
                red_resps = self.red_backend.generate_batch(red_reqs) if red_reqs else []
                red_records: list[EpisodeRecord] = []

                for (task, _disasm, bver), resp in zip(red_inputs, red_resps, strict=True):
                    tel = self._telemetry_from_response(resp)
                    for s_idx, completion in enumerate(resp.completions):
                        ep_id = f"probe-red-{task.task_id}-{s_idx}-{uuid.uuid4().hex[:6]}"
                        trace_from_code, c_code = strategy.extract_code(completion)
                        trace = (
                            resp.reasoning_traces[s_idx]
                            if s_idx < len(resp.reasoning_traces) and resp.reasoning_traces[s_idx]
                            else trace_from_code
                        )
                        obf_metrics = (
                            bver.candidate_metrics if bver is not None else task.orig_metrics
                        )
                        red_sub = DeobfuscationSubmission(
                            task_id=task.task_id,
                            episode_id=ep_id,
                            model_id=model.model_id,
                            c_code=c_code,
                            obfuscated_disassembly_sha256=(
                                obf_metrics.sha256 if obf_metrics else ""
                            ),
                            obfuscated_metrics=obf_metrics,
                            raw_response=completion,
                            reasoning_trace=trace,
                        )
                        red_ver_resp = self.verifier.verify_deobfuscation(
                            VerifyDeobfuscationRequest(
                                task=task,
                                submission=red_sub,
                                blue_verification=bver,
                                toolchain=self.config.verifier.toolchain,
                                sandbox_backend=self.config.verifier.sandbox_backend,
                                enable_sanitizers=self.config.verifier.enable_sanitizers,
                                timeout_sec=self.config.verifier.verify_timeout_sec,
                                plugin_params=dict(self.config.verifier.plugin_params),
                            )
                        )
                        rec = EpisodeRecord(
                            episode_id=ep_id,
                            mode="probe_red",
                            workflow="probe",
                            task_mode=task.task_mode,
                            step=0,
                            task=task,
                            red_model=model,
                            blue_verification=bver,
                            red_submission=red_sub,
                            red_verification=red_ver_resp.verification,
                            red_reward=red_ver_resp.red_reward,
                            inference_telemetry=tel,
                        )
                        red_records.append(rec)

                _write_jsonl(episodes_path, red_records)
                all_records.extend(red_records)
                leaderboard.append(_summarize_probe_metrics(model.model_id, "red", red_records))

        summary: dict[str, Any] = {
            "workflow": "probe",
            "profile_name": self.config.profile_name,
            "backend": self.config.backend,
            "gpu_tier": self.config.hardware.gpu_tier,
            "num_tasks": len(tasks),
            "total_episodes": len(all_records),
            "cumulative_cu_used": round(self.cumulative_cu_used, 5),
            "leaderboard": leaderboard,
            "episodes_jsonl": str(episodes_path),
        }
        summary_path = out_dir / "probe_summary.json"
        summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        return summary

    def run_agentic_re_probe(
        self,
        *,
        models: Sequence[ModelSpec] | None = None,
        num_tasks: int | None = None,
        pass_pipeline: PassPipelineSpec | None = None,
        max_concurrent_episodes: int | None = None,
        time_budget_sec: float | None = None,
        difficulty_tier: DifficultyTier | None = None,
        output_dir: str | Path | None = None,
    ) -> dict[str, Any]:
        """Async concurrent multi-turn offline RE probe (``agentic_re_probe``)."""
        probe_cfg = self.config.probe
        ag_cfg = self.config.agentic
        count = num_tasks if num_tasks is not None else probe_cfg.num_tasks
        out_dir = Path(output_dir if output_dir is not None else ag_cfg.output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        episodes_path = out_dir / "episodes.jsonl"

        candidate_models = (
            list(models)
            if models is not None
            else (
                list(probe_cfg.candidates)
                if probe_cfg.candidates
                else [self.config.effective_red_model]
            )
        )
        effective_pipeline = pass_pipeline or ag_cfg.default_pass_pipeline
        eff_concurrency = (
            max_concurrent_episodes
            if max_concurrent_episodes is not None
            else ag_cfg.max_concurrent_episodes
        )

        tasks = self._sample_tasks(
            count=count,
            project=probe_cfg.project,
            task_ids=probe_cfg.task_ids,
            seed_offset=0,
            fuzz_count=probe_cfg.fuzz_count,
        )

        leaderboard: list[dict[str, Any]] = []
        all_records: list[EpisodeRecord] = []
        runner = self._make_agent_runner(max_concurrent_episodes=eff_concurrency)

        for raw_model in candidate_models:
            model = resolve_model_for_hardware(raw_model, self.config.hardware)
            specs: list[AgentEpisodeSpec] = []
            for t_idx, task in enumerate(tasks):
                for s_idx in range(probe_cfg.samples_per_task):
                    ep_id = f"ag-probe-{task.task_id}-s{s_idx}-{uuid.uuid4().hex[:6]}"
                    specs.append(
                        AgentEpisodeSpec(
                            task=task,
                            red_model=model,
                            episode_id=ep_id,
                            pass_pipeline=effective_pipeline,
                            seed=(
                                self.config.generation.seed + t_idx * 100 + s_idx * 10
                                if self.config.generation.seed is not None
                                else None
                            ),
                            time_budget_sec=time_budget_sec,
                            difficulty_tier=difficulty_tier,
                        )
                    )

            ep_results = runner.run_episodes(specs)
            model_records: list[EpisodeRecord] = []
            for spec, ep in zip(specs, ep_results, strict=True):
                rec = EpisodeRecord(
                    episode_id=spec.episode_id,
                    mode="agentic_probe_red",
                    workflow="agentic_re_probe",
                    task_mode=spec.task.task_mode,
                    step=0,
                    task=spec.task,
                    red_model=model,
                    red_submission=ep["red_submission"],
                    red_verification=ep["red_verification"],
                    red_reward=ep["red_reward"],
                    tool_steps=ep["tool_steps"],
                    tool_cost=ep["tool_cost"],
                    tool_trace=ep["tool_trace"],
                    difficulty_tier=ep["difficulty_tier"],
                    time_budget_sec=ep["time_budget_sec"],
                    elapsed_sec=ep["elapsed_sec"],
                    remaining_sec=ep["remaining_sec"],
                    compaction_count=ep["compaction_count"],
                    compaction_events=ep["compaction_events"],
                    auto_submitted=ep["auto_submitted"],
                    inference_telemetry=ep["red_telemetry"],
                )
                model_records.append(rec)

            _write_jsonl(episodes_path, model_records)
            all_records.extend(model_records)
            leaderboard.append(_summarize_probe_metrics(model.model_id, "red", model_records))

        summary: dict[str, Any] = {
            "workflow": "agentic_re_probe",
            "profile_name": self.config.profile_name,
            "backend": self.config.backend,
            "gpu_tier": self.config.hardware.gpu_tier,
            "num_tasks": len(tasks),
            "max_concurrent_episodes": eff_concurrency,
            "total_episodes": len(all_records),
            "cumulative_cu_used": round(self.cumulative_cu_used, 5),
            "leaderboard": leaderboard,
            "episodes_jsonl": str(episodes_path),
        }
        summary_path = out_dir / "agentic_probe_summary.json"
        summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        return summary

    def run_self_play(
        self,
        *,
        num_steps: int | None = None,
        tasks_per_step: int | None = None,
        group_size: int | None = None,
        output_dir: str | Path | None = None,
    ) -> dict[str, Any]:
        """Run adversarial Blue <-> Red self-play with local verification & optional cloud GRPO."""
        sp_cfg = self.config.self_play
        steps = num_steps if num_steps is not None else sp_cfg.num_steps
        n_tasks = tasks_per_step if tasks_per_step is not None else sp_cfg.tasks_per_step
        g_size = group_size if group_size is not None else sp_cfg.group_size
        out_dir = Path(output_dir if output_dir is not None else sp_cfg.output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        episodes_path = out_dir / "episodes.jsonl"

        blue_model = resolve_model_for_hardware(self.config.blue_model, self.config.hardware)
        red_model = resolve_model_for_hardware(self.config.effective_red_model, self.config.hardware)
        blue_strategy = get_prompt_strategy(blue_model)
        red_strategy = get_prompt_strategy(red_model)

        step_summaries: list[dict[str, Any]] = []
        train_results: list[TrainStepResult] = []
        total_episodes = 0

        for step in range(steps):
            if (
                self.config.hardware.max_cu_budget > 0
                and self.cumulative_cu_used >= self.config.hardware.max_cu_budget
            ):
                logger.warning(
                    "Halting self-play at step %d: CU budget cap (%.2f) reached.",
                    step,
                    self.config.hardware.max_cu_budget,
                )
                break

            tasks = self._sample_tasks(
                count=n_tasks,
                project=sp_cfg.project,
                seed_offset=step * 1000,
                fuzz_count=sp_cfg.fuzz_count,
            )

            blue_reqs = [
                self._build_blue_request(
                    task,
                    blue_model,
                    n=g_size,
                    request_id=f"sp-s{step}-blue-{idx}-{uuid.uuid4().hex[:6]}",
                    seed=(
                        self.config.generation.seed + step * 100 + idx
                        if self.config.generation.seed is not None
                        else None
                    ),
                )
                for idx, task in enumerate(tasks)
            ]
            blue_resps = self.blue_backend.generate_batch(blue_reqs)

            blue_outcomes: list[dict[str, Any]] = []
            red_reqs: list[InferenceRequest] = []
            red_outcome_indices: list[int] = []

            for task, req, resp in zip(tasks, blue_reqs, blue_resps, strict=True):
                blue_tel = self._telemetry_from_response(resp)
                for g_idx, completion in enumerate(resp.completions):
                    ep_id = f"sp-s{step}-{task.task_id}-g{g_idx}-{uuid.uuid4().hex[:6]}"
                    trace_code, c_code = blue_strategy.extract_code(completion)
                    trace = (
                        resp.reasoning_traces[g_idx]
                        if g_idx < len(resp.reasoning_traces) and resp.reasoning_traces[g_idx]
                        else trace_code
                    )
                    blue_sub = ObfuscationSubmission(
                        task_id=task.task_id,
                        episode_id=ep_id,
                        model_id=blue_model.model_id,
                        c_code=c_code,
                        abi_header=task.abi_header,
                        raw_response=completion,
                        reasoning_trace=trace,
                        max_size_ratio=sp_cfg.max_size_ratio,
                        max_runtime_ratio=sp_cfg.max_runtime_ratio,
                        min_obf_expansion_ratio=sp_cfg.min_obf_expansion_ratio,
                    )
                    blue_ver_resp = self.verifier.verify_obfuscation(
                        VerifyObfuscationRequest(
                            task=task,
                            submission=blue_sub,
                            toolchain=self.config.verifier.toolchain,
                            sandbox_backend=self.config.verifier.sandbox_backend,
                            enable_sanitizers=self.config.verifier.enable_sanitizers,
                            timeout_sec=self.config.verifier.verify_timeout_sec,
                            plugin_params=dict(self.config.verifier.plugin_params),
                        )
                    )
                    outcome_idx = len(blue_outcomes)
                    outcome: dict[str, Any] = {
                        "episode_id": ep_id,
                        "task": task,
                        "group_id": f"step{step}_{task.task_id}",
                        "blue_messages": req.messages,
                        "blue_completion": completion,
                        "blue_submission": blue_sub,
                        "blue_verification": blue_ver_resp.verification,
                        "blue_reward": blue_ver_resp.reward,
                        "blue_telemetry": blue_tel,
                        "red_messages": None,
                        "red_completion": None,
                        "red_submission": None,
                        "red_verification": None,
                        "red_reward": None,
                        "red_telemetry": None,
                    }
                    blue_outcomes.append(outcome)

                    target_disasm: str | None = None
                    if blue_ver_resp.verification.passed and blue_ver_resp.verification.disassembly:
                        target_disasm = blue_ver_resp.verification.disassembly
                    elif sp_cfg.train_red_on_orig_if_blue_fails and task.orig_disassembly:
                        target_disasm = task.orig_disassembly

                    if target_disasm:
                        red_req = self._build_red_request(
                            task,
                            target_disasm,
                            red_model,
                            n=1,
                            request_id=f"sp-s{step}-red-{outcome_idx}-{uuid.uuid4().hex[:6]}",
                        )
                        red_reqs.append(red_req)
                        red_outcome_indices.append(outcome_idx)

            red_resps = self.red_backend.generate_batch(red_reqs) if red_reqs else []

            for outcome_idx, red_req, red_resp in zip(
                red_outcome_indices, red_reqs, red_resps, strict=True
            ):
                outcome = blue_outcomes[outcome_idx]
                task = outcome["task"]
                blue_ver: VerificationResult = outcome["blue_verification"]
                red_tel = self._telemetry_from_response(red_resp)
                completion = red_resp.completions[0] if red_resp.completions else ""
                trace_code, c_code = red_strategy.extract_code(completion)
                trace = (
                    red_resp.reasoning_traces[0]
                    if red_resp.reasoning_traces and red_resp.reasoning_traces[0]
                    else trace_code
                )
                obf_metrics = (
                    blue_ver.candidate_metrics if blue_ver.passed else task.orig_metrics
                )
                red_sub = DeobfuscationSubmission(
                    task_id=task.task_id,
                    episode_id=outcome["episode_id"],
                    model_id=red_model.model_id,
                    c_code=c_code,
                    obfuscated_disassembly_sha256=obf_metrics.sha256 if obf_metrics else "",
                    obfuscated_metrics=obf_metrics,
                    raw_response=completion,
                    reasoning_trace=trace,
                )
                red_ver_resp = self.verifier.verify_deobfuscation(
                    VerifyDeobfuscationRequest(
                        task=task,
                        submission=red_sub,
                        blue_verification=blue_ver if blue_ver.passed else None,
                        toolchain=self.config.verifier.toolchain,
                        sandbox_backend=self.config.verifier.sandbox_backend,
                        enable_sanitizers=self.config.verifier.enable_sanitizers,
                        timeout_sec=self.config.verifier.verify_timeout_sec,
                        plugin_params=dict(self.config.verifier.plugin_params),
                    )
                )
                outcome["red_messages"] = red_req.messages
                outcome["red_completion"] = completion
                outcome["red_submission"] = red_sub
                outcome["red_verification"] = red_ver_resp.verification
                outcome["red_reward"] = red_ver_resp.red_reward
                outcome["red_telemetry"] = red_tel
                if red_ver_resp.blue_reward is not None:
                    outcome["blue_reward"] = red_ver_resp.blue_reward

            step_records: list[EpisodeRecord] = []
            blue_samples: list[RolloutSample] = []
            red_samples: list[RolloutSample] = []

            for outcome in blue_outcomes:
                task = outcome["task"]
                blue_rew: RewardBreakdown = outcome["blue_reward"]
                red_rew: RewardBreakdown | None = outcome["red_reward"]
                rec = EpisodeRecord(
                    episode_id=outcome["episode_id"],
                    mode="self_play",
                    workflow="self_play",
                    task_mode=task.task_mode,
                    step=step,
                    task=task,
                    blue_model=blue_model,
                    red_model=red_model,
                    blue_submission=outcome["blue_submission"],
                    blue_verification=outcome["blue_verification"],
                    blue_reward=blue_rew,
                    red_submission=outcome["red_submission"],
                    red_verification=outcome["red_verification"],
                    red_reward=red_rew,
                    inference_telemetry={
                        "blue": outcome["blue_telemetry"],
                        "red": outcome["red_telemetry"],
                    },
                )
                step_records.append(rec)

                blue_samples.append(
                    RolloutSample(
                        sample_id=f"blue-{outcome['episode_id']}",
                        episode_id=outcome["episode_id"],
                        task_id=task.task_id,
                        role="blue",
                        group_id=outcome["group_id"],
                        messages=outcome["blue_messages"],
                        completion=outcome["blue_completion"],
                        reward=blue_rew.total_reward,
                        reward_breakdown=blue_rew,
                    )
                )
                if red_rew is not None and outcome["red_messages"] is not None:
                    red_samples.append(
                        RolloutSample(
                            sample_id=f"red-{outcome['episode_id']}",
                            episode_id=outcome["episode_id"],
                            task_id=task.task_id,
                            role="red",
                            group_id=outcome["group_id"],
                            messages=outcome["red_messages"],
                            completion=outcome["red_completion"] or "",
                            reward=red_rew.total_reward,
                            reward_breakdown=red_rew,
                        )
                    )

            _write_jsonl(episodes_path, step_records)
            total_episodes += len(step_records)

            step_train_metrics: dict[str, Any] = {}
            if self.config.grpo.enabled and self.trainer is not None:
                hof_snap = (step + 1) % self.config.grpo.hall_of_fame_every_steps == 0
                for role_name, samples, active_model in (
                    ("blue", blue_samples, blue_model),
                    ("red", red_samples, red_model),
                ):
                    if not samples:
                        continue
                    ckpt_dir = str(
                        Path(self.config.grpo.checkpoint_dir) / f"{role_name}_step_{step}"
                    )
                    batch = self._build_rollout_batch(
                        step=step,
                        role=role_name,  # type: ignore[arg-type]
                        model=active_model,
                        samples=samples,
                        ckpt_dir=ckpt_dir,
                        hof_snap=hof_snap,
                    )
                    t_res = self.trainer.train_step(batch)
                    train_results.append(t_res)
                    self.cumulative_cu_used = round(
                        self.cumulative_cu_used + t_res.estimated_cu_used, 6
                    )
                    if t_res.checkpoint_path and Path(t_res.checkpoint_path).is_dir():
                        active_model.lora_adapter_path = t_res.checkpoint_path
                    step_train_metrics[role_name] = t_res.model_dump(mode="json")

            blue_pass = sum(1 for r in step_records if r.blue_verification and r.blue_verification.passed)
            red_pass = sum(1 for r in step_records if r.red_verification and r.red_verification.passed)
            mean_blue_rew = (
                sum(r.blue_reward.total_reward for r in step_records if r.blue_reward)
                / max(len(step_records), 1)
            )
            red_rews = [r.red_reward.total_reward for r in step_records if r.red_reward]
            mean_red_rew = sum(red_rews) / len(red_rews) if red_rews else 0.0

            step_summaries.append(
                {
                    "step": step,
                    "episodes": len(step_records),
                    "blue_pass_rate": round(blue_pass / max(len(step_records), 1), 4),
                    "red_pass_rate": round(red_pass / max(len(red_rews), 1), 4) if red_rews else 0.0,
                    "mean_blue_reward": round(mean_blue_rew, 4),
                    "mean_red_reward": round(mean_red_rew, 4),
                    "train": step_train_metrics,
                }
            )

        summary: dict[str, Any] = {
            "workflow": "self_play",
            "profile_name": self.config.profile_name,
            "backend": self.config.backend,
            "gpu_tier": self.config.hardware.gpu_tier,
            "steps_completed": len(step_summaries),
            "total_episodes": total_episodes,
            "train_steps_completed": len(train_results),
            "cumulative_cu_used": round(self.cumulative_cu_used, 5),
            "steps": step_summaries,
            "episodes_jsonl": str(episodes_path),
        }
        summary_path = out_dir / "self_play_summary.json"
        summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        return summary

    def run_agentic_self_play(
        self,
        *,
        num_steps: int | None = None,
        tasks_per_step: int | None = None,
        group_size: int | None = None,
        blue_mode: str | None = None,
        max_concurrent_episodes: int | None = None,
        time_budget_sec: float | None = None,
        output_dir: str | Path | None = None,
    ) -> dict[str, Any]:
        """Run Blue Level-2 LLVM Pass Pipeline <-> Async Multi-Instance Red self-play."""
        sp_cfg = self.config.self_play
        ag_cfg = self.config.agentic
        steps = num_steps if num_steps is not None else sp_cfg.num_steps
        n_tasks = tasks_per_step if tasks_per_step is not None else sp_cfg.tasks_per_step
        g_size = group_size if group_size is not None else sp_cfg.group_size
        resolved_blue_mode = blue_mode or ag_cfg.blue_mode
        eff_concurrency = (
            max_concurrent_episodes
            if max_concurrent_episodes is not None
            else ag_cfg.max_concurrent_episodes
        )
        out_dir = Path(output_dir if output_dir is not None else ag_cfg.output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        episodes_path = out_dir / "episodes.jsonl"

        blue_model = resolve_model_for_hardware(self.config.blue_model, self.config.hardware)
        red_model = resolve_model_for_hardware(self.config.effective_red_model, self.config.hardware)
        blue_strategy = get_prompt_strategy(blue_model)
        runner = self._make_agent_runner(max_concurrent_episodes=eff_concurrency)

        step_summaries: list[dict[str, Any]] = []
        train_results: list[TrainStepResult] = []
        total_episodes = 0

        for step in range(steps):
            if (
                self.config.hardware.max_cu_budget > 0
                and self.cumulative_cu_used >= self.config.hardware.max_cu_budget
            ):
                logger.warning(
                    "Halting agentic_self_play at step %d: CU budget cap (%.2f) reached.",
                    step,
                    self.config.hardware.max_cu_budget,
                )
                break

            tasks = self._sample_tasks(
                count=n_tasks,
                project=sp_cfg.project,
                seed_offset=step * 1000,
                fuzz_count=sp_cfg.fuzz_count,
            )

            # 1. Blue batch inference (Level-2 PassPipelineSpec or Level-1 C)
            req_blue_mode = (
                "pass_pipeline" if resolved_blue_mode in {"pass_pipeline", "hybrid"} else "c_source"
            )
            blue_reqs = [
                self._build_blue_request(
                    task,
                    blue_model,
                    n=g_size,
                    request_id=f"agsp-s{step}-blue-{idx}-{uuid.uuid4().hex[:6]}",
                    seed=(
                        self.config.generation.seed + step * 100 + idx
                        if self.config.generation.seed is not None
                        else None
                    ),
                    blue_mode=req_blue_mode,
                )
                for idx, task in enumerate(tasks)
            ]
            blue_resps = self.blue_backend.generate_batch(blue_reqs)

            step_outcomes: list[dict[str, Any]] = []
            red_specs: list[AgentEpisodeSpec] = []
            red_outcome_indices: list[int] = []

            for t_idx, (task, req, resp) in enumerate(zip(tasks, blue_reqs, blue_resps, strict=True)):
                blue_tel = self._telemetry_from_response(resp)
                for g_idx, completion in enumerate(resp.completions):
                    ep_id = f"agsp-s{step}-{task.task_id}-g{g_idx}-{uuid.uuid4().hex[:6]}"
                    pipeline: PassPipelineSpec | None = None
                    c_code = ""
                    trace_code: str | None = None

                    if req_blue_mode == "pass_pipeline":
                        pipeline = blue_strategy.parse_pass_pipeline(completion)
                        if pipeline is None and resolved_blue_mode == "hybrid":
                            trace_code, c_code = blue_strategy.extract_code(completion)
                    else:
                        trace_code, c_code = blue_strategy.extract_code(completion)

                    trace = (
                        resp.reasoning_traces[g_idx]
                        if g_idx < len(resp.reasoning_traces) and resp.reasoning_traces[g_idx]
                        else trace_code
                    )
                    effective_toolchain = (
                        (
                            pipeline.toolchain
                            if pipeline and pipeline.toolchain
                            else "x86_64_clang18_obfpass"
                        )
                        if pipeline is not None
                        else (self.config.verifier.toolchain or "x86_64_clang")
                    )

                    blue_sub = ObfuscationSubmission(
                        task_id=task.task_id,
                        episode_id=ep_id,
                        model_id=blue_model.model_id,
                        c_code=c_code,
                        pass_pipeline=pipeline,
                        abi_header=task.abi_header,
                        toolchain=effective_toolchain,
                        raw_response=completion,
                        reasoning_trace=trace,
                        max_size_ratio=sp_cfg.max_size_ratio,
                        max_runtime_ratio=sp_cfg.max_runtime_ratio,
                        min_obf_expansion_ratio=sp_cfg.min_obf_expansion_ratio,
                    )
                    blue_ver_resp = self.verifier.verify_obfuscation(
                        VerifyObfuscationRequest(
                            task=task,
                            submission=blue_sub,
                            toolchain=effective_toolchain,
                            sandbox_backend=self.config.verifier.sandbox_backend,
                            enable_sanitizers=self.config.verifier.enable_sanitizers,
                            timeout_sec=self.config.verifier.verify_timeout_sec,
                            plugin_params=dict(self.config.verifier.plugin_params),
                        )
                    )
                    blue_ver = blue_ver_resp.verification
                    blue_rew = blue_ver_resp.reward

                    outcome_idx = len(step_outcomes)
                    step_outcomes.append(
                        {
                            "episode_id": ep_id,
                            "task": task,
                            "group_id": f"step{step}_{task.task_id}",
                            "blue_messages": req.messages,
                            "blue_completion": completion,
                            "blue_submission": blue_sub,
                            "blue_verification": blue_ver,
                            "blue_reward": blue_rew,
                            "blue_telemetry": blue_tel,
                            "red_ep": None,
                        }
                    )

                    run_red = blue_ver.passed or sp_cfg.train_red_on_orig_if_blue_fails
                    if run_red:
                        red_specs.append(
                            AgentEpisodeSpec(
                                task=task,
                                red_model=red_model,
                                episode_id=ep_id,
                                blue_submission=blue_sub if blue_ver.passed else None,
                                blue_verification=blue_ver if blue_ver.passed else None,
                                pass_pipeline=(
                                    pipeline if blue_ver.passed else ag_cfg.default_pass_pipeline
                                ),
                                seed=(
                                    self.config.generation.seed
                                    + step * 1000
                                    + t_idx * 100
                                    + g_idx * 10
                                    if self.config.generation.seed is not None
                                    else None
                                ),
                                time_budget_sec=time_budget_sec,
                            )
                        )
                        red_outcome_indices.append(outcome_idx)

            # 2. Execute ALL Red multi-turn agent episodes concurrently (zero lockstep stalls!)
            red_results = runner.run_episodes(red_specs) if red_specs else []
            for outcome_idx, ep in zip(red_outcome_indices, red_results, strict=True):
                step_outcomes[outcome_idx]["red_ep"] = ep

            # 3. Assemble step records & RL rollout batches
            step_records: list[EpisodeRecord] = []
            blue_samples: list[RolloutSample] = []
            red_samples: list[RolloutSample] = []

            for outcome in step_outcomes:
                ep_id = outcome["episode_id"]
                task = outcome["task"]
                blue_sub = outcome["blue_submission"]
                blue_ver = outcome["blue_verification"]
                blue_rew = outcome["blue_reward"]
                blue_tel = outcome["blue_telemetry"]
                ep = outcome["red_ep"]

                red_sub: DeobfuscationSubmission | None = None
                red_ver: VerificationResult | None = None
                red_rew: RewardBreakdown | None = None
                red_tel: dict[str, Any] | None = None
                tool_steps = 0
                tool_cost = 0.0
                tool_trace: list[dict[str, Any]] = []
                difficulty_tier_out: DifficultyTier | None = None
                time_budget_out: float | None = None
                elapsed_out = 0.0
                remaining_out: float | None = None
                compaction_count_out = 0
                compaction_events_out: list[dict[str, Any]] = []
                auto_submitted_out = False

                if ep is not None:
                    red_sub = ep["red_submission"]
                    red_ver = ep["red_verification"]
                    red_rew = ep["red_reward"]
                    red_tel = ep["red_telemetry"]
                    tool_steps = ep["tool_steps"]
                    tool_cost = ep["tool_cost"]
                    tool_trace = ep["tool_trace"]
                    difficulty_tier_out = ep["difficulty_tier"]
                    time_budget_out = ep["time_budget_sec"]
                    elapsed_out = ep["elapsed_sec"]
                    remaining_out = ep["remaining_sec"]
                    compaction_count_out = ep["compaction_count"]
                    compaction_events_out = ep["compaction_events"]
                    auto_submitted_out = ep["auto_submitted"]
                    if ep["blue_reward"] is not None:
                        blue_rew = ep["blue_reward"]

                    if red_rew is not None:
                        red_samples.append(
                            RolloutSample(
                                sample_id=f"red-{ep_id}",
                                episode_id=ep_id,
                                task_id=task.task_id,
                                role="red",
                                group_id=outcome["group_id"],
                                messages=ep["red_messages"],
                                completion=ep["red_completion"],
                                turns=ep["red_turns"],
                                assistant_token_mask=ep["assistant_token_mask"],
                                tool_steps=tool_steps,
                                tool_cost=tool_cost,
                                difficulty_tier=difficulty_tier_out,
                                time_budget_sec=time_budget_out,
                                elapsed_sec=elapsed_out,
                                compaction_count=compaction_count_out,
                                reward=red_rew.total_reward,
                                reward_breakdown=red_rew,
                                metadata={
                                    "compaction_events": compaction_events_out,
                                    "trajectory_segments": ep["trajectory_segments"],
                                    "auto_submitted": auto_submitted_out,
                                },
                            )
                        )

                rec = EpisodeRecord(
                    episode_id=ep_id,
                    mode="agentic_self_play",
                    workflow="agentic_self_play",
                    task_mode=task.task_mode,
                    step=step,
                    task=task,
                    blue_model=blue_model,
                    red_model=red_model,
                    blue_submission=blue_sub,
                    blue_verification=blue_ver,
                    blue_reward=blue_rew,
                    red_submission=red_sub,
                    red_verification=red_ver,
                    red_reward=red_rew,
                    tool_steps=tool_steps,
                    tool_cost=tool_cost,
                    tool_trace=tool_trace,
                    difficulty_tier=difficulty_tier_out,
                    time_budget_sec=time_budget_out,
                    elapsed_sec=elapsed_out,
                    remaining_sec=remaining_out,
                    compaction_count=compaction_count_out,
                    compaction_events=compaction_events_out,
                    auto_submitted=auto_submitted_out,
                    inference_telemetry={"blue": blue_tel, "red": red_tel},
                )
                step_records.append(rec)

                blue_samples.append(
                    RolloutSample(
                        sample_id=f"blue-{ep_id}",
                        episode_id=ep_id,
                        task_id=task.task_id,
                        role="blue",
                        group_id=outcome["group_id"],
                        messages=outcome["blue_messages"],
                        completion=outcome["blue_completion"],
                        reward=blue_rew.total_reward,
                        reward_breakdown=blue_rew,
                    )
                )

            _write_jsonl(episodes_path, step_records)
            total_episodes += len(step_records)

            step_train_metrics: dict[str, Any] = {}
            if self.config.grpo.enabled and self.trainer is not None:
                hof_snap = (step + 1) % self.config.grpo.hall_of_fame_every_steps == 0
                for role_name, samples, active_model in (
                    ("blue", blue_samples, blue_model),
                    ("red", red_samples, red_model),
                ):
                    if not samples:
                        continue
                    ckpt_dir = str(
                        Path(self.config.grpo.checkpoint_dir) / f"{role_name}_step_{step}"
                    )
                    batch = self._build_rollout_batch(
                        step=step,
                        role=role_name,  # type: ignore[arg-type]
                        model=active_model,
                        samples=samples,
                        ckpt_dir=ckpt_dir,
                        hof_snap=hof_snap,
                    )
                    t_res = self.trainer.train_step(batch)
                    train_results.append(t_res)
                    with self._telemetry_lock:
                        self.cumulative_cu_used = round(
                            self.cumulative_cu_used + t_res.estimated_cu_used, 6
                        )
                    if t_res.checkpoint_path and Path(t_res.checkpoint_path).is_dir():
                        active_model.lora_adapter_path = t_res.checkpoint_path
                    step_train_metrics[role_name] = t_res.model_dump(mode="json")

            blue_pass = sum(
                1 for r in step_records if r.blue_verification and r.blue_verification.passed
            )
            red_pass = sum(
                1 for r in step_records if r.red_verification and r.red_verification.passed
            )
            mean_blue_rew = (
                sum(r.blue_reward.total_reward for r in step_records if r.blue_reward)
                / max(len(step_records), 1)
            )
            red_rews = [r.red_reward.total_reward for r in step_records if r.red_reward]
            mean_red_rew = sum(red_rews) / len(red_rews) if red_rews else 0.0
            mean_tool_steps = sum(r.tool_steps for r in step_records) / max(len(step_records), 1)
            mean_elapsed_sec = sum(r.elapsed_sec for r in step_records) / max(len(step_records), 1)
            mean_compactions = sum(r.compaction_count for r in step_records) / max(
                len(step_records), 1
            )
            auto_sub_rate = sum(1 for r in step_records if r.auto_submitted) / max(
                len(step_records), 1
            )

            step_summaries.append(
                {
                    "step": step,
                    "episodes": len(step_records),
                    "blue_pass_rate": round(blue_pass / max(len(step_records), 1), 4),
                    "red_pass_rate": round(red_pass / max(len(red_rews), 1), 4)
                    if red_rews
                    else 0.0,
                    "mean_blue_reward": round(mean_blue_rew, 4),
                    "mean_red_reward": round(mean_red_rew, 4),
                    "mean_tool_steps": round(mean_tool_steps, 3),
                    "mean_elapsed_sec": round(mean_elapsed_sec, 3),
                    "mean_compactions": round(mean_compactions, 3),
                    "auto_submit_rate": round(auto_sub_rate, 4),
                    "train": step_train_metrics,
                }
            )

        summary: dict[str, Any] = {
            "workflow": "agentic_self_play",
            "profile_name": self.config.profile_name,
            "backend": self.config.backend,
            "gpu_tier": self.config.hardware.gpu_tier,
            "blue_mode": resolved_blue_mode,
            "max_concurrent_episodes": eff_concurrency,
            "steps_completed": len(step_summaries),
            "total_episodes": total_episodes,
            "train_steps_completed": len(train_results),
            "cumulative_cu_used": round(self.cumulative_cu_used, 5),
            "steps": step_summaries,
            "episodes_jsonl": str(episodes_path),
        }
        summary_path = out_dir / "agentic_self_play_summary.json"
        summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        return summary


@WORKFLOW_REGISTRY.register("probe", overwrite=True)
def _workflow_probe(orchestrator: EpisodeOrchestrator, **kwargs: Any) -> dict[str, Any]:
    return orchestrator.run_probe(**kwargs)


@WORKFLOW_REGISTRY.register("self_play", overwrite=True)
def _workflow_self_play(orchestrator: EpisodeOrchestrator, **kwargs: Any) -> dict[str, Any]:
    return orchestrator.run_self_play(**kwargs)


@WORKFLOW_REGISTRY.register("agentic_re_probe", overwrite=True)
def _workflow_agentic_re_probe(orchestrator: EpisodeOrchestrator, **kwargs: Any) -> dict[str, Any]:
    return orchestrator.run_agentic_re_probe(**kwargs)


@WORKFLOW_REGISTRY.register("agentic_self_play", overwrite=True)
def _workflow_agentic_self_play(orchestrator: EpisodeOrchestrator, **kwargs: Any) -> dict[str, Any]:
    return orchestrator.run_agentic_self_play(**kwargs)


def _parse_set_overrides(pairs: Sequence[str]) -> dict[str, Any]:
    overrides: dict[str, Any] = {}
    for item in pairs:
        if "=" not in item:
            raise ValueError(f"Invalid --set override {item!r}; expected key=value.")
        k, v = item.split("=", 1)
        overrides[k.strip()] = parse_override_value(v.strip())
    return overrides


def build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="obf-re-rl",
        description="Decoupled cloud inference + local Docker verifier RL orchestrator.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    def _add_common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--config", required=True, help="Path to YAML profile (e.g. configs/default_l4.yaml).")
        p.add_argument("--backend", default=None, help="Override inference backend (colab|openai_compat|mock).")
        p.add_argument("--verifier-url", default=None, help="Override local Docker verifier URL.")
        p.add_argument("--output-dir", default=None, help="Override output artifacts directory.")
        p.add_argument(
            "--set",
            dest="set_overrides",
            action="append",
            default=[],
            help="Dotted config override key=value (repeatable).",
        )
        p.add_argument(
            "--mock-strategy",
            default="smart_c",
            choices=[
                "smart_c",
                "passthrough",
                "cheat_asm",
                "syntax_error",
                "agentic",
                "agentic_compact",
                "agentic_draft_timeout",
            ],
            help="Strategy when --backend mock is used.",
        )

    p_probe = sub.add_parser("probe", help="Benchmark candidate models with local Docker verification.")
    _add_common(p_probe)
    p_probe.add_argument(
        "--model",
        action="append",
        default=[],
        help="Candidate HF model ID or preset alias (repeatable; overrides YAML probe.candidates).",
    )
    p_probe.add_argument(
        "--role",
        choices=["blue", "red", "both"],
        default=None,
        help="Which role(s) to probe.",
    )
    p_probe.add_argument("--num-tasks", type=int, default=None, help="Number of corpus tasks to probe.")

    p_ag_probe = sub.add_parser(
        "agentic-probe",
        help="Async multi-instance offline RE workstation probe (agentic_re_probe).",
    )
    _add_common(p_ag_probe)
    p_ag_probe.add_argument("--model", action="append", default=[], help="Candidate HF model ID or alias.")
    p_ag_probe.add_argument("--num-tasks", type=int, default=None, help="Number of corpus tasks to probe.")
    p_ag_probe.add_argument(
        "--max-concurrent",
        type=int,
        default=None,
        help="Override agentic.max_concurrent_episodes.",
    )
    p_ag_probe.add_argument(
        "--time-budget-sec",
        type=float,
        default=None,
        help="Override per-episode wall-clock time budget in seconds.",
    )

    p_sp = sub.add_parser("self-play", help="Run Blue<->Red self-play + optional cloud GRPO/GSPO.")
    _add_common(p_sp)
    p_sp.add_argument("--blue-model", default=None, help="Override Blue HF model ID or preset alias.")
    p_sp.add_argument("--red-model", default=None, help="Override Red HF model ID or preset alias.")
    p_sp.add_argument("--steps", type=int, default=None, help="Number of self-play RL steps.")
    p_sp.add_argument("--tasks-per-step", type=int, default=None, help="Tasks sampled per step.")
    p_sp.add_argument("--group-size", type=int, default=None, help="GRPO/GSPO rollouts per task.")
    p_sp.add_argument(
        "--train",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable/disable decoupled cloud GRPO/GSPO updates.",
    )

    p_ag_sp = sub.add_parser(
        "agentic-self-play",
        help="Run Blue Level-2 LLVM passes <-> Async Multi-Instance Red self-play.",
    )
    _add_common(p_ag_sp)
    p_ag_sp.add_argument("--blue-model", default=None, help="Override Blue HF model ID or preset alias.")
    p_ag_sp.add_argument("--red-model", default=None, help="Override Red HF model ID or preset alias.")
    p_ag_sp.add_argument("--blue-mode", choices=["c_source", "pass_pipeline", "hybrid"], default=None)
    p_ag_sp.add_argument("--steps", type=int, default=None, help="Number of self-play RL steps.")
    p_ag_sp.add_argument("--tasks-per-step", type=int, default=None, help="Tasks sampled per step.")
    p_ag_sp.add_argument("--group-size", type=int, default=None, help="GRPO/GSPO rollouts per task.")
    p_ag_sp.add_argument(
        "--max-concurrent",
        type=int,
        default=None,
        help="Override agentic.max_concurrent_episodes.",
    )
    p_ag_sp.add_argument(
        "--time-budget-sec",
        type=float,
        default=None,
        help="Override per-episode wall-clock time budget in seconds.",
    )
    p_ag_sp.add_argument(
        "--train",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable/disable decoupled cloud GRPO/GSPO updates.",
    )

    p_check = sub.add_parser("check-config", help="Validate YAML config & hardware guardrails (0 CU).")
    _add_common(p_check)
    p_check.add_argument(
        "--check-colab-usage",
        action="store_true",
        default=False,
        help="Also query `colab usage` (0 CU read-only check).",
    )

    sub.add_parser("list-plugins", help="List all registered framework plugins.")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_cli_parser()
    args = parser.parse_args(argv)

    if args.command == "list-plugins":
        print(json.dumps(describe_registries(), indent=2))
        return 0

    overrides = _parse_set_overrides(args.set_overrides)
    if args.backend:
        overrides["backend"] = args.backend
    if args.verifier_url:
        overrides["verifier.base_url"] = args.verifier_url
    if args.command in {"self-play", "agentic-self-play"} and args.train is not None:
        overrides["grpo.enabled"] = bool(args.train)

    config = load_config(args.config, overrides=overrides)

    if args.command in {"self-play", "agentic-self-play"}:
        if args.blue_model:
            config.blue_model = resolve_model_spec(args.blue_model)
        if args.red_model:
            config.red_model = resolve_model_spec(args.red_model)

    if args.command == "check-config":
        resolved_blue = resolve_model_for_hardware(config.blue_model, config.hardware)
        resolved_red = resolve_model_for_hardware(config.effective_red_model, config.hardware)
        report: dict[str, Any] = {
            "status": "ok",
            "profile_name": config.profile_name,
            "backend": config.backend,
            "hardware": config.hardware.model_dump(mode="json"),
            "blue_model": resolved_blue.model_dump(mode="json"),
            "red_model": resolved_red.model_dump(mode="json"),
            "agentic": config.agentic.model_dump(mode="json"),
            "grpo_enabled": config.grpo.enabled,
            "registered_plugins": describe_registries(),
        }
        if args.check_colab_usage and config.backend == "colab":
            backend = build_inference_backend_from_config(config)
            report["colab_health"] = backend.health_check()
        print(json.dumps(report, indent=2))
        return 0

    backend_kwargs: dict[str, Any] = {}
    if config.backend == "mock":
        backend_kwargs["strategy"] = args.mock_strategy
        if config.grpo.enabled and config.grpo.trainer_backend == "colab_grpo":
            config.grpo.trainer_backend = "mock"

    backend = build_inference_backend_from_config(config, **backend_kwargs)
    trainer = build_trainer_backend_from_config(config)
    verifier = VerifierClient(
        base_url=config.verifier.base_url,
        timeout_sec=config.verifier.timeout_sec,
        uds_path=config.verifier.uds_path,
        token=config.verifier.token,
        token_env=config.verifier.token_env,
    )

    try:
        with backend, trainer, verifier:
            orch = EpisodeOrchestrator(
                config,
                verifier=verifier,
                blue_backend=backend,
                trainer=trainer,
            )
            if args.command == "probe":
                models = [resolve_model_spec(m) for m in args.model] if args.model else None
                roles: list[Role] | None = None
                if args.role == "blue":
                    roles = ["blue"]
                elif args.role == "red":
                    roles = ["red"]
                elif args.role == "both":
                    roles = ["blue", "red"]
                summary = orch.run_probe(
                    models=models,
                    roles=roles,
                    num_tasks=args.num_tasks,
                    output_dir=args.output_dir,
                )
            elif args.command == "agentic-probe":
                models = [resolve_model_spec(m) for m in args.model] if args.model else None
                summary = orch.run_agentic_re_probe(
                    models=models,
                    num_tasks=args.num_tasks,
                    max_concurrent_episodes=args.max_concurrent,
                    time_budget_sec=args.time_budget_sec,
                    output_dir=args.output_dir,
                )
            elif args.command == "agentic-self-play":
                summary = orch.run_agentic_self_play(
                    num_steps=args.steps,
                    tasks_per_step=args.tasks_per_step,
                    group_size=args.group_size,
                    blue_mode=args.blue_mode,
                    max_concurrent_episodes=args.max_concurrent,
                    time_budget_sec=args.time_budget_sec,
                    output_dir=args.output_dir,
                )
            else:
                summary = orch.run_self_play(
                    num_steps=args.steps,
                    tasks_per_step=args.tasks_per_step,
                    group_size=args.group_size,
                    output_dir=args.output_dir,
                )
            print(json.dumps(summary, indent=2))
            return 0
    except Exception as exc:
        print(f"[obf-re-rl] ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
