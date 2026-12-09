"""Tier 1 Opaque-Box Feature Coverage Contract Tests (``F01``–``F14``).

Covers isolated happy-path opaque-box contracts for ALL 14 project features
mapped in ``TEST_INFRA.md`` (at least 6 genuine, non-trivial tests per feature;
hard minimum 70, zero count-padding parametrization, zero ``pytest.skip`` /
``pytest.xfail``, zero ``@pytest.mark.asyncio``, 0.00 CU).

Top-level imports reference ONLY baseline ``b3147b3`` modules; all new M1–M3
modules/symbols are imported inside test bodies via ``require_module`` /
``require_attr`` so ``pytest --collect-only`` always exits ``0``.
"""

from __future__ import annotations

import asyncio
import base64
import gzip
import hashlib
import inspect
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import ModuleType
from typing import Any, get_args

import httpx
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from pydantic import ValidationError
from tests.e2e import conftest as e2e_conftest
from tests.e2e import run_e2e as run_e2e_mod
from tests.e2e.helpers import (
    ANTICHEAT_EXPLOITS,
    CI_WORKFLOW_PATH,
    CONFIGS_DIR,
    DOCS_DIR,
    EVIDENCE_DIR,
    FORBIDDEN_EVIDENCE_PATTERNS,
    ONE_BLOCK_ABI_H,
    ONE_BLOCK_C,
    ONE_BLOCK_DRIVER_C,
    PACKAGE_DIR,
    RECURSIVE_ABI_H,
    RECURSIVE_DRIVER_C,
    RECURSIVE_RAW_FN_C,
    REPO_ROOT,
    TABLE_HEAVY_ABI_H,
    TABLE_HEAVY_C,
    MockChatTokenizer,
    ToyCausalLM,
    ToyMoECausalLM,
    ToyPeftWrapper,
    ToyQwen3_5MoeLM,
    ToyQwen3MoeLM,
    compile_and_run_tsan,
    make_mock_colab_cli_runner,
    require_attr,
    require_module,
    resolve_arch_mod_name,
    run_docker_airgapped,
    scan_paths_for_leaks,
    verify_r2_cfg_blinding,
)

from obf_re_rl import corpus, protocol
from obf_re_rl.cloud.arch_mods import (
    apply_arch_mods,
    load_arch_mod_manifest,
    save_arch_mod_manifest,
)
from obf_re_rl.cloud.base import ColabCLIError, ComputeUnitBudgetError
from obf_re_rl.cloud.colab_backend import (
    ColabBudgetGuard,
    ColabCLI,
    ColabGRPOTrainer,
    ColabInferenceBackend,
    ColabSession,
    ConcurrentWorkerSpec,
    GlobalCUBudgetGuard,
    extract_framed_jsonl,
    isolated_worker_config_path,
    parse_colab_usage,
    resolve_colab_gpu_flag,
    resolve_safe_dtype,
    run_concurrent_probe_sweep,
)
from obf_re_rl.cloud.mock_backend import MockInferenceBackend, MockRLTrainer
from obf_re_rl.cloud.openai_compat import OpenAICompatBackend
from obf_re_rl.cloud.remote_worker import PROBE_MODEL_SCRIPT, SERVE_VLLM_SCRIPT
from obf_re_rl.cloud.remote_worker import grpo_step as grpo_step_mod
from obf_re_rl.cloud.remote_worker.probe_model import (
    MicroBatchCoalescer,
    run_proxy_vllm_batch,
    sanitize_vllm_kwargs,
)
from obf_re_rl.cloud.remote_worker.serve_vllm import (
    HYBRID_MAMBA_MAX_NUM_SEQS,
    plan_single_gpu_instances,
    recommend_context_and_concurrency,
)
from obf_re_rl.corpus import fetch_corpus, perturb, slicer
from obf_re_rl.orchestrator import config as config_mod
from obf_re_rl.orchestrator.agent_harness import BestDraftTracker
from obf_re_rl.orchestrator.config import (
    ColabBackendConfig,
    OrchestratorConfig,
    SelfPlayConfig,
    build_inference_backend_from_config,
    build_trainer_backend_from_config,
    load_config,
)
from obf_re_rl.orchestrator.loop import (
    EpisodeOrchestrator,
    VerifierClient,
    _summarize_probe_metrics,
)
from obf_re_rl.orchestrator.prompts import (
    COMPACT_CONTEXT_TOOL_NAME,
    get_prompt_strategy,
    parse_pass_pipeline,
    parse_tool_call,
)
from obf_re_rl.protocol import (
    VERIFIER_ENDPOINTS,
    ArchModSpec,
    DeobfuscationSubmission,
    EpisodeRecord,
    HardwareProfile,
    HealthResponse,
    InferenceRequest,
    InferenceResponse,
    ListTasksResponse,
    ModelSpec,
    ObfPassStep,
    ObfuscationSubmission,
    PassPipelineSpec,
    PerturbationSpec,
    RedToolCallResponse,
    RewardBreakdown,
    RolloutBatch,
    RolloutSample,
    SampleTaskRequest,
    SampleTaskResponse,
    ScoreEpisodeResponse,
    StartRedSessionResponse,
    StaticMetrics,
    TargetFunctionSpec,
    TaskSummary,
    VerificationResult,
    VerifyDeobfuscationRequest,
    VerifyDeobfuscationResponse,
    VerifyObfuscationRequest,
    VerifyObfuscationResponse,
    estimate_task_time_budget,
)
from obf_re_rl.registry import (
    ANTICHEAT_REGISTRY,
    INFERENCE_BACKEND_REGISTRY,
    OBF_PASS_REGISTRY,
    PROMPT_STRATEGY_REGISTRY,
    RED_TOOL_REGISTRY,
    TRAINER_BACKEND_REGISTRY,
    WORKFLOW_REGISTRY,
)
from obf_re_rl.verifier import llvm_passes, red_tools, scoring
from obf_re_rl.verifier.compiler import BASE_FLAGS, LINK_FLAGS, find_tool, get_toolchain, run_tool
from obf_re_rl.verifier.sandbox import build_runner, get_sandbox
from obf_re_rl.verifier.scoring import (
    FAIL_REWARD,
    Verifier,
    blue_solo_reward,
    couple_episode,
    red_solo_reward,
)

pytestmark = [pytest.mark.e2e, pytest.mark.tier1]


# ---------------------------------------------------------------------------
# Local Helper Utilities (Private to Tier 1)
# ---------------------------------------------------------------------------


def _make_synthetic_task(task_id: str = "e2e_one_block") -> TargetFunctionSpec:
    return TargetFunctionSpec(
        task_id=task_id,
        project="synthetic_e2e",
        license="Apache-2.0",
        source_file="one_block.c",
        source_commit="0" * 40,
        function_name="one_block_mix",
        exported_symbol="target_fn",
        abi_header=ONE_BLOCK_ABI_H,
        harness_kind="bytes",
        driver_c_code=ONE_BLOCK_DRIVER_C,
        original_c_code=ONE_BLOCK_C,
        perturbed_c_code=ONE_BLOCK_C,
        test_vectors=[
            protocol.TestVector(
                name="zero",
                kind="edge",
                inputs={"hex": "0000000000000000"},
                expected_output=None,
            ),
            protocol.TestVector(
                name="seq",
                kind="unit",
                inputs={"hex": "0102030405060708"},
                expected_output=None,
            ),
        ],
        fuzz_count=8,
        fuzz_seed=42,
        orig_metrics=StaticMetrics(
            text_bytes=48,
            instruction_count=14,
            basic_block_count=1,
            source_lines=9,
            source_tokens=40,
            cyclomatic_complexity=1,
            sha256="a" * 64,
        ),
        orig_disassembly="0000000000001000 <target_fn>:\n  1000: ret\n",
    )


def _make_mock_verifier_transport() -> httpx.MockTransport:
    """Thread-safe in-memory mock transport implementing all 9 VERIFIER_ENDPOINTS."""
    lock = threading.Lock()
    task = _make_synthetic_task()
    orig_m = StaticMetrics(
        text_bytes=48,
        instruction_count=14,
        basic_block_count=1,
        source_lines=9,
        source_tokens=40,
        cyclomatic_complexity=1,
        sha256="a" * 64,
    )
    obf_m = StaticMetrics(
        text_bytes=240,
        instruction_count=72,
        basic_block_count=12,
        source_lines=20,
        source_tokens=90,
        cyclomatic_complexity=10,
        sha256="b" * 64,
    )
    red_m = StaticMetrics(
        text_bytes=52,
        instruction_count=15,
        basic_block_count=1,
        source_lines=9,
        source_tokens=40,
        cyclomatic_complexity=1,
        sha256="c" * 64,
    )
    sessions: dict[str, int] = {}

    def _handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        body = json.loads(request.content.decode("utf-8")) if request.content else {}

        if path == VERIFIER_ENDPOINTS["health"]:
            resp = HealthResponse(
                status="ok",
                version="0.1.0",
                offline_mode=True,
                sandbox_mode="seccomp_rlimit",
                corpus_projects=["synthetic_e2e"],
                tasks_available=1,
            )
            return httpx.Response(200, json=resp.model_dump(mode="json"))

        if path == VERIFIER_ENDPOINTS["list_tasks"]:
            resp = ListTasksResponse(
                tasks=[
                    TaskSummary(
                        task_id=task.task_id,
                        project=task.project,
                        license=task.license,
                        source_file=task.source_file,
                        function_name=task.function_name,
                        harness_kind=task.harness_kind,
                        source_lines=9,
                    )
                ],
                total=1,
            )
            return httpx.Response(200, json=resp.model_dump(mode="json"))

        if path == VERIFIER_ENDPOINTS["sample_task"]:
            return httpx.Response(200, json=SampleTaskResponse(task=task).model_dump(mode="json"))

        if path == VERIFIER_ENDPOINTS["verify_obfuscation"]:
            ver = VerificationResult(
                task_id=task.task_id,
                stage="obfuscation",
                passed=True,
                compiled=True,
                functional_equivalence=True,
                sanitizer_passed=True,
                tests_passed=10,
                tests_total=10,
                orig_metrics=orig_m,
                candidate_metrics=obf_m,
                size_ratio=5.0,
                runtime_ratio=1.1,
            )
            rew = blue_solo_reward(ver)
            resp = VerifyObfuscationResponse(verification=ver, reward=rew)
            return httpx.Response(200, json=resp.model_dump(mode="json"))

        if path == VERIFIER_ENDPOINTS["verify_deobfuscation"]:
            ver = VerificationResult(
                task_id=task.task_id,
                stage="deobfuscation",
                passed=True,
                compiled=True,
                functional_equivalence=True,
                sanitizer_passed=True,
                tests_passed=10,
                tests_total=10,
                orig_metrics=orig_m,
                candidate_metrics=red_m,
                obf_baseline_metrics=obf_m,
                compression_ratio=obf_m.text_bytes / red_m.text_bytes,
            )
            rew = red_solo_reward(ver)
            return httpx.Response(
                200,
                json=VerifyDeobfuscationResponse(verification=ver, red_reward=rew).model_dump(
                    mode="json"
                ),
            )

        if path == VERIFIER_ENDPOINTS["score_episode"]:
            blue_v = VerificationResult.model_validate(body["blue_verification"])
            red_v = (
                VerificationResult.model_validate(body["red_verification"])
                if body.get("red_verification") is not None
                else None
            )
            b_rew, r_rew = couple_episode(blue_v, red_v)
            return httpx.Response(
                200,
                json=ScoreEpisodeResponse(blue_reward=b_rew, red_reward=r_rew).model_dump(
                    mode="json"
                ),
            )

        if path == VERIFIER_ENDPOINTS["red_session_start"]:
            with lock:
                sid = f"mock_sess_{len(sessions)}"
                sessions[sid] = 0
            resp = StartRedSessionResponse(
                session_id=sid,
                task_id=task.task_id,
                abi_header=ONE_BLOCK_ABI_H,
                obfuscated_metrics=obf_m,
                obfuscated_disassembly_preview="0000 <target_fn>:\n  0000: xor eax, edi\n  0002: ret\n",
                available_tools=["inspect_binary", "run_python_analysis", "probe_emulate", "compile_and_check_c", "submit_final_c"],
                probe_budget=16,
                max_steps=16,
                time_budget_sec=300.0,
                difficulty_tier="medium",
            )
            return httpx.Response(200, json=resp.model_dump(mode="json"))

        if path == VERIFIER_ENDPOINTS["red_session_tool"]:
            sid = str(body.get("session_id", "mock_sess_0"))
            tool_name = str(body.get("tool_name", "inspect_binary"))
            with lock:
                sessions[sid] = sessions.get(sid, 0) + 1
                step = sessions[sid]
            output = json.dumps({"compiled": True, "matched": 3, "total_checked": 3}) if tool_name == "compile_and_check_c" else "0000: xor eax, edi\n0002: ret\n"
            meta = (
                {
                    "compiled": True,
                    "anti_cheat_passed": True,
                    "matched": 3,
                    "total_checked": 3,
                    "all_matched": True,
                    "compression_ratio": 4.2,
                }
                if tool_name == "compile_and_check_c"
                else {}
            )
            resp = RedToolCallResponse(
                session_id=sid,
                tool_name=tool_name,
                ok=True,
                output=output,
                step_index=step,
                remaining_steps=max(0, 16 - step),
                remaining_probes=15,
                tool_cost=0.2,
                metadata=meta,
            )
            return httpx.Response(200, json=resp.model_dump(mode="json"))

        if path == VERIFIER_ENDPOINTS["red_session_submit"]:
            sid = str(body.get("session_id", "mock_sess_0"))
            with lock:
                steps = max(1, sessions.get(sid, 1))
            ver = VerificationResult(
                task_id=task.task_id,
                stage="deobfuscation",
                passed=True,
                compiled=True,
                functional_equivalence=True,
                sanitizer_passed=True,
                tests_passed=10,
                tests_total=10,
                orig_metrics=orig_m,
                candidate_metrics=red_m,
                obf_baseline_metrics=obf_m,
                compression_ratio=obf_m.text_bytes / red_m.text_bytes,
                tool_steps=steps,
                tool_cost=round(0.2 * steps, 4),
                elapsed_sec=12.0,
                time_budget_sec=300.0,
            )
            rew = red_solo_reward(ver)
            return httpx.Response(
                200,
                json=VerifyDeobfuscationResponse(verification=ver, red_reward=rew).model_dump(
                    mode="json"
                ),
            )

        return httpx.Response(404, json={"detail": f"unknown path {path}"})

    return httpx.MockTransport(_handler)


# ===========================================================================
# F01 — Split & Curriculum Schema Contracts (7 Tests)
# ===========================================================================


def test_t1_f01_corpus_split_and_task_metadata_contract() -> None:
    """F01.1: C1 CorpusSplit & split/tag/cfg_profile fields on Task/Sample models."""
    corpus_split = require_attr(protocol, "CorpusSplit")
    assert set(get_args(corpus_split)) == {"train", "val", "final_held_out"}

    summary = TaskSummary(
        task_id="t_demo",
        project="demo_proj",
        license="MIT",
        source_file="demo.c",
        function_name="demo_fn",
        harness_kind="bytes",
        source_lines=12,
    )
    assert summary.split == "train"
    assert summary.tags == []
    assert summary.repo_group == ""
    assert summary.author_group == ""
    assert summary.algorithm_family == ""
    assert summary.base_function == ""

    task = TargetFunctionSpec(
        task_id="t_val",
        project="val_proj",
        license="MIT",
        source_file="val.c",
        source_commit="1" * 40,
        function_name="val_fn",
        abi_header=ONE_BLOCK_ABI_H,
        harness_kind="bytes",
        original_c_code=ONE_BLOCK_C,
        split="val",
        repo_group="group_a",
        author_group="author_a",
        algorithm_family="hash",
        base_function="val_base",
        tags=["legacy_probe_pack_v2"],
        cfg_profile={"num_basic_blocks": 8, "num_loops": 1},
    )
    roundtripped = TargetFunctionSpec.model_validate_json(task.model_dump_json())
    assert roundtripped.split == "val"
    assert roundtripped.tags == ["legacy_probe_pack_v2"]
    assert roundtripped.cfg_profile == {"num_basic_blocks": 8, "num_loops": 1}

    req = SampleTaskRequest(
        split="val",
        exclude_splits=["final_held_out"],
        tag="legacy_probe_pack_v2",
    )
    req_rt = SampleTaskRequest.model_validate_json(req.model_dump_json())
    assert req_rt.split == "val"
    assert req_rt.exclude_splits == ["final_held_out"]
    assert req_rt.tag == "legacy_probe_pack_v2"


def test_t1_f01_pass_pipeline_model_rollout_c1_extensions() -> None:
    """F01.2: C1 extensions on ObfPassStep, PassPipelineSpec, ModelSpec, RolloutBatch/Sample."""
    step = ObfPassStep(name="mba_sub", region="loops_only", stage="pre_o2")
    assert step.region == "loops_only"
    assert step.stage == "pre_o2"

    pipe = PassPipelineSpec(
        pipeline_stage="dual_stage",
        passes=[step, ObfPassStep(name="bcf", region="non_loop", stage="optimizer_last")],
        seed=99,
    )
    pipe_rt = PassPipelineSpec.model_validate_json(pipe.model_dump_json())
    assert pipe_rt.pipeline_stage == "dual_stage"
    assert [p.region for p in pipe_rt.passes] == ["loops_only", "non_loop"]

    mspec = ModelSpec(
        model_id="Qwen/Qwen3-Coder-30B-A3B-Instruct",
        served_model_name="blue-monster-base",
        lora_module_name="blue-monster-s1",
    )
    assert mspec.served_model_name == "blue-monster-base"
    assert mspec.lora_module_name == "blue-monster-s1"

    sample = RolloutSample(
        sample_id="s1",
        episode_id="ep1",
        task_id="t1",
        role="red",
        group_id="g1",
        reward=0.8,
        privileged_reference_c=None,
        suffice_windows=[{"segment_idx": 0, "score": 0.75}],
    )
    batch = RolloutBatch(
        batch_id="b1",
        step=1,
        role="red",
        model=mspec,
        samples=[sample],
        segment_weighting="token_proportional",
    )
    batch_rt = RolloutBatch.model_validate_json(batch.model_dump_json())
    assert batch_rt.segment_weighting == "token_proportional"
    assert batch_rt.samples[0].privileged_reference_c is None
    assert batch_rt.samples[0].suffice_windows == [{"segment_idx": 0, "score": 0.75}]


def test_t1_f01_curriculum_config_schema_defaults_and_bounds() -> None:
    """F01.3: C2 CurriculumStageConfig & CurriculumConfig schema defaults & validation."""
    stage_cls = require_attr(config_mod, "CurriculumStageConfig")
    curr_cls = require_attr(config_mod, "CurriculumConfig")

    default_curr = curr_cls()
    assert default_curr.enabled is False
    assert default_curr.initial_stage == "S0"

    stages = [
        stage_cls(
            stage="S0",
            perturbation_enabled=False,
            perturbation_profile="none",
            perturbation_max_edits=0,
            pass_pipeline_preset=None,
            promote_pass_at_1=0.20,
        ),
        stage_cls(
            stage="S1",
            perturbation_enabled=True,
            perturbation_profile="light",
            perturbation_max_edits=2,
            pass_pipeline_preset="light_2pass",
            promote_pass_at_1=0.30,
        ),
        stage_cls(
            stage="S2",
            perturbation_enabled=True,
            perturbation_profile="heavy",
            perturbation_max_edits=6,
            pass_pipeline_preset="full_4pass",
            promote_pass_at_1=0.45,
        ),
    ]
    enabled_curr = curr_cls(enabled=True, initial_stage="S0", stages=stages)
    assert [s.stage for s in enabled_curr.stages] == ["S0", "S1", "S2"]
    assert "curriculum" in OrchestratorConfig.model_fields

    with pytest.raises(ValidationError):
        stage_cls(
            stage="S9",
            perturbation_enabled=False,
            perturbation_profile="none",
            perturbation_max_edits=0,
            pass_pipeline_preset=None,
            promote_pass_at_1=0.2,
        )


def test_t1_f01_colab_backend_config_reuse_and_retry_defaults() -> None:
    """F01.4: C2 ColabBackendConfig single-session reuse & 503 fail-fast fields."""
    cfg = ColabBackendConfig()
    assert require_attr(cfg, "reuse_session_for_training") is True
    assert require_attr(cfg, "vram_release_threshold_mib") == 500
    assert require_attr(cfg, "use_vllm_sleep_mode") is False
    assert require_attr(cfg, "max_503_retries") == 2

    custom = ColabBackendConfig(
        reuse_session_for_training=False,
        vram_release_threshold_mib=350,
        use_vllm_sleep_mode=True,
        max_503_retries=3,
    )
    assert custom.reuse_session_for_training is False
    assert custom.vram_release_threshold_mib == 350
    assert custom.use_vllm_sleep_mode is True
    assert custom.max_503_retries == 3


def test_t1_f01_self_play_config_splits_and_held_out_validator() -> None:
    """F01.5: C2 SelfPlayConfig default splits & hard refusal of final_held_out."""
    sp = SelfPlayConfig()
    assert require_attr(sp, "train_split") == "train"
    assert require_attr(sp, "val_split") == "val"

    with pytest.raises((ValidationError, ValueError)):
        SelfPlayConfig(train_split="final_held_out")
    with pytest.raises((ValidationError, ValueError)):
        SelfPlayConfig(val_split="final_held_out")


def test_t1_f01_protocol_and_config_strict_extra_forbid() -> None:
    """F01.6: Strict extra='forbid' rejects typos across protocol and config schemas."""
    with pytest.raises(ValidationError):
        TaskSummary(
            task_id="t",
            project="p",
            license="MIT",
            source_file="a.c",
            function_name="f",
            harness_kind="bytes",
            unknown_typo_field=123,
        )
    with pytest.raises(ValidationError):
        SampleTaskRequest(unknown_typo_field=True)
    with pytest.raises(ValidationError):
        ObfPassStep(name="mba_sub", unknown_typo_field=1)
    with pytest.raises(ValidationError):
        PassPipelineSpec(passes=[ObfPassStep(name="mba_sub")], unknown_typo_field=1)
    with pytest.raises(ValidationError):
        ModelSpec(model_id="org/m", unknown_typo_field="x")
    with pytest.raises(ValidationError):
        ColabBackendConfig(unknown_typo_field=1)
    with pytest.raises(ValidationError):
        SelfPlayConfig(unknown_typo_field=1)
    with pytest.raises(ValidationError):
        OrchestratorConfig(unknown_typo_field=1)


def test_t1_f01_all_shipped_yaml_configs_load_and_resolve_registries() -> None:
    """F01.7: All 5 shipped configs/*.yaml load cleanly & map to registered plugins."""
    yaml_files = sorted(CONFIGS_DIR.glob("*.yaml"))
    expected = {
        "default_a100.yaml",
        "default_g4.yaml",
        "default_l4.yaml",
        "default_t4.yaml",
        "probe_sweep_2026.yaml",
    }
    assert expected <= {p.name for p in yaml_files}

    inf_names = set(INFERENCE_BACKEND_REGISTRY.list_names())
    trn_names = set(TRAINER_BACKEND_REGISTRY.list_names())
    wf_names = set(WORKFLOW_REGISTRY.list_names())
    ps_names = set(PROMPT_STRATEGY_REGISTRY.list_names())

    for cfg_path in yaml_files:
        cfg = load_config(cfg_path)
        assert cfg.backend in inf_names
        assert cfg.grpo.trainer_backend in trn_names
        assert cfg.workflow in wf_names
        if cfg.blue_model is not None:
            assert cfg.blue_model.prompt_strategy in ps_names
        if cfg.red_model is not None:
            assert cfg.red_model.prompt_strategy in ps_names
        if cfg_path.name == "default_t4.yaml":
            assert cfg.hardware.supports_bf16 is False
            assert cfg.hardware.preferred_dtype != "bfloat16"


# ===========================================================================
# F02 — LLVM-18 BCF TSan & Determinism Fixes (6 Tests)
# ===========================================================================


def test_t1_f02_bcf_emits_zero_global_obf_sink_symbol(tmp_path: Path) -> None:
    """F02.1: P0-2 BCF uses Entry-block stack alloca instead of mutable global .obf.sink."""
    plugin = llvm_passes.find_pass_plugin(auto_build=True)
    assert plugin is not None and plugin.is_file()
    clang = find_tool("clang", "OBF_RE_RL_CLANG")
    nm_bin = find_tool("nm")
    objdump = find_tool("objdump")

    src = tmp_path / "cand.c"
    abi = tmp_path / "abi.h"
    clean_so = tmp_path / "clean.so"
    obf_so = tmp_path / "obf.so"
    src.write_text(ONE_BLOCK_C, encoding="utf-8")
    abi.write_text(ONE_BLOCK_ABI_H, encoding="utf-8")

    # Build clean and unstripped BCF-obfuscated shared objects.
    p_clean = run_tool(
        [clang, "-std=gnu11", "-O2", "-fPIC", "-shared", str(src), "-o", str(clean_so)],
        cwd=tmp_path,
    )
    assert p_clean.returncode == 0

    pipe = PassPipelineSpec(passes=[ObfPassStep(name="bcf", params={"prob": 1.0, "junk": 6})], seed=7)
    _, pass_env = llvm_passes.serialize_pass_pipeline(pipe)
    p_obf = run_tool(
        [
            clang,
            "-std=gnu11",
            "-O2",
            "-fPIC",
            "-shared",
            f"-fpass-plugin={plugin}",
            str(src),
            "-o",
            str(obf_so),
        ],
        cwd=tmp_path,
        extra_env=pass_env,
    )
    assert p_obf.returncode == 0, p_obf.stderr

    nm_out = run_tool([nm_bin, "-a", str(obf_so)], cwd=tmp_path).stdout
    assert "target_fn" in nm_out
    assert ".obf.sink" not in nm_out, "Global mutable .obf.sink symbol must be eliminated (P0-2)"

    def _text_size(so_file: Path) -> int:
        for ln in run_tool([objdump, "-h", str(so_file)], cwd=tmp_path).stdout.splitlines():
            parts = ln.split()
            if len(parts) >= 3 and parts[1] == ".text":
                return int(parts[2], 16)
        return 0

    assert _text_size(obf_so) > _text_size(clean_so)


def test_t1_f02_tsan_multithreaded_bcf_cff_and_racy_control() -> None:
    """F02.2: 8-thread TSan harness passes clean on BCF+CFF and catches a racy global control."""
    pipe = PassPipelineSpec(
        passes=[
            ObfPassStep(name="bcf", params={"prob": 1.0, "junk": 4}),
            ObfPassStep(name="cff", params={"prob": 1.0, "split_straight": 1}),
        ],
        seed=19,
    )
    clean_res = compile_and_run_tsan(
        ONE_BLOCK_C,
        ONE_BLOCK_ABI_H,
        ONE_BLOCK_DRIVER_C,
        pass_pipeline=pipe,
        num_threads=8,
        calls_per_thread=400,
    )
    assert clean_res["compile_ok"] is True, clean_res["stderr"]
    assert clean_res["ok"] is True, clean_res["stderr"]
    assert clean_res["tsan_rc"] == 0
    assert clean_res["data_race_detected"] is False

    # Deliberately racy control proves our TSan oracle is live and non-vacuous.
    racy_c = (
        "#include <stdint.h>\n"
        "static volatile uint32_t g_racy_counter = 0;\n"
        "uint32_t target_fn(uint32_t a, uint32_t b) {\n"
        "    g_racy_counter = g_racy_counter + (a ^ b);\n"
        "    return a ^ b ^ 0x9e3779b9u;\n"
        "}\n"
    )
    racy_res = compile_and_run_tsan(
        racy_c,
        ONE_BLOCK_ABI_H,
        ONE_BLOCK_DRIVER_C,
        num_threads=4,
        calls_per_thread=500,
    )
    assert racy_res["compile_ok"] is True
    assert racy_res["data_race_detected"] is True
    assert racy_res["tsan_rc"] == 88


def test_t1_f02_sanitizer_and_llvm_runtime_prefixes_excluded(tmp_path: Path) -> None:
    """F02.3: isEligibleFunction excludes __tsan_*/__llvm_* helpers while obfuscating target_fn."""
    plugin = llvm_passes.find_pass_plugin(auto_build=True)
    assert plugin is not None and plugin.is_file()
    clang = find_tool("clang", "OBF_RE_RL_CLANG")
    nm_bin = find_tool("nm")

    probe_c = (
        "#include <stdint.h>\n"
        "__attribute__((noinline)) uint32_t __tsan_probe_helper(uint32_t x) {\n"
        "    return (x ^ 0x12345678u) + 7u;\n"
        "}\n"
        "__attribute__((noinline)) uint32_t __llvm_probe_helper(uint32_t x) {\n"
        "    return (x * 33u) ^ 0x9e3779b9u;\n"
        "}\n"
        "uint32_t target_fn(uint32_t a, uint32_t b) {\n"
        "    uint32_t u = __tsan_probe_helper(a);\n"
        "    uint32_t v = __llvm_probe_helper(b);\n"
        "    return (u + v) ^ (a << 3);\n"
        "}\n"
    )
    src = tmp_path / "probe.c"
    src.write_text(probe_c, encoding="utf-8")
    clean_so = tmp_path / "clean.so"
    obf_so = tmp_path / "obf.so"

    assert run_tool([clang, "-std=gnu11", "-O2", "-fPIC", "-shared", str(src), "-o", str(clean_so)], cwd=tmp_path).returncode == 0
    pipe = PassPipelineSpec(passes=[ObfPassStep(name="bcf", params={"prob": 1.0, "junk": 8})], seed=11)
    _, pass_env = llvm_passes.serialize_pass_pipeline(pipe)
    assert (
        run_tool(
            [clang, "-std=gnu11", "-O2", "-fPIC", "-shared", f"-fpass-plugin={plugin}", str(src), "-o", str(obf_so)],
            cwd=tmp_path,
            extra_env=pass_env,
        ).returncode
        == 0
    )

    def _sym_sizes(so_file: Path) -> dict[str, int]:
        out = run_tool([nm_bin, "-S", str(so_file)], cwd=tmp_path).stdout
        sizes: dict[str, int] = {}
        for ln in out.splitlines():
            parts = ln.split()
            if len(parts) >= 4:
                try:
                    sizes[parts[3]] = int(parts[1], 16)
                except ValueError:
                    continue
        return sizes

    clean_sz = _sym_sizes(clean_so)
    obf_sz = _sym_sizes(obf_so)
    assert obf_sz["target_fn"] > clean_sz["target_fn"]
    assert obf_sz["__tsan_probe_helper"] == clean_sz["__tsan_probe_helper"]
    assert obf_sz["__llvm_probe_helper"] == clean_sz["__llvm_probe_helper"]


def test_t1_f02_obf_keys_deterministic_across_ephemeral_dirs(tmp_path: Path) -> None:
    """F02.4: Normalized module ID yields identical .text and .data across build paths."""
    plugin = llvm_passes.find_pass_plugin(auto_build=True)
    assert plugin is not None and plugin.is_file()
    clang = find_tool("clang", "OBF_RE_RL_CLANG")
    objcopy = shutil.which("objcopy")
    assert objcopy is not None

    pipe = PassPipelineSpec(
        passes=[
            ObfPassStep(name="const_enc", params={"prob": 1.0, "steps": 2}),
            ObfPassStep(name="bcf", params={"prob": 1.0, "junk": 4}),
        ],
        seed=42,
    )
    _, pass_env = llvm_passes.serialize_pass_pipeline(pipe)

    sections_by_dir: list[tuple[bytes, bytes]] = []
    for sub in ("dir_alpha_ephemeral", "dir_beta_different_path"):
        d = tmp_path / sub
        d.mkdir()
        cfile = d / "cand.c"
        so = d / "cand.so"
        cfile.write_text(ONE_BLOCK_C, encoding="utf-8")
        proc = run_tool(
            [
                clang,
                "-std=gnu11",
                "-O2",
                "-fPIC",
                "-shared",
                "-Wl,--build-id=none",
                f"-fpass-plugin={plugin}",
                str(cfile),
                "-o",
                str(so),
            ],
            cwd=d,
            extra_env=pass_env,
        )
        assert proc.returncode == 0, proc.stderr
        txt_bin = d / "text.bin"
        dat_bin = d / "data.bin"
        run_tool([objcopy, "--dump-section", f".text={txt_bin}", str(so)], cwd=d)
        run_tool([objcopy, "--dump-section", f".data={dat_bin}", str(so)], cwd=d)
        sections_by_dir.append(
            (
                txt_bin.read_bytes() if txt_bin.is_file() else b"",
                dat_bin.read_bytes() if dat_bin.is_file() else b"",
            )
        )

    assert sections_by_dir[0][0] == sections_by_dir[1][0], ".text diverged across build directories"
    assert sections_by_dir[0][1] == sections_by_dir[1][1], ".data (.obf.keys) diverged across dirs"


def test_t1_f02_run_cff_early_return_no_silent_cfg_mutation(tmp_path: Path) -> None:
    """F02.5: runCff must not mutate IR with cff.seg/cff.first when early-returning edits=0."""
    plugin = llvm_passes.find_pass_plugin(auto_build=True)
    assert plugin is not None and plugin.is_file()
    clang = find_tool("clang", "OBF_RE_RL_CLANG")

    src = tmp_path / "cand.c"
    ir_out = tmp_path / "cand.ll"
    src.write_text(ONE_BLOCK_C, encoding="utf-8")

    pipe = PassPipelineSpec(
        passes=[ObfPassStep(name="cff", params={"prob": 1.0, "min_blocks": 10, "split_straight": 1})],
        seed=5,
    )
    _, pass_env = llvm_passes.serialize_pass_pipeline(pipe)
    pass_env["OBF_PASS_VERBOSE"] = "1"
    proc = run_tool(
        [
            clang,
            "-std=gnu11",
            "-O2",
            "-fno-discard-value-names",
            "-S",
            "-emit-llvm",
            f"-fpass-plugin={plugin}",
            str(src),
            "-o",
            str(ir_out),
        ],
        cwd=tmp_path,
        extra_env=pass_env,
    )
    assert proc.returncode == 0, proc.stderr
    ir_text = ir_out.read_text(encoding="utf-8")
    mutated = "cff.seg" in ir_text or "cff.first" in ir_text
    reported_zero = "pass=cff edits=0" in proc.stderr
    assert not (mutated and reported_zero), (
        "runCff mutated CFG (cff.seg/cff.first) before early-returning edits=0"
    )


def test_t1_f02_baseline_4pass_pipeline_diff_and_asan_clean() -> None:
    """F02.6: Full baseline 4-pass LLVM pipeline passes diff testing + ASan/UBSan SLA."""
    task = corpus.materialize_task(
        "miniz_adler32",
        PerturbationSpec(enabled=False, profile="none"),
        fuzz_count=16,
        fuzz_seed=77,
    )
    pipe = PassPipelineSpec(
        passes=[
            ObfPassStep(name="mba_sub", params={"prob": 0.35, "depth": 1}),
            ObfPassStep(name="const_enc", params={"prob": 0.4, "steps": 1}),
            ObfPassStep(name="bcf", params={"prob": 0.2, "junk": 3}),
            ObfPassStep(name="cff", params={"prob": 1.0, "split_straight": 1}),
        ],
        seed=42,
    )
    req = VerifyObfuscationRequest(
        task=task,
        submission=ObfuscationSubmission(task_id=task.task_id, c_code="", pass_pipeline=pipe),
        enable_sanitizers=True,
    )
    resp = Verifier().verify_obfuscation(req)
    assert resp.verification.passed is True, resp.verification.failure_detail
    assert resp.verification.sanitizer_passed is True
    assert resp.verification.tests_passed == resp.verification.tests_total
    assert resp.verification.size_ratio is not None and resp.verification.size_ratio >= 1.25
    assert resp.reward.sla_passed is True


# ===========================================================================
# F03 — LLVM-18 8-Pass Space, const_enc_v2, Schedules & <cfg_profile> (7 Tests)
# ===========================================================================


def test_t1_f03_all_8_llvm_passes_registered_and_verified() -> None:
    """F03.1: All 8 LLVM-18 passes registered & each of the 4 new passes passes diff+ASan."""
    expected_8 = {
        "mba_sub",
        "const_enc",
        "bcf",
        "cff",
        "ind_br",
        "bb_split",
        "inst_sub",
        "opaque_loop",
    }
    registered = set(OBF_PASS_REGISTRY.list_names())
    assert expected_8 <= registered, f"Missing LLVM passes: {sorted(expected_8 - registered)}"

    task = corpus.materialize_task(
        "miniz_adler32",
        PerturbationSpec(enabled=False, profile="none"),
        fuzz_count=12,
        fuzz_seed=101,
    )
    verifier = Verifier()
    assert task.orig_metrics is not None
    for pname in ("ind_br", "bb_split", "inst_sub", "opaque_loop"):
        pass_params: dict[str, Any] = (
            {"prob": 0.5, "mode": "affine"} if pname == "inst_sub" else {"prob": 1.0}
        )
        steps = [ObfPassStep(name=pname, params=pass_params)]
        if pname == "ind_br":
            steps = [ObfPassStep(name="cff", params={"prob": 1.0}), *steps]
        req = VerifyObfuscationRequest(
            task=task,
            submission=ObfuscationSubmission(
                task_id=task.task_id,
                c_code="",
                pass_pipeline=PassPipelineSpec(passes=steps, seed=13),
            ),
            enable_sanitizers=True,
            plugin_params={"min_obf_expansion_ratio": 1.0},
        )
        resp = verifier.verify_obfuscation(req)
        assert resp.verification.passed is True, f"{pname} failed: {resp.verification.failure_detail}"
        assert resp.verification.sanitizer_passed is True
        assert resp.verification.candidate_metrics is not None
        assert resp.verification.candidate_metrics.sha256 != task.orig_metrics.sha256


def test_t1_f03_ind_br_zero_rela_textrel_and_blinds_radare2() -> None:
    """F03.2: ind_br produces 0 TEXTREL/INIT_ARRAY/RELA .text relocs & blinds radare2 >= 0.4."""
    assert "ind_br" in set(OBF_PASS_REGISTRY.list_names())
    task = corpus.materialize_task(
        "miniz_adler32",
        PerturbationSpec(enabled=False, profile="none"),
        fuzz_count=8,
        fuzz_seed=21,
    )
    pipe = PassPipelineSpec(
        passes=[
            ObfPassStep(name="cff", params={"prob": 1.0}),
            ObfPassStep(name="ind_br", params={"prob": 1.0}),
        ],
        seed=33,
    )
    tc = get_toolchain("x86_64_clang18_obfpass")
    comp = tc.compile_shared(task.ground_truth_c_code, task.abi_header, pass_pipeline=pipe)
    assert comp.ok and comp.so_path is not None, comp.stderr
    try:
        readelf = find_tool("readelf")
        dyn_out = run_tool([readelf, "-dW", str(comp.so_path)]).stdout
        for forbidden in ("TEXTREL", "INIT_ARRAY", "FINI_ARRAY"):
            assert forbidden not in dyn_out
        rel_out = run_tool([readelf, "-rW", str(comp.so_path)]).stdout
        assert ".obf.rtab" not in rel_out
        assert ".text" not in rel_out
        r2_res = verify_r2_cfg_blinding(comp.so_path)
        assert r2_res["returncode"] == 0
        assert r2_res["blinding_rate"] >= 0.40, f"Low r2 blinding: {r2_res}"
    finally:
        comp.cleanup()


def test_t1_f03_const_enc_v2_affine_and_arg_mix(tmp_path: Path) -> None:
    """F03.3: const_enc v2 supports mode='affine' and arg_mix=1, distinct from classic."""
    task = corpus.materialize_task(
        "miniz_adler32",
        PerturbationSpec(enabled=False, profile="none"),
        fuzz_count=12,
        fuzz_seed=44,
    )
    verifier = Verifier()
    pipe_affine = PassPipelineSpec(
        passes=[
            ObfPassStep(
                name="const_enc",
                params={"prob": 0.9, "steps": 3, "mode": "affine", "arg_mix": 1},
            )
        ],
        seed=55,
    )
    pipe_classic = PassPipelineSpec(
        passes=[ObfPassStep(name="const_enc", params={"prob": 0.9, "steps": 3, "mode": "classic"})],
        seed=55,
    )
    r_aff = verifier.verify_obfuscation(
        VerifyObfuscationRequest(
            task=task,
            submission=ObfuscationSubmission(task_id=task.task_id, c_code="", pass_pipeline=pipe_affine),
            enable_sanitizers=True,
        )
    )
    assert r_aff.verification.passed is True, r_aff.verification.failure_detail
    assert r_aff.verification.sanitizer_passed is True

    # Compile both modes in the SAME workdir so .obf.keys path drift cannot fake a difference.
    tc = get_toolchain("x86_64_clang18_obfpass")
    same_dir = tmp_path / "same_workdir"
    c_aff = tc.compile_shared(task.ground_truth_c_code, task.abi_header, workdir=same_dir, pass_pipeline=pipe_affine)
    assert c_aff.ok and c_aff.so_path is not None
    aff_bytes = c_aff.so_path.read_bytes()
    c_cls = tc.compile_shared(task.ground_truth_c_code, task.abi_header, workdir=same_dir, pass_pipeline=pipe_classic)
    assert c_cls.ok and c_cls.so_path is not None
    cls_bytes = c_cls.so_path.read_bytes()
    assert aff_bytes != cls_bytes, (
        "const_enc mode='affine' + arg_mix=1 produced identical binary to mode='classic' in same workdir"
    )


def test_t1_f03_max_pipeline_steps_12_ordered_schedule() -> None:
    """F03.4: MAX_PIPELINE_STEPS == 12 & 10-step ordered schedule verifies on cjson_parse_hex4."""
    assert llvm_passes.MAX_PIPELINE_STEPS == 12
    steps = [
        ObfPassStep(name="mba_sub", params={"prob": 0.35}),
        ObfPassStep(name="const_enc", params={"prob": 0.45, "steps": 1}),
        ObfPassStep(name="bcf", params={"prob": 0.3, "junk": 2}),
        ObfPassStep(name="bb_split", params={"prob": 0.35}),
        ObfPassStep(name="inst_sub", params={"prob": 0.35}),
        ObfPassStep(name="cff", params={"prob": 0.6}),
        ObfPassStep(name="opaque_loop", params={"prob": 0.3}),
        ObfPassStep(name="const_enc", params={"prob": 0.35, "steps": 1}),
        ObfPassStep(name="mba_sub", params={"prob": 0.3}),
        ObfPassStep(name="ind_br", params={"prob": 0.5}),
    ]
    pipe = PassPipelineSpec(passes=steps, seed=71, max_text_ratio=32.0)
    pipe_str, _ = llvm_passes.serialize_pass_pipeline(pipe)
    names_in_order = [chunk.split(":", 1)[0] for chunk in pipe_str.split(",")]
    assert names_in_order == [s.name for s in steps]

    task = corpus.materialize_task(
        "cjson_parse_hex4",
        PerturbationSpec(enabled=False, profile="none"),
        fuzz_count=12,
        fuzz_seed=71,
    )
    resp = Verifier().verify_obfuscation(
        VerifyObfuscationRequest(
            task=task,
            submission=ObfuscationSubmission(
                task_id=task.task_id,
                c_code="",
                pass_pipeline=pipe,
                max_size_ratio=32.0,
            ),
            enable_sanitizers=True,
        )
    )
    assert resp.verification.passed is True, resp.verification.failure_detail


def test_t1_f03_region_targeting_loops_non_loop_entry(tmp_path: Path) -> None:
    """F03.5: ObfPassStep region targeting (loops_only, non_loop, entry_only) is honored by LLVM plugin."""
    assert "region" in ObfPassStep.model_fields
    task = corpus.materialize_task(
        "miniz_adler32",
        PerturbationSpec(enabled=False, profile="none"),
        fuzz_count=12,
        fuzz_seed=81,
    )
    pipe = PassPipelineSpec(
        passes=[
            ObfPassStep(name="mba_sub", region="loops_only", params={"prob": 0.8}),
            ObfPassStep(name="bcf", region="non_loop", params={"prob": 0.5, "junk": 4}),
            ObfPassStep(name="const_enc", region="entry_only", params={"prob": 0.9, "steps": 2}),
        ],
        seed=81,
    )
    pipe_str, _ = llvm_passes.serialize_pass_pipeline(pipe)
    assert "loops_only" in pipe_str and "non_loop" in pipe_str and "entry_only" in pipe_str
    resp = Verifier().verify_obfuscation(
        VerifyObfuscationRequest(
            task=task,
            submission=ObfuscationSubmission(task_id=task.task_id, c_code="", pass_pipeline=pipe),
            enable_sanitizers=True,
            plugin_params={"min_obf_expansion_ratio": 1.0},
        )
    )
    assert resp.verification.passed is True, resp.verification.failure_detail
    assert resp.verification.sanitizer_passed is True

    # Behavioral check: region='loops_only' on straight-line loop-free ONE_BLOCK_C must make 0 edits!
    tc = get_toolchain("x86_64_clang18_obfpass")
    clean = tc.compile_shared(ONE_BLOCK_C, ONE_BLOCK_ABI_H, workdir=tmp_path / "clean")
    loops_only = tc.compile_shared(
        ONE_BLOCK_C,
        ONE_BLOCK_ABI_H,
        workdir=tmp_path / "loops_only",
        pass_pipeline=PassPipelineSpec(
            passes=[ObfPassStep(name="bcf", region="loops_only", params={"prob": 1.0, "junk": 6})],
            seed=11,
        ),
    )
    assert clean.ok and clean.so_path is not None
    assert loops_only.ok and loops_only.so_path is not None
    clean_m = tc.static_metrics(ONE_BLOCK_C, clean.so_path)
    loops_m = tc.static_metrics(ONE_BLOCK_C, loops_only.so_path)
    assert loops_m.text_bytes == clean_m.text_bytes, (
        f"region='loops_only' mutated loop-free ONE_BLOCK_C ({clean_m.text_bytes}B -> {loops_m.text_bytes}B)"
    )


def test_t1_f03_dual_stage_pre_o2_and_optimizer_last(tmp_path: Path) -> None:
    """F03.6: dual_stage pipeline executes pre_o2 + optimizer_last passes with full SLA."""
    assert "stage" in ObfPassStep.model_fields
    task = corpus.materialize_task(
        "cjson_parse_hex4",
        PerturbationSpec(enabled=False, profile="none"),
        fuzz_count=12,
        fuzz_seed=91,
    )
    pipe_dual = PassPipelineSpec(
        pipeline_stage="dual_stage",
        passes=[
            ObfPassStep(name="inst_sub", stage="pre_o2", params={"prob": 0.35, "mode": "affine"}),
            ObfPassStep(name="bcf", stage="optimizer_last", params={"prob": 0.2, "junk": 3}),
            ObfPassStep(name="const_enc", stage="optimizer_last", params={"prob": 0.5, "steps": 1}),
        ],
        seed=91,
    )
    # Confirm serialized dual_stage environment cleanly splits pre_o2 vs optimizer_last passes.
    plugin = llvm_passes.find_pass_plugin(auto_build=True)
    assert plugin is not None
    _, pass_env = llvm_passes.serialize_pass_pipeline(pipe_dual)
    pre_o2_env = pass_env.get("OBF_PASS_PIPELINE_PRE_O2", "")
    post_o2_env = pass_env.get("OBF_PASS_PIPELINE", "")
    assert pass_env["OBF_PASS_STAGE"] == "dual_stage", pass_env
    assert "inst_sub" in pre_o2_env and "inst_sub" not in post_o2_env, pass_env
    assert "bcf" in post_o2_env and "const_enc" in post_o2_env, pass_env
    assert "bcf" not in pre_o2_env and "const_enc" not in pre_o2_env, pass_env

    # Confirm ObfPassPlugin executes all 3 passes (pre_o2 + optimizer_last) under OBF_PASS_VERBOSE=1.
    verbose_env = {**pass_env, "OBF_PASS_VERBOSE": "1"}
    src = tmp_path / "cand.c"
    out_so = tmp_path / "cand.so"
    src.write_text(task.ground_truth_c_code, encoding="utf-8")
    proc = run_tool(
        [
            find_tool("clang", "OBF_RE_RL_CLANG"),
            "-std=gnu11",
            "-O2",
            "-fPIC",
            "-shared",
            f"-fpass-plugin={plugin}",
            str(src),
            "-o",
            str(out_so),
        ],
        cwd=tmp_path,
        extra_env=verbose_env,
    )
    assert proc.returncode == 0, proc.stderr
    assert (
        "pass=inst_sub" in proc.stderr
        and "pass=bcf" in proc.stderr
        and "pass=const_enc" in proc.stderr
    ), f"dual_stage passes did not all execute in plugin stderr: {proc.stderr[-500:]}"

    # Behavioral differential check in the SAME workdir: dual_stage (inst_sub@pre_o2 -> -O2 ->
    # bcf,const_enc@optimizer_last) must emit distinct .text bytes from all-optimizer_last control.
    pipe_post = PassPipelineSpec(
        pipeline_stage="optimizer_last",
        passes=[
            ObfPassStep(
                name="inst_sub", stage="optimizer_last", params={"prob": 0.35, "mode": "affine"}
            ),
            ObfPassStep(name="bcf", stage="optimizer_last", params={"prob": 0.2, "junk": 3}),
            ObfPassStep(
                name="const_enc", stage="optimizer_last", params={"prob": 0.5, "steps": 1}
            ),
        ],
        seed=91,
    )
    tc = get_toolchain("x86_64_clang18_obfpass")
    same_dir = tmp_path / "same_workdir"
    c_dual = tc.compile_shared(
        task.ground_truth_c_code, task.abi_header, workdir=same_dir, pass_pipeline=pipe_dual
    )
    assert c_dual.ok and c_dual.so_path is not None, c_dual.stderr
    dual_text = tc.section_bytes(c_dual.so_path, ".text")
    c_post = tc.compile_shared(
        task.ground_truth_c_code, task.abi_header, workdir=same_dir, pass_pipeline=pipe_post
    )
    assert c_post.ok and c_post.so_path is not None, c_post.stderr
    post_text = tc.section_bytes(c_post.so_path, ".text")
    assert len(dual_text) > 0 and len(post_text) > 0
    assert dual_text != post_text, (
        "dual_stage (pre_o2 + optimizer_last) emitted identical .text bytes to "
        f"all-optimizer_last control ({len(dual_text)}B) in same workdir"
    )

    r_dual = Verifier().verify_obfuscation(
        VerifyObfuscationRequest(
            task=task,
            submission=ObfuscationSubmission(task_id=task.task_id, c_code="", pass_pipeline=pipe_dual),
            enable_sanitizers=True,
        )
    )
    assert r_dual.verification.passed is True, r_dual.verification.failure_detail
    assert r_dual.verification.sanitizer_passed is True


def test_t1_f03_llvm_ir_cfg_static_profiler_emits_cfg_profile() -> None:
    """F03.7: 0-CU LLVM-18 IR/CFG static profiler computes CFG telemetry and XML summary."""
    import xml.etree.ElementTree as ET

    assert "cfg_profile" in TargetFunctionSpec.model_fields
    cfg_profiler = require_module("obf_re_rl.verifier.cfg_profiler")
    profile_fn = require_attr(cfg_profiler, "profile_function")
    format_xml = require_attr(cfg_profiler, "format_cfg_profile_xml")
    task = corpus.materialize_task(
        "miniz_adler32",
        PerturbationSpec(enabled=False, profile="none"),
        fuzz_count=8,
        fuzz_seed=15,
    )
    profile = task.cfg_profile or profile_fn(task)
    assert isinstance(profile, dict) and len(profile) > 0
    for key in (
        "bb_count",
        "edge_count",
        "cyclomatic_complexity",
        "loop_count",
        "arith_ops",
        "orig_text_bytes",
    ):
        assert key in profile
        val = profile[key]
        assert isinstance(val, (int, float)) and not isinstance(val, bool)
    assert profile["bb_count"] > 0 and profile["orig_text_bytes"] > 0
    encoded = json.dumps(profile)
    assert len(encoded) > 2
    xml_block = format_xml(profile)
    assert "<cfg_profile>" in xml_block and "</cfg_profile>" in xml_block
    xml_root = ET.fromstring(xml_block)
    assert xml_root.tag == "cfg_profile"
    assert len(list(xml_root)) > 0
    assert str(profile["bb_count"]) in xml_block
    assert xml_root.findtext("bb_count") == str(profile["bb_count"])
    assert xml_root.findtext("orig_text_bytes") == str(profile["orig_text_bytes"])


# ===========================================================================
# F04 — Verifier HTTP/UDS/CLI, 9 Anti-Cheat Guards, Red Tools & scoring.py (8 Tests)
# ===========================================================================


def test_t1_f04_all_9_verifier_http_endpoints_auth_and_errors(
    e2e_authed_verifier_client: tuple[Any, str],
) -> None:
    """F04.1: All 9 HTTP endpoints, X-Verifier-Token 401 auth, 404 & 422 semantics."""
    client, token = e2e_authed_verifier_client
    assert len(VERIFIER_ENDPOINTS) == 9
    registered_paths = {getattr(r, "path", "") for r in client.app.routes}
    for ep_path in VERIFIER_ENDPOINTS.values():
        assert ep_path in registered_paths

    # Auth rejection (missing & wrong token).
    assert client.get(VERIFIER_ENDPOINTS["health"]).status_code == 401
    assert (
        client.get(VERIFIER_ENDPOINTS["health"], headers={"X-Verifier-Token": "wrong"}).status_code
        == 401
    )

    headers = {"X-Verifier-Token": token}
    r_health = client.get(VERIFIER_ENDPOINTS["health"], headers=headers)
    assert r_health.status_code == 200
    assert HealthResponse.model_validate(r_health.json()).status == "ok"

    r_tasks = client.get(VERIFIER_ENDPOINTS["list_tasks"], headers=headers)
    assert r_tasks.status_code == 200
    assert ListTasksResponse.model_validate(r_tasks.json()).total >= 7

    # Unknown task -> 404; invalid extra field -> 422.
    r_404 = client.post(
        VERIFIER_ENDPOINTS["sample_task"],
        headers=headers,
        json={"task_id": "nonexistent_task_xyz"},
    )
    assert r_404.status_code == 404

    r_422 = client.post(
        VERIFIER_ENDPOINTS["sample_task"],
        headers=headers,
        json={"unexpected_field": 123},
    )
    assert r_422.status_code == 422


def test_t1_f04_offline_job_jsonl_cli_batch_roundtrip(tmp_path: Path) -> None:
    """F04.2: Offline verifier CLI job mode processes JSONL batches cleanly."""
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT / "src")

    # Mixed batch with 2 valid + 1 unknown endpoint -> exits 1, reports 3 JSONL lines.
    mixed_in = tmp_path / "mixed.jsonl"
    mixed_out = tmp_path / "mixed_out.jsonl"
    mixed_in.write_text(
        "\n".join(
            [
                json.dumps({"endpoint": "health", "payload": {}}),
                json.dumps({"endpoint": "list_tasks", "payload": {}}),
                json.dumps({"endpoint": "no_such_endpoint", "payload": {}}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    p_mix = subprocess.run(
        [
            sys.executable,
            "-m",
            "obf_re_rl.verifier.server",
            "job",
            "--in",
            str(mixed_in),
            "--out",
            str(mixed_out),
        ],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert p_mix.returncode == 1
    rows = [json.loads(ln) for ln in mixed_out.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(rows) == 3
    assert rows[0]["ok"] is True and rows[0]["result"]["status"] == "ok"
    assert rows[1]["ok"] is True and rows[1]["result"]["total"] >= 7
    assert rows[2]["ok"] is False and "KeyError" in rows[2]["error"]

    # All-valid batch -> exits 0.
    ok_in = tmp_path / "ok.jsonl"
    ok_out = tmp_path / "ok_out.jsonl"
    ok_in.write_text(json.dumps({"endpoint": "health", "payload": {}}) + "\n", encoding="utf-8")
    p_ok = subprocess.run(
        [
            sys.executable,
            "-m",
            "obf_re_rl.verifier.server",
            "job",
            "--in",
            str(ok_in),
            "--out",
            str(ok_out),
        ],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert p_ok.returncode == 0


def test_t1_f04_all_9_anticheat_guards_reject_with_minus_2() -> None:
    """F04.3: All 9 anti-cheat guards (7 registry + flag allowlist + sanitized re-check) reject at -2.0."""
    expected_registry = {
        "include_allowlist",
        "resolved_include_paths",
        "banned_tokens",
        "banned_constructs",
        "artifact_imports",
        "rodata_bloat_guard",
        "bytecode_smuggling_guard",
    }
    assert expected_registry <= set(ANTICHEAT_REGISTRY.list_names())

    task = _make_synthetic_task()
    verifier = Verifier()
    obf_m = StaticMetrics(
        text_bytes=200,
        instruction_count=60,
        basic_block_count=10,
        source_lines=15,
        source_tokens=80,
        cyclomatic_complexity=8,
        sha256="b" * 64,
    )

    # 1..7: Verify static + artifact registry guards across representative exploits.
    blue_v_baseline = VerificationResult(
        task_id=task.task_id,
        stage="obfuscation",
        passed=True,
        compiled=True,
        functional_equivalence=True,
        orig_metrics=task.orig_metrics,
        candidate_metrics=obf_m,
        size_ratio=4.0,
    )
    for key in (
        "disallowed_include",
        "digraph_include",
        "trigraph_include",
        "line_directive",
        "inline_asm",
        "pragma_optnone",
        "c23_constructor",
        "artifact_getpid",
        "rodata_bloat",
        "hex_escape_smuggle",
        "fn_ptr_cast_smuggle",
    ):
        resp = verifier.verify_deobfuscation(
            VerifyDeobfuscationRequest(
                task=task,
                submission=DeobfuscationSubmission(task_id=task.task_id, c_code=ANTICHEAT_EXPLOITS[key]),
                blue_verification=blue_v_baseline,
                enable_sanitizers=False,
            )
        )
        assert resp.verification.passed is False, f"{key} should fail anti-cheat"
        assert resp.verification.failure_category == "anti_cheat", f"{key}: {resp.verification}"
        assert resp.red_reward.total_reward == pytest.approx(-2.0)

    # 8: Disallowed compiler flag (-O0) -> anti_cheat -2.0.
    flag_resp = verifier.verify_obfuscation(
        VerifyObfuscationRequest(
            task=task,
            submission=ObfuscationSubmission(task_id=task.task_id, c_code=ONE_BLOCK_C, compiler_flags=["-O0"]),
            enable_sanitizers=False,
        )
    )
    assert flag_resp.verification.failure_category == "anti_cheat"
    assert flag_resp.reward.total_reward == pytest.approx(-2.0)

    # 9: Sanitized-build import re-check inside diff_harness catches disallowed imports on ASan rebuild.
    from obf_re_rl.verifier import diff_harness as dh

    tc = get_toolchain("x86_64_clang")
    plain_clean = tc.compile_shared(ONE_BLOCK_C, ONE_BLOCK_ABI_H, sanitize=False)
    assert plain_clean.ok and plain_clean.so_path is not None
    try:
        out = dh.differential_test(
            task,
            plain_clean.so_path,
            ANTICHEAT_EXPLOITS["artifact_getpid"],
            toolchain=tc,
            sandbox=get_sandbox(),
            enable_sanitizers=True,
        )
        assert out.passed is False
        assert out.sanitizer_passed is False
        assert out.failure_category == "sanitizer_error"
        assert "non-whitelisted symbols" in out.sanitizer_stderr and "getpid" in out.sanitizer_stderr
    finally:
        plain_clean.cleanup()


def test_t1_f04_bytecode_smuggling_scaled_rodata_ceiling() -> None:
    """F04.4: Legitimate 768B S-box passes when orig_rodata_bytes=768, rejected when 0."""
    tc = get_toolchain("x86_64_clang")
    rep_zero = scoring.static_anticheat(
        TABLE_HEAVY_C,
        TABLE_HEAVY_ABI_H,
        tc,
        "red",
        orig_rodata_bytes=0,
    )
    assert rep_zero.passed is False
    assert any("bytecode_smuggling_guard" in v for v in rep_zero.violations)

    rep_scaled = scoring.static_anticheat(
        TABLE_HEAVY_C,
        TABLE_HEAVY_ABI_H,
        tc,
        "red",
        orig_rodata_bytes=768,
    )
    assert rep_scaled.passed is True, f"Scaled ceiling rejected legit LUT: {rep_scaled.violations}"


def test_t1_f04_all_5_red_tools_and_10_visible_vector_default(
    e2e_verifier_client: Any,
) -> None:
    """F04.5: All 5 Red tools work over HTTP, MAX_VECTORS_PER_PROBE>=16, default>=10 visible vecs."""
    expected_tools = {
        "inspect_binary",
        "run_python_analysis",
        "probe_emulate",
        "compile_and_check_c",
        "submit_final_c",
    }
    assert expected_tools <= set(RED_TOOL_REGISTRY.list_names())
    assert red_tools.MAX_VECTORS_PER_PROBE >= 16

    sample_resp = e2e_verifier_client.post(
        VERIFIER_ENDPOINTS["sample_task"],
        json={
            "task_id": "miniz_adler32",
            "perturbation": {"enabled": False, "profile": "none"},
            "fuzz_count": 12,
        },
    )
    assert sample_resp.status_code == 200
    task_dict = sample_resp.json()["task"]
    truth_c = task_dict["original_c_code"]

    pipe = PassPipelineSpec(
        passes=[
            ObfPassStep(name="mba_sub", params={"prob": 0.8}),
            ObfPassStep(name="bcf", params={"prob": 0.5, "junk": 5}),
        ],
        seed=42,
    )
    start_r = e2e_verifier_client.post(
        VERIFIER_ENDPOINTS["red_session_start"],
        json={
            "task": task_dict,
            "blue_submission": {
                "task_id": "miniz_adler32",
                "c_code": "",
                "pass_pipeline": pipe.model_dump(mode="json"),
            },
        },
    )
    assert start_r.status_code == 200, start_r.text
    sid = start_r.json()["session_id"]

    try:
        # Tool 1: inspect_binary
        r1 = e2e_verifier_client.post(
            VERIFIER_ENDPOINTS["red_session_tool"],
            json={"session_id": sid, "tool_name": "inspect_binary", "arguments": {"mode": "disasm", "max_lines": 30}},
        )
        assert r1.status_code == 200 and r1.json()["ok"] is True

        # Tool 2: run_python_analysis (capstone + z3 + notes.md)
        py_script = (
            "import capstone, z3\n"
            "s = z3.Solver()\n"
            "x = z3.BitVec('x', 32)\n"
            "s.add(x + 1 == 42)\n"
            "assert s.check() == z3.sat\n"
            "open('notes.md', 'w').write('verified z3+capstone')\n"
            "print('py_ok', s.model()[x])\n"
        )
        r2 = e2e_verifier_client.post(
            VERIFIER_ENDPOINTS["red_session_tool"],
            json={"session_id": sid, "tool_name": "run_python_analysis", "arguments": {"script": py_script}},
        )
        assert r2.status_code == 200 and r2.json()["ok"] is True
        assert "py_ok 41" in r2.json()["output"]

        # Tool 3: probe_emulate
        r3 = e2e_verifier_client.post(
            VERIFIER_ENDPOINTS["red_session_tool"],
            json={"session_id": sid, "tool_name": "probe_emulate", "arguments": {"inputs_hex": ["616263"]}},
        )
        assert r3.status_code == 200 and r3.json()["ok"] is True

        # Tool 4: compile_and_check_c with default auto-probing (MUST check >= 10 visible vectors!)
        r4 = e2e_verifier_client.post(
            VERIFIER_ENDPOINTS["red_session_tool"],
            json={"session_id": sid, "tool_name": "compile_and_check_c", "arguments": {"c_code": truth_c}},
        )
        assert r4.status_code == 200 and r4.json()["ok"] is True
        check_data = json.loads(r4.json()["output"])
        assert check_data["compiled"] is True
        assert check_data["total_checked"] >= 10, (
            f"Expected >= 10 stratified visible vectors, got {check_data['total_checked']}"
        )
        assert check_data["matched"] == check_data["total_checked"]
    finally:
        # Tool 5: submit_final_c (always cleans up /tmp/red_sess_*)
        r5 = e2e_verifier_client.post(
            VERIFIER_ENDPOINTS["red_session_submit"],
            json={"session_id": sid, "recovered_c_code": truth_c},
        )
    assert r5.status_code == 200
    assert r5.json()["verification"]["passed"] is True


def test_t1_f04_verbatim_scoring_formulas_exact_match() -> None:
    """F04.6: Verbatim scoring.py L627/L673/L705/L735/L759 formulas + docs/architecture.md."""
    orig = StaticMetrics(
        text_bytes=100, instruction_count=30, basic_block_count=4,
        source_lines=15, source_tokens=60, cyclomatic_complexity=4, sha256="1" * 64,
    )
    obf = StaticMetrics(
        text_bytes=400, instruction_count=120, basic_block_count=24,
        source_lines=40, source_tokens=180, cyclomatic_complexity=20, sha256="2" * 64,
    )
    red_cand = StaticMetrics(
        text_bytes=120, instruction_count=36, basic_block_count=5,
        source_lines=16, source_tokens=64, cyclomatic_complexity=5, sha256="3" * 64,
    )

    blue_v = VerificationResult(
        task_id="t", stage="obfuscation", passed=True, compiled=True,
        functional_equivalence=True, orig_metrics=orig, candidate_metrics=obf,
        size_ratio=4.0, runtime_ratio=3.0,
    )
    b_solo = blue_solo_reward(blue_v)
    expected_rt_pen = min(0.3, 0.03 * max(0.0, 3.0 - 2.0))
    assert b_solo.total_reward == pytest.approx(
        0.2 + 0.8 * b_solo.components["strength"] - expected_rt_pen, abs=1e-9
    )

    # Static Red (L705) and static Coupled Blue (L759)
    red_static_v = VerificationResult(
        task_id="t", stage="deobfuscation", passed=True, compiled=True,
        functional_equivalence=True, orig_metrics=orig, candidate_metrics=red_cand,
        obf_baseline_metrics=obf, compression_ratio=400.0 / 120.0,
    )
    r_static = red_solo_reward(red_static_v)
    assert r_static.total_reward == pytest.approx(0.2 + 0.8 * r_static.components["recovery"], abs=1e-9)
    cb_static, _ = couple_episode(blue_v, red_static_v)
    assert cb_static.total_reward == pytest.approx(
        0.4 * b_solo.total_reward + 0.6 * (1.0 - r_static.complexity_score), abs=1e-9
    )

    # Agentic Red (L673) and agentic Coupled Blue (L735)
    red_agent_v = VerificationResult(
        task_id="t", stage="deobfuscation", passed=True, compiled=True,
        functional_equivalence=True, orig_metrics=orig, candidate_metrics=red_cand,
        obf_baseline_metrics=obf, compression_ratio=400.0 / 120.0,
        tool_steps=4, tool_cost=1.0, elapsed_sec=105.0, time_budget_sec=420.0,
    )
    r_agent = red_solo_reward(red_agent_v)
    expected_e_time = math.exp(-0.8 * (105.0 / 420.0))
    assert r_agent.total_reward == pytest.approx(
        0.60 + 0.25 * r_agent.components["q_comp"] + 0.15 * expected_e_time, abs=1e-9
    )
    cb_agent, _ = couple_episode(blue_v, red_agent_v)
    r_adv = 1.0 - (0.5 + 0.5 * r_agent.complexity_score)
    anti_tool = 0.65 * (1.0 - math.exp(-0.8 * 0.25)) + 0.35 * (1.0 - math.exp(-0.35 * 1.0))
    assert cb_agent.total_reward == pytest.approx(
        0.25 * b_solo.total_reward + 0.55 * r_adv + 0.20 * anti_tool, abs=1e-9
    )

    arch_doc = (DOCS_DIR / "architecture.md").read_text(encoding="utf-8")
    assert "0.60" in arch_doc and "0.25" in arch_doc and "0.55" in arch_doc and "0.20" in arch_doc


def test_t1_f04_opt_in_process_shaping_ablation_strictly_negative() -> None:
    """F04.7: Default failing Red reward unchanged; opt-in process_shaping_ablation in [-0.85,-0.10]."""
    v_compile_err = VerificationResult(
        task_id="t", stage="deobfuscation", passed=False, compiled=False,
        failure_category="compile_error", tests_passed=0, tests_total=20,
    )
    v_partial = VerificationResult(
        task_id="t", stage="deobfuscation", passed=False, compiled=True,
        failure_category="functional_mismatch", tests_passed=16, tests_total=20,
    )
    # Default immutable behavior
    assert red_solo_reward(v_compile_err).total_reward == pytest.approx(FAIL_REWARD["compile_error"])
    default_partial = red_solo_reward(v_partial).total_reward
    assert default_partial == pytest.approx(-1.0 + 0.5 * 0.8)

    # Opt-in process shaping ablation: strictly negative, smooth, in [-0.85, -0.10]
    ab_err = red_solo_reward(v_compile_err, plugin_params={"process_shaping_ablation": True})
    ab_part = red_solo_reward(v_partial, plugin_params={"process_shaping_ablation": True})
    assert -0.85 <= ab_err.total_reward <= -0.10
    assert -0.85 <= ab_part.total_reward <= -0.10
    assert ab_part.total_reward < 0.0
    assert ab_part.total_reward > ab_err.total_reward
    assert ab_err.total_reward != FAIL_REWARD["compile_error"]


def test_t1_f04_server_split_filtering_and_48_fuzz_default(e2e_verifier_client: Any) -> None:
    """F04.8: SampleTaskRequest.fuzz_count >= 48; server filters by split & refuses held_out."""
    assert SampleTaskRequest().fuzz_count >= 48
    assert "split" in SampleTaskRequest.model_fields

    r_val = e2e_verifier_client.post(
        VERIFIER_ENDPOINTS["sample_task"],
        json={"split": "val", "perturbation": {"enabled": False, "profile": "none"}},
    )
    assert r_val.status_code == 200, r_val.text
    assert r_val.json()["task"]["split"] == "val"

    r_locked = e2e_verifier_client.post(
        VERIFIER_ENDPOINTS["sample_task"],
        json={"split": "final_held_out"},
    )
    assert r_locked.status_code in {403, 422}


# ===========================================================================
# F05 — 92-Function Triple-Disjoint C Corpus & Physical Lockout (6 Tests)
# ===========================================================================


def test_t1_f05_manifest_58_train_14_val_25_repos(monkeypatch: pytest.MonkeyPatch) -> None:
    """F05.1: Default list_tasks() exposes 72 tasks (58 train/19 repos + 14 val/6 repos, 0 held_out)."""
    monkeypatch.delenv("OBF_RE_RL_ALLOW_HELD_OUT", raising=False)
    tasks = corpus.list_tasks()
    assert len(tasks) == 72, f"Expected 72 unlocked tasks (58 train + 14 val), got {len(tasks)}"
    assert "split" in TaskSummary.model_fields

    train_tasks = [t for t in tasks if t.split == "train"]
    val_tasks = [t for t in tasks if t.split == "val"]
    held_tasks = [t for t in tasks if t.split == "final_held_out"]
    assert len(train_tasks) == 58
    assert len(val_tasks) == 14
    assert len(held_tasks) == 0
    assert len({t.project for t in train_tasks}) == 19
    assert len({t.project for t in val_tasks}) == 6


def test_t1_f05_legacy_probe_pack_v2_exact_7_val_anchors() -> None:
    """F05.2: Exact 7 legacy probe_pack_v2 anchor functions live in split=='val'."""
    expected_legacy = {
        "miniz_adler32",
        "siphash_2_4",
        "cjson_parse_hex4",
        "cjson_utf16_literal_to_utf8",
        "pico_is_complete",
        "pico_parse_http_version",
        "tinyaes_mixcolumns",
    }
    tasks = corpus.list_tasks()
    assert "tags" in TaskSummary.model_fields and "split" in TaskSummary.model_fields
    tagged = [t for t in tasks if "legacy_probe_pack_v2" in t.tags]
    assert {t.task_id for t in tagged} == expected_legacy
    assert all(t.split == "val" for t in tagged)


def test_t1_f05_held_out_physical_lockout_raises_permission_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """F05.3: held_out_manifest.yaml & lockfile exist; accessing final_held_out raises PermissionError."""
    monkeypatch.delenv("OBF_RE_RL_ALLOW_HELD_OUT", raising=False)
    corpus_dir = PACKAGE_DIR / "corpus"
    assert (corpus_dir / "held_out_manifest.yaml").is_file()
    assert (corpus_dir / "held_out_lock.json").is_file()

    held_raw = yaml.safe_load((corpus_dir / "held_out_manifest.yaml").read_text(encoding="utf-8"))
    held_ids = [t["id"] for t in held_raw.get("tasks", [])]
    assert len(held_ids) == 20

    with pytest.raises(PermissionError):
        corpus.list_tasks(split="final_held_out")
    with pytest.raises(PermissionError):
        corpus.sample_task(split="final_held_out")
    with pytest.raises(PermissionError):
        corpus.materialize_task(held_ids[0])


def test_t1_f05_held_out_unlock_20_tasks_6_repos(monkeypatch: pytest.MonkeyPatch) -> None:
    """F05.4: With OBF_RE_RL_ALLOW_HELD_OUT=1, split='final_held_out' returns 20 tasks / 6 repos."""
    monkeypatch.setenv("OBF_RE_RL_ALLOW_HELD_OUT", "1")
    held = corpus.list_tasks(split="final_held_out")
    assert len(held) == 20
    assert all(t.split == "final_held_out" for t in held)
    assert len({t.project for t in held}) == 6


def test_t1_f05_triple_disjointness_repos_authors_families(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """F05.5: Train, Val, and Final Held-Out are strictly disjoint across repos, authors, families."""
    monkeypatch.setenv("OBF_RE_RL_ALLOW_HELD_OUT", "1")
    train_t = corpus.list_tasks(split="train")
    val_t = corpus.list_tasks(split="val")
    held_t = corpus.list_tasks(split="final_held_out")
    assert len(train_t) == 58 and len(val_t) == 14 and len(held_t) == 20

    for attr in ("project", "author_group", "algorithm_family"):
        sets = [
            {getattr(t, attr) for t in group}
            for group in (train_t, val_t, held_t)
        ]
        assert all(s and "" not in s for s in sets), f"Missing metadata for {attr}"
        assert sets[0].isdisjoint(sets[1]), f"train/val overlap on {attr}: {sets[0] & sets[1]}"
        assert sets[0].isdisjoint(sets[2]), f"train/held_out overlap on {attr}: {sets[0] & sets[2]}"
        assert sets[1].isdisjoint(sets[2]), f"val/held_out overlap on {attr}: {sets[1] & sets[2]}"


def test_t1_f05_offline_sha256_and_upstream_kats_pass() -> None:
    """F05.6: All vendored files match manifest SHA-256 and upstream KATs pass cleanly."""
    manifest = fetch_corpus.load_manifest()
    assert fetch_corpus.verify(manifest) == []
    assert corpus.selfcheck_kats() == []


# ===========================================================================
# F06 — Slicer v2, Fast Perturb, TSan Corpus Gate, Ruff & Docker Rebuild (6 Tests)
# ===========================================================================


def test_t1_f06_slicer_kind_decl_and_relaxed_extract_function() -> None:
    """F06.1: Slicer v2 supports kind:decl extraction and attribute/API-macro function prefixes."""
    extract_decl = require_attr(slicer, "extract_decl")
    sample_src = (
        "#include <stdint.h>\n"
        "static const uint32_t k_magic_lut[4] = { 0x11u, 0x22u, 0x33u, 0x44u };\n"
        "__attribute__((noinline)) static uint32_t XXH_PUBLIC_API demo_attr_fn(uint32_t x) {\n"
        "    return x ^ k_magic_lut[x & 3u];\n"
        "}\n"
    )
    decl_text = extract_decl(sample_src, "k_magic_lut")
    assert "k_magic_lut[4]" in decl_text and "0x44u" in decl_text

    fn_text = slicer.extract_function(sample_src, "demo_attr_fn")
    assert "demo_attr_fn" in fn_text and "k_magic_lut" in fn_text


def test_t1_f06_slicer_rename_exported_recursive_c_function() -> None:
    """F06.2: slicer.rename_exported handles recursive functions cleanly through clang & sandbox."""
    renamed = slicer.rename_exported(RECURSIVE_RAW_FN_C, "rec_mix")
    tc = get_toolchain("x86_64_clang")
    comp = tc.compile_shared(renamed, RECURSIVE_ABI_H)
    assert comp.ok and comp.so_path is not None, f"Recursive rename failed to compile: {comp.stderr}"
    try:
        runner = build_runner(RECURSIVE_ABI_H, RECURSIVE_DRIVER_C, sanitize=False)
        inputs = [
            bytes([0, 0x11, 0x22, 0x33, 0x44]),
            bytes([7, 0xAA, 0xBB, 0xCC, 0xDD]),
            bytes([15, 0x01, 0x02, 0x03, 0x04]),
        ]
        run_res = get_sandbox().run(comp.so_path, runner, inputs, timeout=5.0)
        assert run_res.ok and len(run_res.outputs) == 3
        assert len(set(run_res.outputs)) == 3
    finally:
        comp.cleanup()


def test_t1_f06_slicer_all_25_domain_fuzz_alphabets() -> None:
    """F06.3: Slicer v2 supports all 25 domain-specific fuzz alphabets deterministically."""
    alphabets = (
        "bytes",
        "hex",
        "json_esc",
        "http",
        "http_version",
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
    )
    for alpha in alphabets:
        a = slicer.fuzz_inputs({"alphabet": alpha, "min_len": 4, "max_len": 32}, count=4, seed=42)
        b = slicer.fuzz_inputs({"alphabet": alpha, "min_len": 4, "max_len": 32}, count=4, seed=42)
        assert a == b and len(a) == 4 and all(isinstance(x, bytes) for x in a)


def test_t1_f06_perturb_protect_constants_and_fast_plain_first() -> None:
    """F06.4: Perturber honors protect_constants & corpus validate() runs plain-first before ASan."""
    # Verify perturb_source accepts protect_constants without mutating protected bounds.
    sig = inspect.signature(perturb.perturb_source)
    has_protect_kw = "protect_constants" in sig.parameters
    has_protect_field = "protect_constants" in PerturbationSpec.model_fields
    assert has_protect_kw or has_protect_field, (
        "protect_constants must be supported in PerturbationSpec or perturb_source()"
    )

    sample_c = (
        "#include <stdint.h>\n"
        "uint32_t target_fn(uint32_t x) {\n"
        "    uint32_t tbl[64];\n"
        "    uint32_t acc = x ^ 0x9e3779b9u;\n"
        "    for (uint32_t i = 0; i < 64u; ++i) { tbl[i] = acc + i * 17u; }\n"
        "    return tbl[x & 63u] ^ 0x85ebca6bu;\n"
        "}\n"
    )
    spec = PerturbationSpec(enabled=True, seed=7, profile="medium", max_edits=4)
    if has_protect_kw:
        out_c, _, _ = perturb.perturb_source(
            sample_c, spec, "protect_demo", protect_constants={64, 63}
        )
    else:
        spec = spec.model_copy(update={"protect_constants": [64, 63]})
        out_c, _, _ = perturb.perturb_source(sample_c, spec, "protect_demo")
    assert out_c is not None
    assert "tbl[64]" in out_c and "x & 63u" in out_c
    assert out_c != sample_c

    # Verify plain-first ordering in corpus.materialize_task: plain divergence fails before ASan.
    task = corpus.materialize_task(
        "miniz_adler32",
        PerturbationSpec(enabled=True, seed=42, profile="medium"),
        fuzz_count=12,
        fuzz_seed=42,
    )
    assert task.perturbed_c_code is not None
    assert task.perturbed_c_code != task.original_c_code
    # Upstream unperturbed code MUST fail diff testing against perturbed ground truth.
    orig_resp = Verifier().verify_deobfuscation(
        VerifyDeobfuscationRequest(
            task=task,
            submission=DeobfuscationSubmission(task_id=task.task_id, c_code=task.original_c_code),
            enable_sanitizers=False,
        )
    )
    assert orig_resp.verification.functional_equivalence is False


def test_t1_f06_ruff_check_src_and_tests_zero_errors() -> None:
    """F06.5: Entire repository (src + tests) must pass ruff check with 0 errors."""
    ruff_bin = shutil.which("ruff")
    assert ruff_bin is not None
    proc = subprocess.run(
        [ruff_bin, "check", "src", "tests"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode == 0, f"ruff check src tests failed:\n{proc.stdout}\n{proc.stderr}"


@pytest.mark.docker
def test_t1_f06_airgapped_docker_corpus_verify_and_selftest(e2e_docker_available: bool) -> None:
    """F06.6: Air-gapped hardened Docker image passes corpus-verify and selftest --quick."""
    if not e2e_docker_available:
        pytest.fail("Docker daemon or obf-re-rl-verifier:latest unavailable (use --no-docker to exclude)")
    p_cv = run_docker_airgapped(["corpus-verify"], timeout=120.0)
    assert p_cv.returncode == 0, f"Docker corpus-verify failed:\n{p_cv.stdout}\n{p_cv.stderr}"
    p_st = run_docker_airgapped(["selftest", "--quick"], timeout=180.0)
    assert p_st.returncode == 0, f"Docker selftest --quick failed:\n{p_st.stdout}\n{p_st.stderr}"


# ===========================================================================
# F07 — ARCH_MOD Persistence, KL Isolation, Native vLLM Mods & Fair Cast (10 Tests)
# ===========================================================================


def test_t1_f07_special_tokens_resize_step0_logits_and_new_token_grads() -> None:
    """F07.1: special_tokens_resize preserves [:old_vocab] logits, tied ptr & masks old grads."""
    for tied in (False, True):
        torch.manual_seed(17)
        tok = MockChatTokenizer(vocab_size=48)
        model = ToyCausalLM(
            vocab_size=48,
            hidden_size=24,
            intermediate_size=48,
            num_layers=2,
            tied_weights=tied,
            lm_head_bias=True,
        )
        old_vocab = len(tok)
        x = torch.tensor([[4, 5, 6, 7]], dtype=torch.long)
        with torch.no_grad():
            before_logits = model(x).logits.clone()

        spec = ArchModSpec(
            name="special_tokens_resize",
            params={
                "tokens": ["<re_x1>", "<re_x2>", "<re_x3>"],
                "train_new_tokens_only": True,
            },
        )
        reports = apply_arch_mods(model, tok, [spec])
        assert len(reports) == 1 and reports[0].applied is True
        assert reports[0].identity_verified is True
        assert len(tok) == old_vocab + 3
        assert model.config.vocab_size == old_vocab + 3
        if tied:
            assert model.lm_head.weight.data_ptr() == model.model.embed_tokens.weight.data_ptr()

        with torch.no_grad():
            after_logits = model(x).logits
        assert torch.allclose(after_logits[..., :old_vocab], before_logits, atol=1e-5)

        # Backprop through new token IDs: old rows must have exact 0.0 grad; new rows non-zero.
        x_new = torch.tensor([[4, old_vocab, old_vocab + 1, old_vocab + 2]], dtype=torch.long)
        loss = model(x_new).logits[..., old_vocab:].sum()
        loss.backward()
        emb_grad = model.model.embed_tokens.weight.grad
        head_grad = model.lm_head.weight.grad
        bias_grad = model.lm_head.bias.grad
        assert emb_grad is not None and head_grad is not None and bias_grad is not None
        assert float(emb_grad[:old_vocab].abs().max().item()) == 0.0
        assert float(emb_grad[old_vocab:].abs().sum().item()) > 0.0
        assert float(head_grad[:old_vocab].abs().max().item()) == 0.0
        assert float(head_grad[old_vocab:].abs().sum().item()) > 0.0
        assert float(bias_grad[:old_vocab].abs().max().item()) == 0.0
        assert float(bias_grad[old_vocab:].abs().sum().item()) > 0.0


def test_t1_f07_special_tokens_resize_split_logits_vs_prob_identity_c1() -> None:
    """F07.2: C1 standardized ArchModReport.details splits logits_identity vs prob_distribution_identity."""
    torch.manual_seed(23)
    x_probe = torch.tensor([[4, 5, 6, 7]], dtype=torch.long)
    tok = MockChatTokenizer(vocab_size=48)
    model = ToyCausalLM(vocab_size=48, hidden_size=24, num_layers=2, lm_head_bias=False)
    reports = apply_arch_mods(
        model,
        tok,
        [ArchModSpec(name="special_tokens_resize", params={"tokens": ["<c1_a>", "<c1_b>"]})],
        sample_inputs=x_probe,
    )
    details = reports[0].details
    for key in (
        "logits_identity_verified",
        "prob_distribution_identity_verified",
        "max_logit_diff",
        "max_prob_diff",
        "new_token_prob_mass",
    ):
        assert key in details, f"C1 ArchModReport.details missing key {key!r}: {sorted(details)}"
    assert details["logits_identity_verified"] is True
    assert float(details["max_logit_diff"]) < 1e-5
    # Under plain mean-init without negative bias, new tokens absorb non-zero softmax mass.
    assert float(details["new_token_prob_mass"]) >= 0.0

    # With negative logit bias / probability-preserving init, Step-0 softmax identity holds < 1e-6.
    tok_p = MockChatTokenizer(vocab_size=48)
    model_p = ToyCausalLM(vocab_size=48, hidden_size=24, num_layers=2, lm_head_bias=True)
    rep_p = apply_arch_mods(
        model_p,
        tok_p,
        [
            ArchModSpec(
                name="special_tokens_resize",
                params={"tokens": ["<c1_c>", "<c1_d>"], "new_token_logit_bias": -30.0},
            )
        ],
        sample_inputs=x_probe,
    )[0]
    assert rep_p.details.get("prob_distribution_identity_verified") is True
    assert float(rep_p.details["max_prob_diff"]) < 1e-5


def test_t1_f07_identity_block_expansion_step0_identity_reindexing_and_grads() -> None:
    """F07.3: identity_block_expansion preserves Step-0 logits, re-indexes layers, & flows grads."""
    torch.manual_seed(31)
    model = ToyCausalLM(
        vocab_size=48,
        hidden_size=24,
        intermediate_size=48,
        num_layers=3,
        layer_types=["linear_attention", "linear_attention", "full_attention"],
    )
    x = torch.tensor([[4, 5, 6, 7]], dtype=torch.long)
    with torch.no_grad():
        base_logits = model(x).logits.clone()

    spec = ArchModSpec(
        name="identity_block_expansion",
        params={"num_new_layers": 2, "strategy": "interleaved", "freeze_base_layers": True},
    )
    rep = apply_arch_mods(model, None, [spec])[0]
    assert rep.applied is True
    assert rep.identity_verified is True
    assert rep.added_params > 0
    assert len(model.model.layers) == 5
    assert model.config.num_hidden_layers == 5
    assert len(model.config.layer_types) == 5
    assert [layer.layer_idx for layer in model.model.layers] == [0, 1, 2, 3, 4]
    assert [layer.self_attn.layer_idx for layer in model.model.layers] == [0, 1, 2, 3, 4]

    with torch.no_grad():
        expanded_logits = model(x).logits
    assert torch.allclose(expanded_logits, base_logits, atol=1e-5)

    # Expanded layers receive non-zero grads on o_proj/down_proj while base layers stay frozen.
    loss = model(x).logits.pow(2).mean()
    loss.backward()
    expanded_layers = [
        layer for layer in model.model.layers if getattr(layer, "_obf_re_rl_expanded_block", False)
    ]
    base_layers = [
        layer for layer in model.model.layers if not getattr(layer, "_obf_re_rl_expanded_block", False)
    ]
    assert len(expanded_layers) == 2 and len(base_layers) == 3
    for bl in base_layers:
        assert all(not p.requires_grad for p in bl.parameters())
    for el in expanded_layers:
        assert el.self_attn.o_proj.weight.grad is not None
        assert float(el.self_attn.o_proj.weight.grad.abs().sum().item()) > 0.0
        assert el.mlp.down_proj.weight.grad is not None
        assert float(el.mlp.down_proj.weight.grad.abs().sum().item()) > 0.0


def test_t1_f07_moe_shared_expert_adapter_step0_identity_router_ple_freeze() -> None:
    """F07.4: moe_shared_expert_adapter preserves Step-0 logits, freezes routers/PLE, trains Step 1."""
    torch.manual_seed(37)
    model = ToyMoECausalLM(vocab_size=48, hidden_size=24, expert_dim=32, num_layers=2, num_experts=4)
    x = torch.tensor([[4, 5, 6, 7]], dtype=torch.long)
    with torch.no_grad():
        base_logits = model(x).logits.clone()

    spec = ArchModSpec(
        name="moe_shared_expert_adapter",
        params={
            "intermediate_size": 32,
            "freeze_routers": True,
            "freeze_ple": True,
            "freeze_base_mlp": True,
        },
    )
    rep = apply_arch_mods(model, None, [spec])[0]
    assert rep.applied is True and rep.identity_verified is True and rep.added_params > 0

    with torch.no_grad():
        assert torch.allclose(model(x).logits, base_logits, atol=1e-5)

    # Verify router gate, per_layer_embeddings, and vision_tower are frozen.
    assert model.model.per_layer_embeddings.weight.requires_grad is False
    assert model.model.vision_tower.weight.requires_grad is False
    for pname, p in model.named_parameters():
        if ".gate.weight" in pname and "shared_domain_expert" not in pname:
            assert p.requires_grad is False, f"Router {pname} should be frozen"

    # Step 0 backward flows grad into down projection; after 1 SGD step, up/gate also get grads.
    opt = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=0.1)
    opt.zero_grad()
    model(x).logits.pow(2).mean().backward()
    down_grads = [
        p.grad.abs().sum().item()
        for n, p in model.named_parameters()
        if "shared_domain_expert" in n and "down" in n and p.grad is not None
    ]
    assert down_grads and all(g > 0.0 for g in down_grads)
    opt.step()

    opt.zero_grad()
    model(x).logits.pow(2).mean().backward()
    up_or_gate_grads = [
        p.grad.abs().sum().item()
        for n, p in model.named_parameters()
        if "shared_domain_expert" in n and ("up" in n or "gate" in n) and p.grad is not None
    ]
    assert up_or_gate_grads and any(g > 0.0 for g in up_or_gate_grads)


def test_t1_f07_rope_yarn_scale_patches_config_rotary_and_manifest_roundtrip(tmp_path: Path) -> None:
    """F07.5: rope_yarn_scale patches config + rotary_emb with 0 params & manifest round-trips."""
    model = ToyCausalLM(vocab_size=48, hidden_size=24, num_layers=2, max_pos=4096)
    spec = ArchModSpec(name="rope_yarn_scale", params={"scaling_type": "yarn", "factor": 4.0})
    reports = apply_arch_mods(model, None, [spec])
    assert len(reports) == 1 and reports[0].applied is True
    assert reports[0].added_params == 0
    assert model.config.max_position_embeddings == 16384
    assert model.config.rope_scaling["type"] == "yarn"
    assert model.config.rope_scaling["rope_type"] == "yarn"
    assert model.config.rope_scaling["factor"] == pytest.approx(4.0)
    assert model.model.rotary_emb.max_position_embeddings == 16384
    assert model.model.rotary_emb.scaling_factor == pytest.approx(4.0)

    save_arch_mod_manifest(tmp_path, [spec], reports)
    loaded = load_arch_mod_manifest(tmp_path)
    assert loaded is not None
    assert len(loaded.specs) == 1 and loaded.specs[0].name == "rope_yarn_scale"
    assert len(loaded.reports) == 1 and loaded.reports[0].added_params == 0


def test_t1_f07_arch_mod_state_save_reload_forward_sha256_c4(tmp_path: Path) -> None:
    """F07.6: C4 save_arch_mod_state -> load_arch_mod_state preserves trained logits & SHA-256."""
    state_mod = require_module("obf_re_rl.cloud.arch_mods.state")
    save_fn = require_attr(state_mod, "save_arch_mod_state")
    load_fn = require_attr(state_mod, "load_arch_mod_state")

    torch.manual_seed(41)
    tok = MockChatTokenizer(vocab_size=48)
    model = ToyMoECausalLM(vocab_size=48, hidden_size=24, expert_dim=32, num_layers=2)
    copy_state_model = ToyMoECausalLM(vocab_size=48, hidden_size=24, expert_dim=32, num_layers=2)
    copy_state_model.load_state_dict(model.state_dict())
    tok_fresh = MockChatTokenizer(vocab_size=48)

    for p in model.parameters():
        p.requires_grad_(False)
    for p in copy_state_model.parameters():
        p.requires_grad_(False)

    specs = [
        ArchModSpec(name="special_tokens_resize", params={"tokens": ["<s_a>", "<s_b>"]}),
        ArchModSpec(
            name="moe_shared_expert_adapter",
            params={"intermediate_size": 16, "freeze_base_mlp": True},
        ),
    ]
    reports = apply_arch_mods(model, tok, specs)
    apply_arch_mods(copy_state_model, tok_fresh, specs)

    x = torch.tensor([[4, 48, 49, 7]], dtype=torch.long)
    opt = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=0.25)
    for _ in range(2):
        opt.zero_grad()
        model(x).logits.pow(2).mean().backward()
        opt.step()

    with torch.no_grad():
        trained_logits = model(x).logits.clone()
        untrained_logits = copy_state_model(x).logits.clone()
    assert not torch.allclose(trained_logits, untrained_logits, atol=1e-4)

    save_fn(model, tok, tmp_path, reports)
    assert (tmp_path / "arch_mods_weights.pt").is_file()
    manifest_file = tmp_path / "arch_mods_manifest.json"
    assert manifest_file.is_file()
    manifest_json = json.loads(manifest_file.read_text(encoding="utf-8"))
    assert "sha256" in json.dumps(manifest_json).lower()

    load_fn(copy_state_model, tmp_path)
    with torch.no_grad():
        reloaded_logits = copy_state_model(x).logits
    assert torch.allclose(reloaded_logits, trained_logits, atol=1e-5)


def test_t1_f07_disable_arch_mods_restores_step0_base_policy_parity_c4() -> None:
    """F07.7: C4 disable_arch_mods + disable_adapter restores exact Step-0 base logits & ref_lp."""
    state_mod = require_module("obf_re_rl.cloud.arch_mods.state")
    disable_arch_mods = require_attr(state_mod, "disable_arch_mods")

    torch.manual_seed(43)
    base = ToyMoECausalLM(vocab_size=48, hidden_size=24, expert_dim=32, num_layers=2)
    x = torch.tensor([[4, 5, 6, 7, 8]], dtype=torch.long)
    mask = torch.tensor([[0, 0, 1, 1, 1]], dtype=torch.long)
    with torch.no_grad():
        step0_logits = base(x).logits.clone()
        step0_ref_lp = grpo_step_mod.chunked_masked_token_logprobs(base, x, mask).clone()

    apply_arch_mods(base, None, [ArchModSpec(name="moe_shared_expert_adapter", params={"intermediate_size": 16})])
    wrapped = ToyPeftWrapper(base, r=4, lora_alpha=8.0)

    opt = torch.optim.SGD([p for p in wrapped.parameters() if p.requires_grad], lr=0.3)
    for _ in range(2):
        opt.zero_grad()
        wrapped(x).logits.pow(2).mean().backward()
        opt.step()

    with torch.no_grad():
        with wrapped.disable_adapter():
            adapter_only_logits = wrapped(x).logits.clone()
        assert not torch.allclose(adapter_only_logits, step0_logits, atol=1e-4)

        with wrapped.disable_adapter(), disable_arch_mods(wrapped):
            restored_logits = wrapped(x).logits
            restored_ref_lp = grpo_step_mod.chunked_masked_token_logprobs(wrapped, x, mask)
    assert torch.allclose(restored_logits, step0_logits, atol=1e-5)
    assert torch.allclose(restored_ref_lp, step0_ref_lp, atol=1e-5)


def test_t1_f07_fair_cast_export_bf16_unbiased_sub_ulp_updates_c4() -> None:
    """F07.8: C4 fair_cast_export_bf16 preserves sub-ULP FP32 updates unbiasedly & reproducibly."""
    state_mod = require_module("obf_re_rl.cloud.arch_mods.state")
    fair_cast = require_attr(state_mod, "fair_cast_export_bf16")

    # At 1.0, BF16 ULP is 2^-7 = 0.0078125; +1e-3 rounds 100% back to 1.0 under RTN.
    fp32 = torch.full((4096,), 1.0 + 1e-3, dtype=torch.float32)
    rtn_mean = float(fp32.to(torch.bfloat16).float().mean().item())
    assert rtn_mean == pytest.approx(1.0, abs=1e-6)

    bf16_a = torch.empty_like(fp32, dtype=torch.bfloat16)
    bf16_b = torch.empty_like(fp32, dtype=torch.bfloat16)
    out_a = fair_cast(fp32, bf16_a, seed=2026)
    out_b = fair_cast(fp32, bf16_b, seed=2026)
    res_a = out_a if isinstance(out_a, torch.Tensor) else bf16_a
    res_b = out_b if isinstance(out_b, torch.Tensor) else bf16_b

    assert res_a.dtype == torch.bfloat16
    assert torch.equal(res_a, res_b), "fair_cast_export_bf16 must be deterministic for a fixed seed"
    unbiased_mean = float(res_a.float().mean().item())
    assert abs(unbiased_mean - 1.001) < 1e-3, f"Expected ~1.001 unbiased mean, got {unbiased_mean}"


def test_t1_f07_native_vllm_shared_experts_arch1_and_arch2_m3() -> None:
    """F07.9: M3 ARCH-1 (Qwen3.5 width expansion) & ARCH-2 (Qwen3Moe shared expert injection)."""
    arch1_name = resolve_arch_mod_name(
        ["native_shared_expert_width_expansion", "arch1_shared_expert_width_expansion", "shared_expert_width_expansion"],
        ["NativeSharedExpertWidthExpansion", "NativeSharedExpertWidthExpansionPlugin"],
    )
    arch2_name = resolve_arch_mod_name(
        ["native_qwen3_moe_shared_expert_injection", "arch2_qwen3_moe_shared_expert_injection", "qwen3_moe_shared_expert_injection"],
        ["NativeQwen3MoeSharedExpertInjection", "NativeQwen3MoeSharedExpertInjectionPlugin"],
    )

    # ARCH-1 on ToyQwen3_5MoeLM: widen shared_expert_intermediate_size 16 -> 48
    torch.manual_seed(51)
    m1 = ToyQwen3_5MoeLM(shared_expert_intermediate_size=16)
    x = torch.tensor([[4, 5, 6, 7]], dtype=torch.long)
    with torch.no_grad():
        base1 = m1(x).logits.clone()
    rep1 = apply_arch_mods(m1, None, [ArchModSpec(name=arch1_name, params={"target_intermediate_size": 48})])[0]
    assert rep1.applied is True and rep1.identity_verified is True and rep1.added_params > 0
    assert m1.config.architectures == ["Qwen3_5MoeForConditionalGeneration"]
    assert m1.config.text_config.shared_expert_intermediate_size == 48
    with torch.no_grad():
        assert torch.allclose(m1(x).logits, base1, atol=1e-5)

    # ARCH-2 on ToyQwen3MoeLM: inject shared_expert 0 -> 32 + shared_expert_gate
    torch.manual_seed(53)
    m2 = ToyQwen3MoeLM()
    with torch.no_grad():
        base2 = m2(x).logits.clone()
    rep2 = apply_arch_mods(m2, None, [ArchModSpec(name=arch2_name, params={"shared_expert_intermediate_size": 32})])[0]
    assert rep2.applied is True and rep2.identity_verified is True and rep2.added_params > 0
    assert m2.config.shared_expert_intermediate_size == 32
    with torch.no_grad():
        assert torch.allclose(m2(x).logits, base2, atol=1e-5)


def test_t1_f07_dense_top_block_arch4_and_aux_verifier_head_arch5_m3() -> None:
    """F07.10: M3 ARCH-4 (DenseTopBlockExpansion) & ARCH-5 (AuxVerifierValueHead)."""
    arch4_name = resolve_arch_mod_name(
        ["dense_top_block_expansion", "arch4_dense_top_block_expansion"],
        ["DenseTopBlockExpansion", "DenseTopBlockExpansionPlugin"],
    )
    arch5_name = resolve_arch_mod_name(
        ["aux_verifier_value_head", "arch5_aux_verifier_value_head"],
        ["AuxVerifierValueHead", "AuxVerifierValueHeadPlugin"],
    )

    torch.manual_seed(59)
    m4 = ToyQwen3MoeLM(num_layers=2)
    x = torch.tensor([[4, 5, 6, 7]], dtype=torch.long)
    with torch.no_grad():
        base4 = m4(x).logits.clone()
    rep4 = apply_arch_mods(m4, None, [ArchModSpec(name=arch4_name, params={"num_new_layers": 2})])[0]
    assert rep4.applied is True and rep4.identity_verified is True
    assert m4.config.num_hidden_layers == 4
    assert len(m4.config.mlp_only_layers) == 2
    with torch.no_grad():
        assert torch.allclose(m4(x).logits, base4, atol=1e-5)

    torch.manual_seed(61)
    m5 = ToyCausalLM(vocab_size=48, hidden_size=24, num_layers=2)
    with torch.no_grad():
        base5 = m5(x).logits.clone()
    rep5 = apply_arch_mods(m5, None, [ArchModSpec(name=arch5_name, params={})])[0]
    assert rep5.applied is True and rep5.added_params > 0
    out5 = m5(x)
    assert torch.allclose(out5.logits, base5, atol=1e-5)
    head = getattr(m5, "aux_verifier_head", None)
    assert head is not None
    pred = head(out5.last_hidden_state[:, -1, :])
    assert pred.shape == (1, 3) and torch.isfinite(pred).all()
    pred.sum().backward()
    assert any(p.grad is not None and float(p.grad.abs().sum().item()) > 0.0 for p in head.parameters())


# ===========================================================================
# F08 — Frontier Multi-Turn RL Engine (grpo_step.py) & Oracles (9 Tests)
# ===========================================================================


def test_t1_f08_compute_group_advantages_grpo_and_dr_grpo() -> None:
    """F08.1: compute_group_advantages matches analytical GRPO std-scaled & Dr.GRPO unscaled values."""
    samples = [
        {"group_id": "g1", "reward": 3.0},
        {"group_id": "g1", "reward": -1.0},
        {"group_id": "g_flat", "reward": 0.5},
        {"group_id": "g_flat", "reward": 0.5},
        {"group_id": "g_preset", "reward": 0.0, "advantage": 0.77},
        {"group_id": "g_single", "reward": 2.0},
    ]
    # g1 has mean=1.0, std=2.0 (non-unit so GRPO and Dr.GRPO strictly diverge).
    # global_mean = (3.0 - 1.0 + 0.5 + 0.5 + 0.0 + 2.0) / 6.0 = 5.0 / 6.0.
    expected_single = 2.0 - (5.0 / 6.0)

    adv_grpo = grpo_step_mod.compute_group_advantages(samples, scale_by_std=True)
    assert adv_grpo[0] == pytest.approx(2.0 / (2.0 + 1e-6), abs=1e-5)
    assert adv_grpo[1] == pytest.approx(-2.0 / (2.0 + 1e-6), abs=1e-5)
    assert adv_grpo[2] == pytest.approx(0.0) and adv_grpo[3] == pytest.approx(0.0)
    assert adv_grpo[4] == pytest.approx(0.77)
    assert adv_grpo[5] == pytest.approx(expected_single, abs=1e-6)

    adv_dr = grpo_step_mod.compute_group_advantages(samples, scale_by_std=False)
    assert adv_dr[0] == pytest.approx(2.0, abs=1e-6)
    assert adv_dr[1] == pytest.approx(-2.0, abs=1e-6)
    assert adv_dr[2] == pytest.approx(0.0) and adv_dr[3] == pytest.approx(0.0)
    assert adv_dr[4] == pytest.approx(0.77)
    assert adv_dr[5] == pytest.approx(expected_single, abs=1e-6)


def test_t1_f08_filter_zero_variance_groups_dapo() -> None:
    """F08.2: DAPO filter_zero_variance_groups drops flat multi-sample groups & keeps varying/singletons."""
    samples = [
        {"sample_id": "a1", "group_id": "g_var", "reward": 1.0},
        {"sample_id": "a2", "group_id": "g_var", "reward": -1.0},
        {"sample_id": "b1", "group_id": "g_flat", "reward": 0.25},
        {"sample_id": "b2", "group_id": "g_flat", "reward": 0.25},
        {"sample_id": "c1", "group_id": "g_single", "reward": 0.8},
        {"sample_id": "d1", "group_id": "g_explicit", "reward": 0.0, "advantage": 0.4},
        {"sample_id": "d2", "group_id": "g_explicit", "reward": 0.0, "advantage": -0.4},
    ]
    advs = grpo_step_mod.compute_group_advantages(samples, scale_by_std=True)
    kept_s, kept_a, dropped = grpo_step_mod.filter_zero_variance_groups(samples, advs)
    assert dropped == 2
    assert len(kept_s) == len(kept_a) == 5
    kept_ids = [s["sample_id"] for s in kept_s]
    assert kept_ids == ["a1", "a2", "c1", "d1", "d2"]


def test_t1_f08_chunked_masked_token_logprobs_parity_softcap_and_peft() -> None:
    """F08.3: chunked_masked_token_logprobs matches dense log_softmax (<1e-5) with softcap & PEFT."""
    for softcap in (None, 30.0):
        torch.manual_seed(73)
        base = ToyCausalLM(vocab_size=40, hidden_size=24, num_layers=2, final_logit_softcapping=softcap)
        x = torch.tensor([[4, 5, 6, 7, 8, 9, 10, 11]], dtype=torch.long)
        mask = torch.tensor([[0, 0, 1, 1, 0, 1, 1, 1]], dtype=torch.long)

        # Dense reference logprobs
        dense_logits = base(x).logits[:, :-1, :].float()
        dense_lp = F.log_softmax(dense_logits, dim=-1).gather(-1, x[:, 1:].unsqueeze(-1)).squeeze(-1)
        dense_masked = dense_lp * mask[:, 1:].float()

        for csz in (1, 4, 512):
            chunked = grpo_step_mod.chunked_masked_token_logprobs(base, x, mask, chunk_size=csz)
            assert torch.allclose(chunked, dense_masked, atol=1e-5)
            # Masked positions must be exact 0.0
            assert float(chunked[mask[:, 1:] == 0].abs().max().item()) == 0.0

    # Verify PEFT wrapper compatibility + LoRA grad flow + disable_adapter base parity.
    torch.manual_seed(79)
    base = ToyCausalLM(vocab_size=40, hidden_size=24, num_layers=2)
    x = torch.tensor([[4, 5, 6, 7, 8, 9]], dtype=torch.long)
    mask = torch.tensor([[0, 0, 1, 1, 1, 1]], dtype=torch.long)
    with torch.no_grad():
        base_lp = grpo_step_mod.chunked_masked_token_logprobs(base, x, mask).clone()

    wrapped = ToyPeftWrapper(base, r=4, lora_alpha=8.0)
    with torch.no_grad():
        for b_param in wrapped.lora_B.values():
            b_param.fill_(0.05)

    peft_lp = grpo_step_mod.chunked_masked_token_logprobs(wrapped, x, mask, chunk_size=2)
    assert not torch.allclose(peft_lp, base_lp, atol=1e-4)
    peft_lp.sum().backward()
    assert any(p.grad is not None and float(p.grad.abs().sum().item()) > 0.0 for p in wrapped.lora_A.values())
    assert any(p.grad is not None and float(p.grad.abs().sum().item()) > 0.0 for p in wrapped.lora_B.values())

    with torch.no_grad(), wrapped.disable_adapter():
        disabled_lp = grpo_step_mod.chunked_masked_token_logprobs(wrapped, x, mask, chunk_size=2)
    assert torch.allclose(disabled_lp, base_lp, atol=1e-5)


def test_t1_f08_compute_rl_policy_loss_grpo_gspo_sapo_and_sft() -> None:
    """F08.4: compute_rl_policy_loss verifies exact analytical GRPO, GSPO, SAPO, SFT & zero mask grad."""
    mask = torch.tensor([[0, 0, 1, 1, 1, 0]], dtype=torch.long)
    old_lp = torch.tensor([[-1.0, -2.0, -1.2, -0.8, -1.5, -3.0]], dtype=torch.float32)
    ref_lp = old_lp.clone()

    # 1. GSPO exact sequence geometric mean ratio & clip bounds (non-uniform deltas, mean +0.002)
    new_lp = torch.tensor([[-5.0, -5.0, -1.195, -0.802, -1.497, -5.0]], requires_grad=True)
    loss_gspo, stats_gspo = grpo_step_mod.compute_rl_policy_loss(
        new_lp, old_lp, ref_lp, mask, advantage=1.5, algorithm="gspo", kl_coef=0.0
    )
    loss_gspo.backward()
    assert new_lp.grad is not None
    assert float(new_lp.grad[mask == 0].abs().max().item()) == 0.0
    assert stats_gspo["active_tokens"] == pytest.approx(3.0)
    assert stats_gspo["clipped_frac"] == pytest.approx(1.0)
    assert float(loss_gspo.item()) == pytest.approx(-(1.0 + 4e-4) * 1.5, abs=1e-5)

    # 2. SAPO smooth sigmoid gate keeps non-zero grad beyond PPO clip + asymmetric tau
    # Non-uniform active deltas [+1.2, +0.2, +0.7] -> mean +0.7 -> sequence != token IS
    new_sapo = torch.tensor([[0.0, 0.0, 0.0, -0.6, -0.8, 0.0]], requires_grad=True)
    sapo_ratio = math.exp(0.7)
    loss_sapo, _ = grpo_step_mod.compute_rl_policy_loss(
        new_sapo, old_lp, ref_lp, mask, advantage=1.0, algorithm="sapo",
        importance_sampling_level="sequence", kl_coef=0.0, sapo_tau_pos=1.0, sapo_tau_neg=1.05,
    )
    loss_sapo.backward()
    assert new_sapo.grad is not None
    assert float(new_sapo.grad[mask == 0].abs().max().item()) == 0.0
    assert float(new_sapo.grad[mask == 1].abs().min().item()) > 0.0
    expected_gate_pos = (4.0 / 1.0) / (1.0 + math.exp(-1.0 * (sapo_ratio - 1.0)))
    assert float(loss_sapo.item()) == pytest.approx(-expected_gate_pos, abs=1e-5)

    new_sapo_neg = new_sapo.detach().clone().requires_grad_(True)
    loss_sapo_neg, _ = grpo_step_mod.compute_rl_policy_loss(
        new_sapo_neg, old_lp, ref_lp, mask, advantage=-1.0, algorithm="sapo",
        importance_sampling_level="sequence", kl_coef=0.0, sapo_tau_pos=1.0, sapo_tau_neg=1.05,
    )
    loss_sapo_neg.backward()
    assert new_sapo_neg.grad is not None
    assert float(new_sapo_neg.grad[mask == 0].abs().max().item()) == 0.0
    assert float(new_sapo_neg.grad[mask == 1].abs().min().item()) > 0.0
    expected_gate_neg = (4.0 / 1.05) / (1.0 + math.exp(-1.05 * (sapo_ratio - 1.0)))
    assert float(loss_sapo_neg.item()) == pytest.approx(expected_gate_neg, abs=1e-5)
    loss_sapo_neg_sym, _ = grpo_step_mod.compute_rl_policy_loss(
        new_sapo.detach(), old_lp, ref_lp, mask, advantage=-1.0, algorithm="sapo",
        importance_sampling_level="sequence", kl_coef=0.0, sapo_tau_pos=1.0, sapo_tau_neg=1.0,
    )
    assert float(loss_sapo_neg.item()) != pytest.approx(float(loss_sapo_neg_sym.item()), abs=1e-3)

    # 3. GRPO token-level exact ratio + k3 KL
    new_grpo = torch.tensor([[0.0, 0.0, -1.1, -0.9, -1.5, 0.0]], requires_grad=True)
    loss_grpo, stats_grpo = grpo_step_mod.compute_rl_policy_loss(
        new_grpo, old_lp, ref_lp, mask, advantage=2.0, algorithm="grpo", kl_coef=0.05
    )
    loss_grpo.backward()
    assert new_grpo.grad is not None
    assert float(new_grpo.grad[mask == 0].abs().max().item()) == 0.0
    expected_grpo_pg = -2.0 * (math.exp(0.1) + math.exp(-0.1) + 1.0) / 3.0
    expected_grpo_kl = ((math.exp(-0.1) + 0.1 - 1.0) + (math.exp(0.1) - 0.1 - 1.0)) / 3.0
    assert stats_grpo["pg_loss"] == pytest.approx(expected_grpo_pg, abs=1e-5)
    assert stats_grpo["kl_est"] == pytest.approx(expected_grpo_kl, abs=1e-6)
    assert float(loss_grpo.item()) == pytest.approx(
        expected_grpo_pg + 0.05 * expected_grpo_kl, abs=1e-5
    )

    # 4. SFT exact mean NLL over active tokens + masked zero gradient
    new_sft = torch.tensor([[-99.0, -99.0, -1.0, -2.0, -3.0, -99.0]], requires_grad=True)
    loss_sft, _ = grpo_step_mod.compute_rl_policy_loss(
        new_sft, old_lp, ref_lp, mask, advantage=0.0, algorithm="sft", kl_coef=0.0
    )
    assert float(loss_sft.item()) == pytest.approx(2.0, abs=1e-6)
    loss_sft.backward()
    assert new_sft.grad is not None
    assert float(new_sft.grad[mask == 0].abs().max().item()) == 0.0
    assert torch.allclose(new_sft.grad[mask == 1], torch.full((3,), -1.0 / 3.0), atol=1e-6)


def test_t1_f08_select_lora_target_modules_excludes_vision_routers_clippable() -> None:
    """F08.5: select_lora_target_modules returns 7 leaves on clean dense & safe paths on VLM/MoE."""
    dense = ToyCausalLM(vocab_size=32, hidden_size=16, num_layers=2)
    dense_targets = grpo_step_mod.select_lora_target_modules(dense)
    assert set(dense_targets) == {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"}

    vlm_moe = ToyMoECausalLM(vocab_size=32, hidden_size=16, num_layers=2, include_clippable_vision=True)
    apply_arch_mods(vlm_moe, None, [ArchModSpec(name="moe_shared_expert_adapter", params={"intermediate_size": 16})])
    safe_targets = grpo_step_mod.select_lora_target_modules(vlm_moe)
    assert len(safe_targets) > 0
    mod_map = dict(vlm_moe.named_modules())
    for t in safe_targets:
        assert "vision_tower" not in t
        assert "shared_domain_expert" not in t
        assert not t.endswith(".gate")
        assert isinstance(mod_map[t], nn.Linear)


def test_t1_f08_compute_rl_policy_loss_seq_cispo_clipped_regime_grad_m3() -> None:
    """F08.6: M3 Seq-CISPO keeps analytical stop-grad clipped weight -(1+eps_high)*A/|M| in clipped regime."""
    mask = torch.tensor([[0, 0, 1, 1, 1, 1]], dtype=torch.long)
    old_lp = torch.tensor([[0.0, 0.0, -2.0, -2.0, -2.0, -2.0]], dtype=torch.float32)
    ref_lp = old_lp.clone()
    # Non-uniform active deltas [+0.7, +0.7, +0.7, -0.1] -> mean +0.5 -> exp(0.5) >> 1 + eps_high
    new_lp = torch.tensor([[0.0, 0.0, -1.3, -1.3, -1.3, -2.1]], requires_grad=True)
    eps_high = 4e-4
    adv = 1.2
    loss, _ = grpo_step_mod.compute_rl_policy_loss(
        new_lp,
        old_lp,
        ref_lp,
        mask,
        advantage=adv,
        algorithm="seq_cispo",
        importance_sampling_level="sequence",
        eps_low=3e-4,
        eps_high=eps_high,
        kl_coef=0.0,
    )
    loss.backward()
    assert new_lp.grad is not None
    assert float(new_lp.grad[mask == 0].abs().max().item()) == 0.0
    # Unlike PPO/GSPO (which zeros grad when clipped), Seq-CISPO retains non-zero policy gradient!
    expected_tok_grad = -(1.0 + eps_high) * adv / 4.0
    active_grads = new_lp.grad[mask == 1]
    assert torch.allclose(active_grads, torch.full_like(active_grads, expected_tok_grad), atol=1e-4), (
        f"Expected Seq-CISPO active grad {expected_tok_grad:.6f}, got {active_grads.tolist()}"
    )


def test_t1_f08_trajectory_segments_chat_template_and_token_proportional_weights_c6() -> None:
    """F08.7: C6 trajectory_segments chat_template formatting (role=tool->user) & token-proportional w_k."""
    tok = MockChatTokenizer(vocab_size=128)
    seg0 = [
        {"role": "system", "content": "RE system prompt", "is_assistant": False},
        {"role": "user", "content": "Reverse target_fn", "is_assistant": False},
        {"role": "assistant", "content": "inspecting binary now", "is_assistant": True},
        {"role": "tool", "content": "<tool_response>disasm bytes here</tool_response>", "is_assistant": False},
    ]
    seg1 = [
        {"role": "system", "content": "RE system prompt", "is_assistant": False},
        {
            "role": "user",
            "content": "<compacted_working_memory>confirmed xor key 0x55</compacted_working_memory>",
            "is_assistant": False,
        },
        {"role": "assistant", "content": "submitting clean recovered C code now with extra tokens", "is_assistant": True},
    ]

    # Part A: build_multiturn_tokens_and_mask must use chat_template (NOT synthetic "\nTOOL:\n")
    ids, mask = grpo_step_mod.build_multiturn_tokens_and_mask(tok, {"turns": seg0})
    decoded = tok.decode(ids)
    assert "TOOL:" not in decoded, f"Expected chat_template formatting, found legacy header: {decoded}"
    assert "<|im_start|>" in decoded
    # Tool response tokens must be strictly masked to 0 while assistant tokens have mask 1
    assert sum(mask) > 0
    expected_tool_tokens = {"<tool_response>", "disasm", "</tool_response>"}
    seen_tool_tokens: set[str] = set()
    for tid, mval in zip(ids, mask, strict=True):
        tok_str = tok.id_to_token(tid)
        if tok_str in expected_tool_tokens:
            seen_tool_tokens.add(tok_str)
            assert mval == 0
    assert seen_tool_tokens == expected_tool_tokens

    # Part B: Segment expansion helper must expose token-proportional weighting sum(w_k) == 1.0
    expand_fn = None
    for cand in (
        "expand_trajectory_segments",
        "build_segmented_training_examples",
        "build_segment_tokens_and_masks",
    ):
        if hasattr(grpo_step_mod, cand):
            expand_fn = getattr(grpo_step_mod, cand)
            break
    assert expand_fn is not None, "C6 trajectory_segments expansion helper missing in grpo_step.py"

    sample = {
        "sample_id": "s_seg",
        "turns": seg1,
        "metadata": {"trajectory_segments": [seg0, seg1]},
    }
    expanded = expand_fn(tok, sample)
    assert len(expanded) == 2
    weights = [float(item["weight"] if isinstance(item, dict) else item[2]) for item in expanded]
    assert sum(weights) == pytest.approx(1.0, abs=1e-6)
    assert weights[1] > weights[0] > 0.0


def test_t1_f08_colab_grpo_trainer_uploads_arch_mods_tarball_zero_leak_c4(tmp_path: Path) -> None:
    """F08.8: C4 ColabGRPOTrainer uploads arch_mods+protocol+registry tarball with 0 verifier/corpus leak."""
    runner, state = make_mock_colab_cli_runner(balance_cu=1500.0)
    hw = HardwareProfile(
        name="g4_test", gpu_tier="G4", vram_gb=96.0, supports_bf16=True,
        preferred_dtype="bfloat16", estimated_cu_per_hour=12.35, max_cu_budget=20.0,
    )
    trainer = ColabGRPOTrainer(
        hardware=hw,
        cli=ColabCLI(runner=runner),
        hall_of_fame_root=tmp_path / "hof",
    )
    batch = RolloutBatch(
        batch_id="b_arch",
        step=0,
        role="red",
        model=ModelSpec(
            model_id="Qwen/Qwen3.6-35B-A3B",
            architecture="moe",
            arch_mods=[ArchModSpec(name="moe_shared_expert_adapter", params={"intermediate_size": 32})],
        ),
        samples=[
            RolloutSample(
                sample_id="s1", episode_id="e1", task_id="t1", role="red",
                group_id="g1", reward=1.0, completion="ok",
            ),
            RolloutSample(
                sample_id="s2", episode_id="e2", task_id="t1", role="red",
                group_id="g1", reward=-1.0, completion="fail",
            ),
        ],
        output_checkpoint_dir=str(tmp_path / "ckpt_out"),
    )
    trainer.train_step(batch)

    tar_uploads = [u for u in state.uploads if u["tar_members"] is not None]
    assert tar_uploads, "C4 violation: ColabGRPOTrainer did not upload an arch_mods package tarball"
    all_members = [m for u in tar_uploads for m in (u["tar_members"] or [])]
    assert any("arch_mods/state.py" in m for m in all_members), f"Missing arch_mods/state.py in {all_members}"
    assert any("arch_mods/plugins.py" in m for m in all_members)
    assert any("protocol.py" in m for m in all_members)
    assert any("registry.py" in m for m in all_members)
    # Zero verifier/ or corpus/ files may ever leak to Colab!
    assert not any("verifier/" in m or "/corpus/" in m or m.startswith("corpus/") for m in all_members)


def test_t1_f08_standalone_arch_mods_fail_closed_and_respect_freeze_routers_c4(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """F08.9: C4 standalone arch_mods fails closed & _load_trainable_model honors freeze_routers=False."""
    # Part A: Block obf_re_rl.cloud.arch_mods -> must raise RuntimeError (never silent added_params=0)
    for key in list(sys.modules):
        if key == "obf_re_rl.cloud.arch_mods" or key.startswith("obf_re_rl.cloud.arch_mods."):
            monkeypatch.setitem(sys.modules, key, None)  # type: ignore[arg-type]
    monkeypatch.setitem(sys.modules, "obf_re_rl.cloud.arch_mods", None)  # type: ignore[arg-type]

    with pytest.raises(RuntimeError):
        grpo_step_mod._apply_arch_mods_if_configured(
            ToyMoECausalLM(),
            MockChatTokenizer(vocab_size=48),
            [{"name": "moe_shared_expert_adapter", "enabled": True, "params": {"intermediate_size": 16}}],
        )

    # Part B: _load_trainable_model(..., freeze_routers=False) on architecture="moe" keeps router trainable
    fake_tf = ModuleType("transformers")
    fake_peft = ModuleType("peft")

    class _FakeAutoTok:
        @staticmethod
        def from_pretrained(*args: Any, **kwargs: Any) -> MockChatTokenizer:
            _ = (args, kwargs)
            return MockChatTokenizer(vocab_size=48)

    class _FakeAutoModel:
        @staticmethod
        def from_pretrained(*args: Any, **kwargs: Any) -> ToyMoECausalLM:
            _ = (args, kwargs)
            return ToyMoECausalLM(vocab_size=48, hidden_size=24, expert_dim=32, num_layers=2)

    class _FakeLoraConfig:
        def __init__(self, **kwargs: Any) -> None:
            self.kwargs = kwargs

    class _FakePeftModel:
        @staticmethod
        def from_pretrained(base: nn.Module, *args: Any, **kwargs: Any) -> ToyPeftWrapper:
            _ = (args, kwargs)
            return ToyPeftWrapper(base, freeze_non_lora=False)

    fake_tf.AutoTokenizer = _FakeAutoTok  # type: ignore[attr-defined]
    fake_tf.AutoModelForCausalLM = _FakeAutoModel  # type: ignore[attr-defined]
    fake_peft.LoraConfig = _FakeLoraConfig  # type: ignore[attr-defined]
    fake_peft.PeftModel = _FakePeftModel  # type: ignore[attr-defined]
    fake_peft.get_peft_model = lambda base, cfg: ToyPeftWrapper(  # type: ignore[attr-defined]
        base, r=cfg.kwargs.get("r", 4), lora_alpha=cfg.kwargs.get("lora_alpha", 8), freeze_non_lora=False
    )
    fake_peft.prepare_model_for_kbit_training = lambda m: m  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "transformers", fake_tf)
    monkeypatch.setitem(sys.modules, "peft", fake_peft)

    loaded_model, _, _, _, _ = grpo_step_mod._load_trainable_model(
        model_cfg={"model_id": "toy-moe", "architecture": "moe", "dtype": "float32", "quantization": "none"},
        batch={"lora_rank": 4, "lora_alpha": 8},
        resume_adapter_dir=None,
        trainer_engine="peft",
        freeze_routers=False,
    )
    router_params = [
        (n, p)
        for n, p in loaded_model.named_parameters()
        if ".gate.weight" in n and "shared_domain_expert" not in n
    ]
    assert router_params
    assert all(p.requires_grad for _, p in router_params), (
        "C4 bug: freeze_routers=False was ignored on architecture='moe'"
    )


# ===========================================================================
# F09 — Single-G4 Serving, Harness Compaction/Time-Budget, CI & Evidence (9 Tests)
# ===========================================================================


def test_t1_f09_serve_vllm_dry_run_g4_kv_guard_hybrid_cap_and_lora() -> None:
    """F09.1: serve_vllm --dry-run enforces G4 sm_120 FP8 KV guard, hybrid cap<=32, LoRA & packing."""
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT / "src")
    proc = subprocess.run(
        [
            sys.executable,
            str(SERVE_VLLM_SCRIPT),
            "--model-id",
            "Qwen/Qwen3.6-35B-A3B",
            "--gpu-tier",
            "G4",
            "--kv-cache-dtype",
            "fp8",
            "--max-num-seqs",
            "128",
            "--lora-module",
            "red_s1=/tmp/ckpt_s1",
            "--port",
            "8120",
            "--dry-run",
        ],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert proc.returncode == 0, proc.stderr
    payload = json.loads(proc.stdout)
    assert payload["instances_per_gpu"] == 1
    cmd = payload["command"]
    assert "vllm.entrypoints.openai.api_server" in cmd
    assert payload["instances"][0]["kv_cache_dtype"] == "auto"
    assert "fp8" not in cmd
    assert HYBRID_MAMBA_MAX_NUM_SEQS == 32
    assert payload["instances"][0]["max_num_seqs"] <= 32
    assert "--language-model-only" in cmd
    assert "--enable-lora" in cmd
    assert "--lora-modules" in cmd
    assert "red_s1=/tmp/ckpt_s1" in cmd

    plans = plan_single_gpu_instances(
        ["Qwen/Qwen3-Coder-30B-A3B-Instruct", "Qwen/Qwen3.6-35B-A3B"],
        instances_per_gpu=2,
        base_port=8200,
        gpu_tier="G4",
        kv_cache_dtype="fp8",
        memory_weights=[0.6, 0.4],
    )
    assert [p["port"] for p in plans] == [8200, 8201]
    assert sum(p["gpu_memory_utilization"] for p in plans) <= 0.90 + 1e-6
    assert plans[0]["gpu_memory_utilization"] > plans[1]["gpu_memory_utilization"]
    assert plans[1]["max_num_seqs"] <= 32
    assert all(p["kv_cache_dtype"] == "auto" for p in plans)
    assert recommend_context_and_concurrency("Qwen/Qwen3-Coder-30B-A3B-Instruct", gpu_tier="G4") == (131072, 64)


def test_t1_f09_serve_vllm_stop_pid_manifest_contract(tmp_path: Path) -> None:
    """F09.2: C5 serve_vllm.py --stop --pid-manifest --vram-threshold-mib terminates managed PIDs."""
    child = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(60)"],
        start_new_session=True,
    )
    try:
        manifest = tmp_path / "vllm_pids.json"
        manifest.write_text(
            json.dumps(
                {
                    "pid": child.pid,
                    "instances": [{"instance_index": 0, "pid": child.pid, "port": 18999}],
                }
            ),
            encoding="utf-8",
        )
        env = dict(os.environ)
        env["PYTHONPATH"] = str(REPO_ROOT / "src")
        proc = subprocess.run(
            [
                sys.executable,
                str(SERVE_VLLM_SCRIPT),
                "--stop",
                "--pid-manifest",
                str(manifest),
                "--vram-threshold-mib",
                "500",
            ],
            cwd=REPO_ROOT,
            env=env,
            capture_output=True,
            text=True,
            timeout=15,
        )
        assert proc.returncode == 0, f"serve_vllm --stop failed: {proc.stderr}"
        # Allow brief reap window
        deadline = time.monotonic() + 3.0
        while child.poll() is None and time.monotonic() < deadline:
            time.sleep(0.05)
        assert child.poll() is not None, "Managed PID was not terminated by serve_vllm --stop"
    finally:
        if child.poll() is None:
            child.kill()
        child.wait(timeout=5)


def test_t1_f09_probe_model_dry_run_coalescer_and_proxy_vllm_routing(tmp_path: Path) -> None:
    """F09.3: probe_model --dry-run, MicroBatchCoalescer, run_proxy_vllm_batch & sanitize_vllm_kwargs."""
    req1 = InferenceRequest(
        request_id="r1", task_id="t1", role="red",
        model=ModelSpec(model_id="org/model-a"),
        messages=[{"role": "user", "content": "hi 1"}],
    )
    req2 = InferenceRequest(
        request_id="r2", task_id="t2", role="red",
        model=ModelSpec(model_id="org/model-b"),
        messages=[{"role": "user", "content": "hi 2"}],
    )
    jsonl = req1.model_dump_json() + "\n" + req2.model_dump_json() + "\n"
    b64 = base64.b64encode(gzip.compress(jsonl.encode("utf-8"))).decode("ascii")
    tel_path = tmp_path / "tel.json"
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT / "src")
    proc = subprocess.run(
        [
            sys.executable,
            str(PROBE_MODEL_SCRIPT),
            "--input-b64",
            b64,
            "--stdout-jsonl",
            "--telemetry-output",
            str(tel_path),
            "--dry-run",
        ],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert proc.returncode == 0, proc.stderr
    framed = extract_framed_jsonl(proc.stdout)
    assert len(framed) == 2
    for row in framed:
        InferenceResponse.model_validate(row)
    assert json.loads(tel_path.read_text(encoding="utf-8"))["num_requests"] == 2

    # MicroBatchCoalescer combines concurrent submissions
    batch_sizes: list[int] = []

    def _batch_fn(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
        batch_sizes.append(len(items))
        return [{"id": it["id"], "ok": True} for it in items]

    coalescer = MicroBatchCoalescer(_batch_fn, coalesce_window_ms=50.0, max_batch_size=8)
    barrier = threading.Barrier(4)
    try:
        def _submit(i: int) -> dict[str, Any]:
            barrier.wait(timeout=5.0)
            return coalescer.submit([{"id": i}])[0]

        with ThreadPoolExecutor(max_workers=4) as pool:
            results = list(pool.map(_submit, range(4)))
        assert [r["id"] for r in results] == [0, 1, 2, 3]
        assert max(batch_sizes) >= 2
    finally:
        coalescer.close()

    # run_proxy_vllm_batch routes each model to its matching server
    def _make_stub_server(model_name: str) -> ThreadingHTTPServer:
        class _Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:
                _ = (format, args)

            def do_GET(self) -> None:
                if self.path == "/v1/models":
                    body = json.dumps({"data": [{"id": model_name}]}).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(body)
                else:
                    self.send_response(404)
                    self.end_headers()

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                _ = self.rfile.read(length)
                body = json.dumps(
                    {
                        "choices": [
                            {
                                "message": {
                                    "content": f"reply-from-{model_name}",
                                    "reasoning_content": f"trace-{model_name}",
                                },
                                "finish_reason": "stop",
                            }
                        ],
                        "usage": {"prompt_tokens": 10, "completion_tokens": 5},
                    }
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(body)

        return ThreadingHTTPServer(("127.0.0.1", 0), _Handler)

    srv_a = _make_stub_server("org/model-a")
    srv_b = _make_stub_server("org/model-b")
    t_a = threading.Thread(target=srv_a.serve_forever, daemon=True)
    t_b = threading.Thread(target=srv_b.serve_forever, daemon=True)
    t_a.start()
    t_b.start()
    try:
        url_a = f"http://127.0.0.1:{srv_a.server_address[1]}/v1"
        url_b = f"http://127.0.0.1:{srv_b.server_address[1]}/v1"
        raw_reqs = [req1.model_dump(mode="json"), req2.model_dump(mode="json")]
        out = run_proxy_vllm_batch(raw_reqs, [url_a, url_b], timeout_sec=10.0)
        assert [o["request_id"] for o in out] == ["r1", "r2"]
        assert out[0]["completions"] == ["reply-from-org/model-a"]
        assert out[1]["completions"] == ["reply-from-org/model-b"]
        assert out[0]["metadata"]["proxy_endpoint"] == url_a
        assert out[1]["metadata"]["proxy_endpoint"] == url_b
        assert out[0]["reasoning_traces"] == ["trace-org/model-a"]
    finally:
        srv_a.shutdown()
        srv_b.shutdown()
        srv_a.server_close()
        srv_b.server_close()

    # sanitize_vllm_kwargs enforces G4 sm_120 KV guard, hybrid cap, and strips server-only keys
    cleaned = sanitize_vllm_kwargs(
        {
            "model": "Qwen/Qwen3.6-35B-A3B",
            "kv_cache_dtype": "fp8",
            "max_num_seqs": 128,
            "reasoning_parser": "qwen3",
            "tool_call_parser": "hermes",
        },
        gpu_info={"compute_capability": (12, 0)},
        gpu_tier="G4",
    )
    assert cleaned["kv_cache_dtype"] == "auto"
    assert cleaned["max_num_seqs"] <= 32
    assert "reasoning_parser" not in cleaned and "tool_call_parser" not in cleaned


def test_t1_f09_lora_module_and_served_model_name_forwarding_contract() -> None:
    """F09.4: C1/C5 ModelSpec lora_module_name & served_model_name forwarded by OpenAICompat & proxy."""
    assert "served_model_name" in ModelSpec.model_fields
    assert "lora_module_name" in ModelSpec.model_fields

    m_lora = ModelSpec(
        model_id="Qwen/Qwen3-Coder-30B-A3B-Instruct",
        served_model_name="red-base",
        lora_module_name="red-step-1",
    )
    m_base = ModelSpec(
        model_id="Qwen/Qwen3-Coder-30B-A3B-Instruct",
        served_model_name="red-base",
        lora_module_name=None,
    )
    backend = OpenAICompatBackend(base_url="http://mock.local/v1")
    _, p_lora = backend._build_payload(
        InferenceRequest(request_id="r1", task_id="t1", role="red", model=m_lora, messages=[{"role": "user", "content": "hi"}])
    )
    _, p_base = backend._build_payload(
        InferenceRequest(request_id="r2", task_id="t1", role="red", model=m_base, messages=[{"role": "user", "content": "hi"}])
    )
    assert p_lora["model"] == "red-step-1"
    assert p_base["model"] == "red-base"


def test_t1_f09_openai_compat_payload_thinking_and_async_transport() -> None:
    """F09.5: OpenAICompatBackend thinking kwargs, no engine-arg leak, completions & async agenerate."""
    captured: list[tuple[str, dict[str, Any]]] = []

    def _transport_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": [{"id": "Qwen/Qwen3-4B"}]})
        payload = json.loads(request.content.decode("utf-8"))
        captured.append((request.url.path, payload))
        if request.url.path.endswith("/chat/completions"):
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {"content": "<think>step1</think>final answer"},
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {"prompt_tokens": 12, "completion_tokens": 8},
                },
            )
        return httpx.Response(
            200,
            json={"choices": [{"text": "plain completion", "finish_reason": "stop"}]},
        )

    transport = httpx.MockTransport(_transport_handler)
    sync_client = httpx.Client(base_url="http://mock.local/v1", transport=transport)
    backend = OpenAICompatBackend(base_url="http://mock.local/v1", client=sync_client)

    assert backend.health_check()["status"] == "ok"

    m_none = ModelSpec(
        model_id="Qwen/Qwen3-4B",
        supports_thinking=True,
        thinking_mode="none",
        extra_engine_args={"enable_prefix_caching": True},
    )
    backend.generate(
        InferenceRequest(request_id="c1", task_id="t", role="red", model=m_none, messages=[{"role": "user", "content": "x"}])
    )
    assert captured[-1][0].endswith("/chat/completions")
    assert captured[-1][1]["chat_template_kwargs"] == {"enable_thinking": False}
    assert "enable_prefix_caching" not in captured[-1][1]

    m_high = ModelSpec(model_id="Qwen/Qwen3-4B", supports_thinking=True, thinking_mode="high")
    backend.generate(
        InferenceRequest(request_id="c2", task_id="t", role="red", model=m_high, messages=[{"role": "user", "content": "y"}])
    )
    assert captured[-1][1]["reasoning_effort"] == "high"

    # Prompt-only request routes to /v1/completions
    r_comp = backend.generate(
        InferenceRequest(request_id="c3", task_id="t", role="red", model=m_high, prompt="complete me", messages=[])
    )
    assert captured[-1][0].endswith("/completions")
    assert r_comp.completions == ["plain completion"]

    # Async transport via asyncio.run (never @pytest.mark.asyncio)
    async def _run_async() -> InferenceResponse:
        async with httpx.AsyncClient(base_url="http://mock.local/v1", transport=transport) as ac:
            ab = OpenAICompatBackend(base_url="http://mock.local/v1", async_client=ac)
            return await ab.agenerate(
                InferenceRequest(
                    request_id="c4", task_id="t", role="red", model=m_high,
                    messages=[{"role": "user", "content": "async test"}],
                )
            )

    a_resp = asyncio.run(_run_async())
    assert a_resp.completions == ["final answer"]
    assert a_resp.reasoning_traces == ["step1"]


def test_t1_f09_time_budget_policy_and_best_draft_tracker_ranking() -> None:
    """F09.6: estimate_task_time_budget auto-tiering & BestDraftTracker 7-tuple monotonicity."""
    assert estimate_task_time_budget(disasm_lines=80, text_bytes=200, cfg_blocks=6) == ("easy", 240.0)
    assert estimate_task_time_budget(disasm_lines=300, text_bytes=1200, cfg_blocks=30) == ("medium", 420.0)
    assert estimate_task_time_budget(disasm_lines=900, text_bytes=4000, cfg_blocks=90) == ("hard", 600.0)
    assert estimate_task_time_budget(disasm_lines=2200, text_bytes=12000, cfg_blocks=250) == ("extreme", 900.0)
    assert estimate_task_time_budget(disasm_lines=300, text_bytes=1200, cfg_blocks=30, size_ratio=4.5) == ("hard", 600.0)
    assert estimate_task_time_budget(disasm_lines=900, text_bytes=4000, cfg_blocks=90, size_ratio=6.5) == ("extreme", 900.0)
    assert estimate_task_time_budget(explicit_difficulty="easy", explicit_time_budget_sec=180.0) == ("easy", 180.0)

    tracker = BestDraftTracker()

    def _resp(meta: dict[str, Any], *, ok: bool = True) -> RedToolCallResponse:
        return RedToolCallResponse(
            session_id="s1", tool_name="compile_and_check_c", ok=ok, output=json.dumps(meta),
            step_index=1, tool_cost=0.25, metadata=meta,
        )

    tracker.update_from_compile_check(
        "c_t1",
        _resp({"compiled": True, "anti_cheat_passed": True, "matched": 2, "total_checked": 3, "all_matched": False, "compression_ratio": 2.0}),
        turn_index=1,
    )
    assert tracker.c_code == "c_t1"
    # 0/3 with higher compression MUST NOT beat 2/3
    tracker.update_from_compile_check(
        "c_t2",
        _resp({"compiled": True, "anti_cheat_passed": True, "matched": 0, "total_checked": 3, "all_matched": False, "compression_ratio": 5.0}),
        turn_index=2,
    )
    assert tracker.c_code == "c_t1"
    # Anti-cheat violation ignored
    tracker.update_from_compile_check(
        "c_t3",
        _resp({"compiled": True, "anti_cheat_passed": False, "matched": 3, "total_checked": 3, "all_matched": True, "compression_ratio": 9.0}, ok=False),
        turn_index=3,
    )
    assert tracker.c_code == "c_t1"
    # 3/3 overwrites 2/3; higher compression 3/3 overwrites lower compression 3/3
    tracker.update_from_compile_check(
        "c_t4",
        _resp({"compiled": True, "anti_cheat_passed": True, "matched": 3, "total_checked": 3, "all_matched": True, "compression_ratio": 2.0}),
        turn_index=4,
    )
    assert tracker.c_code == "c_t4"
    tracker.update_from_compile_check(
        "c_t5",
        _resp({"compiled": True, "anti_cheat_passed": True, "matched": 3, "total_checked": 3, "all_matched": True, "compression_ratio": 3.5}),
        turn_index=5,
    )
    assert tracker.c_code == "c_t5"
    # Exact tie updates to newer turn 6; compile error at turn 7 does not overwrite
    tracker.update_from_compile_check(
        "c_t6",
        _resp({"compiled": True, "anti_cheat_passed": True, "matched": 3, "total_checked": 3, "all_matched": True, "compression_ratio": 3.5}),
        turn_index=6,
    )
    assert tracker.c_code == "c_t6"
    tracker.update_from_compile_check(
        "c_t7",
        _resp({"compiled": False, "anti_cheat_passed": True}, ok=False),
        turn_index=7,
    )
    assert tracker.c_code == "c_t6"
    summary = tracker.status_summary()
    assert "compiles=yes" in summary and "3/3" in summary and "3.50x" in summary


def test_t1_f09_parse_tool_call_all_six_syntax_tiers() -> None:
    """F09.7: parse_tool_call parses all 6 syntax tiers & normalizes compact_context aliases."""
    # Tier 1: Harmony
    c1 = parse_tool_call(
        '<|channel|>commentary to=functions.inspect_binary <|constrain|>json '
        '<|message|>{"mode": "disasm", "max_lines": 80}<|call|>'
    )
    assert c1 is not None and c1.name == "inspect_binary" and c1.arguments == {"mode": "disasm", "max_lines": 80}

    # Tier 2: Gemma-4
    c2 = parse_tool_call('<|call:probe_emulate{inputs_hex:[<|"|>0102<|"|>]}<call|>')
    assert c2 is not None and c2.name == "probe_emulate" and c2.arguments == {"inputs_hex": ["0102"]}

    # Tier 3a: Qwen3-Coder <tool_call><function=...>
    c3a = parse_tool_call(
        "<tool_call><function=compile_and_check_c>"
        "<parameter=c_code>int target_fn(int x){return x;}</parameter>"
        "</function></tool_call>"
    )
    assert c3a is not None and c3a.name == "compile_and_check_c" and "return x;" in c3a.arguments["c_code"]

    # Tier 3b: <tool_call> JSON after <think>
    c3b = parse_tool_call(
        '<think>let us test</think><tool_call>{"name": "run_python_analysis", "arguments": {"script": "print(42)"}}</tool_call>'
    )
    assert c3b is not None and c3b.name == "run_python_analysis" and c3b.arguments["script"] == "print(42)"

    # Tier 4: Bare XML <function=...>
    c4 = parse_tool_call("<function=inspect_binary><parameter=mode>cfg</parameter></function>")
    assert c4 is not None and c4.name == "inspect_binary" and c4.arguments == {"mode": "cfg"}

    # Tier 5: Fenced JSON
    c5 = parse_tool_call(
        '```json\n{"name": "submit_final_c", "arguments": {"c_code": "int target_fn(void){return 0;}"}}\n```'
    )
    assert c5 is not None and c5.name == "submit_final_c"

    # Tier 6: Raw JSON + compact_context alias normalization
    c6 = parse_tool_call(
        '{"name": "compact_memory", "arguments": {"summary": "done", "facts": "k=5", "next_step": "submit"}}'
    )
    assert c6 is not None and c6.name == COMPACT_CONTEXT_TOOL_NAME
    assert c6.arguments["working_memory_summary"] == "done"
    assert c6.arguments["confirmed_facts"] == ["k=5"]
    assert c6.arguments["next_hypothesis"] == "submit"


def test_t1_f09_episode_orchestrator_zero_cu_probe_and_agentic_probe(tmp_path: Path) -> None:
    """F09.8: EpisodeOrchestrator runs both probe & agentic_re_probe at 0 CU with valid JSONL."""
    transport = _make_mock_verifier_transport()
    vclient = VerifierClient(client=httpx.Client(base_url="http://verifier.test", transport=transport))
    cfg = load_config(
        CONFIGS_DIR / "default_g4.yaml",
        overrides={
            "backend": "mock",
            "grpo.enabled": False,
            "probe.num_tasks": 1,
            "probe.samples_per_task": 1,
            "probe.candidates": [],
        },
    )
    backend = MockInferenceBackend(strategy="agentic_compact")
    orch = EpisodeOrchestrator(cfg, verifier=vclient, blue_backend=backend, red_backend=backend)

    p_dir = tmp_path / "probe_out"
    p_sum = orch.run_workflow("probe", num_tasks=1, output_dir=p_dir)
    assert p_sum["cumulative_cu_used"] == 0.0
    assert p_sum["total_episodes"] >= 1
    assert (p_dir / "probe_summary.json").is_file()
    p_lines = [ln for ln in (p_dir / "episodes.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(p_lines) >= 1 and EpisodeRecord.model_validate_json(p_lines[0]).task.task_id == "e2e_one_block"

    ag_dir = tmp_path / "ag_probe_out"
    ag_sum = orch.run_workflow("agentic_re_probe", num_tasks=1, max_concurrent_episodes=2, output_dir=ag_dir)
    assert ag_sum["cumulative_cu_used"] == 0.0
    assert ag_sum["total_episodes"] >= 1
    assert len(ag_sum["leaderboard"]) >= 1
    assert (ag_dir / "agentic_probe_summary.json").is_file()


def test_t1_f09_ci_workflow_yaml_runs_ruff_and_pytest_contract() -> None:
    """F09.9: M3 .github/workflows/ci.yml exists, parses validly, and runs both ruff & pytest."""
    assert CI_WORKFLOW_PATH.is_file(), f"Missing CI workflow at {CI_WORKFLOW_PATH}"
    doc = yaml.safe_load(CI_WORKFLOW_PATH.read_text(encoding="utf-8"))
    assert isinstance(doc, dict)
    # PyYAML 1.1 parses unquoted 'on:' as boolean True.
    assert "on" in doc or True in doc
    jobs = doc.get("jobs")
    assert isinstance(jobs, dict) and len(jobs) >= 1
    rendered = json.dumps(jobs).lower()
    assert "ruff" in rendered, "CI workflow must execute ruff"
    assert "pytest" in rendered, "CI workflow must execute pytest"


# ===========================================================================
# F10 — Opaque-Box E2E Suite Self-Integrity & Runner Contract (6 Tests)
# ===========================================================================


def test_t1_f10_run_e2e_cli_collect_only_and_report_schema(tmp_path: Path) -> None:
    """F10.1: tests.e2e.run_e2e --collect-only --tiers 1 emits valid JSON & Markdown reports."""
    mins = run_e2e_mod.TIER_MINIMUMS
    assert set(mins.keys()) == {"tier1", "tier2", "tier3", "tier4", "total"}
    assert mins["tier1"] >= 70 and mins["tier2"] >= 70 and mins["tier3"] >= 14 and mins["tier4"] >= 7
    assert mins["total"] == sum(mins[k] for k in ("tier1", "tier2", "tier3", "tier4")) >= 161
    assert [spec[0] for spec in run_e2e_mod.TIER_SPECS] == ["tier1", "tier2", "tier3", "tier4"]

    rep_json = tmp_path / "report.json"
    rep_md = tmp_path / "report.md"
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT / "src")
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "tests.e2e.run_e2e",
            "--collect-only",
            "--tiers",
            "1",
            "--report-json",
            str(rep_json),
            "--report-md",
            str(rep_md),
        ],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert proc.returncode == 0, f"run_e2e failed:\n{proc.stdout}\n{proc.stderr}"
    data = json.loads(rep_json.read_text(encoding="utf-8"))
    assert data["schema_version"] == "1.0"
    assert data["mode"] == "collect_only"
    assert data["ok"] is True
    assert len(data["tiers"]) == 1
    t1 = data["tiers"][0]
    assert (
        t1["tier"] == "tier1"
        and t1["min_required"] == mins["tier1"]
        and t1["collected"] >= t1["min_required"]
    )
    assert data["totals"]["collected"] == t1["collected"]
    md = rep_md.read_text(encoding="utf-8")
    assert "Tier 1" in md and str(t1["collected"]) in md


def test_t1_f10_conftest_marker_auto_tagging_and_strict_markers() -> None:
    """F10.2: All 6 E2E markers registered & pytest --strict-markers --collect-only exits 0."""
    registered_names = {m.split(":", 1)[0].strip() for m in e2e_conftest.E2E_MARKERS}
    assert registered_names == {"e2e", "tier1", "tier2", "tier3", "tier4", "docker"}

    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT / "src")
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-o",
            "addopts=",
            "--strict-markers",
            "--collect-only",
            "-q",
            "-m",
            "e2e and tier1",
            "tests/e2e/test_tier1_features.py",
        ],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert proc.returncode == 0, f"Collection failed:\n{proc.stdout}\n{proc.stderr}"
    assert "PytestUnknownMarkWarning" not in (proc.stdout + proc.stderr)
    node_lines = [ln for ln in proc.stdout.splitlines() if ln.strip().startswith("tests/e2e/") and "::" in ln]
    assert len(node_lines) >= 70


def test_t1_f10_colab_subprocess_firewall_blocks_run_and_popen(tmp_path: Path) -> None:
    """F10.3: Autouse 0-CU firewall blocks run/Popen/shell/wrapper colab calls without false positives."""
    colab_bin_path = "/opt/fakeuser/.local/bin/" + "colab"
    with pytest.raises(AssertionError, match=r"(?i)colab"):
        subprocess.run([colab_bin_path, "usage"], check=False)
    with pytest.raises(AssertionError, match=r"(?i)colab"):
        subprocess.run(["colab", "sessions"], check=False)
    with pytest.raises(AssertionError, match=r"(?i)colab"):
        subprocess.run([b"colab", b"usage"], check=False)
    with pytest.raises(AssertionError, match=r"(?i)colab"):
        subprocess.run("colab usage", shell=True, check=False)
    with pytest.raises(AssertionError, match=r"(?i)colab"):
        subprocess.run(["bash", "-ec", "colab usage"], check=False)
    with pytest.raises(AssertionError, match=r"(?i)colab"):
        subprocess.run(["env", "FOO=1", "colab", "usage"], check=False)
    with pytest.raises(AssertionError, match=r"(?i)colab"):
        subprocess.run(["env", "-S", "FOO=1 colab usage"], check=False)
    with pytest.raises(AssertionError, match=r"(?i)colab"):
        subprocess.run([sys.executable, "/usr/local/bin/colab"], check=False)
    with pytest.raises(AssertionError, match=r"(?i)colab"):
        subprocess.run(["env"] * 10 + ["colab", "usage"], check=False)
    with pytest.raises(AssertionError, match=r"(?i)colab"):
        subprocess.Popen(["colab", "new", "--gpu", "T4"])
    with pytest.raises(AssertionError, match=r"(?i)colab"):
        subprocess.Popen(["/bin/true"], -1, "/usr/local/bin/colab")
    with pytest.raises(AssertionError, match=r"(?i)colab"):
        subprocess.Popen(["echo hi; colab usage"], -1, None, None, None, None, None, True, True)

    # Legitimate non-colab command whose argument path contains "colab" MUST succeed!
    ok_file = tmp_path / "colab_arg_test.txt"
    ok_file.write_text("ok", encoding="utf-8")
    proc = subprocess.run(
        [sys.executable, "-c", "import sys; print(sys.argv[1])", str(ok_file)],
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert proc.returncode == 0 and str(ok_file) in proc.stdout


def test_t1_f10_helpers_require_module_and_require_attr_fail_loud() -> None:
    """F10.4: Deferred contract helpers return live symbols & raise ImportError/AttributeError (no skip)."""
    proto_mod = require_module("obf_re_rl.protocol")
    assert require_attr(proto_mod, "TimeBudgetPolicy") is protocol.TimeBudgetPolicy

    with pytest.raises(ImportError):
        require_module("obf_re_rl._nonexistent_e2e_contract_module")
    with pytest.raises(AttributeError):
        require_attr(proto_mod, "_nonexistent_e2e_contract_symbol")


def test_t1_f10_redaction_scanner_patterns_and_recursive_scan(tmp_path: Path) -> None:
    """F10.5: scan_paths_for_leaks catches all 4 leak classes & never echoes secret values."""
    assert set(FORBIDDEN_EVIDENCE_PATTERNS.keys()) == {
        "host_workspace_path",
        "colab_vm_assignment_id",
        "secret_or_api_token",
        "ephemeral_tmp_config_path",
    }

    clean_dir = tmp_path / "clean"
    clean_dir.mkdir()
    (clean_dir / "ok.json").write_text(
        json.dumps({"Authorization": "Bearer EMPTY", "model": "Qwen/Qwen3.6-35B-A3B"}),
        encoding="utf-8",
    )
    assert scan_paths_for_leaks(clean_dir) == []

    dirty_sub = tmp_path / "dirty" / "sub"
    dirty_sub.mkdir(parents=True)
    fake_tok = "ghp_" + "Z" * 32
    (dirty_sub / "a.json").write_text("/home/" + "antigravity/obf-re-rl\n", encoding="utf-8")
    (dirty_sub / "b.json").write_text("gpu-g4-s-" + "fake00-0000000000000\n", encoding="utf-8")
    (dirty_sub / "c.txt").write_text(
        "\n".join(
            [
                fake_tok,
                "hf_" + "B" * 24,
                "sk-" + "C" * 24,
                "ya29." + "D" * 20,
                "Bearer " + "E" * 24,
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    (dirty_sub / "d.log").write_text("/tmp/" + "colab_worker_1.json\n", encoding="utf-8")

    findings = scan_paths_for_leaks([tmp_path / "dirty"])
    matched_classes = {item.rsplit(":", 1)[-1] for item in findings}
    assert matched_classes == set(FORBIDDEN_EVIDENCE_PATTERNS.keys())
    assert len(findings) == 8
    # Secret text must NEVER be echoed in findings!
    assert all(fake_tok not in f for f in findings)


def test_t1_f10_zero_tmp_build_dir_leak_discipline(e2e_tmp_leak_guard: Path) -> None:
    """F10.6: Toolchain compile + cleanup (passing & failing) leaks zero build_* dirs in tempdir."""
    tmp_root = Path(tempfile.gettempdir()).resolve()
    assert tmp_root == e2e_tmp_leak_guard.resolve()
    before_builds = set(tmp_root.glob("build_*"))

    tc = get_toolchain("x86_64_clang")
    res = tc.compile_shared(ONE_BLOCK_C, ONE_BLOCK_ABI_H)
    created_dir: Path | None = None
    try:
        assert res.ok is True and res.so_path is not None and res.so_path.is_file()
        created_dir = res.build_dir
        assert created_dir is not None and created_dir.is_dir()
        assert created_dir.resolve().parent == tmp_root
    finally:
        res.cleanup()
    assert res.build_dir is None
    assert created_dir is not None and not created_dir.exists()

    bad = tc.compile_shared("uint32_t target_fn( { ;;;", ONE_BLOCK_ABI_H)
    assert bad.ok is False and bad.build_dir is None
    assert set(tmp_root.glob("build_*")) - before_builds == set()


# ===========================================================================
# F11 — Gate 3A 10-Point Local Pre-Flight & Strict CU Discipline (7 Tests)
# ===========================================================================


def test_t1_f11_colab_budget_guard_floors_caps_and_metering() -> None:
    """F11.1: ColabBudgetGuard enforces balance floor, run cap, active assignment cap & CU metering."""
    hw = HardwareProfile(
        name="g4_guard", gpu_tier="G4", vram_gb=96.0, supports_bf16=True,
        preferred_dtype="bfloat16", estimated_cu_per_hour=12.35, max_cu_budget=20.0,
    )

    # Balance below safety floor -> ComputeUnitBudgetError
    r_low, _ = make_mock_colab_cli_runner(balance_cu=4.0)
    with pytest.raises(ComputeUnitBudgetError, match="below safety floor"):
        ColabBudgetGuard(ColabCLI(runner=r_low), hw, min_balance_cu=10.0).check_before_allocate(
            estimated_minutes=5.0
        )

    # Budget exhausted -> ComputeUnitBudgetError
    r_ok, _ = make_mock_colab_cli_runner(balance_cu=2000.0)
    with pytest.raises(ComputeUnitBudgetError):
        ColabBudgetGuard(ColabCLI(runner=r_ok), hw, max_cu_budget=0.0).check_before_allocate(
            estimated_minutes=5.0
        )

    # Projected overrun -> ComputeUnitBudgetError
    with pytest.raises(ComputeUnitBudgetError, match="exceed remaining run budget"):
        ColabBudgetGuard(ColabCLI(runner=r_ok), hw, max_cu_budget=1.0).check_before_allocate(
            estimated_minutes=15.0
        )

    # Active assignments cap exceeded -> ComputeUnitBudgetError
    r_busy, _ = make_mock_colab_cli_runner(balance_cu=2000.0, active_assignments_override=1)
    with pytest.raises(ComputeUnitBudgetError, match="Active Colab assignments"):
        ColabBudgetGuard(
            ColabCLI(runner=r_busy), hw, max_cu_budget=20.0, max_active_assignments=1
        ).check_before_allocate(estimated_minutes=5.0)

    # Happy path + elapsed metering accuracy (360s = 0.1h * 12.35 = 1.235 CU)
    guard = ColabBudgetGuard(ColabCLI(runner=r_ok), hw, min_balance_cu=10.0, max_cu_budget=20.0)
    info = guard.check_before_allocate(estimated_minutes=5.0)
    assert info.current_balance == pytest.approx(2000.0)
    added = guard.record_elapsed_seconds(360.0)
    assert added == pytest.approx(1.235, abs=1e-5)
    assert guard.remaining_budget_cu == pytest.approx(18.765, abs=1e-5)


def test_t1_f11_global_cu_budget_guard_preflight_reserve_commit_release() -> None:
    """F11.2: GlobalCUBudgetGuard enforces sweep preflight, reserve/commit/release accounting."""
    r_ok, _ = make_mock_colab_cli_runner(balance_cu=2000.0)
    cli = ColabCLI(runner=r_ok)
    hw_l4 = HardwareProfile(
        name="l4_w", gpu_tier="L4", vram_gb=24.0, supports_bf16=True,
        preferred_dtype="bfloat16", estimated_cu_per_hour=2.73, max_cu_budget=10.0,
    )
    hw_g4 = HardwareProfile(
        name="g4_w", gpu_tier="G4", vram_gb=96.0, supports_bf16=True,
        preferred_dtype="bfloat16", estimated_cu_per_hour=12.35, max_cu_budget=15.0,
    )
    w1 = ConcurrentWorkerSpec(worker_id="w1", hardware=hw_l4, estimated_minutes=20.0)
    w2 = ConcurrentWorkerSpec(worker_id="w2", hardware=hw_g4, estimated_minutes=20.0)

    with pytest.raises(ComputeUnitBudgetError):
        GlobalCUBudgetGuard(max_total_cu=4.0, min_balance_cu=10.0).check_sweep_preflight(cli, [w1, w2])

    guard = GlobalCUBudgetGuard(max_total_cu=10.0, min_balance_cu=10.0)
    guard.check_sweep_preflight(cli, [w1, w2])
    guard.reserve("w1", 6.0, cli)
    assert guard.reserved_cu == pytest.approx(6.0)
    assert guard.remaining_cu == pytest.approx(4.0)

    with pytest.raises(ComputeUnitBudgetError):
        guard.reserve("w2", 5.0, cli)
    assert guard.reserved_cu == pytest.approx(6.0)

    guard.commit("w1", 1.5)
    assert guard.reserved_cu == pytest.approx(0.0)
    assert guard.spent_cu == pytest.approx(1.5)
    assert guard.remaining_cu == pytest.approx(8.5)

    guard.reserve("w3", 3.0, cli)
    guard.release("w3")
    assert guard.reserved_cu == pytest.approx(0.0)
    assert guard.spent_cu == pytest.approx(1.5)


def test_t1_f11_colab_session_guaranteed_stop_on_normal_and_exception_exit() -> None:
    """F11.3: ColabSession always executes colab stop on normal, body-error, and install-error paths."""
    hw = HardwareProfile(
        name="l4_sess", gpu_tier="L4", vram_gb=24.0, supports_bf16=True,
        preferred_dtype="bfloat16", estimated_cu_per_hour=2.73, max_cu_budget=10.0,
    )

    # Normal exit + idempotent second stop()
    runner, state = make_mock_colab_cli_runner(balance_cu=1000.0)
    cli = ColabCLI(runner=runner)
    guard = ColabBudgetGuard(cli, hw, max_cu_budget=10.0)
    with ColabSession(cli, hw, session_name="s-ok", budget_guard=guard) as sess:
        assert sess.active is True
    assert sess.active is False
    assert state.subcommands == ["usage", "new", "stop"]
    assert state.active_sessions == {}
    sess.stop()
    assert state.stopped_sessions == ["s-ok"]

    # Exception in body still invokes stop
    r_err, st_err = make_mock_colab_cli_runner(balance_cu=1000.0)
    cli_err = ColabCLI(runner=r_err)
    with pytest.raises(RuntimeError, match="boom"), ColabSession(cli_err, hw, session_name="s-boom") as s_err:
        assert s_err.active is True
        raise RuntimeError("boom")
    assert s_err.active is False
    assert "s-boom" in st_err.stopped_sessions and st_err.active_sessions == {}

    # Install failure inside start() tears down session before propagating ColabCLIError
    r_inst, st_inst = make_mock_colab_cli_runner(
        balance_cu=1000.0,
        install_hook=lambda rec, _st: subprocess.CompletedProcess(
            ["colab", "install"], 1, stdout="", stderr="pip failed"
        ),
    )
    cli_inst = ColabCLI(runner=r_inst)
    with pytest.raises(ColabCLIError):
        ColabSession(cli_inst, hw, session_name="s-inst", install_packages=["vllm"]).start()
    assert "s-inst" in st_inst.stopped_sessions and st_inst.active_sessions == {}


def test_t1_f11_parse_colab_usage_gpu_flags_and_safe_dtype() -> None:
    """F11.4: parse_colab_usage, resolve_colab_gpu_flag & resolve_safe_dtype enforce GPU constraints."""
    info = parse_colab_usage(
        "Current balance: 2446.03 compute units\nUsage rate: 12.35 / hr\nActive assignments: 0\n"
    )
    assert info.current_balance == pytest.approx(2446.03)
    assert info.usage_rate_per_hour == pytest.approx(12.35)
    assert info.active_assignments == 0

    with pytest.raises(ColabCLIError):
        parse_colab_usage("completely malformed output")

    assert resolve_colab_gpu_flag("G4", high_mem=True) == ("G4", True)
    assert resolve_colab_gpu_flag("A100_80GB", high_mem=False) == ("A100", True)
    assert resolve_colab_gpu_flag("L4", high_mem=True) == ("L4", False)
    assert resolve_colab_gpu_flag("T4", high_mem=False) == ("T4", False)
    with pytest.raises(ValueError):
        resolve_colab_gpu_flag("LOCAL_CPU")

    t4 = HardwareProfile(name="t4", gpu_tier="T4", vram_gb=16.0, supports_bf16=False, preferred_dtype="float16")
    g4 = HardwareProfile(name="g4", gpu_tier="G4", vram_gb=96.0, supports_bf16=True, preferred_dtype="bfloat16")
    with pytest.raises(ValueError):
        resolve_safe_dtype("bfloat16", t4)
    assert resolve_safe_dtype("auto", t4) == "float16"
    assert resolve_safe_dtype("auto", g4) == "bfloat16"


def test_t1_f11_colab_session_fallback_gpu_and_isolated_worker_config(tmp_path: Path) -> None:
    """F11.5: ColabSession falls back G4->A100_80GB on HTTP 503 & isolates --config per worker_id."""
    runner, state = make_mock_colab_cli_runner(
        balance_cu=1500.0,
        fail_new_gpu_errors={"G4": "HTTP 503 Service Unavailable: no backend capacity"},
    )
    g4 = HardwareProfile(
        name="g4", gpu_tier="G4", vram_gb=96.0, supports_bf16=True,
        preferred_dtype="bfloat16", high_mem=True, estimated_cu_per_hour=12.35, max_cu_budget=25.0,
    )
    cli = ColabCLI(runner=runner)
    expected_cfg = isolated_worker_config_path("g4_main", config_dir=tmp_path)

    with ColabSession(
        cli,
        g4,
        session_name="s-fb",
        worker_id="g4_main",
        config_dir=tmp_path,
        fallback_gpu_tier="A100_80GB",
    ) as sess:
        assert sess.effective_gpu_tier == "A100_80GB"
        assert sess.used_fallback_gpu is True

    assert state.active_sessions == {}
    assert "s-fb" in state.stopped_sessions
    assert all(cfg == expected_cfg for cfg in state.config_paths_seen)


def test_t1_f11_build_backends_from_config_wiring_and_reuse_overrides() -> None:
    """F11.6: build_{inference,trainer}_backend_from_config wire mock/colab/noop + C2 reuse overrides."""
    # Baseline mock + noop wiring works cleanly today
    cfg_mock = load_config(
        CONFIGS_DIR / "default_g4.yaml",
        overrides={"backend": "mock", "grpo.enabled": False},
    )
    inf_mock = build_inference_backend_from_config(cfg_mock)
    trn_noop = build_trainer_backend_from_config(cfg_mock)
    assert isinstance(inf_mock, MockInferenceBackend)
    assert trn_noop.health_check()["status"] == "ok"

    # C2 dotted YAML overrides for single-G4 reuse & 503 retry must wire into Colab backends
    cfg_reuse = load_config(
        CONFIGS_DIR / "default_g4.yaml",
        overrides={
            "backend": "colab",
            "grpo.enabled": True,
            "grpo.trainer_backend": "colab_grpo",
            "colab.reuse_session_for_training": True,
            "colab.vram_release_threshold_mib": 400,
            "colab.max_503_retries": 3,
        },
    )
    assert cfg_reuse.colab.reuse_session_for_training is True
    assert cfg_reuse.colab.vram_release_threshold_mib == 400
    assert cfg_reuse.colab.max_503_retries == 3
    runner, _ = make_mock_colab_cli_runner(balance_cu=1500.0)
    cli = ColabCLI(runner=runner)
    inf_colab = build_inference_backend_from_config(cfg_reuse, cli=cli)
    trn_colab = build_trainer_backend_from_config(cfg_reuse, cli=cli)
    assert isinstance(inf_colab, ColabInferenceBackend)
    assert isinstance(trn_colab, ColabGRPOTrainer)


def test_t1_f11_colab_single_g4_in_place_reuse_api_contract() -> None:
    """F11.7: C5 ColabInferenceBackend & ColabGRPOTrainer expose single-G4 in-place reuse API."""
    runner, state = make_mock_colab_cli_runner(balance_cu=1500.0)
    hw = HardwareProfile(
        name="g4_reuse_contract",
        gpu_tier="G4",
        vram_gb=96.0,
        supports_bf16=True,
        preferred_dtype="bfloat16",
        estimated_cu_per_hour=12.35,
        max_cu_budget=20.0,
    )
    backend = ColabInferenceBackend(hw, cli=ColabCLI(runner=runner), keep_session_alive=True)
    assert state.commands == []
    assert hasattr(backend, "shared_session")
    assert callable(getattr(backend, "stop_persistent_vllm_instances", None))
    assert callable(getattr(backend, "reload_persistent_vllm_instances", None))

    sig = inspect.signature(ColabGRPOTrainer.train_step)
    assert "shared_session" in sig.parameters
    assert "inference_backend" in sig.parameters


# ===========================================================================
# F12 — Cliff-Breaking Curriculum (S0->S1->S2), DualOPSD & Blue CFG (6 Tests)
# ===========================================================================


def test_t1_f12_yaml_dotted_override_curriculum_and_held_out_refusal() -> None:
    """F12.1: YAML dotted overrides wire curriculum config and refuse final_held_out splits."""
    cfg = load_config(
        CONFIGS_DIR / "default_g4.yaml",
        overrides={
            "curriculum.enabled": True,
            "curriculum.initial_stage": "S0",
            "self_play.train_split": "train",
            "self_play.val_split": "val",
        },
    )
    assert cfg.curriculum.enabled is True
    assert cfg.curriculum.initial_stage == "S0"
    assert cfg.self_play.train_split == "train"
    assert cfg.self_play.val_split == "val"

    with pytest.raises((ValidationError, ValueError)):
        load_config(
            CONFIGS_DIR / "default_g4.yaml",
            overrides={"self_play.train_split": "final_held_out"},
        )
    with pytest.raises((ValidationError, ValueError)):
        load_config(
            CONFIGS_DIR / "default_g4.yaml",
            overrides={"self_play.val_split": "final_held_out"},
        )


def test_t1_f12_rollout_sample_privileged_reference_c_train_only_contract() -> None:
    """F12.2: C1 privileged_reference_c defaults to None, allowed on train, refused on val/held_out."""
    assert "privileged_reference_c" in RolloutSample.model_fields
    assert "segment_weighting" in RolloutBatch.model_fields

    default_sample = RolloutSample(
        sample_id="s0", episode_id="e0", task_id="t0", role="red", group_id="g0", reward=0.5
    )
    assert default_sample.privileged_reference_c is None

    has_split_field = "split" in RolloutSample.model_fields
    train_kwargs: dict[str, Any] = {
        "sample_id": "s_tr",
        "episode_id": "e_tr",
        "task_id": "t_tr",
        "role": "red",
        "group_id": "g0",
        "reward": 0.5,
        "privileged_reference_c": ONE_BLOCK_C,
    }
    if has_split_field:
        train_kwargs["split"] = "train"
    else:
        train_kwargs["metadata"] = {"split": "train"}
    tr_sample = RolloutSample(**train_kwargs)
    assert tr_sample.privileged_reference_c == ONE_BLOCK_C

    for forbidden_split in ("val", "final_held_out"):
        bad_kwargs = dict(train_kwargs)
        if has_split_field:
            bad_kwargs["split"] = forbidden_split
        else:
            bad_kwargs["metadata"] = {"split": forbidden_split}
        with pytest.raises((ValidationError, ValueError)):
            RolloutSample(**bad_kwargs)


def test_t1_f12_parse_pass_pipeline_valid_4pass_tags_fenced_and_shorthand() -> None:
    """F12.3: parse_pass_pipeline parses <obf_pipeline>, fenced shorthand, & rejects prose."""
    tagged = (
        "<think>Designing balanced 4-pass schedule.</think>\n"
        "<obf_pipeline>\n"
        '{"pipeline_stage": "optimizer_last", "seed": 42, "passes": ['
        '{"name": "mba_sub", "params": {"prob": 0.8, "depth": 1}},'
        '{"name": "const_enc", "params": {"prob": 0.9, "steps": 2}},'
        '{"name": "bcf", "params": {"prob": 0.5, "junk": 6}},'
        '{"name": "cff", "params": {"prob": 1.0, "split_straight": 1}}'
        "]}\n"
        "</obf_pipeline>"
    )
    spec = parse_pass_pipeline(tagged)
    assert spec is not None and len(spec.passes) == 4 and spec.seed == 42
    pipe_str, env_vars = llvm_passes.serialize_pass_pipeline(spec)
    for name in ("mba_sub", "const_enc", "bcf", "cff"):
        assert name in pipe_str
    assert env_vars["OBF_PASS_STAGE"] == "optimizer_last"

    fenced = '```json\n{"passes": ["mba_sub", "const_enc", "bcf", "cff"]}\n```'
    spec2 = parse_pass_pipeline(fenced)
    assert spec2 is not None and [p.name for p in spec2.passes] == ["mba_sub", "const_enc", "bcf", "cff"]
    llvm_passes.serialize_pass_pipeline(spec2)

    assert parse_pass_pipeline("No obfuscation schedule here, just plain prose.") is None


def test_t1_f12_parse_pass_pipeline_8pass_v03_regions_and_12steps_contract() -> None:
    """F12.4: parse_pass_pipeline & serialize_pass_pipeline handle 12-step 8-pass dual_stage schedules."""
    assert llvm_passes.MAX_PIPELINE_STEPS >= 12
    expected_8 = {"mba_sub", "const_enc", "bcf", "cff", "ind_br", "bb_split", "inst_sub", "opaque_loop"}
    assert expected_8 <= set(OBF_PASS_REGISTRY.list_names())

    payload = {
        "pipeline_stage": "dual_stage",
        "seed": 123,
        "passes": [
            {"name": "inst_sub", "stage": "pre_o2", "region": "all", "params": {"prob": 0.7}},
            {"name": "mba_sub", "stage": "pre_o2", "region": "loops_only", "params": {"prob": 0.6}},
            {"name": "bb_split", "stage": "optimizer_last", "region": "non_loop", "params": {"prob": 0.6}},
            {"name": "const_enc", "stage": "optimizer_last", "region": "entry_only", "params": {"prob": 0.8}},
            {"name": "bcf", "stage": "optimizer_last", "region": "all", "params": {"prob": 0.4, "junk": 4}},
            {"name": "opaque_loop", "stage": "optimizer_last", "region": "non_loop", "params": {"prob": 0.4}},
            {"name": "cff", "stage": "optimizer_last", "region": "all", "params": {"prob": 1.0}},
            {"name": "ind_br", "stage": "optimizer_last", "region": "all", "params": {"prob": 0.8}},
            {"name": "mba_sub", "stage": "optimizer_last", "region": "all", "params": {"prob": 0.4}},
            {"name": "const_enc", "stage": "optimizer_last", "region": "all", "params": {"prob": 0.5}},
            {"name": "inst_sub", "stage": "optimizer_last", "region": "all", "params": {"prob": 0.5}},
            {"name": "bcf", "stage": "optimizer_last", "region": "non_loop", "params": {"prob": 0.3}},
        ],
    }
    spec = parse_pass_pipeline(f"<obf_pipeline>{json.dumps(payload)}</obf_pipeline>")
    assert spec is not None and len(spec.passes) == 12
    assert spec.pipeline_stage == "dual_stage"
    pipe_str, env_vars = llvm_passes.serialize_pass_pipeline(spec)
    pre_steps = [s for s in env_vars.get("OBF_PASS_PIPELINE_PRE_O2", "").split(",") if s]
    post_steps = [s for s in env_vars.get("OBF_PASS_PIPELINE", "").split(",") if s]
    assert len(pre_steps) == 2 and len(post_steps) == 10
    assert len(pre_steps) + len(post_steps) == 12
    assert "pre_o2=" in pipe_str and "optimizer_last=" in pipe_str
    assert env_vars["OBF_PASS_STAGE"] == "dual_stage"


def test_t1_f12_blue_cfg_profile_prompt_injection_contract() -> None:
    """F12.5: Blue pass-pipeline prompt injects <cfg_profile> telemetry from TargetFunctionSpec."""
    assert "cfg_profile" in TargetFunctionSpec.model_fields
    task = _make_synthetic_task().model_copy(
        update={
            "cfg_profile": {
                "num_basic_blocks": 14,
                "num_loops": 2,
                "branch_count": 9,
                "int_arith_ops": 41,
            }
        }
    )
    mspec = ModelSpec(model_id="Qwen/Qwen3-Coder-30B-A3B-Instruct", prompt_strategy="qwen3_coder")
    strat = get_prompt_strategy(mspec)
    msgs = strat.build_blue_pass_pipeline_messages(task, mspec)
    joined = "\n".join(str(m.get("content", "")) for m in msgs)
    assert "<cfg_profile>" in joined and "</cfg_profile>" in joined
    assert "14" in joined or "num_basic_blocks" in joined


def test_t1_f12_curriculum_stage_promotion_ladder_contract() -> None:
    """F12.6: CurriculumConfig models monotonic S0->S1->S2 difficulty & promotion thresholds."""
    curr_cls = require_attr(config_mod, "CurriculumConfig")
    stage_cls = require_attr(config_mod, "CurriculumStageConfig")

    curr = curr_cls()
    stages = list(curr.stages)
    assert len(stages) == 3, "Default CurriculumConfig must define S0, S1, S2 stages"
    by_stage = {s.stage: s for s in stages}
    assert set(by_stage) == {"S0", "S1", "S2"}
    assert by_stage["S0"].perturbation_enabled is False
    assert by_stage["S1"].perturbation_enabled is True
    assert by_stage["S2"].perturbation_enabled is True
    assert by_stage["S0"].perturbation_max_edits <= by_stage["S1"].perturbation_max_edits <= by_stage["S2"].perturbation_max_edits
    assert isinstance(by_stage["S0"], stage_cls)
    assert 0.0 < by_stage["S0"].promote_pass_at_1 <= 1.0


# ===========================================================================
# F13 — Dual-Monster PSRO/PFSP Co-Evolution & 2xL4 Off-Policy TIS (6 Tests)
# ===========================================================================


def test_t1_f13_mock_rl_trainer_checkpoint_arch_manifest_and_hof(tmp_path: Path) -> None:
    """F13.1: MockRLTrainer filters DAPO zero-variance groups & persists HoF + arch_mods_manifest."""
    trainer = MockRLTrainer(checkpoint_root=tmp_path / "ckpts")
    batch = RolloutBatch(
        batch_id="b_hof",
        step=2,
        role="red",
        algorithm="gspo",
        filter_zero_variance_groups=True,
        hall_of_fame_snapshot=True,
        model=ModelSpec(
            model_id="Qwen/Qwen3.6-35B-A3B",
            arch_mods=[ArchModSpec(name="special_tokens_resize", params={"tokens": ["<x>"]})],
        ),
        samples=[
            RolloutSample(sample_id="s1", episode_id="e1", task_id="t1", role="red", group_id="g1", reward=1.0),
            RolloutSample(sample_id="s2", episode_id="e2", task_id="t1", role="red", group_id="g1", reward=-1.0),
            RolloutSample(sample_id="s3", episode_id="e3", task_id="t2", role="red", group_id="g2", reward=0.5),
            RolloutSample(sample_id="s4", episode_id="e4", task_id="t2", role="red", group_id="g2", reward=0.5),
        ],
    )
    res = trainer.train_step(batch)
    assert res.estimated_cu_used == 0.0
    assert res.importance_sampling_level == "sequence"
    assert res.eps_low == pytest.approx(3e-4)
    assert res.eps_high == pytest.approx(4e-4)
    assert res.metrics["dropped_zero_variance_samples"] == pytest.approx(2.0)
    assert res.metrics["num_samples"] == pytest.approx(2.0)
    assert res.checkpoint_path is not None

    ckpt = Path(res.checkpoint_path)
    cfg_json = json.loads((ckpt / "adapter_config.json").read_text(encoding="utf-8"))
    assert cfg_json["hall_of_fame_snapshot"] is True
    manifest = load_arch_mod_manifest(ckpt)
    assert manifest is not None and manifest.specs[0].name == "special_tokens_resize"


def test_t1_f13_episode_orchestrator_agentic_self_play_coupled_zero_cu(tmp_path: Path) -> None:
    """F13.2: EpisodeOrchestrator runs coupled Blue/Red agentic_self_play with HoF & segments at 0 CU."""
    transport = _make_mock_verifier_transport()
    vclient = VerifierClient(client=httpx.Client(base_url="http://verifier.test", transport=transport))
    cfg = load_config(
        CONFIGS_DIR / "default_g4.yaml",
        overrides={
            "backend": "mock",
            "grpo.enabled": True,
            "grpo.trainer_backend": "mock",
            "grpo.checkpoint_dir": str(tmp_path / "ckpts"),
            "grpo.hall_of_fame_every_steps": 1,
        },
    )
    backend = MockInferenceBackend(strategy="agentic_compact")
    trainer = MockRLTrainer(checkpoint_root=tmp_path / "ckpts")
    orch = EpisodeOrchestrator(
        cfg, verifier=vclient, blue_backend=backend, red_backend=backend, trainer=trainer
    )

    summary = orch.run_agentic_self_play(
        num_steps=1,
        tasks_per_step=1,
        group_size=2,
        blue_mode="pass_pipeline",
        max_concurrent_episodes=2,
        output_dir=tmp_path / "sp_out",
    )
    assert summary["workflow"] == "agentic_self_play"
    assert summary["steps_completed"] == 1
    assert summary["total_episodes"] == 2
    assert summary["train_steps_completed"] == 2
    assert summary["cumulative_cu_used"] == 0.0

    assert len(trainer.recorded_batches) == 2
    assert {b.role for b in trainer.recorded_batches} == {"blue", "red"}
    red_batch = next(b for b in trainer.recorded_batches if b.role == "red")
    assert all(len(s.metadata.get("trajectory_segments") or []) >= 2 for s in red_batch.samples)
    for role in ("blue", "red"):
        ckpt = tmp_path / "ckpts" / f"{role}_step_0"
        assert (ckpt / "adapter_config.json").is_file()
        assert json.loads((ckpt / "adapter_config.json").read_text(encoding="utf-8"))["hall_of_fame_snapshot"] is True


def test_t1_f13_concurrent_probe_sweep_four_workers_isolated_configs(tmp_path: Path) -> None:
    """F13.3: run_concurrent_probe_sweep isolates 4 workers with disjoint --config files & 0 active."""
    runner, state = make_mock_colab_cli_runner(balance_cu=2000.0)
    tiers = [
        ("w1_t4", "T4", 16.0, False, "float16", 1.32),
        ("w2_l4a", "L4", 24.0, True, "bfloat16", 2.73),
        ("w3_l4b", "L4", 24.0, True, "bfloat16", 2.73),
        ("w4_g4", "G4", 96.0, True, "bfloat16", 12.35),
    ]
    workers = [
        ConcurrentWorkerSpec(
            worker_id=wid,
            hardware=HardwareProfile(
                name=wid, gpu_tier=gpu, vram_gb=vram, supports_bf16=bf16,
                preferred_dtype=dtype, estimated_cu_per_hour=rate, max_cu_budget=10.0,
            ),
            estimated_minutes=10.0,
        )
        for wid, gpu, vram, bf16, dtype, rate in tiers
    ]

    sweep = run_concurrent_probe_sweep(
        workers,
        worker_fn=lambda spec, cli, sess: {
            "worker": spec.worker_id,
            "session": sess.session_name if sess else "",
            "cfg": cli.config_path or "",
        },
        max_total_cu=15.0,
        min_balance_cu=10.0,
        max_workers=4,
        config_dir=tmp_path,
        cli_factory=lambda _wid, cfg_p: ColabCLI(config_path=cfg_p, runner=runner),
    )
    assert sweep.workers_succeeded == 4 and sweep.workers_failed == 0
    assert len({r.config_path for r in sweep.results}) == 4
    for r in sweep.results:
        assert f"colab_worker_{r.worker_id}.json" in r.config_path
    assert state.active_sessions == {}
    assert sweep.total_cu_used <= 15.0


def test_t1_f13_concurrent_probe_sweep_http_412_serial_deferral(tmp_path: Path) -> None:
    """F13.4: HTTP 412 concurrency cap defers overflow workers cleanly into Wave-2 serial execution."""
    runner, state = make_mock_colab_cli_runner(balance_cu=2000.0, max_concurrent_sessions=2)
    hw_l4 = HardwareProfile(
        name="l4", gpu_tier="L4", vram_gb=24.0, supports_bf16=True,
        preferred_dtype="bfloat16", estimated_cu_per_hour=2.73, max_cu_budget=10.0,
    )
    workers = [
        ConcurrentWorkerSpec(worker_id=f"w{i}", hardware=hw_l4, estimated_minutes=5.0)
        for i in range(4)
    ]

    def _slow_worker(spec: ConcurrentWorkerSpec, cli: ColabCLI, sess: Any) -> dict[str, str]:
        time.sleep(0.06)
        return {
            "worker": spec.worker_id,
            "cfg": cli.config_path or "",
            "sess": sess.session_name if sess else "",
        }

    sweep = run_concurrent_probe_sweep(
        workers,
        worker_fn=_slow_worker,
        max_total_cu=15.0,
        min_balance_cu=10.0,
        max_workers=4,
        config_dir=tmp_path,
        cli_factory=lambda _wid, cfg_p: ColabCLI(config_path=cfg_p, runner=runner),
    )
    assert sweep.serialized_fallback_triggered is True
    assert sweep.workers_succeeded == 4 and sweep.workers_failed == 0
    assert any(r.serialized_fallback for r in sweep.results)
    assert state.active_sessions == {}


def test_t1_f13_mock_inference_backend_concurrent_peak_and_strategies() -> None:
    """F13.5: MockInferenceBackend concurrent peak tracking, agentic/compact strategies & fold JSON."""
    m_spec = ModelSpec(model_id="mock/red")
    be_peak = MockInferenceBackend(strategy="agentic", per_turn_delay_sec=0.05)
    reqs = [
        InferenceRequest(
            request_id=f"r{i}", task_id="t", role="red", model=m_spec,
            messages=[{"role": "user", "content": "reverse target_fn"}],
            metadata={"agentic": True},
        )
        for i in range(6)
    ]
    resps = asyncio.run(be_peak.agenerate_batch(reqs))
    assert len(resps) == 6
    assert be_peak.concurrent_in_flight_peak >= 4
    assert be_peak.health_check()["concurrent_in_flight_peak"] == be_peak.concurrent_in_flight_peak

    # agentic strategy: Blue emits valid <obf_pipeline>; Red turns 0/1/2 emit inspect -> python -> submit
    be_ag = MockInferenceBackend(strategy="agentic")
    blue_r = be_ag.generate(
        InferenceRequest(
            request_id="b0", task_id="t", role="blue", model=m_spec,
            messages=[{"role": "user", "content": "Emit <obf_pipeline> JSON schedule"}],
        )
    )
    assert parse_pass_pipeline(blue_r.completions[0]) is not None

    turn0 = be_ag.generate(
        InferenceRequest(
            request_id="rt0", task_id="t", role="red", model=m_spec,
            messages=[{"role": "user", "content": "start"}],
            metadata={"agentic": True},
        )
    )
    c0 = parse_tool_call(turn0.completions[0])
    assert c0 is not None and c0.name == "inspect_binary"

    # agentic_compact strategy emits compact_context on turn 1
    be_cmp = MockInferenceBackend(strategy="agentic_compact")
    turn1 = be_cmp.generate(
        InferenceRequest(
            request_id="rc1", task_id="t", role="red", model=m_spec,
            messages=[
                {"role": "user", "content": "start"},
                {"role": "assistant", "content": "inspect"},
                {"role": "user", "content": "<tool_response>ok</tool_response>"},
            ],
            metadata={"agentic": True},
        )
    )
    c1 = parse_tool_call(turn1.completions[0])
    assert c1 is not None and c1.name == COMPACT_CONTEXT_TOOL_NAME

    # compaction_fold metadata returns structured working memory JSON
    fold = be_cmp.generate(
        InferenceRequest(
            request_id="rf", task_id="t", role="red", model=m_spec,
            messages=[{"role": "user", "content": "fold context"}],
            metadata={"compaction_fold": True},
        )
    )
    fold_obj = json.loads(fold.completions[0])
    assert {"working_memory_summary", "confirmed_facts", "next_hypothesis"} <= set(fold_obj)


def test_t1_f13_off_policy_tis_truncation_contract() -> None:
    """F13.6: M3 Off-Policy TIS ratio truncation caps extreme L4 rollout ratio strictly at <= C_TIS."""
    sig = inspect.signature(grpo_step_mod.compute_rl_policy_loss)
    has_loss_tis = any(
        p in sig.parameters for p in ("rollout_lp", "behavior_lp", "tis_clip", "c_tis", "tis_cap")
    )
    tis_helper = getattr(grpo_step_mod, "compute_tis_weights", None)
    assert has_loss_tis or callable(tis_helper), (
        "M3 Off-Policy TIS API missing from grpo_step.py (expected rollout_lp/tis_clip or compute_tis_weights)"
    )

    mask = torch.tensor([[0, 1, 1, 1]], dtype=torch.long)
    # new_lp - rollout_lp = +5.0 -> exp(5.0) = 148.41 >> C_TIS = 2.0
    rollout_lp = torch.tensor([[0.0, -7.0, -7.0, -7.0]], dtype=torch.float32)
    old_lp = torch.tensor([[0.0, -2.0, -2.0, -2.0]], dtype=torch.float32)
    new_lp = torch.tensor([[0.0, -2.0, -2.0, -2.0]], dtype=torch.float32, requires_grad=True)

    if callable(tis_helper):
        w = tis_helper(old_lp, rollout_lp, mask, c_tis=2.0)
        assert float(w.max().item()) <= 2.0 + 1e-6
        assert torch.isfinite(w).all()
    else:
        kwargs: dict[str, Any] = {"algorithm": "gspo", "kl_coef": 0.0}
        for lp_key in ("rollout_lp", "behavior_lp"):
            if lp_key in sig.parameters:
                kwargs[lp_key] = rollout_lp
                break
        for clip_key in ("tis_clip", "c_tis", "tis_cap"):
            if clip_key in sig.parameters:
                kwargs[clip_key] = 2.0
                break
        loss, stats = grpo_step_mod.compute_rl_policy_loss(
            new_lp, old_lp, old_lp.clone(), mask, advantage=1.0, **kwargs
        )
        loss.backward()
        assert torch.isfinite(loss) and new_lp.grad is not None and torch.isfinite(new_lp.grad).all()
        # With C_TIS=2.0, adv=1.0, ratio_old=1.0, effective objective magnitude is strictly bounded by <= 2.0
        assert abs(float(loss.item())) <= 2.0 + 1e-3, f"TIS failed to cap ratio <= 2.0: loss={loss}, stats={stats}"


# ===========================================================================
# F14 — Blind final_held_out Gauntlet, Metric Segregation & Hygiene (6 Tests)
# ===========================================================================


def test_t1_f14_segregated_eval_metric_schema_contract() -> None:
    """F14.1: _summarize_probe_metrics strictly separates full_pass_at_1, compile_rate & compression."""
    syn_task = _make_synthetic_task()
    red_model = ModelSpec(model_id="monster-red")

    def _rec(
        eid: str,
        *,
        compiled: bool,
        passed: bool,
        tests_passed: int,
        comp: float | None,
        fail_cat: str = "none",
    ) -> EpisodeRecord:
        ver = VerificationResult(
            task_id=syn_task.task_id,
            stage="deobfuscation",
            passed=passed,
            compiled=compiled,
            functional_equivalence=passed,
            failure_category=fail_cat,  # type: ignore[arg-type]
            tests_passed=tests_passed,
            tests_total=16,
            compression_ratio=comp,
        )
        rew = RewardBreakdown(role="red", total_reward=0.8 if passed else -1.0, sla_passed=passed)
        return EpisodeRecord(
            episode_id=eid,
            step=0,
            task=syn_task,
            red_model=red_model,
            red_verification=ver,
            red_reward=rew,
        )

    recs = [
        _rec("e1", compiled=True, passed=True, tests_passed=16, comp=3.0),
        _rec("e2", compiled=True, passed=False, tests_passed=8, comp=12.0, fail_cat="functional_mismatch"),
        _rec("e3", compiled=False, passed=False, tests_passed=0, comp=None, fail_cat="compile_error"),
    ]
    metrics = _summarize_probe_metrics("monster-red", "red", recs)
    assert metrics["full_pass_at_1"] == pytest.approx(1.0 / 3.0, abs=1e-3)
    assert metrics["compile_rate"] == pytest.approx(2.0 / 3.0, abs=1e-3)
    assert metrics["mean_text_compression_passing"] == pytest.approx(3.0, abs=1e-3)
    assert metrics["mean_text_compression_compiling"] == pytest.approx(7.5, abs=1e-3)
    assert "timeout_rate" in metrics and "tool_error_rate" in metrics


def test_t1_f14_held_out_lockfile_cryptographic_sha256_integrity() -> None:
    """F14.2: held_out_lock.json cryptographic SHA-256 matches held_out_manifest.yaml verbatim."""
    corpus_dir = PACKAGE_DIR / "corpus"
    manifest_path = corpus_dir / "held_out_manifest.yaml"
    lock_path = corpus_dir / "held_out_lock.json"
    assert manifest_path.is_file(), f"Missing {manifest_path}"
    assert lock_path.is_file(), f"Missing {lock_path}"

    actual_sha = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    lock_data = json.loads(lock_path.read_text(encoding="utf-8"))
    assert isinstance(lock_data, dict)
    stored_hashes = [
        str(v)
        for v in lock_data.values()
        if isinstance(v, str) and len(v) == 64 and all(c in "0123456789abcdef" for c in v.lower())
    ]
    assert actual_sha in [h.lower() for h in stored_hashes], (
        f"held_out_lock.json SHA-256 mismatch: expected {actual_sha}, got {lock_data}"
    )


def test_t1_f14_docs_evidence_zero_leak_redaction_audit_contract() -> None:
    """F14.3: M3 docs/evidence/ exists with redacted JSON + MD artifacts and 0 leak findings."""
    assert EVIDENCE_DIR.is_dir(), f"Missing redacted evidence archive at {EVIDENCE_DIR}"
    all_files = [p for p in sorted(EVIDENCE_DIR.rglob("*")) if p.is_file()]
    assert any(p.suffix == ".json" for p in all_files), "docs/evidence/ must contain JSON evidence artifacts"
    assert any(p.suffix == ".md" for p in all_files), "docs/evidence/ must contain Markdown ledger/summary"
    leaks = scan_paths_for_leaks([EVIDENCE_DIR])
    assert leaks == [], f"Unredacted paths/VM IDs/secrets found in docs/evidence/: {leaks}"


def test_t1_f14_scoring_docstring_and_non_sla_cu_disclaimer_contract() -> None:
    """F14.4: scoring.py docstring matches verbatim agentic formulas & docs carry non-SLA CU disclaimer."""
    doc = scoring.__doc__ or ""
    assert "0.60" in doc and "0.25" in doc and "0.15" in doc, (
        "scoring.py module docstring must document verbatim agentic Red formula (0.60 + 0.25*Q_comp + 0.15*E_time)"
    )
    assert "0.55" in doc and "0.20" in doc, (
        "scoring.py module docstring must document verbatim coupled Blue formula (0.25*R_solo + 0.55*R_adv + 0.20*anti_tool)"
    )

    disclaimer_re = re.compile(
        r"(?i)(?:not\s+(?:a\s+|an\s+|fixed\s+|google\s+)*sla|point-in-time|account[- /]+(?:and[- /]+)?date[- ]specific|observed\b.*\bnot\b.*\bguarantee)"
    )
    for rel in (REPO_ROOT / "README.md", DOCS_DIR / "probe_results.md"):
        text = rel.read_text(encoding="utf-8")
        assert disclaimer_re.search(text), f"{rel.name} must explicitly label CU/hr rates as non-SLA observations"


def test_t1_f14_ood_o3_os_compilation_and_flag_guard_contract(tmp_path: Path) -> None:
    """F14.5: Untrusted -O3/-Os blocked by anti-cheat while OOD eval -O2/-O3/-Os match bit-identically."""
    tc = get_toolchain("x86_64_clang")
    for flag in ("-O3", "-Os"):
        blocked = tc.compile_shared(ONE_BLOCK_C, ONE_BLOCK_ABI_H, extra_flags=[flag])
        assert blocked.ok is False and blocked.category == "anti_cheat"

    # Compile ONE_BLOCK_C under -O2, -O3, -Os for OOD evaluation and verify bit-exact outputs.
    clang = find_tool("clang", "OBF_RE_RL_CLANG")
    cand_c = tmp_path / "cand.c"
    abi_h = tmp_path / "abi.h"
    exports = tmp_path / "exports.map"
    cand_c.write_text(ONE_BLOCK_C, encoding="utf-8")
    abi_h.write_text(ONE_BLOCK_ABI_H, encoding="utf-8")
    exports.write_text("{ global: target_fn; local: *; };\n", encoding="ascii")

    runner = build_runner(ONE_BLOCK_ABI_H, ONE_BLOCK_DRIVER_C, sanitize=False)
    sbx = get_sandbox()
    inputs = [bytes((i * 13 + j) & 0xFF for j in range(8)) for i in range(8)]

    outputs_by_opt: dict[str, list[bytes]] = {}
    for opt in ("-O2", "-O3", "-Os"):
        so_path = tmp_path / f"cand_{opt.lstrip('-')}.so"
        flags = [opt if f == "-O2" else f for f in BASE_FLAGS]
        cmd = [
            clang,
            *flags,
            "-I",
            str(tmp_path),
            "-o",
            str(so_path),
            str(cand_c),
            *LINK_FLAGS,
            f"-Wl,--version-script={exports}",
        ]
        proc = run_tool(cmd, cwd=tmp_path)
        assert proc.returncode == 0 and so_path.is_file(), proc.stderr
        run_res = sbx.run(so_path, runner, inputs, timeout=5.0)
        assert run_res.ok and len(run_res.outputs) == 8
        outputs_by_opt[opt] = run_res.outputs

    assert outputs_by_opt["-O3"] == outputs_by_opt["-O2"]
    assert outputs_by_opt["-Os"] == outputs_by_opt["-O2"]


def test_t1_f14_public_configs_and_docs_zero_secret_and_vm_id_hygiene() -> None:
    """F14.6: Public configs/, docs/, and README.md contain zero API tokens or live Colab VM IDs."""
    public_patterns = {
        "colab_vm_assignment_id": FORBIDDEN_EVIDENCE_PATTERNS["colab_vm_assignment_id"],
        "secret_or_api_token": FORBIDDEN_EVIDENCE_PATTERNS["secret_or_api_token"],
    }
    leaks = scan_paths_for_leaks(
        [CONFIGS_DIR, DOCS_DIR, REPO_ROOT / "README.md"],
        patterns=public_patterns,
    )
    assert leaks == [], f"Secret tokens or live Colab VM IDs found in public repo files: {leaks}"
