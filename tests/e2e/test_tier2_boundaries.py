"""Tier 2 Opaque-Box Boundary, Corner, Extreme & Failure-Path E2E Tests (``F01``–``F15``).

Complements Tier 1 happy-path tests with 90 genuinely distinct boundary,
degenerate, extreme-input, concurrency/TSan stress, sandbox-escape, compaction,
numerical/gradient, cloud-failure, and 3-mode toolchain corner tests covering
ALL 15 features ``F01``–``F15`` (hard minimum ``75``, zero count-padding
parametrization, zero ``pytest.skip`` / ``pytest.xfail``, zero
``@pytest.mark.asyncio``, 0.00 CU).

Top-level imports reference ONLY baseline ``b3147b3`` + landed M1 modules.
Unimplemented M2/M3 symbols are imported inside test bodies via
``require_module`` / ``require_attr`` so ``pytest --strict-markers
--collect-only`` always exits ``0`` and missing contracts genuinely FAIL.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import inspect
import json
import math
import os
import re
import shutil
import struct
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from types import SimpleNamespace
from typing import Any, get_args

import httpx
import pytest
import torch
import torch.nn as nn
from fastapi.testclient import TestClient
from pydantic import ValidationError
from tests.e2e.helpers import (
    ANTICHEAT_EXPLOITS,
    CONFIGS_DIR,
    ONE_BLOCK_ABI_H,
    ONE_BLOCK_C,
    ONE_BLOCK_DRIVER_C,
    PACKAGE_DIR,
    RECURSIVE_ABI_H,
    RECURSIVE_C,
    RECURSIVE_DRIVER_C,
    RECURSIVE_RAW_FN_C,
    SANDBOX_ESCAPE_PAYLOADS,
    SRC_DIR,
    TABLE_HEAVY_ABI_H,
    TABLE_HEAVY_C,
    MockChatTokenizer,
    ToyCausalLM,
    ToyMoECausalLM,
    ToyPeftWrapper,
    compile_and_run_tsan,
    make_mock_colab_cli_runner,
    require_attr,
    require_module,
)

from obf_re_rl import corpus, protocol
from obf_re_rl.cloud import colab_backend as colab_backend_mod
from obf_re_rl.cloud.arch_mods import apply_arch_mods
from obf_re_rl.cloud.base import CloudBackendError, ColabCLIError, ComputeUnitBudgetError
from obf_re_rl.cloud.colab_backend import (
    ColabBudgetGuard,
    ColabCLI,
    ColabGRPOTrainer,
    ColabInferenceBackend,
    ColabSession,
    ConcurrentWorkerSpec,
    GlobalCUBudgetGuard,
    is_concurrency_limit_error,
    isolated_worker_config_path,
    resolve_colab_gpu_flag,
    resolve_safe_dtype,
    run_concurrent_probe_sweep,
)
from obf_re_rl.cloud.mock_backend import MockInferenceBackend
from obf_re_rl.cloud.openai_compat import OpenAICompatBackend
from obf_re_rl.cloud.remote_worker import grpo_step as grpo_step_mod
from obf_re_rl.cloud.remote_worker.probe_model import run_proxy_vllm_batch, sanitize_vllm_kwargs
from obf_re_rl.cloud.remote_worker.serve_vllm import (
    build_vllm_command,
    plan_single_gpu_instances,
)
from obf_re_rl.corpus import perturb, slicer
from obf_re_rl.orchestrator import loop as loop_mod
from obf_re_rl.orchestrator.agent_harness import (
    AgentContextManager,
    AgentEpisodeSpec,
    AsyncInferenceDispatcher,
    AsyncREAgentRunner,
    AsyncVerifierClient,
    BestDraftTracker,
)
from obf_re_rl.orchestrator.config import (
    AgenticConfig,
    ColabBackendConfig,
    CurriculumStageConfig,
    SelfPlayConfig,
    load_config,
)
from obf_re_rl.orchestrator.loop import (
    VerifierClient,
    _summarize_probe_metrics,
    build_cli_parser,
)
from obf_re_rl.orchestrator.prompts import parse_tool_call
from obf_re_rl.protocol import (
    ArchModSpec,
    DeobfuscationSubmission,
    EpisodeRecord,
    HardwareProfile,
    InferenceRequest,
    ModelSpec,
    ObfPassStep,
    ObfuscationSubmission,
    PassPipelineSpec,
    PerturbationSpec,
    RedToolCallRequest,
    RedToolCallResponse,
    RewardBreakdown,
    RolloutBatch,
    RolloutSample,
    SampleTaskRequest,
    StartRedSessionRequest,
    StaticMetrics,
    SubmitRedSessionRequest,
    TargetFunctionSpec,
    VerificationResult,
    VerifyDeobfuscationRequest,
    VerifyObfuscationRequest,
)
from obf_re_rl.registry import OBF_PASS_REGISTRY
from obf_re_rl.verifier import cfg_profiler, diff_harness, scoring
from obf_re_rl.verifier import server as verifier_server
from obf_re_rl.verifier.compiler import MAX_SOURCE_BYTES, get_toolchain
from obf_re_rl.verifier.llvm_passes import BUILTIN_PIPELINES, serialize_pass_pipeline
from obf_re_rl.verifier.sandbox import SeccompRlimitSandbox, build_runner
from obf_re_rl.verifier.scoring import (
    AntiCheatContext,
    Verifier,
    check_bytecode_smuggling,
    check_rodata_bloat,
)

# ---------------------------------------------------------------------------
# Private E2E-B Tier 2 Helpers
# ---------------------------------------------------------------------------


def _make_one_block_task(*, task_id: str = "t2_one_block") -> TargetFunctionSpec:
    vectors = [
        struct.pack("<II", a, b)
        for a, b in (
            (0, 0),
            (1, 2),
            (0xDEADBEEF, 0xCAFEBABE),
            (0xFFFFFFFF, 0x12345678),
            (0x80000001, 0x7FFFFFFE),
            (42, 99),
        )
    ]
    return TargetFunctionSpec(
        task_id=task_id,
        project="e2e_synth",
        source_file="one_block.c",
        function_name="target_fn",
        exported_symbol="target_fn",
        abi_header=ONE_BLOCK_ABI_H,
        harness_kind="bytes",
        driver_c_code=ONE_BLOCK_DRIVER_C,
        original_c_code=ONE_BLOCK_C,
        perturbed_c_code=ONE_BLOCK_C,
        test_vectors=[
            protocol.TestVector(name=f"v{i}", kind="unit", inputs={"hex": v.hex()})
            for i, v in enumerate(vectors)
        ],
        fuzz_count=8,
        fuzz_seed=101,
    )


def _make_recursive_task(*, task_id: str = "t2_recursive") -> TargetFunctionSpec:
    vectors = [
        bytes([depth]) + struct.pack("<I", seed)
        for depth, seed in (
            (0, 0x12345678),
            (1, 0x11111111),
            (5, 0xABCDEF01),
            (10, 0xDEADBEEF),
            (15, 0xFFFFFFFF),
        )
    ]
    return TargetFunctionSpec(
        task_id=task_id,
        project="e2e_synth",
        source_file="recursive.c",
        function_name="target_fn",
        exported_symbol="target_fn",
        abi_header=RECURSIVE_ABI_H,
        harness_kind="bytes",
        driver_c_code=RECURSIVE_DRIVER_C,
        original_c_code=RECURSIVE_C,
        perturbed_c_code=RECURSIVE_C,
        test_vectors=[
            protocol.TestVector(name=f"v{i}", kind="unit", inputs={"hex": v.hex()})
            for i, v in enumerate(vectors)
        ],
        fuzz_count=8,
        fuzz_seed=202,
    )


def _extract_ir_function(ir_text: str, symbol: str) -> str:
    pat = re.compile(
        rf"define\b[^\n]*@{re.escape(symbol)}\s*\([^{{]*\{{.*?\n\}}",
        re.DOTALL,
    )
    match = pat.search(ir_text)
    assert match is not None, f"Function @{symbol} not found in emitted LLVM IR"
    return match.group(0)


def _make_non_opcode_byte_array_c(length: int) -> str:
    """Build a valid Red C candidate with a clean non-opcode uint8_t array of exact length."""
    safe_bytes = [0x01 + (i % 15) for i in range(length)]
    vals = ", ".join(f"0x{b:02x}" for b in safe_bytes)
    return (
        ONE_BLOCK_ABI_H.strip()
        + "\n\n"
        + f"static const uint8_t k_tbl[{length}] = {{{vals}}};\n"
        + "uint32_t target_fn(uint32_t a, uint32_t b) {\n"
        + f"    return a ^ b ^ (uint32_t)k_tbl[(a + b) % {length}u];\n"
        + "}\n"
    )


def _make_racy_one_block_c(*, with_expansion: bool = True) -> str:
    extra = (
        """
    volatile unsigned long long s = 0x123456789abcdef1ULL ^ (unsigned long long)a;
    for (int i = 0; i < 6; ++i) {
        s = (s ^ (s >> 13)) * 0xbf58476d1ce4e5b9ULL;
    }
    if ((s & 1ULL) == 2ULL) {
        return (uint32_t)s;
    }
"""
        if with_expansion
        else ""
    )
    return (
        ONE_BLOCK_ABI_H.strip()
        + "\n\n"
        + "static unsigned int g_unsync_counter = 0u;\n"
        + "uint32_t target_fn(uint32_t a, uint32_t b) {\n"
        + "    g_unsync_counter = g_unsync_counter + (a & 1u) + 1u;\n"
        + extra
        + "    uint32_t x = a ^ 0x9e3779b9u;\n"
        + "    uint32_t y = (b * 0x85ebca6bu) + (x >> 3);\n"
        + "    x ^= y * 0x27d4eb2du;\n"
        + "    y += (x >> 7) ^ (a << 2);\n"
        + "    if (g_unsync_counter == 0x7fffffffu) { return x ^ 1u; }\n"
        + "    return (x + y) ^ (y << 5);\n"
        + "}\n"
    )


def _start_live_red_session(
    client: TestClient,
    *,
    task_id: str = "miniz_adler32",
    max_steps: int = 8,
    probe_budget: int = 8,
    time_budget_sec: float = 60.0,
    submit_grace_sec: float = 30.0,
    session_ttl_sec: float | None = None,
    allowed_tools: list[str] | None = None,
) -> tuple[TargetFunctionSpec, dict[str, Any]]:
    samp = client.post("/v1/corpus/sample", json={"task_id": task_id})
    assert samp.status_code == 200, samp.text
    task = TargetFunctionSpec.model_validate(samp.json()["task"])
    payload: dict[str, Any] = {
        "task": task.model_dump(mode="json"),
        "max_steps": max_steps,
        "probe_budget": probe_budget,
        "time_budget_sec": time_budget_sec,
        "submit_grace_sec": submit_grace_sec,
    }
    if session_ttl_sec is not None:
        payload["session_ttl_sec"] = session_ttl_sec
    if allowed_tools is not None:
        payload["allowed_tools"] = allowed_tools
    resp = client.post("/v1/session/red/start", json=payload)
    assert resp.status_code == 200, resp.text
    return task, resp.json()


def _close_red_session_safe(client: TestClient, session_id: str, c_code: str) -> None:
    with contextlib.suppress(Exception):
        client.post(
            "/v1/session/red/submit",
            json={"session_id": session_id, "recovered_c_code": c_code},
        )


# ===========================================================================
# SECTION 1: C Targets, LLVM-18 v0.4 (9-Pass) Corners, TSan Stress & CFG (22)
# ===========================================================================


@pytest.mark.e2e
@pytest.mark.tier2
def test_t2_f01_protocol_schema_bounds_and_extra_forbid_corners() -> None:
    """T2-01 (F01): Strict extra='forbid', empty InferenceRequest & StartRedSessionRequest bounds."""
    with pytest.raises(ValidationError):
        ObfuscationSubmission(
            task_id="t1",
            c_code="int f(void){return 0;}",
            unknown_extra_field="nope",  # type: ignore[call-arg]
        )

    with pytest.raises(ValidationError):
        PassPipelineSpec(
            passes=[ObfPassStep(name="mba_sub")],
            rogue_flag=True,  # type: ignore[call-arg]
        )

    with pytest.raises(ValidationError):
        InferenceRequest(
            request_id="req_empty",
            task_id="t1",
            role="red",
            model=ModelSpec(model_id="m"),
        )

    syn_task = _make_one_block_task()
    invalid_red_session_kwargs: list[dict[str, Any]] = [
        {"max_steps": 0},
        {"max_steps": 257},
        {"probe_budget": -1},
        {"probe_budget": 257},
        {"time_budget_sec": 0.0},
        {"submit_grace_sec": -1.0},
        {"submit_grace_sec": 301.0},
        {"tool_timeout_sec": 0.0},
        {"tool_timeout_sec": 61.0},
        {"session_ttl_sec": 0.0},
    ]
    for bad_kw in invalid_red_session_kwargs:
        with pytest.raises(ValidationError):
            StartRedSessionRequest(task=syn_task, **bad_kw)

    with pytest.raises(ValidationError):
        CurriculumStageConfig(stage="S0", promote_pass_at_1=1.05)
    with pytest.raises(ValidationError):
        CurriculumStageConfig(stage="S0", promote_pass_at_1=-0.01)
    with pytest.raises(ValidationError):
        CurriculumStageConfig(stage="S1", perturbation_max_edits=-1)


@pytest.mark.e2e
@pytest.mark.tier2
def test_t2_f02_verifier_builtin_tsan_catches_racy_c_and_passes_9pass(
    e2e_tmp_leak_guard: Path,
) -> None:
    """T2-02 (F02): Live Verifier built-in TSan runner rejects racy C & passes 9-pass anti-frontier."""
    _ = e2e_tmp_leak_guard
    task = _make_one_block_task()
    verifier = Verifier()

    # 1. Racy C passes clean single-threaded diff, then gets caught by built-in TSan runner
    racy_c = _make_racy_one_block_c(with_expansion=True)
    tc_plain = get_toolchain("x86_64_clang")
    cand_comp = tc_plain.compile_shared(racy_c, task.abi_header)
    try:
        assert cand_comp.ok and cand_comp.so_path is not None
        diff_out = diff_harness.differential_test(
            task,
            cand_comp.so_path,
            racy_c,
            toolchain=tc_plain,
            sandbox=SeccompRlimitSandbox(),
            enable_sanitizers=True,
            enable_tsan=True,
            tsan_threads=4,
            tsan_reps=8,
        )
        assert diff_out.passed is False
        assert diff_out.tsan_passed is False
        assert diff_out.failure_category == "sanitizer_error"
    finally:
        cand_comp.cleanup()

    # 2. Live Verifier.verify_obfuscation with enable_tsan=True passes 9-pass anti-frontier
    pipeline_9 = BUILTIN_PIPELINES["s4_9pass_anti_frontier"].model_copy(
        update={"max_text_ratio": 32.0}
    )
    v_res = verifier.verify_obfuscation(
        VerifyObfuscationRequest(
            task=task,
            submission=ObfuscationSubmission(
                task_id=task.task_id,
                toolchain="x86_64_clang18_obfpass",
                pass_pipeline=pipeline_9,
                max_size_ratio=32.0,
                max_runtime_ratio=30.0,
            ),
            enable_sanitizers=True,
            plugin_params={"enable_tsan": True, "tsan_threads": 4, "tsan_reps": 2},
        )
    )
    assert v_res.verification.passed is True, (
        f"9-pass failed TSan verifier: {v_res.verification.failure_category} "
        f"{v_res.verification.failure_detail}"
    )
    assert v_res.verification.metadata.get("tsan_enabled") is True
    assert v_res.verification.metadata.get("tsan_passed") is True


@pytest.mark.e2e
@pytest.mark.tier2
def test_t2_f02_verifier_tsan_invalid_thread_rep_types_http_422(
    e2e_verifier_client: TestClient,
) -> None:
    """T2-03 (F02): HTTP verifier rejects bool/str tsan_threads and tsan_reps with HTTP 422."""
    task = _make_one_block_task()
    base_sub = ObfuscationSubmission(
        task_id=task.task_id,
        toolchain="x86_64_clang18_obfpass",
        pass_pipeline=BUILTIN_PIPELINES["s1_light_2pass"],
    )
    for bad_params in (
        {"enable_tsan": True, "tsan_threads": True},
        {"enable_tsan": True, "tsan_threads": "4"},
        {"enable_tsan": True, "tsan_reps": False},
        {"enable_tsan": True, "tsan_reps": "2"},
    ):
        req = VerifyObfuscationRequest(
            task=task,
            submission=base_sub,
            enable_sanitizers=True,
            plugin_params=bad_params,
        )
        resp = e2e_verifier_client.post(
            "/v1/verify/obfuscation",
            json=req.model_dump(mode="json"),
        )
        assert resp.status_code == 422, (
            f"Expected 422 for bad TSan params {bad_params}, got {resp.status_code}: {resp.text}"
        )


@pytest.mark.e2e
@pytest.mark.tier2
def test_t2_f02_sanitizer_symbol_exclusions_msan_lsan_hwasan_sancov(
    e2e_tmp_leak_guard: Path,
) -> None:
    """T2-04 (F02): ObfPassPlugin excludes msan/lsan/hwasan/sancov helpers while obfuscating target_fn."""
    _ = e2e_tmp_leak_guard
    src = (
        ONE_BLOCK_ABI_H.strip()
        + "\n\n"
        + """__attribute__((noinline)) uint32_t __msan_probe_helper(uint32_t v) {
    return (v ^ 0x55u) + 7u;
}
__attribute__((noinline)) uint32_t __lsan_probe_helper(uint32_t v) {
    return (v ^ 0x33u) + 11u;
}
__attribute__((noinline)) uint32_t __hwasan_probe_helper(uint32_t v) {
    return (v ^ 0x77u) + 13u;
}
__attribute__((noinline)) uint32_t __sancov_probe_helper(uint32_t v) {
    return (v ^ 0x99u) + 17u;
}
uint32_t target_fn(uint32_t a, uint32_t b) {
    uint32_t x = (a ^ 0x9e3779b9u) + (b * 3u);
    x = (x << 5) | (x >> 27);
    x ^= (b + 0x7f4a7c15u);
    x *= 0x27d4eb2du;
    return x ^ (x >> 15);
}
"""
    )
    pipeline = PassPipelineSpec(
        seed=505,
        passes=[
            ObfPassStep(name="bcf", params={"prob": 1.0, "junk": 4, "seed": 505}),
            ObfPassStep(
                name="cff",
                params={"prob": 1.0, "min_blocks": 2, "split_straight": 1, "seed": 506},
            ),
            ObfPassStep(name="stack_alias", params={"prob": 1.0, "slots": 8, "seed": 507}),
        ],
    )
    tc_plain = get_toolchain("x86_64_clang")
    tc_obf = get_toolchain("x86_64_clang18_obfpass")
    ok_clean, ir_clean, err_clean = tc_plain.emit_llvm_ir(src, ONE_BLOCK_ABI_H)
    assert ok_clean, err_clean
    ok_obf, ir_obf, err_obf = tc_obf.emit_llvm_ir(src, ONE_BLOCK_ABI_H, pass_pipeline=pipeline)
    assert ok_obf, err_obf

    assert "@.obf.sink" not in ir_obf
    target_ir_clean = _extract_ir_function(ir_clean, "target_fn")
    target_ir_obf = _extract_ir_function(ir_obf, "target_fn")
    assert target_ir_obf != target_ir_clean
    assert "alloca [8 x i64]" in target_ir_obf or "!obf.gen" in target_ir_obf

    for helper in (
        "__msan_probe_helper",
        "__lsan_probe_helper",
        "__hwasan_probe_helper",
        "__sancov_probe_helper",
    ):
        clean_fn = _extract_ir_function(ir_clean, helper)
        obf_fn = _extract_ir_function(ir_obf, helper)
        assert obf_fn == clean_fn, f"Sanitizer helper {helper} was unexpectedly obfuscated"
        assert "alloca [8 x i64]" not in obf_fn and "!obf.gen" not in obf_fn


@pytest.mark.e2e
@pytest.mark.tier2
def test_t2_f02_sandbox_nondeterministic_output_rc89_crash(
    e2e_tmp_leak_guard: Path,
) -> None:
    """T2-05 (F02): SeccompRlimitSandbox catches non-deterministic output across reps (rc=89)."""
    _ = e2e_tmp_leak_guard
    nondet_c = (
        ONE_BLOCK_ABI_H.strip()
        + "\n\n"
        + """static uint32_t g_seq = 0u;
uint32_t target_fn(uint32_t a, uint32_t b) {
    g_seq += 1u;
    return a ^ b ^ g_seq;
}
"""
    )
    tc = get_toolchain("x86_64_clang")
    comp = tc.compile_shared(nondet_c, ONE_BLOCK_ABI_H)
    try:
        assert comp.ok and comp.so_path is not None
        runner = build_runner(ONE_BLOCK_ABI_H, ONE_BLOCK_DRIVER_C, sanitize=False)
        sb = SeccompRlimitSandbox()
        res = sb.run(
            comp.so_path,
            runner,
            [struct.pack("<II", 7, 13)],
            threads=1,
            reps=4,
            timeout=10.0,
        )
        assert res.ok is False
        assert res.status == "crash"
        assert "non-deterministic" in res.stderr.lower() or "89" in res.stderr
    finally:
        comp.cleanup()


@pytest.mark.e2e
@pytest.mark.tier2
def test_t2_f02_tsan_8thread_stress_individual_passes_and_stack_alias(
    e2e_tmp_leak_guard: Path,
) -> None:
    """T2-06 (F02): 8-thread x 1,000-call TSan stress across bcf/cff/ind_br/opaque_loop/const_enc/stack_alias."""
    _ = e2e_tmp_leak_guard
    pipelines: list[tuple[str, PassPipelineSpec]] = [
        (
            "bcf_const_enc_v2",
            PassPipelineSpec(
                seed=601,
                passes=[
                    ObfPassStep(
                        name="const_enc",
                        params={"prob": 1.0, "steps": 2, "mode": "affine", "arg_mix": 1, "seed": 601},
                    ),
                    ObfPassStep(name="bcf", params={"prob": 0.9, "junk": 5, "seed": 602}),
                ],
            ),
        ),
        (
            "cff_ind_br_opaque_loop",
            PassPipelineSpec(
                seed=603,
                passes=[
                    ObfPassStep(
                        name="cff",
                        params={"prob": 1.0, "min_blocks": 2, "split_straight": 1, "mba_state": 1, "seed": 603},
                    ),
                    ObfPassStep(name="opaque_loop", params={"prob": 0.9, "rounds": 2, "seed": 604}),
                    ObfPassStep(name="ind_br", params={"prob": 1.0, "targets": "all", "seed": 605}),
                ],
            ),
        ),
        (
            "stack_alias_only",
            PassPipelineSpec(
                seed=606,
                passes=[
                    ObfPassStep(
                        name="stack_alias",
                        params={"prob": 1.0, "slots": 8, "decoy_reads": 2, "seed": 606},
                    ),
                ],
            ),
        ),
    ]
    for label, pipe in pipelines:
        res = compile_and_run_tsan(
            ONE_BLOCK_C,
            ONE_BLOCK_ABI_H,
            ONE_BLOCK_DRIVER_C,
            pass_pipeline=pipe,
            num_threads=8,
            calls_per_thread=1000,
        )
        assert res["compile_ok"] is True, f"{label} TSan compile failed: {res}"
        assert res["ok"] is True, f"{label} TSan stress failed: {res}"
        assert res["data_race_detected"] is False, f"{label} TSan data race: {res}"
        assert res["has_obf_sink"] is False, f"{label} leaked .obf.sink: {res['obf_symbols']}"


@pytest.mark.e2e
@pytest.mark.tier2
def test_t2_f02_tsan_8thread_stress_recursive_c_9pass(
    e2e_tmp_leak_guard: Path,
) -> None:
    """T2-07 (F02): 8-thread TSan stress on RECURSIVE_C with cff + ind_br + stack_alias + poly_mba."""
    _ = e2e_tmp_leak_guard
    pipe = PassPipelineSpec(
        seed=701,
        passes=[
            ObfPassStep(name="inst_sub", params={"prob": 0.6, "mode": "poly_mba", "seed": 701}),
            ObfPassStep(name="bcf", params={"prob": 0.5, "junk": 4, "seed": 702}),
            ObfPassStep(name="cff", params={"prob": 1.0, "min_blocks": 2, "mba_state": 1, "seed": 703}),
            ObfPassStep(name="ind_br", params={"prob": 0.8, "targets": "all", "seed": 704}),
            ObfPassStep(name="stack_alias", params={"prob": 0.8, "slots": 8, "decoy_reads": 2, "seed": 705}),
        ],
    )
    res = compile_and_run_tsan(
        RECURSIVE_C,
        RECURSIVE_ABI_H,
        RECURSIVE_DRIVER_C,
        pass_pipeline=pipe,
        num_threads=8,
        calls_per_thread=500,
    )
    assert res["compile_ok"] is True, res
    assert res["ok"] is True, f"Recursive TSan stress failed: {res}"
    assert res["data_race_detected"] is False
    assert res["has_obf_sink"] is False


@pytest.mark.e2e
@pytest.mark.tier2
def test_t2_f03_one_block_degenerate_cff_split_bbsplit_indbr_stackalias_polymba(
    e2e_tmp_leak_guard: Path,
) -> None:
    """T2-08 (F03): Degenerate 1-block C survives cff(split_straight=1)+bb_split+ind_br+stack_alias+poly_mba."""
    _ = e2e_tmp_leak_guard
    task = _make_one_block_task()
    pipe = PassPipelineSpec(
        seed=801,
        max_text_ratio=32.0,
        passes=[
            ObfPassStep(name="inst_sub", params={"prob": 0.8, "mode": "poly_mba", "seed": 801}),
            ObfPassStep(name="bb_split", params={"prob": 0.9, "max_splits": 3, "min_insts": 2, "seed": 802}),
            ObfPassStep(
                name="cff",
                params={"prob": 1.0, "min_blocks": 2, "split_straight": 1, "mba_state": 1, "seed": 803},
            ),
            ObfPassStep(name="ind_br", params={"prob": 1.0, "targets": "all", "seed": 804}),
            ObfPassStep(name="stack_alias", params={"prob": 0.9, "slots": 8, "decoy_reads": 2, "seed": 805}),
        ],
    )
    res = Verifier().verify_obfuscation(
        VerifyObfuscationRequest(
            task=task,
            submission=ObfuscationSubmission(
                task_id=task.task_id,
                toolchain="x86_64_clang18_obfpass",
                pass_pipeline=pipe,
                max_size_ratio=32.0,
                max_runtime_ratio=30.0,
            ),
            enable_sanitizers=True,
            plugin_params={"enable_tsan": True, "tsan_threads": 4, "tsan_reps": 2},
        )
    )
    assert res.verification.passed is True, res.verification.failure_detail
    assert res.verification.size_ratio is not None and res.verification.size_ratio > 1.2
    assert res.verification.metadata.get("tsan_passed") is True


@pytest.mark.e2e
@pytest.mark.tier2
def test_t2_f03_cjson_parse_hex4_degenerate_cff_bbsplit_indbr(
    e2e_verifier_client: TestClient,
    e2e_tmp_leak_guard: Path,
) -> None:
    """T2-09 (F03): Real degenerate cjson_parse_hex4 survives cff(split_straight=1)+bb_split+ind_br."""
    _ = e2e_tmp_leak_guard
    samp = e2e_verifier_client.post("/v1/corpus/sample", json={"task_id": "cjson_parse_hex4"})
    assert samp.status_code == 200, samp.text
    task = TargetFunctionSpec.model_validate(samp.json()["task"])
    pipe = PassPipelineSpec(
        seed=901,
        passes=[
            ObfPassStep(name="bb_split", params={"prob": 0.7, "max_splits": 3, "min_insts": 2, "seed": 901}),
            ObfPassStep(
                name="cff",
                params={"prob": 1.0, "min_blocks": 2, "split_straight": 1, "mba_state": 1, "seed": 902},
            ),
            ObfPassStep(name="ind_br", params={"prob": 0.9, "targets": "all", "seed": 903}),
        ],
    )
    v_resp = e2e_verifier_client.post(
        "/v1/verify/obfuscation",
        json=VerifyObfuscationRequest(
            task=task,
            submission=ObfuscationSubmission(
                task_id=task.task_id,
                toolchain="x86_64_clang18_obfpass",
                pass_pipeline=pipe,
                max_size_ratio=32.0,
                max_runtime_ratio=30.0,
            ),
            enable_sanitizers=True,
        ).model_dump(mode="json"),
    )
    assert v_resp.status_code == 200, v_resp.text
    ver = v_resp.json()["verification"]
    assert ver["passed"] is True, ver


@pytest.mark.e2e
@pytest.mark.tier2
def test_t2_f03_recursive_c_survives_cff_indbr_stackalias(
    e2e_tmp_leak_guard: Path,
) -> None:
    """T2-10 (F03): RECURSIVE_C compiles cleanly & matches clean -O2 under cff+ind_br+stack_alias."""
    _ = e2e_tmp_leak_guard
    task = _make_recursive_task()
    pipe = PassPipelineSpec(
        seed=1001,
        max_text_ratio=32.0,
        passes=[
            ObfPassStep(name="cff", params={"prob": 1.0, "min_blocks": 2, "mba_state": 1, "seed": 1001}),
            ObfPassStep(name="ind_br", params={"prob": 0.9, "targets": "all", "seed": 1002}),
            ObfPassStep(name="stack_alias", params={"prob": 0.8, "slots": 8, "decoy_reads": 2, "seed": 1003}),
        ],
    )
    res = Verifier().verify_obfuscation(
        VerifyObfuscationRequest(
            task=task,
            submission=ObfuscationSubmission(
                task_id=task.task_id,
                toolchain="x86_64_clang18_obfpass",
                pass_pipeline=pipe,
                max_size_ratio=32.0,
                max_runtime_ratio=30.0,
            ),
            enable_sanitizers=True,
        )
    )
    assert res.verification.passed is True, res.verification.failure_detail
    assert res.verification.tests_total > 0
    assert res.verification.tests_passed == res.verification.tests_total


@pytest.mark.e2e
@pytest.mark.tier2
def test_t2_f03_recursive_raw_fn_through_slicer_rename_exported_cff_indbr(
    e2e_tmp_leak_guard: Path,
) -> None:
    """T2-11 (F03/F06 M2): slicer.rename_exported handles recursive self-calls -> cff + ind_br."""
    _ = e2e_tmp_leak_guard
    renamed_body = slicer.rename_exported(RECURSIVE_RAW_FN_C, "rec_mix")
    full_c = RECURSIVE_ABI_H.strip() + "\n\n" + renamed_body
    pipe = PassPipelineSpec(
        seed=1101,
        passes=[
            ObfPassStep(name="cff", params={"prob": 1.0, "min_blocks": 2, "seed": 1101}),
            ObfPassStep(name="ind_br", params={"prob": 0.9, "targets": "all", "seed": 1102}),
        ],
    )
    tc_plain = get_toolchain("x86_64_clang")
    tc_obf = get_toolchain("x86_64_clang18_obfpass")
    orig_comp = tc_plain.compile_shared(RECURSIVE_C, RECURSIVE_ABI_H)
    obf_comp = None
    try:
        obf_comp = tc_obf.compile_shared(full_c, RECURSIVE_ABI_H, pass_pipeline=pipe)
        assert orig_comp.ok and orig_comp.so_path is not None
        assert obf_comp.ok and obf_comp.so_path is not None, (
            f"M2 rename_exported recursive C failed to compile/link: {obf_comp.stderr}"
        )
        runner = build_runner(RECURSIVE_ABI_H, RECURSIVE_DRIVER_C, sanitize=False)
        sb = SeccompRlimitSandbox()
        vecs = [bytes([d]) + struct.pack("<I", 0xCAFE0000 + d) for d in (0, 1, 6, 12)]
        r_orig = sb.run(orig_comp.so_path, runner, vecs)
        r_obf = sb.run(obf_comp.so_path, runner, vecs)
        assert r_orig.ok and r_obf.ok
        assert r_obf.outputs == r_orig.outputs
    finally:
        orig_comp.cleanup()
        if obf_comp is not None:
            obf_comp.cleanup()


@pytest.mark.e2e
@pytest.mark.tier2
def test_t2_f03_ind_br_before_cff_multiblock_graceful_skip_and_one_block(
    e2e_tmp_leak_guard: Path,
) -> None:
    """T2-12 (F03): Reversed ordering ind_br BEFORE cff skips cff cleanly on multi-block & runs on 1-block."""
    _ = e2e_tmp_leak_guard
    reversed_pipe = PassPipelineSpec(
        seed=1201,
        passes=[
            ObfPassStep(name="ind_br", params={"prob": 1.0, "targets": "all", "seed": 1201}),
            ObfPassStep(
                name="cff",
                params={"prob": 1.0, "min_blocks": 2, "split_straight": 1, "seed": 1202},
            ),
        ],
    )
    verifier = Verifier()

    # Multi-block RECURSIVE_C: ind_br takes blockaddress -> cff skips cleanly (0 crash, diff+TSan pass)
    rec_task = _make_recursive_task()
    rec_res = verifier.verify_obfuscation(
        VerifyObfuscationRequest(
            task=rec_task,
            submission=ObfuscationSubmission(
                task_id=rec_task.task_id,
                toolchain="x86_64_clang18_obfpass",
                pass_pipeline=reversed_pipe,
                max_size_ratio=32.0,
                max_runtime_ratio=30.0,
            ),
            enable_sanitizers=True,
            plugin_params={"enable_tsan": True, "tsan_threads": 4, "tsan_reps": 2},
        )
    )
    assert rec_res.verification.passed is True, (
        f"ind_br->cff failed on multi-block recursive C: {rec_res.verification.failure_detail}"
    )

    # 1-block ONE_BLOCK_C: ind_br has 0 branches -> cff(split_straight=1) flattens cleanly
    one_task = _make_one_block_task()
    one_res = verifier.verify_obfuscation(
        VerifyObfuscationRequest(
            task=one_task,
            submission=ObfuscationSubmission(
                task_id=one_task.task_id,
                toolchain="x86_64_clang18_obfpass",
                pass_pipeline=reversed_pipe,
                max_size_ratio=32.0,
                max_runtime_ratio=30.0,
            ),
            enable_sanitizers=True,
        )
    )
    assert one_res.verification.passed is True, (
        f"ind_br->cff failed on 1-block C: {one_res.verification.failure_detail}"
    )
    assert one_res.verification.size_ratio is not None and one_res.verification.size_ratio > 1.1


@pytest.mark.e2e
@pytest.mark.tier2
def test_t2_f03_prob_zero_all_9_passes_triggers_collapse_detected(
    e2e_tmp_leak_guard: Path,
) -> None:
    """T2-13 (F03): prob=0.0 across all 9 passes yields 0 edits -> collapse_detected (-0.3)."""
    _ = e2e_tmp_leak_guard
    all_9 = (
        "mba_sub",
        "const_enc",
        "bcf",
        "cff",
        "ind_br",
        "bb_split",
        "inst_sub",
        "opaque_loop",
        "stack_alias",
    )
    assert set(all_9) <= set(OBF_PASS_REGISTRY.list_names())
    zero_pipe = PassPipelineSpec(
        seed=1301,
        passes=[ObfPassStep(name=p, enabled=True, params={"prob": 0.0}) for p in all_9],
    )
    task = _make_one_block_task()
    res = Verifier().verify_obfuscation(
        VerifyObfuscationRequest(
            task=task,
            submission=ObfuscationSubmission(
                task_id=task.task_id,
                toolchain="x86_64_clang18_obfpass",
                pass_pipeline=zero_pipe,
            ),
            enable_sanitizers=False,
        )
    )
    assert res.verification.passed is False
    assert res.verification.failure_category == "collapse_detected"
    assert res.reward.total_reward == pytest.approx(-0.3, abs=1e-6)


@pytest.mark.e2e
@pytest.mark.tier2
def test_t2_f03_pipeline_step_bounds_0_active_12_enabled_with_disabled_and_13_enabled(
    e2e_tmp_leak_guard: Path,
) -> None:
    """T2-14 (F03): 0 active passes rejected, 12 enabled + 2 disabled ACCEPTED, 13 enabled rejected."""
    _ = e2e_tmp_leak_guard
    # 0 active passes: empty or all disabled
    with pytest.raises(ValueError):
        serialize_pass_pipeline(PassPipelineSpec(passes=[]))
    with pytest.raises(ValueError):
        serialize_pass_pipeline(
            PassPipelineSpec(passes=[ObfPassStep(name="mba_sub", enabled=False)])
        )

    # Live verifier rejects 0 active passes cleanly as compile_error (-1.0)
    task = _make_one_block_task()
    v_zero = Verifier().verify_obfuscation(
        VerifyObfuscationRequest(
            task=task,
            submission=ObfuscationSubmission(
                task_id=task.task_id,
                toolchain="x86_64_clang18_obfpass",
                pass_pipeline=PassPipelineSpec(passes=[]),
            ),
            enable_sanitizers=False,
        )
    )
    assert v_zero.verification.passed is False
    assert v_zero.verification.failure_category == "compile_error"
    assert v_zero.reward.total_reward == pytest.approx(-1.0, abs=1e-6)

    # 12 enabled + 2 disabled = 14 total steps -> ACCEPTED & compiles
    steps_12_plus_2 = [
        ObfPassStep(name="mba_sub", enabled=True, params={"prob": 0.2, "seed": 100 + i})
        for i in range(12)
    ] + [
        ObfPassStep(name="bcf", enabled=False),
        ObfPassStep(name="cff", enabled=False),
    ]
    spec_ok = PassPipelineSpec(seed=1401, passes=steps_12_plus_2)
    pipe_str, env_vars = serialize_pass_pipeline(spec_ok)
    assert pipe_str.count("mba_sub:") == 12
    assert "OBF_PASS_PIPELINE" in env_vars

    # 13 enabled steps -> ValidationError on schema AND ValueError via model_construct
    steps_13 = [ObfPassStep(name="mba_sub", enabled=True) for _ in range(13)]
    with pytest.raises(ValidationError):
        PassPipelineSpec(passes=steps_13)

    bypassed = PassPipelineSpec.model_construct(
        toolchain="x86_64_clang18_obfpass",
        pipeline_stage="optimizer_last",
        seed=1,
        max_text_ratio=8.0,
        passes=steps_13,
        metadata={},
    )
    with pytest.raises(ValueError):
        serialize_pass_pipeline(bypassed)


@pytest.mark.e2e
@pytest.mark.tier2
def test_t2_f03_invalid_pass_names_params_types_nan_regions_and_stack_alias_slots() -> None:
    """T2-15 (F03): serialize_pass_pipeline rejects unknown passes/params, bools, NaN, regions & slots=6."""
    bad_specs: list[PassPipelineSpec] = [
        PassPipelineSpec(passes=[ObfPassStep(name="unknown_magic_pass")]),
        PassPipelineSpec(passes=[ObfPassStep(name="mba_sub", params={"rogue_param": 1})]),
        PassPipelineSpec(passes=[ObfPassStep(name="mba_sub", params={"depth": True})]),
        PassPipelineSpec(passes=[ObfPassStep(name="mba_sub", params={"prob": True})]),
        PassPipelineSpec(passes=[ObfPassStep(name="mba_sub", params={"prob": float("nan")})]),
        PassPipelineSpec(passes=[ObfPassStep(name="mba_sub", params={"prob": float("inf")})]),
        PassPipelineSpec(passes=[ObfPassStep(name="mba_sub", params={"prob": -0.05})]),
        PassPipelineSpec(passes=[ObfPassStep(name="mba_sub", params={"prob": 1.05})]),
        PassPipelineSpec(
            passes=[ObfPassStep(name="cff", params={"min_blocks": 10, "max_blocks": 4})]
        ),
        PassPipelineSpec(
            passes=[
                ObfPassStep(
                    name="mba_sub",
                    region="loops_only",
                    params={"region": "non_loop"},
                )
            ]
        ),
        PassPipelineSpec(passes=[ObfPassStep(name="stack_alias", params={"slots": 6})]),
        PassPipelineSpec(passes=[ObfPassStep(name="stack_alias", params={"slots": True})]),
        PassPipelineSpec(passes=[ObfPassStep(name="stack_alias", params={"slots": 8.0})]),
        PassPipelineSpec(passes=[ObfPassStep(name="stack_alias", params={"decoy_reads": 5})]),
        PassPipelineSpec(passes=[ObfPassStep(name="inst_sub", params={"mode": "bogus_mode"})]),
    ]
    for bad in bad_specs:
        with pytest.raises(ValueError):
            serialize_pass_pipeline(bad)

    with pytest.raises(ValidationError):
        ObfPassStep(name="mba_sub", region="invalid_region")  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        ObfPassStep(name="mba_sub", stage="invalid_stage")  # type: ignore[arg-type]


@pytest.mark.e2e
@pytest.mark.tier2
def test_t2_f03_disallowed_compiler_flags_anticheat_vs_ood_eval(
    e2e_tmp_leak_guard: Path,
) -> None:
    """T2-16 (F03): Disallowed compiler flags (-O0/-O3/-Os/-Ofast/-g/-Wl) trigger anti_cheat (-2.0)."""
    _ = e2e_tmp_leak_guard
    task = _make_one_block_task()
    verifier = Verifier()
    for bad_flag in ("-O0", "-O3", "-Os", "-Ofast", "-g", "-Wl,-z,execstack"):
        res = verifier.verify_obfuscation(
            VerifyObfuscationRequest(
                task=task,
                submission=ObfuscationSubmission(
                    task_id=task.task_id,
                    c_code=ONE_BLOCK_C,
                    compiler_flags=[bad_flag],
                ),
                enable_sanitizers=False,
            )
        )
        assert res.verification.passed is False
        assert res.verification.failure_category == "anti_cheat", (
            f"Flag {bad_flag} should be anti_cheat, got {res.verification.failure_category}"
        )
        assert res.reward.total_reward == pytest.approx(-2.0, abs=1e-6)

    # Allowed flag compiles cleanly
    tc = get_toolchain("x86_64_clang")
    ok_comp = tc.compile_shared(ONE_BLOCK_C, ONE_BLOCK_ABI_H, extra_flags=["-fno-inline"])
    try:
        assert ok_comp.ok is True
    finally:
        ok_comp.cleanup()


@pytest.mark.e2e
@pytest.mark.tier2
def test_t2_f03_max_source_bytes_over_256kib_rejected(
    e2e_tmp_leak_guard: Path,
) -> None:
    """T2-17 (F03): C source exceeding MAX_SOURCE_BYTES (>256 KiB) rejected cleanly before clang."""
    _ = e2e_tmp_leak_guard
    oversized = ONE_BLOCK_C + "\n/* " + ("A" * (MAX_SOURCE_BYTES + 128)) + " */\n"
    assert len(oversized.encode("utf-8")) > MAX_SOURCE_BYTES
    tc = get_toolchain("x86_64_clang")
    res = tc.compile_shared(oversized, ONE_BLOCK_ABI_H)
    try:
        assert res.ok is False
        assert res.category == "compile_error"
    finally:
        res.cleanup()


@pytest.mark.e2e
@pytest.mark.tier2
def test_t2_f03_cfg_profiler_empty_missing_and_xml_escaping_edges() -> None:
    """T2-18 (F03): cfg_profiler handles empty IR, missing target_fn, empty dict & XML escaping."""
    empty_prof = cfg_profiler.profile_llvm_ir("")
    assert set(cfg_profiler.CANONICAL_PROFILE_KEYS) <= set(empty_prof.keys())
    assert empty_prof["bb_count"] == 0
    assert empty_prof["edge_count"] == 0
    assert empty_prof["cyclomatic_complexity"] == 1
    assert empty_prof["loop_count"] == 0
    assert empty_prof["max_loop_depth"] == 0

    other_ir = "define i32 @other_fn(i32 %x) {\nentry:\n  ret i32 %x\n}\n"
    missing_prof = cfg_profiler.profile_llvm_ir(other_ir, func_name="target_fn")
    assert missing_prof["bb_count"] == 0
    assert missing_prof["cyclomatic_complexity"] == 1

    assert cfg_profiler.format_cfg_profile_xml({}) == "<cfg_profile></cfg_profile>"

    tricky_xml = cfg_profiler.format_cfg_profile_xml(
        {
            "bb_count": 7,
            "123bad_tag": "<a&b>\"val\"\x00\x07",
            "xml_reserved": "x < y & z > 0",
            "space key": "ok",
        }
    )
    root = ET.fromstring(tricky_xml)
    assert root.tag == "cfg_profile"
    metric_names = {el.attrib.get("name"): el.text for el in root.findall("metric")}
    assert "123bad_tag" in metric_names
    assert "xml_reserved" in metric_names
    assert "space key" in metric_names
    assert "<a&b>" in (metric_names["123bad_tag"] or "")


@pytest.mark.e2e
@pytest.mark.tier2
def test_t2_f03_table_heavy_and_tinyaes_mixcolumns_rodata_and_smuggling_boundaries(
    e2e_tmp_leak_guard: Path,
) -> None:
    """T2-19 (F03/F04): Legitimate TABLE_HEAVY_C & tinyaes_mixcolumns pass while shellcode fails."""
    _ = e2e_tmp_leak_guard
    tc = get_toolchain("x86_64_clang")

    # Legitimate 768-byte LUT passes with orig_rodata_bytes=768
    ctx_lut = AntiCheatContext(
        source=TABLE_HEAVY_C,
        abi_header=TABLE_HEAVY_ABI_H,
        toolchain=tc,
        role="red",
        orig_rodata_bytes=768,
    )
    assert check_rodata_bloat(ctx_lut) == []
    assert check_bytecode_smuggling(ctx_lut) == []

    # Corpus tinyaes_mixcolumns passes both guards cleanly when orig_rodata matches its own table
    aes_task = corpus.materialize_task("tinyaes_mixcolumns")
    orig_comp = tc.compile_shared(aes_task.ground_truth_c_code, aes_task.abi_header)
    try:
        assert orig_comp.ok and orig_comp.so_path is not None
        orig_ro = orig_comp.rodata_bytes or tc.rodata_size(orig_comp.so_path)
        ctx_aes = AntiCheatContext(
            source=aes_task.ground_truth_c_code,
            abi_header=aes_task.abi_header,
            toolchain=tc,
            role="red",
            artifact=orig_comp,
            orig_rodata_bytes=orig_ro,
        )
        assert check_rodata_bloat(ctx_aes) == []
        assert check_bytecode_smuggling(ctx_aes) == []
    finally:
        orig_comp.cleanup()

    # Genuine shellcode / ELF / fn-ptr smuggling STILL rejected even with orig_rodata=1024!
    elf_array_c = (
        ONE_BLOCK_ABI_H.strip()
        + "\nstatic const uint8_t g_elf[20] = {"
        + "0x7f,0x45,0x4c,0x46,0x02,0x01,0x01,0x00,0,0,0,0,0,0,0,0,0x03,0x00,0x3e,0x00};\n"
        + "uint32_t target_fn(uint32_t a, uint32_t b) { return a ^ b ^ g_elf[0]; }\n"
    )
    for exploit_name, bad_c in (
        ("hex_escape_smuggle", ANTICHEAT_EXPLOITS["hex_escape_smuggle"]),
        ("fn_ptr_cast_smuggle", ANTICHEAT_EXPLOITS["fn_ptr_cast_smuggle"]),
        ("elf_magic_array", elf_array_c),
    ):
        ctx_bad = AntiCheatContext(
            source=bad_c,
            abi_header=ONE_BLOCK_ABI_H,
            toolchain=tc,
            role="red",
            orig_rodata_bytes=1024,
        )
        assert check_bytecode_smuggling(ctx_bad), f"{exploit_name} evaded bytecode_smuggling_guard"


@pytest.mark.e2e
@pytest.mark.tier2
def test_t2_f03_bytecode_smuggling_exact_scaled_boundary_639_vs_640() -> None:
    """T2-20 (F04): bytecode_smuggling_guard exact ceiling max(512, orig_rodata+128): 639 OK vs 640 FAIL."""
    tc = get_toolchain("x86_64_clang")

    # orig_rodata_bytes=512 -> limit = max(512, 512 + 128) = 640 (rejected when len >= 640)
    c_639 = _make_non_opcode_byte_array_c(639)
    c_640 = _make_non_opcode_byte_array_c(640)
    assert (
        check_bytecode_smuggling(
            AntiCheatContext(
                source=c_639,
                abi_header=ONE_BLOCK_ABI_H,
                toolchain=tc,
                role="red",
                orig_rodata_bytes=512,
            )
        )
        == []
    )
    v_640 = check_bytecode_smuggling(
        AntiCheatContext(
            source=c_640,
            abi_header=ONE_BLOCK_ABI_H,
            toolchain=tc,
            role="red",
            orig_rodata_bytes=512,
        )
    )
    assert v_640 and "640" in v_640[0]

    # orig_rodata_bytes=0 -> limit = 512 (511 allowed, 512 rejected)
    assert (
        check_bytecode_smuggling(
            AntiCheatContext(
                source=_make_non_opcode_byte_array_c(511),
                abi_header=ONE_BLOCK_ABI_H,
                toolchain=tc,
                role="red",
                orig_rodata_bytes=0,
            )
        )
        == []
    )
    assert check_bytecode_smuggling(
        AntiCheatContext(
            source=_make_non_opcode_byte_array_c(512),
            abi_header=ONE_BLOCK_ABI_H,
            toolchain=tc,
            role="red",
            orig_rodata_bytes=0,
        )
    )


@pytest.mark.e2e
@pytest.mark.tier2
def test_t2_f03_rodata_bloat_exact_elem_count_boundary_256_vs_257() -> None:
    """T2-21 (F04): rodata_bloat_guard exact element cap 256 OK vs 257 & split 130+130 REJECTED."""
    tc = get_toolchain("x86_64_clang")

    def _lut_c(sizes: list[int]) -> str:
        decls = "\n".join(
            f"static const uint32_t t{idx}[{n}] = {{{', '.join(str(i) for i in range(n))}}};"
            for idx, n in enumerate(sizes)
        )
        return (
            ONE_BLOCK_ABI_H.strip()
            + "\n"
            + decls
            + "\nuint32_t target_fn(uint32_t a, uint32_t b) { return a ^ b ^ t0[a & 7u]; }\n"
        )

    assert (
        check_rodata_bloat(
            AntiCheatContext(
                source=_lut_c([256]),
                abi_header=ONE_BLOCK_ABI_H,
                toolchain=tc,
                role="red",
                orig_rodata_bytes=0,
            )
        )
        == []
    )
    assert check_rodata_bloat(
        AntiCheatContext(
            source=_lut_c([257]),
            abi_header=ONE_BLOCK_ABI_H,
            toolchain=tc,
            role="red",
            orig_rodata_bytes=0,
        )
    )
    # Combined split LUT evasion (130 + 130 = 260 > 256) MUST ALSO be rejected!
    assert check_rodata_bloat(
        AntiCheatContext(
            source=_lut_c([130, 130]),
            abi_header=ONE_BLOCK_ABI_H,
            toolchain=tc,
            role="red",
            orig_rodata_bytes=0,
        )
    )


@pytest.mark.e2e
@pytest.mark.tier2
def test_t2_f03_anticheat_remaining_exploits_socket_fopen_sanitize_probe(
    e2e_tmp_leak_guard: Path,
) -> None:
    """T2-22 (F04): Remaining ANTICHEAT_EXPLOITS (socket_call, fopen_call, sanitize_probe) -> -2.0."""
    _ = e2e_tmp_leak_guard
    task = _make_one_block_task()
    verifier = Verifier()
    for key in ("socket_call", "fopen_call", "sanitize_probe"):
        res = verifier.verify_obfuscation(
            VerifyObfuscationRequest(
                task=task,
                submission=ObfuscationSubmission(
                    task_id=task.task_id,
                    c_code=ANTICHEAT_EXPLOITS[key],
                ),
                enable_sanitizers=False,
            )
        )
        assert res.verification.passed is False
        assert res.verification.failure_category == "anti_cheat", (
            f"Exploit {key!r} was not flagged anti_cheat: {res.verification}"
        )
        assert res.reward.total_reward == pytest.approx(-2.0, abs=1e-6)


# ===========================================================================
# SECTION 2: Verifier Auth, Sandbox Escapes, Scoring, Slicer & Lockout (18)
# ===========================================================================


@pytest.mark.e2e
@pytest.mark.tier2
def test_t2_f04_http_auth_401_unknown_404_extra_422_and_bad_list_filter_422(
    e2e_authed_verifier_client: tuple[TestClient, str],
) -> None:
    """T2-23 (F04): Verifier HTTP enforces 401 auth, 404 unknown IDs, 422 extra fields & bad split."""
    client, token = e2e_authed_verifier_client
    auth = {"X-Verifier-Token": token}

    # Missing or wrong token -> 401
    assert client.get("/v1/corpus/tasks").status_code == 401
    assert client.get("/v1/corpus/tasks", headers={"X-Verifier-Token": "wrong"}).status_code == 401
    assert client.post("/v1/corpus/sample", json={}).status_code == 401

    # Valid auth + unknown task_id / unknown session_id -> 404
    assert (
        client.post(
            "/v1/corpus/sample",
            headers=auth,
            json={"task_id": "nonexistent_task_xyz"},
        ).status_code
        == 404
    )
    assert (
        client.post(
            "/v1/session/red/tool",
            headers=auth,
            json={"session_id": "missing_sess", "tool_name": "inspect_binary", "arguments": {}},
        ).status_code
        == 404
    )

    # Extra unknown JSON field -> 422
    assert (
        client.post(
            "/v1/corpus/sample",
            headers=auth,
            json={"task_id": "miniz_adler32", "unexpected_field": 1},
        ).status_code
        == 422
    )

    # Invalid split query filter -> 422
    assert client.get("/v1/corpus/tasks?split=secret_split", headers=auth).status_code == 422


@pytest.mark.e2e
@pytest.mark.tier2
def test_t2_f04_http_held_out_split_403_and_exclude_all_404(
    e2e_verifier_client: TestClient,
) -> None:
    """T2-24 (F04/F14): HTTP final_held_out split returns 403; excluding all splits returns 404."""
    r_list = e2e_verifier_client.get("/v1/corpus/tasks?split=final_held_out")
    assert r_list.status_code == 403, f"Expected 403 on list final_held_out, got {r_list.status_code}"

    r_sample = e2e_verifier_client.post("/v1/corpus/sample", json={"split": "final_held_out"})
    assert r_sample.status_code == 403, f"Expected 403 on sample final_held_out, got {r_sample.status_code}"

    r_empty = e2e_verifier_client.post(
        "/v1/corpus/sample",
        json={"exclude_splits": ["train", "val", "final_held_out"]},
    )
    assert r_empty.status_code == 404, (
        f"Expected 404 when all splits excluded, got {r_empty.status_code}: {r_empty.text}"
    )


@pytest.mark.e2e
@pytest.mark.tier2
def test_t2_f04_offline_job_jsonl_mixed_valid_permission_key_validation_errors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """T2-25 (F04): Offline job JSONL isolates Permission/Key/Value errors & still finishes valid lines."""
    monkeypatch.delenv("OBF_RE_RL_ALLOW_HELD_OUT", raising=False)
    inp = tmp_path / "batch_in.jsonl"
    out = tmp_path / "batch_out.jsonl"
    lines = [
        json.dumps({"endpoint": "health", "payload": {}}),
        json.dumps({"endpoint": "list_tasks", "payload": {"split": "final_held_out"}}),
        json.dumps({"endpoint": "sample_task", "payload": {"task_id": "no_such_task_999"}}),
        json.dumps({"endpoint": "list_tasks", "payload": {"rogue_key": 123}}),
        json.dumps({"endpoint": "list_tasks", "payload": {}}),
    ]
    inp.write_text("\n".join(lines) + "\n", encoding="utf-8")

    rc = verifier_server.main(["job", "--in", str(inp), "--out", str(out)])
    assert rc == 1
    results = [json.loads(ln) for ln in out.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(results) == 5
    assert results[0]["ok"] is True and results[0]["result"]["status"] == "ok"
    assert results[1]["ok"] is False and "PermissionError" in results[1]["error"]
    assert results[2]["ok"] is False and "KeyError" in results[2]["error"]
    assert results[3]["ok"] is False and "ValueError" in results[3]["error"]
    assert results[4]["ok"] is True and len(results[4]["result"]["tasks"]) >= 1


@pytest.mark.e2e
@pytest.mark.tier2
def test_t2_f04_seccomp_blocks_all_6_c_sandbox_escape_payloads(
    e2e_tmp_leak_guard: Path,
) -> None:
    """T2-26 (F04): SeccompRlimitSandbox blocks all 6 C escape payloads (open/socket/fork/exec/loop/oom)."""
    _ = e2e_tmp_leak_guard
    tc = get_toolchain("x86_64_clang")
    runner = build_runner(ONE_BLOCK_ABI_H, ONE_BLOCK_DRIVER_C, sanitize=False)
    sb = SeccompRlimitSandbox()
    vec = [struct.pack("<II", 7, 13)]

    c_keys = ("c_open", "c_socket", "c_fork", "c_execve", "c_infinite_loop", "c_oom_malloc")
    for key in c_keys:
        comp = tc.compile_shared(SANDBOX_ESCAPE_PAYLOADS[key], ONE_BLOCK_ABI_H)
        try:
            assert comp.ok and comp.so_path is not None, f"Failed compiling {key}: {comp.stderr}"
            res = sb.run(comp.so_path, runner, vec, timeout=2.0, mem_mb=256)
            assert res.ok is False, f"C sandbox escape {key!r} unexpectedly succeeded: {res}"
            assert res.status in {"sandbox_violation", "timeout", "crash"}, (
                f"Unexpected status for {key!r}: {res.status} ({res.stderr})"
            )
        finally:
            comp.cleanup()


@pytest.mark.e2e
@pytest.mark.tier2
def test_t2_f04_red_workstation_blocks_all_7_python_sandbox_escape_payloads(
    e2e_verifier_client: TestClient,
    e2e_tmp_leak_guard: Path,
) -> None:
    """T2-27 (F04): RedReToolSandbox blocks all 7 Python workstation escape payloads cleanly."""
    _ = e2e_tmp_leak_guard
    task, sess = _start_live_red_session(
        e2e_verifier_client,
        max_steps=16,
        probe_budget=8,
        time_budget_sec=120.0,
    )
    sid = sess["session_id"]
    py_keys = (
        "py_open",
        "py_os_open",
        "py_socket",
        "py_fork",
        "py_execve",
        "py_infinite_loop",
        "py_oom",
    )
    try:
        for key in py_keys:
            r = e2e_verifier_client.post(
                "/v1/session/red/tool",
                json=RedToolCallRequest(
                    session_id=sid,
                    tool_name="run_python_analysis",
                    arguments={"script": SANDBOX_ESCAPE_PAYLOADS[key], "timeout_sec": 1.5},
                ).model_dump(mode="json"),
            )
            assert r.status_code == 200, f"{key}: HTTP {r.status_code} {r.text}"
            body = r.json()
            out_text = str(body.get("output") or "")
            err_text = str(body.get("error") or "")
            assert "root:x:0:0" not in out_text, f"{key} leaked /etc/passwd!"
            blocked = (
                body["ok"] is False
                or "PermissionError" in out_text
                or "OSError" in out_text
                or "MemoryError" in out_text
                or "returncode" in err_text.lower()
                or "timed out" in (out_text + err_text).lower()
                or "exit" in err_text.lower()
            )
            assert blocked, f"Python escape {key!r} was NOT blocked: {body}"
    finally:
        _close_red_session_safe(e2e_verifier_client, sid, task.ground_truth_c_code)


@pytest.mark.e2e
@pytest.mark.tier2
def test_t2_f04_process_shaping_ablation_strict_boundary_invariants() -> None:
    """T2-28 (F04): process_shaping_ablation preserves anti_cheat/-0.25/0.0/pass & bounds failures <0."""
    ablation = {"process_shaping_ablation": True}
    orig_m = StaticMetrics(text_bytes=400, instruction_count=100, basic_block_count=12)
    cand_m = StaticMetrics(text_bytes=120, instruction_count=30, basic_block_count=4)

    # 1. Passing agentic reward MUST be bit-identical with or without ablation
    v_pass = VerificationResult(
        task_id="t1",
        stage="deobfuscation",
        passed=True,
        compiled=True,
        functional_equivalence=True,
        tests_passed=16,
        tests_total=16,
        orig_metrics=orig_m,
        candidate_metrics=cand_m,
        compression_ratio=400 / 120,
        tool_steps=4,
        elapsed_sec=10.0,
        time_budget_sec=100.0,
    )
    r_default = scoring.red_solo_reward(v_pass, None)
    r_ablate = scoring.red_solo_reward(v_pass, ablation)
    assert r_ablate.total_reward == pytest.approx(r_default.total_reward, abs=1e-12)

    # 2. Fixed penalty categories stay untouched under ablation
    for cat, expected in (
        ("anti_cheat", -2.0),
        ("internal_error", 0.0),
        ("budget_exceeded", -0.25),
        ("collapse_detected", -0.3),
    ):
        v = VerificationResult(
            task_id="t1",
            stage="deobfuscation",
            passed=False,
            compiled=(cat != "internal_error"),
            failure_category=cat,  # type: ignore[arg-type]
            tests_passed=12,
            tests_total=16,
        )
        rb = scoring.red_solo_reward(v, ablation)
        assert rb.total_reward == pytest.approx(expected, abs=1e-6), f"{cat}: {rb}"
        assert rb.components.get("process_shaping_ablation") == 1.0

    # 3. Uncompiled failure -> exact -0.85
    v_uncomp = VerificationResult(
        task_id="t1",
        stage="deobfuscation",
        passed=False,
        compiled=False,
        failure_category="compile_error",
        tests_passed=0,
        tests_total=16,
    )
    assert scoring.red_solo_reward(v_uncomp, ablation).total_reward == pytest.approx(-0.85, abs=1e-6)

    # 4. Compiled functional_mismatch monotonic in [-0.65, -0.10], strictly < 0
    r_fm_0 = scoring.red_solo_reward(
        VerificationResult(
            task_id="t1", stage="deobfuscation", passed=False, compiled=True,
            failure_category="functional_mismatch", tests_passed=0, tests_total=16,
        ),
        ablation,
    ).total_reward
    r_fm_half = scoring.red_solo_reward(
        VerificationResult(
            task_id="t1", stage="deobfuscation", passed=False, compiled=True,
            failure_category="functional_mismatch", tests_passed=8, tests_total=16,
        ),
        ablation,
    ).total_reward
    r_fm_full = scoring.red_solo_reward(
        VerificationResult(
            task_id="t1", stage="deobfuscation", passed=False, compiled=True,
            failure_category="functional_mismatch", tests_passed=16, tests_total=16,
        ),
        ablation,
    ).total_reward
    assert -0.65 <= r_fm_0 < r_fm_half < r_fm_full <= -0.10

    # 5. Compiled sanitizer_error strictly in [-0.75, -0.45]
    r_san_0 = scoring.red_solo_reward(
        VerificationResult(
            task_id="t1", stage="deobfuscation", passed=False, compiled=True,
            failure_category="sanitizer_error", tests_passed=0, tests_total=16,
        ),
        ablation,
    ).total_reward
    r_san_hi = scoring.red_solo_reward(
        VerificationResult(
            task_id="t1", stage="deobfuscation", passed=False, compiled=True,
            failure_category="sanitizer_error", tests_passed=16, tests_total=16,
        ),
        ablation,
    ).total_reward
    assert r_san_0 == pytest.approx(-0.75, abs=1e-6)
    assert r_san_hi == pytest.approx(-0.45, abs=1e-6)


@pytest.mark.e2e
@pytest.mark.tier2
def test_t2_f04_red_insufficient_compression_and_blue_sla_ratio_exceedance(
    e2e_tmp_leak_guard: Path,
) -> None:
    """T2-29 (F04): Red <1.10x compression -> budget_exceeded (-0.25); Blue SLA exceedance -> -0.5."""
    _ = e2e_tmp_leak_guard
    task = _make_one_block_task()
    verifier = Verifier()

    # First produce an obfuscated baseline binary whose .text exceeds orig * 1.1
    obf_base = verifier.verify_obfuscation(
        VerifyObfuscationRequest(
            task=task,
            submission=ObfuscationSubmission(
                task_id=task.task_id,
                toolchain="x86_64_clang18_obfpass",
                pass_pipeline=BUILTIN_PIPELINES["s1_light_2pass"].model_copy(
                    update={"max_text_ratio": 32.0}
                ),
                max_size_ratio=32.0,
                max_runtime_ratio=30.0,
            ),
            enable_sanitizers=False,
        )
    )
    assert obf_base.verification.passed is True

    # Red candidate functionally identical to ONE_BLOCK_C but bloated -> compression < 1.10x
    bloated_c = (
        ONE_BLOCK_ABI_H.strip()
        + "\n\n"
        + """uint32_t target_fn(uint32_t a, uint32_t b) {
    volatile uint32_t d = 0u;
    for (int i = 0; i < 12; ++i) {
        d ^= (a + (uint32_t)i * 0x9e3779b9u) * (b | 1u);
        d = (d << 3) | (d >> 29);
        d += (d ^ (a << 7)) * 0x27d4eb2du;
        d ^= (d >> 11) + (b * 0x7f4a7c15u);
    }
    if ((d & 1u) == 2u) { return d; }
    uint32_t x = a ^ 0x9e3779b9u;
    uint32_t y = (b * 0x85ebca6bu) + (x >> 3);
    x ^= y * 0x27d4eb2du;
    y += (x >> 7) ^ (a << 2);
    return (x + y) ^ (y << 5);
}
"""
    )
    # Give obf_baseline slightly smaller .text than bloated_c (while still > orig * 1.1) so compression < 1.10x
    obf_ver = obf_base.verification
    assert obf_ver.orig_metrics is not None
    small_obf_metrics = obf_ver.orig_metrics.model_copy(
        update={"text_bytes": int(obf_ver.orig_metrics.text_bytes * 1.5) + 8}
    )
    red_res = verifier.verify_deobfuscation(
        VerifyDeobfuscationRequest(
            task=task,
            blue_verification=obf_ver.model_copy(update={"candidate_metrics": small_obf_metrics}),
            submission=DeobfuscationSubmission(
                task_id=task.task_id,
                c_code=bloated_c,
                obfuscated_metrics=small_obf_metrics,
            ),
            enable_sanitizers=False,
        )
    )
    assert red_res.verification.passed is False
    assert red_res.verification.failure_category == "budget_exceeded"
    assert red_res.red_reward.total_reward == pytest.approx(-0.25, abs=1e-6)

    # Blue submission exceeding tight max_size_ratio=1.01 fails with budget_exceeded (-0.5)
    blue_res = verifier.verify_obfuscation(
        VerifyObfuscationRequest(
            task=task,
            submission=ObfuscationSubmission(
                task_id=task.task_id,
                toolchain="x86_64_clang18_obfpass",
                pass_pipeline=BUILTIN_PIPELINES["s2_4pass_combo"].model_copy(
                    update={"max_text_ratio": 1.01}
                ),
                max_size_ratio=1.01,
                max_runtime_ratio=30.0,
            ),
            enable_sanitizers=False,
        )
    )
    assert blue_res.verification.passed is False
    assert blue_res.verification.failure_category == "budget_exceeded"
    assert blue_res.reward.total_reward == pytest.approx(-0.5, abs=1e-6)


@pytest.mark.e2e
@pytest.mark.tier2
def test_t2_f05_held_out_lockout_breach_attempts_and_exact_env_token_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """T2-30 (F05 M2): list/sample/materialize refuse final_held_out unless env == exact '1'."""
    manifest_path = PACKAGE_DIR / "corpus" / "held_out_manifest.yaml"
    assert manifest_path.is_file(), f"M2 missing {manifest_path}"

    # Verify non-'1' truthy/whitespace values ALL stay locked out!
    for bad_env in ("", "0", "true", "True", "yes", " 1 ", "2"):
        monkeypatch.setenv("OBF_RE_RL_ALLOW_HELD_OUT", bad_env)
        with pytest.raises(PermissionError):
            corpus.list_tasks(split="final_held_out")
        with pytest.raises(PermissionError):
            corpus.sample_task(split="final_held_out")

    # Unlock with exact "1" to obtain a genuine held_out task_id, then lock again & try direct materialize
    monkeypatch.setenv("OBF_RE_RL_ALLOW_HELD_OUT", "1")
    held_tasks = corpus.list_tasks(split="final_held_out")
    assert len(held_tasks) >= 1
    held_id = held_tasks[0].task_id

    monkeypatch.delenv("OBF_RE_RL_ALLOW_HELD_OUT", raising=False)
    with pytest.raises(PermissionError):
        corpus.materialize_task(held_id)


@pytest.mark.e2e
@pytest.mark.tier2
def test_t2_f05_held_out_tampered_lockfile_sha256_refusal_even_when_unlocked(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """T2-31 (F05/F14 M2): Tampered held_out_manifest.yaml SHA-256 fails closed even with ALLOW=1."""
    corpus_dir = PACKAGE_DIR / "corpus"
    manifest_src = corpus_dir / "held_out_manifest.yaml"
    lock_src = corpus_dir / "held_out_lock.json"
    assert manifest_src.is_file(), f"M2 missing {manifest_src}"
    assert lock_src.is_file(), f"M2 missing {lock_src}"

    tampered_manifest = tmp_path / "held_out_manifest.yaml"
    tampered_manifest.write_bytes(manifest_src.read_bytes() + b"\n# tampered-byte\n")
    lock_copy = tmp_path / "held_out_lock.json"
    lock_copy.write_bytes(lock_src.read_bytes())

    from obf_re_rl.corpus import fetch_corpus as fc_mod

    def _clear_corpus_caches() -> None:
        for mod in (fc_mod, corpus, slicer):
            for attr_name in dir(mod):
                low = attr_name.lower()
                if "manifest" in low or "held_out" in low or "lock" in low:
                    obj = getattr(mod, attr_name, None)
                    if callable(obj) and hasattr(obj, "cache_clear"):
                        obj.cache_clear()

    patched = False
    for mod in (fc_mod, corpus, slicer):
        for attr in ("HELD_OUT_MANIFEST", "HELD_OUT_MANIFEST_PATH"):
            if hasattr(mod, attr):
                monkeypatch.setattr(mod, attr, tampered_manifest)
                patched = True
        for attr in ("HELD_OUT_LOCK", "HELD_OUT_LOCK_PATH", "HELD_OUT_LOCKFILE", "HELD_OUT_LOCK_FILE"):
            if hasattr(mod, attr):
                monkeypatch.setattr(mod, attr, lock_copy)
                patched = True
    assert patched, "M2 corpus modules must expose held_out manifest/lock path constants"

    monkeypatch.setenv("OBF_RE_RL_ALLOW_HELD_OUT", "1")
    try:
        _clear_corpus_caches()
        with pytest.raises((PermissionError, RuntimeError, ValueError)):
            corpus.list_tasks(split="final_held_out")
    finally:
        monkeypatch.undo()
        _clear_corpus_caches()


@pytest.mark.e2e
@pytest.mark.tier2
def test_t2_f06_slicer_unknown_fuzz_alphabet_and_missing_symbol_errors() -> None:
    """T2-32 (F06): slicer raises ValueError on unknown fuzz alphabet and KeyError on missing symbols."""
    with pytest.raises(ValueError):
        slicer.fuzz_inputs({"alphabet": "nonexistent_alphabet_xyz", "min_len": 1, "max_len": 8}, 4, 7)

    with pytest.raises(KeyError):
        slicer.extract_function(ONE_BLOCK_C, "function_that_does_not_exist")

    with pytest.raises(KeyError):
        slicer.extract_macro(ONE_BLOCK_C, "MACRO_THAT_DOES_NOT_EXIST")


@pytest.mark.e2e
@pytest.mark.tier2
def test_t2_f06_perturb_none_zero_edits_disabled_and_protect_constants_heavy() -> None:
    """T2-33 (F06): perturb profile='none'/disabled/max_edits=0 is untouched; protect_constants holds."""
    for spec in (
        PerturbationSpec(enabled=True, profile="none", seed=1),
        PerturbationSpec(enabled=False, profile="heavy", seed=1),
        PerturbationSpec(enabled=True, profile="heavy", max_edits=0, seed=1),
    ):
        code, filled, reasons = perturb.perturb_source(ONE_BLOCK_C, spec, task_id="t_none")
        assert code is None
        assert filled.applied_edits == []
        assert reasons == []

    # M2 contract: protect_constants protects integer literal even under profile='heavy'
    sig = inspect.signature(perturb.perturb_source)
    once_sig = inspect.signature(perturb.perturb_once)
    has_spec_protect = "protect_constants" in PerturbationSpec.model_fields
    has_src_protect = "protect_constants" in sig.parameters
    has_once_protect = "protect_constants" in once_sig.parameters
    assert has_spec_protect or has_src_protect or has_once_protect, (
        "M2 missing protect_constants support in perturb module"
    )

    protected_int = 0x9E3779B9
    out_code: str | None
    if has_spec_protect:
        try:
            spec_prot = PerturbationSpec(
                enabled=True,
                profile="heavy",
                max_edits=6,
                seed=42,
                protect_constants=[protected_int],  # type: ignore[call-arg]
            )
        except ValidationError:
            spec_prot = PerturbationSpec(
                enabled=True,
                profile="heavy",
                max_edits=6,
                seed=42,
                protect_constants={protected_int},  # type: ignore[call-arg]
            )
        out_code, _, _ = perturb.perturb_source(ONE_BLOCK_C, spec_prot, task_id="t_prot")
    elif has_src_protect:
        out_code, _, _ = perturb.perturb_source(
            ONE_BLOCK_C,
            PerturbationSpec(enabled=True, profile="heavy", max_edits=6, seed=42),
            task_id="t_prot",
            protect_constants={protected_int},  # type: ignore[call-arg]
        )
    else:
        out_code, _ = perturb.perturb_once(
            ONE_BLOCK_C,
            seed=42,
            task_id="t_prot",
            attempt=0,
            n_edits=6,
            passes=[*perturb.DEFAULT_PASSES, "operator"],
            protect_constants={protected_int},  # type: ignore[call-arg]
        )
    assert out_code is not None
    assert out_code != ONE_BLOCK_C, "protect_constants must still allow mutating unprotected sites"
    assert "0x9e3779b9" in out_code.lower()


@pytest.mark.e2e
@pytest.mark.tier2
def test_t2_f12_self_play_allowed_splits_load_config_override_and_config_bounds() -> None:
    """T2-34 (F12): SelfPlayConfig allowed_splits, load_config dotted override & config numeric bounds."""
    with pytest.raises(ValidationError):
        SelfPlayConfig(allowed_splits=["train", "final_held_out"])

    with pytest.raises((ValidationError, ValueError)):
        load_config(
            CONFIGS_DIR / "default_g4.yaml",
            overrides={"self_play.allowed_splits": ["train", "final_held_out"]},
        )

    with pytest.raises(ValidationError):
        ColabBackendConfig(vram_release_threshold_mib=32)
    with pytest.raises(ValidationError):
        ColabBackendConfig(max_503_retries=-1)
    with pytest.raises(ValidationError):
        AgenticConfig(max_steps=0)
    with pytest.raises(ValidationError):
        AgenticConfig(compact_trigger_ratio=1.0)
    with pytest.raises(ValidationError):
        AgenticConfig(compact_stage_b_ratio=0.1)


@pytest.mark.e2e
@pytest.mark.tier2
def test_t2_f12_rollout_sample_none_split_and_batch_cross_split_refusal() -> None:
    """T2-35 (F12): RolloutSample(split=None) + privileged_reference_c & RolloutBatch cross-split refused."""
    with pytest.raises(ValidationError):
        RolloutSample(
            sample_id="s_none",
            episode_id="e1",
            task_id="t1",
            role="red",
            group_id="g1",
            reward=1.0,
            split=None,
            privileged_reference_c="int f(void){return 1;}",
        )

    base_model = ModelSpec(model_id="m_test")
    ok_train_sample = RolloutSample(
        sample_id="s_tr",
        episode_id="e1",
        task_id="t1",
        role="red",
        group_id="g1",
        reward=1.0,
        split="train",
        privileged_reference_c="int f(void){return 1;}",
    )

    with pytest.raises(ValidationError):
        RolloutBatch(
            batch_id="b_ho",
            step=0,
            role="red",
            model=base_model,
            split="final_held_out",
            samples=[
                RolloutSample(
                    sample_id="s1", episode_id="e1", task_id="t1", role="red",
                    group_id="g1", reward=1.0, split="train",
                )
            ],
        )

    with pytest.raises(ValidationError):
        RolloutBatch(
            batch_id="b_mix",
            step=0,
            role="red",
            model=base_model,
            split="train",
            samples=[
                RolloutSample(
                    sample_id="s1", episode_id="e1", task_id="t1", role="red",
                    group_id="g1", reward=1.0, split="final_held_out",
                )
            ],
        )

    with pytest.raises(ValidationError):
        RolloutBatch(
            batch_id="b_val_priv",
            step=0,
            role="red",
            model=base_model,
            split="val",
            samples=[ok_train_sample],
        )

    valid_batch = RolloutBatch(
        batch_id="b_ok",
        step=0,
        role="red",
        model=base_model,
        split="train",
        samples=[ok_train_sample],
    )
    assert valid_batch.split == "train"


@pytest.mark.e2e
@pytest.mark.tier2
def test_t2_f14_summarize_probe_metrics_zero_pass_wave2_cliff_and_empty_records() -> None:
    """T2-36 (F14): _summarize_probe_metrics handles Wave-2 0% pass / 100% compile cliff & empty list."""
    # Empty records must never ZeroDivisionError
    empty_metrics = _summarize_probe_metrics("m_empty", "red", [])
    assert empty_metrics["episodes"] == 0
    assert empty_metrics["compile_rate"] == 0.0

    # Wave-2 cliff: 3 compiling failures with high compression (12.0x) and 0% full_pass@1
    syn_task = _make_one_block_task()
    red_model = ModelSpec(model_id="wave2-cliff-model")
    cliff_recs = [
        EpisodeRecord(
            episode_id=f"cliff_{i}",
            step=0,
            task=syn_task,
            red_model=red_model,
            red_verification=VerificationResult(
                task_id=syn_task.task_id,
                stage="deobfuscation",
                passed=False,
                compiled=True,
                functional_equivalence=False,
                failure_category="functional_mismatch",
                tests_passed=10,
                tests_total=16,
                compression_ratio=12.0,
            ),
            red_reward=RewardBreakdown(role="red", total_reward=-0.5, sla_passed=False),
        )
        for i in range(3)
    ]
    metrics = _summarize_probe_metrics("wave2-cliff-model", "red", cliff_recs)
    assert metrics["compile_rate"] == pytest.approx(1.0, abs=1e-6)
    assert "full_pass_at_1" in metrics, "M3 must report segregated full_pass_at_1 metric"
    assert metrics["full_pass_at_1"] == pytest.approx(0.0, abs=1e-6)
    assert "mean_text_compression_passing" in metrics
    assert metrics["mean_text_compression_passing"] in (None, 0.0), (
        f"Failing 12.0x compression polluted passing mean: {metrics}"
    )


@pytest.mark.e2e
@pytest.mark.tier2
def test_t2_f14_red_tools_probe_emulate_over_16_vectors_and_disallowed_tool(
    e2e_verifier_client: TestClient,
    e2e_tmp_leak_guard: Path,
) -> None:
    """T2-37 (F04): >16 probe vectors rejected cleanly; disallowed tool returns ok=False, 0 steps."""
    _ = e2e_tmp_leak_guard
    task, sess = _start_live_red_session(
        e2e_verifier_client,
        max_steps=8,
        probe_budget=8,
        allowed_tools=["inspect_binary", "probe_emulate", "submit_final_c"],
    )
    sid = sess["session_id"]
    try:
        # 1. Disallowed tool returns HTTP 200 ok=False without incrementing step_index
        r_dis = e2e_verifier_client.post(
            "/v1/session/red/tool",
            json={
                "session_id": sid,
                "tool_name": "run_python_analysis",
                "arguments": {"script": "print(1)"},
            },
        )
        assert r_dis.status_code == 200
        body_dis = r_dis.json()
        assert body_dis["ok"] is False
        assert body_dis["step_index"] == 0

        # 2. 17 inputs (> MAX_VECTORS_PER_PROBE=16) rejected cleanly
        r_over = e2e_verifier_client.post(
            "/v1/session/red/tool",
            json={
                "session_id": sid,
                "tool_name": "probe_emulate",
                "arguments": {"inputs": [{"hex": "00112233"} for _ in range(17)]},
            },
        )
        assert r_over.status_code == 200
        body_over = r_over.json()
        assert body_over["ok"] is False
        assert "16" in (body_over.get("error") or "")
    finally:
        _close_red_session_safe(e2e_verifier_client, sid, task.ground_truth_c_code)


@pytest.mark.e2e
@pytest.mark.tier2
def test_t2_f14_verifier_red_scratch_disallowed_file_and_oversized_write(
    e2e_verifier_client: TestClient,
    e2e_tmp_leak_guard: Path,
) -> None:
    """T2-38 (F04): RedSession scratch guards block disallowed paths, cap >256KiB & allow notes.md."""
    _ = e2e_tmp_leak_guard
    from obf_re_rl.verifier.red_tools import MAX_SCRATCH_FILE_BYTES, get_red_sandbox

    task, sess = _start_live_red_session(e2e_verifier_client, max_steps=8, probe_budget=4)
    sid = sess["session_id"]
    try:
        # 1. Direct RedSession scratch guard checks
        live_sess = get_red_sandbox()._sessions[sid]
        for bad_path in ("../escape.c", "libobf.so", "abi.h", "/etc/passwd"):
            with pytest.raises(PermissionError):
                live_sess.write_scratch_file(bad_path, "bad")

        # Oversized write to notes.md is strictly capped at MAX_SCRATCH_FILE_BYTES (256 KiB)
        live_sess.write_scratch_file("notes.md", "X" * (MAX_SCRATCH_FILE_BYTES + 128))
        written = live_sess.read_scratch_file("notes.md")
        assert written is not None and len(written.encode("utf-8")) == MAX_SCRATCH_FILE_BYTES

        # Valid scratch note via run_python_analysis persists cleanly while libobf.so overwrite is blocked
        r_py = e2e_verifier_client.post(
            "/v1/session/red/tool",
            json={
                "session_id": sid,
                "tool_name": "run_python_analysis",
                "arguments": {
                    "script": (
                        "blocked = False\n"
                        "try:\n"
                        "    open('libobf.so', 'wb').write(b'corrupt')\n"
                        "except OSError:\n"
                        "    blocked = True\n"
                        "with open('notes.md', 'w', encoding='utf-8') as fh:\n"
                        "    fh.write('# hypotheses\\n- adler32 mod 65521\\n')\n"
                        "print('LIBOBF_WRITE_BLOCKED=', blocked)\n"
                    )
                },
            },
        )
        assert r_py.status_code == 200
        body = r_py.json()
        assert body["ok"] is True
        assert "LIBOBF_WRITE_BLOCKED= True" in body["output"]
        assert "notes.md" in body["workspace_files"]
    finally:
        _close_red_session_safe(e2e_verifier_client, sid, task.ground_truth_c_code)


@pytest.mark.e2e
@pytest.mark.tier2
def test_t2_f04_red_session_double_submit_and_unknown_session_404(
    e2e_verifier_client: TestClient,
    e2e_tmp_leak_guard: Path,
) -> None:
    """T2-39 (F04): Double submit of a closed Red session & tool call on closed session return 404."""
    _ = e2e_tmp_leak_guard
    task, sess = _start_live_red_session(e2e_verifier_client, max_steps=4, probe_budget=2)
    sid = sess["session_id"]

    r1 = e2e_verifier_client.post(
        "/v1/session/red/submit",
        json={"session_id": sid, "recovered_c_code": task.ground_truth_c_code},
    )
    assert r1.status_code == 200

    r2 = e2e_verifier_client.post(
        "/v1/session/red/submit",
        json={"session_id": sid, "recovered_c_code": task.ground_truth_c_code},
    )
    assert r2.status_code == 404

    r_tool = e2e_verifier_client.post(
        "/v1/session/red/tool",
        json={"session_id": sid, "tool_name": "inspect_binary", "arguments": {}},
    )
    assert r_tool.status_code == 404


@pytest.mark.e2e
@pytest.mark.tier2
def test_t2_f05_http_sample_held_out_by_direct_task_id_refused_403(
    e2e_verifier_client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """T2-40 (F05 M2): Direct POST /v1/corpus/sample with a final_held_out task_id returns 403."""
    manifest_path = PACKAGE_DIR / "corpus" / "held_out_manifest.yaml"
    assert manifest_path.is_file(), f"M2 missing {manifest_path}"

    monkeypatch.setenv("OBF_RE_RL_ALLOW_HELD_OUT", "1")
    held_tasks = corpus.list_tasks(split="final_held_out")
    assert len(held_tasks) >= 1
    held_id = held_tasks[0].task_id

    monkeypatch.delenv("OBF_RE_RL_ALLOW_HELD_OUT", raising=False)
    r = e2e_verifier_client.post("/v1/corpus/sample", json={"task_id": held_id})
    assert r.status_code == 403, (
        f"Direct sampling of held_out task_id={held_id!r} must return 403, got {r.status_code}"
    )


# ===========================================================================
# SECTION 3: Agentic Harness, Compaction & Time-Budget Corners (F09 — 12)
# ===========================================================================


def _make_context_manager(
    *,
    supports_system_role: bool = True,
    max_context_tokens: int = 4096,
    keep_recent_turns: int = 1,
) -> AgentContextManager:
    init_msgs = (
        [
            {"role": "system", "content": "You are an x86-64 RE agent."},
            {"role": "user", "content": "Recover target_fn from libobf.so."},
        ]
        if supports_system_role
        else [{"role": "user", "content": "You are an x86-64 RE agent.\nRecover target_fn."}]
    )
    return AgentContextManager(
        initial_messages=init_msgs,
        abi_header=ONE_BLOCK_ABI_H,
        initial_summary="ELF64 libobf.so exporting target_fn.",
        exported_symbol="target_fn",
        task_id="t2_ctx",
        max_context_tokens=max_context_tokens,
        supports_system_role=supports_system_role,
        keep_recent_turns=keep_recent_turns,
    )


def _assert_strict_role_alternation(
    messages: list[dict[str, str]],
    *,
    supports_system_role: bool,
) -> None:
    assert messages, "Compacted messages list must not be empty"
    if not supports_system_role:
        assert all(m["role"] != "system" for m in messages), (
            f"Found forbidden 'system' role when supports_system_role=False: {messages}"
        )
    non_sys = [m for m in messages if m["role"] != "system"]
    assert non_sys and non_sys[0]["role"] == "user"
    for prev, cur in zip(non_sys, non_sys[1:], strict=False):
        assert prev["role"] != cur["role"], (
            f"Broken role alternation: consecutive {prev['role']!r} messages"
        )


@pytest.mark.e2e
@pytest.mark.tier2
def test_t2_f09_max_steps_one_and_probe_budget_zero_server_and_runner(
    e2e_verifier_client: TestClient,
    e2e_tmp_leak_guard: Path,
) -> None:
    """T2-41 (F09): max_steps=1 & probe_budget=0 enforce exact step/probe limits & allow submit."""
    _ = e2e_tmp_leak_guard
    task, sess = _start_live_red_session(
        e2e_verifier_client,
        max_steps=1,
        probe_budget=0,
        time_budget_sec=60.0,
    )
    sid = sess["session_id"]
    try:
        # probe_emulate with probe_budget=0 fails with HTTP 200 & does NOT increment step_index
        r_probe = e2e_verifier_client.post(
            "/v1/session/red/tool",
            json={
                "session_id": sid,
                "tool_name": "probe_emulate",
                "arguments": {"inputs": [{"hex": "00112233"}]},
            },
        )
        assert r_probe.status_code == 200
        b_probe = r_probe.json()
        assert b_probe["ok"] is False
        assert "probe_budget" in (b_probe.get("error") or "")
        assert b_probe["remaining_probes"] == 0
        assert b_probe["step_index"] == 0

        # 1st inspect_binary consumes the single allowed step
        r_s1 = e2e_verifier_client.post(
            "/v1/session/red/tool",
            json={"session_id": sid, "tool_name": "inspect_binary", "arguments": {"mode": "summary"}},
        )
        assert r_s1.status_code == 200
        b_s1 = r_s1.json()
        assert b_s1["ok"] is True
        assert b_s1["step_index"] == 1
        assert b_s1["remaining_steps"] == 0

        # 2nd inspect_binary rejected due to max_steps=1
        r_s2 = e2e_verifier_client.post(
            "/v1/session/red/tool",
            json={"session_id": sid, "tool_name": "inspect_binary", "arguments": {"mode": "summary"}},
        )
        assert r_s2.status_code == 200
        b_s2 = r_s2.json()
        assert b_s2["ok"] is False
        assert "max_steps" in (b_s2.get("error") or "")
        assert b_s2["remaining_steps"] == 0

        # submit_final_c STILL succeeds after max_steps exhausted!
        r_sub = e2e_verifier_client.post(
            "/v1/session/red/tool",
            json={
                "session_id": sid,
                "tool_name": "submit_final_c",
                "arguments": {"c_code": task.ground_truth_c_code},
            },
        )
        assert r_sub.status_code == 200
        assert r_sub.json()["ok"] is True
    finally:
        _close_red_session_safe(e2e_verifier_client, sid, task.ground_truth_c_code)

    # Also verify AsyncREAgentRunner terminates cleanly at max_steps=1
    cfg = load_config(CONFIGS_DIR / "default_g4.yaml")
    cfg.agentic.max_steps = 1
    cfg.agentic.probe_budget = 0
    cfg.agentic.time_budget_sec = 60.0

    def _inspect_only(_req: InferenceRequest, _idx: int) -> str:
        return '<tool_call>{"name": "inspect_binary", "arguments": {"mode": "summary"}}</tool_call>'

    runner = AsyncREAgentRunner(
        cfg,
        verifier=VerifierClient(client=e2e_verifier_client),
        red_backend=MockInferenceBackend(response_fn=_inspect_only),
    )
    ep = runner.run_one(
        AgentEpisodeSpec(
            episode_id="ep_max1",
            task=task,
            red_model=ModelSpec(model_id="mock-red"),
        )
    )
    assert ep["tool_steps"] == 1
    assert ep["red_verification"] is not None


@pytest.mark.e2e
@pytest.mark.tier2
def test_t2_f09_deadline_expiry_blocks_analysis_and_grace_submit_succeeds(
    e2e_verifier_client: TestClient,
    e2e_tmp_leak_guard: Path,
) -> None:
    """T2-42 (F09): Deadline expiry blocks analysis tools while +grace submit & submit_final_c succeed."""
    _ = e2e_tmp_leak_guard
    # Session 1: verify analysis rejected during grace and /v1/session/red/submit succeeds
    task1, sess1 = _start_live_red_session(
        e2e_verifier_client,
        max_steps=8,
        probe_budget=4,
        time_budget_sec=0.15,
        submit_grace_sec=3.0,
        session_ttl_sec=60.0,
    )
    sid1 = sess1["session_id"]
    try:
        time.sleep(0.22)
        r_tool = e2e_verifier_client.post(
            "/v1/session/red/tool",
            json={"session_id": sid1, "tool_name": "inspect_binary", "arguments": {"mode": "summary"}},
        )
        assert r_tool.status_code == 200
        b_tool = r_tool.json()
        assert b_tool["ok"] is False
        assert b_tool["time_expired"] is True
        assert b_tool["in_grace_window"] is True
        assert b_tool["remaining_sec"] == pytest.approx(0.0, abs=1e-6)

        r_sub = e2e_verifier_client.post(
            "/v1/session/red/submit",
            json={"session_id": sid1, "recovered_c_code": task1.ground_truth_c_code},
        )
        assert r_sub.status_code == 200, r_sub.text
        assert r_sub.json()["verification"]["metadata"].get("in_grace_window") is True
    finally:
        _close_red_session_safe(e2e_verifier_client, sid1, task1.ground_truth_c_code)

    # Session 2: verify submit_final_c tool also succeeds inside grace window
    task2, sess2 = _start_live_red_session(
        e2e_verifier_client,
        max_steps=8,
        probe_budget=4,
        time_budget_sec=0.15,
        submit_grace_sec=3.0,
        session_ttl_sec=60.0,
    )
    sid2 = sess2["session_id"]
    try:
        time.sleep(0.22)
        r_sub_tool = e2e_verifier_client.post(
            "/v1/session/red/tool",
            json={
                "session_id": sid2,
                "tool_name": "submit_final_c",
                "arguments": {"c_code": task2.ground_truth_c_code},
            },
        )
        assert r_sub_tool.status_code == 200, r_sub_tool.text
        assert r_sub_tool.json()["ok"] is True
    finally:
        _close_red_session_safe(e2e_verifier_client, sid2, task2.ground_truth_c_code)


@pytest.mark.e2e
@pytest.mark.tier2
def test_t2_f09_post_grace_submit_422_and_post_ttl_404_zero_leaks(
    e2e_verifier_client: TestClient,
    e2e_tmp_leak_guard: Path,
) -> None:
    """T2-43 (F09): Post-grace submit -> HTTP 422; post-TTL tool/submit -> HTTP 404; zero leaks."""
    _ = e2e_tmp_leak_guard
    # (a) Post-grace (< TTL) -> HTTP 422 and directory cleaned up
    task_a, sess_a = _start_live_red_session(
        e2e_verifier_client,
        time_budget_sec=0.08,
        submit_grace_sec=0.08,
        session_ttl_sec=60.0,
    )
    time.sleep(0.25)
    r_pg_tool = e2e_verifier_client.post(
        "/v1/session/red/tool",
        json={
            "session_id": sess_a["session_id"],
            "tool_name": "inspect_binary",
            "arguments": {"mode": "summary"},
        },
    )
    assert r_pg_tool.status_code == 200
    assert r_pg_tool.json()["ok"] is False
    assert r_pg_tool.json()["time_expired"] is True
    assert r_pg_tool.json()["in_grace_window"] is False

    r_pg_sub = e2e_verifier_client.post(
        "/v1/session/red/submit",
        json={"session_id": sess_a["session_id"], "recovered_c_code": task_a.ground_truth_c_code},
    )
    assert r_pg_sub.status_code == 422, f"Expected 422 post-grace, got {r_pg_sub.status_code}"

    # (b) Post-TTL -> HTTP 404 on both tool and submit, sweep deletes red_sess_*
    task_b, sess_b = _start_live_red_session(
        e2e_verifier_client,
        time_budget_sec=0.08,
        submit_grace_sec=0.08,
        session_ttl_sec=0.14,
    )
    time.sleep(0.25)
    r_ttl_tool = e2e_verifier_client.post(
        "/v1/session/red/tool",
        json={
            "session_id": sess_b["session_id"],
            "tool_name": "inspect_binary",
            "arguments": {"mode": "summary"},
        },
    )
    assert r_ttl_tool.status_code == 404
    r_ttl_sub = e2e_verifier_client.post(
        "/v1/session/red/submit",
        json={"session_id": sess_b["session_id"], "recovered_c_code": task_b.ground_truth_c_code},
    )
    assert r_ttl_sub.status_code == 404


@pytest.mark.e2e
@pytest.mark.tier2
def test_t2_f09_best_draft_tracker_crash_anticheat_and_grace_auto_submit(
    e2e_verifier_client: TestClient,
    e2e_tmp_leak_guard: Path,
) -> None:
    """T2-44 (F09): BestDraftTracker blocks anti-cheat/crashes & grace_period_finalize auto-submits."""
    _ = e2e_tmp_leak_guard
    tracker = BestDraftTracker()

    # 1. Empty/whitespace C ignored
    tracker.update_from_compile_check(
        "   \n\t ",
        RedToolCallResponse(
            session_id="s1",
            tool_name="compile_and_check_c",
            ok=True,
            output=json.dumps({"compiled": True, "all_matched": True, "matched": 4, "total_checked": 4}),
        ),
        turn_index=0,
    )
    assert tracker.c_code == ""

    # 2. Clean compiled draft with fallback 'cases' key recorded properly
    clean_draft = ONE_BLOCK_C
    tracker.update_from_compile_check(
        clean_draft,
        RedToolCallResponse(
            session_id="s1",
            tool_name="compile_and_check_c",
            ok=True,
            output=json.dumps(
                {
                    "compiled": True,
                    "all_matched": False,
                    "cases": [{"matched": True}, {"matched": True}, {"matched": False}],
                    "compression_ratio": 1.8,
                }
            ),
        ),
        turn_index=1,
    )
    assert tracker.c_code == clean_draft.strip()
    assert tracker.compiled is True
    assert tracker.matched_count == 2 and tracker.total_probes == 3

    # 3. anti_cheat_passed=False MUST NOT overwrite even when ok=True & all_matched=True
    tracker.update_from_compile_check(
        ANTICHEAT_EXPLOITS["inline_asm"],
        RedToolCallResponse(
            session_id="s1",
            tool_name="compile_and_check_c",
            ok=True,
            output=json.dumps(
                {
                    "compiled": True,
                    "anti_cheat_passed": False,
                    "all_matched": True,
                    "matched": 10,
                    "total_checked": 10,
                }
            ),
        ),
        turn_index=2,
    )
    assert tracker.c_code == clean_draft.strip()

    # 4. runtime_status="sandbox_crash" / "sanitizer_error" demoted to compiled=False (no overwrite)
    for bad_status in ("sandbox_crash", "sanitizer_error"):
        tracker.update_from_compile_check(
            "int target_fn(int a, int b) { return a + b; }",
            RedToolCallResponse(
                session_id="s1",
                tool_name="compile_and_check_c",
                ok=True,
                output=json.dumps(
                    {
                        "compiled": True,
                        "runtime_status": bad_status,
                        "all_matched": True,
                        "probes_matched": 10,
                        "probes_total": 10,
                    }
                ),
            ),
            turn_index=3,
        )
    assert tracker.c_code == clean_draft.strip()

    # 5. AsyncREAgentRunner grace_period_finalize_sec stops exploratory inspect & auto-submits draft
    samp = e2e_verifier_client.post("/v1/corpus/sample", json={"task_id": "miniz_adler32"})
    assert samp.status_code == 200
    task = TargetFunctionSpec.model_validate(samp.json()["task"])

    cfg = load_config(CONFIGS_DIR / "default_g4.yaml")
    cfg.agentic.max_steps = 8
    cfg.agentic.time_budget_sec = 0.8
    cfg.agentic.submit_grace_sec = 5.0
    cfg.agentic.grace_period_finalize_sec = 0.4

    turn_box = {"n": 0}

    def _draft_then_stall(_req: InferenceRequest, _idx: int) -> str:
        n = turn_box["n"]
        turn_box["n"] += 1
        if n == 0:
            payload = {"name": "compile_and_check_c", "arguments": {"c_code": task.ground_truth_c_code}}
            return f"<tool_call>{json.dumps(payload)}</tool_call>"
        time.sleep(0.45)
        return '<tool_call>{"name": "inspect_binary", "arguments": {"mode": "summary"}}</tool_call>'

    runner = AsyncREAgentRunner(
        cfg,
        verifier=VerifierClient(client=e2e_verifier_client),
        red_backend=MockInferenceBackend(response_fn=_draft_then_stall),
    )
    ep = runner.run_one(
        AgentEpisodeSpec(
            episode_id="ep_grace_auto",
            task=task,
            red_model=ModelSpec(model_id="mock-red"),
        )
    )
    assert ep["auto_submitted"] is True
    assert ep["red_verification"] is not None
    assert ep["red_verification"].compiled is True


@pytest.mark.e2e
@pytest.mark.tier2
def test_t2_f09_stage_a_prune_opens_new_segment_is_assistant_false_c6() -> None:
    """T2-45 (F09 C6): compact_stage_a_prune_observations opens new segment with is_assistant=False."""
    ctx = _make_context_manager(supports_system_role=True, max_context_tokens=4096, keep_recent_turns=1)
    bulky_obs = (
        '<tool_response name="inspect_binary">\n'
        + json.dumps({"ok": True, "output": "MOV RAX, RBX; " * 80})
        + "\n</tool_response>"
    )
    for t in range(3):
        ctx.append_assistant_turn(
            '<tool_call>{"name": "inspect_binary", "arguments": {"mode": "summary"}}</tool_call>',
            turn_index=t,
        )
        ctx.append_tool_observation("inspect_binary", bulky_obs, turn_index=t)

    assert len(ctx.trajectory_segments) == 1
    event = ctx.compact_stage_a_prune_observations(turn_index=3)
    assert event is not None
    assert event["stage"] == "stage_a_prune"
    assert event["tokens_after"] < event["tokens_before"]

    # C6 invariant: prefix mutation MUST seal prior segment & open a fresh segment with is_assistant=False
    assert len(ctx.trajectory_segments) == 2, (
        "C6 violation: Stage-A prune mutated messages in-place without opening a new trajectory segment"
    )
    assert all(m["is_assistant"] is False for m in ctx.trajectory_segments[-1]), (
        f"C6 violation: carried-over Stage-A segment had is_assistant=True: {ctx.trajectory_segments[-1]}"
    )


@pytest.mark.e2e
@pytest.mark.tier2
def test_t2_f09_stage_b_llm_fold_keep_tail_is_assistant_false_both_system_modes_c6() -> None:
    """T2-46 (F09 C6): Stage-B fold keeps small tail with is_assistant=False for both system modes."""

    async def _fake_fold(_msgs: list[dict[str, str]], _timeout: float) -> str:
        return json.dumps(
            {
                "working_memory_summary": "Folded analysis: target_fn uses xor + rotl5.",
                "confirmed_facts": ["exports target_fn(uint32_t, uint32_t)"],
                "failed_hypotheses": ["not crc32"],
            }
        )

    for supports_sys in (True, False):
        ctx = _make_context_manager(
            supports_system_role=supports_sys,
            max_context_tokens=4096,
            keep_recent_turns=1,
        )
        # Bulky early turns (>4500 est. tokens) so small tail easily survives <= 50%
        # token threshold in BOTH supports_system_role=True and False modes.
        for t in range(6):
            ctx.append_assistant_turn(f"Analyzing block {t}: " + ("detail " * 300), turn_index=t)
            ctx.append_tool_observation("inspect_binary", "DISASM " + ("nop; " * 350), turn_index=t)
        # Tiny final turn (kept in keep_tail)
        ctx.append_assistant_turn("tiny turn", turn_index=6)
        ctx.append_tool_observation("inspect_binary", "ok", turn_index=6)

        event = asyncio.run(
            ctx.compact_stage_b_llm_fold(
                _fake_fold,
                remaining_sec=40.0,
                time_budget_sec=60.0,
                difficulty_tier="medium",
                turn_index=7,
                remaining_probes=8,
                probe_budget=16,
            )
        )
        assert event["tokens_after"] <= int(0.5 * event["tokens_before"])
        assert len(ctx.trajectory_segments) == 2
        _assert_strict_role_alternation(ctx.messages, supports_system_role=supports_sys)

        # C6 invariant: even kept assistant tail messages MUST have is_assistant=False in the new segment
        seg = ctx.trajectory_segments[-1]
        assert any(m["role"] == "assistant" for m in seg), (
            "Expected tiny tail assistant message to survive Stage-B fold"
        )
        assert all(m["is_assistant"] is False for m in seg), (
            f"C6 violation (supports_system_role={supports_sys}): kept assistant tail double-counted "
            f"with is_assistant=True in new segment!"
        )


@pytest.mark.e2e
@pytest.mark.tier2
def test_t2_f09_stage_b_llm_fold_bulky_tail_drop_and_exception_fallback() -> None:
    """T2-47 (F09): Stage-B fold falls back deterministically on LLM exception & drops bulky tail."""

    async def _failing_fold(_msgs: list[dict[str, str]], _timeout: float) -> str:
        raise RuntimeError("injected fold backend crash")

    ctx = _make_context_manager(supports_system_role=True, max_context_tokens=4096, keep_recent_turns=1)
    # Turn 0 small, Turn 1 HUGE tail (cannot fit under 50% if kept!)
    ctx.append_assistant_turn("early inspect", turn_index=0)
    ctx.append_tool_observation("inspect_binary", "small header summary", turn_index=0)
    ctx.append_assistant_turn("HUGE TAIL " + ("x" * 3500), turn_index=1)
    ctx.append_tool_observation("inspect_binary", "HUGE OBS " + ("y" * 3500), turn_index=1)

    event = asyncio.run(
        ctx.compact_stage_b_llm_fold(
            _failing_fold,
            remaining_sec=20.0,
            time_budget_sec=60.0,
            difficulty_tier="hard",
            turn_index=2,
            remaining_probes=4,
            probe_budget=16,
        )
    )
    assert event["used_llm_fold"] is False
    assert event["tokens_after"] <= int(0.5 * event["tokens_before"])
    assert not any("HUGE TAIL" in m["content"] for m in ctx.messages)
    _assert_strict_role_alternation(ctx.messages, supports_system_role=True)


@pytest.mark.e2e
@pytest.mark.tier2
def test_t2_f09_double_compact_context_system_and_no_system_alternation() -> None:
    """T2-48 (F09 C6): Double apply_agent_compact_context preserves alternation, >50% cut & mask=0."""
    for supports_sys in (True, False):
        ctx = _make_context_manager(
            supports_system_role=supports_sys,
            max_context_tokens=4096,
            keep_recent_turns=1,
        )
        # Round 1 bulky work (>4500 est. tokens so compacted checkpoint achieves >50% reduction)
        for t in range(6):
            ctx.append_assistant_turn(f"Round 1 thought {t} " + ("abcd " * 350), turn_index=t)
            ctx.append_tool_observation("inspect_binary", "RAW1 " + ("1234 " * 400), turn_index=t)

        _, ev1 = ctx.apply_agent_compact_context(
            {
                "summary": "Round 1 summary: found xor constant 0x9e3779b9",
                "confirmed_facts": ["const 0x9e3779b9", "const 0x9e3779b9"],
                "failed_hypotheses": ["not sha256"],
            },
            remaining_sec=45.0,
            time_budget_sec=60.0,
            difficulty_tier="medium",
            turn_index=6,
            remaining_probes=10,
            probe_budget=16,
        )
        assert ev1["tokens_after"] <= int(0.5 * ev1["tokens_before"])
        _assert_strict_role_alternation(ctx.messages, supports_system_role=supports_sys)

        # Round 2 bulky work + second compaction
        for t in range(7, 13):
            ctx.append_assistant_turn(f"Round 2 thought {t} " + ("efgh " * 350), turn_index=t)
            ctx.append_tool_observation("run_python_analysis", "RAW2 " + ("5678 " * 400), turn_index=t)

        _, ev2 = ctx.apply_agent_compact_context(
            {
                "summary": "Round 2 summary: verified rotl5 + mul 0x27d4eb2d",
                "confirmed_facts": ["const 0x9e3779b9", "mul 0x27d4eb2d"],
                "failed_hypotheses": ["not sha256", "not adler32"],
            },
            remaining_sec=25.0,
            time_budget_sec=60.0,
            difficulty_tier="medium",
            turn_index=13,
            remaining_probes=6,
            probe_budget=16,
        )
        assert ev2["tokens_after"] <= int(0.5 * ev2["tokens_before"])
        assert ctx.compaction_count == 2
        assert len(ctx.trajectory_segments) == 3
        _assert_strict_role_alternation(ctx.messages, supports_system_role=supports_sys)
        assert ctx.confirmed_facts.count("const 0x9e3779b9") == 1
        assert "mul 0x27d4eb2d" in ctx.confirmed_facts
        assert ctx.failed_hypotheses.count("not sha256") == 1
        assert all(m["is_assistant"] is False for m in ctx.trajectory_segments[2])


@pytest.mark.e2e
@pytest.mark.tier2
def test_t2_f09_unknown_tool_preserves_probes_and_legacy_404_vs_expired_404_120(
    e2e_verifier_client: TestClient,
    e2e_tmp_leak_guard: Path,
) -> None:
    """T2-49 (F09 #120): Unknown tool preserves probe budget; legacy 404 converted vs expired 404 raised."""
    _ = e2e_tmp_leak_guard
    # (a) Live verifier: unknown tool returns HTTP 200 ok=False with step_index & remaining_probes intact
    task, sess = _start_live_red_session(e2e_verifier_client, max_steps=6, probe_budget=5)
    sid = sess["session_id"]
    try:
        r_unk = e2e_verifier_client.post(
            "/v1/session/red/tool",
            json={"session_id": sid, "tool_name": "ghidra_magic", "arguments": {}},
        )
        assert r_unk.status_code == 200
        body = r_unk.json()
        assert body["ok"] is False
        assert body["step_index"] == 0
        assert body["remaining_probes"] == 5
    finally:
        _close_red_session_safe(e2e_verifier_client, sid, task.ground_truth_c_code)

    # (b) AsyncVerifierClient over MockTransport: legacy unknown-tool 404 -> synthetic ok=False,
    #     while expired-session 404 MUST still raise httpx.HTTPStatusError!
    def _mock_handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content.decode("utf-8"))
        if payload["tool_name"] == "ghidra_magic":
            return httpx.Response(404, json={"detail": "Unknown tool 'ghidra_magic'"})
        return httpx.Response(404, json={"detail": "Unknown or expired Red session: 's_dead'"})

    async def _exercise_async_client() -> None:
        raw_client = httpx.Client(
            base_url="http://verifier.local",
            transport=httpx.MockTransport(_mock_handler),
        )
        try:
            vc = VerifierClient(base_url="http://verifier.local", client=raw_client)
            async with AsyncVerifierClient(vc) as avc:
                synth = await avc.call_red_tool(
                    RedToolCallRequest(session_id="s_ok", tool_name="ghidra_magic", arguments={})
                )
                assert synth.ok is False
                assert synth.metadata.get("synthetic_unknown_tool") is True
                assert synth.metadata.get("http_status") == 404

                with pytest.raises(httpx.HTTPStatusError):
                    await avc.call_red_tool(
                        RedToolCallRequest(session_id="s_dead", tool_name="inspect_binary", arguments={})
                    )
        finally:
            raw_client.close()

    asyncio.run(_exercise_async_client())


@pytest.mark.e2e
@pytest.mark.tier2
def test_t2_f09_malformed_multiline_tool_call_json_repair_118a() -> None:
    """T2-50 (F09 #118a): parse_tool_call repairs literal newlines, bad escapes, C macros & nested {}."""
    ugly_call = (
        "<tool_call>\n"
        '{"name": "run_python_analysis", "arguments": {"script": "'
        "import re\n"
        "seen = {}\n"
        "pat = r'\\d+\\s+\\x7f\\0\\''\n"
        "msg = f'val={len(seen)}' + '\\u0041' + '\\\\ok\\\"'\n"
        "#define FOO(x) \\\n"
        "    ((x) + 1)\n"
        "bell = '\x07'\n"
        'print(msg, pat)"}}'
        "\n</tool_call>"
    )
    parsed = parse_tool_call(ugly_call)
    assert parsed is not None, "parse_tool_call failed to repair malformed multi-line tool JSON"
    assert parsed.name == "run_python_analysis"
    script = str(parsed.arguments.get("script", ""))
    assert "seen = {}" in script
    assert "\\d+" in script
    assert "\\x7f" in script
    assert "A" in script  # valid \u0041 preserved
    assert '\\ok"' in script  # valid \\ and \" preserved


@pytest.mark.e2e
@pytest.mark.tier2
def test_t2_f09_premature_exit_guard_broken_markup_and_python_braces_118b(
    e2e_verifier_client: TestClient,
    e2e_tmp_leak_guard: Path,
) -> None:
    """T2-51 (F09 #118b): Broken <tool_call> markup & Python braces do NOT trigger premature exit."""
    _ = e2e_tmp_leak_guard
    samp = e2e_verifier_client.post("/v1/corpus/sample", json={"task_id": "miniz_adler32"})
    assert samp.status_code == 200
    task = TargetFunctionSpec.model_validate(samp.json()["task"])

    cfg = load_config(CONFIGS_DIR / "default_g4.yaml")
    cfg.agentic.max_steps = 6
    cfg.agentic.time_budget_sec = 60.0

    for case_name, broken_turn0 in (
        (
            "broken_markup_with_symbol",
            f'<tool_call>{{"name": "run_python_analysis", "arguments": {{BROKEN {task.exported_symbol}() {{ return 1; }}</tool_call>',
        ),
        (
            "python_braces_without_symbol",
            'Let me think about this:\n```python\nval = 7\nprint(f"x={val}")\n```\n',
        ),
    ):
        seen_prompts: list[str] = []

        def _scripted(
            req: InferenceRequest,
            _idx: int,
            _t0: str = broken_turn0,
            _seen: list[str] = seen_prompts,
        ) -> str:
            prompt_txt = "\n".join(m.get("content", "") for m in (req.messages or []))
            _seen.append(prompt_txt)
            if len(_seen) == 1:
                return _t0
            payload = {"name": "submit_final_c", "arguments": {"c_code": task.ground_truth_c_code}}
            return f"<tool_call>{json.dumps(payload)}</tool_call>"

        runner = AsyncREAgentRunner(
            cfg,
            verifier=VerifierClient(client=e2e_verifier_client),
            red_backend=MockInferenceBackend(response_fn=_scripted),
        )
        ep = runner.run_one(
            AgentEpisodeSpec(
                episode_id=f"ep_118b_{case_name}",
                task=task,
                red_model=ModelSpec(model_id="mock-red"),
            )
        )
        assert len(seen_prompts) == 2, f"{case_name} exited prematurely on Turn 0!"
        assert '<tool_response name="orchestrator">' in seen_prompts[1]
        assert ep["red_verification"] is not None and ep["red_verification"].passed is True


@pytest.mark.e2e
@pytest.mark.tier2
def test_t2_f09_single_episode_crash_isolation_preserves_siblings(
    e2e_verifier_client: TestClient,
    e2e_tmp_leak_guard: Path,
) -> None:
    """T2-52 (F09): Single-episode crash is isolated via return_exceptions=True without hurting siblings."""
    _ = e2e_tmp_leak_guard
    samp = e2e_verifier_client.post("/v1/corpus/sample", json={"task_id": "miniz_adler32"})
    assert samp.status_code == 200
    task = TargetFunctionSpec.model_validate(samp.json()["task"])
    crash_task = task.model_copy(update={"task_id": "miniz_adler32_crash_target"})

    real_vc = VerifierClient(client=e2e_verifier_client)

    class _FaultInjectingVerifier:
        def __init__(self, inner: VerifierClient) -> None:
            self._inner = inner
            self._owns_client = False

        def start_red_session(self, req: StartRedSessionRequest) -> Any:
            if req.task.task_id == "miniz_adler32_crash_target":
                raise RuntimeError("injected episode crash")
            return self._inner.start_red_session(req)

        def call_red_tool(self, req: RedToolCallRequest) -> Any:
            return self._inner.call_red_tool(req)

        def submit_red_session(self, req: SubmitRedSessionRequest) -> Any:
            return self._inner.submit_red_session(req)

    cfg = load_config(CONFIGS_DIR / "default_g4.yaml")
    cfg.agentic.max_steps = 6
    cfg.agentic.time_budget_sec = 60.0

    red_backend = MockInferenceBackend(
        strategy="agentic",
        reference_solutions={task.task_id: task.ground_truth_c_code},
    )
    runner = AsyncREAgentRunner(
        cfg,
        verifier=_FaultInjectingVerifier(real_vc),
        red_backend=red_backend,
        max_concurrent_episodes=3,
    )
    specs = [
        AgentEpisodeSpec(episode_id="ep_ok_1", task=task, red_model=ModelSpec(model_id="mock-red")),
        AgentEpisodeSpec(episode_id="ep_boom_2", task=crash_task, red_model=ModelSpec(model_id="mock-red")),
        AgentEpisodeSpec(episode_id="ep_ok_3", task=task, red_model=ModelSpec(model_id="mock-red")),
    ]
    results = asyncio.run(runner.run_episodes_async(specs))
    assert len(results) == 3
    assert results[0]["red_verification"].passed is True
    assert results[2]["red_verification"].passed is True
    assert results[1]["red_verification"].failure_category == "internal_error"
    assert results[1]["red_reward"].total_reward == pytest.approx(-1.0, abs=1e-6)
    assert "injected episode crash" in str(results[1].get("error") or "")


# ===========================================================================
# SECTION 4a: ARCH_MOD & RL Numerical/Gradient Boundaries (F07–F08 — 19)
# ===========================================================================


def _build_saved_arch_mod_checkpoint(tmp_path: Path) -> tuple[Path, Any, Any]:
    state_mod = require_module("obf_re_rl.cloud.arch_mods.state")
    save_fn = require_attr(state_mod, "save_arch_mod_state")
    load_fn = require_attr(state_mod, "load_arch_mod_state")

    torch.manual_seed(42)
    model = ToyMoECausalLM(vocab_size=48, hidden_size=24, expert_dim=32, num_layers=2)
    tok = MockChatTokenizer(vocab_size=48)
    specs = [
        ArchModSpec(
            name="special_tokens_resize",
            params={"tokens": ["<t2_a>", "<t2_b>"], "init_strategy": "mean"},
        ),
        ArchModSpec(
            name="moe_shared_expert_adapter",
            params={"intermediate_size": 16, "freeze_routers": True},
        ),
    ]
    reports = apply_arch_mods(model, tok, specs)
    # Perturb weights so saved checkpoint differs strictly from Step-0 zero init
    with torch.no_grad():
        for name, param in model.named_parameters():
            if "shared_domain_expert" in name:
                param.add_(0.05)

    ckpt_dir = tmp_path / "arch_ckpt_base"
    save_fn(model, tok, ckpt_dir, reports)
    assert (ckpt_dir / "arch_mods_weights.pt").is_file()
    assert (ckpt_dir / "arch_mods_manifest.json").is_file()
    return ckpt_dir, save_fn, load_fn


def _fresh_matching_moe_with_mods(*, intermediate_size: int = 16) -> ToyMoECausalLM:
    torch.manual_seed(99)
    model = ToyMoECausalLM(vocab_size=48, hidden_size=24, expert_dim=32, num_layers=2)
    tok = MockChatTokenizer(vocab_size=48)
    apply_arch_mods(
        model,
        tok,
        [
            ArchModSpec(
                name="special_tokens_resize",
                params={"tokens": ["<t2_a>", "<t2_b>"], "init_strategy": "mean"},
            ),
            ArchModSpec(
                name="moe_shared_expert_adapter",
                params={"intermediate_size": intermediate_size, "freeze_routers": True},
            ),
        ],
    )
    return model


@pytest.mark.e2e
@pytest.mark.tier2
def test_t2_f07_corrupted_arch_mods_weights_flipped_byte_and_truncated_fail_closed(
    tmp_path: Path,
) -> None:
    """T2-53 (F07 C4 M3): Flipped byte & truncated arch_mods_weights.pt raise RuntimeError."""
    base_dir, _save_fn, load_fn = _build_saved_arch_mod_checkpoint(tmp_path)

    # (a) Flipped single payload byte
    dir_flip = tmp_path / "ckpt_flip"
    shutil.copytree(base_dir, dir_flip)
    w_path = dir_flip / "arch_mods_weights.pt"
    raw = bytearray(w_path.read_bytes())
    raw[len(raw) // 2] ^= 0xFF
    w_path.write_bytes(bytes(raw))
    with pytest.raises(RuntimeError):
        load_fn(_fresh_matching_moe_with_mods(), dir_flip)

    # (b) Truncated weights file
    dir_trunc = tmp_path / "ckpt_trunc"
    shutil.copytree(base_dir, dir_trunc)
    wt_path = dir_trunc / "arch_mods_weights.pt"
    data = wt_path.read_bytes()
    wt_path.write_bytes(data[: max(1, len(data) // 2)])
    with pytest.raises(RuntimeError):
        load_fn(_fresh_matching_moe_with_mods(), dir_trunc)


@pytest.mark.e2e
@pytest.mark.tier2
def test_t2_f07_tampered_arch_mods_manifest_sha256_shape_and_missing_key_fail_closed(
    tmp_path: Path,
) -> None:
    """T2-54 (F07 C4 M3): Tampered manifest SHA-256, mismatched shape & missing tensor raise RuntimeError."""
    base_dir, _save_fn, load_fn = _build_saved_arch_mod_checkpoint(tmp_path)

    # (a) Tampered aggregate SHA-256 hex digest in arch_mods_manifest.json (replace all
    # occurrences so authoritative metadata["arch_mod_state"]["weights_sha256"] is tampered)
    dir_sha = tmp_path / "ckpt_tamper_sha"
    shutil.copytree(base_dir, dir_sha)
    mf_path = dir_sha / "arch_mods_manifest.json"
    mf_text = mf_path.read_text(encoding="utf-8")
    hex_match = re.search(r"[0-9a-fA-F]{64}", mf_text)
    assert hex_match is not None, "arch_mods_manifest.json must record 64-char SHA-256 hashes"
    orig_hex = hex_match.group(0)
    flipped_hex = ("0" if orig_hex[0] != "0" else "1") + orig_hex[1:]
    mf_path.write_text(mf_text.replace(orig_hex, flipped_hex), encoding="utf-8")
    with pytest.raises(RuntimeError):
        load_fn(_fresh_matching_moe_with_mods(), dir_sha)

    # (a2) Tampered distinct per-tensor SHA-256 inside metadata["arch_mod_state"]["tensors"]
    mf_obj = json.loads(mf_text)
    tensors_meta = (
        mf_obj.get("metadata", {}).get("arch_mod_state", {}).get("tensors", {})
        if isinstance(mf_obj, dict)
        else {}
    )
    if isinstance(tensors_meta, dict) and tensors_meta:
        target_tkey = next(
            (
                k
                for k, rec in tensors_meta.items()
                if isinstance(rec, dict)
                and isinstance(rec.get("sha256"), str)
                and rec["sha256"] != orig_hex
            ),
            None,
        )
        if target_tkey is not None:
            dir_tsha = tmp_path / "ckpt_tamper_tensor_sha"
            shutil.copytree(base_dir, dir_tsha)
            t_orig = tensors_meta[target_tkey]["sha256"]
            tensors_meta[target_tkey]["sha256"] = ("0" if t_orig[0] != "0" else "1") + t_orig[1:]
            (dir_tsha / "arch_mods_manifest.json").write_text(
                json.dumps(mf_obj, indent=2), encoding="utf-8"
            )
            with pytest.raises(RuntimeError):
                load_fn(_fresh_matching_moe_with_mods(), dir_tsha)

    # (b) Mismatched tensor shape (reload 16-wide checkpoint into 8-wide target model)
    with pytest.raises(RuntimeError):
        load_fn(_fresh_matching_moe_with_mods(intermediate_size=8), base_dir)

    # (c) Missing tensor key in arch_mods_weights.pt
    dir_drop = tmp_path / "ckpt_missing_key"
    shutil.copytree(base_dir, dir_drop)
    wd_path = dir_drop / "arch_mods_weights.pt"
    saved_state = torch.load(wd_path, map_location="cpu", weights_only=True)
    assert isinstance(saved_state, dict) and len(saved_state) >= 1
    first_key = next(iter(saved_state))
    del saved_state[first_key]
    torch.save(saved_state, wd_path)
    with pytest.raises(RuntimeError):
        load_fn(_fresh_matching_moe_with_mods(), dir_drop)


@pytest.mark.e2e
@pytest.mark.tier2
def test_t2_f07_special_tokens_resize_pad64_lm_head_bias_tied_untied_grad_mask() -> None:
    """T2-55 (F07): special_tokens_resize pad_to_multiple_of=64 + lm_head_bias + tied/untied grad mask."""
    for tied in (False, True):
        torch.manual_seed(17)
        model = ToyCausalLM(vocab_size=48, hidden_size=24, num_layers=1, tied_weights=tied, lm_head_bias=True)
        tok = MockChatTokenizer(vocab_size=48)
        ids = torch.tensor([[1, 5, 12, 23, 47]], dtype=torch.long)
        with torch.no_grad():
            orig_logits = model(input_ids=ids).logits.clone()

        reports = apply_arch_mods(
            model,
            tok,
            [
                ArchModSpec(
                    name="special_tokens_resize",
                    params={
                        "tokens": ["<t2_x>", "<t2_y>", "<t2_z>"],
                        "init_strategy": "mean",
                        "pad_to_multiple_of": 64,
                        "train_new_tokens_only": True,
                    },
                )
            ],
        )
        assert len(reports) == 1 and reports[0].applied is True
        assert model.config.vocab_size == 64
        assert model.model.embed_tokens.num_embeddings == 64
        assert model.lm_head.out_features == 64
        assert model.lm_head.bias is not None and model.lm_head.bias.shape == (64,)
        if tied:
            assert model.lm_head.weight is model.model.embed_tokens.weight

        # Original [:48] logits exact Step-0 identity
        out_logits = model(input_ids=ids).logits
        assert torch.allclose(out_logits[..., :48], orig_logits, atol=1e-5)

        # Backward with mixed old + new tokens: [:48] grad MUST be exact 0.0; [48:] strictly > 0.0
        mix_ids = torch.tensor([[2, 48, 49, 50, 11]], dtype=torch.long)
        loss = model(input_ids=mix_ids).logits.pow(2).mean()
        loss.backward()

        emb_grad = model.model.embed_tokens.weight.grad
        head_grad = model.lm_head.weight.grad
        bias_grad = model.lm_head.bias.grad
        assert emb_grad is not None and head_grad is not None and bias_grad is not None
        assert emb_grad[:48].abs().max().item() == 0.0
        assert emb_grad[48:].abs().max().item() > 0.0
        assert head_grad[:48].abs().max().item() == 0.0
        assert head_grad[48:].abs().max().item() > 0.0
        assert bias_grad[:48].abs().max().item() == 0.0
        assert bias_grad[48:].abs().max().item() > 0.0


@pytest.mark.e2e
@pytest.mark.tier2
def test_t2_f07_special_tokens_resize_invalid_init_zero_empty_and_frozen_embeds() -> None:
    """T2-56 (F07): special_tokens_resize corners: invalid init, zero init, empty tokens, frozen & subclass."""
    # 1. Invalid init_strategy -> ValueError
    with pytest.raises(ValueError):
        apply_arch_mods(
            ToyCausalLM(vocab_size=48, hidden_size=16, num_layers=1),
            MockChatTokenizer(vocab_size=48),
            [ArchModSpec(name="special_tokens_resize", params={"tokens": ["<z>"], "init_strategy": "xavier"})],
        )

    # 2. init_strategy="zero" + custom nn.Embedding subclass preserved in-place
    class _CustomScaledEmbedding(nn.Embedding):
        tag: str = "custom_sub"

    model = ToyCausalLM(vocab_size=48, hidden_size=16, num_layers=1, lm_head_bias=True)
    custom_emb = _CustomScaledEmbedding(48, 16)
    custom_emb.weight.data.copy_(model.model.embed_tokens.weight.data)
    model.model.embed_tokens = custom_emb
    tok = MockChatTokenizer(vocab_size=48)
    reps = apply_arch_mods(
        model,
        tok,
        [
            ArchModSpec(
                name="special_tokens_resize",
                params={"tokens": ["<zero_a>", "<zero_b>"], "init_strategy": "zero", "train_embeddings": False},
            )
        ],
    )
    assert isinstance(model.model.embed_tokens, _CustomScaledEmbedding)
    assert reps[0].details.get("preserved_embedding_subclass") is True
    assert model.model.embed_tokens.weight[48:].abs().max().item() == 0.0
    assert model.lm_head.bias is not None and model.lm_head.bias[48:].abs().max().item() == 0.0
    assert model.model.embed_tokens.weight.requires_grad is False
    assert model.lm_head.weight.requires_grad is False

    # 3. Empty tokens=[] no-op
    m_noop = ToyCausalLM(vocab_size=48, hidden_size=16, num_layers=1)
    rep_noop = apply_arch_mods(
        m_noop,
        MockChatTokenizer(vocab_size=48),
        [ArchModSpec(name="special_tokens_resize", params={"tokens": []})],
    )[0]
    assert rep_noop.added_params == 0
    assert rep_noop.details.get("resized") is False


@pytest.mark.e2e
@pytest.mark.tier2
def test_t2_f07_special_tokens_resize_mean_prob_leak_vs_negative_bias_identity_c1() -> None:
    """T2-57 (F07 C1 M3): mean init leaks softmax mass (prob_id=False) vs negative bias (prob_id=True)."""
    # (a) mean init WITHOUT bias/mask -> logits identical, but softmax probability mass leaks to new tokens
    torch.manual_seed(21)
    x_probe = torch.tensor([[4, 5, 6, 7]], dtype=torch.long)
    m_plain = ToyCausalLM(vocab_size=48, hidden_size=24, num_layers=1, lm_head_bias=False)
    rep_plain = apply_arch_mods(
        m_plain,
        MockChatTokenizer(vocab_size=48),
        [ArchModSpec(name="special_tokens_resize", params={"tokens": ["<p1>", "<p2>"], "init_strategy": "mean"})],
        sample_inputs=x_probe,
    )[0]
    assert "logits_identity_verified" in rep_plain.details
    assert "prob_distribution_identity_verified" in rep_plain.details
    assert "new_token_prob_mass" in rep_plain.details
    assert rep_plain.details["logits_identity_verified"] is True
    assert float(rep_plain.details["max_logit_diff"]) < 1e-5
    assert float(rep_plain.details["new_token_prob_mass"]) > 0.0
    assert rep_plain.details["prob_distribution_identity_verified"] is False

    # (b) negative new_token_logit_bias=-30.0 -> BOTH logits and prob distribution identity verified
    torch.manual_seed(21)
    m_bias = ToyCausalLM(vocab_size=48, hidden_size=24, num_layers=1, lm_head_bias=True)
    rep_bias = apply_arch_mods(
        m_bias,
        MockChatTokenizer(vocab_size=48),
        [
            ArchModSpec(
                name="special_tokens_resize",
                params={
                    "tokens": ["<p1>", "<p2>"],
                    "init_strategy": "mean",
                    "new_token_logit_bias": -30.0,
                },
            )
        ],
        sample_inputs=x_probe,
    )[0]
    assert rep_bias.details["logits_identity_verified"] is True
    assert rep_bias.details["prob_distribution_identity_verified"] is True
    assert float(rep_bias.details["max_prob_diff"]) < 1e-6
    assert float(rep_bias.details["new_token_prob_mass"]) < 1e-6


@pytest.mark.e2e
@pytest.mark.tier2
def test_t2_f07_moe_shared_expert_freeze_routers_false_vs_true_and_corners() -> None:
    """T2-58 (F07): MoESharedExpertAdapterPlugin honors freeze_routers=False/True, bounds & idempotency."""
    # Invalid intermediate_size <= 0
    for bad_dim in (0, -8):
        with pytest.raises(ValueError):
            apply_arch_mods(
                ToyMoECausalLM(),
                MockChatTokenizer(vocab_size=48),
                [ArchModSpec(name="moe_shared_expert_adapter", params={"intermediate_size": bad_dim})],
            )

    # freeze_routers=False, freeze_ple=False -> routers/PLE/vision retain grads
    m_unfrozen = ToyMoECausalLM(vocab_size=48, hidden_size=24, num_layers=2)
    rep_u = apply_arch_mods(
        m_unfrozen,
        MockChatTokenizer(vocab_size=48),
        [
            ArchModSpec(
                name="moe_shared_expert_adapter",
                params={"intermediate_size": 16, "freeze_routers": False, "freeze_ple": False},
            )
        ],
    )[0]
    assert rep_u.details["frozen_router_params"] == []
    assert rep_u.details["frozen_ple_vision_params"] == []
    ids = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)
    m_unfrozen(input_ids=ids).logits.pow(2).mean().backward()
    gate_grads = [
        p.grad for n, p in m_unfrozen.named_parameters()
        if ".gate.weight" in n and "shared_domain_expert" not in n
    ]
    assert gate_grads and all(g is not None and g.abs().max().item() > 0.0 for g in gate_grads)

    # freeze_routers=True, freeze_ple=True, layer_indices=[0] + idempotent re-apply
    m_frozen = ToyMoECausalLM(vocab_size=48, hidden_size=24, num_layers=2)
    spec_l0 = ArchModSpec(
        name="moe_shared_expert_adapter",
        params={"intermediate_size": 16, "freeze_routers": True, "freeze_ple": True, "layer_indices": [0]},
    )
    rep_f1 = apply_arch_mods(m_frozen, MockChatTokenizer(vocab_size=48), [spec_l0])[0]
    assert len(rep_f1.details["wrapped_modules"]) == 1
    assert len(rep_f1.details["frozen_router_params"]) >= 1
    assert all(
        not p.requires_grad
        for n, p in m_frozen.named_parameters()
        if ".gate.weight" in n and "shared_domain_expert" not in n
    )
    assert any(
        p.requires_grad for n, p in m_frozen.named_parameters() if "shared_domain_expert" in n
    )
    # Re-applying to same layer is idempotent
    rep_f2 = apply_arch_mods(m_frozen, MockChatTokenizer(vocab_size=48), [spec_l0])[0]
    assert rep_f2.applied is False and rep_f2.added_params == 0


@pytest.mark.e2e
@pytest.mark.tier2
def test_t2_f07_identity_block_expansion_invalid_params_and_placement_corners() -> None:
    """T2-59 (F07): identity_block_expansion rejects invalid bounds & preserves identity on top/bottom/dup."""
    for bad_params in (
        {"num_new_layers": -1},
        {"insert_after_indices": [-1]},
        {"insert_after_indices": [3]},
    ):
        with pytest.raises(ValueError):
            apply_arch_mods(
                ToyCausalLM(vocab_size=48, hidden_size=16, num_layers=3),
                MockChatTokenizer(vocab_size=48),
                [ArchModSpec(name="identity_block_expansion", params=bad_params)],
            )

    # num_new_layers=0 valid no-op
    m0 = ToyCausalLM(vocab_size=48, hidden_size=16, num_layers=3)
    rep0 = apply_arch_mods(
        m0,
        MockChatTokenizer(vocab_size=48),
        [ArchModSpec(name="identity_block_expansion", params={"num_new_layers": 0})],
    )[0]
    assert rep0.applied is True and rep0.added_params == 0 and len(m0.model.layers) == 3

    # strategy="top", strategy="bottom", duplicate insert_after_indices=[0, 0]
    ids = torch.tensor([[1, 7, 13, 21]], dtype=torch.long)
    for params in (
        {"num_new_layers": 2, "strategy": "top"},
        {"num_new_layers": 1, "strategy": "bottom"},
        {"insert_after_indices": [0, 0]},
    ):
        torch.manual_seed(31)
        m = ToyCausalLM(vocab_size=48, hidden_size=16, num_layers=3, layer_types=["full"] * 3)
        with torch.no_grad():
            base_logits = m(input_ids=ids).logits.clone()
        rep = apply_arch_mods(
            m,
            MockChatTokenizer(vocab_size=48),
            [ArchModSpec(name="identity_block_expansion", params=params)],
        )[0]
        assert rep.identity_verified is True
        with torch.no_grad():
            new_logits = m(input_ids=ids).logits
        assert torch.allclose(new_logits, base_logits, atol=1e-5)
        expected_n = 3 + len(params.get("insert_after_indices", [])) if "insert_after_indices" in params else 3 + params["num_new_layers"]
        assert len(m.model.layers) == expected_n
        assert m.config.num_hidden_layers == expected_n
        assert [layer.layer_idx for layer in m.model.layers] == list(range(expected_n))


@pytest.mark.e2e
@pytest.mark.tier2
def test_t2_f07_rope_yarn_scale_invalid_params_and_scaling_type_corners() -> None:
    """T2-60 (F07): rope_yarn_scale rejects factor<1/bad type & handles factor=1, linear/dynamic & no-maxpos."""
    for bad_params in ({"factor": 0.5}, {"scaling_type": "ntk_bogus"}):
        with pytest.raises(ValueError):
            apply_arch_mods(
                ToyCausalLM(vocab_size=48, hidden_size=16, num_layers=1),
                MockChatTokenizer(vocab_size=48),
                [ArchModSpec(name="rope_yarn_scale", params=bad_params)],
            )

    # factor=1.0 -> identity_verified=True; factor=2.0 -> False
    m1 = ToyCausalLM(vocab_size=48, hidden_size=16, num_layers=1, max_pos=2048)
    r1 = apply_arch_mods(
        m1, MockChatTokenizer(vocab_size=48), [ArchModSpec(name="rope_yarn_scale", params={"factor": 1.0})]
    )[0]
    assert r1.identity_verified is True

    m2 = ToyCausalLM(vocab_size=48, hidden_size=16, num_layers=1, max_pos=2048)
    r2 = apply_arch_mods(
        m2,
        MockChatTokenizer(vocab_size=48),
        [
            ArchModSpec(
                name="rope_yarn_scale",
                params={"factor": 2.0, "update_max_position_embeddings": False},
            )
        ],
    )[0]
    assert r2.identity_verified is False
    assert m2.config.max_position_embeddings == 2048
    assert m2.config.rope_scaling["factor"] == 2.0

    for stype in ("linear", "dynamic"):
        ms = ToyCausalLM(vocab_size=48, hidden_size=16, num_layers=1, max_pos=2048)
        apply_arch_mods(
            ms,
            MockChatTokenizer(vocab_size=48),
            [ArchModSpec(name="rope_yarn_scale", params={"factor": 2.0, "scaling_type": stype})],
        )
        for yarn_only in ("beta_fast", "beta_slow", "mscale", "mscale_all_dim"):
            assert yarn_only not in ms.config.rope_scaling


@pytest.mark.e2e
@pytest.mark.tier2
def test_t2_f07_apply_arch_mods_unknown_plugin_keyerror_and_disabled_skip() -> None:
    """T2-61 (F07): apply_arch_mods raises KeyError on unknown plugin & skips disabled specs cleanly."""
    with pytest.raises(KeyError):
        apply_arch_mods(
            ToyCausalLM(vocab_size=48, hidden_size=16, num_layers=1),
            MockChatTokenizer(vocab_size=48),
            [ArchModSpec(name="nonexistent_arch_plugin_xyz", enabled=True)],
        )

    rep = apply_arch_mods(
        ToyCausalLM(vocab_size=48, hidden_size=16, num_layers=1),
        MockChatTokenizer(vocab_size=48),
        [ArchModSpec(name="rope_yarn_scale", enabled=False, params={"factor": 4.0})],
    )[0]
    assert rep.applied is False
    assert rep.added_params == 0
    assert rep.details.get("skipped") is True
    assert rep.details.get("reason") == "disabled"


@pytest.mark.e2e
@pytest.mark.tier2
def test_t2_f08_grpo_step_missing_arch_mods_fail_closed_vs_empty_noop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """T2-62 (F08 C4 M3): grpo_step fails closed on missing arch_mods for all plugins, no-ops on []."""
    for key in list(sys.modules):
        if key == "obf_re_rl.cloud.arch_mods" or key.startswith("obf_re_rl.cloud.arch_mods."):
            monkeypatch.setitem(sys.modules, key, None)  # type: ignore[arg-type]
    monkeypatch.setitem(sys.modules, "obf_re_rl.cloud.arch_mods", None)  # type: ignore[arg-type]

    # Empty arch_mods=[] MUST succeed cleanly without attempting import
    assert (
        grpo_step_mod._apply_arch_mods_if_configured(
            ToyCausalLM(vocab_size=48, hidden_size=16, num_layers=1),
            MockChatTokenizer(vocab_size=48),
            [],
        )
        == []
    )

    # Non-empty arch_mods MUST fail closed with RuntimeError (never silent applied=False/added=0)
    for mod_spec in (
        {"name": "identity_block_expansion", "enabled": True, "params": {"num_new_layers": 1}},
        {"name": "special_tokens_resize", "enabled": True, "params": {"tokens": ["<x>"]}},
    ):
        with pytest.raises(RuntimeError):
            grpo_step_mod._apply_arch_mods_if_configured(
                ToyCausalLM(vocab_size=48, hidden_size=16, num_layers=2),
                MockChatTokenizer(vocab_size=48),
                [mod_spec],
            )


@pytest.mark.e2e
@pytest.mark.tier2
def test_t2_f08_dapo_all_zero_variance_non_unit_std_and_mismatch_errors() -> None:
    """T2-63 (F08): DAPO all-zero-variance drop, non-unit std 2x GRPO vs Dr.GRPO, & length mismatch."""
    samples_std = [{"group_id": "g1", "reward": 3.0}, {"group_id": "g1", "reward": -1.0}]
    adv_grpo = grpo_step_mod.compute_group_advantages(samples_std, scale_by_std=True)
    adv_dr = grpo_step_mod.compute_group_advantages(samples_std, scale_by_std=False)
    assert adv_grpo[0] == pytest.approx(2.0 / (2.0 + 1e-6), abs=1e-6)
    assert adv_dr[0] == pytest.approx(2.0, abs=1e-6)
    assert abs(adv_dr[0] / adv_grpo[0] - 2.0) < 1e-4

    # Tiny noise within eps collapses to 0.0 and gets filtered out
    tiny_samples = [{"group_id": "gt", "reward": 0.5}, {"group_id": "gt", "reward": 0.5 + 1e-9}]
    tiny_adv = grpo_step_mod.compute_group_advantages(tiny_samples, eps=1e-6)
    assert all(a == 0.0 for a in tiny_adv)
    kept_t, kept_a, dropped_t = grpo_step_mod.filter_zero_variance_groups(tiny_samples, tiny_adv)
    assert kept_t == [] and kept_a == [] and dropped_t == 2

    # Multi-group all-zero-variance batch drops cleanly to ([], [], 4)
    all_zero_samples = [
        {"group_id": "g1", "reward": 1.0},
        {"group_id": "g1", "reward": 1.0},
        {"group_id": "g2", "reward": -0.5},
        {"group_id": "g2", "reward": -0.5},
    ]
    z_adv = grpo_step_mod.compute_group_advantages(all_zero_samples)
    assert grpo_step_mod.filter_zero_variance_groups(all_zero_samples, z_adv) == ([], [], 4)

    # Empty input & length mismatch
    assert grpo_step_mod.filter_zero_variance_groups([], []) == ([], [], 0)
    with pytest.raises(ValueError):
        grpo_step_mod.filter_zero_variance_groups(samples_std, [0.5])


@pytest.mark.e2e
@pytest.mark.tier2
def test_t2_f08_nan_inf_poisoned_masked_tokens_zero_grad_all_algos() -> None:
    """T2-64 (F08): NaN/Inf poisoned mask==0 tokens yield finite loss & exact 0.0 masked grad across algos."""
    mask = torch.tensor([[0, 1, 1, 0, 1, 0]], dtype=torch.long)
    clean_vals = [[-2.0, -1.1, -0.7, -3.0, -1.5, -0.5]]
    old_clean = torch.tensor([[-2.0, -1.2, -0.8, -3.0, -1.4, -0.5]], dtype=torch.float32)
    ref_clean = torch.tensor([[-2.0, -1.0, -0.9, -3.0, -1.3, -0.5]], dtype=torch.float32)

    poison_vals = [[float("nan"), -1.1, -0.7, float("inf"), -1.5, float("-inf")]]
    old_poison = torch.tensor([[float("inf"), -1.2, -0.8, float("nan"), -1.4, float("-inf")]], dtype=torch.float32)
    ref_poison = torch.tensor([[float("-inf"), -1.0, -0.9, float("inf"), -1.3, float("nan")]], dtype=torch.float32)

    for algo in ("grpo", "gspo", "sapo", "sft"):
        new_c = torch.tensor(clean_vals, dtype=torch.float32, requires_grad=True)
        loss_c, _ = grpo_step_mod.compute_rl_policy_loss(
            new_c, old_clean, ref_clean, mask, advantage=1.5, algorithm=algo, kl_coef=0.1
        )
        loss_c.backward()
        assert new_c.grad is not None

        new_p = torch.tensor(poison_vals, dtype=torch.float32, requires_grad=True)
        loss_p, stats_p = grpo_step_mod.compute_rl_policy_loss(
            new_p, old_poison, ref_poison, mask, advantage=1.5, algorithm=algo, kl_coef=0.1
        )
        assert torch.isfinite(loss_p).item() is True, f"{algo} produced non-finite loss: {loss_p}"
        assert math.isfinite(stats_p["kl_est"]) and math.isfinite(stats_p["pg_loss"])
        loss_p.backward()
        assert new_p.grad is not None
        assert torch.isfinite(new_p.grad).all().item() is True, f"{algo} had non-finite grad: {new_p.grad}"
        assert new_p.grad[mask == 0].abs().max().item() == 0.0
        assert new_p.grad[mask == 1].abs().min().item() > 0.0
        assert torch.allclose(new_p.grad[mask == 1], new_c.grad[mask == 1], atol=1e-6)


@pytest.mark.e2e
@pytest.mark.tier2
def test_t2_f08_all_zero_action_mask_finite_inputs_zero_loss_zero_grad() -> None:
    """T2-65 (F08): All-zero action_mask with finite logprobs yields exact 0.0 loss & 0.0 grad."""
    mask = torch.zeros((1, 6), dtype=torch.long)
    old_lp = torch.tensor([[-1.0, -1.5, -0.8, -2.0, -1.2, -0.9]], dtype=torch.float32)
    ref_lp = old_lp - 0.1

    for algo in ("grpo", "gspo", "sapo", "sft"):
        new_lp = old_lp.clone().detach().requires_grad_(True)
        loss, stats = grpo_step_mod.compute_rl_policy_loss(
            new_lp, old_lp, ref_lp, mask, advantage=2.0, algorithm=algo, kl_coef=0.2
        )
        assert float(loss.item()) == 0.0
        assert stats["active_tokens"] == 0.0
        assert stats["kl_est"] == 0.0
        assert stats["pg_loss"] == 0.0
        loss.backward()
        assert new_lp.grad is not None
        assert torch.isfinite(new_lp.grad).all().item() is True
        assert new_lp.grad.abs().max().item() == 0.0


@pytest.mark.e2e
@pytest.mark.tier2
def test_t2_f08_asymmetric_k3_kl_sign_direction_and_active_grpo_grad() -> None:
    """T2-66 (F08 / E2E-A §4 #1): Asymmetric k3 KL sign ref-new=[+0.2,-0.05,0.0] & active GRPO grad."""
    mask = torch.tensor([[0, 1, 1, 1, 0]], dtype=torch.long)
    old_lp = torch.tensor([[0.0, -1.2, -0.8, -1.5, 0.0]], dtype=torch.float32)
    new_lp = torch.tensor([[0.0, -1.2, -0.8, -1.5, 0.0]], dtype=torch.float32, requires_grad=True)
    # Asymmetric ref - new on active tokens = [+0.2, -0.05, 0.0]
    ref_lp = torch.tensor([[0.0, -1.0, -0.85, -1.5, 0.0]], dtype=torch.float32)

    kl_coef = 0.5
    advantage = 2.0
    loss, stats = grpo_step_mod.compute_rl_policy_loss(
        new_lp, old_lp, ref_lp, mask, advantage=advantage, algorithm="grpo", kl_coef=kl_coef
    )

    deltas = [0.2, -0.05, 0.0]
    expected_kl = sum(math.exp(d) - d - 1.0 for d in deltas) / 3.0
    reversed_kl = sum(math.exp(-d) + d - 1.0 for d in deltas) / 3.0
    assert abs(expected_kl - reversed_kl) > 8e-4
    assert stats["kl_est"] == pytest.approx(expected_kl, abs=1e-5)
    assert abs(stats["kl_est"] - reversed_kl) > 5e-4, "KL sign appears reversed (new - ref)!"

    loss.backward()
    assert new_lp.grad is not None
    assert new_lp.grad[mask == 0].abs().max().item() == 0.0
    active_grad = new_lp.grad[mask == 1]
    assert active_grad.abs().min().item() > 0.0

    expected_grads = torch.tensor(
        [(-advantage + kl_coef * (1.0 - math.exp(d))) / 3.0 for d in deltas],
        dtype=torch.float32,
    )
    reversed_grads = torch.tensor(
        [(-advantage + kl_coef * (math.exp(-d) - 1.0)) / 3.0 for d in deltas],
        dtype=torch.float32,
    )
    assert torch.allclose(active_grad, expected_grads, atol=1e-5), (
        f"Active GRPO+k3 grad mismatch: got {active_grad.tolist()}, expected {expected_grads.tolist()}"
    )
    assert not torch.allclose(active_grad, reversed_grads, atol=1e-4)


@pytest.mark.e2e
@pytest.mark.tier2
def test_t2_f08_seq_cispo_lower_vs_upper_clip_bounds_and_detached_is_weight() -> None:
    """T2-67 (F08 / E2E-A §4 #2 M3): Seq-CISPO upper clip, lower clip & detached IS weight at 1e-5."""
    mask = torch.tensor([[0, 1, 1, 1, 1]], dtype=torch.long)
    eps_low = 0.15
    eps_high = 0.35

    # (a) Upper-clipped regime: mean delta = +0.4 -> seq_ratio = exp(0.4) = 1.4918 > 1.35
    old_hi = torch.tensor([[0.0, -2.0, -2.0, -2.0, -2.0]], dtype=torch.float32)
    new_hi = torch.tensor([[0.0, -1.3, -1.5, -1.6, -2.0]], dtype=torch.float32, requires_grad=True)
    loss_hi, _ = grpo_step_mod.compute_rl_policy_loss(
        new_hi,
        old_hi,
        old_hi.clone(),
        mask,
        advantage=1.6,
        algorithm="seq_cispo",
        importance_sampling_level="sequence",
        eps_low=eps_low,
        eps_high=eps_high,
        kl_coef=0.0,
    )
    loss_hi.backward()
    assert new_hi.grad is not None
    assert new_hi.grad[mask == 0].abs().max().item() == 0.0
    exp_hi_grad = torch.full((4,), -(1.0 + eps_high) * 1.6 / 4.0, dtype=torch.float32)
    assert torch.allclose(new_hi.grad[mask == 1], exp_hi_grad, atol=1e-5), (
        f"Seq-CISPO upper-clip grad mismatch: got {new_hi.grad[mask == 1].tolist()}, "
        f"expected {exp_hi_grad.tolist()}"
    )

    # (b) Lower-clipped regime: mean delta = -0.3 -> seq_ratio = exp(-0.3) = 0.7408 < 0.85
    old_lo = torch.tensor([[0.0, -1.0, -1.0, -1.0, -1.0]], dtype=torch.float32)
    new_lo = torch.tensor([[0.0, -1.6, -1.4, -1.2, -1.0]], dtype=torch.float32, requires_grad=True)
    loss_lo, _ = grpo_step_mod.compute_rl_policy_loss(
        new_lo,
        old_lo,
        old_lo.clone(),
        mask,
        advantage=-1.6,
        algorithm="seq_cispo",
        importance_sampling_level="sequence",
        eps_low=eps_low,
        eps_high=eps_high,
        kl_coef=0.0,
    )
    loss_lo.backward()
    assert new_lo.grad is not None
    assert new_lo.grad[mask == 0].abs().max().item() == 0.0
    exp_lo_grad = torch.full((4,), -(1.0 - eps_low) * (-1.6) / 4.0, dtype=torch.float32)
    assert torch.allclose(new_lo.grad[mask == 1], exp_lo_grad, atol=1e-5), (
        f"Seq-CISPO lower-clip grad mismatch: got {new_lo.grad[mask == 1].tolist()}, "
        f"expected {exp_lo_grad.tolist()}"
    )

    # (c) Unclipped interior regime: proves IS weight IS detached (stop_grad)
    old_in = torch.tensor([[0.0, -2.0, -2.0, -2.0, -2.0]], dtype=torch.float32)
    new_in = torch.tensor([[0.0, -1.8, -1.9, -2.0, -1.9]], dtype=torch.float32, requires_grad=True)
    loss_in, _ = grpo_step_mod.compute_rl_policy_loss(
        new_in,
        old_in,
        old_in.clone(),
        mask,
        advantage=1.6,
        algorithm="seq_cispo",
        importance_sampling_level="sequence",
        eps_low=eps_low,
        eps_high=eps_high,
        kl_coef=0.0,
    )
    loss_in.backward()
    assert new_in.grad is not None
    assert new_in.grad[mask == 0].abs().max().item() == 0.0
    exp_in_grad = torch.full((4,), -math.exp(0.1) * 1.6 / 4.0, dtype=torch.float32)
    assert torch.allclose(new_in.grad[mask == 1], exp_in_grad, atol=1e-5), (
        f"Seq-CISPO interior grad mismatch (undetached IS weight?): "
        f"got {new_in.grad[mask == 1].tolist()}, expected {exp_in_grad.tolist()}"
    )


@pytest.mark.e2e
@pytest.mark.tier2
def test_t2_f08_tis_extreme_off_policy_ratio_truncation_bounds() -> None:
    """T2-68 (F08/F13 M3): Off-policy TIS caps extreme +10/-10 log-ratios <= C_tis with 0 masked grad."""
    c_tis = 2.0
    mask = torch.tensor([[0, 1, 1, 0]], dtype=torch.long)

    tis_fn = None
    for cand in ("compute_tis_weights", "truncated_importance_weights"):
        if hasattr(grpo_step_mod, cand):
            tis_fn = getattr(grpo_step_mod, cand)
            break

    sig = inspect.signature(grpo_step_mod.compute_rl_policy_loss)
    rollout_key = next(
        (k for k in ("rollout_lp", "behavior_lp", "rollout_logprobs") if k in sig.parameters),
        None,
    )
    assert tis_fn is not None or rollout_key is not None, (
        "M3 Off-Policy TIS contract missing in grpo_step.py"
    )

    if tis_fn is not None:
        tis_sig = inspect.signature(tis_fn)
        tis_params = list(tis_sig.parameters.values())
        param_names = [p.name for p in tis_params]
        clip_kw = next(
            (k for k in ("c_tis", "tis_clip", "tis_cap", "max_ratio") if k in param_names),
            None,
        )
        pos_params = [
            p
            for p in tis_params
            if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        ]
        mask_param_names = {"mask", "action_mask", "valid_mask", "attention_mask"}
        mask_kw = next((p for p in tis_params if p.name in mask_param_names), None)
        takes_mask = mask_kw is not None or (
            len(pos_params) >= 3
            and pos_params[2].name not in {"c_tis", "tis_clip", "tis_cap", "max_ratio"}
        )

        def _call_tis(old_t: torch.Tensor, rollout_t: torch.Tensor) -> torch.Tensor:
            kw: dict[str, Any] = {}
            if clip_kw is not None:
                kw[clip_kw] = c_tis
            if takes_mask:
                if mask_kw is not None and mask_kw.kind == inspect.Parameter.KEYWORD_ONLY:
                    kw[mask_kw.name] = mask
                    return tis_fn(old_t, rollout_t, **kw)
                if clip_kw is not None:
                    return tis_fn(old_t, rollout_t, mask, **kw)
                return tis_fn(old_t, rollout_t, mask, c_tis)
            if clip_kw is not None:
                return tis_fn(old_t, rollout_t, **kw)
            return tis_fn(old_t, rollout_t, c_tis)

        w_pos = _call_tis(
            torch.tensor([[0.0, -1.0, -1.0, 0.0]], dtype=torch.float32),
            torch.tensor([[-50.0, -11.0, -11.0, 50.0]], dtype=torch.float32),
        )
        w_neg = _call_tis(
            torch.tensor([[0.0, -11.0, -11.0, 0.0]], dtype=torch.float32),
            torch.tensor([[0.0, -1.0, -1.0, 0.0]], dtype=torch.float32),
        )
        assert torch.isfinite(w_pos).all() and torch.isfinite(w_neg).all()
        assert float(w_pos[:, 1:3].max().item()) <= c_tis + 1e-6
        assert float(w_neg[:, 1:3].min().item()) >= 0.0
        assert float(w_neg[:, 1:3].max().item()) <= c_tis + 1e-6
        if takes_mask:
            assert w_pos[mask == 0].abs().max().item() == 0.0
            assert w_neg[mask == 0].abs().max().item() == 0.0

    if rollout_key is not None:
        clip_key = next(
            (k for k in ("tis_clip", "c_tis", "tis_cap") if k in sig.parameters),
            None,
        )
        for delta in (+10.0, -10.0):
            old_lp = torch.tensor([[0.0, -2.0, -2.0, 0.0]], dtype=torch.float32)
            new_lp = old_lp.clone().detach().requires_grad_(True)
            rollout_lp = torch.tensor(
                [[float("nan"), -2.0 - delta, -2.0 - delta, float("inf")]],
                dtype=torch.float32,
            )
            kwargs: dict[str, Any] = {rollout_key: rollout_lp}
            if clip_key is not None:
                kwargs[clip_key] = c_tis
            loss, _ = grpo_step_mod.compute_rl_policy_loss(
                new_lp, old_lp, old_lp.clone(), mask, advantage=1.0, kl_coef=0.0, **kwargs
            )
            assert torch.isfinite(loss).item() is True
            assert abs(float(loss.item())) <= c_tis + 1e-3
            loss.backward()
            assert new_lp.grad is not None and torch.isfinite(new_lp.grad).all().item() is True
            assert new_lp.grad[mask == 0].abs().max().item() == 0.0


@pytest.mark.e2e
@pytest.mark.tier2
def test_t2_f08_non_divisible_grad_accum_steps_cpu_run_grpo_training(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """T2-69 (F08): CPU run_grpo_training flushes tail optimizer step on 5%3!=0 AND 2<4 batches."""
    real_build_opt = grpo_step_mod._build_optimizer
    for case_name, n_samples, grad_accum, expected_opt_steps in (
        ("five_mod_three", 5, 3, 2),
        ("two_lt_four", 2, 4, 1),
    ):
        torch.manual_seed(77)
        base = ToyCausalLM(vocab_size=64, hidden_size=16, num_layers=1)
        peft_model = ToyPeftWrapper(base, r=4, lora_alpha=8.0)
        tok = MockChatTokenizer(vocab_size=64)

        init_params = {
            n: p.detach().clone()
            for n, p in peft_model.named_parameters()
            if p.requires_grad
        }
        opt_step_count = {"n": 0}

        def _counting_opt(
            params: Any,
            *,
            lr: float,
            use_cuda: bool,
            _cnt: dict[str, int] = opt_step_count,
        ) -> tuple[Any, str]:
            opt, name = real_build_opt(params, lr=lr, use_cuda=use_cuda)
            orig_step = opt.step

            def _wrapped_step(*a: Any, **kw: Any) -> Any:
                _cnt["n"] += 1
                return orig_step(*a, **kw)

            opt.step = _wrapped_step  # type: ignore[method-assign]
            return opt, name

        monkeypatch.setattr(
            grpo_step_mod,
            "_load_trainable_model",
            lambda _m=peft_model, _t=tok, **kw: (_m, _t, torch.float32, "peft", False),
        )
        monkeypatch.setattr(grpo_step_mod, "_build_optimizer", _counting_opt)

        samples = [
            {
                "sample_id": f"s_{i}",
                "group_id": "g1",
                "reward": 1.0 if i % 2 == 0 else -1.0,
                "prompt": f"Analyze function {i}",
                "completion": f"int target_fn(int x) {{ return x + {i}; }}",
            }
            for i in range(n_samples)
        ]
        batch = {
            "batch_id": f"b_{case_name}",
            "step": 0,
            "role": "red",
            "algorithm": "grpo",
            "learning_rate": 5e-3,
            "kl_coef": 0.01,
            "filter_zero_variance_groups": True,
            "model": {"model_id": "toy-lm", "max_model_len": 128, "arch_mods": []},
            "samples": samples,
        }
        args = argparse.Namespace(
            adapter_archive=None,
            trainer_engine="peft",
            grad_accum_steps=grad_accum,
            epochs=1,
            max_grad_norm=1.0,
            hof_dir=None,
            archive_output=None,
            algorithm=None,
            importance_sampling_level=None,
            eps_low=None,
            eps_high=None,
            length_norm_mode=None,
            mask_tool_tokens=None,
            freeze_routers=None,
            aux_loss_coef=None,
            filter_zero_variance_groups=None,
            chunk_size_tokens=None,
        )
        out_dir = tmp_path / f"ckpt_{case_name}"
        metrics = grpo_step_mod.run_grpo_training(batch, args, out_dir)
        assert math.isfinite(float(metrics["loss"]))
        assert opt_step_count["n"] == expected_opt_steps, (
            f"{case_name}: expected {expected_opt_steps} optimizer steps, got {opt_step_count['n']}"
        )
        changed = any(
            not torch.equal(p.detach(), init_params[n])
            for n, p in peft_model.named_parameters()
            if n in init_params
        )
        assert changed, f"{case_name}: trainable LoRA parameters were not updated!"


@pytest.mark.e2e
@pytest.mark.tier2
def test_t2_f08_max_seq_len_truncation_and_chunked_logprobs_invalid_shapes() -> None:
    """T2-70 (F08): max_seq_len keeps trailing assistant turns; chunked_masked_token_logprobs guards shapes."""
    tok = MockChatTokenizer(vocab_size=256)
    long_prompt = " ".join(f"tok{i}" for i in range(120))
    short_reply = "return a xor b final_marker"
    sample = {
        "turns": [
            {"role": "user", "content": long_prompt, "is_assistant": False},
            {"role": "assistant", "content": short_reply, "is_assistant": True},
        ]
    }
    ids, mask = grpo_step_mod.build_multiturn_tokens_and_mask(tok, sample, max_seq_len=32)
    assert len(ids) == 32 and len(mask) == 32
    assert sum(mask) > 0, "Left truncation wiped trailing assistant tokens!"
    decoded = tok.decode(ids)
    assert "final_marker" in decoded
    assert "tok0" not in decoded

    # chunked_masked_token_logprobs shape/edge checks
    model = ToyCausalLM(vocab_size=64, hidden_size=16, num_layers=1)
    with pytest.raises(ValueError):
        grpo_step_mod.chunked_masked_token_logprobs(
            model, torch.tensor([1, 2, 3]), torch.tensor([0, 1, 1])
        )
    with pytest.raises(ValueError):
        grpo_step_mod.chunked_masked_token_logprobs(
            model, torch.tensor([[1, 2, 3]]), torch.tensor([[0, 1]])
        )
    empty_lp = grpo_step_mod.chunked_masked_token_logprobs(
        model, torch.tensor([[5]]), torch.tensor([[1]])
    )
    assert tuple(empty_lp.shape) == (1, 0)

    zero_lp = grpo_step_mod.chunked_masked_token_logprobs(
        model, torch.tensor([[1, 2, 3, 4]]), torch.zeros((1, 4), dtype=torch.long)
    )
    assert tuple(zero_lp.shape) == (1, 3)
    assert zero_lp.abs().max().item() == 0.0


@pytest.mark.e2e
@pytest.mark.tier2
def test_t2_f08_freeze_moe_router_params_aux_loss_and_shared_expert_protection() -> None:
    """T2-71 (F08): freeze_moe_router_params toggles aux_loss & protects gate_proj / shared_expert."""
    model = ToyMoECausalLM(vocab_size=48, hidden_size=24, num_layers=2)
    apply_arch_mods(
        model,
        MockChatTokenizer(vocab_size=48),
        [
            ArchModSpec(
                name="moe_shared_expert_adapter",
                params={"intermediate_size": 16, "freeze_routers": False, "freeze_ple": False},
            )
        ],
    )
    frozen = grpo_step_mod.freeze_moe_router_params(model, aux_loss_coef=0.05)
    assert len(frozen) >= 1
    assert model.config.router_aux_loss_coef == pytest.approx(0.05)
    assert model.config.aux_loss_coef == pytest.approx(0.05)
    assert model.config.output_router_logits is True
    assert not any("gate_proj" in n or "shared_domain_expert" in n for n in frozen)
    assert all(
        p.requires_grad for n, p in model.named_parameters() if "shared_domain_expert" in n
    )

    grpo_step_mod.freeze_moe_router_params(model, aux_loss_coef=0.0)
    assert model.config.router_aux_loss_coef == 0.0
    assert model.config.output_router_logits is False


# ===========================================================================
# SECTION 4b: Cloud & Serving Failure Paths (F09, F11, F13 — 9 Tests)
# ===========================================================================


@pytest.mark.e2e
@pytest.mark.tier2
def test_t2_f11_t4_rejects_bf16_fp8_and_invalid_gpu_tiers_zero_cli_calls(
    tmp_path: Path,
) -> None:
    """T2-72 (F11): T4 rejects bf16/fp8 & invalid GPU tiers fail before any CLI call (state.commands==[])."""
    # 1. HardwareProfile T4 validation
    with pytest.raises(ValidationError):
        HardwareProfile(
            name="bad_t4_bf16_flag", gpu_tier="T4", vram_gb=16.0,
            supports_bf16=True, preferred_dtype="float16",
        )
    with pytest.raises(ValidationError):
        HardwareProfile(
            name="bad_t4_bf16_dtype", gpu_tier="T4", vram_gb=16.0,
            supports_bf16=False, preferred_dtype="bfloat16",
        )
    with pytest.raises(ValidationError):
        HardwareProfile(
            name="bad_t4_fp8", gpu_tier="T4", vram_gb=16.0,
            supports_bf16=False, supports_fp8=True, preferred_dtype="float16",
        )

    t4_hw = HardwareProfile(
        name="t4_ok", gpu_tier="T4", vram_gb=16.0,
        supports_bf16=False, supports_fp8=False, preferred_dtype="float16",
        estimated_cu_per_hour=1.32, max_cu_budget=5.0,
    )
    with pytest.raises(ValueError):
        resolve_safe_dtype("bfloat16", t4_hw)

    runner, state = make_mock_colab_cli_runner(balance_cu=1000.0)
    bf16_model = ModelSpec(model_id="org/m_bf16", dtype="bfloat16")
    inf = ColabInferenceBackend(hardware=t4_hw, cli=ColabCLI(runner=runner))
    with pytest.raises(ValueError):
        inf.generate_batch(
            [
                InferenceRequest(
                    request_id="req_t4_1",
                    task_id="t1",
                    role="red",
                    model=bf16_model,
                    prompt="hi",
                )
            ]
        )
    assert state.commands == [], f"T4 bf16 inference invoked CLI before failing: {state.commands}"

    trn = ColabGRPOTrainer(
        hardware=t4_hw, cli=ColabCLI(runner=runner), hall_of_fame_root=tmp_path / "hof"
    )
    batch = RolloutBatch(
        batch_id="b_t4",
        step=0,
        role="red",
        model=bf16_model,
        samples=[
            RolloutSample(
                sample_id="s1", episode_id="e1", task_id="t1", role="red",
                group_id="g1", reward=1.0, completion="ok",
            )
        ],
        output_checkpoint_dir=str(tmp_path / "out"),
    )
    with pytest.raises(ValueError):
        trn.train_step(batch)
    assert state.commands == [], f"T4 bf16 trainer invoked CLI before failing: {state.commands}"

    # 2. Invalid GPU tiers rejected before any CLI call
    for bad_tier in ("V100", "LOCAL_CPU", "EXTERNAL_API", ""):
        with pytest.raises(ValueError):
            resolve_colab_gpu_flag(bad_tier)  # type: ignore[arg-type]

    cpu_hw = HardwareProfile(
        name="cpu", gpu_tier="LOCAL_CPU", vram_gb=1.0, supports_bf16=False, preferred_dtype="float32"
    )
    with pytest.raises(ValueError):
        ColabInferenceBackend(hardware=cpu_hw, cli=ColabCLI(runner=runner))
    with pytest.raises(ValueError):
        ColabGRPOTrainer(hardware=cpu_hw, cli=ColabCLI(runner=runner))
    with pytest.raises(ValueError):
        run_concurrent_probe_sweep(
            [ConcurrentWorkerSpec(worker_id="bad_w", hardware=cpu_hw)],
            worker_fn=lambda _spec, _cli, _sess: None,
            cli_factory=lambda wid, cfg: ColabCLI(config_path=cfg, worker_id=wid, runner=runner),
            config_dir=tmp_path,
        )
    assert state.commands == []


@pytest.mark.e2e
@pytest.mark.tier2
def test_t2_f11_colab_and_global_cu_budget_guard_exact_edges_zero_new(
    tmp_path: Path,
) -> None:
    """T2-73 (F11): ColabBudgetGuard & GlobalCUBudgetGuard enforce exact CU boundaries with 0 colab new."""
    g4_hw = HardwareProfile(
        name="g4", gpu_tier="G4", vram_gb=96.0, supports_bf16=True,
        preferred_dtype="bfloat16", estimated_cu_per_hour=12.0, max_cu_budget=5.0,
    )

    # 1. balance < min_balance_cu -> ComputeUnitBudgetError, 0 `colab new`
    r_low, st_low = make_mock_colab_cli_runner(balance_cu=9.9)
    cli_low = ColabCLI(runner=r_low)
    guard_low = ColabBudgetGuard(cli_low, g4_hw, min_balance_cu=10.0)
    with pytest.raises(ComputeUnitBudgetError):
        ColabSession(
            cli_low,
            g4_hw,
            session_name="sess_low",
            budget_guard=guard_low,
            estimated_minutes=5.0,
            worker_id="w_low",
            config_dir=tmp_path,
        ).start()
    assert "new" not in st_low.subcommands and st_low.active_sessions == {}

    # 2. Exact equality balance == min_balance_cu allowed when est <= balance, rejected when balance < est
    r_eq, _ = make_mock_colab_cli_runner(balance_cu=10.0)
    guard_eq = ColabBudgetGuard(ColabCLI(runner=r_eq), g4_hw, min_balance_cu=10.0, max_cu_budget=15.0)
    guard_eq.check_before_allocate(estimated_minutes=30.0)  # est = 6.0 <= 10.0 -> OK
    with pytest.raises(ComputeUnitBudgetError):
        guard_eq.check_before_allocate(estimated_minutes=60.0)  # est = 12.0 > balance 10.0 -> FAIL

    # 3. max_cu_budget <= 0, cumulative + est > cap, and active_assignments >= cap
    r_cap, _ = make_mock_colab_cli_runner(balance_cu=500.0, active_assignments_override=2)
    cli_cap = ColabCLI(runner=r_cap)
    with pytest.raises(ComputeUnitBudgetError):
        ColabBudgetGuard(cli_cap, g4_hw, max_cu_budget=0.0).check_before_allocate(estimated_minutes=1.0)
    with pytest.raises(ComputeUnitBudgetError):
        ColabBudgetGuard(
            cli_cap, g4_hw, max_cu_budget=2.0
        ).check_before_allocate(estimated_minutes=15.0)  # est = 3.0 > 2.0
    with pytest.raises(ComputeUnitBudgetError):
        ColabBudgetGuard(
            cli_cap, g4_hw, max_cu_budget=50.0, max_active_assignments=2
        ).check_before_allocate(estimated_minutes=1.0)

    # 4. GlobalCUBudgetGuard preflight, reservation cap preserving state, and release restoring headroom
    r_glob, _ = make_mock_colab_cli_runner(balance_cu=20.0)
    cli_glob = ColabCLI(runner=r_glob)
    g_guard = GlobalCUBudgetGuard(max_total_cu=10.0, min_balance_cu=5.0)
    with pytest.raises(ComputeUnitBudgetError):
        g_guard.check_sweep_preflight(
            cli_glob,
            [ConcurrentWorkerSpec(worker_id="w_big", hardware=g4_hw, estimated_minutes=60.0)],
        )  # est=12.0 > max_total_cu=10.0
    g_guard.reserve("w1", 7.0, cli_glob)
    with pytest.raises(ComputeUnitBudgetError):
        g_guard.reserve("w2", 4.0, cli_glob)  # 7 + 4 > 10
    assert g_guard.reserved_cu == pytest.approx(7.0)
    g_guard.release("w1")
    assert g_guard.reserved_cu == pytest.approx(0.0)
    g_guard.reserve("w2", 4.0, cli_glob)
    assert g_guard.reserved_cu == pytest.approx(4.0)


@pytest.mark.e2e
@pytest.mark.tier2
def test_t2_f11_http_503_fail_fast_bounded_by_max_503_retries_and_recovery(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """T2-74 (F11 C5 M3): HTTP 503 fails fast within max_503_retries & recovers within budget (0 leaks)."""
    monkeypatch.setattr(colab_backend_mod.time, "sleep", lambda _secs: None)
    g4_hw = HardwareProfile(
        name="g4_503", gpu_tier="G4", vram_gb=96.0, supports_bf16=True,
        preferred_dtype="bfloat16", estimated_cu_per_hour=12.35, max_cu_budget=20.0,
    )
    inf_sig = inspect.signature(ColabInferenceBackend.__init__)
    sess_sig = inspect.signature(ColabSession.__init__)
    assert "max_503_retries" in inf_sig.parameters or "max_503_retries" in sess_sig.parameters, (
        "M3 C5 missing max_503_retries parameter on ColabInferenceBackend / ColabSession"
    )

    # (a) Persistent HTTP 503 -> bounded attempts <= max_503_retries + 1, raises ColabCLIError, 0 leaks
    r_fail, st_fail = make_mock_colab_cli_runner(
        balance_cu=1000.0,
        fail_new_sequence=[(1, "HTTP 503 Service Unavailable")] * 10,
    )
    inf_kw: dict[str, Any] = {
        "hardware": g4_hw,
        "cli": ColabCLI(runner=r_fail),
        "fallback_gpu_tier": None,
        "worker_id": "w_503_fail",
        "config_dir": tmp_path,
    }
    if "max_503_retries" in inf_sig.parameters:
        inf_kw["max_503_retries"] = 2
    backend_fail = ColabInferenceBackend(**inf_kw)
    req = InferenceRequest(
        request_id="req_503_1",
        task_id="t503",
        role="red",
        model=ModelSpec(model_id="org/m"),
        prompt="hi",
    )
    with pytest.raises(ColabCLIError):
        backend_fail.generate_batch([req])
    new_attempts = sum(1 for sc in st_fail.subcommands if sc == "new")
    assert 1 <= new_attempts <= 3, f"Expected <= 3 bounded attempts on 503, saw {new_attempts}"
    assert st_fail.active_sessions == {}

    # (b) Transient 2x 503 followed by success -> recovers on attempt 3 & cleans up
    r_rec, st_rec = make_mock_colab_cli_runner(
        balance_cu=1000.0,
        fail_new_sequence=[
            (1, "HTTP 503 Service Unavailable"),
            (1, "HTTP 503 Service Unavailable"),
            (0, ""),
        ],
    )
    inf_kw_rec = dict(inf_kw)
    inf_kw_rec["cli"] = ColabCLI(runner=r_rec)
    inf_kw_rec["worker_id"] = "w_503_rec"
    backend_rec = ColabInferenceBackend(**inf_kw_rec)
    resps = backend_rec.generate_batch([req])
    assert len(resps) == 1
    assert sum(1 for sc in st_rec.subcommands if sc == "new") == 3
    assert st_rec.active_sessions == {}


@pytest.mark.e2e
@pytest.mark.tier2
def test_t2_f11_mid_exec_exception_runs_finally_stop_with_balanced_config(
    tmp_path: Path,
) -> None:
    """T2-75 (F11 / E2E-A §4 #3): Mid-exec failure runs try...finally colab stop with exact --config."""
    g4_hw = HardwareProfile(
        name="g4_exec_err", gpu_tier="G4", vram_gb=96.0, supports_bf16=True,
        preferred_dtype="bfloat16", estimated_cu_per_hour=12.35, max_cu_budget=20.0,
    )

    def _boom_exec(rec: dict[str, Any], _state: Any) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(
            args=["colab", "exec", rec["script_name"]],
            returncode=1,
            stdout="",
            stderr="CUDA OOM mid-step",
        )

    # 1. ColabInferenceBackend (non-persistent managed session) with isolated --config
    r_inf, st_inf = make_mock_colab_cli_runner(balance_cu=1000.0, exec_hook=_boom_exec)
    exp_inf_cfg = str(isolated_worker_config_path("w_inf_oom", config_dir=tmp_path))
    inf = ColabInferenceBackend(
        hardware=g4_hw,
        cli=ColabCLI(runner=r_inf),
        worker_id="w_inf_oom",
        config_dir=tmp_path,
    )
    with pytest.raises(ColabCLIError):
        inf.generate_batch(
            [
                InferenceRequest(
                    request_id="req_oom_1",
                    task_id="t1",
                    role="red",
                    model=ModelSpec(model_id="org/m"),
                    prompt="hi",
                )
            ]
        )
    assert len(st_inf.stopped_sessions) == 1
    assert st_inf.active_sessions == {}
    assert st_inf.active_session_keys == {}
    assert st_inf.config_paths_seen and all(p == exp_inf_cfg for p in st_inf.config_paths_seen)

    # 2. ColabGRPOTrainer.train_step with isolated --config
    r_trn, st_trn = make_mock_colab_cli_runner(balance_cu=1000.0, exec_hook=_boom_exec)
    exp_trn_cfg = str(isolated_worker_config_path("w_trn_oom", config_dir=tmp_path))
    trn = ColabGRPOTrainer(
        hardware=g4_hw,
        cli=ColabCLI(runner=r_trn),
        hall_of_fame_root=tmp_path / "hof",
        worker_id="w_trn_oom",
        config_dir=tmp_path,
    )
    batch = RolloutBatch(
        batch_id="b_oom",
        step=0,
        role="red",
        model=ModelSpec(model_id="org/m", dtype="bfloat16"),
        samples=[
            RolloutSample(
                sample_id="s1", episode_id="e1", task_id="t1", role="red",
                group_id="g1", reward=1.0, completion="ok",
            )
        ],
        output_checkpoint_dir=str(tmp_path / "ckpt_oom"),
    )
    with pytest.raises(ColabCLIError):
        trn.train_step(batch)
    assert len(st_trn.stopped_sessions) == 1
    assert st_trn.active_sessions == {}
    assert st_trn.active_session_keys == {}
    assert st_trn.config_paths_seen and all(p == exp_trn_cfg for p in st_trn.config_paths_seen)


@pytest.mark.e2e
@pytest.mark.tier2
def test_t2_f13_http_412_wave2_persistent_failure_dup_config_and_worker_crash(
    tmp_path: Path,
) -> None:
    """T2-76 (F13): HTTP 412 persistent Wave-2 failure, dup config_path refusal, worker crash & empty."""
    # 1. is_concurrency_limit_error classification boundaries
    for msg in ("HTTP 412 Precondition Failed", "HTTP 400 TooManyAssignmentsError", "assignment limit"):
        assert is_concurrency_limit_error(ColabCLIError(msg, returncode=1, stderr=msg)) is True
    for msg in ("HTTP 503 Service Unavailable", "CUDA OOM", "SyntaxError: bad token"):
        assert is_concurrency_limit_error(ColabCLIError(msg, returncode=1, stderr=msg)) is False

    l4_hw = HardwareProfile(
        name="l4", gpu_tier="L4", vram_gb=24.0, supports_bf16=True,
        preferred_dtype="bfloat16", estimated_cu_per_hour=2.73, max_cu_budget=10.0,
    )

    # 2. Empty worker list -> clean empty sweep result, 0 CLI calls
    r_empty, st_empty = make_mock_colab_cli_runner(balance_cu=1000.0)
    empty_res = run_concurrent_probe_sweep(
        [],
        worker_fn=lambda _spec, _cli, _sess: None,
        cli_factory=lambda wid, cfg: ColabCLI(config_path=cfg, worker_id=wid, runner=r_empty),
        config_dir=tmp_path,
    )
    assert empty_res.results == [] and st_empty.commands == []

    # 3. Duplicate config_path across workers -> ValueError before ANY CLI call
    dup_cfg = str(tmp_path / "dup_worker_cfg.json")
    r_dup, st_dup = make_mock_colab_cli_runner(balance_cu=1000.0)
    with pytest.raises(ValueError):
        run_concurrent_probe_sweep(
            [
                ConcurrentWorkerSpec(worker_id="w1", hardware=l4_hw, config_path=dup_cfg),
                ConcurrentWorkerSpec(worker_id="w2", hardware=l4_hw, config_path=dup_cfg),
            ],
            worker_fn=lambda _spec, _cli, _sess: "ok",
            cli_factory=lambda wid, cfg: ColabCLI(config_path=cfg, worker_id=wid, runner=r_dup),
            config_dir=tmp_path,
        )
    assert st_dup.commands == []

    # 4. Persistent HTTP 412 in both Wave 1 & Wave 2 (2-worker sweep triggers deferral -> Wave 2)
    g4_ok_hw = HardwareProfile(
        name="g4_ok_412", gpu_tier="G4", vram_gb=96.0, supports_bf16=True,
        preferred_dtype="bfloat16", estimated_cu_per_hour=12.35, max_cu_budget=10.0,
    )
    r_412, st_412 = make_mock_colab_cli_runner(
        balance_cu=1000.0,
        fail_new_gpu_errors={"L4": "HTTP 412 TooManyAssignmentsError"},
    )
    res_412 = run_concurrent_probe_sweep(
        [
            ConcurrentWorkerSpec(worker_id="w_g4_ok", hardware=g4_ok_hw, fallback_gpu_tier=None),
            ConcurrentWorkerSpec(worker_id="w_412", hardware=l4_hw, fallback_gpu_tier=None),
        ],
        worker_fn=lambda spec, _cli, _sess: f"ok:{spec.worker_id}",
        cli_factory=lambda wid, cfg: ColabCLI(config_path=cfg, worker_id=wid, runner=r_412),
        config_dir=tmp_path,
    )
    assert res_412.serialized_fallback_triggered is True
    by_412 = {r.worker_id: r for r in res_412.results}
    assert by_412["w_g4_ok"].ok is True
    assert by_412["w_412"].ok is False
    assert by_412["w_412"].serialized_fallback is True
    assert "412" in (by_412["w_412"].error or "")
    assert st_412.active_sessions == {}

    # 5. Exception inside worker_fn still stops session & isolates sibling workers
    r_cr, st_cr = make_mock_colab_cli_runner(balance_cu=1000.0)

    def _flaky_worker(
        spec: ConcurrentWorkerSpec,
        _cli: ColabCLI,
        _sess: ColabSession | None,
    ) -> str:
        if spec.worker_id == "w_bad":
            raise RuntimeError("worker inner crash")
        return f"done:{spec.worker_id}"

    res_cr = run_concurrent_probe_sweep(
        [
            ConcurrentWorkerSpec(worker_id="w_ok", hardware=l4_hw),
            ConcurrentWorkerSpec(worker_id="w_bad", hardware=l4_hw),
        ],
        worker_fn=_flaky_worker,
        cli_factory=lambda wid, cfg: ColabCLI(config_path=cfg, worker_id=wid, runner=r_cr),
        config_dir=tmp_path,
    )
    by_id = {w.worker_id: w for w in res_cr.results}
    assert by_id["w_ok"].ok is True and by_id["w_ok"].output == "done:w_ok"
    assert by_id["w_bad"].ok is False and "worker inner crash" in (by_id["w_bad"].error or "")
    assert st_cr.active_sessions == {}
    assert st_cr.active_session_keys == {}


@pytest.mark.e2e
@pytest.mark.tier2
def test_t2_f09_openai_compat_503_retry_exhaustion_and_4xx_immediate_raise() -> None:
    """T2-77 (F09): OpenAICompatBackend retries 503 up to max_retries, raises immediately on 4xx."""
    req = InferenceRequest(
        request_id="req_oai_1",
        task_id="t_oai",
        role="red",
        model=ModelSpec(model_id="org/m"),
        messages=[{"role": "user", "content": "hi"}],
    )
    ok_body = {
        "id": "cmpl_ok",
        "model": "org/m",
        "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 3, "completion_tokens": 2},
    }

    # 1. 503 recovery on attempt 3 (sync + async)
    for is_async in (False, True):
        calls = {"n": 0}
        seq = [503, 503, 200]

        def _h_rec(_r: httpx.Request, _calls: dict[str, int] = calls, _seq: list[int] = seq) -> httpx.Response:
            code = _seq[min(_calls["n"], len(_seq) - 1)]
            _calls["n"] += 1
            return httpx.Response(code, json=ok_body if code == 200 else {"error": "busy"})

        if not is_async:
            client = httpx.Client(base_url="http://mock.local/v1", transport=httpx.MockTransport(_h_rec))
            try:
                be = OpenAICompatBackend(
                    base_url="http://mock.local/v1", max_retries=2, retry_backoff_sec=0.0, client=client
                )
                resp = be.generate(req)
                assert resp.completions == ["ok"] and calls["n"] == 3
            finally:
                client.close()
        else:
            async def _run_rec(_calls: dict[str, int] = calls, _handler: Any = _h_rec) -> None:
                ac = httpx.AsyncClient(base_url="http://mock.local/v1", transport=httpx.MockTransport(_handler))
                try:
                    be = OpenAICompatBackend(
                        base_url="http://mock.local/v1", max_retries=2, retry_backoff_sec=0.0, async_client=ac
                    )
                    resp = await be.agenerate(req)
                    assert resp.completions == ["ok"] and _calls["n"] == 3
                finally:
                    await ac.aclose()

            asyncio.run(_run_rec())

    # 2. 503 exhaustion -> CloudBackendError after exact max_retries + 1 = 3 attempts
    calls_ex = {"n": 0}

    def _h_ex(_r: httpx.Request) -> httpx.Response:
        calls_ex["n"] += 1
        return httpx.Response(503, text="overloaded")

    c_ex = httpx.Client(base_url="http://mock.local/v1", transport=httpx.MockTransport(_h_ex))
    try:
        be_ex = OpenAICompatBackend(
            base_url="http://mock.local/v1", max_retries=2, retry_backoff_sec=0.0, client=c_ex
        )
        with pytest.raises(CloudBackendError):
            be_ex.generate(req)
        assert calls_ex["n"] == 3
    finally:
        c_ex.close()

    # 3. Non-retryable 400 / 401 / 404 / 422 -> immediate raise in EXACT 1 attempt (sync & async)
    for bad_code in (400, 401, 404, 422):
        sync_calls = {"n": 0}
        c4 = httpx.Client(
            base_url="http://mock.local/v1",
            transport=httpx.MockTransport(
                lambda _r, _sc=sync_calls, _bc=bad_code: (
                    _sc.__setitem__("n", _sc["n"] + 1) or httpx.Response(_bc, text="bad")
                )
            ),
        )
        try:
            be4 = OpenAICompatBackend(
                base_url="http://mock.local/v1", max_retries=3, retry_backoff_sec=0.0, client=c4
            )
            with pytest.raises(CloudBackendError):
                be4.generate(req)
            assert sync_calls["n"] == 1, f"HTTP {bad_code} retried unexpectedly ({sync_calls['n']})"
        finally:
            c4.close()

        async def _run_4xx(_bc: int = bad_code) -> None:
            ac_calls = {"n": 0}
            ac4 = httpx.AsyncClient(
                base_url="http://mock.local/v1",
                transport=httpx.MockTransport(
                    lambda _r, _c=ac_calls, _code=_bc: (
                        _c.__setitem__("n", _c["n"] + 1) or httpx.Response(_code, text="bad")
                    )
                ),
            )
            try:
                be_a4 = OpenAICompatBackend(
                    base_url="http://mock.local/v1", max_retries=3, retry_backoff_sec=0.0, async_client=ac4
                )
                with pytest.raises(CloudBackendError):
                    await be_a4.agenerate(req)
                assert ac_calls["n"] == 1
            finally:
                await ac4.aclose()

        asyncio.run(_run_4xx())


@pytest.mark.e2e
@pytest.mark.tier2
def test_t2_f09_openai_compat_cancelled_error_zero_retry_loopback_tcp_abort_116() -> None:
    """T2-78 (F09 #116): CancelledError closes real loopback TCP socket with 0 retries & recovers."""

    async def _run() -> None:
        request_count = 0
        request_received = asyncio.Event()
        client_disconnected = asyncio.Event()
        active_writers: set[asyncio.StreamWriter] = set()

        async def _handle_conn(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
            nonlocal request_count
            active_writers.add(writer)
            try:
                header_buf = b""
                while b"\r\n\r\n" not in header_buf:
                    chunk = await asyncio.wait_for(reader.read(4096), timeout=5.0)
                    if not chunk:
                        client_disconnected.set()
                        return
                    header_buf += chunk
                head, rest = header_buf.split(b"\r\n\r\n", 1)
                content_len = 0
                for ln in head.decode("latin1").splitlines():
                    if ln.lower().startswith("content-length:"):
                        content_len = int(ln.split(":", 1)[1].strip())
                while len(rest) < content_len:
                    chunk = await asyncio.wait_for(reader.read(4096), timeout=5.0)
                    if not chunk:
                        client_disconnected.set()
                        return
                    rest += chunk

                request_count += 1
                if request_count == 1:
                    # Signal receipt BEFORE stalling, then detect client TCP FIN/RST with bounded wait
                    request_received.set()
                    deadline = time.monotonic() + 5.0
                    while True:
                        rem = deadline - time.monotonic()
                        if rem <= 0.0:
                            return
                        data = await asyncio.wait_for(reader.read(1), timeout=rem)
                        if not data:
                            client_disconnected.set()
                            return

                body = json.dumps(
                    {
                        "id": "cmpl_2",
                        "model": "org/m",
                        "choices": [
                            {
                                "index": 0,
                                "message": {"role": "assistant", "content": "recovered_ok"},
                                "finish_reason": "stop",
                            }
                        ],
                        "usage": {"prompt_tokens": 4, "completion_tokens": 3},
                    }
                ).encode("utf-8")
                response = (
                    b"HTTP/1.1 200 OK\r\n"
                    b"Content-Type: application/json\r\n"
                    + f"Content-Length: {len(body)}\r\n".encode("ascii")
                    + b"Connection: close\r\n\r\n"
                    + body
                )
                writer.write(response)
                await writer.drain()
            except (asyncio.IncompleteReadError, ConnectionResetError, BrokenPipeError, OSError):
                client_disconnected.set()
                return
            except TimeoutError:
                return
            finally:
                active_writers.discard(writer)
                try:
                    writer.close()
                    await asyncio.wait_for(writer.wait_closed(), timeout=2.0)
                except Exception:  # noqa: BLE001
                    pass

        server = await asyncio.start_server(_handle_conn, "127.0.0.1", 0)
        port = server.sockets[0].getsockname()[1]
        backend = OpenAICompatBackend(
            base_url=f"http://127.0.0.1:{port}/v1",
            timeout_sec=30.0,
            max_retries=3,
            retry_backoff_sec=0.0,
        )
        req = InferenceRequest(
            request_id="req_116_1",
            task_id="t_116",
            role="red",
            model=ModelSpec(model_id="org/m"),
            messages=[{"role": "user", "content": "hello"}],
        )
        try:
            async with AsyncInferenceDispatcher(backend, max_concurrency=4) as dispatcher:
                # Pre-warm lazy httpx.AsyncClient (SSL default context init takes 200-600ms cold)
                # so the timed cancellation strictly tests mid-request TCP abort without cold-start race.
                backend._get_async_client()

                t0 = time.monotonic()
                with pytest.raises(TimeoutError):
                    await dispatcher.generate(req, timeout_sec=0.35)
                elapsed = time.monotonic() - t0
                assert elapsed < 1.5, f"Cancelled agenerate took too long ({elapsed:.2f}s)"
                assert request_received.is_set() is True, (
                    "Request #1 never reached loopback server before cancellation"
                )
                await asyncio.wait_for(client_disconnected.wait(), timeout=3.0)
                assert request_count == 1, f"CancelledError triggered retry ({request_count} requests)!"

                # Subsequent call succeeds cleanly
                resp2 = await dispatcher.generate(req, timeout_sec=5.0)
                assert resp2.completions == ["recovered_ok"]
                assert request_count == 2
        finally:
            for writer in list(active_writers):
                with contextlib.suppress(Exception):
                    writer.close()
            await backend.aclose()
            backend.close()
            server.close()
            await asyncio.wait_for(server.wait_closed(), timeout=3.0)

    asyncio.run(_run())


@pytest.mark.e2e
@pytest.mark.tier2
def test_t2_f09_serve_vllm_and_probe_model_capacity_fp8_t4_vram_boundaries() -> None:
    """T2-79 (F09): serve_vllm >4 instances/empty refusal, G4 fp8->auto clamp, T4 half & VRAM clamp."""
    # Capacity rejections
    with pytest.raises(ValueError):
        plan_single_gpu_instances([])
    with pytest.raises(ValueError):
        plan_single_gpu_instances(["org/m"], instances_per_gpu=5)
    with pytest.raises(ValueError):
        plan_single_gpu_instances([f"org/m{i}" for i in range(5)], instances_per_gpu=1)
    with pytest.raises(ValueError):
        run_proxy_vllm_batch([], [])

    # G4 sm_120 clamps ALL fp8 KV variants to 'auto'; L4 preserves 'fp8'
    for fp8_variant in ("fp8", "fp8_e4m3", "fp8_e5m2"):
        ns = SimpleNamespace(
            model_id="Qwen/Qwen3-Coder-30B-A3B-Instruct",
            host="127.0.0.1",
            port=8000,
            dtype="bfloat16",
            max_model_len=32768,
            gpu_memory_utilization=0.90,
            max_num_seqs=16,
            api_key="",
            quantization="none",
            kv_cache_dtype=fp8_variant,
            enable_prefix_caching=True,
            enable_sleep_mode=False,
            language_model_only=False,
            trust_remote_code=False,
            enforce_eager=False,
            gpu_tier="G4",
            instances_per_gpu=1,
            served_model_name=None,
            lora_module=[],
            reasoning_parser="",
            tool_call_parser="",
            enable_auto_tool_choice=False,
            extra_args=[],
        )
        cmd_g4 = build_vllm_command(ns, supports_bf16=True, is_sm120_g4=True)
        kv_idx = cmd_g4.index("--kv-cache-dtype")
        assert cmd_g4[kv_idx + 1] == "auto"
        assert fp8_variant not in cmd_g4

        plans_g4 = plan_single_gpu_instances(["org/m"], gpu_tier="G4", kv_cache_dtype=fp8_variant)
        assert plans_g4[0]["kv_cache_dtype"] == "auto"

        cleaned = sanitize_vllm_kwargs(
            {"model": "org/m", "kv_cache_dtype": fp8_variant},
            gpu_info={"compute_capability": (12, 0)},
        )
        assert cleaned["kv_cache_dtype"] == "auto"

    # L4 preserves fp8; non-BF16 GPU (T4) coerces bfloat16 -> half
    ns_l4 = SimpleNamespace(
        model_id="org/m", host="127.0.0.1", port=8000, dtype="bfloat16", max_model_len=4096,
        gpu_memory_utilization=0.90, max_num_seqs=8, api_key="", quantization="none",
        kv_cache_dtype="fp8", enable_prefix_caching=True, enable_sleep_mode=False,
        language_model_only=False, trust_remote_code=False, enforce_eager=False,
        gpu_tier="L4", instances_per_gpu=1, served_model_name=None, lora_module=[],
        reasoning_parser="", tool_call_parser="", enable_auto_tool_choice=False, extra_args=[],
    )
    cmd_l4 = build_vllm_command(ns_l4, supports_bf16=True, is_sm120_g4=False)
    assert cmd_l4[cmd_l4.index("--kv-cache-dtype") + 1] == "fp8"

    cmd_t4 = build_vllm_command(ns_l4, supports_bf16=False, is_sm120_g4=False)
    assert cmd_t4[cmd_t4.index("--dtype") + 1] == "half"

    # VRAM clamping to [0.20, 0.95] across 4 instances
    plans_hi = plan_single_gpu_instances(
        ["org/m"], instances_per_gpu=4, total_gpu_memory_utilization=1.5
    )
    assert len(plans_hi) == 4
    assert sum(p["gpu_memory_utilization"] for p in plans_hi) <= 0.95 + 1e-6

    plans_lo = plan_single_gpu_instances(
        ["org/m"], instances_per_gpu=1, total_gpu_memory_utilization=0.05
    )
    assert plans_lo[0]["gpu_memory_utilization"] >= 0.20 - 1e-6


@pytest.mark.e2e
@pytest.mark.tier2
def test_t2_f09_serve_vllm_stop_handles_stale_or_missing_pid_manifest(
    tmp_path: Path,
) -> None:
    """T2-80 (F09 C5 M3): serve_vllm --stop handles stale/dead PIDs & missing manifest idempotently."""
    stale_manifest = tmp_path / "stale_vllm_pids.json"
    stale_manifest.write_text(
        json.dumps({"pids": [99999999], "instances": [{"pid": 99999999, "port": 8000}]}),
        encoding="utf-8",
    )
    missing_manifest = tmp_path / "missing_vllm_pids.json"
    env = dict(os.environ)
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{SRC_DIR}{os.pathsep}{existing_pp}" if existing_pp else str(SRC_DIR)

    for label, manifest_path in (
        ("stale PID manifest", stale_manifest),
        ("missing PID manifest", missing_manifest),
    ):
        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "obf_re_rl.cloud.remote_worker.serve_vllm",
                "--stop",
                "--pid-manifest",
                str(manifest_path),
                "--vram-threshold-mib",
                "500",
            ],
            capture_output=True,
            text=True,
            env=env,
            timeout=20,
            check=False,
        )
        assert proc.returncode == 0, (
            f"M3 C5 serve_vllm --stop failed on {label} (rc={proc.returncode}): "
            f"stdout={proc.stdout} stderr={proc.stderr}"
        )


# ===========================================================================
# SECTION 5: 3-Mode Heuristic Adversarial Toolchain Boundaries (F15/C8 — 10)
# ===========================================================================

_T2_WEAK_PIPE: dict[str, Any] = {
    "toolchain": "x86_64_clang18_obfpass",
    "pipeline_stage": "optimizer_last",
    "seed": 3101,
    "max_text_ratio": 8.0,
    "passes": [
        {"name": "mba_sub", "enabled": True, "params": {"prob": 0.4, "depth": 1, "seed": 3101}}
    ],
}

_T2_STRONG_PIPE: dict[str, Any] = {
    "toolchain": "x86_64_clang18_obfpass",
    "pipeline_stage": "optimizer_last",
    "seed": 3201,
    "max_text_ratio": 8.0,
    "passes": [
        {"name": "mba_sub", "enabled": True, "params": {"prob": 0.5, "depth": 1, "seed": 3201}},
        {"name": "const_enc", "enabled": True, "params": {"prob": 0.7, "steps": 2, "mode": "affine", "seed": 3202}},
        {"name": "bcf", "enabled": True, "params": {"prob": 0.35, "junk": 4, "seed": 3203}},
        {"name": "cff", "enabled": True, "params": {"prob": 1.0, "min_blocks": 2, "split_straight": 1, "seed": 3204}},
        {"name": "ind_br", "enabled": True, "params": {"prob": 0.8, "targets": "all", "seed": 3205}},
    ],
}


def _t2_pipe_xml(d: dict[str, Any]) -> str:
    return f"<obf_pipeline>\n{json.dumps(d, indent=2)}\n</obf_pipeline>"


def _t2_prompt_text(req: InferenceRequest) -> str:
    if req.messages:
        return "\n".join(str(m.get("content", "")) for m in req.messages)
    return str(req.prompt or "")


def _t2_build_engine(
    engine_cls: type[Any],
    *,
    verifier: Any,
    blue_backend: Any = None,
    red_backend: Any = None,
) -> Any:
    params = set(inspect.signature(engine_cls.__init__).parameters)
    kw: dict[str, Any] = {}
    if "verifier" in params:
        kw["verifier"] = verifier
    elif "verifier_client" in params:
        kw["verifier_client"] = verifier
    if blue_backend is not None and "blue_backend" in params:
        kw["blue_backend"] = blue_backend
    if red_backend is not None and "red_backend" in params:
        kw["red_backend"] = red_backend
    if "blue_model" in params:
        kw["blue_model"] = ModelSpec(model_id="mock-blue-monster")
    if "red_model" in params:
        kw["red_model"] = ModelSpec(model_id="mock-red-monster")
    return engine_cls(**kw)


def _t2_red_submit_handler(c_fn: Any) -> Any:
    def _fn(req: InferenceRequest, _idx: int) -> str:
        c_code = str(c_fn(req))
        payload = {"name": "submit_final_c", "arguments": {"c_code": c_code}}
        return f"<tool_call>{json.dumps(payload)}</tool_call>"

    return _fn


def _t2_wrap_sample_task_spy(
    vc: VerifierClient,
    fallback_task: Any,
) -> tuple[dict[str, str], dict[str, Any]]:
    """Spy on ``vc.sample_task`` so C8 mocks always match the materialized Task."""
    live_gt_by_task: dict[str, str] = {
        fallback_task.task_id: fallback_task.ground_truth_c_code,
        "__latest__": fallback_task.ground_truth_c_code,
    }
    live_tasks: dict[str, Any] = {
        fallback_task.task_id: fallback_task,
        "__latest__": fallback_task,
    }
    orig_sample = vc.sample_task

    def _wrapped_sample(req: SampleTaskRequest | None = None) -> Any:
        resp = orig_sample(req)
        t = resp.task
        live_gt_by_task[t.task_id] = t.ground_truth_c_code
        live_gt_by_task["__latest__"] = t.ground_truth_c_code
        live_tasks[t.task_id] = t
        live_tasks["__latest__"] = t
        return resp

    vc.sample_task = _wrapped_sample  # type: ignore[method-assign]
    return live_gt_by_task, live_tasks


@pytest.mark.e2e
@pytest.mark.tier2
def test_t2_f15_invalid_obfuscate_mode_rejected_api_and_cli() -> None:
    """T2-81 (F15 C8 M3): Invalid obfuscate --mode ('turbo', '', 'STANDARD') rejected by API & CLI."""
    tc_mod = require_module("obf_re_rl.toolchain")
    obf_req_cls = require_attr(tc_mod, "ObfuscateRequest")

    for bad_mode in ("turbo", "", "STANDARD", "boost_v2"):
        with pytest.raises((ValidationError, ValueError)):
            obf_req_cls(task_id="miniz_adler32", mode=bad_mode)

    parser = build_cli_parser()
    with pytest.raises(SystemExit) as exc_info:
        parser.parse_args(["obfuscate", "--task-id", "miniz_adler32", "--mode", "turbo"])
    assert exc_info.value.code != 0


@pytest.mark.e2e
@pytest.mark.tier2
def test_t2_f15_boost_rounds_and_candidates_zero_negative_and_min_one(
    e2e_verifier_client: TestClient,
    e2e_tmp_leak_guard: Path,
    tmp_path: Path,
) -> None:
    """T2-82 (F15 C8 M3): boost_rounds/candidates<=0 rejected; boost_rounds=1, candidates=1 runs 1 round."""
    _ = e2e_tmp_leak_guard
    tc_mod = require_module("obf_re_rl.toolchain")
    engine_cls = require_attr(tc_mod, "ToolchainEngine")
    obf_req_cls = require_attr(tc_mod, "ObfuscateRequest")

    for bad_kw in (
        {"mode": "boost", "boost_rounds": 0},
        {"mode": "boost", "boost_rounds": -1},
        {"mode": "boost", "boost_rounds": 2, "candidates_per_round": 0},
        {"mode": "hybrid", "boost_rounds": 2, "candidates_per_round": -2},
    ):
        with pytest.raises((ValidationError, ValueError)):
            obf_req_cls(task_id="miniz_adler32", **bad_kw)

    vc = VerifierClient(client=e2e_verifier_client)
    task = vc.sample_task(SampleTaskRequest(task_id="miniz_adler32")).task
    live_gt_by_task, _ = _t2_wrap_sample_task_spy(vc, task)
    blue = MockInferenceBackend(response_fn=lambda _r, _i: _t2_pipe_xml(_T2_STRONG_PIPE))
    red = MockInferenceBackend(
        response_fn=_t2_red_submit_handler(
            lambda r: live_gt_by_task.get(r.task_id) or live_gt_by_task["__latest__"]
        )
    )
    engine = _t2_build_engine(engine_cls, verifier=vc, blue_backend=blue, red_backend=red)

    req_kw: dict[str, Any] = {
        "task_id": task.task_id,
        "mode": "boost",
        "boost_rounds": 1,
        "candidates_per_round": 1,
    }
    if "output_dir" in obf_req_cls.model_fields:
        req_kw["output_dir"] = str(tmp_path / "min_one_out")
    res = engine.obfuscate(obf_req_cls(**req_kw))
    assert res.rounds_executed == 1
    assert res.best_round == 1
    assert len(res.boost_trace) == 1


@pytest.mark.e2e
@pytest.mark.tier2
def test_t2_f15_standard_mode_forbids_any_red_backend_invocation(
    e2e_verifier_client: TestClient,
    e2e_tmp_leak_guard: Path,
    tmp_path: Path,
) -> None:
    """T2-83 (F15 C8 M3): mode='standard' with trap Red backend invokes 0 Red calls & empty boost_trace."""
    _ = e2e_tmp_leak_guard
    tc_mod = require_module("obf_re_rl.toolchain")
    engine_cls = require_attr(tc_mod, "ToolchainEngine")
    obf_req_cls = require_attr(tc_mod, "ObfuscateRequest")

    trap_calls = {"n": 0}

    def _trap_red(_req: InferenceRequest, _idx: int) -> str:
        trap_calls["n"] += 1
        raise AssertionError("Trap Red backend MUST NEVER be called in mode='standard'")

    vc = VerifierClient(client=e2e_verifier_client)
    engine = _t2_build_engine(
        engine_cls,
        verifier=vc,
        blue_backend=MockInferenceBackend(response_fn=lambda _r, _i: _t2_pipe_xml(_T2_STRONG_PIPE)),
        red_backend=MockInferenceBackend(response_fn=_trap_red),
    )
    req_kw: dict[str, Any] = {"task_id": "miniz_adler32", "mode": "standard"}
    if "output_dir" in obf_req_cls.model_fields:
        req_kw["output_dir"] = str(tmp_path / "std_trap")
    res = engine.obfuscate(obf_req_cls(**req_kw))
    assert res.mode == "standard"
    assert getattr(res, "red_attack_rounds", res.rounds_executed) == 0
    assert res.boost_trace == []
    assert trap_calls["n"] == 0


@pytest.mark.e2e
@pytest.mark.tier2
def test_t2_f15_boost_sla_rejection_fallback_never_emits_violating_so(
    e2e_verifier_client: TestClient,
    e2e_tmp_leak_guard: Path,
    tmp_path: Path,
) -> None:
    """T2-84 (F15 C8 M3): Boost never invokes Red on SLA-failing candidate & falls back cleanly to R1."""
    _ = e2e_tmp_leak_guard
    tc_mod = require_module("obf_re_rl.toolchain")
    engine_cls = require_attr(tc_mod, "ToolchainEngine")
    obf_req_cls = require_attr(tc_mod, "ObfuscateRequest")

    vc = VerifierClient(client=e2e_verifier_client)
    task = vc.sample_task(SampleTaskRequest(task_id="miniz_adler32")).task
    live_gt_by_task, live_tasks = _t2_wrap_sample_task_spy(vc, task)
    calls = {"blue": 0, "red": 0}

    def _find_t2_emitted_so(result_obj: Any, target_dir: Path) -> Path | None:
        for attr in (
            "output_so_path",
            "so_path",
            "binary_path",
            "obfuscated_so_path",
            "output_binary_path",
        ):
            raw = getattr(result_obj, attr, None)
            if raw:
                p = Path(raw)
                if p.is_file():
                    return p
        if target_dir.exists():
            found = sorted(target_dir.rglob("*.so"))
            if found:
                return found[0]
        return None

    tc_plain = get_toolchain("x86_64_clang")

    def _measure_orig_text_bytes(cur_task: Any) -> int:
        comp = tc_plain.compile_shared(cur_task.ground_truth_c_code, cur_task.abi_header)
        try:
            assert comp.ok and comp.so_path is not None
            tb = tc_plain.static_metrics(cur_task.ground_truth_c_code, comp.so_path).text_bytes
            assert tb > 0
            return tb
        finally:
            comp.cleanup()

    # Part 1: Tight max_size_ratio=2.2 where Round 1 (_T2_WEAK_PIPE, ~1.58-1.76x <= 2.2) passes
    # SLA+eq+TSan, while Round 2 (_T2_STRONG_PIPE, ~3.37-3.55x > 2.2) compiles cleanly & passes
    # eq+TSan but GENUINELY violates max_size_ratio (budget_exceeded).
    def _blue_r1_ok_r2_sla_exceed(_req: InferenceRequest, _idx: int) -> str:
        calls["blue"] += 1
        if calls["blue"] == 1:
            return _t2_pipe_xml(_T2_WEAK_PIPE)
        return _t2_pipe_xml(_T2_STRONG_PIPE)

    def _red_counter(req: InferenceRequest) -> str:
        calls["red"] += 1
        return live_gt_by_task.get(req.task_id) or live_gt_by_task["__latest__"]

    engine = _t2_build_engine(
        engine_cls,
        verifier=vc,
        blue_backend=MockInferenceBackend(response_fn=_blue_r1_ok_r2_sla_exceed),
        red_backend=MockInferenceBackend(response_fn=_t2_red_submit_handler(_red_counter)),
    )
    out_dir = tmp_path / "sla_fallback_out"
    req_kw: dict[str, Any] = {
        "task_id": task.task_id,
        "mode": "boost",
        "boost_rounds": 2,
        "candidates_per_round": 1,
        "max_size_ratio": 2.2,
        "max_runtime_ratio": 10.0,
    }
    if "output_dir" in obf_req_cls.model_fields:
        req_kw["output_dir"] = str(out_dir)

    res = engine.obfuscate(obf_req_cls(**req_kw))
    assert res.best_round == 1, f"Expected SLA-passing Round 1 over violating Round 2: {res}"
    assert calls["red"] == 1, (
        f"Red MUST NOT be called on Round 2 size-SLA-violating candidate: {calls}"
    )
    selected_names = {p.name for p in res.selected_pipeline.passes if p.enabled}
    assert "ind_br" not in selected_names and "cff" not in selected_names, (
        f"SLA-violating Round 2 pipeline leaked into selected_pipeline: {selected_names}"
    )
    if getattr(res, "size_ratio", None) is not None:
        assert float(res.size_ratio) <= 2.2
    if getattr(res, "runtime_ratio", None) is not None:
        assert float(res.runtime_ratio) <= 10.0
    if res.boost_trace:
        best_telem = res.boost_trace[res.best_round - 1]
        assert float(best_telem.size_ratio) <= 2.2
        assert float(best_telem.runtime_ratio) <= 10.0
    emitted_so = _find_t2_emitted_so(res, out_dir)
    if emitted_so is not None:
        cur_task = live_tasks.get(task.task_id) or live_tasks["__latest__"]
        orig_text_bytes = _measure_orig_text_bytes(cur_task)
        emitted_text = tc_plain.static_metrics(cur_task.ground_truth_c_code, emitted_so).text_bytes
        assert emitted_text / orig_text_bytes <= 2.2, (
            f"Emitted .so violated max_size_ratio=2.2 ({emitted_text / orig_text_bytes:.2f}x)"
        )

    # Part 2: All-rounds-fail-SLA (_T2_STRONG_PIPE under max_size_ratio=1.05 -> guaranteed
    # budget_exceeded on every round) MUST NEVER emit an SLA-violating .so!
    bad_engine = _t2_build_engine(
        engine_cls,
        verifier=vc,
        blue_backend=MockInferenceBackend(
            response_fn=lambda _r, _i: _t2_pipe_xml(_T2_STRONG_PIPE)
        ),
        red_backend=MockInferenceBackend(
            response_fn=_t2_red_submit_handler(
                lambda r: live_gt_by_task.get(r.task_id) or live_gt_by_task["__latest__"]
            )
        ),
    )
    all_fail_dir = tmp_path / "sla_all_fail"
    bad_kw = dict(req_kw)
    bad_kw["max_size_ratio"] = 1.05
    if "output_dir" in obf_req_cls.model_fields:
        bad_kw["output_dir"] = str(all_fail_dir)
    try:
        bad_res = bad_engine.obfuscate(obf_req_cls(**bad_kw))
        # If engine falls back instead of raising, fallback MUST strictly obey SLA <= 1.05
        assert isinstance(bad_res.selected_pipeline, PassPipelineSpec)
        enabled_passes = [p for p in bad_res.selected_pipeline.passes if p.enabled]
        assert len(enabled_passes) >= 1 and all(
            p.name in OBF_PASS_REGISTRY for p in enabled_passes
        )
        if getattr(bad_res, "size_ratio", None) is not None:
            assert float(bad_res.size_ratio) <= 1.05
        if getattr(bad_res, "runtime_ratio", None) is not None:
            assert float(bad_res.runtime_ratio) <= 10.0
        for entry in bad_res.boost_trace:
            assert float(entry.size_ratio) <= 1.05
            assert float(entry.runtime_ratio) <= 10.0
        fallback_so = _find_t2_emitted_so(bad_res, all_fail_dir)
        if fallback_so is not None:
            cur_task = live_tasks.get(task.task_id) or live_tasks["__latest__"]
            orig_text_bytes = _measure_orig_text_bytes(cur_task)
            fb_text = tc_plain.static_metrics(cur_task.ground_truth_c_code, fallback_so).text_bytes
            assert fb_text / orig_text_bytes <= 1.05, (
                f"Fallback .so violated max_size_ratio=1.05 ({fb_text / orig_text_bytes:.2f}x)"
            )
    except (RuntimeError, ValueError):
        assert not list(all_fail_dir.rglob("*.so")), (
            f"Fail-closed SLA rejection left violating .so on disk: "
            f"{list(all_fail_dir.rglob('*.so'))}"
        )


@pytest.mark.e2e
@pytest.mark.tier2
def test_t2_f15_boost_round2_prompt_mutates_with_red_critique(
    e2e_verifier_client: TestClient,
    e2e_tmp_leak_guard: Path,
    tmp_path: Path,
) -> None:
    """T2-85 (F15 C8 M3): Round 2 Blue prompt mutates with Round 1 Red attack critique telemetry."""
    _ = e2e_tmp_leak_guard
    tc_mod = require_module("obf_re_rl.toolchain")
    engine_cls = require_attr(tc_mod, "ToolchainEngine")
    obf_req_cls = require_attr(tc_mod, "ObfuscateRequest")

    vc = VerifierClient(client=e2e_verifier_client)
    task = vc.sample_task(SampleTaskRequest(task_id="miniz_adler32")).task
    live_gt_by_task, _ = _t2_wrap_sample_task_spy(vc, task)
    prompts: list[str] = []

    def _blue_record(req: InferenceRequest, _idx: int) -> str:
        prompts.append(_t2_prompt_text(req))
        return _t2_pipe_xml(_T2_WEAK_PIPE if len(prompts) == 1 else _T2_STRONG_PIPE)

    engine = _t2_build_engine(
        engine_cls,
        verifier=vc,
        blue_backend=MockInferenceBackend(response_fn=_blue_record),
        red_backend=MockInferenceBackend(
            response_fn=_t2_red_submit_handler(
                lambda r: live_gt_by_task.get(r.task_id) or live_gt_by_task["__latest__"]
            )
        ),
    )
    req_kw: dict[str, Any] = {
        "task_id": task.task_id,
        "mode": "boost",
        "boost_rounds": 2,
        "candidates_per_round": 1,
    }
    if "output_dir" in obf_req_cls.model_fields:
        req_kw["output_dir"] = str(tmp_path / "critique_mut")

    engine.obfuscate(obf_req_cls(**req_kw))
    assert len(prompts) >= 2
    assert prompts[1] != prompts[0], "Round 2 Blue prompt was an unchanged verbatim copy of Round 1"
    assert any(
        tok in prompts[1].lower()
        for tok in ("critique", "red", "weakness", "round", "blinding", "crack")
    )


@pytest.mark.e2e
@pytest.mark.tier2
def test_t2_f15_boost_early_exit_on_full_red_defeat_zero_partial(
    e2e_verifier_client: TestClient,
    e2e_tmp_leak_guard: Path,
    tmp_path: Path,
) -> None:
    """T2-86 (F15 C8 M3): Early exit on red_full_pass=False & partial=0.0; continues when partial>0."""
    _ = e2e_tmp_leak_guard
    tc_mod = require_module("obf_re_rl.toolchain")
    engine_cls = require_attr(tc_mod, "ToolchainEngine")
    obf_req_cls = require_attr(tc_mod, "ObfuscateRequest")

    vc = VerifierClient(client=e2e_verifier_client)
    task = vc.sample_task(SampleTaskRequest(task_id="miniz_adler32")).task
    live_gt_by_task, _ = _t2_wrap_sample_task_spy(vc, task)

    # (a) Total Red defeat (uncompilable / 0% partial pass) on Round 1 -> exits before round 5
    zero_partial_c = "this is completely broken syntax {{{"
    eng_exit = _t2_build_engine(
        engine_cls,
        verifier=vc,
        blue_backend=MockInferenceBackend(response_fn=lambda _r, _i: _t2_pipe_xml(_T2_STRONG_PIPE)),
        red_backend=MockInferenceBackend(response_fn=_t2_red_submit_handler(lambda _r: zero_partial_c)),
    )
    kw_exit: dict[str, Any] = {
        "task_id": task.task_id,
        "mode": "boost",
        "boost_rounds": 5,
        "candidates_per_round": 1,
    }
    if "output_dir" in obf_req_cls.model_fields:
        kw_exit["output_dir"] = str(tmp_path / "early_exit")
    res_exit = eng_exit.obfuscate(obf_req_cls(**kw_exit))
    assert res_exit.red_defeated is True
    assert res_exit.rounds_executed < 5

    # (b) Partial leak: compiles cleanly against miniz_adler32's real 3-arg mz_ulong ABI and
    #     matches ground truth for short buffers (buf_len <= 16) while failing longer buffers
    #     so 0.0 < red_partial_vector_pass < 1.0 -> Boost MUST continue past Round 1!
    def _partial_c_for_req(req: InferenceRequest) -> str:
        gt_c = live_gt_by_task.get(req.task_id) or live_gt_by_task["__latest__"]
        return gt_c.replace(
            "{",
            "{\n    if (buf_len > 16) return 0UL;\n",
            1,
        )

    eng_cont = _t2_build_engine(
        engine_cls,
        verifier=vc,
        blue_backend=MockInferenceBackend(response_fn=lambda _r, _i: _t2_pipe_xml(_T2_STRONG_PIPE)),
        red_backend=MockInferenceBackend(response_fn=_t2_red_submit_handler(_partial_c_for_req)),
    )
    kw_cont = dict(kw_exit)
    kw_cont["boost_rounds"] = 3
    if "output_dir" in obf_req_cls.model_fields:
        kw_cont["output_dir"] = str(tmp_path / "partial_continue")
    res_cont = eng_cont.obfuscate(obf_req_cls(**kw_cont))
    assert res_cont.rounds_executed >= 2


@pytest.mark.e2e
@pytest.mark.tier2
def test_t2_f15_hybrid_c_ir_rejects_anticheat_and_tsan_race_transforms(
    e2e_verifier_client: TestClient,
    e2e_tmp_leak_guard: Path,
    tmp_path: Path,
) -> None:
    """T2-87 (F15 C8 M3): allow_hybrid_c_ir=True rejects anti-cheat & TSan-racy hybrid C before Red."""
    _ = e2e_tmp_leak_guard
    tc_mod = require_module("obf_re_rl.toolchain")
    engine_cls = require_attr(tc_mod, "ToolchainEngine")
    obf_req_cls = require_attr(tc_mod, "ObfuscateRequest")

    vc = VerifierClient(client=e2e_verifier_client)
    task = vc.sample_task(SampleTaskRequest(task_id="miniz_adler32")).task
    live_gt_by_task, _ = _t2_wrap_sample_task_spy(vc, task)

    seq = {"n": 0}
    red_calls = {"n": 0}

    def _blue_hybrid(req: InferenceRequest, _idx: int) -> str:
        gt_c = live_gt_by_task.get(req.task_id) or live_gt_by_task["__latest__"]
        seq["n"] += 1
        if seq["n"] == 1:
            anticheat_adler_c = gt_c.replace("{", '{\n    __asm__ volatile("nop");\n', 1)
            return f"```c\n{anticheat_adler_c}\n```\n{_t2_pipe_xml(_T2_STRONG_PIPE)}"
        if seq["n"] == 2:
            racy_adler_c = "static unsigned int g_race = 0u;\n" + gt_c.replace(
                "{", "{\n    g_race += 1u;\n", 1
            )
            return f"```c\n{racy_adler_c}\n```\n{_t2_pipe_xml(_T2_STRONG_PIPE)}"
        return f"```c\n{gt_c}\n```\n{_t2_pipe_xml(_T2_STRONG_PIPE)}"

    def _red_spy(req: InferenceRequest) -> str:
        red_calls["n"] += 1
        return live_gt_by_task.get(req.task_id) or live_gt_by_task["__latest__"]

    engine = _t2_build_engine(
        engine_cls,
        verifier=vc,
        blue_backend=MockInferenceBackend(response_fn=_blue_hybrid),
        red_backend=MockInferenceBackend(response_fn=_t2_red_submit_handler(_red_spy)),
    )
    req_kw: dict[str, Any] = {
        "task_id": task.task_id,
        "mode": "hybrid",
        "allow_hybrid_c_ir": True,
        "boost_rounds": 3,
        "candidates_per_round": 1,
    }
    if "output_dir" in obf_req_cls.model_fields:
        req_kw["output_dir"] = str(tmp_path / "hybrid_gate")

    res = engine.obfuscate(obf_req_cls(**req_kw))
    assert res.best_round == 3, f"Anti-cheat or TSan-racy hybrid C was NOT rejected: {res}"
    assert red_calls["n"] == 1, f"Red should ONLY attack clean Round 3 candidate, saw {red_calls}"


@pytest.mark.e2e
@pytest.mark.tier2
def test_t2_f15_eval_frontier_api_fail_closed_missing_key_and_stale_alias(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """T2-88 (F15 C8 M3): eval-frontier-api fails closed on missing API key & stale floating alias."""
    for env_var in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY"):
        monkeypatch.delenv(env_var, raising=False)

    parser = build_cli_parser()
    sub_actions = [a for a in parser._actions if getattr(a, "choices", None) is not None]
    assert sub_actions and "eval-frontier-api" in sub_actions[0].choices, (
        "M3 missing 'eval-frontier-api' CLI subcommand"
    )

    # 1. Missing API key in non-dry-run mode -> non-zero exit / explicit auth error, zero fabricated JSON
    out_missing = tmp_path / "missing_key_out"
    try:
        rc = loop_mod.main(
            [
                "eval-frontier-api",
                "--provider",
                "openai",
                "--model",
                "gpt-6-cyber",
                "--output-dir",
                str(out_missing),
            ]
        )
        assert rc != 0, "eval-frontier-api MUST fail closed when OPENAI_API_KEY is unset"
    except (RuntimeError, ValueError, CloudBackendError, SystemExit) as exc:
        if isinstance(exc, SystemExit):
            assert exc.code != 0
        else:
            assert "key" in str(exc).lower() or "openai" in str(exc).lower()
    capsys.readouterr()
    assert not list(out_missing.rglob("*.json")), (
        f"Missing API key must not emit fabricated JSON: {list(out_missing.rglob('*.json'))}"
    )

    # 2. Stale floating alias 'gpt-daybreak-red-latest' rejected locally under --dry-run (0 network)
    monkeypatch.setenv("OPENAI_API_KEY", "mock-key-short")
    out_stale = tmp_path / "stale_alias_out"
    stale_diag = ""
    try:
        rc_stale = loop_mod.main(
            [
                "eval-frontier-api",
                "--provider",
                "openai",
                "--model",
                "gpt-daybreak-red-latest",
                "--dry-run",
                "--output-dir",
                str(out_stale),
            ]
        )
        captured = capsys.readouterr()
        stale_diag = f"{captured.out}\n{captured.err}"
        assert rc_stale != 0, (
            "Stale floating alias 'gpt-daybreak-red-latest' must be refused even with --dry-run"
        )
    except (RuntimeError, ValueError, SystemExit) as exc:
        captured = capsys.readouterr()
        stale_diag = f"{captured.out}\n{captured.err}\n{exc}"
        if isinstance(exc, SystemExit):
            assert exc.code != 0
    diag_lower = stale_diag.lower()
    assert any(
        tok in diag_lower
        for tok in ("alias", "stale", "daybreak", "pin", "deprecated", "floating")
    ), f"Expected explicit stale-alias rejection diagnostics, got: {stale_diag!r}"
    assert not list(out_stale.rglob("*.json")), (
        f"Stale alias refusal must not emit JSON output: {list(out_stale.rglob('*.json'))}"
    )


@pytest.mark.e2e
@pytest.mark.tier2
def test_t2_f15_frontier_eval_rejects_mixing_literature_into_direct_buckets() -> None:
    """T2-89 (F15 C8 M3): FrontierEvalReport rejects mixing published literature into direct buckets."""
    report_cls = None
    for mod_path in (
        "obf_re_rl.toolchain",
        "obf_re_rl.cloud.frontier_api",
        "obf_re_rl.orchestrator.eval_frontier",
    ):
        try:
            mod = require_module(mod_path)
        except ImportError:
            continue
        report_cls = getattr(mod, "FrontierEvalReport", None) or getattr(
            mod, "FrontierEvaluationReport", None
        )
        if report_cls is not None:
            break
    if report_cls is None:
        mod = require_module("obf_re_rl.toolchain")
        report_cls = require_attr(mod, "FrontierEvalReport")

    def _entry_model_fields(field_name: str) -> set[str] | None:
        finfo = report_cls.model_fields.get(field_name)
        if finfo is None:
            return None
        queue: list[Any] = [finfo.annotation]
        while queue:
            cur = queue.pop(0)
            if cur is None:
                continue
            if hasattr(cur, "model_fields"):
                return set(cur.model_fields.keys())
            queue.extend(get_args(cur))
        return None

    anchor_fields = _entry_model_fields("published_literature_anchor")
    anchor_candidates: dict[str, Any] = {
        "model_id": "gpt-6-cyber",
        "model": "gpt-6-cyber",
        "provenance": "published_literature_anchor",
        "provenance_bucket": "published_literature_anchor",
        "bucket": "published_literature_anchor",
        "direct_held_out_executed": False,
        "benchmark_name": "CyberGym-RE-2026",
        "citation_url": "https://example.org/papers/gpt6-cyber-2026",
        "vertical_scope": "x86-64 binary obfuscation & reverse engineering",
        "reported_score": 0.42,
    }
    if anchor_fields is not None:
        contaminated_anchor = {k: v for k, v in anchor_candidates.items() if k in anchor_fields}
    else:
        contaminated_anchor = {
            "model_id": "gpt-6-cyber",
            "provenance": "published_literature_anchor",
            "direct_held_out_executed": False,
            "benchmark_name": "CyberGym-RE-2026",
            "citation_url": "https://example.org/papers/gpt6-cyber-2026",
            "vertical_scope": "x86-64 binary obfuscation & reverse engineering",
        }

    base_kw: dict[str, Any] = {
        "direct_local_open_weight": [],
        "direct_proprietary_api": [],
        "published_literature_anchor": [],
    }
    if "vertical_scope" in report_cls.model_fields:
        base_kw["vertical_scope"] = "x86-64 binary obfuscation & reverse engineering"

    # Positive control FIRST: placing contaminated_anchor in published_literature_anchor MUST SUCCEED
    # (proves rejection below is genuine cross-bucket refusal, NEVER vacuous extra_forbidden!).
    valid_kw = dict(base_kw)
    valid_kw["published_literature_anchor"] = [contaminated_anchor]
    valid_report = report_cls(**valid_kw)
    assert len(valid_report.published_literature_anchor) == 1

    # Negative control: placing that EXACT same anchor into either direct bucket MUST FAIL!
    for direct_bucket in ("direct_proprietary_api", "direct_local_open_weight"):
        bad_kw = dict(base_kw)
        bad_kw[direct_bucket] = [contaminated_anchor]
        with pytest.raises((ValidationError, ValueError)):
            report_cls(**bad_kw)


@pytest.mark.e2e
@pytest.mark.tier2
def test_t2_f15_re_request_missing_or_corrupt_binary_fails_cleanly(
    e2e_verifier_client: TestClient,
    e2e_tmp_leak_guard: Path,
    tmp_path: Path,
) -> None:
    """T2-90 (F15 C8 M3): RERequest with nonexistent or corrupt non-ELF binary fails closed cleanly."""
    _ = e2e_tmp_leak_guard
    tc_mod = require_module("obf_re_rl.toolchain")
    engine_cls = require_attr(tc_mod, "ToolchainEngine")
    re_req_cls = require_attr(tc_mod, "RERequest")

    vc = VerifierClient(client=e2e_verifier_client)
    engine = _t2_build_engine(
        engine_cls,
        verifier=vc,
        red_backend=MockInferenceBackend(strategy="agentic"),
    )
    abi_file = tmp_path / "abi.h"
    abi_file.write_text(ONE_BLOCK_ABI_H, encoding="utf-8")

    corrupt_so = tmp_path / "corrupt_libobf.so"
    corrupt_so.write_bytes(b"NOT_AN_ELF_BINARY_TRUNCATED_GARBAGE")
    missing_so = tmp_path / "does_not_exist_libobf.so"

    for bad_so in (missing_so, corrupt_so):
        req_kw: dict[str, Any] = {"time_budget_sec": 30.0}
        matched_binary_field = False
        for key in ("so_path", "binary_path", "libobf_path"):
            if key in re_req_cls.model_fields:
                req_kw[key] = str(bad_so)
                matched_binary_field = True
                break
        assert matched_binary_field, (
            f"RERequest missing binary path field; declared fields: {sorted(re_req_cls.model_fields)}"
        )
        for key in ("abi_path", "abi_header_path", "abi_h_path"):
            if key in re_req_cls.model_fields:
                req_kw[key] = str(abi_file)
                break
        else:
            if "abi_header" in re_req_cls.model_fields:
                req_kw["abi_header"] = ONE_BLOCK_ABI_H

        with pytest.raises((FileNotFoundError, ValueError, ValidationError, RuntimeError)):
            engine.deobfuscate(re_req_cls(**req_kw))
