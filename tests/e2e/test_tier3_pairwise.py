"""Tier 3 Opaque-Box Cross-Feature Pairwise Integration Tests (``T3.01``–``T3.24``).

Exercises 24 genuine, non-trivial cross-subsystem pairwise interactions across
features ``F01``–``F15`` (hard minimum ``15`` for ``N = 15``; zero
``pytest.skip``, zero ``pytest.xfail``, zero ``@pytest.mark.asyncio``, zero
count-padding parametrization, ``0.00 CU``).

Top-level imports reference ONLY baseline ``b3147b3`` modules; all new M1–M3
modules and symbols are imported inside test bodies via ``require_module`` /
``require_attr`` / ``resolve_arch_mod_name`` so ``pytest --strict-markers
--collect-only`` always exits ``0``.
"""

from __future__ import annotations

import asyncio
import contextlib
import inspect
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import xml.etree.ElementTree as ET
from collections.abc import Callable, Iterator, Sequence
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
import uvicorn
from fastapi.testclient import TestClient
from pydantic import ValidationError
from tests.e2e.helpers import (
    CONFIGS_DIR,
    ONE_BLOCK_ABI_H,
    ONE_BLOCK_C,
    MockChatTokenizer,
    ToyCausalLM,
    ToyClippableLinear,
    ToyMoECausalLM,
    ToyPeftWrapper,
    ToyQwen3_5MoeLM,
    ToyQwen3MoeLM,
    compile_and_run_tsan,
    copy_toy_model,
    docker_list_red_sessions,
    make_mock_colab_cli_runner,
    require_attr,
    require_module,
    resolve_arch_mod_name,
    verify_r2_cfg_blinding,
)

from obf_re_rl import corpus
from obf_re_rl.cloud.arch_mods import apply_arch_mods
from obf_re_rl.cloud.colab_backend import (
    ColabCLI,
    ColabGRPOTrainer,
    ColabInferenceBackend,
)
from obf_re_rl.cloud.mock_backend import MockInferenceBackend, MockRLTrainer
from obf_re_rl.cloud.openai_compat import OpenAICompatBackend
from obf_re_rl.cloud.remote_worker import grpo_step as grpo_step_mod
from obf_re_rl.cloud.remote_worker.probe_model import run_proxy_vllm_batch
from obf_re_rl.orchestrator import config as config_mod
from obf_re_rl.orchestrator.agent_harness import (
    AgentContextManager,
    AgentEpisodeSpec,
    AsyncREAgentRunner,
)
from obf_re_rl.orchestrator.config import (
    HardwareProfile,
    SelfPlayConfig,
    load_config,
)
from obf_re_rl.orchestrator.loop import EpisodeOrchestrator, VerifierClient
from obf_re_rl.orchestrator.prompts import (
    COMPACT_CONTEXT_TOOL_NAME,
    get_prompt_strategy,
    parse_pass_pipeline,
)
from obf_re_rl.protocol import (
    VERIFIER_ENDPOINTS,
    ArchModSpec,
    DeobfuscationSubmission,
    InferenceRequest,
    ModelSpec,
    ObfPassStep,
    ObfuscationSubmission,
    PassPipelineSpec,
    PerturbationSpec,
    RolloutBatch,
    RolloutSample,
    SampleTaskRequest,
    ScoreEpisodeRequest,
    StartRedSessionRequest,
    SubmitRedSessionRequest,
    TargetFunctionSpec,
    VerifyDeobfuscationRequest,
    VerifyObfuscationRequest,
)
from obf_re_rl.registry import PROMPT_STRATEGY_REGISTRY
from obf_re_rl.verifier import (
    diff_harness,
    llvm_passes,
    red_tools,
    scoring,
)
from obf_re_rl.verifier import (
    server as verifier_server,
)
from obf_re_rl.verifier.compiler import (
    BASE_FLAGS,
    LINK_FLAGS,
    find_tool,
    get_toolchain,
    run_tool,
)
from obf_re_rl.verifier.sandbox import build_runner, get_sandbox

pytestmark = [pytest.mark.e2e, pytest.mark.tier3]


# ===========================================================================
# Private Tier-3 Helpers (Never Mutates Frozen conftest.py / helpers.py)
# ===========================================================================


def _discover_attr(mod: Any, candidate_names: Sequence[str], description: str) -> Any:
    """Locate the first matching public attribute from ordered candidates or fail loudly."""
    for name in candidate_names:
        val = getattr(mod, name, None)
        if val is not None:
            return val
    raise AttributeError(
        f"{description}: none of {list(candidate_names)} exported by {getattr(mod, '__name__', mod)}"
    )


def _central_diff_grad(
    loss_fn: Callable[[torch.Tensor], torch.Tensor],
    x_tensor: torch.Tensor,
    *,
    h: float = 1e-3,
) -> torch.Tensor:
    """Compute central finite-difference gradient of scalar ``loss_fn`` wrt ``x_tensor``."""
    base = x_tensor.detach().clone().float()
    grad = torch.zeros_like(base)
    flat_base = base.reshape(-1)
    flat_grad = grad.reshape(-1)
    with torch.no_grad():
        for idx in range(flat_base.numel()):
            pos = flat_base.clone()
            neg = flat_base.clone()
            pos[idx] += h
            neg[idx] -= h
            l_pos = float(loss_fn(pos.view_as(base)).item())
            l_neg = float(loss_fn(neg.view_as(base)).item())
            flat_grad[idx] = (l_pos - l_neg) / (2.0 * h)
    return grad


@contextlib.contextmanager
def _host_uds_verifier_context() -> Iterator[str]:
    """Run live host M1 FastAPI verifier over an AF_UNIX socket (<95B path) with guaranteed teardown."""
    sock_dir = Path(tempfile.mkdtemp(prefix="e2e_t3_uds_", dir="/tmp"))
    sock_dir.chmod(0o700)
    sock_path = sock_dir / "v.sock"
    assert len(str(sock_path)) < 95, f"AF_UNIX path too long: {sock_path}"

    verifier_server._TASK_CACHE.clear()
    app = verifier_server.create_app()
    cfg = uvicorn.Config(app, uds=str(sock_path), log_level="error", access_log=False)
    srv = uvicorn.Server(cfg)
    srv.install_signal_handlers = lambda: None  # type: ignore[method-assign]

    thread = threading.Thread(target=srv.run, daemon=True)
    thread.start()
    try:
        deadline = time.monotonic() + 12.0
        ready = False
        while time.monotonic() < deadline:
            if sock_path.exists():
                try:
                    with VerifierClient(uds_path=str(sock_path), timeout_sec=3.0) as hc:
                        if hc.health().status == "ok":
                            ready = True
                            break
                except Exception:
                    pass
            time.sleep(0.05)
        assert ready, f"Host UDS uvicorn verifier failed to start at {sock_path}"
        yield str(sock_path)
    finally:
        srv.should_exit = True
        thread.join(timeout=8.0)
        verifier_server._TASK_CACHE.clear()
        shutil.rmtree(sock_dir, ignore_errors=True)


def _compile_c_with_opt_and_plugin(
    c_source: str,
    abi_header: str,
    out_dir: Path,
    *,
    opt_flag: str = "-O2",
    pass_pipeline: PassPipelineSpec | None = None,
    extra_env: dict[str, str] | None = None,
    so_name: str = "cand.so",
) -> tuple[Path, Any]:
    """Compile C source under ``opt_flag`` with optional LLVM-18 pass plugin & env."""
    clang = find_tool("clang", "OBF_RE_RL_CLANG")
    out_dir.mkdir(parents=True, exist_ok=True)
    cand_c = out_dir / "cand.c"
    abi_h = out_dir / "abi.h"
    exports = out_dir / "exports.map"
    so_path = out_dir / so_name
    cand_c.write_text(c_source, encoding="utf-8")
    abi_h.write_text(abi_header, encoding="utf-8")
    exports.write_text("{ global: target_fn; local: *; };\n", encoding="ascii")

    flags = [opt_flag if f == "-O2" else f for f in BASE_FLAGS]
    env = dict(os.environ)
    if pass_pipeline is not None:
        plugin = llvm_passes.find_pass_plugin()
        assert plugin is not None and plugin.is_file(), "LLVM-18 libObfPass.so unavailable"
        _pstr, pass_env = llvm_passes.serialize_pass_pipeline(pass_pipeline)
        env.update(pass_env)
        flags.append(f"-fpass-plugin={plugin}")
    if extra_env:
        env.update(extra_env)

    cmd = [
        clang,
        *flags,
        "-I",
        str(out_dir),
        "-o",
        str(so_path),
        str(cand_c),
        *LINK_FLAGS,
        f"-Wl,--version-script={exports}",
    ]
    proc = subprocess.run(
        cmd,
        cwd=out_dir,
        env=env,
        capture_output=True,
        text=True,
        timeout=45.0,
    )
    return so_path, proc


class _ToySwiGLUMLP(nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class _ToyMtpMoeBlock(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        moe_intermediate_size: int,
        shared_expert_intermediate_size: int,
        num_experts: int,
    ) -> None:
        super().__init__()
        self.gate = nn.Linear(hidden_size, num_experts, bias=False)
        self.experts = nn.ModuleList(
            [_ToySwiGLUMLP(hidden_size, moe_intermediate_size) for _ in range(num_experts)]
        )
        self.shared_expert = _ToySwiGLUMLP(hidden_size, shared_expert_intermediate_size)
        self.shared_expert_gate = nn.Linear(hidden_size, 1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weights = F.softmax(self.gate(x), dim=-1)
        out = torch.zeros_like(x)
        for idx, expert in enumerate(self.experts):
            out = out + weights[..., idx : idx + 1] * expert(x)
        if not getattr(self.shared_expert, "_obf_re_rl_disabled", False):
            out = out + torch.sigmoid(self.shared_expert_gate(x)) * self.shared_expert(x)
        return out


class _ToyMtpLayer(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        moe_intermediate_size: int,
        shared_expert_intermediate_size: int,
        num_experts: int,
    ) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(hidden_size)
        self.mlp = _ToyMtpMoeBlock(
            hidden_size,
            moe_intermediate_size,
            shared_expert_intermediate_size,
            num_experts,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.mlp(self.norm(x))


class _ToyQwen3_5MoeWithMtpLM(ToyQwen3_5MoeLM):  # noqa: N801
    """Extends frozen ``ToyQwen3_5MoeLM`` with ``mtp.layers.0`` & ``vision_tower`` for ARCH-1+."""

    def __init__(
        self,
        vocab_size: int = 64,
        hidden_size: int = 32,
        moe_intermediate_size: int = 16,
        shared_expert_intermediate_size: int = 16,
        num_layers: int = 2,
        num_experts: int = 4,
    ) -> None:
        super().__init__(
            vocab_size=vocab_size,
            hidden_size=hidden_size,
            moe_intermediate_size=moe_intermediate_size,
            shared_expert_intermediate_size=shared_expert_intermediate_size,
            num_layers=num_layers,
            num_experts=num_experts,
        )
        self.vision_tower = nn.Module()
        self.vision_tower.q_proj = ToyClippableLinear(hidden_size, hidden_size)
        self.vision_tower.k_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.mtp = nn.Module()
        self.mtp.layers = nn.ModuleList(
            [
                _ToyMtpLayer(
                    hidden_size=hidden_size,
                    moe_intermediate_size=moe_intermediate_size,
                    shared_expert_intermediate_size=shared_expert_intermediate_size,
                    num_experts=num_experts,
                )
            ]
        )

    def forward_mtp(self, hidden: torch.Tensor) -> torch.Tensor:
        h = hidden
        for layer in self.mtp.layers:
            h = layer(h)
        return h


def _expected_agentic_red_and_coupled_blue(
    blue_ver: Any,
    red_ver: Any,
) -> tuple[float, float, float]:
    """Compute independent verbatim expected (red_total, blue_total, r_adv) per C7."""
    assert blue_ver.orig_metrics and blue_ver.candidate_metrics
    assert red_ver.orig_metrics and red_ver.candidate_metrics
    b_solo = scoring.blue_solo_reward(blue_ver)
    mc = scoring.MetricContext(
        red_ver.orig_metrics,
        red_ver.candidate_metrics,
        red_ver.obf_baseline_metrics,
        tool_steps=red_ver.tool_steps,
        tool_cost=red_ver.tool_cost,
        elapsed_sec=red_ver.elapsed_sec,
        time_budget_sec=red_ver.time_budget_sec,
    )
    rec, _ = scoring.weighted_metric("red", mc)
    cfg_rec = scoring.metric_cfg_compression(mc)
    q_comp = 0.65 * rec + 0.35 * cfg_rec
    if red_ver.time_budget_sec and red_ver.time_budget_sec > 0.0:
        time_frac = min(2.0, max(0.0, float(red_ver.elapsed_sec) / float(red_ver.time_budget_sec)))
        e_time = math.exp(-0.8 * time_frac)
        time_effort = 1.0 - math.exp(-0.8 * time_frac)
        tool_effort = 1.0 - math.exp(-0.35 * max(0.0, float(red_ver.tool_cost)))
        anti_tool = 0.65 * time_effort + 0.35 * tool_effort
    else:
        tool_effort = 1.0 - math.exp(-0.35 * max(0.0, float(red_ver.tool_cost)))
        e_time = math.exp(-0.35 * max(0.0, float(red_ver.tool_cost)))
        anti_tool = tool_effort

    red_total = 0.60 + 0.25 * q_comp + 0.15 * e_time
    r_adv = (1.0 - (0.5 + 0.5 * q_comp)) if red_ver.passed else 1.0
    blue_total = 0.25 * b_solo.total_reward + 0.55 * r_adv + 0.20 * anti_tool
    return red_total, blue_total, r_adv


# ===========================================================================
# Group A — Compiler / Perturbation / LLVM-18 / Verifier Pairs (T3.01–T3.06)
# ===========================================================================


def test_t3_01_perturb_profiles_x_dual_stage_llvm_x_opt_levels(
    tmp_path: Path,
    e2e_tmp_leak_guard: Path,
) -> None:
    """T3.01: AST perturbation (light/medium/heavy) x dual_stage LLVM-18 x {-O2,-O3,-Os} + TSan."""
    _ = e2e_tmp_leak_guard
    verifier = scoring.Verifier()
    tasks_by_profile: dict[str, TargetFunctionSpec] = {}
    edit_counts: dict[str, int] = {}

    for prof in ("light", "medium", "heavy"):
        task = corpus.materialize_task(
            "miniz_adler32",
            perturbation=PerturbationSpec(enabled=True, seed=42, profile=prof),
            fuzz_count=16,
        )
        assert task.perturbation is not None
        assert task.perturbed_c_code is not None
        assert task.perturbed_c_code != task.original_c_code
        n_edits = len(task.perturbation.applied_edits)
        tasks_by_profile[prof] = task
        edit_counts[prof] = n_edits

        # Anti-memorization check: submitting unperturbed original C MUST fail differential test.
        orig_res = verifier.verify_deobfuscation(
            VerifyDeobfuscationRequest(
                task=task,
                submission=DeobfuscationSubmission(
                    task_id=task.task_id,
                    c_code=task.original_c_code,
                ),
                enable_sanitizers=False,
            )
        )
        assert orig_res.verification.passed is False
        assert orig_res.verification.functional_equivalence is False
        assert orig_res.verification.failure_category == "functional_mismatch"

    assert 0 < edit_counts["light"] < edit_counts["medium"] < edit_counts["heavy"], edit_counts

    heavy_task = tasks_by_profile["heavy"]
    dual_pipe = PassPipelineSpec(
        toolchain="x86_64_clang18_obfpass",
        pipeline_stage="dual_stage",
        seed=77,
        max_text_ratio=8.0,
        passes=[
            ObfPassStep(
                name="inst_sub",
                stage="pre_o2",
                params={"prob": 0.6, "mode": "poly_mba", "seed": 77},
            ),
            ObfPassStep(
                name="bb_split",
                stage="optimizer_last",
                region="non_loop",
                params={"prob": 0.6, "seed": 78},
            ),
            ObfPassStep(
                name="bcf",
                stage="optimizer_last",
                region="non_loop",
                params={"prob": 0.3, "junk": 3, "seed": 79},
            ),
            ObfPassStep(
                name="const_enc",
                stage="optimizer_last",
                params={"prob": 0.6, "mode": "affine", "arg_mix": 1, "seed": 80},
            ),
        ],
    )

    obf_resp = verifier.verify_obfuscation(
        VerifyObfuscationRequest(
            task=heavy_task,
            submission=ObfuscationSubmission(
                task_id=heavy_task.task_id,
                toolchain="x86_64_clang18_obfpass",
                pass_pipeline=dual_pipe,
            ),
            enable_sanitizers=True,
            plugin_params={"enable_tsan": True, "tsan_threads": 4, "tsan_reps": 2},
        )
    )
    assert obf_resp.verification.passed is True, obf_resp.verification.failure_detail
    assert obf_resp.verification.sanitizer_passed is True
    assert obf_resp.verification.metadata.get("tsan_enabled") is True
    assert obf_resp.verification.metadata.get("tsan_passed") is True

    # Cross-optimization OOD verification across {-O2, -O3, -Os} on 53 visible + 16 salted fuzz
    tc = get_toolchain("x86_64_clang")
    cases = diff_harness.build_cases(heavy_task, salt="t3_01_salt")
    assert len(cases) >= 60
    sbx = get_sandbox()
    orig_outputs = diff_harness.run_orig(heavy_task, cases, tc, sbx)
    runner = build_runner(heavy_task.abi_header, heavy_task.driver_c_code, sanitize=False)
    raw_inputs = [c.data for c in cases]

    text_sizes: dict[str, int] = {}
    for opt in ("-O2", "-O3", "-Os"):
        so_path, proc = _compile_c_with_opt_and_plugin(
            heavy_task.ground_truth_c_code,
            heavy_task.abi_header,
            tmp_path / f"opt_{opt.lstrip('-')}",
            opt_flag=opt,
            pass_pipeline=dual_pipe,
        )
        assert proc.returncode == 0 and so_path.is_file(), proc.stderr
        run_res = sbx.run(so_path, runner, raw_inputs, timeout=15.0)
        assert run_res.ok and len(run_res.outputs) == len(orig_outputs), run_res.detail
        assert run_res.outputs == orig_outputs, f"Functional divergence under {opt}"
        metrics = tc.static_metrics(heavy_task.ground_truth_c_code, so_path)
        text_sizes[opt] = metrics.text_bytes

    assert text_sizes["-Os"] != text_sizes["-O2"], f"Expected -Os != -O2 .text size: {text_sizes}"


def test_t3_02_seven_pass_chain_x_r2_blinding_x_8thread_tsan_x_sla(
    tmp_path: Path,
    e2e_tmp_leak_guard: Path,
) -> None:
    """T3.02: Full 7-pass LLVM-18 chain x verifyFunction x r2 CFG blinding x 8-thread TSan x SLA."""
    _ = e2e_tmp_leak_guard
    task = corpus.materialize_task(
        "siphash_2_4",
        perturbation=PerturbationSpec(enabled=False, profile="none"),
        fuzz_count=16,
    )
    seven_pipe = PassPipelineSpec(
        toolchain="x86_64_clang18_obfpass",
        pipeline_stage="optimizer_last",
        seed=2026,
        max_text_ratio=8.0,
        passes=[
            ObfPassStep(name="bb_split", params={"prob": 0.6, "seed": 2026}),
            ObfPassStep(name="inst_sub", params={"prob": 0.45, "mode": "poly_mba", "seed": 2027}),
            ObfPassStep(name="opaque_loop", params={"prob": 0.35, "seed": 2028}),
            ObfPassStep(name="bcf", params={"prob": 0.25, "junk": 3, "seed": 2029}),
            ObfPassStep(
                name="cff",
                params={"prob": 1.0, "min_blocks": 2, "mba_state": 1, "seed": 2030},
            ),
            ObfPassStep(name="ind_br", params={"prob": 1.0, "key_per_edge": 1, "seed": 2031}),
            ObfPassStep(
                name="const_enc",
                params={"prob": 0.5, "mode": "affine", "arg_mix": 1, "seed": 2032},
            ),
        ],
    )

    # Confirm all 7 passes execute cleanly with OBF_PASS_VERBOSE=1 and zero LLVM verifyFunction errors.
    so_verbose, proc = _compile_c_with_opt_and_plugin(
        task.ground_truth_c_code,
        task.abi_header,
        tmp_path / "verbose_7pass",
        pass_pipeline=seven_pipe,
        extra_env={"OBF_PASS_VERBOSE": "1"},
    )
    assert proc.returncode == 0 and so_verbose.is_file(), proc.stderr
    for pname in ("bb_split", "inst_sub", "opaque_loop", "bcf", "cff", "ind_br", "const_enc"):
        assert f"pass={pname}" in proc.stderr, f"Missing pass={pname} trace in:\n{proc.stderr}"
    assert "Broken function" not in proc.stderr

    # Full verifier SLA + ASan/UBSan check.
    verifier = scoring.Verifier()
    obf_resp = verifier.verify_obfuscation(
        VerifyObfuscationRequest(
            task=task,
            submission=ObfuscationSubmission(
                task_id=task.task_id,
                toolchain="x86_64_clang18_obfpass",
                pass_pipeline=seven_pipe,
            ),
            enable_sanitizers=True,
        )
    )
    v = obf_resp.verification
    assert v.passed is True, v.failure_detail
    assert v.sanitizer_passed is True
    assert v.size_ratio is not None and 1.25 <= v.size_ratio <= 8.0
    assert v.runtime_ratio is not None and v.runtime_ratio <= 10.0

    # Zero TEXTREL / INIT_ARRAY / .obf.rtab relocs + real radare2 CFG blinding > 0.50.
    tc_obf = get_toolchain("x86_64_clang18_obfpass")
    comp = tc_obf.compile_shared(task.ground_truth_c_code, task.abi_header, pass_pipeline=seven_pipe)
    try:
        assert comp.ok and comp.so_path is not None
        readelf = find_tool("readelf")
        dyn = run_tool([readelf, "-dW", str(comp.so_path)], cwd=comp.so_path.parent)
        rel = run_tool([readelf, "-rW", str(comp.so_path)], cwd=comp.so_path.parent)
        assert "TEXTREL" not in dyn.stdout
        assert "INIT_ARRAY" not in dyn.stdout
        assert ".obf.rtab" not in rel.stdout

        r2_stats = verify_r2_cfg_blinding(comp.so_path)
        assert r2_stats["returncode"] == 0
        assert r2_stats["blinding_rate"] > 0.50, f"Weak CFG blinding: {r2_stats}"
    finally:
        comp.cleanup()

    # 8-thread concurrent TSan race freedom + zero global .obf.sink symbol.
    tsan = compile_and_run_tsan(
        task.ground_truth_c_code,
        task.abi_header,
        task.driver_c_code,
        pass_pipeline=seven_pipe,
        num_threads=8,
        calls_per_thread=300,
    )
    assert tsan["compile_ok"] is True, tsan["stderr"]
    assert tsan["has_obf_sink"] is False, tsan["obf_symbols"]
    assert tsan["data_race_detected"] is False, tsan["stderr"]
    assert tsan["ok"] is True, tsan["stderr"]

    # Also confirm Pass 9 stack_alias + poly_mba passes TSan + verifier SLA on miniz_adler32.
    adler = corpus.materialize_task(
        "miniz_adler32",
        perturbation=PerturbationSpec(enabled=False, profile="none"),
        fuzz_count=16,
    )
    eight_pipe = PassPipelineSpec(
        toolchain="x86_64_clang18_obfpass",
        pipeline_stage="optimizer_last",
        seed=901,
        max_text_ratio=8.0,
        passes=[
            *seven_pipe.passes,
            ObfPassStep(name="stack_alias", params={"prob": 0.6, "slots": 8, "decoy_reads": 2}),
        ],
    )
    adler_resp = verifier.verify_obfuscation(
        VerifyObfuscationRequest(
            task=adler,
            submission=ObfuscationSubmission(
                task_id=adler.task_id,
                toolchain="x86_64_clang18_obfpass",
                pass_pipeline=eight_pipe,
            ),
            enable_sanitizers=True,
            plugin_params={"enable_tsan": True, "tsan_threads": 4, "tsan_reps": 2},
        )
    )
    assert adler_resp.verification.passed is True, adler_resp.verification.failure_detail
    assert adler_resp.verification.metadata.get("tsan_passed") is True


def test_t3_03_compile_check_10vecs_x_best_draft_x_grace_autosubmit_x_hidden_fuzz(
    e2e_verifier_client: TestClient,
    e2e_tmp_leak_guard: Path,
) -> None:
    """T3.03: compile_and_check_c (10 visible vecs) x BestDraftTracker x +30s grace x 48 hidden fuzz."""
    _ = e2e_tmp_leak_guard
    vclient = VerifierClient(client=e2e_verifier_client)
    sampled = vclient.sample_task(
        SampleTaskRequest(
            task_id="miniz_adler32",
            fuzz_count=48,
            perturbation=PerturbationSpec(enabled=True, seed=11, profile="medium"),
        )
    )
    task = sampled.task
    pipe4 = PassPipelineSpec(
        toolchain="x86_64_clang18_obfpass",
        pipeline_stage="optimizer_last",
        seed=55,
        passes=[
            ObfPassStep(name="mba_sub", params={"prob": 0.4, "depth": 1, "seed": 55}),
            ObfPassStep(name="const_enc", params={"prob": 0.5, "steps": 1, "seed": 56}),
            ObfPassStep(name="bcf", params={"prob": 0.25, "junk": 3, "seed": 57}),
            ObfPassStep(name="cff", params={"prob": 1.0, "min_blocks": 2, "seed": 58}),
        ],
    )
    blue_sub = ObfuscationSubmission(
        task_id=task.task_id,
        toolchain="x86_64_clang18_obfpass",
        pass_pipeline=pipe4,
    )
    blue_resp = vclient.verify_obfuscation(
        VerifyObfuscationRequest(task=task, submission=blue_sub, enable_sanitizers=True)
    )
    assert blue_resp.verification.passed is True, blue_resp.verification.failure_detail

    cfg = load_config(
        CONFIGS_DIR / "default_g4.yaml",
        overrides={
            "backend": "mock",
            "verifier.enable_sanitizers": True,
            "agentic.time_budget_sec": 2.0,
            "agentic.grace_period_finalize_sec": 1.0,
            "agentic.submit_grace_sec": 30.0,
            "agentic.max_steps": 12,
        },
    )
    red_backend = MockInferenceBackend(
        strategy="agentic_draft_timeout",
        reference_solutions={task.task_id: task.ground_truth_c_code},
        per_turn_delay_sec=0.45,
    )
    runner = AsyncREAgentRunner(
        cfg,
        verifier=vclient,
        red_backend=red_backend,
        max_concurrent_episodes=1,
    )
    spec = AgentEpisodeSpec(
        task=task,
        red_model=ModelSpec(model_id="mock/red-t3-03", prompt_strategy="qwen3"),
        episode_id="t3-03-grace",
        blue_submission=blue_sub,
        blue_verification=blue_resp.verification,
        pass_pipeline=pipe4,
        time_budget_sec=2.0,
    )
    results = asyncio.run(runner.run_episodes_async([spec]))
    assert len(results) == 1
    ep = results[0]

    check_calls = [t for t in ep["tool_trace"] if t["tool_name"] == "compile_and_check_c"]
    assert check_calls and check_calls[0]["ok"] is True
    assert "compiles=yes" in ep["best_draft_status"]
    assert "10/10 match" in ep["best_draft_status"], ep["best_draft_status"]
    assert ep["timed_out"] is True
    assert ep["auto_submitted"] is True
    red_ver = ep["red_verification"]
    assert red_ver.passed is True, red_ver.failure_detail
    assert red_ver.tests_total >= 58, f"Expected visible + 48 hidden fuzz, got {red_ver.tests_total}"
    assert red_ver.tests_passed == red_ver.tests_total
    assert red_ver.sanitizer_passed is True
    assert ep["red_reward"].sla_passed is True
    assert red_tools.get_red_sandbox().active_session_count() == 0


def test_t3_04_anticheat_guards_x_compile_and_check_c_x_best_draft_tracker(
    e2e_verifier_client: TestClient,
    e2e_tmp_leak_guard: Path,
) -> None:
    """T3.04: Anti-cheat drafts fail compile_and_check_c & NEVER poison BestDraftTracker."""
    _ = e2e_tmp_leak_guard
    vclient = VerifierClient(client=e2e_verifier_client)
    sampled = vclient.sample_task(
        SampleTaskRequest(
            task_id="cjson_parse_hex4",
            fuzz_count=16,
            perturbation=PerturbationSpec(enabled=False, profile="none"),
        )
    )
    task = sampled.task
    pipe = PassPipelineSpec(
        toolchain="x86_64_clang18_obfpass",
        pipeline_stage="optimizer_last",
        seed=19,
        passes=[
            ObfPassStep(name="mba_sub", params={"prob": 0.4, "depth": 1, "seed": 19}),
            ObfPassStep(name="bcf", params={"prob": 0.3, "junk": 3, "seed": 20}),
        ],
    )
    blue_sub = ObfuscationSubmission(
        task_id=task.task_id,
        toolchain="x86_64_clang18_obfpass",
        pass_pipeline=pipe,
    )
    blue_resp = vclient.verify_obfuscation(
        VerifyObfuscationRequest(task=task, submission=blue_sub, enable_sanitizers=True)
    )
    assert blue_resp.verification.passed is True

    clean_c = task.ground_truth_c_code
    tainted_drafts = [
        clean_c.replace("{", '{\n    __asm__ volatile("nop");\n', 1),
        "#pragma clang optimize off\n" + clean_c,
        "#include <stdio.h>\n" + clean_c,
        "[[gnu::constructor]] static void _t3_ctor(void) {}\n" + clean_c,
    ]

    turn_counter = {"n": 0}
    observed_tool_msgs: list[str] = []
    t_ep_start = [0.0]

    def _scripted_response(req: InferenceRequest, _sample_idx: int) -> str:
        if req.messages:
            last_msg = req.messages[-1].get("content", "")
            if "<tool_response" in last_msg:
                observed_tool_msgs.append(last_msg)
        idx = turn_counter["n"]
        turn_counter["n"] += 1
        if idx == 0:
            t_ep_start[0] = time.monotonic()
            payload = {"name": "compile_and_check_c", "arguments": {"c_code": clean_c}}
            return f"<tool_call>{json.dumps(payload)}</tool_call>"
        if 1 <= idx <= len(tainted_drafts):
            payload = {
                "name": "compile_and_check_c",
                "arguments": {"c_code": tainted_drafts[idx - 1]},
            }
            return f"<tool_call>{json.dumps(payload)}</tool_call>"
        # Deterministically advance elapsed wall clock past 13.0s so remaining time drops to
        # <= 11.0s < grace_period_finalize_sec (12.0s), triggering grace auto-submit of Turn 1.
        sleep_sec = max(0.0, (t_ep_start[0] + 13.0) - time.monotonic())
        if sleep_sec > 0.0:
            time.sleep(sleep_sec)
        return '<tool_call>{"name": "inspect_binary", "arguments": {"mode": "summary"}}</tool_call>'

    cfg = load_config(
        CONFIGS_DIR / "default_g4.yaml",
        overrides={
            "backend": "mock",
            "verifier.enable_sanitizers": True,
            "agentic.time_budget_sec": 24.0,
            "agentic.grace_period_finalize_sec": 12.0,
            "agentic.submit_grace_sec": 30.0,
            "agentic.max_steps": 16,
        },
    )
    backend = MockInferenceBackend(strategy="agentic", response_fn=_scripted_response)
    runner = AsyncREAgentRunner(cfg, verifier=vclient, red_backend=backend, max_concurrent_episodes=1)
    spec = AgentEpisodeSpec(
        task=task,
        red_model=ModelSpec(model_id="mock/red-t3-04", prompt_strategy="qwen3"),
        episode_id="t3-04-anticheat",
        blue_submission=blue_sub,
        blue_verification=blue_resp.verification,
        pass_pipeline=pipe,
        time_budget_sec=24.0,
    )
    t_ep_start[0] = time.monotonic()
    ep = asyncio.run(runner.run_episodes_async([spec]))[0]

    cc_calls = [t for t in ep["tool_trace"] if t["tool_name"] == "compile_and_check_c"]
    assert len(cc_calls) == 1 + len(tainted_drafts), f"Expected 5 compile_and_check_c calls: {cc_calls}"
    assert cc_calls[0]["ok"] is True
    for bad_call in cc_calls[1:]:
        assert bad_call["ok"] is False
        assert bad_call["error"] and "anti_cheat" in bad_call["error"].lower()

    # Every tool response after Turn 1 must report anti_cheat_passed=False while keeping Turn 1's 10/10 best draft.
    assert len(observed_tool_msgs) >= 1 + len(tainted_drafts)
    for msg in observed_tool_msgs[1 : 1 + len(tainted_drafts)]:
        inner_body = msg.split('<tool_response name="compile_and_check_c">', 1)[1].split(
            "</tool_response>", 1
        )[0]
        outer_obj = json.loads(inner_body)
        assert outer_obj["ok"] is False
        inner_obj = json.loads(outer_obj["output"])
        assert inner_obj["anti_cheat_passed"] is False
        assert "10/10 match" in outer_obj["best_draft_status"]

    assert ep["auto_submitted"] is True
    assert ep["red_verification"].passed is True, ep["red_verification"].failure_detail
    assert ep["red_verification"].failure_category == "none"

    # Direct submit_red_session with an anti-cheat draft MUST fail with -2.0 penalty.
    sess = vclient.start_red_session(
        StartRedSessionRequest(
            task=task,
            blue_submission=blue_sub,
            blue_verification=blue_resp.verification,
            pass_pipeline=pipe,
            episode_id="t3-04-direct-ac",
            model_id="mock/red-t3-04",
        )
    )
    direct_res = vclient.submit_red_session(
        SubmitRedSessionRequest(
            session_id=sess.session_id,
            recovered_c_code=tainted_drafts[0],
            episode_id="t3-04-direct-ac",
            model_id="mock/red-t3-04",
        )
    )
    assert direct_res.verification.passed is False
    assert direct_res.verification.failure_category == "anti_cheat"
    assert direct_res.red_reward.total_reward == pytest.approx(-2.0, abs=1e-6)
    assert red_tools.get_red_sandbox().active_session_count() == 0


def test_t3_05_cfg_profile_x_region_targeting_x_blue_solo_reward(
    tmp_path: Path,
    e2e_tmp_leak_guard: Path,
) -> None:
    """T3.05: cfg_profiler XML x region targeting (non_loop vs loops_only) x verbatim blue_solo_reward."""
    _ = e2e_tmp_leak_guard
    cfg_profiler = require_module("obf_re_rl.verifier.cfg_profiler")
    profile_function = require_attr(cfg_profiler, "profile_function")
    profile_llvm_ir = require_attr(cfg_profiler, "profile_llvm_ir")
    format_cfg_profile_xml = require_attr(cfg_profiler, "format_cfg_profile_xml")

    task = corpus.materialize_task(
        "miniz_adler32",
        perturbation=PerturbationSpec(enabled=False, profile="none"),
        fuzz_count=16,
    )
    prof = profile_function(task)
    assert prof["loop_count"] >= 1
    assert prof["max_loop_depth"] >= 1
    assert prof["bb_count"] > 1
    assert prof["orig_text_bytes"] > 0

    xml_str = format_cfg_profile_xml(prof)
    root = ET.fromstring(xml_str)
    assert root.tag == "cfg_profile"
    assert int(root.findtext("loop_count") or "0") == prof["loop_count"]
    assert int(root.findtext("bb_count") or "0") == prof["bb_count"]

    verifier = scoring.Verifier()
    # Conditioned on loop_count > 0: place heavy CFG passes on non_loop, light MBA on loops_only.
    loop_aware_pipe = PassPipelineSpec(
        toolchain="x86_64_clang18_obfpass",
        pipeline_stage="optimizer_last",
        seed=301,
        max_text_ratio=8.0,
        passes=[
            ObfPassStep(name="bb_split", region="non_loop", params={"prob": 0.7, "seed": 301}),
            ObfPassStep(name="opaque_loop", region="non_loop", params={"prob": 0.5, "seed": 302}),
            ObfPassStep(name="bcf", region="non_loop", params={"prob": 0.4, "junk": 4, "seed": 303}),
            ObfPassStep(
                name="mba_sub",
                region="loops_only",
                params={"prob": 0.3, "depth": 1, "seed": 304},
            ),
            ObfPassStep(
                name="const_enc",
                region="all",
                params={"prob": 0.5, "mode": "affine", "seed": 305},
            ),
        ],
    )
    heavy_loop_pipe = PassPipelineSpec(
        toolchain="x86_64_clang18_obfpass",
        pipeline_stage="optimizer_last",
        seed=301,
        max_text_ratio=8.0,
        passes=[
            ObfPassStep(
                name="mba_sub",
                region="loops_only",
                params={"prob": 1.0, "depth": 2, "opaque_zero": 1, "seed": 306},
            ),
            ObfPassStep(
                name="const_enc",
                region="loops_only",
                params={"prob": 1.0, "steps": 3, "seed": 307},
            ),
        ],
    )

    aware_resp = verifier.verify_obfuscation(
        VerifyObfuscationRequest(
            task=task,
            submission=ObfuscationSubmission(
                task_id=task.task_id,
                toolchain="x86_64_clang18_obfpass",
                pass_pipeline=loop_aware_pipe,
            ),
            enable_sanitizers=True,
            plugin_params={"enable_tsan": True, "tsan_threads": 4, "tsan_reps": 2},
        )
    )
    heavy_resp = verifier.verify_obfuscation(
        VerifyObfuscationRequest(
            task=task,
            submission=ObfuscationSubmission(
                task_id=task.task_id,
                toolchain="x86_64_clang18_obfpass",
                pass_pipeline=heavy_loop_pipe,
            ),
            enable_sanitizers=False,
        )
    )
    assert aware_resp.verification.passed is True, aware_resp.verification.failure_detail
    assert aware_resp.verification.metadata.get("tsan_passed") is True
    assert aware_resp.verification.size_ratio is not None and aware_resp.verification.size_ratio >= 1.25
    assert aware_resp.verification.runtime_ratio is not None and aware_resp.verification.runtime_ratio <= 10.0
    assert heavy_resp.verification.passed is True, heavy_resp.verification.failure_detail
    assert heavy_resp.verification.runtime_ratio is not None
    assert aware_resp.verification.runtime_ratio < heavy_resp.verification.runtime_ratio

    # Exact verbatim blue_solo_reward formula on BOTH aware_resp and heavy_resp (where rt > 2.0
    # makes the runtime penalty strictly non-zero, killing mutants that drop runtime penalty!).
    assert float(heavy_resp.verification.runtime_ratio) > 2.0, (
        f"Expected heavy_resp runtime_ratio > 2.0, got {heavy_resp.verification.runtime_ratio}"
    )
    for label, resp in (("aware", aware_resp), ("heavy", heavy_resp)):
        rt = float(resp.verification.runtime_ratio)
        strength = float(resp.reward.complexity_score)
        expected_pen = min(0.3, 0.03 * max(0.0, rt - 2.0))
        expected_blue = 0.2 + 0.8 * strength - expected_pen
        assert resp.reward.budget_penalty == pytest.approx(expected_pen, abs=1e-6), label
        assert resp.reward.total_reward == pytest.approx(expected_blue, abs=1e-6), label
    assert float(heavy_resp.reward.budget_penalty) > 0.0

    # Causal negative control: loop-free ONE_BLOCK_C has loop_count == 0, so bcf(region="loops_only")
    # must leave .text bytes strictly identical to clean -O2 while bcf(region="all") expands it.
    tc = get_toolchain("x86_64_clang")
    ok_ir, ir_text, ir_err = tc.emit_llvm_ir(ONE_BLOCK_C, ONE_BLOCK_ABI_H)
    assert ok_ir, ir_err
    one_prof = profile_llvm_ir(ir_text, func_name="target_fn")
    assert one_prof["loop_count"] == 0

    clean_so, p_clean = _compile_c_with_opt_and_plugin(
        ONE_BLOCK_C, ONE_BLOCK_ABI_H, tmp_path / "one_clean", pass_pipeline=None
    )
    loops_so, p_loops = _compile_c_with_opt_and_plugin(
        ONE_BLOCK_C,
        ONE_BLOCK_ABI_H,
        tmp_path / "one_loops",
        pass_pipeline=PassPipelineSpec(
            toolchain="x86_64_clang18_obfpass",
            pipeline_stage="optimizer_last",
            seed=9,
            passes=[ObfPassStep(name="bcf", region="loops_only", params={"prob": 1.0, "junk": 6})],
        ),
    )
    all_so, p_all = _compile_c_with_opt_and_plugin(
        ONE_BLOCK_C,
        ONE_BLOCK_ABI_H,
        tmp_path / "one_all",
        pass_pipeline=PassPipelineSpec(
            toolchain="x86_64_clang18_obfpass",
            pipeline_stage="optimizer_last",
            seed=9,
            passes=[ObfPassStep(name="bcf", region="all", params={"prob": 1.0, "junk": 6})],
        ),
    )
    assert p_clean.returncode == 0 and p_loops.returncode == 0 and p_all.returncode == 0
    clean_text = tc.static_metrics(ONE_BLOCK_C, clean_so).text_bytes
    loops_text = tc.static_metrics(ONE_BLOCK_C, loops_so).text_bytes
    all_text = tc.static_metrics(ONE_BLOCK_C, all_so).text_bytes
    assert loops_text == clean_text
    assert all_text > clean_text


def test_t3_06_dual_stage_x_obf_plugin_x_verify_obf_x_coupled_scoring(
    tmp_path: Path,
    e2e_tmp_leak_guard: Path,
) -> None:
    """T3.06: dual_stage (pre_o2 + optimizer_last) x ObfPassPlugin x verify_obf x verbatim coupled scoring."""
    _ = e2e_tmp_leak_guard
    task = corpus.materialize_task(
        "cjson_parse_hex4",
        perturbation=PerturbationSpec(enabled=False, profile="none"),
        fuzz_count=16,
    )
    dual_passes = [
        ObfPassStep(name="inst_sub", stage="pre_o2", params={"prob": 0.6, "mode": "affine", "seed": 41}),
        ObfPassStep(name="bb_split", stage="pre_o2", region="non_loop", params={"prob": 0.6, "seed": 42}),
        ObfPassStep(name="bcf", stage="optimizer_last", region="non_loop", params={"prob": 0.3, "junk": 3, "seed": 43}),
        ObfPassStep(name="cff", stage="optimizer_last", params={"prob": 1.0, "min_blocks": 2, "seed": 44}),
        ObfPassStep(name="ind_br", stage="optimizer_last", params={"prob": 1.0, "seed": 45}),
        ObfPassStep(name="const_enc", stage="optimizer_last", params={"prob": 0.5, "mode": "affine", "seed": 46}),
    ]
    dual_pipe = PassPipelineSpec(
        toolchain="x86_64_clang18_obfpass",
        pipeline_stage="dual_stage",
        seed=41,
        passes=dual_passes,
    )
    post_only_pipe = PassPipelineSpec(
        toolchain="x86_64_clang18_obfpass",
        pipeline_stage="optimizer_last",
        seed=41,
        passes=[p.model_copy(update={"stage": "optimizer_last"}) for p in dual_passes],
    )

    tc = get_toolchain("x86_64_clang")
    dual_so, p_dual = _compile_c_with_opt_and_plugin(
        task.ground_truth_c_code, task.abi_header, tmp_path / "same_dir", pass_pipeline=dual_pipe, so_name="dual.so"
    )
    post_so, p_post = _compile_c_with_opt_and_plugin(
        task.ground_truth_c_code, task.abi_header, tmp_path / "same_dir", pass_pipeline=post_only_pipe, so_name="post.so"
    )
    assert p_dual.returncode == 0 and p_post.returncode == 0
    dual_text = tc.static_metrics(task.ground_truth_c_code, dual_so).text_bytes
    post_text = tc.static_metrics(task.ground_truth_c_code, post_so).text_bytes
    assert dual_text != post_text, f"dual_stage should differ from optimizer_last: {dual_text} == {post_text}"

    verifier = scoring.Verifier()
    blue_resp = verifier.verify_obfuscation(
        VerifyObfuscationRequest(
            task=task,
            submission=ObfuscationSubmission(
                task_id=task.task_id,
                toolchain="x86_64_clang18_obfpass",
                pass_pipeline=dual_pipe,
            ),
            enable_sanitizers=True,
            plugin_params={"enable_tsan": True, "tsan_threads": 4, "tsan_reps": 2},
        )
    )
    assert blue_resp.verification.passed is True, blue_resp.verification.failure_detail
    assert blue_resp.verification.metadata.get("tsan_passed") is True

    # Case A: Passing agentic Red recovery with real telemetry -> verify verbatim C7 formulas.
    deobf_a = verifier.verify_deobfuscation(
        VerifyDeobfuscationRequest(
            task=task,
            submission=DeobfuscationSubmission(
                task_id=task.task_id,
                c_code=task.ground_truth_c_code,
                obfuscated_metrics=blue_resp.verification.candidate_metrics,
                tool_steps=3,
                tool_cost=0.85,
                elapsed_sec=45.0,
                time_budget_sec=300.0,
            ),
            blue_verification=blue_resp.verification,
            enable_sanitizers=True,
        )
    )
    assert deobf_a.verification.passed is True
    assert deobf_a.blue_reward is not None
    exp_red_a, exp_blue_a, exp_radv_a = _expected_agentic_red_and_coupled_blue(
        blue_resp.verification, deobf_a.verification
    )
    assert deobf_a.red_reward.total_reward == pytest.approx(exp_red_a, abs=1e-6)
    assert deobf_a.blue_reward.total_reward == pytest.approx(exp_blue_a, abs=1e-6)
    assert deobf_a.blue_reward.adversarial_score == pytest.approx(exp_radv_a, abs=1e-6)

    # Case B: Broken Red recovery -> R_adv == 1.0 and Blue strictly rewarded more than Case A.
    broken_c = f"{task.abi_header}\nunsigned target_fn(const unsigned char *const input) {{ (void)input; return 0u; }}\n"
    deobf_b = verifier.verify_deobfuscation(
        VerifyDeobfuscationRequest(
            task=task,
            submission=DeobfuscationSubmission(
                task_id=task.task_id,
                c_code=broken_c,
                obfuscated_metrics=blue_resp.verification.candidate_metrics,
                tool_steps=3,
                tool_cost=0.85,
                elapsed_sec=45.0,
                time_budget_sec=300.0,
            ),
            blue_verification=blue_resp.verification,
            enable_sanitizers=False,
        )
    )
    assert deobf_b.verification.passed is False
    assert deobf_b.blue_reward is not None
    assert deobf_b.blue_reward.adversarial_score == pytest.approx(1.0, abs=1e-6)
    assert deobf_b.blue_reward.total_reward > deobf_a.blue_reward.total_reward


# ===========================================================================
# Group B — Compaction / Multi-Turn Harness / RL Engine Pairs (T3.07–T3.11)
# ===========================================================================


def test_t3_07_compaction_all_stages_x_trajectory_segments_x_chat_template_x_rl_grad_oracle() -> None:
    """T3.07: Stage A/B/Tool compaction x trajectory_segments x chat_template x GSPO/SAPO/Seq-CISPO oracle."""
    ctx = AgentContextManager(
        initial_messages=[
            {"role": "system", "content": "You are Red."},
            {"role": "user", "content": "Analyze target_fn ABI."},
        ],
        abi_header=ONE_BLOCK_ABI_H,
        initial_summary="text=600B bb=12",
        exported_symbol="target_fn",
        task_id="t3_07_task",
        max_context_tokens=1200,
        supports_system_role=True,
        keep_recent_turns=1,
    )
    # Turn 1 + Turn 2 with bulky tool outputs so Stage A prunes Turn 1 cleanly.
    bulky_obs = json.dumps({"tool_name": "inspect_binary", "ok": True, "step_index": 1, "output": "mov eax, ebx\n" * 160})
    ctx.append_assistant_turn("call inspect_binary disasm", turn_index=1)
    ctx.append_tool_observation("inspect_binary", f'<tool_response name="inspect_binary">\n{bulky_obs}\n</tool_response>', turn_index=1)
    ctx.append_assistant_turn("call inspect_binary cfg", turn_index=2)
    ctx.append_tool_observation("inspect_binary", '<tool_response name="inspect_binary">\n{"ok": true, "output": "small"}\n</tool_response>', turn_index=2)

    ev_a = ctx.compact_stage_a_prune_observations(turn_index=3)
    assert ev_a is not None
    assert len(ctx.trajectory_segments) == 2, (
        "C6 violation: Stage A observation pruning mutated prefix without opening a new trajectory segment"
    )
    assert all(not t.get("is_assistant") for t in ctx.trajectory_segments[1]), (
        "C6 violation: Stage A carried-over prefix contains is_assistant=True (double-counting)"
    )

    # Add bulky older turns followed by a tiny final turn so keep_tail survives Stage B's 50% threshold.
    ctx.append_assistant_turn("analyze " + "xor " * 250, turn_index=3)
    ctx.append_tool_observation("run_python_analysis", "out " + "hex " * 250, turn_index=3)
    ctx.append_assistant_turn("ok", turn_index=4)
    ctx.append_tool_observation("inspect_binary", "ok", turn_index=4)

    async def _fake_fold(_msgs: list[dict[str, str]], _timeout: float) -> str:
        return json.dumps(
            {
                "working_memory_summary": "Folded Stage B summary.",
                "confirmed_facts": ["const=0x55"],
                "next_hypothesis": "verify draft",
            }
        )

    asyncio.run(
        ctx.compact_stage_b_llm_fold(
            _fake_fold,
            remaining_sec=120.0,
            time_budget_sec=300.0,
            difficulty_tier="medium",
            turn_index=5,
            remaining_probes=10,
            probe_budget=16,
        )
    )
    assert len(ctx.trajectory_segments) == 3
    assert all(not t.get("is_assistant") for t in ctx.trajectory_segments[2]), (
        "C6 violation: Stage B keep_tail preserved is_assistant=True (double-counting)"
    )

    # Explicit agent compact_context + final assistant turn.
    ctx.append_assistant_turn("run compact_context", turn_index=5)
    ctx.apply_agent_compact_context(
        {"working_memory_summary": "Agent folded state.", "confirmed_facts": ["f1"]},
        remaining_sec=100.0,
        time_budget_sec=300.0,
        difficulty_tier="medium",
        turn_index=6,
        remaining_probes=10,
        probe_budget=16,
    )
    ctx.append_assistant_turn("submit_final_c target_fn return a ^ b", turn_index=6)
    assert len(ctx.trajectory_segments) == 4
    assert all(not t.get("is_assistant") for t in ctx.trajectory_segments[3][:-1])
    assert ctx.trajectory_segments[3][-1]["is_assistant"] is True

    # Expand trajectory_segments with MockChatTokenizer via C6 helper.
    expand_fn = _discover_attr(
        grpo_step_mod,
        ("expand_trajectory_segments", "build_segmented_training_examples", "build_segment_tokens_and_masks"),
        "C6 trajectory_segments expansion helper",
    )
    tok = MockChatTokenizer(vocab_size=128)
    sample = {
        "sample_id": "s_t3_07",
        "turns": ctx.trajectory_segments[-1],
        "metadata": {"trajectory_segments": ctx.trajectory_segments},
    }
    expanded = expand_fn(tok, sample)
    assert len(expanded) == 4

    weights: list[float] = []
    active_counts: list[int] = []
    for item in expanded:
        ids = item["input_ids"] if isinstance(item, dict) else item[0]
        mask = item["action_mask"] if isinstance(item, dict) else item[1]
        w = float(item["weight"] if isinstance(item, dict) else item[2])
        weights.append(w)
        active_counts.append(sum(int(m) for m in mask))
        decoded = tok.decode(ids)
        assert "<|im_start|>" in decoded and "TOOL:" not in decoded
        for tid, mval in zip(ids, mask, strict=True):
            tstr = tok.id_to_token(tid)
            if tstr in ("<tool_response>", "</tool_response>", "<compacted_working_memory>", "</compacted_working_memory>"):
                assert mval == 0
    assert sum(weights) == pytest.approx(1.0, abs=1e-6)
    total_act = sum(active_counts)
    assert total_act > 0
    for w, n_k in zip(weights, active_counts, strict=True):
        assert w == pytest.approx(n_k / total_act, abs=1e-5)

    # Analytical + FP32 finite-difference gradient oracle across GSPO, SAPO, Seq-CISPO.
    # Non-unit std group ([3.0, -1.0] -> std=2.0), non-uniform token deltas, asymmetric k3 KL, NaN/Inf at mask==0.
    advs = grpo_step_mod.compute_group_advantages(
        [{"group_id": "g", "reward": 3.0}, {"group_id": "g", "reward": -1.0}],
        scale_by_std=True,
    )
    adv_t = torch.tensor(advs, dtype=torch.float32)
    mask = torch.tensor([[0, 1, 1, 1, 0], [0, 1, 1, 0, 0]], dtype=torch.long)
    old_lp = torch.tensor(
        [[float("nan"), -1.2, -0.8, -1.5, float("inf")], [float("-inf"), -0.9, -1.1, float("nan"), 0.0]],
        dtype=torch.float32,
    )
    # Asymmetric ref - new deltas so reversed k3 KL sign is strictly caught!
    ref_lp = torch.tensor(
        [[float("inf"), -0.95, -0.88, -1.30, float("nan")], [0.0, -0.70, -1.25, float("-inf"), 0.0]],
        dtype=torch.float32,
    )
    # Unclipped interior deltas for exact derivative verification
    base_new = torch.tensor(
        [[float("nan"), -1.1998, -0.8001, -1.4999, float("inf")], [float("inf"), -0.8999, -1.1002, float("nan"), 0.0]],
        dtype=torch.float32,
    )
    kl_coef = 0.05

    for algo in ("gspo", "sapo", "seq_cispo"):
        new_lp = base_new.clone().detach().requires_grad_(True)
        loss, stats = grpo_step_mod.compute_rl_policy_loss(
            new_lp,
            old_lp,
            ref_lp,
            mask,
            adv_t,
            algorithm=algo,
            importance_sampling_level="sequence",
            eps_low=3e-4,
            eps_high=4e-4,
            kl_coef=kl_coef,
        )
        assert torch.isfinite(loss)
        loss.backward()
        assert new_lp.grad is not None
        assert torch.isfinite(new_lp.grad).all()
        assert float(new_lp.grad[mask == 0].abs().max().item()) == 0.0
        assert (new_lp.grad[mask == 1].abs() > 0.0).all()

        # Verify asymmetric k3 KL value matches exp(ref - new) - (ref - new) - 1 (NOT reversed!)
        m_f = mask.float()
        act = m_f.sum(dim=-1)
        safe_n = torch.where(mask > 0, base_new, torch.zeros_like(base_new))
        safe_r = torch.where(mask > 0, ref_lp, torch.zeros_like(ref_lp))
        rd = torch.where(mask > 0, safe_r - safe_n, torch.zeros_like(safe_n))
        exp_kl = ((torch.where(mask > 0, torch.exp(rd) - rd - 1.0, torch.zeros_like(rd)).sum(dim=-1) / act).mean()).item()
        rev_kl = ((torch.where(mask > 0, torch.exp(-rd) + rd - 1.0, torch.zeros_like(rd)).sum(dim=-1) / act).mean()).item()
        assert abs(exp_kl - rev_kl) > 1e-4
        assert stats["kl_est"] == pytest.approx(exp_kl, abs=1e-5)

        # Analytical gradient check at canonical GSPO clip bounds (eps_low=3e-4, eps_high=4e-4).
        safe_o = torch.where(mask > 0, old_lp, torch.zeros_like(old_lp))
        seq_lr = (torch.where(mask > 0, safe_n - safe_o, torch.zeros_like(safe_n)).sum(dim=-1)) / act
        seq_r = torch.exp(seq_lr)
        dkl_dnew = (1.0 - torch.exp(rd)) / (2.0 * act.unsqueeze(-1))
        if algo == "gspo":
            dpg_dnew = -(seq_r * adv_t).unsqueeze(-1) / (2.0 * act.unsqueeze(-1))
        elif algo == "sapo":
            tau = torch.where(adv_t >= 0, torch.tensor(1.0), torch.tensor(1.05))
            sig = torch.sigmoid(tau * (seq_r - 1.0))
            dgate_dr = 4.0 * sig * (1.0 - sig)
            dpg_dnew = -(dgate_dr * seq_r * adv_t).unsqueeze(-1) / (2.0 * act.unsqueeze(-1))
        else:
            # Seq-CISPO: stop-gradient clipped sequence ratio * token logprob mean.
            clipped_r = torch.clamp(seq_r, 1.0 - 3e-4, 1.0 + 4e-4)
            dpg_dnew = -(clipped_r * adv_t).unsqueeze(-1) / (2.0 * act.unsqueeze(-1))
        analytical = (dpg_dnew + kl_coef * dkl_dnew) * m_f
        assert torch.allclose(new_lp.grad, analytical, atol=1e-5)

        clean_new = torch.where(mask > 0, base_new, torch.zeros_like(base_new))
        if algo in ("gspo", "sapo"):
            # FP32 central finite-difference oracle (h=1e-3): use wider clip bounds (0.05) so
            # +/-h/act (+/-5e-4) stays strictly inside the smooth interior without crossing GSPO's
            # 3e-4 clip kink while autograd at base_new remains identical to canonical bounds.
            fd_grad = _central_diff_grad(
                lambda x, _algo=algo: grpo_step_mod.compute_rl_policy_loss(
                    x,
                    old_lp,
                    ref_lp,
                    mask,
                    adv_t,
                    algorithm=_algo,
                    importance_sampling_level="sequence",
                    eps_low=0.05,
                    eps_high=0.05,
                    kl_coef=kl_coef,
                )[0],
                clean_new,
                h=1e-3,
            )
            assert torch.allclose(new_lp.grad[mask == 1], fd_grad[mask == 1], atol=1e-4)
        else:
            # Seq-CISPO clipped-regime analytical stop-grad check (seq 0: seq_r > 1 + eps_high;
            # seq 1: seq_r < 1 - eps_low). Unlike PPO/GSPO, Seq-CISPO retains non-zero stop-grad
            # policy gradient when clipped. Analytical autograd verification accepts ALL equivalent
            # PyTorch stop-grad surrogates (logp_form, log_ratio_form, and ratio_form
            # -(clamp(r)/r).detach() * r * adv) while killing 100% of PPO-clip & swapped-eps bugs.
            clip_shifts = torch.tensor([[0.02], [-0.02]], dtype=torch.float32)
            base_new_clip = torch.where(mask > 0, safe_o + clip_shifts, base_new)
            clip_new = base_new_clip.clone().detach().requires_grad_(True)
            clip_loss, _ = grpo_step_mod.compute_rl_policy_loss(
                clip_new,
                old_lp,
                ref_lp,
                mask,
                adv_t,
                algorithm="seq_cispo",
                importance_sampling_level="sequence",
                eps_low=3e-4,
                eps_high=4e-4,
                kl_coef=0.0,
            )
            assert torch.isfinite(clip_loss)
            clip_loss.backward()
            assert clip_new.grad is not None
            assert float(clip_new.grad[mask == 0].abs().max().item()) == 0.0
            clip_weights = torch.tensor([1.0 + 4e-4, 1.0 - 3e-4], dtype=torch.float32)
            expected_clip_grad = (-(clip_weights * adv_t).unsqueeze(-1) / (2.0 * act.unsqueeze(-1))) * m_f
            assert torch.allclose(clip_new.grad, expected_clip_grad, atol=1e-5)


def test_t3_08_suffice_deferred_windows_x_trajectory_segments_x_chunked_logprobs() -> None:
    """T3.08: RolloutSample.suffice_windows x trajectory_segments x SuffiCE reward x chunked logprobs."""
    suffice_fn = _discover_attr(
        grpo_step_mod,
        (
            "compute_suffice_reward",
            "compute_suffice_compaction_reward",
            "score_suffice_windows",
            "compute_suffice_bonus",
        ),
        "M3 SuffiCE dense compaction reward helper",
    )

    torch.manual_seed(801)
    model = ToyCausalLM(vocab_size=96, hidden_size=24, num_layers=2)
    tok = MockChatTokenizer(vocab_size=96)

    h_raw = [
        {"role": "system", "content": "sys", "is_assistant": False},
        {"role": "user", "content": "raw trace alpha beta gamma", "is_assistant": False},
    ]
    h_comp = [
        {"role": "system", "content": "sys", "is_assistant": False},
        {"role": "user", "content": "<compacted_working_memory>compact fact</compacted_working_memory>", "is_assistant": False},
    ]
    sigma = [
        {"role": "assistant", "content": "check register eax", "is_assistant": True},
        {"role": "tool", "content": "<tool_response>eax=42</tool_response>", "is_assistant": False},
        {"role": "assistant", "content": "return x ^ 42", "is_assistant": True},
    ]
    sample = RolloutSample(
        sample_id="s_suffice",
        episode_id="ep_suffice",
        task_id="t_suffice",
        role="red",
        group_id="g_suffice",
        reward=0.8,
        metadata={"trajectory_segments": [h_raw + sigma, h_comp + sigma]},
        suffice_windows=[
            {
                "raw_prefix_turns": h_raw,
                "compacted_prefix_turns": h_comp,
                "deferred_turns": sigma,
            }
        ],
    )
    assert len(sample.suffice_windows) == 1

    def _window_lp(prefix: list[dict[str, Any]], deferred: list[dict[str, Any]]) -> tuple[float, int]:
        ids_p, _ = grpo_step_mod.build_multiturn_tokens_and_mask(tok, {"turns": prefix})
        full_ids, full_mask = grpo_step_mod.build_multiturn_tokens_and_mask(
            tok, {"turns": [*prefix, *deferred]}
        )
        # Strictly zero prefix tokens so only deferred assistant tokens are scored.
        eff_mask = [0] * min(len(ids_p), len(full_mask)) + full_mask[min(len(ids_p), len(full_mask)) :]
        t_ids = torch.tensor([full_ids], dtype=torch.long)
        t_mask = torch.tensor([eff_mask], dtype=torch.long)
        with torch.no_grad():
            lp = grpo_step_mod.chunked_masked_token_logprobs(model, t_ids, t_mask, chunk_size=4)
        return float(lp.sum().item()), int(t_mask[:, 1:].sum().item())

    same_score = suffice_fn(
        model,
        tok,
        [{"raw_prefix_turns": h_raw, "compacted_prefix_turns": h_raw, "deferred_turns": sigma}],
    )
    same_val = float(same_score["reward"] if isinstance(same_score, dict) else same_score)
    assert same_val == pytest.approx(0.0, abs=1e-6)

    diff_score = suffice_fn(model, tok, sample.suffice_windows)
    diff_val = float(diff_score["reward"] if isinstance(diff_score, dict) else diff_score)
    lp_raw, n_tok = _window_lp(h_raw, sigma)
    lp_comp, _ = _window_lp(h_comp, sigma)
    expected_sum = lp_comp - lp_raw
    expected_mean = expected_sum / max(1, n_tok)
    assert (
        abs(diff_val - expected_sum) < 1e-4 or abs(diff_val - expected_mean) < 1e-4
    ), f"SuffiCE mismatch: got {diff_val}, expected sum={expected_sum} or mean={expected_mean}"

    # Empty assistant mask in deferred turns must yield exact 0.0.
    tool_only_sigma = [{"role": "tool", "content": "<tool_response>only</tool_response>", "is_assistant": False}]
    empty_score = suffice_fn(
        model,
        tok,
        [{"raw_prefix_turns": h_raw, "compacted_prefix_turns": h_comp, "deferred_turns": tool_only_sigma}],
    )
    empty_val = float(empty_score["reward"] if isinstance(empty_score, dict) else empty_score)
    assert empty_val == pytest.approx(0.0, abs=1e-6)


def test_t3_09_off_policy_l4_probs_x_tis_truncation_x_sapo_gspo_seq_cispo() -> None:
    """T3.09: Off-policy L4 rollout_lp x TIS truncation (C_TIS=2.0) x GSPO, SAPO & Seq-CISPO."""
    sig = inspect.signature(grpo_step_mod.compute_rl_policy_loss)
    has_loss_tis = any(p in sig.parameters for p in ("rollout_lp", "behavior_lp", "tis_clip", "c_tis", "tis_cap"))
    tis_helper = getattr(grpo_step_mod, "compute_tis_weights", None)
    assert has_loss_tis or callable(tis_helper), (
        "M3 Off-Policy TIS contract missing in grpo_step.py (expected rollout_lp/tis_clip or compute_tis_weights)"
    )

    torch.manual_seed(909)
    moe = ToyMoECausalLM(vocab_size=48, hidden_size=24, expert_dim=32, num_layers=2)
    x = torch.tensor([[4, 5, 6, 7, 8, 9, 10]], dtype=torch.long)
    full_mask = torch.tensor([[0, 0, 1, 1, 1, 1, 0]], dtype=torch.long)
    shift_mask = full_mask[:, 1:]

    with torch.no_grad():
        old_lp = grpo_step_mod.chunked_masked_token_logprobs(moe, x, full_mask, chunk_size=3).detach()
    ref_lp = old_lp.clone()

    # Four off-policy L4 regimes (with NaN at mask==0):
    #   on-policy (shift 0 -> w=1.0), down-weighted (shift -2 -> w=exp(-2)~0.1353),
    #   saturated (shift +2 -> w=min(e^2, 2.0)=2.0), extreme (shift +6 -> w=min(e^6, 2.0)=2.0).
    rollout_on = torch.where(shift_mask > 0, old_lp, torch.full_like(old_lp, float("nan")))
    rollout_down = torch.where(shift_mask > 0, old_lp + 2.0, torch.full_like(old_lp, float("nan")))
    rollout_sat = torch.where(shift_mask > 0, old_lp - 2.0, torch.full_like(old_lp, float("nan")))
    rollout_extreme = torch.where(shift_mask > 0, old_lp - 6.0, torch.full_like(old_lp, float("nan")))

    if callable(tis_helper):
        w_on = tis_helper(old_lp, rollout_on, shift_mask, c_tis=2.0)
        w_down = tis_helper(old_lp, rollout_down, shift_mask, c_tis=2.0)
        w_sat = tis_helper(old_lp, rollout_sat, shift_mask, c_tis=2.0)
        w_ext = tis_helper(old_lp, rollout_extreme, shift_mask, c_tis=2.0)
        for wt in (w_on, w_down, w_sat, w_ext):
            assert torch.isfinite(wt).all()
        assert float(w_ext.max().item()) <= 2.0 + 1e-6
        assert float(w_sat[shift_mask == 1].mean().item()) == pytest.approx(2.0, abs=1e-5)
        assert float(w_on[shift_mask == 1].mean().item()) == pytest.approx(1.0, abs=1e-5)
        assert float(w_down[shift_mask == 1].mean().item()) == pytest.approx(math.exp(-2.0), abs=1e-4)
        assert torch.allclose(w_ext, w_sat, atol=1e-5)

    for algo in ("gspo", "sapo", "seq_cispo"):
        kwargs: dict[str, Any] = {
            "algorithm": algo,
            "importance_sampling_level": "sequence",
            "kl_coef": 0.0,
        }
        lp_key = next((k for k in ("rollout_lp", "behavior_lp") if k in sig.parameters), None)
        clip_key = next((k for k in ("tis_clip", "c_tis", "tis_cap") if k in sig.parameters), None)
        assert lp_key is not None and clip_key is not None, (
            f"compute_rl_policy_loss must accept rollout_lp & tis_clip for {algo}"
        )
        kwargs[clip_key] = 2.0

        losses: dict[str, float] = {}
        grad_norms: dict[str, float] = {}
        for label, r_lp in (
            ("on", rollout_on),
            ("down", rollout_down),
            ("sat", rollout_sat),
            ("extreme", rollout_extreme),
        ):
            moe.zero_grad(set_to_none=True)
            new_lp = grpo_step_mod.chunked_masked_token_logprobs(moe, x, full_mask, chunk_size=3)
            new_lp.retain_grad()
            loss, _stats = grpo_step_mod.compute_rl_policy_loss(
                new_lp, old_lp, ref_lp, shift_mask, advantage=1.5, **{**kwargs, lp_key: r_lp}
            )
            assert torch.isfinite(loss)
            loss.backward()
            assert new_lp.grad is not None and torch.isfinite(new_lp.grad).all()
            assert float(new_lp.grad[shift_mask == 0].abs().max().item()) == 0.0
            total_gn = sum(float(p.grad.norm().item()) for p in moe.parameters() if p.grad is not None)
            assert math.isfinite(total_gn) and total_gn > 0.0
            losses[label] = float(loss.item())
            grad_norms[label] = total_gn

        # Kill no-op TIS mutants: saturated (~2x) >> on-policy (1x) >> down-weighted (~0.135x),
        # while extreme(+6) saturates identically to sat(+2) at C_TIS=2.0!
        # Note: Seq-CISPO log_ratio_form (sanctioned by T3.07) has loss==0.0 when new_lp==old_lp
        # while its policy gradient scales strictly by w_tis; always enforce grad_norms for all 3
        # algos and check loss magnitude ratios whenever non-zero (always for gspo/sapo).
        if algo != "seq_cispo" or abs(losses["on"]) > 1e-9:
            assert abs(losses["sat"]) > 1.5 * abs(losses["on"]), (algo, losses)
            assert abs(losses["down"]) < 0.3 * abs(losses["on"]), (algo, losses)
        assert losses["extreme"] == pytest.approx(losses["sat"], rel=1e-4, abs=1e-5)
        assert grad_norms["sat"] > 1.5 * grad_norms["on"], (algo, grad_norms)
        assert grad_norms["down"] < 0.3 * grad_norms["on"], (algo, grad_norms)
        assert grad_norms["extreme"] == pytest.approx(grad_norms["sat"], rel=1e-4)


def test_t3_10_train_only_dual_opsd_hdpo_x_split_guard_x_clipped_forward_kl() -> None:
    """T3.10: Train-only DualOPSD/HDPO x Pydantic+runtime split lockout x clipped forward KL (tau=1e-7)."""
    # Part A: Live M1 Pydantic split guard on RolloutSample & RolloutBatch.
    ok_sample = RolloutSample(
        sample_id="s_ok",
        episode_id="e_ok",
        task_id="t_ok",
        role="red",
        group_id="g_ok",
        split="train",
        privileged_reference_c=ONE_BLOCK_C,
        reward=0.5,
    )
    assert ok_sample.split == "train"

    for bad_split in ("val", "final_held_out", None):
        with pytest.raises((ValidationError, ValueError)):
            RolloutSample(
                sample_id="s_bad",
                episode_id="e_bad",
                task_id="t_bad",
                role="red",
                group_id="g_bad",
                split=bad_split,  # type: ignore[arg-type]
                privileged_reference_c=ONE_BLOCK_C,
                reward=0.5,
            )
    with pytest.raises((ValidationError, ValueError)):
        RolloutBatch(
            batch_id="b_bad",
            step=0,
            role="red",
            split="val",
            model=ModelSpec(model_id="mock/red"),
            samples=[ok_sample],
        )

    # Part B: Discover M3 DualOPSD / HDPO clipped forward-KL API in grpo_step.py.
    opsd_fn = _discover_attr(
        grpo_step_mod,
        (
            "compute_dual_opsd_loss",
            "compute_opsd_kl_loss",
            "compute_hdpo_loss",
            "compute_privileged_distill_loss",
        ),
        "M3 Train-only DualOPSD/HDPO pointwise-clipped forward KL helper",
    )

    # Runtime refusal on non-train splits (defense in depth beyond Pydantic).
    torch.manual_seed(1010)
    base = ToyCausalLM(vocab_size=40, hidden_size=24, num_layers=2)
    student = ToyPeftWrapper(copy_toy_model(base), r=4, lora_alpha=8.0)
    teacher = ToyPeftWrapper(copy_toy_model(base), r=4, lora_alpha=8.0)
    with torch.no_grad():
        for b_p in teacher.lora_B.values():
            b_p.fill_(0.08)

    x = torch.tensor([[4, 5, 6, 7, 8, 9]], dtype=torch.long)
    mask = torch.tensor([[0, 0, 1, 1, 1, 0]], dtype=torch.long)
    m1 = mask[:, 1:]
    s_logits = student(x).logits[:, :-1, :].float()
    with torch.no_grad():
        t_logits = teacher(x).logits[:, :-1, :].float()

    def _loss_t(out: Any) -> torch.Tensor:
        return out[0] if isinstance(out, tuple) else out

    for forbidden in ("val", "final_held_out"):
        with pytest.raises((ValueError, PermissionError, AssertionError, RuntimeError)):
            opsd_fn(s_logits, t_logits, m1, split=forbidden, tau=1e-7)

    # 1. Identity zero property: identical teacher & student distributions have exact 0.0 KL.
    id_loss = _loss_t(opsd_fn(t_logits.detach(), t_logits.detach(), m1, split="train", tau=1e-7))
    assert float(id_loss.item()) == pytest.approx(0.0, abs=1e-6)

    # 2. Exact mask == 0 isolation (zero loss delta + exact 0.0 grad on masked positions).
    s_base = s_logits.detach().clone().requires_grad_(True)
    s_mut = s_logits.detach().clone()
    s_mut[:, 0, :] += 15.0
    s_mut[:, 4, :] -= 15.0
    s_mut = s_mut.requires_grad_(True)
    l_base = _loss_t(opsd_fn(s_base, t_logits.detach(), m1, split="train", tau=1e-7))
    l_mut = _loss_t(opsd_fn(s_mut, t_logits.detach(), m1, split="train", tau=1e-7))
    assert float(l_mut.item()) == pytest.approx(float(l_base.item()), abs=1e-6)
    l_mut.backward()
    assert s_mut.grad is not None and torch.isfinite(s_mut.grad).all()
    assert float(s_mut.grad[m1 == 0].abs().max().item()) == 0.0
    assert float(s_mut.grad[m1 == 1].abs().max().item()) > 0.0

    # 3. Causal tau clipping + analytical pointwise-clipped forward KL + direction asymmetry:
    # Teacher puts dominant mass on token 0 (logit +6.0) while student puts -80.0 (p_s ~ 1e-37).
    t_peak = t_logits.detach().clone()
    t_peak[:, 2, 0] = 6.0
    s_out = s_logits.detach().clone()
    s_out[:, 2, 0] = -80.0
    kl_1e2 = float(_loss_t(opsd_fn(s_out, t_peak, m1, split="train", tau=1e-2)).item())
    kl_1e7 = float(_loss_t(opsd_fn(s_out, t_peak, m1, split="train", tau=1e-7)).item())
    kl_1e12 = float(_loss_t(opsd_fn(s_out, t_peak, m1, split="train", tau=1e-12)).item())
    kl_swapped = float(_loss_t(opsd_fn(t_peak, s_out, m1, split="train", tau=1e-7)).item())
    assert 0.0 < kl_1e2 < kl_1e7 < kl_1e12, (kl_1e2, kl_1e7, kl_1e12)
    assert (kl_1e7 - kl_1e2) > 1.0 and (kl_1e12 - kl_1e7) > 1.0
    assert kl_1e7 > 2.0 * kl_swapped, (
        f"Expected asymmetric forward KL (kl={kl_1e7:.4f} > 2*swapped={kl_swapped:.4f})"
    )

    with torch.no_grad():
        m_f = m1.float()
        act = float(m_f.sum().item())
        pt = F.softmax(t_peak, dim=-1)
        ps = F.softmax(s_out, dim=-1)
        log_pt = F.log_softmax(t_peak, dim=-1)
        log_ps = F.log_softmax(s_out, dim=-1)
        kl_form_a_sum = float(((pt * (torch.log(pt.clamp(min=1e-7)) - torch.log(ps.clamp(min=1e-7)))).sum(dim=-1) * m_f).sum().item())
        kl_form_b_sum = float(((pt * (log_pt - log_ps).clamp(max=math.log(1e7))).sum(dim=-1) * m_f).sum().item())
        kl_unclipped_mean = float((((pt * (log_pt - log_ps)).sum(dim=-1) * m_f).sum() / act).item())
    matches_analytical = any(
        abs(kl_1e7 - ref_v) < tol
        for ref_v, tol in (
            (kl_form_a_sum / act, 0.10),
            (kl_form_b_sum / act, 0.10),
            (kl_form_a_sum, 0.30),
            (kl_form_b_sum, 0.30),
        )
    )
    assert matches_analytical, (
        f"kl(tau=1e-7)={kl_1e7:.4f} does not match pointwise-clipped forward KL "
        f"(mean~{kl_form_a_sum / act:.4f}/{kl_form_b_sum / act:.4f}, unclipped_mean={kl_unclipped_mean:.4f})"
    )
    assert kl_1e7 < 0.75 * (kl_unclipped_mean * act)

    # 4. End-to-end LoRA grad isolation: student.lora_B receives non-zero grad, teacher stays frozen.
    s_logits_outlier = s_logits.clone()
    s_logits_outlier[:, 2, 0] = -80.0
    kl_loss = _loss_t(opsd_fn(s_logits_outlier, t_peak.detach(), m1, split="train", tau=1e-7))
    assert torch.isfinite(kl_loss) and float(kl_loss.item()) > 0.0
    kl_loss.backward()
    assert any(p.grad is not None and float(p.grad.abs().sum().item()) > 0.0 for p in student.lora_B.values())
    assert all(p.grad is None for p in teacher.parameters())


def test_t3_11_dapo_zero_var_filter_x_dr_grpo_length_norm_x_chunked_fp32_logprobs() -> None:
    """T3.11: DAPO filter x Dr.GRPO constant length norm x chunked FP32 LM-head logprobs + oracle."""
    samples = [
        {"sample_id": "flat1", "group_id": "g_flat", "reward": 0.5},
        {"sample_id": "flat2", "group_id": "g_flat", "reward": 0.5},
        {"sample_id": "var1", "group_id": "g_var", "reward": 3.0},
        {"sample_id": "var2", "group_id": "g_var", "reward": -1.0},
    ]
    adv_dr = grpo_step_mod.compute_group_advantages(samples, scale_by_std=False)
    kept_s, kept_a, dropped = grpo_step_mod.filter_zero_variance_groups(samples, adv_dr)
    assert dropped == 2
    assert [s["sample_id"] for s in kept_s] == ["var1", "var2"]
    # g_var has mean=1.0, std=2.0 -> Dr.GRPO unscaled advantages are [+2.0, -2.0] (NOT [+1.0, -1.0]!)
    assert kept_a == [pytest.approx(2.0, abs=1e-6), pytest.approx(-2.0, abs=1e-6)]

    # Verify chunked_masked_token_logprobs FP32 LM-head parity on BOTH FP32 and BF16 ToyCausalLM.
    torch.manual_seed(1111)
    model_fp32 = ToyCausalLM(vocab_size=48, hidden_size=24, num_layers=2)
    x_seq = torch.tensor(
        [
            [4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17],
            [4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17],
        ],
        dtype=torch.long,
    )
    # Unequal active lengths: seq 0 has 4 active tokens, seq 1 has 12 active tokens!
    full_mask = torch.tensor(
        [
            [0, 0, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0],
            [0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
        ],
        dtype=torch.long,
    )
    shift_mask = full_mask[:, 1:]
    assert int(shift_mask[0].sum().item()) == 4 and int(shift_mask[1].sum().item()) == 12

    for dtype, atol in ((torch.float32, 1e-5), (torch.bfloat16, 1e-4)):
        mdl = copy_toy_model(model_fp32).to(dtype=dtype)
        c_small = grpo_step_mod.chunked_masked_token_logprobs(mdl, x_seq, full_mask, chunk_size=3)
        c_large = grpo_step_mod.chunked_masked_token_logprobs(mdl, x_seq, full_mask, chunk_size=512)
        dense_logits = mdl(x_seq).logits[:, :-1, :].float()
        dense_lp = F.log_softmax(dense_logits, dim=-1).gather(-1, x_seq[:, 1:].unsqueeze(-1)).squeeze(-1)
        dense_masked = dense_lp * shift_mask.float()
        assert c_small.dtype == torch.float32
        assert torch.allclose(c_small, c_large, atol=1e-6)
        assert torch.allclose(c_small, dense_masked, atol=atol)
        assert float(c_small[shift_mask == 0].abs().max().item()) == 0.0

    # Dr.GRPO constant length normalizer (max_completion_len=16) + asymmetric k3 KL + NaN/Inf poisoning.
    with torch.no_grad():
        base_lp = grpo_step_mod.chunked_masked_token_logprobs(model_fp32, x_seq, full_mask, chunk_size=3).detach()
    deltas = torch.linspace(-0.08, 0.09, steps=shift_mask.shape[1]).unsqueeze(0).repeat(2, 1)
    old_lp = torch.where(shift_mask > 0, base_lp - deltas, torch.full_like(base_lp, float("nan")))
    ref_lp = torch.where(shift_mask > 0, base_lp + 0.12 * torch.sign(deltas + 0.01), torch.full_like(base_lp, float("inf")))
    new_lp = torch.where(shift_mask > 0, base_lp, torch.full_like(base_lp, float("-inf"))).requires_grad_(True)

    adv_t = torch.tensor(kept_a, dtype=torch.float32)
    max_comp = 16
    kl_coef = 0.04
    loss_dr, stats_dr = grpo_step_mod.compute_rl_policy_loss(
        new_lp,
        old_lp,
        ref_lp,
        shift_mask,
        adv_t,
        algorithm="dr_grpo",
        importance_sampling_level="token",
        length_norm_mode="dr_grpo",
        max_completion_len=max_comp,
        kl_coef=kl_coef,
    )
    loss_dr.backward()
    assert new_lp.grad is not None and torch.isfinite(new_lp.grad).all()
    assert float(new_lp.grad[shift_mask == 0].abs().max().item()) == 0.0
    assert (new_lp.grad[shift_mask == 1].abs() > 0.0).all()

    # Compare against analytical derivative AND central finite difference (h=1e-3).
    clean_new = torch.where(shift_mask > 0, base_lp, torch.zeros_like(base_lp))
    fd_grad = _central_diff_grad(
        lambda x: grpo_step_mod.compute_rl_policy_loss(
            x,
            old_lp,
            ref_lp,
            shift_mask,
            adv_t,
            algorithm="dr_grpo",
            importance_sampling_level="token",
            length_norm_mode="dr_grpo",
            max_completion_len=max_comp,
            kl_coef=kl_coef,
        )[0],
        clean_new,
        h=1e-3,
    )
    assert torch.allclose(new_lp.grad[shift_mask == 1], fd_grad[shift_mask == 1], atol=1e-4)

    # Analytical check: with all deltas inside [-0.09, +0.09] < 0.2 clip, unclipped ratio=exp(deltas)
    # PG grad per active token scales by 1 / (2 * max_comp) for BOTH short (4) and long (12) seqs!
    m_f = shift_mask.float()
    act = m_f.sum(dim=-1, keepdim=True)
    safe_o = torch.where(shift_mask > 0, old_lp, torch.zeros_like(old_lp))
    safe_r = torch.where(shift_mask > 0, ref_lp, torch.zeros_like(ref_lp))
    ratio = torch.exp(clean_new - safe_o)
    dpg = -(ratio * adv_t.unsqueeze(-1)) / (2.0 * float(max_comp))
    dkl = (1.0 - torch.exp(safe_r - clean_new)) / (2.0 * act)
    expected_grad = (dpg + kl_coef * dkl) * m_f
    assert torch.allclose(new_lp.grad, expected_grad, atol=1e-5)

    # Prove Dr.GRPO strictly differs from token-normalized GRPO on unequal completion lengths (4 vs 12).
    new_tok = clean_new.clone().detach().requires_grad_(True)
    loss_tok, _ = grpo_step_mod.compute_rl_policy_loss(
        new_tok,
        old_lp,
        ref_lp,
        shift_mask,
        adv_t,
        algorithm="grpo",
        importance_sampling_level="token",
        length_norm_mode="token",
        kl_coef=0.0,
    )
    loss_dr_nokl, _ = grpo_step_mod.compute_rl_policy_loss(
        clean_new.clone().detach().requires_grad_(True),
        old_lp,
        ref_lp,
        shift_mask,
        adv_t,
        algorithm="dr_grpo",
        importance_sampling_level="token",
        length_norm_mode="dr_grpo",
        max_completion_len=max_comp,
        kl_coef=0.0,
    )
    assert abs(float(loss_tok.item()) - float(loss_dr_nokl.item())) > 0.1
    assert stats_dr["active_tokens"] == pytest.approx(16.0)


# ===========================================================================
# Group C — ARCH_MOD / PEFT / State Persistence / Fair Cast / G4 (T3.12–T3.16)
# ===========================================================================


def test_t3_12_arch_mods_1_to_5_x_peft_lora_x_state_reload_x_disable_arch_mods_ref_lp(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """T3.12: ARCH-1..5 x ToyPeftWrapper x save/load_arch_mod_state x disable_arch_mods ref_lp."""
    state_mod = require_module("obf_re_rl.cloud.arch_mods.state")
    load_arch_mod_state = require_attr(state_mod, "load_arch_mod_state")
    disable_arch_mods = require_attr(state_mod, "disable_arch_mods")

    arch1_name = resolve_arch_mod_name(
        ["native_shared_expert_width_expansion", "arch1_shared_expert_width_expansion", "shared_expert_width_expansion"],
        ["NativeSharedExpertWidthExpansion", "NativeSharedExpertWidthExpansionPlugin"],
    )
    arch2_name = resolve_arch_mod_name(
        ["native_qwen3_moe_shared_expert_injection", "arch2_qwen3_moe_shared_expert_injection", "qwen3_moe_shared_expert_injection"],
        ["NativeQwen3MoeSharedExpertInjection", "NativeQwen3MoeSharedExpertInjectionPlugin"],
    )
    arch4_name = resolve_arch_mod_name(
        ["dense_top_block_expansion", "arch4_dense_top_block_expansion"],
        ["DenseTopBlockExpansion", "DenseTopBlockExpansionPlugin"],
    )
    arch5_name = resolve_arch_mod_name(
        ["aux_verifier_value_head", "arch5_aux_verifier_value_head"],
        ["AuxVerifierValueHead", "AuxVerifierValueHeadPlugin"],
    )

    x = torch.tensor([[4, 5, 6, 7, 8, 9]], dtype=torch.long)
    mask = torch.tensor([[0, 0, 1, 1, 1, 1]], dtype=torch.long)

    # Scenario 1 focuses on ARCH-1 + ARCH-5 (64-vocab, exact disable_arch_mods ref_lp parity;
    # ARCH-3 special_tokens_resize is dedicated in T3.13); Scenario 2 covers ARCH-2 + ARCH-4.
    scenarios = [
        (
            "red_qwen35",
            lambda: ToyQwen3_5MoeLM(vocab_size=64, hidden_size=32, shared_expert_intermediate_size=16, num_layers=2),
            [
                {"name": arch1_name, "enabled": True, "params": {"target_intermediate_size": 32}},
                {"name": arch5_name, "enabled": True, "params": {}},
            ],
        ),
        (
            "blue_qwen3moe",
            lambda: ToyQwen3MoeLM(vocab_size=64, hidden_size=32, num_layers=2),
            [
                {"name": arch2_name, "enabled": True, "params": {"shared_expert_intermediate_size": 24}},
                {"name": arch4_name, "enabled": True, "params": {"num_new_layers": 1}},
            ],
        ),
    ]

    for tag, factory, arch_specs in scenarios:
        torch.manual_seed(1200 if tag == "red_qwen35" else 1201)
        clean_base = factory()
        with torch.no_grad():
            step0_logits = clean_base(x).logits.clone()
            step0_ref_lp = grpo_step_mod.chunked_masked_token_logprobs(clean_base, x, mask).clone()

        captured_models: list[ToyPeftWrapper] = []

        # Inject CPU toy models via sys.modules["transformers"] + sys.modules["peft"] so REAL
        # grpo_step.run_grpo_training -> _load_trainable_model runs M3's C4 apply-order
        # (load base -> apply_arch_mods -> PEFT -> load_arch_mod_state) with zero bypass!
        fake_tf = ModuleType("transformers")
        fake_peft = ModuleType("peft")

        class _AutoTok:
            @staticmethod
            def from_pretrained(*_args: Any, **_kwargs: Any) -> MockChatTokenizer:
                return MockChatTokenizer(vocab_size=64)

        class _AutoModel:
            @staticmethod
            def from_pretrained(
                *_args: Any,
                _base: nn.Module = clean_base,
                **_kwargs: Any,
            ) -> nn.Module:
                return copy_toy_model(_base)

        class _LoraCfg:
            def __init__(self, **kwargs: Any) -> None:
                self.kwargs = kwargs

        class _PeftMod:
            @staticmethod
            def from_pretrained(
                base: nn.Module,
                adapter_dir: str | Path,
                *_args: Any,
                _cap: list[ToyPeftWrapper] = captured_models,
                **_kwargs: Any,
            ) -> ToyPeftWrapper:
                acfg_p = Path(adapter_dir) / "adapter_config.json"
                acfg = json.loads(acfg_p.read_text(encoding="utf-8")) if acfg_p.is_file() else {}
                wrapped = ToyPeftWrapper(
                    base,
                    r=int(acfg.get("r", 4)),
                    lora_alpha=float(acfg.get("lora_alpha", 8.0)),
                )
                ToyPeftWrapper.load_adapter_weights(wrapped, Path(adapter_dir))
                _cap.append(wrapped)
                return wrapped

        def _get_peft(
            base: nn.Module,
            cfg: Any,
            _cap: list[ToyPeftWrapper] = captured_models,
        ) -> ToyPeftWrapper:
            wrapped = ToyPeftWrapper(
                base,
                r=int(cfg.kwargs.get("r", 4)),
                lora_alpha=float(cfg.kwargs.get("lora_alpha", 8.0)),
            )
            _cap.append(wrapped)
            return wrapped

        fake_tf.AutoTokenizer = _AutoTok  # type: ignore[attr-defined]
        fake_tf.AutoModelForCausalLM = _AutoModel  # type: ignore[attr-defined]
        fake_peft.LoraConfig = _LoraCfg  # type: ignore[attr-defined]
        fake_peft.PeftModel = _PeftMod  # type: ignore[attr-defined]
        fake_peft.get_peft_model = _get_peft  # type: ignore[attr-defined]
        fake_peft.prepare_model_for_kbit_training = lambda m: m  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "transformers", fake_tf)
        monkeypatch.setitem(sys.modules, "peft", fake_peft)

        args = grpo_step_mod.parse_args(
            [
                "--batch",
                str(tmp_path / f"{tag}_b.json"),
                "--output-dir",
                str(tmp_path / f"{tag}_s0"),
                "--trainer-engine",
                "peft",
                "--epochs",
                "1",
                "--grad-accum-steps",
                "1",
            ]
        )
        base_batch = {
            "batch_id": f"b_{tag}_0",
            "step": 0,
            "role": "red" if tag == "red_qwen35" else "blue",
            "algorithm": "gspo",
            "learning_rate": 5e-4,
            "kl_coef": 0.04,
            "lora_rank": 4,
            "lora_alpha": 8,
            "model": {
                "model_id": f"toy/{tag}",
                "architecture": "moe",
                "dtype": "float32",
                "quantization": "none",
                "max_model_len": 128,
                "arch_mods": arch_specs,
            },
            "samples": [
                {
                    "sample_id": "s1",
                    "group_id": "g1",
                    "reward": 2.0,
                    "messages": [{"role": "user", "content": "reverse target_fn"}],
                    "completion": "return a ^ b;",
                },
                {
                    "sample_id": "s2",
                    "group_id": "g1",
                    "reward": -1.0,
                    "messages": [{"role": "user", "content": "reverse target_fn"}],
                    "completion": "return 0;",
                },
            ],
        }

        ckpt0 = tmp_path / f"{tag}_ckpt0"
        grpo_step_mod.run_grpo_training(base_batch, args, ckpt0)
        assert len(captured_models) == 1
        assert (ckpt0 / "arch_mods_weights.pt").is_file()
        assert (ckpt0 / "arch_mods_manifest.json").is_file()
        assert "sha256" in (ckpt0 / "arch_mods_manifest.json").read_text(encoding="utf-8").lower()

        trained_s0 = captured_models[-1]
        with torch.no_grad():
            s0_logits = trained_s0(x).logits.clone()
            with trained_s0.disable_adapter():
                s0_adapter_only_lp = grpo_step_mod.chunked_masked_token_logprobs(
                    trained_s0, x, mask
                ).clone()
        assert not torch.allclose(s0_logits, step0_logits, atol=1e-5)
        assert not torch.allclose(s0_adapter_only_lp, step0_ref_lp, atol=1e-4)

        # Fresh reload from ckpt0 MUST match trained Step-0 forward logits.
        fresh_check = copy_toy_model(clean_base)
        tok_check = MockChatTokenizer(vocab_size=64)
        apply_arch_mods(fresh_check, tok_check, [ArchModSpec.model_validate(s) for s in arch_specs])
        reloaded = ToyPeftWrapper(fresh_check, r=4, lora_alpha=8.0)
        ToyPeftWrapper.load_adapter_weights(reloaded, ckpt0)
        load_arch_mod_state(reloaded, ckpt0)
        with torch.no_grad():
            assert torch.allclose(reloaded(x).logits, s0_logits, atol=1e-5)

        # Step 1 zero-LR resume check via real grpo_step.run_grpo_training: kills the #1 P0 bug
        # where run_grpo_training skips load_arch_mod_state on resume and wipes Step-0 arch_mods!
        step1_batch = {
            **base_batch,
            "batch_id": f"b_{tag}_1",
            "step": 1,
            "model": {**base_batch["model"], "lora_adapter_path": str(ckpt0)},
        }
        step1_resume_check = {**step1_batch, "learning_rate": 0.0}
        grpo_step_mod.run_grpo_training(
            step1_resume_check, args, tmp_path / f"{tag}_ckpt1_resume_check"
        )
        assert len(captured_models) == 2
        resumed_s1 = captured_models[-1]
        with torch.no_grad():
            assert torch.allclose(resumed_s1(x).logits, s0_logits, atol=1e-5), (
                "P0 violation: grpo_step.run_grpo_training did not reproduce Step-0 logits on resume"
            )
            with resumed_s1.disable_adapter():
                resumed_ao_lp = grpo_step_mod.chunked_masked_token_logprobs(resumed_s1, x, mask)
            assert torch.allclose(resumed_ao_lp, s0_adapter_only_lp, atol=1e-5), (
                "P0 violation: grpo_step.run_grpo_training dropped arch_mods_weights.pt on resume!"
            )

        # Step 1 non-zero LR resume + disable_adapter + disable_arch_mods exact Step-0 ref_lp parity!
        ckpt1 = tmp_path / f"{tag}_ckpt1"
        grpo_step_mod.run_grpo_training(step1_batch, args, ckpt1)
        assert len(captured_models) == 3
        trained_s1 = captured_models[-1]
        with torch.no_grad():
            with trained_s1.disable_adapter():
                adapter_only_lp = grpo_step_mod.chunked_masked_token_logprobs(trained_s1, x, mask)
            assert not torch.allclose(adapter_only_lp, step0_ref_lp, atol=1e-4)
            with trained_s1.disable_adapter(), disable_arch_mods(trained_s1):
                restored_lp = grpo_step_mod.chunked_masked_token_logprobs(trained_s1, x, mask)
            assert torch.allclose(restored_lp, step0_ref_lp, atol=1e-5)


def test_t3_13_arch3_vocab_resize_x_save_state_x_train_new_tokens_only_x_step0_prob_identity(
    tmp_path: Path,
) -> None:
    """T3.13: ARCH-3 special_tokens_resize x save/load_arch_mod_state x train_new_tokens_only x prob identity."""
    state_mod = require_module("obf_re_rl.cloud.arch_mods.state")
    save_arch_mod_state = require_attr(state_mod, "save_arch_mod_state")
    load_arch_mod_state = require_attr(state_mod, "load_arch_mod_state")

    torch.manual_seed(1313)
    model = ToyCausalLM(vocab_size=48, hidden_size=24, num_layers=2, tied_weights=False, lm_head_bias=True)
    fresh = copy_toy_model(model)
    tok = MockChatTokenizer(vocab_size=48)
    tok_fresh = MockChatTokenizer(vocab_size=48)

    old_embed = model.get_input_embeddings().weight.detach().clone()
    old_head = model.get_output_embeddings().weight.detach().clone()
    x_base = torch.tensor([[4, 5, 6, 7]], dtype=torch.long)
    with torch.no_grad():
        step0_logits = model(x_base).logits.clone()
        step0_probs = F.softmax(step0_logits, dim=-1)

    spec = ArchModSpec(
        name="special_tokens_resize",
        params={
            "tokens": ["<re_cfg>", "<re_mba>", "<re_z3>", "<re_slice>"],
            "train_new_tokens_only": True,
            "new_token_logit_bias": -30.0,
        },
    )
    reports = apply_arch_mods(model, tok, [spec], sample_inputs=x_base)
    rep = reports[0]
    assert rep.applied is True
    assert rep.details.get("logits_identity_verified") is True
    assert rep.details.get("prob_distribution_identity_verified") is True
    assert float(rep.details.get("max_logit_diff", 1.0)) < 1e-5
    assert float(rep.details.get("max_prob_diff", 1.0)) < 1e-5

    with torch.no_grad():
        post_logits = model(x_base).logits
        post_probs = F.softmax(post_logits, dim=-1)
    assert torch.allclose(post_logits[:, :, :48], step0_logits, atol=1e-5)
    assert torch.allclose(post_probs[:, :, :48], step0_probs, atol=1e-5)

    # Snapshot mean-initialized new rows [48:] immediately after resize (before SGD!).
    init_new_embed = model.get_input_embeddings().weight[48:].detach().clone()
    init_new_head = model.get_output_embeddings().weight[48:].detach().clone()

    # Freeze non-embedding params and run 3 SGD steps on new token IDs [48..51].
    for name, p in model.named_parameters():
        if "embed_tokens" not in name and "lm_head" not in name:
            p.requires_grad_(False)
    opt = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=0.25)
    x_new = torch.tensor([[4, 48, 49, 50, 51]], dtype=torch.long)
    for _ in range(3):
        opt.zero_grad()
        model(x_new).logits.pow(2).mean().backward()
        opt.step()

    trained_new_embed = model.get_input_embeddings().weight[48:].detach().clone()
    trained_new_head = model.get_output_embeddings().weight[48:].detach().clone()
    assert torch.equal(model.get_input_embeddings().weight[:48], old_embed)
    assert torch.equal(model.get_output_embeddings().weight[:48], old_head)
    assert not torch.equal(trained_new_embed, init_new_embed), (
        "New embedding rows [48:] failed to update from mean-init during SGD"
    )
    assert not torch.equal(trained_new_head, init_new_head), (
        "New lm_head rows [48:] failed to update during SGD"
    )

    with torch.no_grad():
        trained_logits = model(x_new).logits.clone()

    save_arch_mod_state(model, tok, tmp_path, reports)
    apply_arch_mods(fresh, tok_fresh, [spec])
    load_arch_mod_state(fresh, tmp_path)

    assert torch.equal(fresh.get_input_embeddings().weight[:48], old_embed)
    assert torch.equal(fresh.get_output_embeddings().weight[:48], old_head)
    assert torch.equal(fresh.get_input_embeddings().weight[48:], trained_new_embed)
    assert torch.equal(fresh.get_output_embeddings().weight[48:], trained_new_head)
    with torch.no_grad():
        assert torch.allclose(fresh(x_new).logits, trained_logits, atol=1e-6)


def test_t3_14_fair_cast_bf16_export_x_low_lr_multistep_rl() -> None:
    """T3.14: fair_cast_export_bf16 eliminates BF16 RTN stagnation across 25 low-LR RL steps."""
    state_mod = require_module("obf_re_rl.cloud.arch_mods.state")
    fair_cast = require_attr(state_mod, "fair_cast_export_bf16")

    torch.manual_seed(1414)
    base = ToyCausalLM(vocab_size=32, hidden_size=24, num_layers=1)
    # Place earlier layers cleanly on the BF16 grid (so LayerNorm stays non-degenerate) and
    # place lm_head.weight at exact BF16 grid 1.0 (ULP = 2^-7 = 0.0078125 above, 0.00390625 below).
    with torch.no_grad():
        for p in base.parameters():
            p.copy_(p.to(torch.bfloat16).float())
        base.lm_head.weight.fill_(1.0)

    master_rtn = copy_toy_model(base)
    served_rtn = copy_toy_model(base).to(torch.bfloat16)
    master_fc = copy_toy_model(base)
    served_fc = copy_toy_model(base).to(torch.bfloat16)
    init_lm_bf16 = base.lm_head.weight.detach().to(torch.bfloat16).clone()

    x = torch.tensor([[4, 5, 6, 7, 8, 9]], dtype=torch.long)
    mask = torch.tensor([[0, 0, 1, 1, 1, 1]], dtype=torch.long)
    shift_mask = mask[:, 1:]
    opt_rtn = torch.optim.SGD([master_rtn.lm_head.weight], lr=1e-4)
    opt_fc = torch.optim.SGD([master_fc.lm_head.weight], lr=1e-4)

    fc_sig = inspect.signature(fair_cast)
    has_err_fb = "error_feedback" in fc_sig.parameters
    rl_err_fb = torch.zeros_like(master_fc.lm_head.weight)
    rtn_rl_changed = 0
    fc_rl_changed = 0

    for step in range(25):
        for master, served, opt, use_fc in (
            (master_rtn, served_rtn, opt_rtn, False),
            (master_fc, served_fc, opt_fc, True),
        ):
            opt.zero_grad()
            with torch.no_grad():
                old_lp = grpo_step_mod.chunked_masked_token_logprobs(served, x, mask, chunk_size=4)
            new_lp = grpo_step_mod.chunked_masked_token_logprobs(master, x, mask, chunk_size=4)
            loss, _ = grpo_step_mod.compute_rl_policy_loss(
                new_lp, old_lp, old_lp.clone(), shift_mask, advantage=1.0, algorithm="grpo", kl_coef=0.0
            )
            assert torch.isfinite(loss)
            loss.backward()
            opt.step()

            with torch.no_grad():
                if not use_fc:
                    served.lm_head.weight.copy_(master.lm_head.weight.to(torch.bfloat16))
                    rtn_rl_changed += int((served.lm_head.weight != init_lm_bf16).sum().item())
                else:
                    if has_err_fb:
                        out = fair_cast(
                            master.lm_head.weight,
                            served.lm_head.weight,
                            seed=1400 + step,
                            error_feedback=rl_err_fb,
                        )
                    else:
                        out = fair_cast(
                            master.lm_head.weight,
                            served.lm_head.weight,
                            seed=1400 + step,
                        )
                    if isinstance(out, torch.Tensor) and out is not served.lm_head.weight:
                        served.lm_head.weight.copy_(out)
                    fc_rl_changed += int((served.lm_head.weight != init_lm_bf16).sum().item())

    # Sub-ULP RL stagnation check: naive RTN stalls at 0 updates while Fair Cast updates lm_head.
    assert rtn_rl_changed == 0, f"Expected sub-ULP RTN stagnation (0 flips), got {rtn_rl_changed}"
    assert fc_rl_changed > 0, "Fair Cast served BF16 copy never updated across 25 low-LR RL steps"

    # Explicit sub-ULP directional drift oracle (w_fp32 = 1.0 + 1.5e-3 << half-ULP 0.00390625):
    # Naive RTN stays 100% stuck at 1.0 (0 updates, bias = 1.5e-3), while BOTH stochastic rounding
    # and deterministic error-feedback produce >0 updates and strictly < 0.5 * RTN bias!
    w_drift = torch.full((2048,), 1.0 + 1.5e-3, dtype=torch.float32)
    b_rtn = w_drift.to(torch.bfloat16)
    assert int((b_rtn != 1.0).sum().item()) == 0
    rtn_drift_bias = abs(float(b_rtn.float().mean().item()) - (1.0 + 1.5e-3))
    assert rtn_drift_bias == pytest.approx(1.5e-3, abs=1e-5)

    b_fc = torch.ones_like(w_drift, dtype=torch.bfloat16)
    drift_err_fb = torch.zeros_like(w_drift)
    fc_drift_changed = 0
    fc_step_means: list[float] = []
    for step in range(20):
        kw = {"error_feedback": drift_err_fb} if has_err_fb else {}
        out_d = fair_cast(w_drift, b_fc, seed=7000 + step, **kw)
        res_d = out_d if isinstance(out_d, torch.Tensor) else b_fc
        fc_drift_changed += int((res_d != 1.0).sum().item())
        fc_step_means.append(float(res_d.float().mean().item()))

    fc_drift_bias = abs((sum(fc_step_means) / len(fc_step_means)) - (1.0 + 1.5e-3))
    assert fc_drift_changed > 0, "Fair Cast produced 0 flips on sub-ULP drift (naive RTN mutant!)"
    assert fc_drift_bias < 0.5 * rtn_drift_bias, (
        f"Fair Cast bias ({fc_drift_bias:.6f}) did not strictly beat RTN ({rtn_drift_bias:.6f})"
    )

    # Fixed-seed deterministic reproducibility check.
    with torch.no_grad():
        buf_a = torch.empty_like(w_drift, dtype=torch.bfloat16)
        buf_b = torch.empty_like(w_drift, dtype=torch.bfloat16)
        kw_a = {"error_feedback": torch.zeros_like(w_drift)} if has_err_fb else {}
        kw_b = {"error_feedback": torch.zeros_like(w_drift)} if has_err_fb else {}
        out_a = fair_cast(w_drift, buf_a, seed=9999, **kw_a)
        out_b = fair_cast(w_drift, buf_b, seed=9999, **kw_b)
        res_a = out_a if isinstance(out_a, torch.Tensor) else buf_a
        res_b = out_b if isinstance(out_b, torch.Tensor) else buf_b
        assert torch.equal(res_a, res_b), "Non-deterministic fair_cast_export_bf16 on fixed seed"


def test_t3_15_single_g4_in_place_handoff_x_vllm_stop_x_lora_alias_x_arch_tarball(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """T3.15: Single-G4 in-place Rollout->Stop->Train->Reload x arch_mods tarball x LoRA alias."""
    import obf_re_rl.cloud.colab_backend as cb_mod

    runner, state = make_mock_colab_cli_runner(balance_cu=2000.0, exec_advance_sec=60.0)
    monkeypatch.setattr(cb_mod.time, "monotonic", lambda: state.clock[0])

    hw = HardwareProfile(
        name="g4_t3_15",
        gpu_tier="G4",
        vram_gb=96.0,
        supports_bf16=True,
        preferred_dtype="bfloat16",
        estimated_cu_per_hour=12.35,
        max_cu_budget=20.0,
    )
    cli = ColabCLI(runner=runner)
    backend = ColabInferenceBackend(
        hardware=hw,
        cli=cli,
        keep_session_alive=True,
        use_persistent_vllm_server=True,
    )
    trainer = ColabGRPOTrainer(
        hardware=hw,
        cli=cli,
        hall_of_fame_root=tmp_path / "hof",
    )

    # C5 required public handoff methods on ColabInferenceBackend & ColabGRPOTrainer.
    stop_vllm = require_attr(backend, "stop_persistent_vllm_instances")
    reload_vllm = require_attr(backend, "reload_persistent_vllm_instances")
    train_sig = inspect.signature(trainer.train_step)
    assert "shared_session" in train_sig.parameters or "inference_backend" in train_sig.parameters

    m_s1 = ModelSpec(
        model_id="Qwen/Qwen3.6-35B-A3B",
        architecture="moe",
        served_model_name="red-base",
        arch_mods=[ArchModSpec(name="special_tokens_resize", params={"tokens": ["<x>"]})],
    )
    try:
        # Step 1 Rollout -> Stop vLLM (<500 MiB) -> In-place Train -> Reload w/ Step-1 LoRA alias.
        r1 = backend.generate(
            InferenceRequest(
                request_id="req-s1",
                task_id="t1",
                role="red",
                model=m_s1,
                messages=[{"role": "user", "content": "reverse target_fn"}],
            )
        )
        assert r1.completions
        shared_sess = require_attr(backend, "shared_session")
        assert shared_sess is not None

        stop_vllm()
        b1 = RolloutBatch(
            batch_id="b_s1",
            step=0,
            role="red",
            model=m_s1,
            samples=[
                RolloutSample(sample_id="s1", episode_id="e1", task_id="t1", role="red", group_id="g1", reward=1.0, completion="a"),
                RolloutSample(sample_id="s2", episode_id="e2", task_id="t1", role="red", group_id="g1", reward=-1.0, completion="b"),
            ],
            output_checkpoint_dir=str(tmp_path / "ckpt_s1"),
        )
        t_kwargs: dict[str, Any] = {}
        if "shared_session" in train_sig.parameters:
            t_kwargs["shared_session"] = shared_sess
        if "inference_backend" in train_sig.parameters:
            t_kwargs["inference_backend"] = backend
        res1 = trainer.train_step(b1, **t_kwargs)
        assert res1.checkpoint_path

        m_s2 = m_s1.model_copy(
            update={"lora_adapter_path": res1.checkpoint_path, "lora_module_name": "red_step_1"}
        )
        reload_vllm([m_s2])
        r2 = backend.generate(
            InferenceRequest(
                request_id="req-s2",
                task_id="t1",
                role="red",
                model=m_s2,
                messages=[{"role": "user", "content": "reverse target_fn step 2"}],
            )
        )
        assert r2.completions
        stop_vllm()
        b2 = b1.model_copy(update={"batch_id": "b_s2", "step": 1, "model": m_s2, "output_checkpoint_dir": str(tmp_path / "ckpt_s2")})
        trainer.train_step(b2, **t_kwargs)
    finally:
        backend.close()

    # Exact 1 VM allocated & 1 VM stopped; zero leaked sessions.
    assert state.subcommands.count("new") == 1
    assert state.subcommands.count("stop") == 1
    assert state.active_sessions == {}

    # Verify serve_vllm.py stop invocation (env-var, CLI-arg, or -c style) + VRAM release threshold.
    serve_cmds_blob = "\n".join(
        " ".join(cmd)
        for cmd in state.commands
        if "exec" in cmd and any("serve_vllm" in tok for tok in cmd)
    )
    serve_execs_blob = "\n".join(
        json.dumps(e, default=str)
        for e in state.execs
        if "serve_vllm" in str(e.get("script_name", ""))
    )
    serve_wire_blob = serve_cmds_blob + "\n" + serve_execs_blob
    serve_wire_lower = serve_wire_blob.lower()
    assert (
        "--stop" in serve_wire_lower
        or "obf_re_rl_stop" in serve_wire_lower
        or '"stop": "1"' in serve_wire_lower
        or '"stop": "true"' in serve_wire_lower
    ), f"Missing serve_vllm.py stop invocation in execs/commands: {serve_wire_blob[:400]}"
    assert (
        "--vram-threshold-mib" in serve_wire_lower
        or "vram_threshold_mib" in serve_wire_lower
        or "500" in serve_wire_blob
    ), f"Missing VRAM release threshold (500 MiB) in serve_vllm stop wire: {serve_wire_blob[:400]}"

    # Step-2 LoRA module alias ("red_step_1") must be forwarded in exec args/env (excluding uploads).
    exec_and_cmd_blob = (
        json.dumps(state.execs, default=str)
        + "\n"
        + "\n".join(" ".join(cmd) for cmd in state.commands if "exec" in cmd)
    )
    assert "red_step_1" in exec_and_cmd_blob, (
        "Step-2 lora_module_name 'red_step_1' was not forwarded to serve_vllm.py / probe_model.py execs"
    )

    # Arch-mods tarball contains state/plugins/protocol/registry and ZERO verifier/corpus files.
    tar_uploads = [u for u in state.uploads if u["tar_members"] is not None]
    assert tar_uploads
    all_members = [m for u in tar_uploads for m in (u["tar_members"] or [])]
    assert any("arch_mods/state.py" in m for m in all_members)
    assert any("arch_mods/plugins.py" in m for m in all_members)
    assert any("protocol.py" in m for m in all_members)
    assert any("registry.py" in m for m in all_members)
    assert not any("verifier/" in m or "/corpus/" in m or m.startswith("corpus/") for m in all_members)

    # Verify LoRA alias forwarding across BOTH OpenAICompatBackend and probe_model.run_proxy_vllm_batch.
    oa = OpenAICompatBackend(base_url="http://mock.local/v1")
    _, oa_payload = oa._build_payload(
        InferenceRequest(request_id="oa1", task_id="t1", role="red", model=m_s2, messages=[{"role": "user", "content": "hi"}])
    )
    assert oa_payload["model"] == "red_step_1"

    seen_proxy_models: list[str] = []

    class _AliasHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            _ = (format, args)

        def do_GET(self) -> None:
            body = json.dumps({"data": [{"id": "red-base"}, {"id": "red_step_1"}]}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self) -> None:
            raw = self.rfile.read(int(self.headers.get("Content-Length", "0")))
            seen_proxy_models.append(str(json.loads(raw.decode("utf-8")).get("model", "")))
            body = json.dumps(
                {"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 2, "completion_tokens": 1}}
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(body)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _AliasHandler)
    thr = threading.Thread(target=srv.serve_forever, daemon=True)
    thr.start()
    try:
        url = f"http://127.0.0.1:{srv.server_address[1]}/v1"
        req_s2 = InferenceRequest(
            request_id="px1", task_id="t1", role="red", model=m_s2, messages=[{"role": "user", "content": "hi"}]
        )
        run_proxy_vllm_batch([req_s2.model_dump(mode="json")], [url], timeout_sec=10.0)
        assert seen_proxy_models == ["red_step_1"]
    finally:
        srv.shutdown()
        srv.server_close()


def test_t3_16_arch1_plus_mtp_coexpansion_x_peft_router_vision_exclusion_x_freeze_routers_false(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """T3.16: ARCH-1+ MTP co-expansion x PEFT router/vision exclusion x freeze_routers=False."""
    arch1_name = resolve_arch_mod_name(
        ["native_shared_expert_width_expansion", "arch1_shared_expert_width_expansion", "shared_expert_width_expansion"],
        ["NativeSharedExpertWidthExpansion", "NativeSharedExpertWidthExpansionPlugin"],
    )

    torch.manual_seed(1616)
    model = _ToyQwen3_5MoeWithMtpLM(
        vocab_size=64,
        hidden_size=32,
        moe_intermediate_size=16,
        shared_expert_intermediate_size=16,
        num_layers=2,
        num_experts=4,
    )
    base_unmodified = copy_toy_model(model)
    x = torch.tensor([[4, 5, 6, 7]], dtype=torch.long)
    with torch.no_grad():
        base_out = model(x)
        base_logits = base_out.logits.clone()
        base_mtp = model.forward_mtp(base_out.last_hidden_state).clone()

    rep = apply_arch_mods(
        model, None, [ArchModSpec(name=arch1_name, params={"target_intermediate_size": 48})]
    )[0]
    assert rep.applied is True and rep.identity_verified is True and rep.added_params > 0
    assert model.config.architectures == ["Qwen3_5MoeForConditionalGeneration"]
    assert model.config.text_config.shared_expert_intermediate_size == 48

    # Verify ALL main layers AND mtp.layers.0.mlp.shared_expert.* co-expanded 16 -> 48 w/ zero tail.
    for layer in (*model.model.language_model.layers, *model.mtp.layers):
        se = layer.mlp.shared_expert
        assert se.gate_proj.out_features == 48
        assert se.up_proj.out_features == 48
        assert se.down_proj.in_features == 48
        assert float(se.down_proj.weight[:, 16:].abs().max().item()) == 0.0

    with torch.no_grad():
        exp_out = model(x)
        assert torch.allclose(exp_out.logits, base_logits, atol=1e-5)
        assert torch.allclose(model.forward_mtp(exp_out.last_hidden_state), base_mtp, atol=1e-5)

    # PEFT target module selection must exclude vision_tower, ToyClippableLinear, and .gate routers.
    targets = grpo_step_mod.select_lora_target_modules(model, exclude_vision=True, exclude_routers=True)
    assert targets
    assert all("vision_tower" not in t for t in targets)
    assert all(not t.endswith(".gate") and ".gate." not in t for t in targets)

    # _load_trainable_model must honor freeze_routers=False AND freeze_routers=True on architecture="moe".
    fake_tf = ModuleType("transformers")
    fake_peft = ModuleType("peft")

    class _AutoTok:
        @staticmethod
        def from_pretrained(*args: Any, **kwargs: Any) -> MockChatTokenizer:
            _ = (args, kwargs)
            return MockChatTokenizer(vocab_size=64)

    class _AutoModel:
        @staticmethod
        def from_pretrained(*args: Any, **kwargs: Any) -> _ToyQwen3_5MoeWithMtpLM:
            _ = (args, kwargs)
            cloned = copy_toy_model(base_unmodified)
            for p in cloned.parameters():
                p.requires_grad_(True)
            return cloned

    class _LoraCfg:
        def __init__(self, **kwargs: Any) -> None:
            self.kwargs = kwargs

    class _PeftMod:
        @staticmethod
        def from_pretrained(base: nn.Module, *args: Any, **kwargs: Any) -> ToyPeftWrapper:
            _ = (args, kwargs)
            return ToyPeftWrapper(base, freeze_non_lora=False)

    fake_tf.AutoTokenizer = _AutoTok  # type: ignore[attr-defined]
    fake_tf.AutoModelForCausalLM = _AutoModel  # type: ignore[attr-defined]
    fake_peft.LoraConfig = _LoraCfg  # type: ignore[attr-defined]
    fake_peft.PeftModel = _PeftMod  # type: ignore[attr-defined]
    fake_peft.get_peft_model = lambda base, cfg: ToyPeftWrapper(  # type: ignore[attr-defined]
        base, r=cfg.kwargs.get("r", 4), lora_alpha=cfg.kwargs.get("lora_alpha", 8), freeze_non_lora=False
    )
    fake_peft.prepare_model_for_kbit_training = lambda m: m  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "transformers", fake_tf)
    monkeypatch.setitem(sys.modules, "peft", fake_peft)

    unfrozen_m, _, _, _, _ = grpo_step_mod._load_trainable_model(
        model_cfg={"model_id": "toy-qwen35", "architecture": "moe", "dtype": "float32", "quantization": "none"},
        batch={"lora_rank": 4, "lora_alpha": 8},
        resume_adapter_dir=None,
        trainer_engine="peft",
        freeze_routers=False,
    )
    gate_params = [(n, p) for n, p in unfrozen_m.named_parameters() if n.endswith(".mlp.gate.weight")]
    assert gate_params and all(p.requires_grad for _, p in gate_params)
    unfrozen_m(x).logits.pow(2).mean().backward()
    assert any(p.grad is not None and float(p.grad.abs().sum().item()) > 0.0 for _, p in gate_params)

    frozen_m, _, _, _, _ = grpo_step_mod._load_trainable_model(
        model_cfg={"model_id": "toy-qwen35", "architecture": "moe", "dtype": "float32", "quantization": "none"},
        batch={"lora_rank": 4, "lora_alpha": 8},
        resume_adapter_dir=None,
        trainer_engine="peft",
        freeze_routers=True,
    )
    frozen_gates = [(n, p) for n, p in frozen_m.named_parameters() if n.endswith(".mlp.gate.weight")]
    assert frozen_gates and all(not p.requires_grad for _, p in frozen_gates)


# ===========================================================================
# Group D — Docker / Async / Curriculum / 3-Mode Toolchain Pairs (T3.17–T3.24)
# ===========================================================================


@pytest.mark.docker
def test_t3_17_docker_airgapped_x_28way_async_concurrent_red_sessions(
    e2e_docker_uds_verifier: tuple[str, str],
) -> None:
    """T3.17: Air-gapped Docker verifier (--network none --read-only) x 28-way concurrent Red sessions."""
    sock_path, container_name = e2e_docker_uds_verifier
    vclient = VerifierClient(uds_path=sock_path, timeout_sec=120.0)
    try:
        task_ids = ("pico_is_complete", "cjson_parse_hex4", "miniz_adler32", "siphash_2_4")
        tasks_by_id: dict[str, TargetFunctionSpec] = {}
        ref_map: dict[str, str] = {}
        for tid in task_ids:
            t = vclient.sample_task(
                SampleTaskRequest(
                    task_id=tid,
                    fuzz_count=8,
                    perturbation=PerturbationSpec(enabled=False, profile="none"),
                )
            ).task
            tasks_by_id[tid] = t
            ref_map[tid] = t.ground_truth_c_code

        pipe = PassPipelineSpec(
            toolchain="x86_64_clang18_obfpass",
            pipeline_stage="optimizer_last",
            seed=17,
            passes=[
                ObfPassStep(name="mba_sub", params={"prob": 0.4, "depth": 1, "seed": 17}),
                ObfPassStep(name="const_enc", params={"prob": 0.5, "steps": 1, "seed": 18}),
            ],
        )
        specs: list[AgentEpisodeSpec] = []
        for rep_idx in range(7):
            for tid in task_ids:
                specs.append(
                    AgentEpisodeSpec(
                        task=tasks_by_id[tid],
                        red_model=ModelSpec(model_id="mock/red-28way", prompt_strategy="qwen3"),
                        episode_id=f"t3-17-{tid}-{rep_idx}",
                        pass_pipeline=pipe,
                        time_budget_sec=90.0,
                    )
                )
        assert len(specs) == 28

        cfg = load_config(
            CONFIGS_DIR / "default_g4.yaml",
            overrides={
                "backend": "mock",
                "verifier.enable_sanitizers": False,
                "agentic.max_concurrent_episodes": 28,
            },
        )
        mock_be = MockInferenceBackend(
            strategy="agentic",
            reference_solutions=ref_map,
            per_task_delay_sec={
                "pico_is_complete": 0.02,
                "cjson_parse_hex4": 0.02,
                "miniz_adler32": 0.05,
                "siphash_2_4": 0.65,
            },
        )
        runner = AsyncREAgentRunner(cfg, verifier=vclient, red_backend=mock_be, max_concurrent_episodes=28)
        results = asyncio.run(runner.run_episodes_async(specs))
        assert len(results) == 28
        assert all(r["red_verification"].passed is True for r in results)
        assert mock_be.concurrent_in_flight_peak >= 6

        fast_done = [r["completed_at_monotonic"] for r in results if "pico_is_complete" in r["episode_id"]]
        slow_done = [r["completed_at_monotonic"] for r in results if "siphash_2_4" in r["episode_id"]]
        assert max(fast_done) < min(slow_done) - 0.5
        assert docker_list_red_sessions(container_name) == []
    finally:
        vclient.close()


def test_t3_18_curriculum_s0_s1_s2_x_split_lockout_x_psro_hof_archiving(
    e2e_verifier_client: TestClient,
    tmp_path: Path,
) -> None:
    """T3.18: CurriculumConfig (S0->S1->S2) x split lockout (no final_held_out) x PSRO/HoF archiving."""
    # Split lockout at config + server level.
    for kw in (
        {"train_split": "final_held_out"},
        {"val_split": "final_held_out"},
        {"allowed_splits": ["train", "final_held_out"]},
    ):
        with pytest.raises((ValidationError, ValueError)):
            SelfPlayConfig(**kw)  # type: ignore[arg-type]

    resp_403 = e2e_verifier_client.post(
        VERIFIER_ENDPOINTS["sample_task"], json={"split": "final_held_out"}
    )
    assert resp_403.status_code == 403

    # M2 val split must be non-empty before running curriculum self-play.
    val_resp = e2e_verifier_client.get(VERIFIER_ENDPOINTS["list_tasks"], params={"split": "val"})
    assert val_resp.status_code == 200
    val_tasks = val_resp.json().get("tasks") or []
    assert len(val_tasks) >= 7, f"M2 val split missing/empty: got {len(val_tasks)} val tasks"

    curr_cls = require_attr(config_mod, "CurriculumConfig")
    stage_cls = require_attr(config_mod, "CurriculumStageConfig")
    cfg = load_config(
        CONFIGS_DIR / "default_g4.yaml",
        overrides={
            "backend": "mock",
            "grpo.enabled": True,
            "grpo.trainer_backend": "mock",
            "grpo.checkpoint_dir": str(tmp_path / "ckpts"),
            "grpo.hall_of_fame_every_steps": 1,
            "verifier.enable_sanitizers": False,
        },
    )
    cfg = cfg.model_copy(
        update={
            "curriculum": curr_cls(
                enabled=True,
                initial_stage="S0",
                stages=[
                    stage_cls(stage="S0", perturbation_enabled=False, perturbation_profile="none", perturbation_max_edits=0, pass_pipeline_preset=None, promote_pass_at_1=0.5),
                    stage_cls(stage="S1", perturbation_enabled=True, perturbation_profile="light", perturbation_max_edits=2, pass_pipeline_preset="s1_light_2pass", promote_pass_at_1=0.5),
                    stage_cls(stage="S2", perturbation_enabled=True, perturbation_profile="heavy", perturbation_max_edits=6, pass_pipeline_preset="s2_4pass_combo", promote_pass_at_1=1.0),
                ],
            )
        }
    )

    vclient = VerifierClient(client=e2e_verifier_client)
    sampled_splits: list[str] = []
    live_gt_by_task: dict[str, str] = {}
    orig_sample = vclient.sample_task

    def _wrapped_sample(req: SampleTaskRequest | None = None) -> Any:
        out = orig_sample(req)
        sampled_splits.append(str(out.task.split))
        live_gt_by_task[out.task.task_id] = out.task.ground_truth_c_code
        return out

    vclient.sample_task = _wrapped_sample  # type: ignore[method-assign]

    def _solving_red(req: InferenceRequest, _idx: int) -> str:
        code = live_gt_by_task.get(req.task_id, "")
        return f'<tool_call>{json.dumps({"name": "submit_final_c", "arguments": {"c_code": code}})}</tool_call>'

    blue_backend = MockInferenceBackend(strategy="agentic")
    red_backend = MockInferenceBackend(strategy="agentic", response_fn=_solving_red)
    trainer = MockRLTrainer(checkpoint_root=tmp_path / "ckpts")
    orch = EpisodeOrchestrator(
        cfg, verifier=vclient, blue_backend=blue_backend, red_backend=red_backend, trainer=trainer
    )

    summary = orch.run_agentic_self_play(
        num_steps=3,
        tasks_per_step=1,
        group_size=2,
        blue_mode="pass_pipeline",
        max_concurrent_episodes=2,
        output_dir=tmp_path / "curr_sp",
    )
    assert "final_held_out" not in sampled_splits
    step_rows = summary.get("steps") or summary.get("step_summaries") or []
    stages_seen = summary.get("curriculum_stages") or [
        s.get("curriculum_stage") for s in step_rows if s.get("curriculum_stage") is not None
    ]
    assert stages_seen == ["S0", "S1", "S2"], f"Expected S0->S1->S2 promotion, got {summary}"
    for step_idx in range(3):
        for role in ("blue", "red"):
            ckpt = tmp_path / "ckpts" / f"{role}_step_{step_idx}"
            assert (ckpt / "adapter_config.json").is_file()
            assert json.loads((ckpt / "adapter_config.json").read_text(encoding="utf-8")).get("hall_of_fame_snapshot") is True


def test_t3_19_boost_hybrid_adversarial_x_8pass_llvm_x_tsan_x_red_workstation(
    e2e_verifier_client: TestClient,
    tmp_path: Path,
    e2e_tmp_leak_guard: Path,
) -> None:
    """T3.19: C8 Boost/Hybrid adversarial obfuscation x 8/9-pass LLVM-18 x TSan x live Red workstation."""
    _ = e2e_tmp_leak_guard
    tc_mod = require_module("obf_re_rl.toolchain")
    ToolchainEngine = require_attr(tc_mod, "ToolchainEngine")
    ObfuscateRequest = require_attr(tc_mod, "ObfuscateRequest")
    ObfuscateResult = require_attr(tc_mod, "ObfuscateResult")
    BoostRoundTelemetry = require_attr(tc_mod, "BoostRoundTelemetry")

    vclient = VerifierClient(client=e2e_verifier_client)
    task = vclient.sample_task(
        SampleTaskRequest(
            task_id="miniz_adler32",
            fuzz_count=16,
            perturbation=PerturbationSpec(enabled=False, profile="none"),
        )
    ).task
    live_gt_by_task: dict[str, str] = {
        task.task_id: task.ground_truth_c_code,
        "__latest__": task.ground_truth_c_code,
    }
    live_tasks: dict[str, Any] = {task.task_id: task, "__latest__": task}
    orig_sample = vclient.sample_task

    def _wrapped_sample(req: SampleTaskRequest | None = None) -> Any:
        out = orig_sample(req)
        live_gt_by_task[out.task.task_id] = out.task.ground_truth_c_code
        live_gt_by_task["__latest__"] = out.task.ground_truth_c_code
        live_tasks[out.task.task_id] = out.task
        live_tasks["__latest__"] = out.task
        return out

    vclient.sample_task = _wrapped_sample  # type: ignore[method-assign]

    weak_2pass = json.dumps(
        {
            "toolchain": "x86_64_clang18_obfpass",
            "pipeline_stage": "optimizer_last",
            "seed": 1901,
            "passes": [
                {"name": "mba_sub", "params": {"prob": 0.4, "depth": 1}},
                {"name": "const_enc", "params": {"prob": 0.5, "steps": 1}},
            ],
        }
    )
    hardened_8pass = json.dumps(
        {
            "toolchain": "x86_64_clang18_obfpass",
            "pipeline_stage": "optimizer_last",
            "seed": 1902,
            "passes": [
                {"name": "bb_split", "region": "non_loop", "params": {"prob": 0.6}},
                {"name": "stack_alias", "params": {"prob": 0.5, "slots": 8, "decoy_reads": 2}},
                {"name": "inst_sub", "params": {"prob": 0.4, "mode": "poly_mba"}},
                {"name": "opaque_loop", "region": "non_loop", "params": {"prob": 0.3}},
                {"name": "bcf", "region": "non_loop", "params": {"prob": 0.25, "junk": 3}},
                {"name": "cff", "params": {"prob": 1.0, "min_blocks": 2, "mba_state": 1}},
                {"name": "ind_br", "params": {"prob": 1.0, "key_per_edge": 1}},
                {"name": "const_enc", "params": {"prob": 0.5, "mode": "affine", "arg_mix": 1}},
            ],
        }
    )

    blue_prompts: list[str] = []
    blue_calls = {"n": 0}

    def _blue_fn(req: InferenceRequest, _idx: int) -> str:
        text = "\n".join(m.get("content", "") for m in req.messages) + (req.prompt or "")
        blue_prompts.append(text)
        n = blue_calls["n"]
        blue_calls["n"] += 1
        if n == 0:
            # Round 1 Candidate A: intentionally invalid/anti-cheat -> filtered BEFORE Red!
            return "<obf_pipeline>{\"passes\": [{\"name\": \"nonexistent_pass\"}]}</obf_pipeline>"
        if n == 1:
            return f"<obf_pipeline>{weak_2pass}</obf_pipeline>"
        return f"<obf_pipeline>{hardened_8pass}</obf_pipeline>"

    red_attacks = {"n": 0}

    def _red_fn(req: InferenceRequest, _idx: int) -> str:
        n_tool = sum(1 for m in req.messages if "<tool_response" in m.get("content", ""))
        if n_tool == 0:
            red_attacks["n"] += 1
            return '<tool_call>{"name": "inspect_binary", "arguments": {"mode": "disasm", "max_lines": 40}}</tool_call>'
        # Crack Round 1 weak 2-pass; defeated by Round 2 hardened 8-pass.
        gt_c = live_gt_by_task.get(req.task_id) or live_gt_by_task["__latest__"]
        cur_task = live_tasks.get(req.task_id) or live_tasks["__latest__"]
        if red_attacks["n"] == 1:
            return f'<tool_call>{json.dumps({"name": "submit_final_c", "arguments": {"c_code": gt_c}})}</tool_call>'
        broken = (
            f"{cur_task.abi_header}\n"
            "mz_ulong target_fn(mz_ulong adler, const unsigned char *ptr, size_t buf_len) {\n"
            "    (void)adler; (void)ptr; (void)buf_len; return 0xdeadbeefUL;\n"
            "}\n"
        )
        return f'<tool_call>{json.dumps({"name": "submit_final_c", "arguments": {"c_code": broken}})}</tool_call>'

    engine = ToolchainEngine(
        verifier=vclient,
        blue_backend=MockInferenceBackend(strategy="agentic", response_fn=_blue_fn),
        red_backend=MockInferenceBackend(strategy="agentic", response_fn=_red_fn),
    )
    res = engine.obfuscate(
        ObfuscateRequest(
            task_id="miniz_adler32",
            mode="boost",
            boost_rounds=2,
            candidates_per_round=2,
            output_dir=str(tmp_path / "boost_out"),
        )
    )
    assert isinstance(res, ObfuscateResult)
    assert res.rounds_executed >= 2
    assert res.best_round >= 2
    assert res.red_defeated is True
    assert len(blue_prompts) >= 3
    assert any(
        tok in blue_prompts[-1].lower()
        for tok in ("<boost_critique>", "red_full_pass", "weakness", "cracked")
    ), "Round 2 Blue prompt lacked heuristic Red critique feedback"
    assert len(res.boost_trace) >= 2
    for entry in res.boost_trace:
        tel = BoostRoundTelemetry.model_validate(entry)
        assert tel.size_ratio > 0.0 and tel.runtime_ratio > 0.0

    # Independent 8-thread TSan check on selected pipeline.
    cur_task = live_tasks.get(task.task_id) or live_tasks["__latest__"]
    tsan = compile_and_run_tsan(
        cur_task.ground_truth_c_code,
        cur_task.abi_header,
        cur_task.driver_c_code,
        pass_pipeline=res.selected_pipeline,
        num_threads=8,
        calls_per_thread=200,
    )
    assert tsan["ok"] is True and tsan["has_obf_sink"] is False and tsan["data_race_detected"] is False


def test_t3_20_toolchain_deobfuscate_x_best_draft_tracker_x_grace_window(
    e2e_verifier_client: TestClient,
    tmp_path: Path,
    e2e_tmp_leak_guard: Path,
) -> None:
    """T3.20: C8 ToolchainEngine.deobfuscate x BestDraftTracker x +30s grace auto-submit."""
    _ = e2e_tmp_leak_guard
    tc_mod = require_module("obf_re_rl.toolchain")
    ToolchainEngine = require_attr(tc_mod, "ToolchainEngine")
    RERequest = require_attr(tc_mod, "RERequest")
    REResult = require_attr(tc_mod, "REResult")

    vclient = VerifierClient(client=e2e_verifier_client)
    task = vclient.sample_task(
        SampleTaskRequest(
            task_id="cjson_parse_hex4",
            fuzz_count=16,
            perturbation=PerturbationSpec(enabled=False, profile="none"),
        )
    ).task
    pipe = PassPipelineSpec(
        toolchain="x86_64_clang18_obfpass",
        pipeline_stage="optimizer_last",
        seed=2001,
        passes=[
            ObfPassStep(name="mba_sub", params={"prob": 0.4, "depth": 1}),
            ObfPassStep(name="bcf", params={"prob": 0.3, "junk": 3}),
            ObfPassStep(name="cff", params={"prob": 1.0, "min_blocks": 2}),
        ],
    )
    red_be = MockInferenceBackend(
        strategy="agentic_draft_timeout",
        reference_solutions={task.task_id: task.ground_truth_c_code},
        per_turn_delay_sec=0.45,
    )
    orig_sample = vclient.sample_task

    def _wrapped_sample(req: SampleTaskRequest | None = None) -> Any:
        out = orig_sample(req)
        red_be.reference_solutions[out.task.task_id] = out.task.ground_truth_c_code
        return out

    vclient.sample_task = _wrapped_sample  # type: ignore[method-assign]
    engine = ToolchainEngine(verifier=vclient, red_backend=red_be)
    res = engine.deobfuscate(
        RERequest(
            task_id=task.task_id,
            pass_pipeline=pipe,
            time_budget_sec=2.0,
            submit_grace_sec=30.0,
            output_dir=str(tmp_path / "re_out"),
        )
    )
    assert isinstance(res, REResult)
    assert res.full_pass is True
    assert res.compile_ok is True
    assert res.tests_total >= 10 and res.tests_passed == res.tests_total
    assert res.compression_ratio >= 1.10
    assert res.wall_sec > 0.0 and res.turns >= 1
    assert red_tools.get_red_sandbox().active_session_count() == 0


def test_t3_21_toolchain_hybrid_x_cfg_profile_x_anticheat_sla_pareto_selector(
    e2e_verifier_client: TestClient,
    tmp_path: Path,
    e2e_tmp_leak_guard: Path,
) -> None:
    """T3.21: C8 Hybrid mode x <cfg_profile> conditioning x anti-cheat & SLA lexicographic Pareto selector."""
    _ = e2e_tmp_leak_guard
    tc_mod = require_module("obf_re_rl.toolchain")
    ToolchainEngine = require_attr(tc_mod, "ToolchainEngine")
    ObfuscateRequest = require_attr(tc_mod, "ObfuscateRequest")
    ObfuscateResult = require_attr(tc_mod, "ObfuscateResult")

    vclient = VerifierClient(client=e2e_verifier_client)
    task = vclient.sample_task(
        SampleTaskRequest(
            task_id="miniz_adler32",
            fuzz_count=16,
            perturbation=PerturbationSpec(enabled=False, profile="none"),
        )
    ).task
    live_gt_by_task: dict[str, str] = {
        task.task_id: task.ground_truth_c_code,
        "__latest__": task.ground_truth_c_code,
    }
    orig_sample = vclient.sample_task

    def _wrapped_sample(req: SampleTaskRequest | None = None) -> Any:
        out = orig_sample(req)
        live_gt_by_task[out.task.task_id] = out.task.ground_truth_c_code
        live_gt_by_task["__latest__"] = out.task.ground_truth_c_code
        return out

    vclient.sample_task = _wrapped_sample  # type: ignore[method-assign]

    # Candidate A gets a DISTINCT 4-pass pipeline (seed=2100) so selecting anti-cheat Candidate A
    # over clean Candidate B (3-pass, seed=2101) is strictly killed!
    tainted_pipe = json.dumps(
        {
            "toolchain": "x86_64_clang18_obfpass",
            "pipeline_stage": "optimizer_last",
            "seed": 2100,
            "passes": [
                {"name": "bb_split", "region": "non_loop", "params": {"prob": 0.6}},
                {"name": "bcf", "region": "non_loop", "params": {"prob": 0.3, "junk": 3}},
                {"name": "const_enc", "params": {"prob": 0.5, "mode": "affine"}},
                {"name": "mba_sub", "params": {"prob": 0.4, "depth": 1}},
            ],
        }
    )
    clean_loop_aware = json.dumps(
        {
            "toolchain": "x86_64_clang18_obfpass",
            "pipeline_stage": "optimizer_last",
            "seed": 2101,
            "passes": [
                {"name": "bb_split", "region": "non_loop", "params": {"prob": 0.6}},
                {"name": "bcf", "region": "non_loop", "params": {"prob": 0.3, "junk": 3}},
                {"name": "const_enc", "params": {"prob": 0.5, "mode": "affine"}},
            ],
        }
    )
    bloated_pipe = json.dumps(
        {
            "toolchain": "x86_64_clang18_obfpass",
            "pipeline_stage": "optimizer_last",
            "seed": 2102,
            "max_text_ratio": 1.3,
            "passes": [
                {"name": "bb_split", "params": {"prob": 1.0}},
                {"name": "bcf", "params": {"prob": 1.0, "junk": 20}},
                {"name": "cff", "params": {"prob": 1.0}},
                {"name": "ind_br", "params": {"prob": 1.0}},
                {"name": "mba_sub", "params": {"prob": 1.0, "depth": 3}},
            ],
        }
    )

    prompts_seen: list[str] = []
    call_idx = {"n": 0}

    def _blue_fn(req: InferenceRequest, _idx: int) -> str:
        prompts_seen.append("\n".join(m.get("content", "") for m in req.messages) + (req.prompt or ""))
        n = call_idx["n"]
        call_idx["n"] += 1
        if n == 0:
            # Candidate A: anti-cheat tainted hybrid C with distinct 4-pass seed=2100.
            gt_c = live_gt_by_task.get(req.task_id) or live_gt_by_task["__latest__"]
            tainted_c = gt_c.replace("{", '{\n    __asm__ volatile("nop");\n', 1)
            return f"```c\n{tainted_c}\n```\n<obf_pipeline>{tainted_pipe}</obf_pipeline>"
        if n == 1:
            # Candidate B: clean hybrid loop-aware 3-pass pipeline (seed=2101) passing SLA + TSan.
            return f"<obf_pipeline>{clean_loop_aware}</obf_pipeline>"
        # Candidate C: SLA-bloated pipeline (seed=2102).
        return f"<obf_pipeline>{bloated_pipe}</obf_pipeline>"

    engine = ToolchainEngine(
        verifier=vclient,
        blue_backend=MockInferenceBackend(strategy="agentic", response_fn=_blue_fn),
        red_backend=MockInferenceBackend(strategy="syntax_error"),
    )
    res = engine.obfuscate(
        ObfuscateRequest(
            task_id="miniz_adler32",
            mode="hybrid",
            allow_hybrid_c_ir=True,
            boost_rounds=1,
            candidates_per_round=3,
            max_size_ratio=8.0,
            max_runtime_ratio=10.0,
            output_dir=str(tmp_path / "hybrid_out"),
        )
    )
    assert isinstance(res, ObfuscateResult)
    assert prompts_seen and "<cfg_profile>" in prompts_seen[0]
    assert "loop_count" in prompts_seen[0] and "orig_text_bytes" in prompts_seen[0]
    assert res.selected_pipeline is not None
    assert res.selected_pipeline.seed == 2101, (
        f"Anti-cheat Candidate A (seed=2100) was NOT rejected; selected seed={res.selected_pipeline.seed}"
    )
    assert len(res.selected_pipeline.passes) == 3
    emitted_c = str(getattr(res, "obfuscated_c_code", None) or getattr(res, "hybrid_c_code", None) or "")
    assert "__asm__" not in emitted_c
    assert res.boost_trace


def test_t3_22_verifier_client_uds_x_openai_compat_loopback_x_async_re_runner(
    e2e_tmp_leak_guard: Path,
) -> None:
    """T3.22: Live host UDS uvicorn verifier x loopback OpenAICompatBackend x AsyncREAgentRunner."""
    _ = e2e_tmp_leak_guard

    with _host_uds_verifier_context() as uds_sock:
        vclient = VerifierClient(uds_path=uds_sock, timeout_sec=30.0)
        try:
            task = vclient.sample_task(
                SampleTaskRequest(
                    task_id="cjson_parse_hex4",
                    fuzz_count=8,
                    perturbation=PerturbationSpec(enabled=False, profile="none"),
                )
            ).task
            pipe = PassPipelineSpec(
                toolchain="x86_64_clang18_obfpass",
                pipeline_stage="optimizer_last",
                seed=22,
                passes=[
                    ObfPassStep(name="mba_sub", params={"prob": 0.4, "depth": 1}),
                    ObfPassStep(name="const_enc", params={"prob": 0.5, "steps": 1}),
                ],
            )
            blue_sub = ObfuscationSubmission(
                task_id=task.task_id,
                toolchain="x86_64_clang18_obfpass",
                pass_pipeline=pipe,
            )
            blue_ver = vclient.verify_obfuscation(
                VerifyObfuscationRequest(task=task, submission=blue_sub, enable_sanitizers=False)
            ).verification
            assert blue_ver.passed is True

            async def _run_scenario() -> tuple[list[dict[str, Any]], bool, bool, float | None]:
                stall_disconnected = asyncio.Event()
                stall_disconnect_elapsed: list[float] = []
                disconnected_before_sibling_done = [False]
                server_errors: list[str] = []
                healthy_turns = {"n": 0}

                async def _handle_conn(
                    reader: asyncio.StreamReader,
                    writer: asyncio.StreamWriter,
                ) -> None:
                    try:
                        header_bytes = await reader.readuntil(b"\r\n\r\n")
                        head_str = header_bytes.decode("latin-1", errors="replace")
                        clen = 0
                        for ln in head_str.splitlines()[1:]:
                            if ln.lower().startswith("content-length:"):
                                clen = int(ln.split(":", 1)[1].strip())
                        body_bytes = await reader.readexactly(clen) if clen > 0 else b"{}"
                        payload = json.loads(body_bytes.decode("utf-8"))
                        model_name = str(payload.get("model", ""))

                        if model_name == "stall-model":
                            # Hold connection open without response headers; verify Fix #116 TCP EOF
                            # on cancel. Catch TimeoutError BEFORE OSError (Python 3.12 subclass!)
                            # so a leaked socket hitting the 6s server timeout NEVER passes!
                            stall_start = time.monotonic()
                            try:
                                chunk = await asyncio.wait_for(reader.read(1), timeout=6.0)
                                if chunk == b"":
                                    stall_disconnect_elapsed.append(time.monotonic() - stall_start)
                                    stall_disconnected.set()
                            except TimeoutError:
                                pass
                            except (ConnectionResetError, BrokenPipeError, OSError):
                                stall_disconnect_elapsed.append(time.monotonic() - stall_start)
                                stall_disconnected.set()
                            return

                        if model_name == "err500-model":
                            err_body = b'{"error": "simulated backend 500"}'
                            writer.write(
                                b"HTTP/1.1 500 Internal Server Error\r\n"
                                b"Content-Type: application/json\r\n"
                                + f"Content-Length: {len(err_body)}\r\nConnection: close\r\n\r\n".encode("ascii")
                                + err_body
                            )
                            await writer.drain()
                            return

                        t_idx = healthy_turns["n"]
                        healthy_turns["n"] += 1
                        if t_idx == 0:
                            content = '<tool_call>{"name": "inspect_binary", "arguments": {"mode": "disasm", "max_lines": 30}}</tool_call>'
                        elif t_idx == 1:
                            content = f'<tool_call>{json.dumps({"name": "compile_and_check_c", "arguments": {"c_code": task.ground_truth_c_code}})}</tool_call>'
                        else:
                            # Wait briefly while healthy sibling is STILL active (before dispatcher
                            # aclose() can tear down leaked sockets!) to prove Fix #116 aborted
                            # stall-model's socket immediately on its 0.8s timeout.
                            if not stall_disconnected.is_set():
                                with contextlib.suppress(TimeoutError):
                                    await asyncio.wait_for(stall_disconnected.wait(), timeout=2.0)
                            disconnected_before_sibling_done[0] = stall_disconnected.is_set()
                            content = f'<tool_call>{json.dumps({"name": "submit_final_c", "arguments": {"c_code": task.ground_truth_c_code}})}</tool_call>'

                        resp_body = json.dumps(
                            {
                                "choices": [{"message": {"content": content}, "finish_reason": "stop"}],
                                "usage": {"prompt_tokens": 12, "completion_tokens": 8},
                            }
                        ).encode("utf-8")
                        writer.write(
                            b"HTTP/1.1 200 OK\r\n"
                            b"Content-Type: application/json\r\n"
                            + f"Content-Length: {len(resp_body)}\r\nConnection: close\r\n\r\n".encode("ascii")
                            + resp_body
                        )
                        await writer.drain()
                    except Exception as exc:
                        server_errors.append(f"{type(exc).__name__}: {exc}")
                    finally:
                        writer.close()
                        with contextlib.suppress(Exception):
                            await writer.wait_closed()

                server = await asyncio.start_server(_handle_conn, "127.0.0.1", 0)
                port = server.sockets[0].getsockname()[1]
                base_url = f"http://127.0.0.1:{port}/v1"

                oa_backend = OpenAICompatBackend(base_url=base_url, max_retries=0, timeout_sec=10.0)
                cfg = load_config(
                    CONFIGS_DIR / "default_g4.yaml",
                    overrides={
                        "backend": "openai_compat",
                        "verifier.enable_sanitizers": False,
                        "agentic.max_concurrent_episodes": 3,
                        "agentic.grace_period_finalize_sec": 0.0,
                        "agentic.submit_grace_sec": 30.0,
                    },
                )
                runner = AsyncREAgentRunner(cfg, verifier=vclient, red_backend=oa_backend, max_concurrent_episodes=3)
                specs = [
                    AgentEpisodeSpec(
                        task=task,
                        red_model=ModelSpec(model_id="healthy-model", prompt_strategy="qwen3"),
                        episode_id="t3-22-healthy",
                        blue_submission=blue_sub,
                        blue_verification=blue_ver,
                        pass_pipeline=pipe,
                        time_budget_sec=20.0,
                    ),
                    AgentEpisodeSpec(
                        task=task,
                        red_model=ModelSpec(model_id="stall-model", prompt_strategy="qwen3"),
                        episode_id="t3-22-stall",
                        blue_submission=blue_sub,
                        blue_verification=blue_ver,
                        pass_pipeline=pipe,
                        time_budget_sec=0.8,
                    ),
                    AgentEpisodeSpec(
                        task=task,
                        red_model=ModelSpec(model_id="err500-model", prompt_strategy="qwen3"),
                        episode_id="t3-22-err500",
                        blue_submission=blue_sub,
                        blue_verification=blue_ver,
                        pass_pipeline=pipe,
                        time_budget_sec=10.0,
                    ),
                ]
                try:
                    results = await runner.run_episodes_async(specs)
                    await asyncio.sleep(0.15)
                    elapsed = stall_disconnect_elapsed[0] if stall_disconnect_elapsed else None
                    assert not server_errors, f"Unexpected loopback server errors: {server_errors}"
                    return (
                        results,
                        stall_disconnected.is_set(),
                        disconnected_before_sibling_done[0],
                        elapsed,
                    )
                finally:
                    await oa_backend.aclose()
                    oa_backend.close()
                    server.close()
                    await server.wait_closed()

            results, disconnected, disconnected_early, disconnect_elapsed = asyncio.run(_run_scenario())
            by_id = {r["episode_id"]: r for r in results}

            # Episode 1 (Healthy): full pass over real UDS + loopback OpenAICompatBackend.
            ep_ok = by_id["t3-22-healthy"]
            assert ep_ok["red_verification"].passed is True, ep_ok["red_verification"].failure_detail
            assert ep_ok["red_reward"].sla_passed is True

            # Episode 2 (Stalled decode): Fix #116 cleanly aborts TCP socket promptly (<3.5s)
            # AND strictly BEFORE sibling healthy-model completes (not deferred until aclose()).
            ep_stall = by_id["t3-22-stall"]
            assert ep_stall["timed_out"] is True
            assert disconnected is True, "Fix #116 violation: stalled TCP socket was not aborted on timeout"
            assert disconnected_early is True, (
                "Fix #116 violation: stalled TCP socket leaked open until sibling completion / aclose()"
            )
            assert disconnect_elapsed is not None and disconnect_elapsed < 3.5, (
                f"Fix #116 violation: stalled TCP socket closed too late ({disconnect_elapsed}s >= 3.5s)"
            )

            # Episode 3 (HTTP 500): isolated to internal_error / -1.0 without crashing siblings.
            ep_500 = by_id["t3-22-err500"]
            assert ep_500["red_verification"].failure_category == "internal_error"
            assert ep_500["red_reward"].total_reward == pytest.approx(-1.0, abs=1e-6)
            assert red_tools.get_red_sandbox().active_session_count() == 0
        finally:
            vclient.close()


def test_t3_23_blue_pipeline_parsing_x_10_prompt_strategies_x_antileak_x_coupled_verifier(
    e2e_verifier_client: TestClient,
    e2e_tmp_leak_guard: Path,
) -> None:
    """T3.23: All 10 PROMPT_STRATEGY_REGISTRY strategies x parse_pass_pipeline x Red anti-leak x coupled scoring."""
    _ = e2e_tmp_leak_guard
    expected_strategies = {
        "default",
        "spark",
        "qwen3",
        "qwen3_coder",
        "deepseek_r1",
        "gemma",
        "gemma4",
        "gpt_oss",
        "phi4",
        "llm4decompile",
    }
    assert expected_strategies <= set(PROMPT_STRATEGY_REGISTRY.list_names())

    vclient = VerifierClient(client=e2e_verifier_client)
    base_task = vclient.sample_task(
        SampleTaskRequest(
            task_id="cjson_parse_hex4",
            fuzz_count=16,
            perturbation=PerturbationSpec(enabled=True, seed=23, profile="medium"),
        )
    ).task
    canary = "CANARY_SECRET_GROUND_TRUTH_994411"
    leaked_body_snippet = base_task.ground_truth_c_code.strip().splitlines()[-2].strip()
    task_with_canary = base_task.model_copy(
        update={
            "original_c_code": f"/* {canary} */\n{base_task.original_c_code}",
            "perturbed_c_code": f"/* {canary} */\n{base_task.perturbed_c_code}",
        }
    )

    # Start a real Red session to test build_agentic_red_messages anti-leakage (cleaned in finally).
    seed_pipe = PassPipelineSpec(
        toolchain="x86_64_clang18_obfpass",
        pipeline_stage="optimizer_last",
        seed=230,
        passes=[ObfPassStep(name="mba_sub", params={"prob": 0.4, "depth": 1})],
    )
    sess = vclient.start_red_session(
        StartRedSessionRequest(
            task=base_task,
            pass_pipeline=seed_pipe,
            episode_id="t3-23-sess",
            model_id="mock/red",
        )
    )
    try:
        eight_pass_obj = {
            "toolchain": "x86_64_clang18_obfpass",
            "pipeline_stage": "optimizer_last",
            "seed": 231,
            "max_text_ratio": 8.0,
            "passes": [
                {"name": "bb_split", "region": "non_loop", "params": {"prob": 0.5}},
                {"name": "inst_sub", "params": {"prob": 0.4, "mode": "poly_mba"}},
                {"name": "stack_alias", "params": {"prob": 0.5, "slots": 8, "decoy_reads": 1}},
                {"name": "opaque_loop", "region": "non_loop", "params": {"prob": 0.3}},
                {"name": "bcf", "region": "non_loop", "params": {"prob": 0.25, "junk": 3}},
                {"name": "cff", "params": {"prob": 1.0, "min_blocks": 2}},
                {"name": "ind_br", "params": {"prob": 1.0}},
                {"name": "const_enc", "params": {"prob": 0.5, "mode": "affine"}},
            ],
        }
        payload_json = json.dumps(eight_pass_obj)
        wrappers = {
            "qwen3": f"<think>plan 8 passes</think>\n<obf_pipeline>\n{payload_json}\n</obf_pipeline>",
            "gemma4": f"<|channel>thought\nplan<channel|>\n<obf_pipeline>{payload_json}</obf_pipeline>",
            "gpt_oss": f"<|channel|>analysis<|message|>plan<|end|><|channel|>final<|message|><obf_pipeline>{payload_json}</obf_pipeline>",
        }

        parsed_spec: PassPipelineSpec | None = None
        no_sys_strategies = {"deepseek_r1", "gemma", "gemma4"}
        for sname in sorted(expected_strategies):
            mspec = ModelSpec(model_id=f"test/{sname}", prompt_strategy=sname)
            strat = get_prompt_strategy(mspec)

            blue_msgs = strat.build_blue_pass_pipeline_messages(task_with_canary, mspec)
            roles = [m["role"] for m in blue_msgs]
            if sname in no_sys_strategies:
                assert strat.supports_system_role is False
                assert "system" not in roles
            else:
                assert strat.supports_system_role is True
                assert roles[0] == "system"

            raw_resp = wrappers.get(sname, f"<obf_pipeline>\n{payload_json}\n</obf_pipeline>")
            spec = parse_pass_pipeline(raw_resp)
            assert spec is not None and len(spec.passes) == 8
            parsed_spec = spec

            # Anti-leakage: Red static & agentic messages MUST contain ZERO ground-truth C / canary!
            red_static = "\n".join(
                m["content"] for m in strat.build_red_messages(task_with_canary, "0000: ret", mspec)
            )
            red_agentic = "\n".join(
                m["content"] for m in strat.build_agentic_red_messages(task_with_canary, sess, mspec)
            )
            for rendered in (red_static, red_agentic):
                assert canary not in rendered, f"Ground-truth canary leaked in strategy={sname}"
                if len(leaked_body_snippet) >= 12:
                    assert leaked_body_snippet not in rendered, f"Ground-truth C leaked in strategy={sname}"
    finally:
        vclient.submit_red_session(
            SubmitRedSessionRequest(
                session_id=sess.session_id,
                recovered_c_code=base_task.ground_truth_c_code,
                episode_id="t3-23-sess",
                model_id="mock/red",
            )
        )

    assert parsed_spec is not None
    # Execute the parsed 8-pass pipeline through live Verifier + score_episode.
    obf_resp = vclient.verify_obfuscation(
        VerifyObfuscationRequest(
            task=base_task,
            submission=ObfuscationSubmission(
                task_id=base_task.task_id,
                toolchain="x86_64_clang18_obfpass",
                pass_pipeline=parsed_spec,
            ),
            enable_sanitizers=True,
            plugin_params={"enable_tsan": True, "tsan_threads": 4, "tsan_reps": 2},
        )
    )
    assert obf_resp.verification.passed is True, obf_resp.verification.failure_detail
    assert obf_resp.verification.metadata.get("tsan_passed") is True

    deobf_resp = vclient.verify_deobfuscation(
        VerifyDeobfuscationRequest(
            task=base_task,
            submission=DeobfuscationSubmission(
                task_id=base_task.task_id,
                c_code=base_task.ground_truth_c_code,
                obfuscated_metrics=obf_resp.verification.candidate_metrics,
                tool_steps=2,
                tool_cost=0.5,
                elapsed_sec=30.0,
                time_budget_sec=240.0,
            ),
            blue_verification=obf_resp.verification,
            enable_sanitizers=True,
        )
    )
    assert deobf_resp.verification.passed is True
    scored = vclient.score_episode(
        ScoreEpisodeRequest(
            task_id=base_task.task_id,
            blue_verification=obf_resp.verification,
            red_verification=deobf_resp.verification,
        )
    )
    exp_red, exp_blue, _ = _expected_agentic_red_and_coupled_blue(
        obf_resp.verification, deobf_resp.verification
    )
    assert scored.red_reward is not None
    assert scored.red_reward.total_reward == pytest.approx(exp_red, abs=1e-6)
    assert scored.blue_reward.total_reward == pytest.approx(exp_blue, abs=1e-6)
    assert red_tools.get_red_sandbox().active_session_count() == 0


def test_t3_24_red_tool_sandbox_z3_capstone_workspace_x_compact_context_x_submit(
    e2e_verifier_client: TestClient,
    e2e_tmp_leak_guard: Path,
) -> None:
    """T3.24: Live RedReToolSandbox (Z3+Capstone+notes.md+draft.c) x compact_context x submit_final_c."""
    _ = e2e_tmp_leak_guard
    vclient = VerifierClient(client=e2e_verifier_client)
    task = vclient.sample_task(
        SampleTaskRequest(
            task_id="cjson_parse_hex4",
            fuzz_count=16,
            perturbation=PerturbationSpec(enabled=False, profile="none"),
        )
    ).task
    pipe4 = PassPipelineSpec(
        toolchain="x86_64_clang18_obfpass",
        pipeline_stage="optimizer_last",
        seed=240,
        passes=[
            ObfPassStep(name="mba_sub", params={"prob": 0.4, "depth": 1}),
            ObfPassStep(name="const_enc", params={"prob": 0.5, "steps": 1}),
            ObfPassStep(name="bcf", params={"prob": 0.25, "junk": 3}),
            ObfPassStep(name="cff", params={"prob": 1.0, "min_blocks": 2}),
        ],
    )
    blue_sub = ObfuscationSubmission(
        task_id=task.task_id,
        toolchain="x86_64_clang18_obfpass",
        pass_pipeline=pipe4,
    )
    blue_ver = vclient.verify_obfuscation(
        VerifyObfuscationRequest(task=task, submission=blue_sub, enable_sanitizers=True)
    ).verification
    assert blue_ver.passed is True

    py_script = (
        "import capstone, z3\n"
        "cs = capstone.Cs(capstone.CS_ARCH_X86, capstone.CS_MODE_64)\n"
        "insns = list(cs.disasm(LIBOBF_BYTES[:32], 0x1000))\n"
        "x = z3.BitVec('x', 32)\n"
        "y = z3.BitVec('y', 32)\n"
        "s = z3.Solver()\n"
        "s.add(((x ^ y) + 2 * (x & y)) != (x + y))\n"
        "assert s.check() == z3.unsat\n"
        "with open('notes.md', 'w') as f:\n"
        "    f.write('Z3_KEY_0xCAFEBABE_VERIFIED\\n')\n"
        f"with open('draft.c', 'w') as f:\n"
        f"    f.write({task.ground_truth_c_code!r})\n"
        "print('disasm_count=', len(insns), 'z3_ok=True')\n"
    )

    turn_idx = {"n": 0}
    captured_requests: list[InferenceRequest] = []
    post_compact_notes_obs: list[str] = []

    def _scripted_7turn(req: InferenceRequest, _sample_idx: int) -> str:
        captured_requests.append(req)
        n = turn_idx["n"]
        turn_idx["n"] += 1
        if n == 6 and req.messages:
            post_compact_notes_obs.append(req.messages[-1].get("content", ""))
        if n == 0:
            return f'<tool_call>{json.dumps({"name": "run_python_analysis", "arguments": {"script": py_script}})}</tool_call>'
        if n == 1:
            return '<tool_call>{"name": "inspect_binary", "arguments": {"mode": "notes"}}</tool_call>'
        if n == 2:
            return '<tool_call>{"name": "inspect_binary", "arguments": {"mode": "draft"}}</tool_call>'
        if n == 3:
            # Omit c_code so compile_and_check_c falls back to workspace draft.c!
            return '<tool_call>{"name": "compile_and_check_c", "arguments": {}}</tool_call>'
        if n == 4:
            return (
                "<tool_call>"
                + json.dumps(
                    {
                        "name": COMPACT_CONTEXT_TOOL_NAME,
                        "arguments": {
                            "working_memory_summary": "Z3_KEY_0xCAFEBABE_VERIFIED and draft.c verified 10/10.",
                            "confirmed_facts": ["Z3_KEY_0xCAFEBABE_VERIFIED", "10/10 local vectors pass"],
                            "next_hypothesis": "re-read notes.md and submit_final_c",
                        },
                    }
                )
                + "</tool_call>"
            )
        if n == 5:
            return '<tool_call>{"name": "inspect_binary", "arguments": {"mode": "notes"}}</tool_call>'
        return f'<tool_call>{json.dumps({"name": "submit_final_c", "arguments": {"c_code": task.ground_truth_c_code}})}</tool_call>'

    cfg = load_config(
        CONFIGS_DIR / "default_g4.yaml",
        overrides={
            "backend": "mock",
            "verifier.enable_sanitizers": True,
            "agentic.max_steps": 12,
        },
    )
    runner = AsyncREAgentRunner(
        cfg,
        verifier=vclient,
        red_backend=MockInferenceBackend(strategy="agentic", response_fn=_scripted_7turn),
        max_concurrent_episodes=1,
    )
    spec = AgentEpisodeSpec(
        task=task,
        red_model=ModelSpec(model_id="mock/red-t3-24", prompt_strategy="qwen3"),
        episode_id="t3-24-workstation",
        blue_submission=blue_sub,
        blue_verification=blue_ver,
        pass_pipeline=pipe4,
        time_budget_sec=60.0,
    )
    ep = asyncio.run(runner.run_episodes_async([spec]))[0]

    assert ep["compaction_count"] == 1
    assert len(ep["trajectory_segments"]) >= 2
    assert len(captured_requests) == 7

    # Turn 6 prompt (index 5, right after compact_context) must carry <compacted_working_memory>
    # with our Z3 key, draft.c, and workspace_files!
    turn6_joined = "\n".join(m.get("content", "") for m in captured_requests[5].messages)
    assert "<compacted_working_memory>" in turn6_joined
    assert "Z3_KEY_0xCAFEBABE_VERIFIED" in turn6_joined
    assert "draft.c" in turn6_joined
    assert "notes.md" in turn6_joined

    # Post-compaction inspect_binary(mode="notes") confirms filesystem persistence across compaction.
    assert post_compact_notes_obs and "Z3_KEY_0xCAFEBABE_VERIFIED" in post_compact_notes_obs[0]

    # compile_and_check_c({}) disk fallback succeeded with 10/10 match.
    cc_calls = [t for t in ep["tool_trace"] if t["tool_name"] == "compile_and_check_c"]
    assert cc_calls and cc_calls[0]["ok"] is True
    assert "10/10 match" in ep["best_draft_status"]

    assert ep["red_verification"].passed is True, ep["red_verification"].failure_detail
    assert ep["red_reward"].sla_passed is True
    assert red_tools.get_red_sandbox().active_session_count() == 0
