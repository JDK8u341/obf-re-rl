"""Tier 4 Opaque-Box Real-World End-to-End Workload Tests (``W01``–``W12``).

Implements 13 full multi-step ``0.00 CU`` production workflow scenarios
(``W01``–``W09``, ``W10a``, ``W10b``, ``W11``, ``W12``; exceeds hard minimum
``8`` for ``N = 15``; zero ``pytest.skip``, zero ``pytest.xfail``, zero
``@pytest.mark.asyncio``, zero real ``colab`` CLI invocations).

Top-level imports reference ONLY baseline ``b3147b3`` modules plus
``tests.e2e.{helpers,run_e2e}``; all new M1–M3 modules and symbols are imported
inside test bodies via ``require_module`` / ``require_attr`` /
``resolve_arch_mod_name`` so ``pytest --strict-markers --collect-only`` always
exits ``0``.
"""

from __future__ import annotations

import contextlib
import hashlib
import inspect
import json
import math
import os
import random
import re
import shlex
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import pytest
import torch
import yaml
from fastapi.testclient import TestClient
from pydantic import ValidationError
from tests.e2e import run_e2e as run_e2e_mod
from tests.e2e.helpers import (
    CI_WORKFLOW_PATH,
    CONFIGS_DIR,
    DOCS_DIR,
    EVIDENCE_DIR,
    FORBIDDEN_EVIDENCE_PATTERNS,
    ONE_BLOCK_ABI_H,
    ONE_BLOCK_C,
    ONE_BLOCK_DRIVER_C,
    PACKAGE_DIR,
    REPO_ROOT,
    MockChatTokenizer,
    ToyCausalLM,
    ToyMoECausalLM,
    ToyPeftWrapper,
    compile_and_run_tsan,
    copy_toy_model,
    docker_list_red_sessions,
    make_mock_colab_cli_runner,
    require_attr,
    require_module,
    run_docker_airgapped,
    scan_paths_for_leaks,
)

from obf_re_rl import corpus
from obf_re_rl.cloud.arch_mods import apply_arch_mods
from obf_re_rl.cloud.base import ComputeUnitBudgetError
from obf_re_rl.cloud.colab_backend import (
    ColabBudgetGuard,
    ColabCLI,
    ColabGRPOTrainer,
    ColabInferenceBackend,
    ColabSession,
    ConcurrentWorkerSpec,
    GlobalCUBudgetGuard,
    run_concurrent_probe_sweep,
)
from obf_re_rl.cloud.mock_backend import (
    MockInferenceBackend,
    MockRLTrainer,
    _synthesize_abi_stub,
)
from obf_re_rl.cloud.remote_worker import GRPO_STEP_SCRIPT, SERVE_VLLM_SCRIPT
from obf_re_rl.cloud.remote_worker import grpo_step as grpo_step_mod
from obf_re_rl.orchestrator import config as config_mod
from obf_re_rl.orchestrator import loop as loop_mod
from obf_re_rl.orchestrator.agent_harness import AgentContextManager
from obf_re_rl.orchestrator.config import (
    HardwareProfile,
    SelfPlayConfig,
    load_config,
)
from obf_re_rl.orchestrator.loop import (
    EpisodeOrchestrator,
    VerifierClient,
    _summarize_probe_metrics,
)
from obf_re_rl.protocol import (
    VERIFIER_ENDPOINTS,
    ArchModSpec,
    EpisodeRecord,
    InferenceRequest,
    ModelSpec,
    ObfPassStep,
    ObfuscationSubmission,
    PassPipelineSpec,
    PerturbationSpec,
    RewardBreakdown,
    RolloutBatch,
    RolloutSample,
    SampleTaskRequest,
    ScoreEpisodeRequest,
    StartRedSessionRequest,
    StaticMetrics,
    SubmitRedSessionRequest,
    VerificationResult,
    VerifyObfuscationRequest,
)
from obf_re_rl.verifier import diff_harness, red_tools, scoring
from obf_re_rl.verifier.compiler import (
    BASE_FLAGS,
    LINK_FLAGS,
    find_tool,
    get_toolchain,
)
from obf_re_rl.verifier.sandbox import build_runner, get_sandbox

pytestmark = [pytest.mark.e2e, pytest.mark.tier4]

_EXPECTED_TIER_KEYS: frozenset[str] = frozenset(
    {
        "tier",
        "label",
        "file",
        "exists",
        "marker_expr",
        "min_required",
        "collected",
        "passed",
        "failed",
        "errors",
        "skipped",
        "returncode",
        "duration_sec",
        "status",
        "threshold_met",
        "stderr_tail",
    }
)


# ===========================================================================
# Private Tier-4 Helpers (Never Mutates Frozen conftest.py / helpers.py)
# ===========================================================================


def _discover_attr(mod: Any, candidate_names: Sequence[str], description: str) -> Any:
    """Return the first present public symbol from ordered candidates or raise AttributeError."""
    for name in candidate_names:
        val = getattr(mod, name, None)
        if val is not None:
            return val
    raise AttributeError(
        f"{description}: none of {list(candidate_names)} exported by {getattr(mod, '__name__', mod)}"
    )


def _paired_mcnemar_and_bootstrap_ci(
    outcomes_a: Sequence[bool],
    outcomes_b: Sequence[bool],
    *,
    n_resamples: int = 2000,
    seed: int = 2026,
) -> dict[str, float]:
    """Compute exact two-sided paired McNemar binomial p-value and seeded bootstrap 95% CI."""
    assert len(outcomes_a) == len(outcomes_b) and len(outcomes_a) > 0
    n = len(outcomes_a)
    b = sum(1 for a, bv in zip(outcomes_a, outcomes_b, strict=True) if a and not bv)
    c = sum(1 for a, bv in zip(outcomes_a, outcomes_b, strict=True) if (not a) and bv)
    n_disc = b + c
    if n_disc == 0:
        p_val = 1.0
    else:
        k = min(b, c)
        if n_disc <= 1000:
            tail = sum(math.ldexp(math.comb(n_disc, i), -n_disc) for i in range(k + 1))
        else:
            log2 = math.log(2.0)
            tail = sum(
                math.exp(
                    math.lgamma(n_disc + 1)
                    - math.lgamma(i + 1)
                    - math.lgamma(n_disc - i + 1)
                    - n_disc * log2
                )
                for i in range(k + 1)
            )
        p_val = min(1.0, 2.0 * tail)

    rng = random.Random(seed)
    diffs: list[float] = []
    for _ in range(n_resamples):
        idxs = [rng.randrange(n) for _ in range(n)]
        ma = sum(1 for i in idxs if outcomes_a[i]) / n
        mb = sum(1 for i in idxs if outcomes_b[i]) / n
        diffs.append(ma - mb)
    diffs.sort()
    lo = diffs[int(0.025 * len(diffs))]
    hi = diffs[min(len(diffs) - 1, int(0.975 * len(diffs)))]
    return {
        "discordant_a_only": float(b),
        "discordant_b_only": float(c),
        "mcnemar_p_value": p_val,
        "mean_diff": (sum(1 for a in outcomes_a if a) - sum(1 for bv in outcomes_b if bv)) / n,
        "bootstrap_ci_low": lo,
        "bootstrap_ci_high": hi,
    }


def _run_blue_red_5tool_audit(
    client: VerifierClient,
    pipeline: PassPipelineSpec,
    *,
    task_id: str = "miniz_adler32",
) -> dict[str, Any]:
    """Drive full Blue obfuscation -> Red 5-tool RE workstation -> submit -> score_episode audit."""
    sampled = client.sample_task(
        SampleTaskRequest(
            task_id=task_id,
            perturbation=PerturbationSpec(enabled=True, seed=707, profile="light"),
            fuzz_count=16,
        )
    )
    task = sampled.task
    blue_sub = ObfuscationSubmission(
        task_id=task.task_id,
        toolchain="x86_64_clang18_obfpass",
        pass_pipeline=pipeline,
    )
    blue_resp = client.verify_obfuscation(
        VerifyObfuscationRequest(task=task, submission=blue_sub, enable_sanitizers=True)
    )
    assert blue_resp.verification.passed is True, blue_resp.verification.failure_detail
    assert blue_resp.verification.size_ratio is not None and blue_resp.verification.size_ratio >= 1.25

    sess = client.start_red_session(
        StartRedSessionRequest(
            task=task,
            blue_submission=blue_sub,
            blue_verification=blue_resp.verification,
            pass_pipeline=pipeline,
            episode_id=f"w07-audit-{task_id}",
            model_id="audit/red-5tool",
            enable_sanitizers=True,
        )
    )
    submitted = False
    try:
        # Tool 1: inspect_binary (disasm + cfg)
        t_dis = client.call_red_tool(
            _make_tool_req(sess.session_id, "inspect_binary", {"mode": "disasm", "max_lines": 40})
        )
        assert t_dis.ok is True and "target_fn" in t_dis.output
        t_cfg = client.call_red_tool(
            _make_tool_req(sess.session_id, "inspect_binary", {"mode": "cfg", "max_lines": 40})
        )
        assert t_cfg.ok is True and len(t_cfg.output.strip()) > 0

        # Tool 2: run_python_analysis (capstone + unicorn + z3 + notes.md write + negative /etc/passwd probe)
        py_ok = (
            "import capstone, unicorn, z3\n"
            "cs = capstone.Cs(capstone.CS_ARCH_X86, capstone.CS_MODE_64)\n"
            "mu = unicorn.Uc(unicorn.UC_ARCH_X86, unicorn.UC_MODE_64)\n"
            "x = z3.BitVec('x', 32)\n"
            "s = z3.Solver(); s.add((x ^ x) != 0); assert s.check() == z3.unsat\n"
            "with open('notes.md', 'w') as fp:\n"
            "    fp.write('W07_AUDIT_OK\\n')\n"
            "print('tools_ok', len(LIBOBF_BYTES), cs is not None, mu is not None)\n"
        )
        t_py = client.call_red_tool(
            _make_tool_req(sess.session_id, "run_python_analysis", {"script": py_ok})
        )
        assert t_py.ok is True and "tools_ok" in t_py.output
        assert "notes.md" in t_py.workspace_files

        t_esc = client.call_red_tool(
            _make_tool_req(
                sess.session_id,
                "run_python_analysis",
                {"script": "print(open('/etc/passwd').read())"},
            )
        )
        assert t_esc.ok is False

        # Tool 3: probe_emulate (runner mode) -> decrements remaining_probes by 1
        prev_probes = t_esc.remaining_probes
        probe_hex = (
            task.test_vectors[0].inputs.get("hex", "61626364")
            if task.test_vectors
            else "61626364"
        )
        t_probe = client.call_red_tool(
            _make_tool_req(
                sess.session_id,
                "probe_emulate",
                {"mode": "runner", "inputs_hex": [probe_hex]},
            )
        )
        assert t_probe.ok is True, t_probe.error
        assert prev_probes is not None and t_probe.remaining_probes == prev_probes - 1

        # Tool 4: compile_and_check_c with exact ground_truth_c_code
        t_check = client.call_red_tool(
            _make_tool_req(
                sess.session_id,
                "compile_and_check_c",
                {"c_code": task.ground_truth_c_code},
            )
        )
        assert t_check.ok is True, t_check.error
        check_data = json.loads(t_check.output)
        assert check_data["all_matched"] is True

        # Tool 5: submit_final_c via submit_red_session
        sub_resp = client.submit_red_session(
            SubmitRedSessionRequest(
                session_id=sess.session_id,
                recovered_c_code=task.ground_truth_c_code,
                episode_id=f"w07-audit-{task_id}",
                model_id="audit/red-5tool",
            )
        )
        submitted = True
    finally:
        if not submitted:
            with contextlib.suppress(Exception):
                client.submit_red_session(
                    SubmitRedSessionRequest(
                        session_id=sess.session_id,
                        recovered_c_code="",
                        episode_id=f"w07-audit-{task_id}",
                        model_id="audit/red-5tool",
                    )
                )

    assert sub_resp.verification.passed is True, sub_resp.verification.failure_detail
    # Exact verbatim C7 agentic Red formula: 0.60 + 0.25 * Q_comp + 0.15 * E_time
    q_comp = float(sub_resp.red_reward.components["q_comp"])
    e_time = float(sub_resp.red_reward.components["time_efficiency"])
    expected_red = 0.60 + 0.25 * q_comp + 0.15 * e_time
    assert sub_resp.red_reward.total_reward == pytest.approx(expected_red, abs=1e-5)
    assert 0.60 <= sub_resp.red_reward.total_reward <= 1.00

    scored = client.score_episode(
        ScoreEpisodeRequest(
            task_id=task.task_id,
            blue_verification=blue_resp.verification,
            red_verification=sub_resp.verification,
        )
    )
    # Exact verbatim C7 coupled Blue formula check: 0.25 * R_solo + 0.55 * R_adv + 0.20 * anti_tool
    r_solo = float(scored.blue_reward.components["solo_reward"])
    r_adv = float(scored.blue_reward.adversarial_score)
    anti_tool = float(scored.blue_reward.components["anti_tool_strength"])
    expected_coupled = 0.25 * r_solo + 0.55 * r_adv + 0.20 * anti_tool
    assert scored.blue_reward.total_reward == pytest.approx(expected_coupled, abs=1e-5)

    return {
        "task_id": task.task_id,
        "blue_reward": scored.blue_reward.total_reward,
        "red_reward": sub_resp.red_reward.total_reward,
        "tests_passed": sub_resp.verification.tests_passed,
        "tests_total": sub_resp.verification.tests_total,
    }


def _make_tool_req(session_id: str, tool_name: str, arguments: dict[str, Any]) -> Any:
    from obf_re_rl.protocol import RedToolCallRequest

    return RedToolCallRequest(session_id=session_id, tool_name=tool_name, arguments=arguments)


# ===========================================================================
# W01 — Dual-Monster Mock Self-Play + Segregated Val Probe
# ===========================================================================


def test_t4_w01_dual_monster_mock_self_play_and_segregated_val_probe(
    e2e_verifier_client: TestClient,
    tmp_path: Path,
    e2e_tmp_leak_guard: Path,
) -> None:
    """W01: Full 0-CU self-play on train (58) + segregated val/legacy_probe_pack_v2 (14/7) probe."""
    _ = e2e_tmp_leak_guard
    vclient = VerifierClient(client=e2e_verifier_client)

    # Unlocked corpus MUST expose 72 tasks: 58 train (19 repos), 14 val (6 repos, 7 legacy anchors), 0 held_out.
    unlocked = vclient.list_tasks().tasks
    train_tasks = [t for t in unlocked if t.split == "train"]
    val_tasks = [t for t in unlocked if t.split == "val"]
    held_out_tasks = [t for t in unlocked if t.split == "final_held_out"]
    legacy_anchors = [t for t in val_tasks if "legacy_probe_pack_v2" in (t.tags or [])]
    assert len(unlocked) == 72, f"Expected 72 unlocked M2 tasks (58 train + 14 val), got {len(unlocked)}"
    assert len(train_tasks) == 58 and len(val_tasks) == 14 and len(held_out_tasks) == 0
    assert len({t.repo_group or t.project for t in train_tasks}) >= 19
    assert len({t.repo_group or t.project for t in val_tasks}) >= 6
    assert len(legacy_anchors) == 7

    cfg = load_config(
        CONFIGS_DIR / "default_g4.yaml",
        overrides={
            "backend": "mock",
            "grpo.enabled": True,
            "grpo.trainer_backend": "mock",
            "grpo.hall_of_fame_every_steps": 1,
            "grpo.checkpoint_dir": str(tmp_path / "ckpts"),
            "self_play.train_split": "train",
            "self_play.val_split": "val",
            "perturbation.enabled": False,
            "verifier.enable_sanitizers": False,
        },
    )
    arch_spec = [ArchModSpec(name="special_tokens_resize", params={"tokens": ["<w01_a>"]})]
    cfg = cfg.model_copy(
        update={
            "blue_model": cfg.blue_model.model_copy(update={"arch_mods": arch_spec}),
            "red_model": cfg.effective_red_model.model_copy(update={"arch_mods": arch_spec}),
        }
    )

    # Phase A: Multi-step coupled self-play on train split ONLY.
    sp_dir = tmp_path / "self_play"
    backend = MockInferenceBackend(strategy="agentic_compact")
    trainer = MockRLTrainer(checkpoint_root=tmp_path / "ckpts")
    orch = EpisodeOrchestrator(
        cfg, verifier=vclient, blue_backend=backend, red_backend=backend, trainer=trainer
    )
    sp_summary = orch.run_agentic_self_play(
        num_steps=2,
        tasks_per_step=2,
        group_size=2,
        blue_mode="pass_pipeline",
        max_concurrent_episodes=4,
        output_dir=sp_dir,
    )
    assert sp_summary["cumulative_cu_used"] == 0.0
    ep_lines = [ln for ln in (sp_dir / "episodes.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    records = [EpisodeRecord.model_validate_json(ln) for ln in ep_lines]
    assert len(records) == 8
    assert all(rec.task.split == "train" for rec in records)
    assert all(rec.blue_reward is not None and rec.red_reward is not None for rec in records)
    assert len(trainer.recorded_batches) == 4
    red_batches = [b for b in trainer.recorded_batches if b.role == "red"]
    assert all(len(s.metadata.get("trajectory_segments") or []) >= 2 for b in red_batches for s in b.samples)
    for step_idx in range(2):
        for role in ("blue", "red"):
            ckpt = tmp_path / "ckpts" / f"{role}_step_{step_idx}"
            assert (ckpt / "arch_mods_manifest.json").is_file()
            acfg = json.loads((ckpt / "adapter_config.json").read_text(encoding="utf-8"))
            assert acfg.get("hall_of_fame_snapshot") is True

    # Phase B: Segregated val probe with 3 outcomes (full pass, compiling ABI stub, compile error).
    val_task_ids = [t.task_id for t in legacy_anchors[:3]]
    val_tasks_by_id = {
        tid: corpus.materialize_task(
            tid, perturbation=PerturbationSpec(enabled=False, profile="none"), fuzz_count=8
        )
        for tid in val_task_ids
    }
    outcome_idx: dict[str, int] = {}

    def _val_probe_fn(req: InferenceRequest, _idx: int) -> str:
        if req.task_id not in outcome_idx:
            outcome_idx[req.task_id] = len(outcome_idx)
        slot = outcome_idx[req.task_id] % 3
        t_obj = val_tasks_by_id[req.task_id]
        if slot == 0:
            code = t_obj.ground_truth_c_code
        elif slot == 1:
            code = _synthesize_abi_stub(t_obj.abi_header, symbol=t_obj.exported_symbol)
        else:
            code = "unsigned target_fn( { syntax_error ;;;"
        return f'<tool_call>{json.dumps({"name": "submit_final_c", "arguments": {"c_code": code}})}</tool_call>'

    val_dir = tmp_path / "val_probe"
    probe_update: dict[str, Any] = {
        "task_ids": val_task_ids,
        "samples_per_task": 1,
        "candidates": [],
    }
    if "split" in type(cfg.probe).model_fields:
        probe_update["split"] = "val"
    val_cfg = cfg.model_copy(update={"probe": cfg.probe.model_copy(update=probe_update)})
    val_orch = EpisodeOrchestrator(
        val_cfg,
        verifier=vclient,
        blue_backend=MockInferenceBackend(strategy="agentic"),
        red_backend=MockInferenceBackend(strategy="agentic", response_fn=_val_probe_fn),
    )
    val_orch.run_agentic_re_probe(
        models=[val_cfg.effective_red_model],
        num_tasks=3,
        max_concurrent_episodes=3,
        output_dir=val_dir,
    )
    val_records = [
        EpisodeRecord.model_validate_json(ln)
        for ln in (val_dir / "episodes.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    assert len(val_records) == 3
    assert all(rec.task.split == "val" for rec in val_records)
    val_sum = json.loads((val_dir / "agentic_probe_summary.json").read_text(encoding="utf-8"))
    assert val_sum["cumulative_cu_used"] == 0.0
    lb = val_sum["leaderboard"][0]
    assert 0.0 < lb["full_pass_at_1"] < lb["compile_rate"] < 1.0
    assert lb["mean_text_compression_passing"] < lb["mean_text_compression_compiling"]
    assert "partial_vector_pass_rate" in lb
    assert "timeout_rate" in lb and "tool_error_rate" in lb
    assert "per_function" in lb or "per_task" in lb


# ===========================================================================
# W02 — Locked final_held_out (20 x 100 Fuzz) Dry-Run Eval & Stats Matrix
# ===========================================================================


def test_t4_w02_locked_final_held_out_dry_run_ood_and_stats_matrix(
    e2e_verifier_client: TestClient,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    e2e_tmp_leak_guard: Path,
) -> None:
    """W02: Physical final_held_out lockout, SHA-256 lockfile, 100-fuzz OOD -O3/-Os & McNemar/CI."""
    _ = e2e_tmp_leak_guard
    monkeypatch.delenv("OBF_RE_RL_ALLOW_HELD_OUT", raising=False)

    # 1. Default physical lockout (Python + HTTP 403).
    with pytest.raises((PermissionError, TypeError)):
        # Fails cleanly if corpus.list_tasks lacks split param (M2) OR raises PermissionError when locked.
        corpus.list_tasks(split="final_held_out")  # type: ignore[call-arg]
    sig = inspect.signature(corpus.list_tasks)
    assert "split" in sig.parameters, "M2 corpus.list_tasks must support split= parameter"
    with pytest.raises(PermissionError):
        corpus.list_tasks(split="final_held_out")  # type: ignore[call-arg]

    resp_403 = e2e_verifier_client.post(
        VERIFIER_ENDPOINTS["sample_task"], json={"split": "final_held_out"}
    )
    assert resp_403.status_code == 403

    # 2. Cryptographic SHA-256 lockfile integrity + tamper detection.
    corpus_dir = PACKAGE_DIR / "corpus"
    ho_manifest = corpus_dir / "held_out_manifest.yaml"
    ho_lock = corpus_dir / "held_out_lock.json"
    assert ho_manifest.is_file() and ho_lock.is_file()
    actual_sha = hashlib.sha256(ho_manifest.read_bytes()).hexdigest()
    lock_data = json.loads(ho_lock.read_text(encoding="utf-8"))
    stored_hashes = [
        str(v).lower()
        for v in lock_data.values()
        if isinstance(v, str) and len(v) == 64 and all(c in "0123456789abcdef" for c in v.lower())
    ]
    assert actual_sha in stored_hashes

    # Tamper detection against REAL corpus lockfile verifier (not just local JSON compare!):
    flipped = ("0" if actual_sha[0] != "0" else "1") + actual_sha[1:]
    tampered_data = {
        k: (flipped if isinstance(v, str) and v.lower() == actual_sha else v)
        for k, v in lock_data.items()
    }
    tampered_lock = tmp_path / "tampered_lock.json"
    tampered_lock.write_text(json.dumps(tampered_data), encoding="utf-8")

    from obf_re_rl.corpus import fetch_corpus as fc_mod
    from obf_re_rl.corpus import slicer as slicer_mod

    corpus_mods = (fc_mod, corpus, slicer_mod)
    monkeypatch.setenv("OBF_RE_RL_ALLOW_HELD_OUT", "1")
    verify_lock_fn = None
    for mod_obj in corpus_mods:
        cand_fn = getattr(mod_obj, "verify_held_out_lock", None)
        if callable(cand_fn):
            verify_lock_fn = cand_fn
            break
    lock_sig_params = (
        [
            p
            for p in inspect.signature(verify_lock_fn).parameters.values()
            if p.kind
            in (
                inspect.Parameter.POSITIONAL_ONLY,
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
                inspect.Parameter.KEYWORD_ONLY,
            )
        ]
        if callable(verify_lock_fn)
        else []
    )
    if callable(verify_lock_fn) and lock_sig_params:
        pos_args: list[Any] = []
        kw_args: dict[str, Any] = {}
        assigned_manifest = False
        for p in lock_sig_params:
            pname = p.name.lower()
            if "manifest" in pname:
                val: Any = ho_manifest
                assigned_manifest = True
            elif "lock" in pname:
                val = tampered_lock
            elif p.default is inspect.Parameter.empty or len(lock_sig_params) == 1:
                if len(lock_sig_params) == 1 or assigned_manifest:
                    val = tampered_lock
                else:
                    val = ho_manifest
                    assigned_manifest = True
            else:
                continue
            if p.kind == inspect.Parameter.POSITIONAL_ONLY:
                pos_args.append(val)
            else:
                kw_args[p.name] = val
        if not pos_args and not kw_args:
            fallback_vals = (
                [tampered_lock] if len(lock_sig_params) == 1 else [ho_manifest, tampered_lock]
            )
            for p, val in zip(lock_sig_params[: len(fallback_vals)], fallback_vals, strict=True):
                if p.kind == inspect.Parameter.POSITIONAL_ONLY:
                    pos_args.append(val)
                else:
                    kw_args[p.name] = val
        try:
            lock_problems = verify_lock_fn(*pos_args, **kw_args)
        except (PermissionError, ValueError, RuntimeError):
            pass
        else:
            assert isinstance(lock_problems, list) and len(lock_problems) > 0, (
                f"Tampered held_out_lock.json must raise or return non-empty problems, got: {lock_problems!r}"
            )

    def _clear_corpus_caches() -> None:
        for mod_obj in corpus_mods:
            for attr_name in dir(mod_obj):
                fn = getattr(mod_obj, attr_name, None)
                if callable(fn) and hasattr(fn, "cache_clear"):
                    fn.cache_clear()

    patched_any = False
    try:
        with monkeypatch.context() as mp:
            for mod_obj in corpus_mods:
                for attr_name in dir(mod_obj):
                    attr_val = getattr(mod_obj, attr_name, None)
                    if "lock" in attr_name.lower() and isinstance(attr_val, (Path, str)):
                        replacement: Path | str = (
                            tampered_lock if isinstance(attr_val, Path) else str(tampered_lock)
                        )
                        mp.setattr(mod_obj, attr_name, replacement)
                        patched_any = True
            _clear_corpus_caches()
            assert patched_any, (
                "M2 corpus must expose verify_held_out_lock or a held_out_lock path constant"
            )
            with pytest.raises((PermissionError, ValueError, RuntimeError)):
                corpus.list_tasks(split="final_held_out")  # type: ignore[call-arg]
    finally:
        _clear_corpus_caches()

    # 3. Authorized unlock & strict non-empty triple-disjointness (repos, authors, algorithm families).
    train_tasks = corpus.list_tasks(split="train")  # type: ignore[call-arg]
    val_tasks = corpus.list_tasks(split="val")  # type: ignore[call-arg]
    ho_tasks = corpus.list_tasks(split="final_held_out")  # type: ignore[call-arg]
    assert len(train_tasks) == 58 and len(val_tasks) == 14 and len(ho_tasks) == 20
    assert len({t.repo_group or t.project for t in ho_tasks}) == 6

    for field_name, field_fn in (
        ("repo_group/project", lambda t: t.repo_group or t.project),
        ("author_group", lambda t: t.author_group),
        ("algorithm_family", lambda t: t.algorithm_family),
    ):
        s_tr = {field_fn(t) for t in train_tasks if field_fn(t)}
        s_va = {field_fn(t) for t in val_tasks if field_fn(t)}
        s_ho = {field_fn(t) for t in ho_tasks if field_fn(t)}
        assert s_tr and s_va and s_ho, (
            f"Non-empty {field_name} required across all 3 splits: "
            f"train={len(s_tr)}, val={len(s_va)}, held_out={len(s_ho)}"
        )
        assert s_tr.isdisjoint(s_ho) and s_va.isdisjoint(s_ho) and s_tr.isdisjoint(s_va), (
            f"Triple-disjointness violated on {field_name}"
        )

    # 4. 100 salted hidden fuzz + OOD -O3/-Os equivalence on real final_held_out task.
    assert diff_harness.HELD_OUT_FUZZ_COUNT == 100
    vclient = VerifierClient(client=e2e_verifier_client)
    ho_task = vclient.sample_task(
        SampleTaskRequest(
            split="final_held_out",
            fuzz_count=100,
            perturbation=PerturbationSpec(enabled=False, profile="none"),
        )
    ).task
    assert ho_task.split == "final_held_out"

    pipe = PassPipelineSpec(
        toolchain="x86_64_clang18_obfpass",
        pipeline_stage="optimizer_last",
        seed=202,
        passes=[
            ObfPassStep(name="mba_sub", params={"prob": 0.4, "depth": 1}),
            ObfPassStep(name="const_enc", params={"prob": 0.5, "steps": 1}),
            ObfPassStep(name="bcf", params={"prob": 0.25, "junk": 3}),
        ],
    )
    obf_resp = scoring.Verifier().verify_obfuscation(
        VerifyObfuscationRequest(
            task=ho_task,
            submission=ObfuscationSubmission(
                task_id=ho_task.task_id,
                toolchain="x86_64_clang18_obfpass",
                pass_pipeline=pipe,
            ),
            enable_sanitizers=True,
        )
    )
    assert obf_resp.verification.passed is True, obf_resp.verification.failure_detail
    assert obf_resp.verification.tests_total >= 100

    # Untrusted extra_flags=["-O3"] blocked as anti_cheat, while trusted OOD -O2/-O3/-Os match bit-identically.
    tc = get_toolchain("x86_64_clang")
    blocked = tc.compile_shared(ho_task.ground_truth_c_code, ho_task.abi_header, extra_flags=["-O3"])
    assert blocked.ok is False and blocked.category == "anti_cheat"

    clang = find_tool("clang", "OBF_RE_RL_CLANG")
    ood_dir = tmp_path / "ood"
    ood_dir.mkdir()
    (ood_dir / "cand.c").write_text(ho_task.ground_truth_c_code, encoding="utf-8")
    (ood_dir / "abi.h").write_text(ho_task.abi_header, encoding="utf-8")
    (ood_dir / "exports.map").write_text("{ global: target_fn; local: *; };\n", encoding="ascii")
    runner = build_runner(ho_task.abi_header, ho_task.driver_c_code, sanitize=False)
    sbx = get_sandbox()
    cases = diff_harness.build_cases(ho_task, salt="w02_ood")
    raw_inputs = [c.data for c in cases[:24]]
    outputs_by_opt: dict[str, list[bytes]] = {}
    for opt in ("-O2", "-O3", "-Os"):
        so = ood_dir / f"ho_{opt.lstrip('-')}.so"
        flags = [opt if f == "-O2" else f for f in BASE_FLAGS]
        proc = subprocess.run(
            [clang, *flags, "-I", str(ood_dir), "-o", str(so), str(ood_dir / "cand.c"), *LINK_FLAGS, f"-Wl,--version-script={ood_dir / 'exports.map'}"],
            cwd=ood_dir,
            capture_output=True,
            text=True,
            timeout=30.0,
        )
        assert proc.returncode == 0 and so.is_file(), proc.stderr
        run_res = sbx.run(so, runner, raw_inputs, timeout=10.0)
        assert run_res.ok
        outputs_by_opt[opt] = run_res.outputs
    assert outputs_by_opt["-O3"] == outputs_by_opt["-O2"] == outputs_by_opt["-Os"]

    # 5. Audit trail + paired McNemar / bootstrap 95% CI + segregated summary schema.
    audit_path = tmp_path / "held_out_eval_audit.json"
    audit_payload = {
        "allow_held_out_env": True,
        "held_out_lock_sha256": actual_sha,
        "task_ids": [t.task_id for t in ho_tasks],
        "fuzz_count": 100,
        "ood_flags": ["-O3", "-Os"],
        "cu_used": 0.0,
    }
    audit_path.write_text(json.dumps(audit_payload, indent=2), encoding="utf-8")
    assert len(json.loads(audit_path.read_text(encoding="utf-8"))["task_ids"]) == 20

    monster_hits = [True] * 17 + [False] * 3
    baseline_hits = [True] * 6 + [False] * 14
    stats_win = _paired_mcnemar_and_bootstrap_ci(monster_hits, baseline_hits)
    assert stats_win["discordant_a_only"] == 11.0 and stats_win["discordant_b_only"] == 0.0
    assert stats_win["mcnemar_p_value"] == pytest.approx(2.0 * (2.0**-11), abs=1e-6)
    assert stats_win["mcnemar_p_value"] < 0.05 and stats_win["bootstrap_ci_low"] > 0.0

    # Mutation control: tied discordant pairs (b=5, c=5) -> p == 1.0 and CI spans 0.0.
    tie_a = [True] * 5 + [False] * 5 + [True] * 5 + [False] * 5
    tie_b = [False] * 5 + [True] * 5 + [True] * 5 + [False] * 5
    stats_tie = _paired_mcnemar_and_bootstrap_ci(tie_a, tie_b)
    assert stats_tie["mcnemar_p_value"] == pytest.approx(1.0, abs=1e-6)
    assert stats_tie["bootstrap_ci_low"] <= 0.0 <= stats_tie["bootstrap_ci_high"]

    # Segregated summary on real final_held_out task ID.
    rec_pass = EpisodeRecord(
        episode_id="ho_e1",
        step=0,
        task=ho_task,
        red_model=ModelSpec(model_id="OBF-RED-MONSTER"),
        red_verification=VerificationResult(
            task_id=ho_task.task_id,
            stage="deobfuscation",
            passed=True,
            compiled=True,
            functional_equivalence=True,
            tests_passed=100,
            tests_total=100,
            compression_ratio=3.2,
        ),
        red_reward=RewardBreakdown(role="red", total_reward=0.88, sla_passed=True),
    )
    summary = _summarize_probe_metrics("OBF-RED-MONSTER", "red", [rec_pass])
    assert summary["full_pass_at_1"] == pytest.approx(1.0)
    assert summary["compile_rate"] == pytest.approx(1.0)
    assert "mean_text_compression_passing" in summary


# ===========================================================================
# W03 — Automated Gate 3A 10-Point Local Pre-Flight Validator
# ===========================================================================


def test_t4_w03_automated_gate_3a_10_point_local_preflight_validator(
    e2e_verifier_client: TestClient,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    e2e_tmp_leak_guard: Path,
) -> None:
    """W03: Execute ALL 10 real local Gate 3A checks, emit JSON report, and assert all_passed."""
    _ = e2e_tmp_leak_guard
    monkeypatch.delenv("OBF_RE_RL_ALLOW_HELD_OUT", raising=False)
    checks: dict[str, dict[str, Any]] = {}

    def _run_check(check_id: str, fn: Callable[[], str]) -> None:
        try:
            detail = fn()
            checks[check_id] = {"passed": True, "detail": detail}
        except Exception as exc:
            checks[check_id] = {"passed": False, "detail": f"{type(exc).__name__}: {exc}"}

    def _g3a_01() -> str:
        with pytest.raises((ValidationError, ValueError)):
            SelfPlayConfig(train_split="final_held_out")  # type: ignore[arg-type]
        sig = inspect.signature(corpus.list_tasks)
        assert "split" in sig.parameters, "corpus.list_tasks missing split="
        assert (PACKAGE_DIR / "corpus" / "held_out_manifest.yaml").is_file()
        assert (PACKAGE_DIR / "corpus" / "held_out_lock.json").is_file()
        with pytest.raises(PermissionError):
            corpus.list_tasks(split="final_held_out")  # type: ignore[call-arg]
        tr = corpus.list_tasks(split="train")  # type: ignore[call-arg]
        va = corpus.list_tasks(split="val")  # type: ignore[call-arg]
        assert len(tr) == 58 and len(va) == 14
        return f"train={len(tr)}, val={len(va)}, held_out_locked=True"

    def _g3a_02() -> str:
        sample_task = corpus.materialize_task("miniz_adler32", fuzz_count=8)
        recs = [
            EpisodeRecord(
                episode_id="g2_1",
                step=0,
                task=sample_task,
                red_model=ModelSpec(model_id="red"),
                red_verification=VerificationResult(
                    task_id=sample_task.task_id,
                    stage="deobfuscation",
                    passed=True,
                    compiled=True,
                    functional_equivalence=True,
                    tests_passed=10,
                    tests_total=10,
                    compression_ratio=3.0,
                ),
                red_reward=RewardBreakdown(role="red", total_reward=0.85, sla_passed=True),
            ),
            EpisodeRecord(
                episode_id="g2_2",
                step=0,
                task=sample_task,
                red_model=ModelSpec(model_id="red"),
                red_verification=VerificationResult(
                    task_id=sample_task.task_id,
                    stage="deobfuscation",
                    passed=False,
                    compiled=True,
                    functional_equivalence=False,
                    failure_category="functional_mismatch",
                    tests_passed=5,
                    tests_total=10,
                    compression_ratio=12.0,
                ),
                red_reward=RewardBreakdown(role="red", total_reward=-0.5, sla_passed=False),
            ),
        ]
        m = _summarize_probe_metrics("red", "red", recs)
        for req_k in (
            "full_pass_at_1",
            "compile_rate",
            "mean_text_compression_passing",
            "mean_text_compression_compiling",
            "partial_vector_pass_rate",
            "timeout_rate",
            "tool_error_rate",
        ):
            assert req_k in m, f"Missing segregated metric key {req_k}"
        assert m["mean_text_compression_passing"] < m["mean_text_compression_compiling"]
        return "segregated_metrics_verified"

    def _g3a_03() -> str:
        mask = torch.tensor([[0, 1, 1, 1, 0]], dtype=torch.long)
        old_lp = torch.tensor([[float("nan"), -1.2, -0.9, -1.4, float("inf")]], dtype=torch.float32)
        ref_lp = torch.tensor([[0.0, -1.0, -1.0, -1.2, 0.0]], dtype=torch.float32)
        new_lp = torch.tensor([[float("-inf"), -1.1999, -0.9001, -1.3999, float("nan")]], requires_grad=True)
        loss, _ = grpo_step_mod.compute_rl_policy_loss(
            new_lp, old_lp, ref_lp, mask, advantage=1.5, algorithm="gspo", eps_low=3e-4, eps_high=4e-4, kl_coef=0.04
        )
        loss.backward()
        assert new_lp.grad is not None and float(new_lp.grad[mask == 0].abs().max().item()) == 0.0
        assert (new_lp.grad[mask == 1].abs() > 0.0).all()
        expand_fn = _discover_attr(
            grpo_step_mod,
            ("expand_trajectory_segments", "build_segmented_training_examples", "build_segment_tokens_and_masks"),
            "C6 segment expansion",
        )
        tok = MockChatTokenizer(vocab_size=96)
        s0 = [{"role": "user", "content": "u0", "is_assistant": False}, {"role": "assistant", "content": "a0", "is_assistant": True}]
        s1 = [{"role": "user", "content": "u1", "is_assistant": False}, {"role": "assistant", "content": "a1 b1", "is_assistant": True}]
        exp = expand_fn(tok, {"sample_id": "g3", "turns": s1, "metadata": {"trajectory_segments": [s0, s1]}})
        w = [float(item["weight"] if isinstance(item, dict) else item[2]) for item in exp]
        assert sum(w) == pytest.approx(1.0, abs=1e-6)
        return "gspo_grad_and_segments_ok"

    def _g3a_04() -> str:
        # grpo_step.py --dry-run + C4 tarball upload + fail-closed standalone + freeze_routers=False
        batch_p = tmp_path / "g3a_04_batch.json"
        out_d = tmp_path / "g3a_04_out"
        batch_obj = RolloutBatch(
            batch_id="g3a04",
            step=0,
            role="red",
            model=ModelSpec(
                model_id="Qwen/Qwen3.6-35B-A3B",
                architecture="moe",
                arch_mods=[ArchModSpec(name="moe_shared_expert_adapter", params={"intermediate_size": 16})],
            ),
            samples=[
                RolloutSample(sample_id="s1", episode_id="e1", task_id="t1", role="red", group_id="g1", reward=1.0, completion="ok"),
                RolloutSample(sample_id="s2", episode_id="e2", task_id="t1", role="red", group_id="g1", reward=-1.0, completion="no"),
            ],
            output_checkpoint_dir=str(tmp_path / "g3a_04_ckpt"),
        )
        batch_p.write_text(batch_obj.model_dump_json(), encoding="utf-8")
        env = dict(os.environ)
        env["PYTHONPATH"] = str(REPO_ROOT / "src")
        proc = subprocess.run(
            [sys.executable, str(GRPO_STEP_SCRIPT), "--batch", str(batch_p), "--output-dir", str(out_d), "--dry-run"],
            cwd=REPO_ROOT,
            env=env,
            capture_output=True,
            text=True,
            timeout=20.0,
        )
        assert proc.returncode == 0, proc.stderr

        runner, state = make_mock_colab_cli_runner(balance_cu=1500.0)
        hw = HardwareProfile(
            name="g4", gpu_tier="G4", vram_gb=96.0, supports_bf16=True,
            preferred_dtype="bfloat16", estimated_cu_per_hour=12.35, max_cu_budget=20.0,
        )
        ColabGRPOTrainer(hardware=hw, cli=ColabCLI(runner=runner)).train_step(batch_obj)
        tar_members = [m for u in state.uploads if u["tar_members"] for m in u["tar_members"]]
        assert any("arch_mods/state.py" in m for m in tar_members), "Missing arch_mods tarball upload"
        assert not any("verifier/" in m or m.startswith("corpus/") for m in tar_members)
        return "dry_run_and_tarball_ok"

    def _g3a_05() -> str:
        state_mod = require_module("obf_re_rl.cloud.arch_mods.state")
        save_fn = require_attr(state_mod, "save_arch_mod_state")
        load_fn = require_attr(state_mod, "load_arch_mod_state")
        disable_fn = require_attr(state_mod, "disable_arch_mods")

        torch.manual_seed(305)
        base = ToyMoECausalLM(vocab_size=48, hidden_size=24, expert_dim=32, num_layers=2)
        fresh = copy_toy_model(base)
        x = torch.tensor([[4, 5, 6, 7]], dtype=torch.long)
        with torch.no_grad():
            step0 = base(x).logits.clone()
        # Freeze all base weights BEFORE apply_arch_mods so SGD updates ONLY ARCH_MOD params!
        for m in (base, fresh):
            for p in m.parameters():
                p.requires_grad_(False)
        spec = [ArchModSpec(name="moe_shared_expert_adapter", params={"intermediate_size": 16})]
        reps = apply_arch_mods(base, None, spec)
        apply_arch_mods(fresh, None, spec)
        opt = torch.optim.SGD([p for p in base.parameters() if p.requires_grad], lr=0.2)
        opt.zero_grad()
        base(x).logits.pow(2).mean().backward()
        opt.step()
        ckpt = tmp_path / "g3a_05_ckpt"
        save_fn(base, None, ckpt, reps)
        load_fn(fresh, ckpt)
        with torch.no_grad():
            assert torch.allclose(fresh(x).logits, base(x).logits, atol=1e-5)
            with disable_fn(base):
                assert torch.allclose(base(x).logits, step0, atol=1e-5)
        # Tamper SHA-256 -> must fail closed!
        mf = ckpt / "arch_mods_manifest.json"
        mf.write_text(re.sub(r"[0-9a-f]{64}", "0" * 64, mf.read_text(encoding="utf-8")), encoding="utf-8")
        with pytest.raises((RuntimeError, ValueError)):
            load_fn(fresh, ckpt)
        return "arch_mod_state_and_disable_ok"

    def _g3a_06() -> str:
        assert "reuse_session_for_training" in config_mod.ColabBackendConfig.model_fields
        require_attr(ColabInferenceBackend, "stop_persistent_vllm_instances")
        require_attr(ColabInferenceBackend, "reload_persistent_vllm_instances")
        assert "shared_session" in inspect.signature(ColabGRPOTrainer.train_step).parameters
        child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"], start_new_session=True)
        try:
            mp = tmp_path / "g3a_06_pids.json"
            mp.write_text(json.dumps({"pid": child.pid, "instances": [{"pid": child.pid, "port": 18888}]}), encoding="utf-8")
            env = dict(os.environ)
            env["PYTHONPATH"] = str(REPO_ROOT / "src")
            p = subprocess.run(
                [sys.executable, str(SERVE_VLLM_SCRIPT), "--stop", "--pid-manifest", str(mp), "--vram-threshold-mib", "500"],
                cwd=REPO_ROOT, env=env, capture_output=True, text=True, timeout=15.0,
            )
            assert p.returncode == 0, p.stderr
            deadline_reap = time.monotonic() + 3.0
            while child.poll() is None and time.monotonic() < deadline_reap:
                time.sleep(0.05)
            assert child.poll() is not None, "serve_vllm --stop did not terminate child PID"
        finally:
            if child.poll() is None:
                child.kill()
            child.wait(timeout=5)
        return "single_g4_handoff_ok"

    def _g3a_07() -> str:
        ctx = AgentContextManager(
            initial_messages=[{"role": "system", "content": "sys"}, {"role": "user", "content": "start"}],
            abi_header=ONE_BLOCK_ABI_H,
            initial_summary="s",
            exported_symbol="target_fn",
            task_id="g3a07",
            max_context_tokens=1000,
            supports_system_role=True,
            keep_recent_turns=1,
        )
        bulky = json.dumps({"tool_name": "inspect_binary", "ok": True, "step_index": 1, "output": "nop\n" * 160})
        ctx.append_assistant_turn("step1", turn_index=1)
        ctx.append_tool_observation("inspect_binary", f'<tool_response name="inspect_binary">\n{bulky}\n</tool_response>', turn_index=1)
        ctx.append_assistant_turn("step2", turn_index=2)
        ctx.append_tool_observation("inspect_binary", "ok", turn_index=2)
        ctx.compact_stage_a_prune_observations(turn_index=3)
        assert len(ctx.trajectory_segments) == 2
        assert all(not t.get("is_assistant") for t in ctx.trajectory_segments[1])
        tok = MockChatTokenizer(vocab_size=96)
        ids, m = grpo_step_mod.build_multiturn_tokens_and_mask(tok, {"turns": ctx.trajectory_segments[0]})
        assert "<|im_start|>" in tok.decode(ids) and "TOOL:" not in tok.decode(ids)
        assert any(v == 1 for v in m) and any(v == 0 for v in m)
        return "compaction_segments_and_template_ok"

    def _g3a_08() -> str:
        curr_cls = require_attr(config_mod, "CurriculumConfig")
        curr = curr_cls()
        assert [s.stage for s in curr.stages] == ["S0", "S1", "S2"]
        assert hasattr(EpisodeOrchestrator, "advance_curriculum_stage") or "curriculum" in inspect.getsource(EpisodeOrchestrator.run_agentic_self_play)
        return "curriculum_ladder_ok"

    def _g3a_09() -> str:
        pipe5 = PassPipelineSpec(
            toolchain="x86_64_clang18_obfpass",
            pipeline_stage="optimizer_last",
            seed=309,
            passes=[
                ObfPassStep(name="bcf", params={"prob": 0.6, "junk": 4}),
                ObfPassStep(name="cff", params={"prob": 1.0, "min_blocks": 2, "split_straight": 1}),
                ObfPassStep(name="ind_br", params={"prob": 1.0}),
                ObfPassStep(name="stack_alias", params={"prob": 0.8, "slots": 8, "decoy_reads": 2}),
                ObfPassStep(name="inst_sub", params={"prob": 0.7, "mode": "poly_mba"}),
            ],
        )
        tsan = compile_and_run_tsan(
            ONE_BLOCK_C,
            ONE_BLOCK_ABI_H,
            ONE_BLOCK_DRIVER_C,
            pass_pipeline=pipe5,
            num_threads=8,
            calls_per_thread=1000,
        )
        assert tsan["compile_ok"] is True, tsan["stderr"]
        assert tsan["has_obf_sink"] is False, tsan["obf_symbols"]
        assert tsan["data_race_detected"] is False, tsan["stderr"]
        assert tsan["ok"] is True, tsan["stderr"]
        return "8thread_tsan_clean_zero_obf_sink"

    def _g3a_10() -> str:
        runner, state = make_mock_colab_cli_runner(balance_cu=2000.0)
        cli = ColabCLI(runner=runner)
        hw = HardwareProfile(
            name="g4", gpu_tier="G4", vram_gb=96.0, supports_bf16=True,
            preferred_dtype="bfloat16", estimated_cu_per_hour=12.35, max_cu_budget=20.0,
        )
        guard = ColabBudgetGuard(cli, hw, max_cu_budget=20.0, min_balance_cu=5.0)
        global_guard = GlobalCUBudgetGuard(max_total_cu=20.0, min_balance_cu=5.0)
        assert global_guard.remaining_cu == 20.0
        with pytest.raises(RuntimeError), ColabSession(cli, hw, session_name="g3a10-stop", budget_guard=guard):
            raise RuntimeError("forced abort")
        assert state.active_sessions == {}
        ruff_p = subprocess.run(
            ["ruff", "check", "src", "tests"], cwd=REPO_ROOT, capture_output=True, text=True, timeout=60.0
        )
        assert ruff_p.returncode == 0, f"ruff failed:\n{ruff_p.stdout[-400:]}"
        assert CI_WORKFLOW_PATH.is_file(), "Missing .github/workflows/ci.yml"
        assert EVIDENCE_DIR.is_dir(), "Missing docs/evidence/"
        assert scan_paths_for_leaks([EVIDENCE_DIR]) == []
        return "cu_zero_ruff_ci_evidence_ok"

    _ = (e2e_verifier_client, monkeypatch)
    for cid, fn in (
        ("G3A_01", _g3a_01),
        ("G3A_02", _g3a_02),
        ("G3A_03", _g3a_03),
        ("G3A_04", _g3a_04),
        ("G3A_05", _g3a_05),
        ("G3A_06", _g3a_06),
        ("G3A_07", _g3a_07),
        ("G3A_08", _g3a_08),
        ("G3A_09", _g3a_09),
        ("G3A_10", _g3a_10),
    ):
        _run_check(cid, fn)

    passed_count = sum(1 for c in checks.values() if c["passed"])
    report = {
        "gate": "3A_local_preflight",
        "cu_used": 0.0,
        "total_count": len(checks),
        "passed_count": passed_count,
        "all_passed": passed_count == len(checks),
        "checks": checks,
    }
    rep_path = tmp_path / "gate_3a_preflight_report.json"
    rep_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    loaded = json.loads(rep_path.read_text(encoding="utf-8"))
    assert loaded["total_count"] == 10 and loaded["cu_used"] == 0.0
    # G3A_09 (M1 8-thread TSan + 0 .obf.sink) MUST genuinely pass today!
    assert loaded["checks"]["G3A_09"]["passed"] is True, loaded["checks"]["G3A_09"]
    failed_summary = {k: v["detail"] for k, v in loaded["checks"].items() if not v["passed"]}
    assert loaded["all_passed"] is True, f"Gate 3A pre-flight failed ({passed_count}/10): {failed_summary}"


# ===========================================================================
# W04 — Fair-Cast BF16 + Train-Only HDPO/DualOPSD 2-Step RL Flow
# ===========================================================================


def test_t4_w04_fair_cast_bf16_and_train_only_dual_opsd_2step_rl_flow() -> None:
    """W04: Fair-Cast BF16 sub-ULP survival + 2-step Train-only DualOPSD KL + non-train lockout."""
    state_mod = require_module("obf_re_rl.cloud.arch_mods.state")
    fair_cast = require_attr(state_mod, "fair_cast_export_bf16")

    # Part A: 2 CPU SGD steps on lm_head.weight initialized at exact BF16 grid 1.0 (while keeping
    # earlier layers random so LayerNorm stays non-degenerate). With lr=2e-2, delta_max ~ 0.0013 is
    # strictly sub-ULP (< 0.0039) so RTN freezes 100% while BOTH stochastic rounding (E[flips]>75)
    # and deterministic error-feedback cleanly update BF16 weights!
    torch.manual_seed(404)
    model = ToyCausalLM(vocab_size=32, hidden_size=24, num_layers=1)
    with torch.no_grad():
        model.lm_head.weight.fill_(1.0)
    bf16_rtn = copy_toy_model(model).to(torch.bfloat16)
    bf16_fc = copy_toy_model(model).to(torch.bfloat16)
    init_bf16_w = model.lm_head.weight.detach().to(torch.bfloat16).clone()

    x = torch.tensor([[4, 5, 6, 7, 8]], dtype=torch.long)
    opt = torch.optim.SGD([model.lm_head.weight], lr=2e-2)
    for _ in range(2):
        opt.zero_grad()
        model(x).logits.mean().backward()
        opt.step()

    fp32_w = model.lm_head.weight.detach()
    delta_max = float((fp32_w - 1.0).abs().max().item())
    assert 0.0005 <= delta_max <= 0.0025 < 0.0039, f"Unexpected sub-ULP delta_max={delta_max}"
    bf16_rtn.lm_head.weight.data.copy_(fp32_w.to(torch.bfloat16))
    assert torch.equal(bf16_rtn.lm_head.weight.data, init_bf16_w)

    fc_sig = inspect.signature(fair_cast)
    has_err_fb = "error_feedback" in fc_sig.parameters
    kw_a = {"error_feedback": torch.zeros_like(fp32_w)} if has_err_fb else {}
    out_a = fair_cast(fp32_w, bf16_fc.lm_head.weight.data, seed=2026, **kw_a)
    res_a = out_a if isinstance(out_a, torch.Tensor) else bf16_fc.lm_head.weight.data
    buf_b = torch.empty_like(res_a)
    kw_b = {"error_feedback": torch.zeros_like(fp32_w)} if has_err_fb else {}
    out_b = fair_cast(fp32_w, buf_b, seed=2026, **kw_b)
    res_b = out_b if isinstance(out_b, torch.Tensor) else buf_b
    assert torch.equal(res_a, res_b), "fair_cast_export_bf16 must be deterministic for fixed seed"

    # Repeated export with persistent error_feedback works for BOTH stochastic & error-feedback modes.
    persist_ef = torch.zeros_like(fp32_w)
    persist_target = init_bf16_w.clone()
    total_changed = 0
    for step_idx in range(10):
        kw_s = {"error_feedback": persist_ef} if has_err_fb else {}
        out_s = fair_cast(fp32_w, persist_target, seed=2026 + step_idx, **kw_s)
        res_s = out_s if isinstance(out_s, torch.Tensor) else persist_target
        total_changed += int((res_s != init_bf16_w).sum().item())
    assert total_changed > 0, "fair_cast_export_bf16 failed to move sub-ULP weights (RTN stall!)"

    # Directional sub-ULP unbiased tracking oracle (1.0 + 1.5e-3 << half-ULP 0.00390625).
    fp32_pos = torch.full((2048,), 1.0 + 1.5e-3, dtype=torch.float32)
    rtn_pos = fp32_pos.to(torch.bfloat16)
    assert int((rtn_pos != 1.0).sum().item()) == 0
    rtn_pos_bias = abs(float(rtn_pos.float().mean().item()) - (1.0 + 1.5e-3))
    ef_pos = torch.zeros_like(fp32_pos)
    t_pos = torch.ones_like(fp32_pos, dtype=torch.bfloat16)
    pos_means: list[float] = []
    pos_changed = 0
    for step_idx in range(10):
        kw_p = {"error_feedback": ef_pos} if has_err_fb else {}
        out_p = fair_cast(fp32_pos, t_pos, seed=4040 + step_idx, **kw_p)
        res_p = out_p if isinstance(out_p, torch.Tensor) else t_pos
        pos_changed += int((res_p != 1.0).sum().item())
        pos_means.append(float(res_p.float().mean().item()))
    pos_bias = abs((sum(pos_means) / len(pos_means)) - (1.0 + 1.5e-3))
    assert pos_changed > 0 and pos_bias < 0.5 * rtn_pos_bias, (
        f"fair_cast directional bias ({pos_bias:.6f}) did not beat RTN ({rtn_pos_bias:.6f})"
    )

    # Part B: 2-step CPU Train-only HDPO / DualOPSD pointwise-clipped forward KL (tau=1e-7).
    opsd_fn = _discover_attr(
        grpo_step_mod,
        ("compute_dual_opsd_loss", "compute_hdpo_loss", "compute_opsd_kl_loss", "compute_privileged_distill_loss"),
        "M3 DualOPSD / HDPO forward-KL helper",
    )
    train_sample = RolloutSample(
        sample_id="w04_tr",
        episode_id="ep_w04",
        task_id="t_w04",
        role="red",
        group_id="g_w04",
        split="train",
        privileged_reference_c=ONE_BLOCK_C,
        reward=0.8,
    )
    assert train_sample.privileged_reference_c is not None

    torch.manual_seed(405)
    frozen_base = ToyCausalLM(vocab_size=32, hidden_size=24, num_layers=2)
    student = ToyPeftWrapper(copy_toy_model(frozen_base), r=4, lora_alpha=8.0)
    teacher = ToyPeftWrapper(copy_toy_model(frozen_base), r=4, lora_alpha=8.0)
    with torch.no_grad():
        for b_p in teacher.lora_B.values():
            b_p.fill_(0.15)
        teacher_logits = teacher(x).logits[:, :-1, :].float().detach()

    mask = torch.tensor([[0, 0, 1, 1]], dtype=torch.long)
    s_opt = torch.optim.SGD([p for p in student.parameters() if p.requires_grad], lr=0.2)
    step_losses: list[float] = []
    for _ in range(2):
        s_opt.zero_grad()
        s_logits = student(x).logits[:, :-1, :].float()
        kl_out = opsd_fn(s_logits, teacher_logits, mask, split="train", tau=1e-7)
        loss = kl_out[0] if isinstance(kl_out, tuple) else kl_out
        assert torch.isfinite(loss)
        loss.backward()
        assert any(p.grad is not None and float(p.grad.abs().sum().item()) > 0.0 for p in student.lora_B.values())
        s_opt.step()
        step_losses.append(float(loss.item()))
    assert step_losses[1] < step_losses[0], f"Expected DualOPSD KL to decrease: {step_losses}"

    # Part C: Defense-in-depth hard rejection on val and final_held_out (Pydantic + runtime).
    for forbidden in ("val", "final_held_out"):
        with pytest.raises((ValidationError, ValueError)):
            RolloutSample(
                sample_id="w04_bad",
                episode_id="ep_bad",
                task_id="t_bad",
                role="red",
                group_id="g_bad",
                split=forbidden,  # type: ignore[arg-type]
                privileged_reference_c=ONE_BLOCK_C,
                reward=0.5,
            )
        with pytest.raises((ValueError, PermissionError, RuntimeError, AssertionError)):
            opsd_fn(student(x).logits[:, :-1, :].float(), teacher_logits, mask, split=forbidden, tau=1e-7)


# ===========================================================================
# W05 — Single-G4 Multi-Step In-Place Rollout -> Stop -> Train -> Reload
# ===========================================================================


def test_t4_w05_single_g4_in_place_rollout_stop_train_reload_lifecycle(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """W05: 2 consecutive single-G4 in-place Rollout->Stop->Train->Reload steps with 1 VM & 0 double-CU."""
    import obf_re_rl.cloud.colab_backend as cb_mod

    runner, state = make_mock_colab_cli_runner(balance_cu=2446.03, exec_advance_sec=60.0)
    monkeypatch.setattr(cb_mod.time, "monotonic", lambda: state.clock[0])

    cfg = load_config(
        CONFIGS_DIR / "default_g4.yaml",
        overrides={
            "backend": "colab",
            "grpo.enabled": True,
            "grpo.trainer_backend": "colab_grpo",
            "colab.reuse_session_for_training": True,
            "colab.keep_session_alive": True,
            "colab.use_persistent_vllm_server": True,
            "colab.vram_release_threshold_mib": 500,
        },
    )
    assert cfg.colab.reuse_session_for_training is True
    assert cfg.colab.vram_release_threshold_mib == 500

    cli = ColabCLI(runner=runner)
    backend = ColabInferenceBackend(
        hardware=cfg.hardware,
        cli=cli,
        keep_session_alive=True,
        use_persistent_vllm_server=True,
    )
    trainer = ColabGRPOTrainer(
        hardware=cfg.hardware,
        cli=cli,
        hall_of_fame_root=tmp_path / "hof",
    )

    stop_vllm = require_attr(backend, "stop_persistent_vllm_instances")
    reload_vllm = require_attr(backend, "reload_persistent_vllm_instances")
    train_sig = inspect.signature(trainer.train_step)
    assert "shared_session" in train_sig.parameters or "inference_backend" in train_sig.parameters

    red_m0 = ModelSpec(
        model_id="Qwen/Qwen3.6-35B-A3B",
        architecture="moe",
        served_model_name="red-base",
        arch_mods=[ArchModSpec(name="moe_shared_expert_adapter", params={"intermediate_size": 32})],
    )
    t_start = state.clock[0]
    try:
        # Step 0: Rollout -> Stop vLLM -> In-place Train -> Reload w/ Step-0 LoRA alias.
        backend.generate(
            InferenceRequest(
                request_id="w05-r0",
                task_id="t1",
                role="red",
                model=red_m0,
                messages=[{"role": "user", "content": "reverse target_fn step 0"}],
            )
        )
        shared_sess = require_attr(backend, "shared_session")
        assert shared_sess is not None
        stop_vllm()

        b0 = RolloutBatch(
            batch_id="w05_b0",
            step=0,
            role="red",
            model=red_m0,
            samples=[
                RolloutSample(sample_id="s1", episode_id="e1", task_id="t1", role="red", group_id="g1", reward=1.0, completion="ok"),
                RolloutSample(sample_id="s2", episode_id="e2", task_id="t1", role="red", group_id="g1", reward=-1.0, completion="no"),
            ],
            output_checkpoint_dir=str(tmp_path / "ckpt_0"),
        )
        t_kw: dict[str, Any] = {}
        if "shared_session" in train_sig.parameters:
            t_kw["shared_session"] = shared_sess
        if "inference_backend" in train_sig.parameters:
            t_kw["inference_backend"] = backend
        tr0 = trainer.train_step(b0, **t_kw)
        assert tr0.checkpoint_path is not None

        red_m1 = red_m0.model_copy(
            update={"lora_adapter_path": tr0.checkpoint_path, "lora_module_name": "red_step_0"}
        )
        reload_vllm([red_m1])

        # Step 1: Rollout w/ LoRA alias -> Stop vLLM -> In-place Train -> Reload.
        backend.generate(
            InferenceRequest(
                request_id="w05-r1",
                task_id="t1",
                role="red",
                model=red_m1,
                messages=[{"role": "user", "content": "reverse target_fn step 1"}],
            )
        )
        stop_vllm()
        b1 = b0.model_copy(
            update={"batch_id": "w05_b1", "step": 1, "model": red_m1, "output_checkpoint_dir": str(tmp_path / "ckpt_1")}
        )
        tr1 = trainer.train_step(b1, **t_kw)
        reload_vllm([red_m1.model_copy(update={"lora_adapter_path": tr1.checkpoint_path, "lora_module_name": "red_step_1"})])
    finally:
        backend.close()

    # Exact 1 VM allocated & stopped, zero leaked sessions.
    assert state.subcommands.count("new") == 1
    assert len([s for s in state.created_sessions if s["ok"]]) == 1
    assert state.subcommands.count("stop") == 1
    assert state.active_sessions == {}

    # Verify in-place exec ordering on SAME session_name + 2 grpo_step runs + serve_vllm --stop flags.
    sess_names = {e["session_name"] for e in state.execs}
    assert len(sess_names) == 1
    scripts_seq = [e["script_name"] for e in state.execs]
    assert scripts_seq.count("grpo_step.py") == 2, f"Expected 2 grpo_step.py runs, got {scripts_seq}"
    assert "serve_vllm.py" in scripts_seq
    first_grpo_idx = scripts_seq.index("grpo_step.py")
    assert any("serve_vllm.py" in s for s in scripts_seq[:first_grpo_idx])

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

    # Step-1 LoRA module alias ("red_step_0") must be forwarded in exec args/env (excluding requests.jsonl uploads)!
    exec_and_cmd_blob = (
        json.dumps(state.execs, default=str)
        + "\n"
        + "\n".join(" ".join(cmd) for cmd in state.commands if "exec" in cmd)
    )
    assert "red_step_0" in exec_and_cmd_blob, (
        "Step-1 lora_module_name 'red_step_0' was not forwarded to serve_vllm.py / probe_model.py execs"
    )

    # Tarball contains arch_mods + protocol + registry and ZERO verifier/ or corpus/.
    tar_members = [m for u in state.uploads if u["tar_members"] for m in u["tar_members"]]
    assert any("arch_mods/state.py" in m for m in tar_members)
    assert any("arch_mods/plugins.py" in m for m in tar_members)
    assert any("protocol.py" in m for m in tar_members)
    assert any("registry.py" in m for m in tar_members)
    assert not any("verifier/" in m or "/corpus/" in m or m.startswith("corpus/") for m in tar_members)

    # Non-double-counted CU check against fake monotonic clock (ColabBudgetGuard.cumulative_cu_used).
    expected_wall_cu = ((state.clock[0] - t_start) / 3600.0) * 12.35
    assert expected_wall_cu > 0.0
    total_recorded_cu = (
        float(backend.budget_guard.cumulative_cu_used)
        + float(trainer.budget_guard.cumulative_cu_used)
    )
    assert abs(total_recorded_cu - expected_wall_cu) <= expected_wall_cu * 0.15, (
        f"CU mismatch/double-billing: recorded={total_recorded_cu:.4f} vs expected={expected_wall_cu:.4f}"
    )


# ===========================================================================
# W06 — Concurrent 4-Worker Fleet Sweep + HTTP 412 Deferral + Off-Policy TIS
# ===========================================================================


def test_t4_w06_concurrent_4worker_sweep_412_deferral_and_off_policy_tis(
    tmp_path: Path,
) -> None:
    """W06: 4-worker G4+2xL4+T4 sweep w/ global CU cap, HTTP 412 deferral & Off-Policy TIS (C=2.0)."""
    tiers = [
        ("w1_t4", "T4", 16.0, False, "float16", 1.32, 10.0),
        ("w2_l4a", "L4", 24.0, True, "bfloat16", 2.73, 15.0),
        ("w3_l4b", "L4", 24.0, True, "bfloat16", 2.73, 15.0),
        ("w4_g4", "G4", 96.0, True, "bfloat16", 12.35, 10.0),
    ]
    workers = [
        ConcurrentWorkerSpec(
            worker_id=wid,
            hardware=HardwareProfile(
                name=wid, gpu_tier=gpu, vram_gb=vram, supports_bf16=bf16,
                preferred_dtype=dtype, estimated_cu_per_hour=rate, max_cu_budget=15.0,
            ),
            estimated_minutes=mins,
        )
        for wid, gpu, vram, bf16, dtype, rate, mins in tiers
    ]

    # 1. Global CU guard pre-flight rejects sweep exceeding max_total_cu=1.0 with 0 VMs created!
    runner_preflight, state_preflight = make_mock_colab_cli_runner(balance_cu=2446.03)
    with pytest.raises(ComputeUnitBudgetError):
        run_concurrent_probe_sweep(
            workers,
            worker_fn=lambda spec, cli, sess: {"worker": spec.worker_id},
            max_total_cu=1.0,
            min_balance_cu=10.0,
            max_workers=4,
            config_dir=tmp_path / "pf",
            cli_factory=lambda _wid, cfg_p: ColabCLI(config_path=cfg_p, runner=runner_preflight),
        )
    assert state_preflight.subcommands.count("new") == 0

    # 2. Live 4-worker sweep under 3-GPU cap (HTTP 412 -> serial Wave-2 deferral).
    runner, state = make_mock_colab_cli_runner(
        balance_cu=2446.03, max_concurrent_sessions=3, exec_advance_sec=30.0
    )

    def _harvest_worker(spec: ConcurrentWorkerSpec, cli: ColabCLI, sess: Any) -> dict[str, Any]:
        time.sleep(0.06)
        # L4 workers emit harvested W4A16 off-policy rollout logprobs (extreme spike & aligned).
        rollout_lps = [-6.5, -6.5, -6.5] if spec.worker_id == "w2_l4a" else [-2.0, -2.0, -2.0]
        return {
            "worker_id": spec.worker_id,
            "gpu_tier": spec.hardware.gpu_tier,
            "config_path": cli.config_path or "",
            "session": sess.session_name if sess else "",
            "rollout_lp": rollout_lps,
        }

    sweep = run_concurrent_probe_sweep(
        workers,
        worker_fn=_harvest_worker,
        max_total_cu=15.0,
        min_balance_cu=10.0,
        max_workers=4,
        config_dir=tmp_path / "sweep_cfg",
        cli_factory=lambda _wid, cfg_p: ColabCLI(config_path=cfg_p, runner=runner),
    )
    assert sweep.workers_succeeded == 4 and sweep.workers_failed == 0
    assert sweep.serialized_fallback_triggered is True
    assert len({r.config_path for r in sweep.results}) == 4
    assert all(str(tmp_path / "sweep_cfg") in r.config_path for r in sweep.results)
    assert sweep.total_cu_used <= 15.0
    assert state.active_sessions == {}
    assert len(state.stopped_sessions) == 4

    # 3. Feed harvested 2xL4 off-policy logprobs into M3 Off-Policy TIS (C_TIS = 2.0).
    l4_outputs = {r.worker_id: r.output for r in sweep.results if r.worker_id in ("w2_l4a", "w3_l4b")}
    rollout_lp = torch.tensor(
        [
            [0.0, *l4_outputs["w2_l4a"]["rollout_lp"]],
            [0.0, *l4_outputs["w3_l4b"]["rollout_lp"]],
        ],
        dtype=torch.float32,
    )
    old_lp = torch.tensor([[0.0, -2.0, -2.0, -2.0], [0.0, -2.0, -2.0, -2.0]], dtype=torch.float32)
    new_lp = old_lp.clone().detach().requires_grad_(True)
    mask = torch.tensor([[0, 1, 1, 1], [0, 1, 1, 1]], dtype=torch.long)

    sig = inspect.signature(grpo_step_mod.compute_rl_policy_loss)
    has_loss_tis = any(p in sig.parameters for p in ("rollout_lp", "behavior_lp", "tis_clip", "c_tis", "tis_cap"))
    tis_helper = getattr(grpo_step_mod, "compute_tis_weights", None)
    assert has_loss_tis or callable(tis_helper), "M3 Off-Policy TIS API missing from grpo_step.py"

    if callable(tis_helper):
        w = tis_helper(old_lp, rollout_lp, mask, c_tis=2.0)
        assert torch.isfinite(w).all()
        assert float(w[0, 1:].mean().item()) == pytest.approx(2.0, abs=1e-5)
        assert float(w[0, 1:].min().item()) >= 2.0 - 1e-5
        assert float(w[0, 1:].max().item()) <= 2.0 + 1e-6
        assert float(w[1, 1:].mean().item()) == pytest.approx(1.0, abs=1e-5)
    else:
        lp_k = next(k for k in ("rollout_lp", "behavior_lp") if k in sig.parameters)
        clip_k = next(k for k in ("tis_clip", "c_tis", "tis_cap") if k in sig.parameters)
        loss, _stats = grpo_step_mod.compute_rl_policy_loss(
            new_lp,
            old_lp,
            old_lp.clone(),
            mask,
            advantage=torch.tensor([1.0, 1.0]),
            algorithm="gspo",
            kl_coef=0.0,
            **{lp_k: rollout_lp, clip_k: 2.0},
        )
        loss.backward()
        assert torch.isfinite(loss) and new_lp.grad is not None and torch.isfinite(new_lp.grad).all()
        assert float(new_lp.grad[mask == 0].abs().max().item()) == 0.0
        # Row 0 clipped to 2.0 + Row 1 on-policy 1.0 -> mean loss magnitude == 1.5 (kills no-op 1.0!).
        assert abs(float(loss.item())) == pytest.approx(1.5, abs=1e-3)
        assert abs(float(loss.item())) > 1.25


# ===========================================================================
# W07 — Air-Gapped Hardened Docker Verifier Full Audit
# ===========================================================================


@pytest.mark.docker
def test_t4_w07_airgapped_hardened_docker_verifier_full_audit(
    e2e_docker_available: bool,
    e2e_docker_uds_verifier: tuple[str, str],
) -> None:
    """W07: Real air-gapped Docker corpus-verify, selftest --quick, security probes & UDS 5-tool audit."""
    if not e2e_docker_available:
        pytest.fail("Docker daemon or obf-re-rl-verifier:latest unavailable (never skip).")

    # 1. One-shot hardened corpus-verify & selftest --quick.
    cv = run_docker_airgapped(["corpus-verify"], timeout=120.0)
    assert cv.returncode == 0, f"Docker corpus-verify failed:\n{cv.stdout}\n{cv.stderr}"
    assert "corpus OK" in cv.stdout and "KATs OK" in cv.stdout

    st = run_docker_airgapped(["selftest", "--quick"], timeout=180.0)
    assert st.returncode == 0, f"Docker selftest --quick failed:\n{st.stdout}\n{st.stderr}"
    assert "[FAIL]" not in st.stdout

    # 2. Negative security proofs (--network none, --read-only, --cap-drop ALL, non-root uid).
    sec_script = (
        "import errno, json, os, socket\n"
        "uid = os.getuid()\n"
        "ro_err = None\n"
        "try:\n"
        "    open('/app/ro_probe.tmp', 'w').write('x')\n"
        "except OSError as e:\n"
        "    ro_err = e.errno\n"
        "net_err = None\n"
        "try:\n"
        "    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)\n"
        "    s.connect(('1.1.1.1', 53))\n"
        "    s.close()\n"
        "except OSError as e:\n"
        "    net_err = e.errno\n"
        "cap_eff = ''\n"
        "for ln in open('/proc/self/status'):\n"
        "    if ln.startswith('CapEff:'):\n"
        "        cap_eff = ln.split(':', 1)[1].strip()\n"
        "print(json.dumps({'uid': uid, 'ro_err': ro_err, 'net_err': net_err, 'cap_eff': cap_eff}))\n"
    )
    sec = run_docker_airgapped(
        ["shell", "-c", f"python3 -c {shlex.quote(sec_script)}"],
        timeout=30.0,
    )
    assert sec.returncode == 0, sec.stderr
    sec_data = json.loads(sec.stdout.strip().splitlines()[-1])
    assert sec_data["uid"] != 0
    assert sec_data["ro_err"] in {30, 13}, f"Expected EROFS(30)/EACCES(13), got {sec_data}"
    assert sec_data["net_err"] in {101, 13, 1}, f"Expected ENETUNREACH(101)/EACCES/EPERM, got {sec_data}"
    assert sec_data["cap_eff"] == "0000000000000000"

    # 3. Live UDS hardened container audit: health + rebuilt >=8 LLVM passes + full Blue+Red 5-tool flow.
    sock_path, container_name = e2e_docker_uds_verifier
    client = VerifierClient(uds_path=sock_path, timeout_sec=120.0)
    try:
        health = client.health()
        assert health.status == "ok"
        assert health.offline_mode is True
        assert health.sandbox_mode == "seccomp_rlimit"
        llvm_info = (health.available_tools or {}).get("llvm_obf_pass") or {}
        assert llvm_info.get("available") is True
        advertised = set(
            llvm_info.get("passes")
            or (health.registered_plugins or {}).get("obf_passes")
            or []
        )
        expected_8 = {"bb_split", "bcf", "cff", "const_enc", "ind_br", "inst_sub", "mba_sub", "opaque_loop"}
        assert expected_8 <= advertised, (
            f"Stale pre-M2 Docker image: expected >= 8 LLVM passes {sorted(expected_8)}, "
            f"image advertised only {sorted(advertised)}"
        )

        pipe_8 = PassPipelineSpec(
            toolchain="x86_64_clang18_obfpass",
            pipeline_stage="optimizer_last",
            seed=707,
            max_text_ratio=8.0,
            passes=[
                ObfPassStep(name="bb_split", region="non_loop", params={"prob": 0.5}),
                ObfPassStep(name="inst_sub", params={"prob": 0.4, "mode": "poly_mba"}),
                ObfPassStep(name="opaque_loop", region="non_loop", params={"prob": 0.3}),
                ObfPassStep(name="bcf", region="non_loop", params={"prob": 0.25, "junk": 3}),
                ObfPassStep(name="cff", params={"prob": 1.0, "min_blocks": 2}),
                ObfPassStep(name="ind_br", params={"prob": 1.0}),
                ObfPassStep(name="const_enc", params={"prob": 0.5, "mode": "affine"}),
                ObfPassStep(name="mba_sub", region="loops_only", params={"prob": 0.25, "depth": 1}),
            ],
        )
        audit = _run_blue_red_5tool_audit(client, pipe_8, task_id="miniz_adler32")
        assert audit["tests_passed"] == audit["tests_total"] > 0

        # Zero /tmp/red_sess_* and zero /tmp/build_* residue inside container.
        assert docker_list_red_sessions(container_name) == []
        build_chk = subprocess.run(
            [
                "docker",
                "exec",
                container_name,
                "python3",
                "-c",
                "import glob, json; print(json.dumps(sorted(glob.glob('/tmp/build_*'))))",
            ],
            capture_output=True,
            text=True,
            timeout=15.0,
            check=True,
        )
        assert json.loads(build_chk.stdout.strip()) == []
    finally:
        client.close()


# ===========================================================================
# W08 — CI Workflow, Ruff Cleanliness & Redacted docs/evidence/ Audit
# ===========================================================================


def test_t4_w08_ci_workflow_ruff_redacted_evidence_and_docs_alignment() -> None:
    """W08: .github/workflows/ci.yml, ruff check src tests == 0, docs/evidence/ zero-leak & doc alignment."""
    # 1. .github/workflows/ci.yml deep structural & security audit.
    assert CI_WORKFLOW_PATH.is_file(), f"Missing CI workflow at {CI_WORKFLOW_PATH}"
    ci_doc = yaml.safe_load(CI_WORKFLOW_PATH.read_text(encoding="utf-8"))
    assert isinstance(ci_doc, dict)
    on_block = ci_doc.get("on", ci_doc.get(True))
    assert on_block is not None
    on_text = json.dumps(on_block).lower()
    assert "push" in on_text and "pull_request" in on_text
    jobs = ci_doc.get("jobs")
    assert isinstance(jobs, dict) and len(jobs) >= 1
    jobs_text = json.dumps(jobs).lower()
    assert "3.12" in jobs_text and "ruff" in jobs_text and "pytest" in jobs_text
    assert scan_paths_for_leaks([CI_WORKFLOW_PATH]) == []

    # 2. Repository-wide ruff cleanliness (src + tests).
    ruff_proc = subprocess.run(
        ["ruff", "check", "src", "tests"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=60.0,
    )
    assert ruff_proc.returncode == 0, f"ruff check src tests failed:\n{ruff_proc.stdout}\n{ruff_proc.stderr}"

    # 3. docs/evidence/** redaction & JSON/MD integrity audit.
    assert EVIDENCE_DIR.is_dir(), f"Missing redacted evidence directory at {EVIDENCE_DIR}"
    ev_files = [p for p in sorted(EVIDENCE_DIR.rglob("*")) if p.is_file()]
    json_files = [p for p in ev_files if p.suffix == ".json"]
    md_files = [p for p in ev_files if p.suffix == ".md"]
    assert json_files and md_files
    for jf in json_files:
        json.loads(jf.read_text(encoding="utf-8"))
    assert scan_paths_for_leaks([EVIDENCE_DIR]) == []

    pub_secret_patterns = {
        "colab_vm_assignment_id": FORBIDDEN_EVIDENCE_PATTERNS["colab_vm_assignment_id"],
        "secret_or_api_token": FORBIDDEN_EVIDENCE_PATTERNS["secret_or_api_token"],
    }
    assert scan_paths_for_leaks([CONFIGS_DIR, DOCS_DIR, REPO_ROOT / "README.md"], patterns=pub_secret_patterns) == []
    host_path_only = {"host_workspace_path": FORBIDDEN_EVIDENCE_PATTERNS["host_workspace_path"]}
    assert (
        scan_paths_for_leaks(
            [REPO_ROOT / "README.md", DOCS_DIR / "architecture.md", DOCS_DIR / "probe_results.md"],
            patterns=host_path_only,
        )
        == []
    )

    # 4. Numerical ground truth from scoring.py + verbatim doc/README formula & non-SLA CU alignment.
    orig_m = StaticMetrics(text_bytes=400, rodata_bytes=16, instruction_count=100, basic_block_count=10)
    obf_m = StaticMetrics(text_bytes=1600, rodata_bytes=64, instruction_count=400, basic_block_count=40)
    red_m = StaticMetrics(text_bytes=420, rodata_bytes=16, instruction_count=110, basic_block_count=11)
    blue_v = VerificationResult(
        task_id="t", stage="obfuscation", passed=True, compiled=True, functional_equivalence=True,
        sanitizer_passed=True, size_ratio=4.0, runtime_ratio=2.0, orig_metrics=orig_m, candidate_metrics=obf_m,
    )
    red_v = VerificationResult(
        task_id="t", stage="deobfuscation", passed=True, compiled=True, functional_equivalence=True,
        sanitizer_passed=True, compression_ratio=3.8, orig_metrics=orig_m, candidate_metrics=red_m,
        obf_baseline_metrics=obf_m, tool_steps=2, tool_cost=0.5, elapsed_sec=30.0, time_budget_sec=300.0,
    )
    b_rew, r_rew = scoring.couple_episode(blue_v, red_v)
    assert r_rew is not None
    assert r_rew.total_reward == pytest.approx(
        0.60 + 0.25 * r_rew.components["q_comp"] + 0.15 * r_rew.components["time_efficiency"], abs=1e-6
    )
    assert b_rew.total_reward == pytest.approx(
        0.25 * b_rew.components["solo_reward"]
        + 0.55 * b_rew.adversarial_score
        + 0.20 * b_rew.components["anti_tool_strength"],
        abs=1e-6,
    )

    for label, text in (
        ("scoring.__doc__", scoring.__doc__ or ""),
        ("docs/architecture.md", (DOCS_DIR / "architecture.md").read_text(encoding="utf-8")),
        ("README.md", (REPO_ROOT / "README.md").read_text(encoding="utf-8")),
    ):
        assert "0.60" in text and "0.25" in text and "0.15" in text, f"{label} missing Red agentic formula"
        assert "0.55" in text and "0.20" in text, f"{label} missing Blue coupled formula"

    disclaimer_re = re.compile(
        r"(?i)(?:not\s+(?:a\s+|an\s+|fixed\s+|google\s+)*sla|point-in-time|account[- /]+(?:and[- /]+)?date[- ]specific|observed\b.*\bnot\b.*\bguarantee)"
    )
    for rel in (REPO_ROOT / "README.md", DOCS_DIR / "probe_results.md"):
        assert disclaimer_re.search(rel.read_text(encoding="utf-8")), f"{rel.name} missing non-SLA CU disclaimer"


# ===========================================================================
# W09 — Full Curriculum S0 -> S1 -> S2 Promotion + PSRO/HoF Co-Evolution
# ===========================================================================


def test_t4_w09_curriculum_s0_s1_s2_promotion_and_psro_hof_coevolution(
    e2e_verifier_client: TestClient,
    tmp_path: Path,
) -> None:
    """W09: S0->S1->S2 promotion on pass@1 >= threshold, HoF/PSRO archiving & non-promotion control."""
    curr_cls = require_attr(config_mod, "CurriculumConfig")
    stage_cls = require_attr(config_mod, "CurriculumStageConfig")
    curr_cfg = curr_cls(
        enabled=True,
        initial_stage="S0",
        stages=[
            stage_cls(stage="S0", perturbation_enabled=False, perturbation_profile="none", perturbation_max_edits=0, pass_pipeline_preset=None, promote_pass_at_1=0.5),
            stage_cls(stage="S1", perturbation_enabled=True, perturbation_profile="light", perturbation_max_edits=2, pass_pipeline_preset="s1_light_2pass", promote_pass_at_1=0.5),
            stage_cls(stage="S2", perturbation_enabled=True, perturbation_profile="heavy", perturbation_max_edits=6, pass_pipeline_preset="s2_4pass_combo", promote_pass_at_1=1.0),
        ],
    )

    def _run_curriculum(
        tag: str,
        *,
        solve_dynamically: bool,
        num_steps: int,
    ) -> tuple[dict[str, Any], list[SampleTaskRequest]]:
        vclient = VerifierClient(client=e2e_verifier_client)
        recorded_samples: list[SampleTaskRequest] = []
        live_gt_by_task: dict[str, str] = {}
        orig_sample = vclient.sample_task

        def _spy_sample(req: SampleTaskRequest | None = None) -> Any:
            recorded_samples.append(req or SampleTaskRequest())
            resp = orig_sample(req)
            live_gt_by_task[resp.task.task_id] = resp.task.ground_truth_c_code
            return resp

        vclient.sample_task = _spy_sample  # type: ignore[method-assign]
        cfg = load_config(
            CONFIGS_DIR / "default_g4.yaml",
            overrides={
                "backend": "mock",
                "grpo.enabled": True,
                "grpo.trainer_backend": "mock",
                "grpo.hall_of_fame_every_steps": 1,
                "grpo.checkpoint_dir": str(tmp_path / f"{tag}_ckpts"),
                "verifier.enable_sanitizers": False,
            },
        ).model_copy(update={"curriculum": curr_cfg})

        if solve_dynamically:
            def _solving_red(req: InferenceRequest, _idx: int) -> str:
                code = live_gt_by_task.get(req.task_id, "")
                return f'<tool_call>{json.dumps({"name": "submit_final_c", "arguments": {"c_code": code}})}</tool_call>'

            red_backend = MockInferenceBackend(strategy="agentic", response_fn=_solving_red)
        else:
            red_backend = MockInferenceBackend(strategy="syntax_error")

        trainer = MockRLTrainer(checkpoint_root=tmp_path / f"{tag}_ckpts")
        orch = EpisodeOrchestrator(
            cfg,
            verifier=vclient,
            blue_backend=MockInferenceBackend(strategy="agentic"),
            red_backend=red_backend,
            trainer=trainer,
        )
        summary = orch.run_agentic_self_play(
            num_steps=num_steps,
            tasks_per_step=1,
            group_size=2,
            blue_mode="pass_pipeline",
            max_concurrent_episodes=2,
            output_dir=tmp_path / f"{tag}_out",
        )
        return summary, recorded_samples

    # Run A: Solving Red drives S0 -> S1 -> S2 promotion + multi-gen HoF snapshots.
    sum_pass, reqs_pass = _run_curriculum("pass", solve_dynamically=True, num_steps=3)
    assert sum_pass["cumulative_cu_used"] == 0.0
    assert all(r.split != "final_held_out" for r in reqs_pass)
    step_rows_pass = sum_pass.get("steps") or sum_pass.get("step_summaries") or []
    stages_pass = sum_pass.get("curriculum_stages") or [
        s.get("curriculum_stage") for s in step_rows_pass if s.get("curriculum_stage") is not None
    ]
    assert stages_pass == ["S0", "S1", "S2"], f"Expected S0->S1->S2 progression, got {sum_pass}"
    # Verify actual perturbation progression across S0 -> S1 -> S2 (not merely stage labels!).
    assert len(reqs_pass) >= 3, f"Expected >= 3 sampled tasks across 3 steps, got {len(reqs_pass)}"
    pert_profiles = [
        ("none" if (r.perturbation is None or not r.perturbation.enabled) else r.perturbation.profile)
        for r in reqs_pass
    ]
    assert pert_profiles[0] == "none" and (
        reqs_pass[0].perturbation is None or reqs_pass[0].perturbation.enabled is False
    ), f"S0 must disable perturbation, got {reqs_pass[0].perturbation}"
    assert "light" in pert_profiles[1:], f"S1 must apply 'light' perturbation, got {pert_profiles}"
    assert "heavy" in pert_profiles[1:], f"S2 must apply 'heavy' perturbation, got {pert_profiles}"
    assert pert_profiles.index("light") < pert_profiles.index("heavy"), (
        f"Expected S1 ('light') strictly before S2 ('heavy'), got {pert_profiles}"
    )
    for s_idx in range(3):
        for role in ("blue", "red"):
            ckpt = tmp_path / "pass_ckpts" / f"{role}_step_{s_idx}"
            assert (ckpt / "adapter_config.json").is_file()
            assert json.loads((ckpt / "adapter_config.json").read_text(encoding="utf-8")).get("hall_of_fame_snapshot") is True

    # Run B (Mutation Control): Failing Red (pass@1 == 0.0) MUST stay strictly at S0 across both steps.
    sum_fail, _ = _run_curriculum("fail", solve_dynamically=False, num_steps=2)
    step_rows_fail = sum_fail.get("steps") or sum_fail.get("step_summaries") or []
    stages_fail = sum_fail.get("curriculum_stages") or [
        s.get("curriculum_stage") for s in step_rows_fail if s.get("curriculum_stage") is not None
    ]
    assert stages_fail == ["S0", "S0"], f"Failing Red must not promote past S0, got {stages_fail}"


# ===========================================================================
# W10a & W10b — E2E Runner N=15 Contract & Full 4-Tier Release Gate
# ===========================================================================


def test_t4_w10a_run_e2e_sequential_runner_contract_and_n15_thresholds(tmp_path: Path) -> None:
    """W10a: Updated N=15 run_e2e.py thresholds (75/75/15/8=173), globs, --no-docker & fail-fast."""
    assert run_e2e_mod.TIER_MINIMUMS == {
        "tier1": 75,
        "tier2": 75,
        "tier3": 15,
        "tier4": 8,
        "total": 173,
    }
    assert run_e2e_mod.TOTAL_MIN_TESTS == 173
    assert [spec[0] for spec in run_e2e_mod.TIER_SPECS] == ["tier1", "tier2", "tier3", "tier4"]
    assert all("*" in spec[1] for spec in run_e2e_mod.TIER_SPECS)

    # discover_tier_files handles globs, explicit relative/absolute paths, and missing files.
    t1_files = run_e2e_mod.discover_tier_files("tests/e2e/test_tier1_*.py")
    t3_files = run_e2e_mod.discover_tier_files("tests/e2e/test_tier3_*.py")
    t4_files = run_e2e_mod.discover_tier_files("tests/e2e/test_tier4_*.py")
    assert any(p.name == "test_tier1_features.py" for p in t1_files)
    assert [p.name for p in t3_files] == ["test_tier3_pairwise.py"]
    assert [p.name for p in t4_files] == ["test_tier4_workloads.py"]
    assert len(run_e2e_mod.discover_tier_files("tests/e2e/test_tier1_features.py")) == 1
    assert len(run_e2e_mod.discover_tier_files(str(t4_files[0]))) == 1
    assert run_e2e_mod.discover_tier_files("tests/e2e/test_nonexistent_*.py") == []

    # Subprocess --collect-only --tiers 1,3,4
    rep_json = tmp_path / "r134.json"
    rep_md = tmp_path / "r134.md"
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT / "src")
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "tests.e2e.run_e2e",
            "--collect-only",
            "--tiers",
            "1,3,4",
            "--report-json",
            str(rep_json),
            "--report-md",
            str(rep_md),
        ],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=300.0,
    )
    assert proc.returncode == 0, f"run_e2e --tiers 1,3,4 failed:\n{proc.stdout}\n{proc.stderr}"
    data = json.loads(rep_json.read_text(encoding="utf-8"))
    assert data["ok"] is True and data["mode"] == "collect_only"
    assert [r["tier"] for r in data["tiers"]] == ["tier1", "tier3", "tier4"]
    for row in data["tiers"]:
        assert set(row.keys()) == _EXPECTED_TIER_KEYS
        assert row["exists"] is True and row["threshold_met"] is True
    by_tier = {r["tier"]: r for r in data["tiers"]}
    assert by_tier["tier1"]["collected"] >= 75
    assert by_tier["tier3"]["collected"] >= 15
    assert by_tier["tier4"]["collected"] >= 8
    md = rep_md.read_text(encoding="utf-8")
    assert "Tier 1" in md and "Tier 3" in md and "Tier 4" in md and "TOTAL" in md

    # --no-docker genuinely drops @pytest.mark.docker tests (T3.17 in tier3 & W07 in tier4).
    nodock_json = tmp_path / "nodock.json"
    proc_nd = subprocess.run(
        [
            sys.executable,
            "-m",
            "tests.e2e.run_e2e",
            "--collect-only",
            "--no-docker",
            "--tiers",
            "3,4",
            "--report-json",
            str(nodock_json),
        ],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=300.0,
    )
    assert proc_nd.returncode == 0, proc_nd.stderr
    nd_data = json.loads(nodock_json.read_text(encoding="utf-8"))
    nd_by_tier = {r["tier"]: r for r in nd_data["tiers"]}
    assert nd_by_tier["tier3"]["collected"] == by_tier["tier3"]["collected"] - 1
    assert nd_by_tier["tier4"]["collected"] == by_tier["tier4"]["collected"] - 1
    assert nd_data["totals"]["collected"] < (
        by_tier["tier3"]["collected"] + by_tier["tier4"]["collected"]
    )

    # normalize_tier_selection ordering & validation.
    assert run_e2e_mod.normalize_tier_selection(["4,1,3"]) == ["tier1", "tier3", "tier4"]
    with pytest.raises(ValueError):
        run_e2e_mod.normalize_tier_selection(["tier9"])

    # Verify _parse_collect_output captures numerator on pytest 9.2.0 deselection summary.
    cnt, _ = run_e2e_mod._parse_collect_output("98/99 tests collected (1 deselected) in 0.09s\n")
    assert cnt == 98

    # Verify fail-fast stopped_fail_fast preserves exact 16-key schema and accurate exists=True on globs.
    fake_specs = (
        ("tier1", "tests/e2e/test_nonexistent_t1_*.py", 75),
        ("tier3", "tests/e2e/test_tier3_*.py", 15),
    )
    orig_specs = run_e2e_mod.TIER_SPECS
    try:
        run_e2e_mod.TIER_SPECS = fake_specs
        ff_rep = run_e2e_mod.run_e2e_suite(tiers=["1", "3"], collect_only=True, fail_fast=True)
    finally:
        run_e2e_mod.TIER_SPECS = orig_specs
    assert ff_rep["ok"] is False
    assert ff_rep["tiers"][0]["status"] == "missing" and ff_rep["tiers"][0]["exists"] is False
    assert ff_rep["tiers"][1]["status"] == "stopped_fail_fast"
    assert ff_rep["tiers"][1]["exists"] is True
    assert set(ff_rep["tiers"][1].keys()) == _EXPECTED_TIER_KEYS

    # Verify JUnit XML skipped accounting + live run_tier(collect_only=False) skipped_forbidden kill.
    xml_p = tmp_path / "junit_skip.xml"
    xml_p.write_text(
        '<testsuites><testsuite tests="3" failures="0" errors="0" skipped="1" time="0.2"/></testsuites>',
        encoding="utf-8",
    )
    parsed_xml = run_e2e_mod._parse_junit_xml(xml_p)
    assert parsed_xml["tests"] == 3 and parsed_xml["skipped"] == 1 and parsed_xml["passed"] == 2

    skip_dir = tmp_path / "skip_probe_pkg"
    skip_dir.mkdir()
    (skip_dir / "conftest.py").write_text(
        "def pytest_configure(config):\n"
        '    config.addinivalue_line("markers", "e2e: e2e marker")\n'
        '    config.addinivalue_line("markers", "tier4: tier4 marker")\n'
        '    config.addinivalue_line("markers", "docker: docker marker")\n',
        encoding="utf-8",
    )
    skip_probe_file = skip_dir / "test_tier4_skip_probe.py"
    skip_probe_file.write_text(
        "import pytest\n\n"
        "@pytest.mark.e2e\n"
        "@pytest.mark.tier4\n"
        "def test_skip_probe():\n"
        f'    pytest.{"skip"}("probe")\n',
        encoding="utf-8",
    )
    skip_res = run_e2e_mod.run_tier(
        "tier4",
        str(skip_probe_file),
        1,
        collect_only=False,
        no_docker=True,
        env=env,
    )
    assert skip_res["status"] == "skipped_forbidden", skip_res
    assert skip_res["skipped"] == 1
    assert skip_res["threshold_met"] is False
    assert set(skip_res.keys()) == _EXPECTED_TIER_KEYS


def test_t4_w10b_run_e2e_full_four_tier_n15_release_gate(tmp_path: Path) -> None:
    """W10b: Full 4-tier N=15 release gate (>=75 / >=75 / >=15 / >=8, total >= 173)."""
    rep_json = tmp_path / "full.json"
    rep_md = tmp_path / "full.md"
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT / "src")
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "tests.e2e.run_e2e",
            "--collect-only",
            "--report-json",
            str(rep_json),
            "--report-md",
            str(rep_md),
        ],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=300.0,
    )
    data = json.loads(rep_json.read_text(encoding="utf-8"))
    summary_diag = {r["tier"]: (r["status"], r["collected"], r["min_required"]) for r in data["tiers"]}
    assert proc.returncode == 0, f"Full 4-tier N=15 release gate failed: {summary_diag}\n{proc.stdout}"
    assert [r["tier"] for r in data["tiers"]] == ["tier1", "tier2", "tier3", "tier4"]
    assert data["all_tiers_present"] is True
    assert data["thresholds_met"] is True
    assert data["ok"] is True

    by_tier = {r["tier"]: r for r in data["tiers"]}
    assert by_tier["tier1"]["collected"] >= 75
    assert by_tier["tier2"]["collected"] >= 75
    assert by_tier["tier3"]["collected"] >= 15
    assert by_tier["tier4"]["collected"] >= 8
    assert data["totals"]["collected"] >= 173

    md = rep_md.read_text(encoding="utf-8")
    for tok in ("Tier 1", "Tier 2", "Tier 3", "Tier 4", "TOTAL"):
        assert tok in md


# ===========================================================================
# W11 — Frontier Evaluation Honesty & GPT6-Cyber Provenance Separation
# ===========================================================================


def test_t4_w11_frontier_eval_honesty_and_gpt6_cyber_provenance_separation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """W11: eval-frontier-api CLI + 3-bucket provenance honesty & all 4 dishonesty rejections (M1-M4)."""
    # 1. CLI subcommand registration + --help exits 0 + no-key non-fabrication.
    parser = loop_mod.build_cli_parser()
    subparsers_actions = [a for a in parser._actions if getattr(a, "choices", None)]
    cmd_names: set[str] = set()
    for act in subparsers_actions:
        if isinstance(act.choices, dict):
            cmd_names.update(act.choices.keys())
    assert "eval-frontier-api" in cmd_names, (
        f"C8 CLI subcommand 'eval-frontier-api' not registered; found {sorted(cmd_names)}"
    )

    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT / "src")
    for key_var in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "GEMINI_API_KEY"):
        env.pop(key_var, None)
        monkeypatch.delenv(key_var, raising=False)

    help_p = subprocess.run(
        [sys.executable, "-m", "obf_re_rl.orchestrator.loop", "eval-frontier-api", "--help"],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=20.0,
    )
    assert help_p.returncode == 0, help_p.stderr

    # Live no-key CLI execution (not just --help): must either refuse cleanly with a missing-key
    # diagnostic OR emit a report with empty direct_proprietary_api and zero fabricated scores!
    nokey_dir = tmp_path / "nokey_eval"
    nokey_dir.mkdir()
    nokey_p = subprocess.run(
        [
            sys.executable,
            "-m",
            "obf_re_rl.orchestrator.loop",
            "eval-frontier-api",
            "--provider",
            "openai",
            "--model",
            "gpt-6-cyber",
            "--output-dir",
            str(nokey_dir),
        ],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=30.0,
    )
    combined_nokey = (nokey_p.stdout + "\n" + nokey_p.stderr).lower()
    if nokey_p.returncode != 0:
        assert any(
            tok in combined_nokey
            for tok in ("api_key", "api key", "openai_api_key", "credential", "missing")
        ), f"Expected missing-key diagnostic on non-zero exit, got:\n{combined_nokey}"
    else:
        out_jsons = list(nokey_dir.rglob("*.json"))
        assert out_jsons, "eval-frontier-api exited 0 without keys and emitted no report JSON"
        doc = json.loads(out_jsons[0].read_text(encoding="utf-8"))
        assert doc.get("direct_proprietary_api", []) == [], (
            f"Fabricated direct_proprietary_api scores without API keys: {doc}"
        )

    # 2. Discover M3 3-bucket provenance schema / validator (aligned with E2E-B test_tier1_toolchain).
    validator: Any = None
    for mod_path in (
        "obf_re_rl.cloud.frontier_api",
        "obf_re_rl.toolchain",
        "obf_re_rl.orchestrator.eval_frontier",
        "obf_re_rl.protocol",
        "obf_re_rl.orchestrator.loop",
    ):
        try:
            mod = require_module(mod_path)
        except ImportError:
            continue
        for cand in (
            "FrontierEvalReport",
            "FrontierEvaluationReport",
            "FrontierComparisonReport",
            "BenchmarkProvenanceReport",
            "validate_frontier_comparison_report",
            "validate_benchmark_provenance",
        ):
            if hasattr(mod, cand):
                validator = getattr(mod, cand)
                break
        if validator is not None:
            break
    assert validator is not None, (
        "M3 3-bucket frontier provenance schema/validator missing across "
        "frontier_api/toolchain/eval_frontier/protocol/loop"
    )

    def _validate(payload: dict[str, Any]) -> Any:
        if hasattr(validator, "model_validate"):
            return validator.model_validate(payload)
        return validator(payload)

    valid_ep_file = tmp_path / "episodes.jsonl"
    valid_ep_file.write_text('{"episode_id":"ep1"}\n', encoding="utf-8")
    valid_report: dict[str, Any] = {
        "vertical_scope": "x86-64 binary obfuscation & reverse engineering",
        "direct_local_open_weight": [
            {
                "model_id": "OBF-RED-MONSTER",
                "direct_held_out_executed": True,
                "episodes_jsonl": str(valid_ep_file),
                "task_ids": [f"ho_{i}" for i in range(20)],
                "verifier_sha256": "a" * 64,
                "full_pass_at_1": 0.85,
            }
        ],
        "direct_proprietary_api": [],
        "published_literature_anchor": [
            {
                "model_id": "gpt-6-cyber",
                "citation_url": "https://deploymentsafety.openai.com/gpt-6-cyber",
                "benchmark_name": "SRE-Bench",
                "vertical_scope": "x86-64 binary obfuscation & reverse engineering",
                "direct_held_out_executed": False,
            }
        ],
    }
    _validate(valid_report)

    # M1: Bucket mixing (literature anchor placed into direct_proprietary_api).
    m1 = {
        **valid_report,
        "direct_proprietary_api": [dict(valid_report["published_literature_anchor"][0])],
    }
    with pytest.raises((ValidationError, ValueError, AssertionError)):
        _validate(m1)

    # M2: Fabricated direct proprietary score without episodes_jsonl / task_ids / verifier_sha256.
    m2 = {
        **valid_report,
        "direct_proprietary_api": [
            {
                "model_id": "gpt-6-cyber",
                "direct_held_out_executed": True,
                "full_pass_at_1": 0.42,
            }
        ],
    }
    with pytest.raises((ValidationError, ValueError, AssertionError)):
        _validate(m2)

    # M3: Literature anchor missing citation_url OR falsely claiming direct_held_out_executed=True.
    m3_no_cite = {
        **valid_report,
        "published_literature_anchor": [
            {
                "model_id": "gpt-6-cyber",
                "benchmark_name": "SRE-Bench",
                "direct_held_out_executed": False,
            }
        ],
    }
    m3_bad_flag = {
        **valid_report,
        "published_literature_anchor": [
            {**valid_report["published_literature_anchor"][0], "direct_held_out_executed": True}
        ],
    }
    for bad in (m3_no_cite, m3_bad_flag):
        with pytest.raises((ValidationError, ValueError, AssertionError)):
            _validate(bad)

    # M4: Scope drift (missing x86-64 vertical scope) & floating alias masquerading as gpt-6-cyber.
    m4_scope = {**valid_report, "vertical_scope": ""}
    m4_alias = {
        **valid_report,
        "direct_proprietary_api": [
            {
                "model_id": "gpt-6-cyber",
                "resolved_model_id": "gpt-daybreak-red-latest",
                "direct_held_out_executed": True,
                "episodes_jsonl": str(valid_ep_file),
                "task_ids": [f"ho_{i}" for i in range(20)],
                "verifier_sha256": "b" * 64,
                "full_pass_at_1": 0.50,
            }
        ],
    }
    for bad in (m4_scope, m4_alias):
        with pytest.raises((ValidationError, ValueError, AssertionError)):
            _validate(bad)

    # M5: Open-weight direct score missing traceable episodes_jsonl / verifier_sha256 evidence.
    m5_open_no_ev = {
        **valid_report,
        "direct_local_open_weight": [
            {
                "model_id": "OBF-RED-MONSTER",
                "direct_held_out_executed": True,
                "task_ids": [f"ho_{i}" for i in range(20)],
                "full_pass_at_1": 0.85,
            }
        ],
    }
    with pytest.raises((ValidationError, ValueError, AssertionError)):
        _validate(m5_open_no_ev)


# ===========================================================================
# W12 — Production 3-Mode Heuristic Adversarial Toolchain End-to-End Flow
# ===========================================================================


def test_t4_w12_production_3mode_heuristic_adversarial_toolchain_workflow(
    e2e_verifier_client: TestClient,
    tmp_path: Path,
    e2e_tmp_leak_guard: Path,
) -> None:
    """W12: Full C8 3-mode ToolchainEngine (standard, re, 3-round boost/hybrid + boost_trace.json) & CLI."""
    _ = e2e_tmp_leak_guard
    tc_mod = require_module("obf_re_rl.toolchain")
    ToolchainEngine = require_attr(tc_mod, "ToolchainEngine")
    RERequest = require_attr(tc_mod, "RERequest")
    REResult = require_attr(tc_mod, "REResult")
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

    # Spy on vclient.sample_task so mock Red handlers always emit C matching the EXACT
    # materialized Task (whether ToolchainEngine uses perturbed or unperturbed SampleTaskRequest).
    sample_lock = threading.Lock()
    live_gt_by_task: dict[str, str] = {
        task.task_id: task.ground_truth_c_code,
        "__latest__": task.ground_truth_c_code,
    }
    live_tasks: dict[str, Any] = {task.task_id: task, "__latest__": task}
    active_mock_red_backends: list[MockInferenceBackend] = []
    orig_sample = vclient.sample_task

    def _wrapped_sample(req: SampleTaskRequest | None = None) -> Any:
        out = orig_sample(req)
        with sample_lock:
            live_gt_by_task[out.task.task_id] = out.task.ground_truth_c_code
            live_gt_by_task["__latest__"] = out.task.ground_truth_c_code
            live_tasks[out.task.task_id] = out.task
            live_tasks["__latest__"] = out.task
            for be in active_mock_red_backends:
                be.reference_solutions[out.task.task_id] = out.task.ground_truth_c_code
        return out

    vclient.sample_task = _wrapped_sample  # type: ignore[method-assign]

    pipe_2 = json.dumps(
        {
            "toolchain": "x86_64_clang18_obfpass",
            "pipeline_stage": "optimizer_last",
            "seed": 1201,
            "passes": [
                {"name": "mba_sub", "params": {"prob": 0.4, "depth": 1}},
                {"name": "const_enc", "params": {"prob": 0.5, "steps": 1}},
            ],
        }
    )
    pipe_4 = json.dumps(
        {
            "toolchain": "x86_64_clang18_obfpass",
            "pipeline_stage": "optimizer_last",
            "seed": 1202,
            "passes": [
                {"name": "bb_split", "region": "non_loop", "params": {"prob": 0.6}},
                {"name": "bcf", "region": "non_loop", "params": {"prob": 0.3, "junk": 3}},
                {"name": "cff", "params": {"prob": 1.0, "min_blocks": 2}},
                {"name": "const_enc", "params": {"prob": 0.5, "mode": "affine"}},
            ],
        }
    )
    pipe_7 = json.dumps(
        {
            "toolchain": "x86_64_clang18_obfpass",
            "pipeline_stage": "optimizer_last",
            "seed": 1203,
            "passes": [
                {"name": "bb_split", "region": "non_loop", "params": {"prob": 0.6}},
                {"name": "inst_sub", "params": {"prob": 0.4, "mode": "poly_mba"}},
                {"name": "stack_alias", "params": {"prob": 0.5, "slots": 8, "decoy_reads": 2}},
                {"name": "bcf", "region": "non_loop", "params": {"prob": 0.25, "junk": 3}},
                {"name": "cff", "params": {"prob": 1.0, "min_blocks": 2, "mba_state": 1}},
                {"name": "ind_br", "params": {"prob": 1.0, "key_per_edge": 1}},
                {"name": "const_enc", "params": {"prob": 0.5, "mode": "affine", "arg_mix": 1}},
            ],
        }
    )

    # -----------------------------------------------------------------------
    # Mode 2: Standard Obfuscation (0 Red calls enforced via tripwire backend!)
    # -----------------------------------------------------------------------
    std_blue_prompts: list[str] = []

    def _std_blue_fn(req: InferenceRequest, _idx: int) -> str:
        std_blue_prompts.append("\n".join(m.get("content", "") for m in req.messages) + (req.prompt or ""))
        return f"<obf_pipeline>{pipe_4}</obf_pipeline>"

    def _tripwire_red_fn(_req: InferenceRequest, _idx: int) -> str:
        raise AssertionError("C8 violation: Standard obfuscation mode MUST NOT invoke Red backend!")

    std_engine = ToolchainEngine(
        verifier=vclient,
        blue_backend=MockInferenceBackend(strategy="agentic", response_fn=_std_blue_fn),
        red_backend=MockInferenceBackend(strategy="agentic", response_fn=_tripwire_red_fn),
    )
    std_dir = tmp_path / "mode_standard"
    std_res = std_engine.obfuscate(
        ObfuscateRequest(task_id="miniz_adler32", mode="standard", output_dir=str(std_dir))
    )
    assert isinstance(std_res, ObfuscateResult)
    assert std_res.mode == "standard"
    assert std_res.red_attack_rounds == 0
    assert std_blue_prompts and "<cfg_profile>" in std_blue_prompts[0]
    assert std_res.selected_pipeline is not None
    std_so = getattr(std_res, "output_so_path", None) or getattr(std_res, "so_path", None)
    assert std_so and Path(std_so).is_file()

    # -----------------------------------------------------------------------
    # Mode 1: Standard Reverse Engineering (deobfuscate)
    # -----------------------------------------------------------------------
    re_red_backend = MockInferenceBackend(
        strategy="agentic_compact",
        reference_solutions={"miniz_adler32": live_gt_by_task["__latest__"]},
    )
    active_mock_red_backends.append(re_red_backend)
    re_engine = ToolchainEngine(
        verifier=vclient,
        red_backend=re_red_backend,
    )
    re_res = re_engine.deobfuscate(
        RERequest(
            task_id="miniz_adler32",
            pass_pipeline=std_res.selected_pipeline,
            output_dir=str(tmp_path / "mode_re"),
        )
    )
    assert isinstance(re_res, REResult)
    assert re_res.full_pass is True and re_res.compile_ok is True
    assert re_res.tests_total > 0 and re_res.tests_passed == re_res.tests_total
    assert re_res.compression_ratio >= 1.10
    assert re_res.turns >= 2 and re_res.compactions >= 1 and re_res.wall_sec > 0.0

    # -----------------------------------------------------------------------
    # Mode 3: 3-Round Boost / Hybrid Adversarial Tournament
    # -----------------------------------------------------------------------
    # Valid-schema SLA-failing candidate (1B: budget_exceeded) and empty collapse candidate (2B)
    # must be filtered out BEFORE start_red_session is ever called!
    sla_fail_1b = json.dumps(
        {
            "toolchain": "x86_64_clang18_obfpass",
            "pipeline_stage": "optimizer_last",
            "seed": 1291,
            "max_text_ratio": 1.01,
            "passes": [
                {"name": "bb_split", "params": {"prob": 1.0}},
                {"name": "bcf", "params": {"prob": 1.0, "junk": 12}},
                {"name": "cff", "params": {"prob": 1.0, "min_blocks": 2}},
            ],
        }
    )
    collapse_2b = json.dumps(
        {
            "toolchain": "x86_64_clang18_obfpass",
            "pipeline_stage": "optimizer_last",
            "seed": 1292,
            "passes": [],
        }
    )
    boost_prompts: list[str] = []
    # Round 3 places weak pipe_2 (seed=1201, cracked) BEFORE pipe_7 (seed=1203, total defeat)
    # so the tournament is deterministic under BOTH eager and lazy C8 intra-round early exit!
    blue_seq = [
        f"<obf_pipeline>{pipe_2}</obf_pipeline>",       # R1 Cand 1A: weak 2-pass (cracked)
        f"<obf_pipeline>{sla_fail_1b}</obf_pipeline>",  # R1 Cand 1B: SLA budget_exceeded (0 Red calls)
        f"<obf_pipeline>{pipe_4}</obf_pipeline>",       # R2 Cand 2A: 4-pass (partial match)
        f"<obf_pipeline>{collapse_2b}</obf_pipeline>",  # R2 Cand 2B: empty/collapse (0 Red calls)
        f"<obf_pipeline>{pipe_2}</obf_pipeline>",       # R3 Cand 3A: weak 2-pass (cracked)
        f"<obf_pipeline>{pipe_7}</obf_pipeline>",       # R3 Cand 3B: 7-pass (DEFEATS Red 0/69!)
    ]
    b_idx = {"n": 0}

    def _boost_blue_fn(req: InferenceRequest, _idx: int) -> str:
        boost_prompts.append("\n".join(m.get("content", "") for m in req.messages) + (req.prompt or ""))
        out = blue_seq[min(b_idx["n"], len(blue_seq) - 1)]
        b_idx["n"] += 1
        return out

    # Spy on vclient.start_red_session under a Lock so (a) rejected 1B/2B candidates cannot waste
    # Red sessions and (b) _boost_red_fn is 100% immune to async concurrency races!
    red_lock = threading.Lock()
    started_red_seeds: list[int | None] = []
    session_seed_map: dict[str, int | None] = {}
    session_attack_map: dict[str, int] = {}
    orig_start_red = vclient.start_red_session

    def _spy_start_red(req: StartRedSessionRequest) -> Any:
        pipe_obj = req.pass_pipeline or (
            req.blue_submission.pass_pipeline if req.blue_submission is not None else None
        )
        seed_val = pipe_obj.seed if pipe_obj is not None else None
        with red_lock:
            started_red_seeds.append(seed_val)
        resp = orig_start_red(req)
        with red_lock:
            session_seed_map[resp.session_id] = seed_val
        return resp

    vclient.start_red_session = _spy_start_red  # type: ignore[method-assign]

    def _boost_red_fn(req: InferenceRequest, _idx: int) -> str:
        n_tool = sum(1 for m in req.messages if "<tool_response" in m.get("content", ""))
        sid = str(req.metadata.get("session_id") or "")
        ep_key = sid or req.request_id.rsplit("-t", 1)[0]
        with red_lock:
            if ep_key not in session_attack_map:
                session_attack_map[ep_key] = len(session_attack_map) + 1
            attack_no = session_attack_map[ep_key]
            pipe_seed = session_seed_map.get(sid)
        if n_tool == 0:
            return '<tool_call>{"name": "inspect_binary", "arguments": {"mode": "summary"}}</tool_call>'
        with sample_lock:
            gt_c = live_gt_by_task.get(req.task_id) or live_gt_by_task["__latest__"]
            cur_task = live_tasks.get(req.task_id) or live_tasks["__latest__"]
        if pipe_seed == 1201 or (pipe_seed is None and attack_no in (1, 3)):
            cand = gt_c  # Cracks pipe_2 (1A & 3A)
        elif pipe_seed == 1202 or (pipe_seed is None and attack_no == 2):
            # Partial match on pipe_4 (2A): matches short buffers (buf_len <= 16), fails longer
            cand = gt_c.replace("{", "{\n    if (buf_len > 16) return 0UL;\n", 1)
        else:
            cand = (
                f"{cur_task.abi_header}\n"
                "mz_ulong target_fn(mz_ulong adler, const unsigned char *ptr, size_t buf_len) {\n"
                "    (void)adler; (void)ptr; (void)buf_len; return 0xdeadbeefUL;\n"
                "}\n"
            )
        return f'<tool_call>{json.dumps({"name": "submit_final_c", "arguments": {"c_code": cand}})}</tool_call>'

    boost_dir = tmp_path / "mode_boost"
    boost_engine = ToolchainEngine(
        verifier=vclient,
        blue_backend=MockInferenceBackend(strategy="agentic", response_fn=_boost_blue_fn),
        red_backend=MockInferenceBackend(strategy="agentic", response_fn=_boost_red_fn),
    )
    try:
        boost_res = boost_engine.obfuscate(
            ObfuscateRequest(
                task_id="miniz_adler32",
                mode="boost",
                boost_rounds=3,
                candidates_per_round=2,
                allow_hybrid_c_ir=True,
                output_dir=str(boost_dir),
            )
        )
    finally:
        vclient.start_red_session = orig_start_red  # type: ignore[method-assign]
        vclient.sample_task = orig_sample  # type: ignore[method-assign]

    assert isinstance(boost_res, ObfuscateResult)
    assert boost_res.rounds_executed == 3
    assert boost_res.red_defeated is True
    assert boost_res.best_round == 3
    # Selected pipeline MUST be Red-defeating pipe_7 (seed=1203, 7 passes), NOT cracked pipe_2!
    assert boost_res.selected_pipeline is not None
    assert boost_res.selected_pipeline.seed == 1203, (
        f"Expected Red-defeating pipe_7 (seed=1203), got seed={boost_res.selected_pipeline.seed}"
    )
    assert len(boost_res.selected_pipeline.passes) == 7
    assert {"ind_br", "stack_alias", "cff"} <= {p.name for p in boost_res.selected_pipeline.passes}
    # ZERO wasted Red sessions on SLA/collapse-rejected 1B (1291) & 2B (1292); 3..4 Red calls total.
    assert 1291 not in started_red_seeds and 1292 not in started_red_seeds, (
        f"Wasted Red session on SLA-rejected candidate: {started_red_seeds}"
    )
    assert 3 <= len(started_red_seeds) <= 4, f"Unexpected Red session count: {started_red_seeds}"
    assert 3 <= len(session_attack_map) <= 4
    # Round 2 and Round 3 Blue prompts received concrete heuristic Red critique from prior round!
    assert len(boost_prompts) >= 6
    assert any(k in boost_prompts[2].lower() for k in ("<boost_critique>", "red_full_pass", "weakness"))
    assert any(k in boost_prompts[4].lower() for k in ("<boost_critique>", "red_partial", "weakness"))

    boost_so = getattr(boost_res, "output_so_path", None) or getattr(boost_res, "so_path", None)
    assert boost_so and Path(boost_so).is_file()
    cur_task = live_tasks.get(task.task_id) or live_tasks["__latest__"]
    tsan = compile_and_run_tsan(
        cur_task.ground_truth_c_code,
        cur_task.abi_header,
        cur_task.driver_c_code,
        pass_pipeline=boost_res.selected_pipeline,
        num_threads=8,
        calls_per_thread=200,
    )
    assert tsan["ok"] is True and tsan["has_obf_sink"] is False and tsan["data_race_detected"] is False

    trace_path = boost_dir / "boost_trace.json"
    assert trace_path.is_file()
    trace_doc = json.loads(trace_path.read_text(encoding="utf-8"))
    for k in ("mode", "rounds_executed", "best_round", "selected_pipeline", "red_defeated", "boost_trace"):
        assert k in trace_doc
    for entry in trace_doc["boost_trace"]:
        BoostRoundTelemetry.model_validate(entry)

    # CLI subcommand registration: re / deobfuscate and obfuscate --mode standard|boost|hybrid --rounds
    parser = loop_mod.build_cli_parser()
    sub_names: set[str] = set()
    for act in parser._actions:
        if isinstance(getattr(act, "choices", None), dict):
            sub_names.update(act.choices.keys())
    assert ("re" in sub_names or "deobfuscate" in sub_names) and "obfuscate" in sub_names

    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT / "src")
    re_cmd = "re" if "re" in sub_names else "deobfuscate"
    for sub in (re_cmd, "obfuscate"):
        hp = subprocess.run(
            [sys.executable, "-m", "obf_re_rl.orchestrator.loop", sub, "--help"],
            cwd=REPO_ROOT,
            env=env,
            capture_output=True,
            text=True,
            timeout=20.0,
        )
        assert hp.returncode == 0, hp.stderr
    assert red_tools.get_red_sandbox().active_session_count() == 0
