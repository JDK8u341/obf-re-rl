"""Independent QA verification for the redesigned Real-World RE Workstation,
Time-Budgeted, Max-Context (64K-128K), Context-Compacting, Multi-Instance
Concurrent Agent Framework.

Covers:
1. Difficulty-aware wall-clock time budgets (`easy` 240s / `medium` 420s / `hard` 600s /
   `extreme` 900s), generous runaway safety nets (`max_steps=32`, `probe_budget=64`),
   and wall-clock `time_efficiency_shaper` reward scoring.
2. Live per-turn `[WORKSTATION CLOCK: ...]` + `[WORKSPACE: ...]` prompt headers,
   context utilization telemetry, `<60s` / `<25%` urgency warnings, and `compact_context`
   parsing across JSON / Qwen3-XML / Gemma-4 / Harmony formats.
3. Context compaction:
   - Explicit `compact_context` meta-tool (both `supports_system_role=True` and `False`).
   - Automatic dual-stage compaction (Stage-A lossless observation pruning + Stage-B
     live LLM summarization fold at `compact_trigger_ratio`), proving >50% token
     reduction while preserving `abi.h`, `notes.md`/`draft.c` status, best draft, and clock.
4. `BestDraftTracker` ranking against real `red_tools.py` `compile_and_check_c` payloads
   and grace-period (+30s) auto-submit of the best verified `draft.c` on timeout.
5. Single-GPU multi-instance `vllm serve` packing (`instances_per_gpu=2` with disjoint
   ports & split `gpu_memory_utilization`, Blackwell G4 BF16 KV guard) + 64K-128K open
   context YAML configs (`default_g4.yaml`, `default_a100.yaml`, `default_l4.yaml`, etc.).
6. LIVE hardened `--network none` local Docker verifier E2E tests:
   - Persistent `notes.md` & `draft.c` across `run_python_analysis`, `compile_and_check_c`
     (real `clang -O2` diagnostics + concrete counterexample diffs vs `libobf.so`), and
     `inspect_binary(mode="notes"|"draft")` with seccomp-bpf isolation intact.
   - Live wall-clock expiration rejection + `+30s` grace-window `/submit` acceptance.
   - 14 concurrent async agent episodes (`7 tasks x n=2`) running in parallel against the
     live `--network none` UDS Docker verifier, proving true non-blocking concurrency and
     zero leaked temp session directories.
   - Live Docker E2E grace-period auto-submit of verified `draft.c` and explicit
     `compact_context` episode completion.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import subprocess
import sys
import threading
import time
from collections.abc import Iterator
from pathlib import Path

import httpx
import pytest
from pydantic import ValidationError

from obf_re_rl.cloud.colab_backend import ColabInferenceBackend
from obf_re_rl.cloud.mock_backend import MockInferenceBackend
from obf_re_rl.cloud.openai_compat import OpenAICompatBackend
from obf_re_rl.cloud.remote_worker.serve_vllm import (
    plan_single_gpu_instances,
    recommend_context_and_concurrency,
)
from obf_re_rl.orchestrator.agent_harness import (
    AgentContextManager,
    AgentEpisodeSpec,
    AsyncInferenceDispatcher,
    AsyncREAgentRunner,
    AsyncVerifierClient,
    BestDraftTracker,
)
from obf_re_rl.orchestrator.config import load_config
from obf_re_rl.orchestrator.loop import EpisodeOrchestrator, VerifierClient
from obf_re_rl.orchestrator.prompts import (
    COMPACT_CONTEXT_TOOL_NAME,
    build_agentic_red_messages,
    estimate_messages_tokens,
    format_agent_status_header,
    parse_tool_call,
)
from obf_re_rl.protocol import (
    DEFAULT_RED_MAX_STEPS,
    DEFAULT_RED_PROBE_BUDGET,
    DEFAULT_RED_SUBMIT_GRACE_SEC,
    DEFAULT_TIME_BUDGET_POLICY,
    EpisodeRecord,
    HardwareProfile,
    InferenceRequest,
    ModelSpec,
    ObfPassStep,
    PassPipelineSpec,
    PerturbationSpec,
    RedToolCallRequest,
    RedToolCallResponse,
    RewardBreakdown,
    SampleTaskRequest,
    StartRedSessionRequest,
    StartRedSessionResponse,
    StaticMetrics,
    SubmitRedSessionRequest,
    TargetFunctionSpec,
    TimeBudgetPolicy,
    VerificationResult,
    VerifyDeobfuscationResponse,
    estimate_task_time_budget,
)
from obf_re_rl.registry import REWARD_METRIC_REGISTRY
from obf_re_rl.verifier.red_tools import RedReToolSandbox, RedSession
from obf_re_rl.verifier.scoring import MetricContext, metric_time_efficiency, red_solo_reward

REPO_ROOT = Path(__file__).resolve().parent.parent
SERVE_VLLM_SCRIPT = REPO_ROOT / "src" / "obf_re_rl" / "cloud" / "remote_worker" / "serve_vllm.py"
DOCKER_IMAGE = os.environ.get("OBF_RE_RL_VERIFIER_IMAGE", "obf-re-rl-verifier:latest")

ALL_SEVEN_CORPUS_TASKS: tuple[str, ...] = (
    "miniz_adler32",
    "siphash_2_4",
    "cjson_parse_hex4",
    "cjson_utf16_literal_to_utf8",
    "pico_is_complete",
    "pico_parse_http_version",
    "tinyaes_mixcolumns",
)


def _docker_ready() -> bool:
    try:
        p1 = subprocess.run(["docker", "info"], capture_output=True, text=True, timeout=10)
        if p1.returncode != 0:
            return False
        p2 = subprocess.run(
            ["docker", "image", "inspect", DOCKER_IMAGE],
            capture_output=True,
            text=True,
            timeout=10,
        )
        return p2.returncode == 0
    except OSError:
        return False


def _docker_list_red_sessions(container_name: str) -> list[str]:
    proc = subprocess.run(
        [
            "docker",
            "exec",
            container_name,
            "python3",
            "-c",
            "import glob, json; print(json.dumps(sorted(glob.glob('/tmp/red_sess_*'))))",
        ],
        capture_output=True,
        text=True,
        timeout=15,
        check=True,
    )
    return list(json.loads(proc.stdout.strip()))


@pytest.fixture(scope="module")
def airgapped_workstation_verifier(
    tmp_path_factory: pytest.TempPathFactory,
) -> Iterator[tuple[str, str]]:
    """Run ONE hardened offline (`--network none`, `--read-only`, `--cap-drop ALL`) UDS verifier."""
    if not _docker_ready():
        pytest.skip(f"Docker or image {DOCKER_IMAGE!r} not available")

    sock_dir = tmp_path_factory.mktemp("workstation_uds")
    sock_dir.chmod(0o777)
    sock_path = sock_dir / "verifier.sock"
    cname = f"obf-re-rl-workstation-qa-{os.getpid()}"
    cmd = [
        "docker",
        "run",
        "-d",
        "--rm",
        "--name",
        cname,
        "--network",
        "none",
        "--read-only",
        "--cap-drop",
        "ALL",
        "--security-opt",
        "no-new-privileges:true",
        "--tmpfs",
        "/tmp:rw,exec,nosuid,size=1g,mode=1777",
        "-v",
        f"{sock_dir}:/run/verifier",
        "-e",
        "OBF_RE_RL_UDS=/run/verifier/verifier.sock",
        "-e",
        "OBF_RE_RL_OFFLINE=1",
        DOCKER_IMAGE,
        "serve",
    ]
    subprocess.run(cmd, check=True, capture_output=True, text=True)
    try:
        deadline = time.monotonic() + 30.0
        ready = False
        while time.monotonic() < deadline:
            if sock_path.exists():
                try:
                    with VerifierClient(uds_path=str(sock_path), timeout_sec=10.0) as vc:
                        if vc.health().status == "ok":
                            ready = True
                            break
                except Exception:
                    pass
            time.sleep(0.3)
        if not ready:
            logs = subprocess.run(["docker", "logs", cname], capture_output=True, text=True).stdout
            raise RuntimeError(f"Air-gapped UDS verifier failed readiness:\n{logs}")
        yield str(sock_path), cname
    finally:
        subprocess.run(["docker", "rm", "-f", cname], capture_output=True, text=True)


# ---------------------------------------------------------------------------
# 1. Difficulty-Aware Time Budgets, Protocol Contracts, & Time Efficiency
# ---------------------------------------------------------------------------


def test_time_budget_policy_auto_tiering_protocol_and_scoring(
    sample_target_task: TargetFunctionSpec,
) -> None:
    # Generous runaway safety nets — no legacy 4-step or 8-probe toy limits!
    assert DEFAULT_RED_MAX_STEPS == 32
    assert DEFAULT_RED_PROBE_BUDGET == 64
    assert DEFAULT_RED_SUBMIT_GRACE_SEC == 30.0

    assert DEFAULT_TIME_BUDGET_POLICY.easy_sec == 240.0
    assert DEFAULT_TIME_BUDGET_POLICY.medium_sec == 420.0
    assert DEFAULT_TIME_BUDGET_POLICY.hard_sec == 600.0
    assert DEFAULT_TIME_BUDGET_POLICY.extreme_sec == 900.0

    # Auto-tiering across easy / medium / hard / extreme binary complexities
    assert estimate_task_time_budget(disasm_lines=60, text_bytes=200, cfg_blocks=5) == ("easy", 240.0)
    assert estimate_task_time_budget(disasm_lines=320, text_bytes=1200, cfg_blocks=30) == ("medium", 420.0)
    assert estimate_task_time_budget(disasm_lines=1051, text_bytes=4800, cfg_blocks=110) == ("hard", 600.0)
    assert estimate_task_time_budget(disasm_lines=2200, text_bytes=12000, cfg_blocks=250) == ("extreme", 900.0)
    # High obfuscation expansion bumps medium -> hard
    assert estimate_task_time_budget(disasm_lines=200, text_bytes=1000, cfg_blocks=20, size_ratio=4.0) == (
        "hard",
        600.0,
    )

    # Explicit overrides & custom policy
    assert estimate_task_time_budget(
        disasm_lines=50, explicit_difficulty="hard"
    ) == ("hard", 600.0)
    assert estimate_task_time_budget(
        disasm_lines=50, explicit_time_budget_sec=180.0
    ) == ("easy", 180.0)
    custom_pol = TimeBudgetPolicy(easy_sec=120.0, medium_sec=300.0, hard_sec=500.0, extreme_sec=800.0)
    assert estimate_task_time_budget(disasm_lines=40, policy=custom_pol) == ("easy", 120.0)

    # Protocol defaults, remaining_sec auto-sync, and extra="forbid"
    start_req = StartRedSessionRequest(task=sample_target_task)
    assert start_req.max_steps == 32
    assert start_req.probe_budget == 64
    assert start_req.submit_grace_sec == 30.0
    with pytest.raises(ValidationError):
        StartRedSessionRequest(task=sample_target_task, unknown_field=1)  # type: ignore[call-arg]

    start_resp = StartRedSessionResponse(
        session_id="s1",
        task_id=sample_target_task.task_id,
        abi_header=sample_target_task.abi_header,
        difficulty_tier="hard",
        time_budget_sec=600.0,
        elapsed_sec=12.5,
    )
    assert start_resp.remaining_sec == pytest.approx(587.5)
    assert start_resp.workspace_files == ["abi.h", "libobf.so"]

    ep = EpisodeRecord(
        episode_id="ep-tb",
        mode="agentic_probe_red",
        task=sample_target_task,
        difficulty_tier="hard",
        time_budget_sec=600.0,
        elapsed_sec=125.0,
        remaining_sec=475.0,
        compaction_count=2,
        compaction_events=[{"stage": "stage_a_prune", "tokens_saved": 4000}],
        auto_submitted=True,
    )
    assert ep.compaction_count == 2 and ep.auto_submitted is True

    # Wall-clock time_efficiency_shaper rewards faster completion without penalizing helpful tool calls!
    assert "time_efficiency_shaper" in REWARD_METRIC_REGISTRY
    orig_m = StaticMetrics(text_bytes=120, instruction_count=30, basic_block_count=4)
    obf_m = StaticMetrics(text_bytes=600, instruction_count=160, basic_block_count=24)
    cand_m = StaticMetrics(text_bytes=125, instruction_count=32, basic_block_count=4)

    fast_mc = MetricContext(orig_m, cand_m, obf_m, tool_steps=6, tool_cost=2.0, elapsed_sec=60.0, time_budget_sec=420.0)
    slow_mc = MetricContext(orig_m, cand_m, obf_m, tool_steps=1, tool_cost=0.15, elapsed_sec=360.0, time_budget_sec=420.0)
    assert metric_time_efficiency(fast_mc) > metric_time_efficiency(slow_mc)

    v_many_tools = VerificationResult(
        task_id=sample_target_task.task_id,
        stage="deobfuscation",
        passed=True,
        compiled=True,
        sanitizer_passed=True,
        functional_equivalence=True,
        tests_passed=16,
        tests_total=16,
        orig_metrics=orig_m,
        candidate_metrics=cand_m,
        obf_baseline_metrics=obf_m,
        compression_ratio=4.8,
        tool_steps=8,
        tool_cost=2.4,
        difficulty_tier="medium",
        time_budget_sec=420.0,
        elapsed_sec=100.0,
    )
    v_few_tools = v_many_tools.model_copy(update={"tool_steps": 1, "tool_cost": 0.15})
    r_many = red_solo_reward(v_many_tools)
    r_few = red_solo_reward(v_few_tools)
    # Helpful tool calls within the same wall-clock time incur ZERO reward penalty!
    assert r_many.total_reward == pytest.approx(r_few.total_reward, abs=1e-6)
    assert r_many.components["time_efficiency"] == pytest.approx(r_few.components["time_efficiency"], abs=1e-6)

    v_slower = v_many_tools.model_copy(update={"elapsed_sec": 350.0})
    assert red_solo_reward(v_many_tools).total_reward > red_solo_reward(v_slower).total_reward


# ---------------------------------------------------------------------------
# 2. Live Per-Turn Clock Headers, Urgency Warnings, & `compact_context` Parsing
# ---------------------------------------------------------------------------


def test_live_workstation_clock_headers_urgency_and_compact_context_parsing(
    sample_target_task: TargetFunctionSpec,
) -> None:
    normal_hdr = format_agent_status_header(
        remaining_sec=312.0,
        time_budget_sec=420.0,
        difficulty_tier="medium",
        context_tokens_used=18420,
        max_context_tokens=131072,
        turn_index=4,
        remaining_probes=60,
        probe_budget=64,
        workspace_files=["abi.h", "draft.c", "libobf.so", "notes.md"],
        best_draft_status="compiles=yes, local_diff=3/3 match",
    )
    assert "[WORKSTATION CLOCK:" in normal_hdr
    assert "remaining 312s / 420s (74% left)" in normal_hdr
    assert "Difficulty: MEDIUM" in normal_hdr
    assert "Context: 18,420 / 131,072 tok (14%)" in normal_hdr
    assert "Turn 4" in normal_hdr
    assert "Probes left: 60/64" in normal_hdr
    assert "[WORKSPACE:" in normal_hdr
    assert "notes.md" in normal_hdr and "draft.c" in normal_hdr
    assert "Best draft: compiles=yes, local_diff=3/3 match" in normal_hdr
    assert "URGENT:" not in normal_hdr
    assert "CONTEXT NOTICE:" not in normal_hdr

    # <60s urgency trigger
    urgent_sec_hdr = format_agent_status_header(
        remaining_sec=45.0,
        time_budget_sec=420.0,
        difficulty_tier="medium",
    )
    assert "URGENT: <60s remaining!" in urgent_sec_hdr
    assert "submit_final_c" in urgent_sec_hdr

    # <25% urgency trigger even when >60s remain (e.g. 110s / 600s = 18%)
    urgent_pct_hdr = format_agent_status_header(
        remaining_sec=110.0,
        time_budget_sec=600.0,
        difficulty_tier="hard",
    )
    assert "URGENT:" in urgent_pct_hdr
    assert "18% left" in urgent_pct_hdr
    assert "submit_final_c" in urgent_pct_hdr

    # Grace-window expiration urgency
    grace_hdr = format_agent_status_header(
        remaining_sec=0.0,
        time_budget_sec=240.0,
        in_grace_window=True,
    )
    assert "URGENT:" in grace_hdr
    assert "grace submit window active" in grace_hdr

    # Context pressure notice (>= 65%)
    ctx_hdr = format_agent_status_header(
        remaining_sec=350.0,
        time_budget_sec=420.0,
        context_tokens_used=95000,
        max_context_tokens=131072,
    )
    assert "CONTEXT NOTICE:" in ctx_hdr
    assert "compact_context" in ctx_hdr

    # compact_context parsing across JSON, Qwen3-XML, Gemma-4, Harmony, and alias normalization
    tc_json = parse_tool_call(
        '<tool_call>{"name": "compact_context", "arguments": {'
        '"working_memory_summary": "Found XOR 0x7f4a7c15", '
        '"confirmed_facts": ["shift=5", "mult=0x85ebca6b"], '
        '"next_hypothesis": "compile draft"}}</tool_call>'
    )
    assert tc_json is not None
    assert tc_json.name == COMPACT_CONTEXT_TOOL_NAME
    assert tc_json.arguments["working_memory_summary"] == "Found XOR 0x7f4a7c15"
    assert tc_json.arguments["confirmed_facts"] == ["shift=5", "mult=0x85ebca6b"]
    assert tc_json.arguments["next_hypothesis"] == "compile draft"

    tc_xml = parse_tool_call(
        "<tool_call><function=compact_context>"
        "<parameter=working_memory_summary>XML fold</parameter>"
        '<parameter=confirmed_facts>["c1", "c2"]</parameter>'
        "<parameter=next_hypothesis>verify</parameter>"
        "</function></tool_call>"
    )
    assert tc_xml is not None and tc_xml.name == COMPACT_CONTEXT_TOOL_NAME
    assert tc_xml.arguments["confirmed_facts"] == ["c1", "c2"]

    tc_g4 = parse_tool_call(
        '<|call:compact_context{working_memory_summary:<|"|>G4 fold<|"|>,next_hypothesis:<|"|>submit<|"|>} <call|>'
    )
    assert tc_g4 is not None and tc_g4.name == COMPACT_CONTEXT_TOOL_NAME
    assert tc_g4.arguments["working_memory_summary"] == "G4 fold"

    tc_harm = parse_tool_call(
        '<|channel|>commentary to=functions.compact_memory <|constrain|>json'
        '<|message|>{"summary": "Harmony fold", "facts": "only_one", "next_step": "done"}<|call|>'
    )
    assert tc_harm is not None and tc_harm.name == COMPACT_CONTEXT_TOOL_NAME
    assert tc_harm.arguments["working_memory_summary"] == "Harmony fold"
    assert tc_harm.arguments["confirmed_facts"] == ["only_one"]
    assert tc_harm.arguments["next_hypothesis"] == "done"

    # Initial agentic prompt includes clock, workspace, compact_context, and zero source leakage
    sess = StartRedSessionResponse(
        session_id="sess-hdr",
        task_id=sample_target_task.task_id,
        abi_header=sample_target_task.abi_header,
        difficulty_tier="hard",
        time_budget_sec=600.0,
        max_steps=32,
        probe_budget=64,
        initial_summary="stripped libobf.so (hard)",
    )
    for strat in ("qwen3", "qwen3_coder", "deepseek_r1", "gemma4", "gpt_oss"):
        mspec = ModelSpec(
            model_id=f"org/{strat}",
            prompt_strategy=strat,
            max_model_len=65536,
            supports_thinking=True,
        )
        msgs = build_agentic_red_messages(
            sample_target_task, sess, mspec, max_context_tokens=65536
        )
        joined = "\n".join(m["content"] for m in msgs)
        assert "[WORKSTATION CLOCK:" in joined
        assert "600s" in joined
        assert "65,536 tok" in joined
        assert "compact_context" in joined
        assert "notes.md" in joined and "draft.c" in joined
        assert "0x9e3779b9u" not in joined  # anti-leakage!


# ---------------------------------------------------------------------------
# 3. BestDraftTracker + Explicit & Automatic Dual-Stage Context Compaction
# ---------------------------------------------------------------------------


def test_best_draft_tracker_ranks_real_red_tools_compile_outputs() -> None:
    """Verify BestDraftTracker parses exact JSON keys from `verifier/red_tools.py`."""
    tracker = BestDraftTracker()

    # Turn 1: real red_tools.py payload with 2/3 matched ("cases", "matched", "total_checked")
    resp_2of3 = RedToolCallResponse(
        session_id="s1",
        tool_name="compile_and_check_c",
        ok=True,
        output=json.dumps(
            {
                "compiled": True,
                "anti_cheat_passed": True,
                "compiler_warnings": "",
                "matched": 2,
                "total_checked": 3,
                "all_matched": False,
                "diff_summary": "2/3 match — Mismatch on input #2",
                "mismatch_summaries": ["Mismatch on input #2: libobf returned 0xaa, your draft returned 0xbb"],
                "compression_ratio": 2.4,
                "saved_to": "draft.c",
                "cases": [
                    {"index": 0, "matched": True},
                    {"index": 1, "matched": True},
                    {"index": 2, "matched": False},
                ],
            }
        ),
        best_draft_status="compiles=yes, local_diff=2/3 match, text=40B (2.40x)",
    )
    tracker.update_from_compile_check("uint32_t target_fn(uint32_t x, uint32_t y) { return x + y; }", resp_2of3, turn_index=1)
    assert tracker.compiled is True
    assert tracker.matched_count == 2
    assert tracker.total_probes == 3
    assert tracker.all_matched is False
    assert "2/3 match" in tracker.status_summary()

    # Turn 2: worse 0/3 compiling draft MUST NOT overwrite Turn 1's 2/3 draft!
    resp_0of3 = RedToolCallResponse(
        session_id="s1",
        tool_name="compile_and_check_c",
        ok=True,
        output=json.dumps(
            {
                "compiled": True,
                "anti_cheat_passed": True,
                "matched": 0,
                "total_checked": 3,
                "all_matched": False,
                "compression_ratio": 3.0,
                "cases": [
                    {"index": 0, "matched": False},
                    {"index": 1, "matched": False},
                    {"index": 2, "matched": False},
                ],
            }
        ),
    )
    tracker.update_from_compile_check("uint32_t target_fn(uint32_t x, uint32_t y) { return 0; }", resp_0of3, turn_index=2)
    assert tracker.matched_count == 2
    assert "return x + y" in tracker.c_code

    # Turn 3: anti-cheat artifact violation (compiled=True, anti_cheat_passed=False, ok=False) MUST NOT overwrite!
    resp_cheat = RedToolCallResponse(
        session_id="s1",
        tool_name="compile_and_check_c",
        ok=False,
        output=json.dumps({"compiled": True, "anti_cheat_passed": False, "violations": ["rodata_bloat"]}),
        error="anti_cheat artifact violation: rodata_bloat",
    )
    tracker.update_from_compile_check("uint32_t target_fn(uint32_t x, uint32_t y) { /* cheat */ return 1; }", resp_cheat, turn_index=3)
    assert "return x + y" in tracker.c_code

    # Turn 4: 3/3 all_matched draft DOES overwrite Turn 1!
    resp_3of3 = RedToolCallResponse(
        session_id="s1",
        tool_name="compile_and_check_c",
        ok=True,
        output=json.dumps(
            {
                "compiled": True,
                "anti_cheat_passed": True,
                "matched": 3,
                "total_checked": 3,
                "all_matched": True,
                "compression_ratio": 2.6,
                "cases": [
                    {"index": 0, "matched": True},
                    {"index": 1, "matched": True},
                    {"index": 2, "matched": True},
                ],
            }
        ),
    )
    good_code = "uint32_t target_fn(uint32_t x, uint32_t y) { return (x ^ 0x7f4a7c15u); }"
    tracker.update_from_compile_check(good_code, resp_3of3, turn_index=4)
    assert tracker.compiled is True and tracker.all_matched is True
    assert tracker.matched_count == 3 and tracker.total_probes == 3
    assert tracker.c_code == good_code
    assert "3/3 match" in tracker.status_summary()

    # Turn 5: compile error MUST NOT overwrite Turn 4!
    resp_err = RedToolCallResponse(
        session_id="s1",
        tool_name="compile_and_check_c",
        ok=False,
        output=json.dumps({"compiled": False, "compiler_stderr": "error: expected ';'"}),
        error="compile failed",
    )
    tracker.update_from_compile_check("broken {{{", resp_err, turn_index=5)
    assert tracker.c_code == good_code and tracker.all_matched is True


@pytest.mark.parametrize("strategy_name,supports_sys", [("qwen3", True), ("deepseek_r1", False), ("gemma4", False)])
def test_explicit_compact_context_reduces_tokens_and_preserves_state(
    sample_target_task: TargetFunctionSpec,
    strategy_name: str,
    supports_sys: bool,
) -> None:
    mspec = ModelSpec(
        model_id=f"org/{strategy_name}",
        prompt_strategy=strategy_name,
        max_model_len=65536,
        supports_thinking=True,
    )
    sess = StartRedSessionResponse(
        session_id="sess-comp",
        task_id=sample_target_task.task_id,
        abi_header=sample_target_task.abi_header,
        difficulty_tier="medium",
        time_budget_sec=420.0,
        initial_summary="Target synthetic_mix32 (.text=420B)",
    )
    init_msgs = build_agentic_red_messages(sample_target_task, sess, mspec, max_context_tokens=65536)
    ctx = AgentContextManager(
        initial_messages=init_msgs,
        abi_header=sample_target_task.abi_header,
        initial_summary=sess.initial_summary,
        exported_symbol=sample_target_task.exported_symbol,
        task_id=sample_target_task.task_id,
        max_context_tokens=65536,
        supports_system_role=supports_sys,
        workspace_files=["abi.h", "draft.c", "libobf.so", "notes.md"],
    )
    ctx.notes_md = "Confirmed XOR key 0x7f4a7c15 and shift << 5."
    ctx.best_draft.c_code = sample_target_task.ground_truth_c_code
    ctx.best_draft.compiled = True
    ctx.best_draft.all_matched = True
    ctx.best_draft.matched_count = 3
    ctx.best_draft.total_probes = 3
    ctx.best_draft.last_check_report = "compiled=True, all_matched=True, local_diff=3/3"

    # Simulate 4 bulky RE turns (~10K tokens of raw disassembly/stdout)
    bulky_disasm = "\n".join(f"  {0x1000 + i * 4:04x}: xor eax, 0x{i:08x} ; verbose disasm line" for i in range(450))
    for i in range(1, 5):
        ctx.append_assistant_turn(
            f'<tool_call>{{"name": "inspect_binary", "arguments": {{"mode": "disasm", "offset": {i * 100}}}}}</tool_call>',
            turn_index=i,
        )
        ctx.append_tool_observation(
            "inspect_binary",
            f'<tool_response name="inspect_binary">\n{json.dumps({"tool_name": "inspect_binary", "ok": True, "output": bulky_disasm})}\n</tool_response>',
            turn_index=i,
        )

    tokens_before = ctx.estimated_tokens()
    assert tokens_before > 4000

    ack, event = ctx.apply_agent_compact_context(
        {
            "working_memory_summary": "Recovered full mix32 formula from disassembly.",
            "confirmed_facts": ["xor_const=0x7f4a7c15u", "shift=5", "mult=0x85ebca6bu"],
            "failed_hypotheses": ["shift=3 (wrong, that was upstream)"],
            "next_hypothesis": "Call submit_final_c with verified draft.c.",
        },
        remaining_sec=285.0,
        time_budget_sec=420.0,
        difficulty_tier="medium",
        turn_index=6,
        remaining_probes=62,
        probe_budget=64,
    )

    tokens_after = ctx.estimated_tokens()
    assert tokens_after < int(0.5 * tokens_before), (
        f"Expected >50% token reduction, got {tokens_before} -> {tokens_after}"
    )
    assert event["reduction_pct"] > 50.0
    assert ctx.compaction_count == 1
    assert len(ctx.trajectory_segments) == 2

    # Role alternation must remain valid for strict Jinja chat templates
    roles = [m["role"] for m in ctx.messages]
    if supports_sys:
        assert roles == ["system", "user"]
    else:
        assert roles == ["user"]

    joined = "\n".join(m["content"] for m in ctx.messages)
    assert "<compacted_working_memory" in joined
    assert "[WORKSTATION CLOCK:" in joined
    assert "remaining 285s / 420s" in joined
    assert "uint32_t target_fn(uint32_t x, uint32_t y);" in joined  # pinned abi.h
    assert "notes.md" in joined and "draft.c" in joined
    assert "Confirmed XOR key 0x7f4a7c15" in joined  # notes.md preserved
    assert "0x7f4a7c15u" in joined  # draft.c & facts preserved
    assert "shift=3 (wrong, that was upstream)" in joined  # failed hypotheses preserved
    assert "<tool_call>" in joined and "submit_final_c" in joined  # tool schema intact even without system role!
    assert "-> 0 tok" not in joined
    assert "Context compacted (#1)" in ack


class _MockVerifierStub:
    """In-process deterministic verifier stub for fast 0-CU AsyncREAgentRunner tests."""

    _owns_client = False

    def __init__(
        self,
        task: TargetFunctionSpec,
        *,
        bulky_tool_output_chars: int = 0,
        time_budget_sec: float = 420.0,
        difficulty_tier: str = "medium",
    ) -> None:
        self.task = task
        self.bulky_tool_output_chars = bulky_tool_output_chars
        self.time_budget_sec = time_budget_sec
        self.difficulty_tier = difficulty_tier
        self.step_by_sess: dict[str, int] = {}
        self.ws_by_sess: dict[str, list[str]] = {}
        self.submitted_requests: list[SubmitRedSessionRequest] = []
        self.started_requests: list[StartRedSessionRequest] = []

    def start_red_session(self, request: StartRedSessionRequest) -> StartRedSessionResponse:
        self.started_requests.append(request)
        sid = f"mock-sess-{len(self.started_requests)}"
        self.step_by_sess[sid] = 0
        self.ws_by_sess[sid] = ["abi.h", "libobf.so"]
        eff_budget = float(request.time_budget_sec or self.time_budget_sec)
        eff_tier = request.difficulty_tier or self.difficulty_tier
        return StartRedSessionResponse(
            session_id=sid,
            task_id=request.task.task_id,
            abi_header=request.task.abi_header,
            available_tools=[
                "inspect_binary",
                "run_python_analysis",
                "probe_emulate",
                "compile_and_check_c",
                "submit_final_c",
            ],
            max_steps=request.max_steps,
            probe_budget=request.probe_budget,
            difficulty_tier=eff_tier,  # type: ignore[arg-type]
            time_budget_sec=eff_budget,
            submit_grace_sec=request.submit_grace_sec,
            workspace_files=list(self.ws_by_sess[sid]),
            initial_summary=f"Target {request.task.task_id} stripped libobf.so",
        )

    def call_red_tool(self, request: RedToolCallRequest) -> RedToolCallResponse:
        sid = request.session_id
        step = self.step_by_sess.get(sid, 0) + 1
        self.step_by_sess[sid] = step
        ws = self.ws_by_sess.setdefault(sid, ["abi.h", "libobf.so"])
        best_status = ""
        if request.tool_name == "run_python_analysis":
            if "notes.md" not in ws:
                ws.append("notes.md")
            body = "z3_ok: True\n"
            if self.bulky_tool_output_chars > 0:
                body += "\n".join(
                    f"trace[{i:04d}]: rax=0x{i * 31337:08x} rdi=0x{i:04x}"
                    for i in range(self.bulky_tool_output_chars // 40)
                )
        elif request.tool_name == "compile_and_check_c":
            if "draft.c" not in ws:
                ws.append("draft.c")
            best_status = "compiles=yes, local_diff=3/3 match, text=32B (2.50x)"
            body = json.dumps(
                {
                    "compiled": True,
                    "anti_cheat_passed": True,
                    "compiler_warnings": "",
                    "matched": 3,
                    "total_checked": 3,
                    "all_matched": True,
                    "diff_summary": "3/3 match",
                    "mismatch_summaries": [],
                    "compression_ratio": 2.5,
                    "saved_to": "draft.c",
                    "cases": [
                        {"index": 0, "matched": True},
                        {"index": 1, "matched": True},
                        {"index": 2, "matched": True},
                    ],
                }
            )
        elif request.tool_name == "inspect_binary" and request.arguments.get("mode") == "notes":
            body = "# RE Notes\nConfirmed XOR=0x7f4a7c15u, shift=5\n"
        else:
            body = "# disasm\n0x1100: xor edi, 0x7f4a7c15\n"
            if self.bulky_tool_output_chars > 0:
                body += "\n".join(
                    f"  {0x1100 + i * 4:04x}: mov eax, 0x{i:08x} ; bulky line {i}"
                    for i in range(self.bulky_tool_output_chars // 45)
                )
        return RedToolCallResponse(
            session_id=sid,
            tool_name=request.tool_name,
            ok=True,
            output=body,
            step_index=step,
            remaining_steps=max(0, 32 - step),
            remaining_probes=64,
            difficulty_tier=self.difficulty_tier,  # type: ignore[arg-type]
            time_budget_sec=self.time_budget_sec,
            elapsed_sec=float(step),
            remaining_sec=max(0.0, self.time_budget_sec - step),
            workspace_files=sorted(ws),
            best_draft_status=best_status,
            tool_cost=0.15,
        )

    def submit_red_session(self, request: SubmitRedSessionRequest) -> VerifyDeobfuscationResponse:
        self.submitted_requests.append(request)
        passed = "0x7f4a7c15" in request.recovered_c_code
        ver = VerificationResult(
            task_id=self.task.task_id,
            stage="deobfuscation",
            passed=passed,
            compiled=passed,
            sanitizer_passed=passed,
            functional_equivalence=passed,
            tests_passed=16 if passed else 0,
            tests_total=16,
            difficulty_tier=self.difficulty_tier,  # type: ignore[arg-type]
            time_budget_sec=self.time_budget_sec,
            elapsed_sec=1.5,
            remaining_sec=max(0.0, self.time_budget_sec - 1.5),
            compaction_count=request.compaction_count,
        )
        rew = RewardBreakdown(
            role="red",
            total_reward=0.95 if passed else -1.0,
            sla_passed=passed,
            functional_score=1.0 if passed else 0.0,
        )
        return VerifyDeobfuscationResponse(verification=ver, red_reward=rew)


def test_automatic_dual_stage_compaction_stage_a_and_stage_b_e2e(
    configs_dir: Path,
    sample_target_task: TargetFunctionSpec,
) -> None:
    """Prove automatic Stage-A observation pruning + Stage-B LLM summary fold at trigger ratio."""
    cfg = load_config(
        configs_dir / "default_g4.yaml",
        overrides={
            "backend": "mock",
            "agentic.enable_context_compaction": True,
            "agentic.compact_trigger_ratio": 0.70,
            "agentic.compact_stage_b_ratio": 0.50,
            "agentic.compact_keep_recent_turns": 1,
            "agentic.max_tool_output_chars": 16384,
            "agentic.max_steps": 12,
        },
    )
    stub = _MockVerifierStub(sample_target_task, bulky_tool_output_chars=6500, time_budget_sec=420.0)
    seen_prompts: list[tuple[int, int, str]] = []
    fold_calls: list[InferenceRequest] = []

    def scripted_llm(req: InferenceRequest, _idx: int) -> str:
        turn = int(req.metadata.get("turn_index", 0))
        joined = "\n".join(m["content"] for m in req.messages)
        seen_prompts.append((turn, estimate_messages_tokens(req.messages), joined))
        if turn == 0:
            return '<tool_call>{"name": "inspect_binary", "arguments": {"mode": "disasm"}}</tool_call>'
        if turn == 1:
            return '<tool_call>{"name": "run_python_analysis", "arguments": {"script": "print(1)"}}</tool_call>'
        if turn == 2:
            return (
                '<tool_call>{"name": "compile_and_check_c", "arguments": {"c_code": '
                + json.dumps(sample_target_task.ground_truth_c_code)
                + "}}</tool_call>"
            )
        if turn == 3:
            return '<tool_call>{"name": "inspect_binary", "arguments": {"mode": "notes"}}</tool_call>'
        if turn == 4:
            return '<tool_call>{"name": "inspect_binary", "arguments": {"mode": "disasm", "offset": 200}}</tool_call>'
        return (
            '<tool_call>{"name": "submit_final_c", "arguments": {"c_code": '
            + json.dumps(sample_target_task.ground_truth_c_code)
            + "}}</tool_call>"
        )

    class _TrackingMockBackend(MockInferenceBackend):
        def _generate_one(self, request: InferenceRequest, sample_idx: int) -> tuple[str | None, str]:
            if bool(request.metadata.get("compaction_fold")):
                fold_calls.append(request)
            return super()._generate_one(request, sample_idx)

    backend = _TrackingMockBackend(response_fn=scripted_llm)
    runner = AsyncREAgentRunner(cfg, verifier=stub, red_backend=backend)
    spec = AgentEpisodeSpec(
        task=sample_target_task,
        red_model=cfg.effective_red_model,
        episode_id="ep-auto-compact",
        max_context_tokens=4096,  # Trigger dual-stage compaction within 3-4 bulky turns
    )
    res = runner.run_one(spec)

    assert res["red_verification"].passed is True
    assert res["compaction_count"] >= 2
    stages = [ev["stage"] for ev in res["compaction_events"]]
    assert "stage_a_prune" in stages, f"Expected Stage-A observation pruning in {res['compaction_events']}"
    assert "stage_b_llm_fold" in stages, f"Expected Stage-B LLM summary fold in {res['compaction_events']}"
    assert len(fold_calls) >= 1

    stage_b_ev = next(ev for ev in res["compaction_events"] if ev["stage"] == "stage_b_llm_fold")
    assert stage_b_ev["used_llm_fold"] is True
    assert stage_b_ev["reduction_pct"] > 50.0, f"Expected >50% reduction in Stage B, got {stage_b_ev}"

    # Verify post-compaction prompt preserved abi.h, notes.md/draft.c, best draft, and live clock!
    post_compaction_prompts = [p for (_t, _toks, p) in seen_prompts if "<compacted_working_memory" in p]
    assert post_compaction_prompts, "Expected post-Stage-B turn to receive <compacted_working_memory>"
    last_compacted = post_compaction_prompts[-1]
    assert "[WORKSTATION CLOCK:" in last_compacted
    assert "uint32_t target_fn(uint32_t x, uint32_t y);" in last_compacted
    assert "notes.md" in last_compacted and "draft.c" in last_compacted
    assert "0x7f4a7c15u" in last_compacted
    assert len(res["trajectory_segments"]) >= 2


# ---------------------------------------------------------------------------
# 4. Live Clock Every Turn, Dynamic Open max_tokens, & Grace-Period Auto-Submit
# ---------------------------------------------------------------------------


def test_every_turn_clock_headers_open_max_tokens_and_grace_period_auto_submit(
    configs_dir: Path,
    sample_target_task: TargetFunctionSpec,
) -> None:
    cfg = load_config(
        configs_dir / "default_g4.yaml",
        overrides={
            "backend": "mock",
            "generation.max_tokens": 16384,
            "agentic.max_steps": 32,
            "agentic.probe_budget": 64,
        },
    )
    stub = _MockVerifierStub(sample_target_task, time_budget_sec=45.0, difficulty_tier="easy")
    observed_requests: list[InferenceRequest] = []

    def inspector_llm(req: InferenceRequest, _idx: int) -> str:
        observed_requests.append(req)
        turn = int(req.metadata.get("turn_index", 0))
        if turn == 0:
            return '<tool_call>{"name": "inspect_binary", "arguments": {"mode": "disasm"}}</tool_call>'
        if turn == 1:
            return (
                '<tool_call>{"name": "compile_and_check_c", "arguments": {"c_code": '
                + json.dumps(sample_target_task.ground_truth_c_code)
                + "}}</tool_call>"
            )
        return (
            '<tool_call>{"name": "submit_final_c", "arguments": {"c_code": '
            + json.dumps(sample_target_task.ground_truth_c_code)
            + "}}</tool_call>"
        )

    backend = MockInferenceBackend(response_fn=inspector_llm)
    runner = AsyncREAgentRunner(cfg, verifier=stub, red_backend=backend)
    res = runner.run_one(
        AgentEpisodeSpec(
            task=sample_target_task,
            red_model=cfg.effective_red_model,
            episode_id="ep-clock-every-turn",
            time_budget_sec=45.0,  # <60s so urgency warning MUST appear!
        )
    )
    assert res["red_verification"].passed is True
    assert len(observed_requests) == 3

    for idx, req in enumerate(observed_requests):
        # No 4K token chokehold!
        assert req.max_tokens >= 16384
        # Every turn's latest user/observation message carries the live workstation clock + urgency!
        last_user = next(m["content"] for m in reversed(req.messages) if m["role"] == "user")
        assert "[WORKSTATION CLOCK:" in last_user, f"Turn {idx} missing [WORKSTATION CLOCK:]"
        assert "/ 45s" in last_user
        assert "URGENT: <60s remaining!" in last_user
        assert "Context:" in last_user
        assert f"Turn {idx + 1}" in last_user
    # After compile_and_check_c on turn 1, turn 2 must show Best draft & draft.c!
    turn2_obs = observed_requests[2].messages[-1]["content"]
    assert "draft.c" in turn2_obs
    assert "Best draft: compiles=yes, local_diff=3/3 match" in turn2_obs

    # Grace-period auto-submit when clock expires mid-loop while holding a verified draft.c!
    timeout_stub = _MockVerifierStub(sample_target_task, time_budget_sec=1.2, difficulty_tier="easy")
    timeout_backend = MockInferenceBackend(
        strategy="agentic_draft_timeout",
        reference_solutions={sample_target_task.task_id: sample_target_task.ground_truth_c_code},
        per_turn_delay_sec=0.45,
    )
    timeout_cfg = load_config(
        configs_dir / "default_g4.yaml",
        overrides={
            "backend": "mock",
            "agentic.grace_period_finalize_sec": 0.6,
            "agentic.submit_grace_sec": 30.0,
        },
    )
    timeout_runner = AsyncREAgentRunner(timeout_cfg, verifier=timeout_stub, red_backend=timeout_backend)
    timeout_res = timeout_runner.run_one(
        AgentEpisodeSpec(
            task=sample_target_task,
            red_model=timeout_cfg.effective_red_model,
            episode_id="ep-grace-autosubmit",
            time_budget_sec=1.2,
        )
    )
    assert timeout_res["timed_out"] is True
    assert timeout_res["auto_submitted"] is True
    assert timeout_res["red_verification"].passed is True
    assert "0x7f4a7c15u" in timeout_res["red_submission"].c_code
    assert timeout_stub.submitted_requests[-1].auto_submitted is True


# ---------------------------------------------------------------------------
# 5. Single-GPU Multi-Instance vLLM Packing & 64K-128K Open Context Configs
# ---------------------------------------------------------------------------


def test_single_gpu_multi_instance_vllm_packing_and_open_context_configs(
    configs_dir: Path,
) -> None:
    # 1. Open context & concurrency recommendations on high-spec GPUs (no 4K/8K chokehold!)
    len_30b, seqs_30b = recommend_context_and_concurrency(
        "Qwen/Qwen3-Coder-30B-A3B-Instruct", gpu_tier="G4", instances_per_gpu=1
    )
    assert len_30b == 131072 and seqs_30b == 64

    len_35b, seqs_35b = recommend_context_and_concurrency(
        "Qwen/Qwen3.6-35B-A3B", gpu_tier="G4", instances_per_gpu=1
    )
    assert len_35b >= 65536 and seqs_35b <= 32  # Hybrid DeltaNet cap

    len_r1, seqs_r1 = recommend_context_and_concurrency(
        "deepseek-ai/DeepSeek-R1-0528-Qwen3-8B", gpu_tier="A100_80GB", instances_per_gpu=1
    )
    assert len_r1 == 131072 and seqs_r1 == 64

    # 2. Single-GPU multi-instance packing: instances_per_gpu=2 with disjoint ports & split VRAM
    plans_2 = plan_single_gpu_instances(
        ["deepseek-ai/DeepSeek-R1-0528-Qwen3-8B"],
        instances_per_gpu=2,
        base_port=8100,
        total_gpu_memory_utilization=0.90,
        gpu_tier="G4",
        vram_gb=96.0,
        kv_cache_dtype="fp8",  # Must be forced back to auto (BF16) on G4/sm_120!
    )
    assert len(plans_2) == 2
    assert [p["port"] for p in plans_2] == [8100, 8101]
    assert len({p["endpoint"] for p in plans_2}) == 2
    assert sum(p["gpu_memory_utilization"] for p in plans_2) <= 0.90 + 1e-6
    assert all(0.35 <= p["gpu_memory_utilization"] <= 0.46 for p in plans_2)
    assert all(p["max_model_len"] >= 65536 for p in plans_2)
    assert all(p["kv_cache_dtype"] == "auto" for p in plans_2)
    assert all("--enable-prefix-caching" in p["command"] for p in plans_2)
    assert all("fp8" not in p["command"] for p in plans_2)

    # Heterogeneous weighted packing (30B FP8 MoE + 8B model on one 96GB G4)
    plans_het = plan_single_gpu_instances(
        ["Qwen/Qwen3-Coder-30B-A3B-Instruct", "deepseek-ai/DeepSeek-R1-0528-Qwen3-8B"],
        instances_per_gpu=2,
        base_port=8200,
        total_gpu_memory_utilization=0.90,
        memory_weights=[0.62, 0.38],
        gpu_tier="G4",
        vram_gb=96.0,
    )
    assert len(plans_het) == 2
    assert plans_het[0]["port"] != plans_het[1]["port"]
    assert plans_het[0]["gpu_memory_utilization"] > plans_het[1]["gpu_memory_utilization"]
    assert sum(p["gpu_memory_utilization"] for p in plans_het) <= 0.90 + 1e-6

    # CLI dry-run for serve_vllm.py --instances-per-gpu 2 (0 CU, local only)
    proc = subprocess.run(
        [
            sys.executable,
            str(SERVE_VLLM_SCRIPT),
            "--model-id",
            "Qwen/Qwen3-14B",
            "--gpu-tier",
            "G4",
            "--instances-per-gpu",
            "2",
            "--port",
            "8300",
            "--dry-run",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    dry_payload = json.loads(proc.stdout)
    assert dry_payload["instances_per_gpu"] == 2
    assert [inst["port"] for inst in dry_payload["instances"]] == [8300, 8301]
    assert sum(inst["gpu_memory_utilization"] for inst in dry_payload["instances"]) <= 0.90 + 1e-6

    # ColabInferenceBackend multi-instance planner (0 CU — no subprocess invoked)
    g4_hw = HardwareProfile(
        name="g4_multi",
        gpu_tier="G4",
        vram_gb=96.0,
        supports_bf16=True,
        supports_fp8=True,
        preferred_dtype="bfloat16",
        max_context_tokens=131072,
        instances_per_gpu=2,
    )
    cb = ColabInferenceBackend(hardware=g4_hw, instances_per_gpu=2, vllm_base_port=8400)
    m_red = ModelSpec(
        model_id="deepseek-ai/DeepSeek-R1-0528-Qwen3-8B",
        max_model_len=131072,
        prompt_strategy="deepseek_r1",
    )
    cb_plans = cb.plan_single_gpu_vllm_instances([m_red])
    assert len(cb_plans) == 2
    assert [p["port"] for p in cb_plans] == [8400, 8401]
    assert sum(p["gpu_memory_utilization"] for p in cb_plans) <= 0.90 + 1e-6

    # 3. Verify all YAML configs validate cleanly & high-spec configs open 64K-128K context!
    for yaml_name in (
        "default_g4.yaml",
        "default_a100.yaml",
        "default_l4.yaml",
        "default_t4.yaml",
        "probe_sweep_2026.yaml",
    ):
        cfg = load_config(configs_dir / yaml_name)
        assert cfg.agentic.max_steps >= 24
        assert cfg.agentic.probe_budget >= 32
        assert cfg.agentic.enable_context_compaction is True

    cfg_g4 = load_config(configs_dir / "default_g4.yaml")
    assert cfg_g4.hardware.max_context_tokens >= 65536
    assert cfg_g4.generation.max_tokens >= 16384
    assert cfg_g4.agentic.max_concurrent_episodes >= 14
    assert cfg_g4.agentic.time_budget_policy.easy_sec == 240.0
    assert cfg_g4.agentic.time_budget_policy.medium_sec == 420.0
    assert cfg_g4.agentic.time_budget_policy.hard_sec == 600.0

    cfg_a100 = load_config(configs_dir / "default_a100.yaml")
    assert cfg_a100.hardware.max_context_tokens >= 65536
    assert cfg_a100.generation.max_tokens >= 16384
    assert cfg_a100.agentic.max_concurrent_episodes >= 14
    assert max(cfg_a100.colab.instances_per_gpu, cfg_a100.hardware.instances_per_gpu) >= 2

    cfg_l4 = load_config(configs_dir / "default_l4.yaml")
    assert cfg_l4.hardware.max_context_tokens >= 24576
    assert cfg_l4.generation.max_tokens >= 8192

    # Heterogeneous multi-model single-GPU packing via OBF_RE_RL_INSTANCE_MODELS env var (0 CU)
    het_env = {
        **os.environ,
        "OBF_RE_RL_INSTANCE_MODELS": "Qwen/Qwen3-Coder-30B-A3B-Instruct,deepseek-ai/DeepSeek-R1-0528-Qwen3-8B",
        "OBF_RE_RL_INSTANCES_PER_GPU": "2",
        "OBF_RE_RL_GPU_TIER": "G4",
        "OBF_RE_RL_PORT": "8500",
    }
    proc_het = subprocess.run(
        [sys.executable, str(SERVE_VLLM_SCRIPT), "--dry-run"],
        env=het_env,
        check=True,
        capture_output=True,
        text=True,
    )
    het_payload = json.loads(proc_het.stdout)
    assert het_payload["instances_per_gpu"] == 2
    assert [inst["model_id"] for inst in het_payload["instances"]] == [
        "Qwen/Qwen3-Coder-30B-A3B-Instruct",
        "deepseek-ai/DeepSeek-R1-0528-Qwen3-8B",
    ]
    assert [inst["port"] for inst in het_payload["instances"]] == [8500, 8501]


# ---------------------------------------------------------------------------
# 6. LIVE Hardened `--network none` Docker Verifier Tests
# ---------------------------------------------------------------------------


def test_docker_real_re_workstation_scratchpad_compiler_diffs_and_time_governance(
    airgapped_workstation_verifier: tuple[str, str],
) -> None:
    """Exercise the real RE workstation inside LIVE hardened `--network none` Docker."""
    uds_path, cname = airgapped_workstation_verifier

    with VerifierClient(uds_path=uds_path, timeout_sec=120.0) as vc:
        # 1. Difficulty auto-tiering: easy task (`pico_is_complete`) -> 240s, hard 4-pass (`siphash_2_4`) -> 600s
        pico_task = vc.sample_task(
            SampleTaskRequest(
                task_id="pico_is_complete",
                perturbation=PerturbationSpec(seed=11, profile="medium"),
                fuzz_count=16,
            )
        ).task
        easy_sess = vc.start_red_session(StartRedSessionRequest(task=pico_task))
        try:
            assert easy_sess.difficulty_tier == "easy"
            assert easy_sess.time_budget_sec == 240.0
            assert easy_sess.max_steps == 32
            assert easy_sess.probe_budget == 64
            assert easy_sess.submit_grace_sec == 30.0
            assert easy_sess.workspace_files == ["abi.h", "libobf.so"]
        finally:
            vc.submit_red_session(
                SubmitRedSessionRequest(
                    session_id=easy_sess.session_id,
                    recovered_c_code=pico_task.ground_truth_c_code,
                )
            )

        sip_task = vc.sample_task(
            SampleTaskRequest(
                task_id="siphash_2_4",
                perturbation=PerturbationSpec(seed=17, profile="medium"),
                fuzz_count=16,
            )
        ).task
        heavy_pipe = PassPipelineSpec(
            toolchain="x86_64_clang18_obfpass",
            pipeline_stage="optimizer_last",
            seed=17,
            max_text_ratio=8.0,
            passes=[
                ObfPassStep(name="mba_sub", params={"prob": 0.4, "depth": 1, "opaque_zero": 1, "seed": 17}),
                ObfPassStep(name="const_enc", params={"prob": 0.5, "steps": 1, "seed": 18}),
                ObfPassStep(name="bcf", params={"prob": 0.25, "junk": 4, "seed": 19}),
                ObfPassStep(name="cff", params={"prob": 1.0, "min_blocks": 2, "split_straight": 1, "seed": 20}),
            ],
        )
        hard_sess = vc.start_red_session(
            StartRedSessionRequest(task=sip_task, pass_pipeline=heavy_pipe)
        )
        try:
            assert hard_sess.difficulty_tier in {"hard", "extreme"}
            expected_hard = 600.0 if hard_sess.difficulty_tier == "hard" else 900.0
            assert hard_sess.time_budget_sec == expected_hard
            assert hard_sess.max_steps == 32
            assert hard_sess.probe_budget == 64

            # 2. Persistent `notes.md` & `draft.c` in `run_python_analysis` with seccomp-bpf intact!
            py_write = vc.call_red_tool(
                RedToolCallRequest(
                    session_id=hard_sess.session_id,
                    tool_name="run_python_analysis",
                    arguments={
                        "script": (
                            "import os, pathlib, socket\n"
                            "assert os.listdir('.') == ['abi.h', 'libobf.so'], os.listdir('.')\n"
                            "with open('notes.md', 'w') as f:\n"
                            "    f.write('# SipHash RE Notes\\nrounds=2/4 verified\\n')\n"
                            "pathlib.Path('draft.c').write_text('// initial draft\\n')\n"
                            "# Verify RO files, arbitrary writes, /etc/passwd, and sockets remain blocked!\n"
                            "for bad in ('libobf.so', 'abi.h', 'escape.txt'):\n"
                            "    try:\n"
                            "        open(bad, 'w').write('x')\n"
                            "        raise AssertionError(f'write should fail for {bad}')\n"
                            "    except PermissionError:\n"
                            "        pass\n"
                            "try:\n"
                            "    open('/etc/passwd', 'r').read()\n"
                            "    raise AssertionError('passwd read should fail')\n"
                            "except PermissionError:\n"
                            "    pass\n"
                            "try:\n"
                            "    socket.socket()\n"
                            "    raise AssertionError('socket should fail')\n"
                            "except (PermissionError, OSError):\n"
                            "    pass\n"
                            "print('scratch_and_seccomp_ok')\n"
                        )
                    },
                )
            )
            assert py_write.ok, py_write.error
            assert "scratch_and_seccomp_ok" in py_write.output
            assert {"abi.h", "draft.c", "libobf.so", "notes.md"} == set(py_write.workspace_files)
            assert py_write.remaining_sec > 0.0 and py_write.time_budget_sec == expected_hard

            # Verify persistence across a subsequent `run_python_analysis` turn!
            py_read = vc.call_red_tool(
                RedToolCallRequest(
                    session_id=hard_sess.session_id,
                    tool_name="run_python_analysis",
                    arguments={
                        "script": (
                            "assert 'rounds=2/4 verified' in NOTES_MD\n"
                            "assert 'initial draft' in DRAFT_C\n"
                            "assert 'rounds=2/4 verified' in open('notes.md').read()\n"
                            "print('persisted_ok')\n"
                        )
                    },
                )
            )
            assert py_read.ok and "persisted_ok" in py_read.output

            # Verify `inspect_binary(mode="notes"|"draft")` reads persisted scratch files!
            notes_resp = vc.call_red_tool(
                RedToolCallRequest(
                    session_id=hard_sess.session_id,
                    tool_name="inspect_binary",
                    arguments={"mode": "notes"},
                )
            )
            assert notes_resp.ok and "rounds=2/4 verified" in notes_resp.output

            draft_resp = vc.call_red_tool(
                RedToolCallRequest(
                    session_id=hard_sess.session_id,
                    tool_name="inspect_binary",
                    arguments={"mode": "draft"},
                )
            )
            assert draft_resp.ok and "initial draft" in draft_resp.output

            # 3. `compile_and_check_c`: real clang error -> concrete mismatch diff -> 100% match!
            bad_syntax = vc.call_red_tool(
                RedToolCallRequest(
                    session_id=hard_sess.session_id,
                    tool_name="compile_and_check_c",
                    arguments={"c_code": "uint64_t target_fn( { broken ;;;"},
                )
            )
            assert bad_syntax.ok is False
            bad_syntax_json = json.loads(bad_syntax.output)
            assert bad_syntax_json["compiled"] is False
            assert "error:" in bad_syntax_json["compiler_stderr"]

            wrong_logic = (
                f"{sip_task.abi_header}\n"
                "int target_fn(const void *in, const size_t inlen, const void *k, uint8_t *out, const size_t outlen) {\n"
                "    (void)in; (void)inlen; (void)k;\n"
                "    for (size_t i = 0; i < outlen; ++i) { out[i] = 0xAAu; }\n"
                "    return 0;\n"
                "}\n"
            )
            wrong_resp = vc.call_red_tool(
                RedToolCallRequest(
                    session_id=hard_sess.session_id,
                    tool_name="compile_and_check_c",
                    arguments={"c_code": wrong_logic},
                )
            )
            assert wrong_resp.ok is True
            wrong_json = json.loads(wrong_resp.output)
            assert wrong_json["compiled"] is True
            assert "compiler_warnings" in wrong_json
            assert wrong_json["all_matched"] is False
            assert wrong_json["total_checked"] >= 1
            assert wrong_json["mismatch_summaries"], "Expected concrete counterexample diff summaries"
            assert "Mismatch on input #" in wrong_json["mismatch_summaries"][0]
            assert "libobf returned 0x" in wrong_json["mismatch_summaries"][0]

            good_resp = vc.call_red_tool(
                RedToolCallRequest(
                    session_id=hard_sess.session_id,
                    tool_name="compile_and_check_c",
                    arguments={"c_code": sip_task.ground_truth_c_code},
                )
            )
            assert good_resp.ok is True
            good_json = json.loads(good_resp.output)
            assert good_json["compiled"] is True
            assert good_json["all_matched"] is True
            assert good_json["matched"] == good_json["total_checked"] >= 1
            assert good_json["saved_to"] == "draft.c"
            assert "compiles=yes" in good_resp.best_draft_status
            assert "match" in good_resp.best_draft_status

            # Confirm `draft.c` updated on disk in the session workspace
            draft_after = vc.call_red_tool(
                RedToolCallRequest(
                    session_id=hard_sess.session_id,
                    tool_name="inspect_binary",
                    arguments={"mode": "draft"},
                )
            )
            assert draft_after.ok and "target_fn" in draft_after.output
        finally:
            sub_hard = vc.submit_red_session(
                SubmitRedSessionRequest(
                    session_id=hard_sess.session_id,
                    recovered_c_code=sip_task.ground_truth_c_code,
                    compaction_count=1,
                )
            )
            assert sub_hard.verification.passed is True
            assert sub_hard.verification.difficulty_tier in {"hard", "extreme"}
            assert sub_hard.verification.compaction_count == 1
            assert sub_hard.red_reward.sla_passed is True

        # 4. Live wall-clock deadline rejection + +30s submit grace window acceptance!
        grace_sess = vc.start_red_session(
            StartRedSessionRequest(
                task=pico_task,
                time_budget_sec=0.6,
                submit_grace_sec=30.0,
            )
        )
        time.sleep(0.75)
        expired_call = vc.call_red_tool(
            RedToolCallRequest(
                session_id=grace_sess.session_id,
                tool_name="inspect_binary",
                arguments={"mode": "summary"},
            )
        )
        assert expired_call.ok is False
        assert expired_call.time_expired is True
        assert expired_call.in_grace_window is True
        assert expired_call.remaining_sec == 0.0
        assert "expired" in (expired_call.error or "").lower()

        # Submitting inside the +30s grace window MUST SUCCEED!
        grace_submit = vc.submit_red_session(
            SubmitRedSessionRequest(
                session_id=grace_sess.session_id,
                recovered_c_code=pico_task.ground_truth_c_code,
                auto_submitted=True,
            )
        )
        assert grace_submit.verification.passed is True
        assert grace_submit.red_reward.sla_passed is True

    assert _docker_list_red_sessions(cname) == []


def test_docker_async_14_concurrent_agent_episodes_non_blocking_and_zero_leaks(
    airgapped_workstation_verifier: tuple[str, str],
    configs_dir: Path,
) -> None:
    """Run 14 concurrent async agent episodes (7 tasks x n=2) against LIVE offline Docker UDS."""
    uds_path, cname = airgapped_workstation_verifier
    cfg = load_config(
        configs_dir / "default_g4.yaml",
        overrides={
            "backend": "mock",
            "verifier.uds_path": uds_path,
            "verifier.timeout_sec": 120.0,
            "agentic.max_concurrent_episodes": 28,
            "agentic.tool_timeout_sec": 20.0,
            "agentic.max_steps": 32,
            "agentic.probe_budget": 64,
        },
    )

    with VerifierClient(uds_path=uds_path, timeout_sec=120.0) as vc:
        sampled_tasks: list[TargetFunctionSpec] = []
        ref_solutions: dict[str, str] = {}
        for idx, tid in enumerate(ALL_SEVEN_CORPUS_TASKS):
            t = vc.sample_task(
                SampleTaskRequest(
                    task_id=tid,
                    perturbation=PerturbationSpec(seed=31 + idx, profile="medium"),
                    fuzz_count=16,
                    fuzz_seed=1337,
                )
            ).task
            sampled_tasks.append(t)
            ref_solutions[t.task_id] = t.ground_truth_c_code

        # Slow down ONLY `siphash_2_4` (2.8s/turn x 3 turns = ~8.4s+) while fast tasks run in 0.02s/turn
        # to prove true non-blocking async concurrency even under 14-way parallel clang/ASan CPU load!
        per_task_delays = {tid: (2.8 if tid == "siphash_2_4" else 0.02) for tid in ALL_SEVEN_CORPUS_TASKS}
        mock_backend = MockInferenceBackend(
            strategy="agentic",
            reference_solutions=ref_solutions,
            per_task_delay_sec=per_task_delays,
        )

        # Build 7 tasks x n=2 = 14 concurrent specs
        light_pipe = PassPipelineSpec(
            toolchain="x86_64_clang18_obfpass",
            pipeline_stage="optimizer_last",
            seed=77,
            max_text_ratio=8.0,
            passes=[
                ObfPassStep(name="mba_sub", params={"prob": 0.4, "depth": 1, "opaque_zero": 1, "seed": 77}),
                ObfPassStep(name="const_enc", params={"prob": 0.5, "steps": 1, "seed": 78}),
            ],
        )
        specs: list[AgentEpisodeSpec] = []
        for task in sampled_tasks:
            for inst in range(2):
                specs.append(
                    AgentEpisodeSpec(
                        task=task,
                        red_model=cfg.effective_red_model,
                        episode_id=f"conc-{task.task_id}-n{inst}",
                        pass_pipeline=light_pipe,
                        seed=100 + inst,
                    )
                )
        assert len(specs) == 14

        runner = AsyncREAgentRunner(
            cfg,
            verifier=vc,
            red_backend=mock_backend,
            max_concurrent_episodes=28,
        )
        t_start = time.monotonic()
        results = asyncio.run(runner.run_episodes_async(specs))
        total_wall = time.monotonic() - t_start

        assert len(results) == 14
        for r in results:
            assert r["red_verification"].passed is True, (
                f"Episode {r['episode_id']} failed: {r['red_verification'].failure_detail}"
            )
            assert r["red_reward"].sla_passed is True
            assert r["tool_steps"] == 2
            assert r["difficulty_tier"] in {"easy", "medium", "hard", "extreme"}
            assert r["time_budget_sec"] >= 240.0

        # Prove genuine concurrent execution (many episodes in flight simultaneously!)
        assert mock_backend.concurrent_in_flight_peak >= 6, (
            f"Expected >=6 concurrent in-flight inference calls, got {mock_backend.concurrent_in_flight_peak}"
        )

        # Prove non-blocking scheduling: fast tasks finished STRICTLY before slow `siphash_2_4`!
        fast_done = [
            r["completed_at_monotonic"]
            for r in results
            if r["red_submission"].task_id in {"pico_is_complete", "cjson_parse_hex4"}
        ]
        slow_done = [
            r["completed_at_monotonic"]
            for r in results
            if r["red_submission"].task_id == "siphash_2_4"
        ]
        assert fast_done and slow_done
        assert max(fast_done) < min(slow_done) - 1.0, (
            f"Fast tasks should finish >1.0s before slow siphash_2_4 "
            f"(max_fast={max(fast_done):.3f}, min_slow={min(slow_done):.3f}, total_wall={total_wall:.2f}s)"
        )

    # Zero leaked temp session directories inside the Docker container!
    assert _docker_list_red_sessions(cname) == []


def test_docker_grace_period_auto_submit_and_compact_context_e2e(
    airgapped_workstation_verifier: tuple[str, str],
    configs_dir: Path,
) -> None:
    """Verify LIVE Docker grace-period auto-submit of verified draft.c & explicit compact_context."""
    uds_path, cname = airgapped_workstation_verifier

    with VerifierClient(uds_path=uds_path, timeout_sec=120.0) as vc:
        task = vc.sample_task(
            SampleTaskRequest(
                task_id="cjson_parse_hex4",
                perturbation=PerturbationSpec(seed=41, profile="medium"),
                fuzz_count=16,
            )
        ).task
        ref_map = {task.task_id: task.ground_truth_c_code}

        # 1. Explicit `compact_context` episode against LIVE Docker (`inspect_binary` -> `compact_context` -> `compile_and_check_c` -> `submit_final_c`)
        cfg_comp = load_config(
            configs_dir / "default_g4.yaml",
            overrides={"backend": "mock", "verifier.uds_path": uds_path},
        )
        backend_comp = MockInferenceBackend(strategy="agentic_compact", reference_solutions=ref_map)
        runner_comp = AsyncREAgentRunner(cfg_comp, verifier=vc, red_backend=backend_comp)
        res_comp = runner_comp.run_one(
            AgentEpisodeSpec(
                task=task,
                red_model=cfg_comp.effective_red_model,
                episode_id="ep-docker-compact",
            )
        )
        assert res_comp["red_verification"].passed is True
        assert res_comp["compaction_count"] == 1
        assert res_comp["red_submission"].compaction_count == 1
        assert res_comp["red_verification"].compaction_count == 1
        assert re.search(r"compiles=yes, local_diff=\d+/\d+ match", res_comp["best_draft_status"])

        # 2. Grace-period auto-submit of verified `draft.c` against LIVE Docker
        cfg_grace = load_config(
            configs_dir / "default_g4.yaml",
            overrides={
                "backend": "mock",
                "verifier.uds_path": uds_path,
                "agentic.grace_period_finalize_sec": 1.0,
                "agentic.submit_grace_sec": 30.0,
            },
        )
        backend_grace = MockInferenceBackend(
            strategy="agentic_draft_timeout",
            reference_solutions=ref_map,
            per_turn_delay_sec=0.55,
        )
        runner_grace = AsyncREAgentRunner(cfg_grace, verifier=vc, red_backend=backend_grace)
        res_grace = runner_grace.run_one(
            AgentEpisodeSpec(
                task=task,
                red_model=cfg_grace.effective_red_model,
                episode_id="ep-docker-grace-autosubmit",
                time_budget_sec=2.0,
            )
        )
        assert res_grace["timed_out"] is True
        assert res_grace["auto_submitted"] is True
        assert res_grace["red_verification"].passed is True
        assert res_grace["red_reward"].sla_passed is True

    assert _docker_list_red_sessions(cname) == []


def test_docker_orchestrator_concurrent_agentic_re_probe_persists_records(
    airgapped_workstation_verifier: tuple[str, str],
    configs_dir: Path,
    tmp_path: Path,
) -> None:
    """Verify EpisodeOrchestrator's agentic_re_probe runs concurrently and persists time/compaction fields."""
    uds_path, cname = airgapped_workstation_verifier
    cfg = load_config(
        configs_dir / "default_g4.yaml",
        overrides={
            "backend": "mock",
            "verifier.uds_path": uds_path,
            "verifier.timeout_sec": 120.0,
            "probe.task_ids": ["pico_is_complete", "cjson_parse_hex4"],
            "probe.samples_per_task": 2,
            "probe.fuzz_count": 16,
            "perturbation.seed": 53,
            "perturbation.profile": "medium",
        },
    )

    with VerifierClient(uds_path=uds_path, timeout_sec=120.0) as vc:
        ref_map: dict[str, str] = {}
        for idx, tid in enumerate(("pico_is_complete", "cjson_parse_hex4")):
            t = vc.sample_task(
                SampleTaskRequest(
                    task_id=tid,
                    perturbation=PerturbationSpec(seed=53 + idx, profile="medium"),
                    fuzz_count=16,
                    fuzz_seed=1337 + idx,
                )
            ).task
            ref_map[tid] = t.ground_truth_c_code

        mock_inf = MockInferenceBackend(
            strategy="agentic_compact",
            reference_solutions=ref_map,
            per_turn_delay_sec=0.05,
        )
        orch = EpisodeOrchestrator(cfg, verifier=vc, blue_backend=mock_inf)
        out_dir = tmp_path / "orch_probe_out"
        summary = orch.run_workflow(
            "agentic_re_probe",
            models=[cfg.effective_red_model],
            num_tasks=2,
            output_dir=out_dir,
        )
        assert summary["total_episodes"] == 4
        assert summary["cumulative_cu_used"] == 0.0
        row = summary["leaderboard"][0]
        assert row["sla_pass_rate"] == 1.0
        assert mock_inf.concurrent_in_flight_peak >= 2

        ep_files = list(out_dir.rglob("*.jsonl"))
        assert ep_files, f"Expected persisted JSONL episode records under {out_dir}"
        records: list[EpisodeRecord] = []
        for fp in ep_files:
            for line in fp.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    records.append(EpisodeRecord.model_validate_json(line))
        assert len(records) == 4
        for rec in records:
            assert rec.difficulty_tier in {"easy", "medium", "hard", "extreme"}
            assert rec.time_budget_sec is not None and rec.time_budget_sec >= 240.0
            assert rec.elapsed_sec >= 0.0
            assert rec.compaction_count == 1
            assert len(rec.compaction_events) == 1
            assert rec.red_verification is not None and rec.red_verification.passed is True

    assert _docker_list_red_sessions(cname) == []


# ---------------------------------------------------------------------------
# 7. Production Hardening Regression Tests (#116, #118a, #118b, #120)
# ---------------------------------------------------------------------------


def test_openai_compat_agenerate_cancellation_aborts_socket_without_thread_leak(
    sample_model_spec: ModelSpec,
) -> None:
    """Fix #116: native httpx.AsyncClient agenerate aborts TCP connection on wait_for timeout."""

    async def _run() -> None:
        client_disconnected = asyncio.Event()
        request_count = 0

        async def _handle_conn(
            reader: asyncio.StreamReader,
            writer: asyncio.StreamWriter,
        ) -> None:
            nonlocal request_count
            try:
                raw_hdr = await reader.readuntil(b"\r\n\r\n")
                header_text = raw_hdr.decode("latin1")
                content_len = 0
                for line in header_text.splitlines():
                    if line.lower().startswith("content-length:"):
                        content_len = int(line.split(":", 1)[1].strip())
                if content_len > 0:
                    await reader.readexactly(content_len)

                request_count += 1
                if request_count == 1:
                    # Simulate a stalled vLLM decode: do not send response headers; wait until
                    # the client aborts the TCP socket when asyncio.wait_for cancels agenerate().
                    try:
                        chunk = await asyncio.wait_for(reader.read(1), timeout=5.0)
                        if chunk == b"":
                            client_disconnected.set()
                    except (ConnectionResetError, BrokenPipeError):
                        client_disconnected.set()
                else:
                    body = json.dumps(
                        {
                            "model": sample_model_spec.model_id,
                            "choices": [
                                {
                                    "message": {
                                        "role": "assistant",
                                        "reasoning_content": "verified",
                                        "content": "```c\nint target_fn(int x){return x;}\n```",
                                    },
                                    "finish_reason": "stop",
                                }
                            ],
                            "usage": {"prompt_tokens": 12, "completion_tokens": 8},
                        }
                    ).encode("utf-8")
                    writer.write(
                        b"HTTP/1.1 200 OK\r\n"
                        b"Content-Type: application/json\r\n"
                        + f"Content-Length: {len(body)}\r\n".encode("ascii")
                        + b"Connection: close\r\n\r\n"
                        + body
                    )
                    await writer.drain()
            except (asyncio.IncompleteReadError, ConnectionResetError, BrokenPipeError):
                client_disconnected.set()
            finally:
                writer.close()
                await writer.wait_closed()

        server = await asyncio.start_server(_handle_conn, "127.0.0.1", 0)
        sock = server.sockets[0]
        port = int(sock.getsockname()[1])
        backend = OpenAICompatBackend(
            base_url=f"http://127.0.0.1:{port}/v1",
            max_retries=2,
            retry_backoff_sec=0.0,
            timeout_sec=30.0,
        )
        req = InferenceRequest(
            request_id="req-cancel-116",
            task_id="t1",
            model=sample_model_spec,
            messages=[{"role": "user", "content": "analyze libobf.so"}],
        )

        try:
            threads_before = threading.active_count()
            async with AsyncInferenceDispatcher(backend, max_concurrency=8) as dispatcher:
                # Native agenerate -> ZERO ThreadPoolExecutor spawned!
                assert dispatcher._executor is None
                t0 = time.monotonic()
                with pytest.raises(TimeoutError):
                    await dispatcher.generate(req, timeout_sec=0.15)
                elapsed = time.monotonic() - t0
                assert elapsed < 1.5, f"Cancellation stalled for {elapsed:.2f}s"

                # Prove the real TCP socket closed immediately so vLLM aborts server-side decode!
                await asyncio.wait_for(client_disconnected.wait(), timeout=2.0)
                assert request_count == 1  # CancelledError MUST NOT trigger retries
                assert threading.active_count() <= threads_before

            # AsyncInferenceDispatcher.__aexit__ must call backend.aclose()!
            assert backend._async_client is None

            # Subsequent agenerate lazily recreates httpx.AsyncClient and succeeds cleanly.
            resp = await backend.agenerate(req)
            assert resp.reasoning_traces == ["verified"]
            assert "target_fn" in resp.completions[0]
            assert request_count == 2
        finally:
            await backend.aclose()
            backend.close()
            server.close()
            await server.wait_closed()

    asyncio.run(_run())


def test_parse_tool_call_repairs_multiline_raw_newlines_and_escapes() -> None:
    """Fix #118a: multi-line Python/C strings with raw newlines/tabs/backslashes parse cleanly."""
    # Exact production #118 pattern: raw literal newlines, regex \d, hex \x7f, f-string braces,
    # and embedded empty dict `{}` inside the Python script string literal.
    py_tool_call = (
        '<tool_call>{"name": "run_python_analysis", "arguments": {"script": "import re\n'
        "data = open('abi.h').read()\n"
        "seen = {}\n"
        "constants = set(re.findall(r'0x[0-9a-fA-F]+|\\d+', data))\n"
        "magic = b'\\x7fELF'\n"
        "print(f'{sorted(constants)}')\n"
        '"}}</tool_call>'
    )
    parsed_py = parse_tool_call(py_tool_call)
    assert parsed_py is not None
    assert parsed_py.name == "run_python_analysis"
    script = parsed_py.arguments["script"]
    assert "import re\n" in script
    assert "seen = {}" in script
    assert r"r'0x[0-9a-fA-F]+|\d+'" in script
    assert r"b'\x7fELF'" in script
    assert "print(f'{sorted(constants)}')" in script

    # Multi-line C code inside compile_and_check_c with raw newlines, tabs, escaped quotes,
    # '\0', and C preprocessor line continuation (`\` + raw newline).
    c_tool_call = (
        '<tool_call>{"name": "compile_and_check_c", "arguments": {"c_code": '
        '"#include \\"abi.h\\"\n'
        "#define MIX(a, b) \\\n"
        "\t((a) ^ (b))\n"
        "uint32_t target_fn(uint32_t x, uint32_t y) {\n"
        "\tchar z = '\\0';\n"
        "\treturn MIX(x, 0x7f4a7c15u) + (uint32_t)z + y;\n"
        '}\n"}}</tool_call>'
    )
    parsed_c = parse_tool_call(c_tool_call)
    assert parsed_c is not None
    assert parsed_c.name == "compile_and_check_c"
    c_code = parsed_c.arguments["c_code"]
    assert '#include "abi.h"\n' in c_code
    assert "#define MIX(a, b) \\\n\t((a) ^ (b))\n" in c_code
    assert "char z = '\\0';" in c_code
    assert "target_fn" in c_code


def test_malformed_tool_call_with_python_fstring_does_not_trigger_premature_c_exit(
    configs_dir: Path,
    sample_target_task: TargetFunctionSpec,
) -> None:
    """Fix #118b: malformed <tool_call> or Python {f_string} never exits prematurely as C."""
    cfg = load_config(
        configs_dir / "default_g4.yaml",
        overrides={"backend": "mock", "agentic.max_steps": 8},
    )
    stub = _MockVerifierStub(sample_target_task, time_budget_sec=240.0, difficulty_tier="easy")
    seen_observations: list[str] = []

    def scripted_llm(req: InferenceRequest, _idx: int) -> str:
        turn = int(req.metadata.get("turn_index", 0))
        if turn > 0:
            seen_observations.append(req.messages[-1]["content"])
        if turn == 0:
            # Unrecoverably truncated/malformed <tool_call> containing `{sorted(constants)}`
            return (
                '<tool_call>{"name": "run_python_analysis", "arguments": {"script": '
                "print(f'{sorted(constants)}')</tool_call>"
            )
        if turn == 1:
            # Bare 2-line Python snippet with `{...}` but NO `target_fn` -> must NOT exit!
            return "```python\nconstants = [1, 2]\nprint(f'{sorted(constants)}')\n```"
        return (
            '<tool_call>{"name": "submit_final_c", "arguments": {"c_code": '
            + json.dumps(sample_target_task.ground_truth_c_code)
            + "}}</tool_call>"
        )

    runner = AsyncREAgentRunner(cfg, verifier=stub, red_backend=MockInferenceBackend(response_fn=scripted_llm))
    res = runner.run_one(
        AgentEpisodeSpec(
            task=sample_target_task,
            red_model=cfg.effective_red_model,
            episode_id="ep-118b-no-premature-exit",
        )
    )
    assert res["red_verification"].passed is True
    assert len(seen_observations) == 2
    assert "[WORKSTATION CLOCK:" in seen_observations[0]
    assert "syntax/JSON parsing error" in seen_observations[0]
    assert "[WORKSTATION CLOCK:" in seen_observations[1]
    assert sample_target_task.exported_symbol in seen_observations[1]

    # Genuine zero-tool System-1 direct C defining `target_fn` without <tool_call> still works!
    direct_stub = _MockVerifierStub(sample_target_task, time_budget_sec=240.0, difficulty_tier="easy")
    direct_backend = MockInferenceBackend(
        response_fn=lambda _req, _idx: f"```c\n{sample_target_task.ground_truth_c_code}\n```"
    )
    direct_runner = AsyncREAgentRunner(cfg, verifier=direct_stub, red_backend=direct_backend)
    direct_res = direct_runner.run_one(
        AgentEpisodeSpec(
            task=sample_target_task,
            red_model=cfg.effective_red_model,
            episode_id="ep-118b-direct-c-ok",
        )
    )
    assert direct_res["red_verification"].passed is True
    assert direct_res["red_telemetry"]["num_turns"] == 1


def test_unknown_tool_graceful_self_correction_and_concurrent_episode_isolation(
    configs_dir: Path,
    sample_target_task: TargetFunctionSpec,
    tmp_path: Path,
) -> None:
    """Fix #120: unknown tools return ok=False self-correction & 1 bad episode never aborts peers."""
    # 1. Server-side RedReToolSandbox.call_tool returns ok=False (not KeyError) for unknown tools,
    #    while still raising KeyError for missing/closed sessions.
    sess_dir = tmp_path / "sess_u1"
    sess_dir.mkdir()
    libobf = sess_dir / "libobf.so"
    abi = sess_dir / "abi.h"
    libobf.write_bytes(b"")
    abi.write_text(sample_target_task.abi_header, encoding="utf-8")
    now = time.monotonic()
    sbx = RedReToolSandbox()
    sbx._sessions["sess-u1"] = RedSession(
        session_id="sess-u1",
        task=sample_target_task,
        session_dir=sess_dir,
        libobf_path=libobf,
        abi_path=abi,
        obf_metrics=StaticMetrics(),
        disasm="",
        disasm_sha256="",
        obf_text_bytes=b"",
        orig_rodata_bytes=0,
        toolchain_name="x86_64_clang",
        sandbox_name="seccomp_rlimit",
        enable_sanitizers=False,
        blue_verification=None,
        max_steps=32,
        probe_budget=64,
        tool_timeout_sec=5.0,
        expires_at=now + 600.0,
        allowed_tools=["inspect_binary", "run_python_analysis", "submit_final_c"],
        started_at=now,
        deadline_at=now + 240.0,
        submit_deadline_at=now + 270.0,
    )
    unk_resp = sbx.call_tool(
        RedToolCallRequest(session_id="sess-u1", tool_name="hallucinated_bash", arguments={})
    )
    assert unk_resp.ok is False
    assert "Unknown tool 'hallucinated_bash'" in (unk_resp.error or "")
    assert "Available tools:" in (unk_resp.error or "")
    assert unk_resp.remaining_steps == 32
    with pytest.raises(KeyError, match="Unknown or expired Red session"):
        sbx.call_tool(RedToolCallRequest(session_id="no-such-session", tool_name="inspect_binary"))

    # 2. Client-side AsyncVerifierClient.call_red_tool catches legacy HTTP 404 on unknown tool
    #    while preserving HTTP 404 propagation for expired/closed sessions!
    def _legacy_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        if body["session_id"] == "expired-sess":
            return httpx.Response(404, json={"detail": "Unknown or expired Red session: 'expired-sess'"})
        return httpx.Response(
            404,
            json={"detail": f"Unknown Red tool {body['tool_name']!r}. Available: ['inspect_binary']"},
        )

    async def _check_async_verifier_404() -> None:
        avc = AsyncVerifierClient(verifier=object())
        avc._async_client = httpx.AsyncClient(
            transport=httpx.MockTransport(_legacy_handler),
            base_url="http://verifier.local",
        )
        try:
            syn = await avc.call_red_tool(
                RedToolCallRequest(session_id="live-sess", tool_name="read_file", arguments={})
            )
            assert syn.ok is False
            assert "Unknown tool 'read_file'" in (syn.error or "")
            assert syn.metadata.get("synthetic_unknown_tool") is True

            with pytest.raises(httpx.HTTPStatusError) as exc_info:
                await avc.call_red_tool(
                    RedToolCallRequest(session_id="expired-sess", tool_name="inspect_binary")
                )
            assert exc_info.value.response.status_code == 404
        finally:
            await avc._async_client.aclose()

    asyncio.run(_check_async_verifier_404())

    # 3. End-to-end concurrent batch:
    #    - ep-0 calls unknown `read_file` (legacy HTTP 404) -> receives ok=False feedback -> self-corrects & PASSES!
    #    - ep-1 raises unhandled RuntimeError -> isolated into error record without aborting ep-0/ep-2/ep-3!
    #    - ep-2 & ep-3 run normally -> PASS cleanly!
    class _Legacy404AndCrashStub(_MockVerifierStub):
        def start_red_session(self, request: StartRedSessionRequest) -> StartRedSessionResponse:
            if request.episode_id == "ep-crash":
                raise RuntimeError("boom in verifier")
            return super().start_red_session(request)

        def call_red_tool(self, request: RedToolCallRequest) -> RedToolCallResponse:
            if request.tool_name == "read_file":
                req_obj = httpx.Request("POST", "http://verifier.local/v1/session/red/tool")
                resp_obj = httpx.Response(
                    404,
                    json={"detail": "Unknown Red tool 'read_file'. Available: ['inspect_binary']"},
                    request=req_obj,
                )
                raise httpx.HTTPStatusError("404 Not Found", request=req_obj, response=resp_obj)
            return super().call_red_tool(request)

    cfg = load_config(
        configs_dir / "default_g4.yaml",
        overrides={"backend": "mock", "agentic.max_steps": 8, "agentic.max_concurrent_episodes": 4},
    )
    stub = _Legacy404AndCrashStub(sample_target_task, time_budget_sec=240.0, difficulty_tier="easy")
    ep0_turn1_obs: list[str] = []

    def multi_llm(req: InferenceRequest, _idx: int) -> str:
        turn = int(req.metadata.get("turn_index", 0))
        if req.request_id.startswith("ep-unknown-tool"):
            if turn == 0:
                return '<tool_call>{"name": "read_file", "arguments": {"path": "abi.h"}}</tool_call>'
            if turn == 1:
                ep0_turn1_obs.append(req.messages[-1]["content"])
                return (
                    '<tool_call>{"name": "compile_and_check_c", "arguments": {"c_code": '
                    + json.dumps(sample_target_task.ground_truth_c_code)
                    + "}}</tool_call>"
                )
            return (
                '<tool_call>{"name": "submit_final_c", "arguments": {"c_code": '
                + json.dumps(sample_target_task.ground_truth_c_code)
                + "}}</tool_call>"
            )
        if turn == 0:
            return '<tool_call>{"name": "inspect_binary", "arguments": {"mode": "disasm"}}</tool_call>'
        return (
            '<tool_call>{"name": "submit_final_c", "arguments": {"c_code": '
            + json.dumps(sample_target_task.ground_truth_c_code)
            + "}}</tool_call>"
        )

    runner = AsyncREAgentRunner(cfg, verifier=stub, red_backend=MockInferenceBackend(response_fn=multi_llm))
    specs = [
        AgentEpisodeSpec(task=sample_target_task, red_model=cfg.effective_red_model, episode_id="ep-unknown-tool"),
        AgentEpisodeSpec(task=sample_target_task, red_model=cfg.effective_red_model, episode_id="ep-crash"),
        AgentEpisodeSpec(task=sample_target_task, red_model=cfg.effective_red_model, episode_id="ep-peer-1"),
        AgentEpisodeSpec(task=sample_target_task, red_model=cfg.effective_red_model, episode_id="ep-peer-2"),
    ]
    results = runner.run_episodes(specs)
    assert [r["episode_id"] for r in results] == ["ep-unknown-tool", "ep-crash", "ep-peer-1", "ep-peer-2"]

    # ep-0 self-corrected after receiving ok=False + preserved remaining_probes (64) and PASSED!
    assert results[0]["red_verification"].passed is True
    assert ep0_turn1_obs
    assert "Unknown tool 'read_file'" in ep0_turn1_obs[0]
    assert '"ok": false' in ep0_turn1_obs[0]
    assert "Probes left: 64/64" in ep0_turn1_obs[0]

    # ep-1 exception was cleanly isolated into a schema-valid EpisodeRecord payload!
    assert results[1]["red_verification"].passed is False
    assert results[1]["red_verification"].failure_category == "internal_error"
    assert "RuntimeError: boom in verifier" in results[1]["error"]
    err_record = EpisodeRecord(
        episode_id=results[1]["episode_id"],
        mode="agentic_probe_red",
        task=sample_target_task,
        red_model=cfg.effective_red_model,
        red_submission=results[1]["red_submission"],
        red_verification=results[1]["red_verification"],
        red_reward=results[1]["red_reward"],
        difficulty_tier=results[1]["difficulty_tier"],
        time_budget_sec=results[1]["time_budget_sec"],
        elapsed_sec=results[1]["elapsed_sec"],
        remaining_sec=results[1]["remaining_sec"],
        inference_telemetry=results[1]["red_telemetry"],
    )
    assert err_record.red_verification is not None and not err_record.red_verification.passed

    # Peer episodes 2 & 3 completed completely unaffected!
    assert results[2]["red_verification"].passed is True
    assert results[3]["red_verification"].passed is True

