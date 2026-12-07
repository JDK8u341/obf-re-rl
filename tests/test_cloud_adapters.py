"""0-CU unit and integration tests for cloud inference, Colab CLI, RL trainer, and orchestrator.

Strict invariant: NO test in this file ever executes the real ``colab`` binary
or consumes Google Colab Compute Units.
"""

from __future__ import annotations

import base64
import gzip
import json
import subprocess
import sys
import tarfile
from pathlib import Path
from typing import Any

import httpx
import pytest

from obf_re_rl.cloud import (
    CloudBackendError,
    ColabBudgetGuard,
    ColabCLI,
    ColabCLIError,
    ColabGRPOTrainer,
    ColabInferenceBackend,
    ColabSession,
    ComputeUnitBudgetError,
    MockInferenceBackend,
    MockRLTrainer,
    NoopRLTrainer,
    OpenAICompatBackend,
    extract_framed_jsonl,
    parse_colab_usage,
    resolve_colab_gpu_flag,
    resolve_safe_dtype,
    split_reasoning_and_content,
)
from obf_re_rl.cloud.remote_worker import GRPO_STEP_SCRIPT, PROBE_MODEL_SCRIPT, SERVE_VLLM_SCRIPT
from obf_re_rl.cloud.remote_worker.grpo_step import compute_group_advantages
from obf_re_rl.cloud.remote_worker.probe_model import JSONL_BEGIN_MARKER, JSONL_END_MARKER
from obf_re_rl.orchestrator import (
    EpisodeOrchestrator,
    VerifierClient,
    build_blue_messages,
    build_red_messages,
    extract_c_code,
    get_prompt_strategy,
    load_config,
    resolve_model_for_hardware,
    resolve_model_spec,
)
from obf_re_rl.orchestrator.loop import main as cli_main
from obf_re_rl.protocol import (
    HardwareProfile,
    HealthResponse,
    InferenceRequest,
    InferenceResponse,
    ListTasksResponse,
    ModelSpec,
    RewardBreakdown,
    RolloutBatch,
    RolloutSample,
    SampleTaskResponse,
    ScoreEpisodeResponse,
    StaticMetrics,
    TargetFunctionSpec,
    TaskSummary,
    VerificationResult,
    VerifyDeobfuscationResponse,
    VerifyObfuscationResponse,
)


def _make_colab_usage_stdout(
    *,
    balance: float = 2500.0,
    rate: float = 0.0,
    active: int = 0,
) -> str:
    return (
        f"Current balance: {balance:.2f} compute units\n"
        f"Usage rate: {rate:.2f} / hr\n"
        f"Active assignments: {active}\n"
    )


def _assert_never_real_colab_cmd(cmd: Any) -> None:
    text = " ".join(str(x) for x in cmd) if isinstance(cmd, (list, tuple)) else str(cmd)
    if "colab" in text:
        raise AssertionError(f"Test attempted to execute real colab CLI command: {text}")


@pytest.fixture(autouse=True)
def _block_real_colab_subprocess(monkeypatch: pytest.MonkeyPatch) -> None:
    """Safety net guaranteeing zero real `colab` CLI calls can ever occur during tests."""
    real_run = subprocess.run

    def _guarded_run(cmd: Any, *args: Any, **kwargs: Any) -> subprocess.CompletedProcess[Any]:
        _assert_never_real_colab_cmd(cmd)
        return real_run(cmd, *args, **kwargs)

    monkeypatch.setattr(subprocess, "run", _guarded_run)


# ---------------------------------------------------------------------------
# 1. GPU Tier Flag Resolution & T4 BF16 Safety Guards
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("gpu_tier", "high_mem", "expected"),
    [
        ("T4", False, ("T4", False)),
        ("T4", True, ("T4", True)),
        ("L4", False, ("L4", False)),
        ("L4", True, ("L4", False)),  # L4 has a single shape; --high-mem ignored
        ("A100", False, ("A100", False)),
        ("A100", True, ("A100", True)),
        ("A100_80GB", False, ("A100", True)),
        ("H100", False, ("H100", False)),
    ],
)
def test_resolve_colab_gpu_flag(
    gpu_tier: str,
    high_mem: bool,
    expected: tuple[str, bool],
) -> None:
    assert resolve_colab_gpu_flag(gpu_tier, high_mem=high_mem) == expected


@pytest.mark.parametrize("bad_tier", ["LOCAL_CPU", "LOCAL_GPU", "EXTERNAL_API", "V100", ""])
def test_resolve_colab_gpu_flag_rejects_unsupported(bad_tier: str) -> None:
    with pytest.raises(ValueError, match="Unsupported Colab GPU tier"):
        resolve_colab_gpu_flag(bad_tier)


def test_resolve_safe_dtype_and_hardware_coercion(
    t4_hardware: HardwareProfile,
    l4_hardware: HardwareProfile,
    sample_model_spec: ModelSpec,
) -> None:
    assert resolve_safe_dtype("auto", t4_hardware) == "float16"
    assert resolve_safe_dtype("float16", t4_hardware) == "float16"
    with pytest.raises(ValueError, match="bfloat16"):
        resolve_safe_dtype("bfloat16", t4_hardware)

    assert resolve_safe_dtype("auto", l4_hardware) == "bfloat16"
    assert resolve_safe_dtype("bfloat16", l4_hardware) == "bfloat16"

    bf16_model = sample_model_spec.model_copy(update={"dtype": "bfloat16", "max_model_len": 16384})
    adapted_t4 = resolve_model_for_hardware(bf16_model, t4_hardware)
    assert adapted_t4.dtype == "float16"
    assert adapted_t4.quantization == "nf4"
    assert adapted_t4.max_model_len == 4096


def test_l4_probe_candidates_preserve_explicit_bf16_without_forced_nf4(configs_dir: Path) -> None:
    """L4 probe candidates explicitly specifying quantization='none' (BF16 vLLM) must not be silently forced to nf4."""
    cfg = load_config(configs_dir / "default_l4.yaml")
    # Every probe candidate in default_l4.yaml specifies dtype=bfloat16 and quantization=none
    # (for vLLM BF16 inference with prefix caching, rather than 4-bit NF4 transformers fallback).
    for cand in cfg.probe.candidates:
        if cand.quantization == "none" and cand.dtype == "bfloat16":
            resolved = resolve_model_for_hardware(cand, cfg.hardware)
            assert resolved.quantization == "none", (
                f"Candidate {cand.model_id} explicitly set quantization='none' for BF16 vLLM "
                f"probing on L4, but resolve_model_for_hardware overwrote it to {resolved.quantization!r}!"
            )


# ---------------------------------------------------------------------------
# 2. Colab CLI Usage Parsing, Budget Guard, and Guaranteed `colab stop`
# ---------------------------------------------------------------------------


def test_parse_colab_usage_and_errors() -> None:
    info = parse_colab_usage(_make_colab_usage_stdout(balance=2489.5, rate=4.5, active=1))
    assert info.current_balance == pytest.approx(2489.5)
    assert info.usage_rate_per_hour == pytest.approx(4.5)
    assert info.active_assignments == 1

    with pytest.raises(ColabCLIError, match="Failed to parse"):
        parse_colab_usage("unexpected garbage output")


def test_colab_budget_guard_blocks_before_allocation(l4_hardware: HardwareProfile) -> None:
    calls: list[list[str]] = []

    def _runner_low_balance(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        calls.append(list(cmd))
        return subprocess.CompletedProcess(
            cmd, 0, stdout=_make_colab_usage_stdout(balance=3.0, rate=0.0, active=0), stderr=""
        )

    cli = ColabCLI(runner=_runner_low_balance)
    guard = ColabBudgetGuard(cli, l4_hardware, min_balance_cu=10.0, max_cu_budget=25.0)
    with pytest.raises(ComputeUnitBudgetError, match="below safety floor"):
        guard.check_before_allocate(estimated_minutes=5.0)
    assert len(calls) == 1 and calls[0][1] == "usage"

    # Active assignment cap check
    def _runner_too_many_active(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(
            cmd, 0, stdout=_make_colab_usage_stdout(balance=2000.0, rate=4.5, active=2), stderr=""
        )

    guard_active = ColabBudgetGuard(
        ColabCLI(runner=_runner_too_many_active),
        l4_hardware,
        min_balance_cu=10.0,
        max_active_assignments=2,
    )
    with pytest.raises(ComputeUnitBudgetError, match="Active Colab assignments"):
        guard_active.check_before_allocate(estimated_minutes=5.0)

    # Run CU budget cap check
    def _runner_ok(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(
            cmd, 0, stdout=_make_colab_usage_stdout(balance=2500.0, rate=0.0, active=0), stderr=""
        )

    guard_cap = ColabBudgetGuard(ColabCLI(runner=_runner_ok), l4_hardware, max_cu_budget=0.5)
    with pytest.raises(ComputeUnitBudgetError, match="exceed remaining run budget"):
        guard_cap.check_before_allocate(estimated_minutes=20.0)


def test_colab_session_guaranteed_stop_on_exception(l4_hardware: HardwareProfile) -> None:
    recorded_cmds: list[list[str]] = []

    def _fake_runner(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        recorded_cmds.append(list(cmd))
        sub = cmd[1]
        if sub == "usage":
            return subprocess.CompletedProcess(cmd, 0, stdout=_make_colab_usage_stdout(), stderr="")
        if sub == "exec":
            return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="OOM inside GPU script")
        return subprocess.CompletedProcess(cmd, 0, stdout="ok", stderr="")

    cli = ColabCLI(runner=_fake_runner)
    guard = ColabBudgetGuard(cli, l4_hardware, min_balance_cu=10.0)

    with pytest.raises(ColabCLIError, match="OOM inside GPU script"), ColabSession(
        cli,
        l4_hardware,
        session_name="obf-test-err",
        budget_guard=guard,
        install_packages=["vllm"],
    ) as sess:
        assert sess.active
        sess.exec_file("/tmp/dummy.py")

    subcommands = [c[1] for c in recorded_cmds]
    assert subcommands == ["usage", "new", "install", "exec", "stop"]
    # Verify exact `--gpu L4` and `-s obf-test-err` flags on `new` and `stop`
    new_cmd = recorded_cmds[1]
    assert "--gpu" in new_cmd and new_cmd[new_cmd.index("--gpu") + 1] == "L4"
    assert "--high-mem" not in new_cmd
    stop_cmd = recorded_cmds[-1]
    assert stop_cmd[1:] == ["stop", "-s", "obf-test-err"]
    assert not sess.active


def test_colab_session_stops_if_install_fails(t4_hardware: HardwareProfile) -> None:
    recorded_cmds: list[list[str]] = []

    def _fake_runner(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        recorded_cmds.append(list(cmd))
        sub = cmd[1]
        if sub == "usage":
            return subprocess.CompletedProcess(cmd, 0, stdout=_make_colab_usage_stdout(), stderr="")
        if sub == "install":
            return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="pip install failed")
        return subprocess.CompletedProcess(cmd, 0, stdout="ok", stderr="")

    cli = ColabCLI(runner=_fake_runner)
    with pytest.raises(ColabCLIError, match="pip install failed"), ColabSession(
        cli,
        t4_hardware,
        session_name="obf-install-fail",
        budget_guard=ColabBudgetGuard(cli, t4_hardware),
        install_packages=["bitsandbytes"],
    ):
        pass

    assert [c[1] for c in recorded_cmds] == ["usage", "new", "install", "stop"]
    assert "--gpu" in recorded_cmds[1] and recorded_cmds[1][recorded_cmds[1].index("--gpu") + 1] == "T4"


# ---------------------------------------------------------------------------
# 3. ColabInferenceBackend (T4 / L4 / A100 managed + ephemeral) & ColabGRPOTrainer
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("tier", "high_mem", "expected_gpu_flag", "expect_high_mem_flag"),
    [
        ("T4", False, "T4", False),
        ("L4", False, "L4", False),
        ("A100", True, "A100", True),
        ("A100_80GB", False, "A100", True),
    ],
)
def test_colab_inference_backend_managed_lifecycle_and_flags(
    tier: str,
    high_mem: bool,
    expected_gpu_flag: str,
    expect_high_mem_flag: bool,
    sample_model_spec: ModelSpec,
) -> None:
    supports_bf16 = tier != "T4"
    hw = HardwareProfile(
        name=f"hw_{tier}",
        gpu_tier=tier,  # type: ignore[arg-type]
        vram_gb=16.0 if tier == "T4" else (24.0 if tier == "L4" else 40.0),
        supports_bf16=supports_bf16,
        preferred_dtype="bfloat16" if supports_bf16 else "float16",
        default_quantization="nf4" if tier == "T4" else "none",
        high_mem=high_mem,
        estimated_cu_per_hour=1.9 if tier == "T4" else (4.5 if tier == "L4" else 13.5),
    )

    recorded_cmds: list[list[str]] = []
    uploaded_payloads: list[str] = []

    def _fake_runner(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        recorded_cmds.append(list(cmd))
        sub = cmd[1]
        if sub == "usage":
            return subprocess.CompletedProcess(cmd, 0, stdout=_make_colab_usage_stdout(), stderr="")
        if sub == "upload":
            uploaded_payloads.append(Path(cmd[4]).read_text(encoding="utf-8"))
        if sub == "download":
            # Write synthetic InferenceResponse JSONL to local_path (cmd[5])
            local_dest = Path(cmd[5])
            resp_obj = {
                "request_id": "req-managed-1",
                "task_id": "t1",
                "model_id": sample_model_spec.model_id,
                "completions": ["```c\nint target_fn(int x) { return x; }\n```"],
                "reasoning_traces": ["analyzed"],
                "finish_reasons": ["stop"],
                "prompt_tokens": 32,
                "completion_tokens": 16,
                "latency_ms": 120.0,
                "tokens_per_sec": 133.3,
                "peak_vram_gb": 6.4,
            }
            local_dest.write_text(json.dumps(resp_obj) + "\n", encoding="utf-8")
        return subprocess.CompletedProcess(cmd, 0, stdout="ok", stderr="")

    cli = ColabCLI(runner=_fake_runner)
    backend = ColabInferenceBackend(hw, execution_mode="managed", cli=cli)
    req = InferenceRequest(
        request_id="req-managed-1",
        task_id="t1",
        role="red",
        model=sample_model_spec,
        messages=[{"role": "user", "content": "decompile this asm"}],
    )
    resp = backend.generate(req)

    assert resp.request_id == "req-managed-1"
    assert resp.backend == "colab"
    assert resp.gpu_tier == tier
    assert len(resp.completions) == 1

    # Verify CLI lifecycle and exact flags
    assert [c[1] for c in recorded_cmds] == ["usage", "new", "upload", "exec", "download", "stop"]
    new_cmd = recorded_cmds[1]
    assert new_cmd[new_cmd.index("--gpu") + 1] == expected_gpu_flag
    assert ("--high-mem" in new_cmd) is expect_high_mem_flag

    # Verify ONLY InferenceRequest JSONL was uploaded
    assert len(uploaded_payloads) == 1
    uploaded_req = json.loads(uploaded_payloads[0].strip())
    assert uploaded_req["request_id"] == "req-managed-1"
    assert "original_c_code" not in uploaded_payloads[0]

    # Verify exec ran probe_model.py with safe dtype env
    exec_cmd = recorded_cmds[3]
    assert str(PROBE_MODEL_SCRIPT) in exec_cmd
    env_pairs = [exec_cmd[i + 1] for i, tok in enumerate(exec_cmd) if tok == "--env"]
    env_map = dict(pair.split("=", 1) for pair in env_pairs)
    assert env_map["OBF_RE_RL_DTYPE"] == ("float16" if tier == "T4" else "bfloat16")


def test_colab_inference_backend_ephemeral_mode(
    t4_hardware: HardwareProfile,
    sample_model_spec: ModelSpec,
) -> None:
    recorded_cmds: list[list[str]] = []

    def _fake_runner(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        recorded_cmds.append(list(cmd))
        if cmd[1] == "usage":
            return subprocess.CompletedProcess(cmd, 0, stdout=_make_colab_usage_stdout(), stderr="")
        if cmd[1] == "run":
            resp_obj = {
                "request_id": "req-eph-1",
                "task_id": "t2",
                "model_id": sample_model_spec.model_id,
                "completions": ["```c\nint target_fn(void){return 7;}\n```"],
                "reasoning_traces": [None],
                "finish_reasons": ["stop"],
            }
            stdout = f"boot logs...\n{JSONL_BEGIN_MARKER}\n{json.dumps(resp_obj)}\n{JSONL_END_MARKER}\ndone\n"
            return subprocess.CompletedProcess(cmd, 0, stdout=stdout, stderr="")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    backend = ColabInferenceBackend(
        t4_hardware,
        execution_mode="ephemeral",
        cli=ColabCLI(runner=_fake_runner),
    )
    req = InferenceRequest(
        request_id="req-eph-1",
        task_id="t2",
        role="blue",
        model=sample_model_spec,
        messages=[{"role": "user", "content": "obfuscate"}],
    )
    resp = backend.generate(req)
    assert resp.request_id == "req-eph-1"
    assert resp.gpu_tier == "T4"

    assert [c[1] for c in recorded_cmds] == ["usage", "run"]
    run_cmd = recorded_cmds[1]
    assert run_cmd[run_cmd.index("--gpu") + 1] == "T4"
    assert "--keep" not in run_cmd
    assert "--input-b64" in run_cmd and "--stdout-jsonl" in run_cmd


def test_colab_persistent_session_does_not_double_count_cu(
    l4_hardware: HardwareProfile,
    sample_model_spec: ModelSpec,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With keep_session_alive=True, budget_guard must not double-count batch + session wall time."""
    fake_now = [1000.0]

    def _fake_monotonic() -> float:
        return fake_now[0]

    monkeypatch.setattr("obf_re_rl.cloud.colab_backend.time.monotonic", _fake_monotonic)

    def _fake_runner(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        sub = cmd[1]
        if sub == "usage":
            return subprocess.CompletedProcess(cmd, 0, stdout=_make_colab_usage_stdout(), stderr="")
        if sub == "exec":
            # Simulate 600s (10 min = 0.75 CU on L4 at 4.5 CU/hr) of execution time
            fake_now[0] += 600.0
        if sub == "download":
            Path(cmd[5]).write_text(
                json.dumps(
                    {
                        "request_id": "req-persist",
                        "model_id": sample_model_spec.model_id,
                        "completions": ["ok"],
                    }
                )
                + "\n",
                encoding="utf-8",
            )
        return subprocess.CompletedProcess(cmd, 0, stdout="ok", stderr="")

    backend = ColabInferenceBackend(
        l4_hardware,
        execution_mode="managed",
        keep_session_alive=True,
        cli=ColabCLI(runner=_fake_runner),
    )
    with backend:
        backend.generate(
            InferenceRequest(
                request_id="req-persist",
                model=sample_model_spec,
                messages=[{"role": "user", "content": "hi"}],
            )
        )
    # 600s on 4.5 CU/hr = 0.75 CU total, NOT 1.50 CU from double-counting!
    assert backend.budget_guard.cumulative_cu_used == pytest.approx(0.75, abs=1e-3)


def test_colab_grpo_trainer_downloads_checkpoint_and_hof_and_stops_on_error(
    l4_hardware: HardwareProfile,
    sample_model_spec: ModelSpec,
    tmp_path: Path,
) -> None:
    recorded_cmds: list[list[str]] = []
    ckpt_out = tmp_path / "ckpt_step_0"
    hof_root = tmp_path / "hof"

    def _fake_runner(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        recorded_cmds.append(list(cmd))
        sub = cmd[1]
        if sub == "usage":
            return subprocess.CompletedProcess(cmd, 0, stdout=_make_colab_usage_stdout(), stderr="")
        if sub == "download":
            remote_path, local_path = cmd[4], Path(cmd[5])
            if remote_path.endswith("_result.json"):
                local_path.write_text(
                    json.dumps(
                        {
                            "batch_id": "b-0",
                            "step": 0,
                            "role": "blue",
                            "loss": 0.12,
                            "kl_divergence": 0.02,
                            "mean_reward": 0.9,
                            "checkpoint_path": "/content/remote_ckpt",
                            "peak_vram_gb": 14.2,
                            "wall_time_sec": 30.0,
                        }
                    ),
                    encoding="utf-8",
                )
            elif remote_path.endswith("_ckpt.tar.gz"):
                staging = tmp_path / "_staging_ckpt"
                staging.mkdir(exist_ok=True)
                (staging / "adapter_config.json").write_text('{"r": 16}\n', encoding="utf-8")
                with tarfile.open(local_path, "w:gz") as tar:
                    tar.add(staging / "adapter_config.json", arcname="adapter_config.json")
        return subprocess.CompletedProcess(cmd, 0, stdout="ok", stderr="")

    trainer = ColabGRPOTrainer(
        l4_hardware,
        hall_of_fame_root=hof_root,
        cli=ColabCLI(runner=_fake_runner),
    )
    batch = RolloutBatch(
        batch_id="b-0",
        step=0,
        role="blue",
        model=sample_model_spec,
        hardware=l4_hardware,
        samples=[
            RolloutSample(
                sample_id="s-1",
                episode_id="ep-1",
                task_id="t1",
                role="blue",
                group_id="g1",
                messages=[{"role": "user", "content": "obf"}],
                completion="```c\nint target_fn(){return 1;}\n```",
                reward=1.0,
            ),
            RolloutSample(
                sample_id="s-2",
                episode_id="ep-2",
                task_id="t1",
                role="blue",
                group_id="g1",
                messages=[{"role": "user", "content": "obf"}],
                completion="```c\nint target_fn(){return 0;}\n```",
                reward=-1.0,
            ),
        ],
        output_checkpoint_dir=str(ckpt_out),
        hall_of_fame_snapshot=True,
    )
    res = trainer.train_step(batch)
    assert res.trainer_backend == "colab_grpo"
    assert res.checkpoint_path == str(ckpt_out)
    assert (ckpt_out / "adapter_config.json").is_file()
    assert (hof_root / "blue_step_0" / "adapter_config.json").is_file()
    assert [c[1] for c in recorded_cmds] == [
        "usage",
        "new",
        "upload",
        "exec",
        "download",
        "download",
        "stop",
    ]
    assert str(GRPO_STEP_SCRIPT) in recorded_cmds[3]

    # Now simulate exec crash -> colab stop MUST still run!
    err_cmds: list[list[str]] = []

    def _failing_runner(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        err_cmds.append(list(cmd))
        if cmd[1] == "usage":
            return subprocess.CompletedProcess(cmd, 0, stdout=_make_colab_usage_stdout(), stderr="")
        if cmd[1] == "exec":
            return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="CUDA OOM")
        return subprocess.CompletedProcess(cmd, 0, stdout="ok", stderr="")

    failing_trainer = ColabGRPOTrainer(l4_hardware, cli=ColabCLI(runner=_failing_runner))
    with pytest.raises(ColabCLIError, match="CUDA OOM"):
        failing_trainer.train_step(batch)
    assert err_cmds[-1][1] == "stop"


# ---------------------------------------------------------------------------
# 4. OpenAICompatBackend (Mocked HTTP Transport)
# ---------------------------------------------------------------------------


def test_openai_compat_chat_retries_and_reasoning_parsing(sample_model_spec: ModelSpec) -> None:
    seen_payloads: list[dict[str, Any]] = []
    attempts = {"count": 0}

    def _handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": [{"id": sample_model_spec.model_id}]})

        body = json.loads(request.content.decode("utf-8"))
        seen_payloads.append(body)
        attempts["count"] += 1
        if attempts["count"] == 1:
            return httpx.Response(503, text="temporarily overloaded")
        if request.url.path.endswith("/v1/completions"):
            return httpx.Response(
                200,
                json={
                    "model": sample_model_spec.model_id,
                    "choices": [
                        {
                            "text": "<|channel>thought\nstep 1\n<channel|>\n```c\nint f(){return 1;}\n```",
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 20},
                },
            )
        return httpx.Response(
            200,
            json={
                "model": sample_model_spec.model_id,
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "reasoning_content": "native trace",
                            "content": "```c\nint target_fn(int x){return x;}\n```",
                        },
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 40, "completion_tokens": 15},
            },
        )

    client = httpx.Client(transport=httpx.MockTransport(_handler), base_url="http://mock-vllm:8000/v1")
    backend = OpenAICompatBackend(
        base_url="http://mock-vllm:8000/v1",
        max_retries=2,
        retry_backoff_sec=0.0,
        client=client,
    )

    health = backend.health_check()
    assert health["status"] == "ok"
    assert sample_model_spec.model_id in health["models"]

    # Chat request with engine-only arg `enable_prefix_caching` on model:
    # must NOT leak engine init kwargs into the HTTP /v1/chat/completions payload!
    model_with_engine_arg = sample_model_spec.model_copy(
        update={"extra_engine_args": {"enable_prefix_caching": True}}
    )
    chat_req = InferenceRequest(
        request_id="oai-1",
        task_id="t1",
        model=model_with_engine_arg,
        messages=[{"role": "user", "content": "obfuscate"}],
        plugin_params={"chat_template_kwargs": {"enable_thinking": True}},
    )
    chat_resp = backend.generate(chat_req)
    assert attempts["count"] == 2  # Retried 503 once
    assert chat_resp.reasoning_traces == ["native trace"]
    assert "target_fn" in chat_resp.completions[0]
    assert "enable_prefix_caching" not in seen_payloads[-1], (
        "vLLM engine startup arg `enable_prefix_caching` leaked into HTTP /v1/chat/completions body!"
    )

    # Prompt-only `/v1/completions` request with Gemma-4 thought channel delimiter
    comp_req = InferenceRequest(
        request_id="oai-2",
        task_id="t2",
        model=sample_model_spec,
        prompt="decompile",
    )
    comp_resp = backend.generate(comp_req)
    assert comp_resp.reasoning_traces == ["step 1"]
    assert "int f()" in comp_resp.completions[0]


def test_openai_compat_non_retryable_400_raises(sample_model_spec: ModelSpec) -> None:
    def _bad_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(400, text="invalid parameter")

    client = httpx.Client(transport=httpx.MockTransport(_bad_handler), base_url="http://mock/v1")
    backend = OpenAICompatBackend(base_url="http://mock/v1", max_retries=2, retry_backoff_sec=0.0, client=client)
    req = InferenceRequest(request_id="bad", model=sample_model_spec, prompt="x")
    with pytest.raises(CloudBackendError, match="HTTP 400"):
        backend.generate(req)


# ---------------------------------------------------------------------------
# 5. Prompt Strategies, Thinking Parsing, Anti-Leakage & Mock Backends
# ---------------------------------------------------------------------------


def test_prompt_strategies_anti_leakage_and_spark_jinja_safety(
    sample_target_task: TargetFunctionSpec,
) -> None:
    strategies = ["default", "spark", "qwen3", "deepseek_r1", "gemma", "phi4", "llm4decompile"]
    for strat_name in strategies:
        model = ModelSpec(
            model_id=f"org/{strat_name}-model",
            prompt_strategy=strat_name,
            supports_thinking=strat_name in {"spark", "qwen3", "deepseek_r1", "gemma", "phi4"},
            thinking_mode="low",
            thinking_budget_tokens=512,
        )
        blue_msgs = build_blue_messages(sample_target_task, model)
        red_msgs = build_red_messages(sample_target_task, sample_target_task.orig_disassembly or "", model)
        assert blue_msgs and red_msgs

        # Anti-leakage: Red messages MUST NEVER contain original or perturbed C source!
        red_joined = "\n".join(m["content"] for m in red_msgs)
        assert "0x9e3779b9u" not in red_joined
        assert "acc = (acc * 0x85ebca6bu)" not in red_joined
        assert sample_target_task.exported_symbol in red_joined

        # DeepSeek-R1 / Seed-Coder / Gemma strategies must not emit role=="system"
        if strat_name in {"deepseek_r1", "gemma"}:
            assert all(m["role"] != "system" for m in blue_msgs)
            assert all(m["role"] != "system" for m in red_msgs)

    # Spark Jinja safety: thinking_mode="none" must use enable_thinking=False and NOT reasoning_effort="none"
    spark_off = ModelSpec(
        model_id="XHToken/Spark-X2.6-4B",
        prompt_strategy="spark",
        supports_thinking=True,
        thinking_mode="none",
        trust_remote_code=True,
    )
    overrides = get_prompt_strategy(spark_off).format_request_overrides(spark_off)
    assert overrides == {"chat_template_kwargs": {"enable_thinking": False}}

    spark_high = spark_off.model_copy(update={"thinking_mode": "high"})
    overrides_hi = get_prompt_strategy(spark_high).format_request_overrides(spark_high)
    assert overrides_hi == {
        "chat_template_kwargs": {"enable_thinking": True, "reasoning_effort": "high"}
    }


def test_reasoning_extraction_and_code_extraction() -> None:
    trace1, code1 = extract_c_code(
        "<think>check shifts</think>\n"
        "Signature:\n```c\nint target_fn(int x);\n```\n"
        "Implementation:\n```c\nint target_fn(int x) {\n    return x + 1;\n}\n```"
    )
    assert trace1 == "check shifts"
    assert "return x + 1;" in code1

    trace2, cleaned2 = split_reasoning_and_content(
        "<|channel>thought\nGemma trace\n<channel|>\n```c\nint target_fn(void){return 0;}\n```"
    )
    assert trace2 == "Gemma trace"
    assert "int target_fn" in cleaned2


def test_mock_backends_and_grpo_advantages(
    sample_target_task: TargetFunctionSpec,
    sample_model_spec: ModelSpec,
    tmp_path: Path,
) -> None:
    backend = MockInferenceBackend(strategy="smart_c")
    req_blue = InferenceRequest(
        request_id="mb-1",
        task_id=sample_target_task.task_id,
        role="blue",
        model=sample_model_spec,
        messages=build_blue_messages(sample_target_task, sample_model_spec),
        n=2,
        metadata={"exported_symbol": "target_fn", "source_c_code": sample_target_task.ground_truth_c_code},
    )
    resp_blue = backend.generate(req_blue)
    assert len(resp_blue.completions) == 2
    assert "volatile unsigned long long __obf_s" in resp_blue.completions[0]
    assert "__asm__" not in resp_blue.completions[0]

    cheat_backend = MockInferenceBackend(strategy="cheat_asm")
    resp_cheat = cheat_backend.generate(req_blue.model_copy(update={"n": 1}))
    assert "__asm__" in resp_cheat.completions[0]

    # Pointer return type without space before target_fn (e.g. picohttpparser ABI)
    pico_abi = (
        "#include <stddef.h>\n"
        "const char *target_fn(const char *buf, const char *buf_end, size_t last_len, int *ret);\n"
    )
    req_red_ptr = InferenceRequest(
        request_id="mb-red-ptr",
        task_id="pico_is_complete",
        role="red",
        model=sample_model_spec,
        messages=[{"role": "user", "content": f"```c\n{pico_abi}```"}],
        metadata={"exported_symbol": "target_fn", "abi_header": pico_abi},
    )
    resp_red_ptr = backend.generate(req_red_ptr)
    assert "const char * target_fn(" in resp_red_ptr.completions[0] or "const char *target_fn(" in resp_red_ptr.completions[0]

    # GRPO group advantage normalization
    advs = compute_group_advantages(
        [
            {"group_id": "g1", "reward": 1.0},
            {"group_id": "g1", "reward": -1.0},
            {"group_id": "g2", "reward": 0.5},
            {"group_id": "g2", "reward": 0.5},
        ]
    )
    assert advs[0] == pytest.approx(1.0, abs=1e-4)
    assert advs[1] == pytest.approx(-1.0, abs=1e-4)
    assert advs[2] == 0.0 and advs[3] == 0.0

    # MockRLTrainer & NoopRLTrainer
    batch = RolloutBatch(
        batch_id="mb-train",
        step=1,
        role="blue",
        model=sample_model_spec,
        samples=[
            RolloutSample(
                sample_id="s1",
                episode_id="e1",
                task_id="t1",
                role="blue",
                group_id="g1",
                completion="c1",
                reward=1.0,
            ),
            RolloutSample(
                sample_id="s2",
                episode_id="e2",
                task_id="t1",
                role="blue",
                group_id="g1",
                completion="c2",
                reward=-1.0,
            ),
        ],
    )
    mock_trainer = MockRLTrainer(checkpoint_root=tmp_path / "ckpts")
    res = mock_trainer.train_step(batch)
    assert res.estimated_cu_used == 0.0
    assert (Path(res.checkpoint_path) / "adapter_config.json").is_file()

    noop_res = NoopRLTrainer().train_step(batch)
    assert noop_res.trainer_backend == "noop"
    assert noop_res.estimated_cu_used == 0.0


# ---------------------------------------------------------------------------
# 6. Remote Worker Scripts --dry-run (0 CU)
# ---------------------------------------------------------------------------


def test_remote_worker_scripts_dry_run(
    sample_model_spec: ModelSpec,
    tmp_path: Path,
) -> None:
    # 1) probe_model.py --dry-run (ephemeral b64 -> framed stdout JSONL)
    req = InferenceRequest(
        request_id="dry-1",
        task_id="t1",
        model=sample_model_spec,
        messages=[{"role": "user", "content": "hello"}],
    )
    b64 = base64.b64encode(gzip.compress((req.model_dump_json() + "\n").encode("utf-8"))).decode("ascii")
    proc_probe = subprocess.run(
        [sys.executable, str(PROBE_MODEL_SCRIPT), "--input-b64", b64, "--stdout-jsonl", "--dry-run"],
        capture_output=True,
        text=True,
        check=True,
    )
    parsed = extract_framed_jsonl(proc_probe.stdout)
    assert len(parsed) == 1
    assert InferenceResponse.model_validate(parsed[0]).request_id == "dry-1"

    # 2) grpo_step.py --dry-run (with checkpoint archive + HoF)
    batch_file = tmp_path / "batch.json"
    result_file = tmp_path / "result.json"
    ckpt_dir = tmp_path / "dry_ckpt"
    archive_path = tmp_path / "dry_ckpt.tar.gz"
    hof_dir = tmp_path / "dry_hof"
    batch = RolloutBatch(
        batch_id="dry-grpo",
        step=0,
        role="red",
        model=sample_model_spec,
        samples=[
            RolloutSample(
                sample_id="s1",
                episode_id="e1",
                task_id="t1",
                role="red",
                group_id="g1",
                messages=[{"role": "user", "content": "asm"}],
                completion="```c\nint target_fn(){return 0;}\n```",
                reward=1.0,
            ),
            RolloutSample(
                sample_id="s2",
                episode_id="e2",
                task_id="t1",
                role="red",
                group_id="g1",
                messages=[{"role": "user", "content": "asm"}],
                completion="```c\nint target_fn(){return 1;}\n```",
                reward=0.0,
            ),
        ],
        hall_of_fame_snapshot=True,
    )
    batch_file.write_text(batch.model_dump_json(), encoding="utf-8")
    subprocess.run(
        [
            sys.executable,
            str(GRPO_STEP_SCRIPT),
            "--batch",
            str(batch_file),
            "--output-result",
            str(result_file),
            "--output-dir",
            str(ckpt_dir),
            "--archive-output",
            str(archive_path),
            "--hof-dir",
            str(hof_dir),
            "--dry-run",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert result_file.is_file()
    assert archive_path.is_file()
    assert (hof_dir / "red_step_0").is_dir()

    # 3) serve_vllm.py --dry-run (verifies command synthesis with 0 GPU)
    proc_vllm = subprocess.run(
        [
            sys.executable,
            str(SERVE_VLLM_SCRIPT),
            "--model-id",
            "deepseek-ai/DeepSeek-R1-0528-Qwen3-8B",
            "--dtype",
            "bfloat16",
            "--quantization",
            "nf4",
            "--reasoning-parser",
            "auto",
            "--dry-run",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    vllm_info = json.loads(proc_vllm.stdout)
    assert "vllm.entrypoints.openai.api_server" in vllm_info["command"]
    assert "deepseek_r1" in vllm_info["command"]


# ---------------------------------------------------------------------------
# 7. Orchestrator Loop (Mocked Verifier + Mock Backend, 0 CU) & CLI
# ---------------------------------------------------------------------------


def test_orchestrator_probe_and_self_play_with_mock_verifier(
    configs_dir: Path,
    sample_target_task: TargetFunctionSpec,
    tmp_path: Path,
) -> None:
    def _verifier_handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == "/health":
            return httpx.Response(200, json=HealthResponse(tasks_available=1).model_dump(mode="json"))
        if path == "/v1/corpus/tasks":
            return httpx.Response(
                200,
                json=ListTasksResponse(
                    tasks=[
                        TaskSummary(
                            task_id=sample_target_task.task_id,
                            project=sample_target_task.project,
                            license=sample_target_task.license,
                            source_file=sample_target_task.source_file,
                            function_name=sample_target_task.function_name,
                        )
                    ],
                    total=1,
                ).model_dump(mode="json"),
            )
        if path == "/v1/corpus/sample":
            return httpx.Response(
                200, json=SampleTaskResponse(task=sample_target_task).model_dump(mode="json")
            )
        if path == "/v1/verify/obfuscation":
            ver = VerificationResult(
                task_id=sample_target_task.task_id,
                stage="obfuscation",
                passed=True,
                compiled=True,
                sanitizer_passed=True,
                functional_equivalence=True,
                tests_passed=18,
                tests_total=18,
                orig_metrics=sample_target_task.orig_metrics,
                candidate_metrics=StaticMetrics(text_bytes=80, instruction_count=26, source_lines=20),
                disassembly=sample_target_task.orig_disassembly,
                size_ratio=3.2,
            )
            rew = RewardBreakdown(role="blue", total_reward=1.4, sla_passed=True, functional_score=1.0)
            return httpx.Response(
                200,
                json=VerifyObfuscationResponse(verification=ver, reward=rew).model_dump(mode="json"),
            )
        if path == "/v1/verify/deobfuscation":
            ver = VerificationResult(
                task_id=sample_target_task.task_id,
                stage="deobfuscation",
                passed=True,
                compiled=True,
                sanitizer_passed=True,
                functional_equivalence=True,
                tests_passed=18,
                tests_total=18,
                compression_ratio=3.1,
            )
            red_rew = RewardBreakdown(role="red", total_reward=1.6, sla_passed=True, functional_score=1.0)
            blue_rew = RewardBreakdown(role="blue", total_reward=0.4, sla_passed=True, functional_score=1.0)
            return httpx.Response(
                200,
                json=VerifyDeobfuscationResponse(
                    verification=ver, red_reward=red_rew, blue_reward=blue_rew
                ).model_dump(mode="json"),
            )
        if path == "/v1/score/episode":
            rew = RewardBreakdown(role="blue", total_reward=0.5, sla_passed=True)
            return httpx.Response(
                200, json=ScoreEpisodeResponse(blue_reward=rew, red_reward=None).model_dump(mode="json")
            )
        return httpx.Response(404)

    cfg = load_config(
        configs_dir / "default_l4.yaml",
        overrides={
            "backend": "mock",
            "grpo.enabled": True,
            "grpo.trainer_backend": "mock",
            "grpo.checkpoint_dir": str(tmp_path / "ckpts"),
            "probe.output_dir": str(tmp_path / "probe_out"),
            "self_play.output_dir": str(tmp_path / "sp_out"),
        },
    )
    verifier_client = VerifierClient(
        base_url="http://mock-verifier:8080",
        client=httpx.Client(transport=httpx.MockTransport(_verifier_handler), base_url="http://mock-verifier:8080"),
    )
    mock_inf = MockInferenceBackend(strategy="smart_c")
    mock_trainer = MockRLTrainer(checkpoint_root=tmp_path / "ckpts")
    orch = EpisodeOrchestrator(
        cfg,
        verifier=verifier_client,
        blue_backend=mock_inf,
        trainer=mock_trainer,
    )

    probe_summary = orch.run_workflow(
        "probe",
        models=[resolve_model_spec("qwen3-4b")],
        roles=["blue", "red"],
        num_tasks=2,
    )
    assert probe_summary["total_episodes"] == 4
    assert probe_summary["cumulative_cu_used"] == 0.0
    assert Path(probe_summary["episodes_jsonl"]).is_file()

    sp_summary = orch.run_workflow("self_play", num_steps=1, tasks_per_step=1, group_size=2)
    assert sp_summary["steps_completed"] == 1
    assert sp_summary["total_episodes"] == 2
    assert sp_summary["train_steps_completed"] == 2  # blue + red GRPO updates
    assert sp_summary["cumulative_cu_used"] == 0.0
    assert (tmp_path / "ckpts" / "blue_step_0" / "adapter_config.json").is_file()
    assert (tmp_path / "ckpts" / "red_step_0" / "adapter_config.json").is_file()


def test_cli_list_plugins_and_check_config(
    configs_dir: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    rc1 = cli_main(["list-plugins"])
    assert rc1 == 0
    plugins = json.loads(capsys.readouterr().out)
    assert "colab" in plugins["inference_backends"]
    assert "spark" in plugins["prompt_strategies"]

    rc2 = cli_main(
        [
            "check-config",
            "--config",
            str(configs_dir / "default_t4.yaml"),
            "--set",
            "blue_model.model_id=XHToken/Spark-X2.6-4B",
        ]
    )
    assert rc2 == 0
    report = json.loads(capsys.readouterr().out)
    assert report["status"] == "ok"
    assert report["hardware"]["gpu_tier"] == "T4"
    assert report["blue_model"]["model_id"] == "XHToken/Spark-X2.6-4B"
    assert report["blue_model"]["dtype"] == "float16"
