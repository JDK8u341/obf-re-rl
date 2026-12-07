"""Production Google Colab CLI backend for decoupled GPU inference & LoRA GRPO.

Wraps the authenticated ``/home/antigravity/.local/bin/colab`` CLI with:
    - Strict GPU tier validation (``T4``, ``L4``, ``A100``, ``A100_80GB``, ``H100``)
      so unrecognized values can never silently fall back to A100.
    - T4 Turing precision guard (blocks unsupported ``bfloat16``, enforces FP16/4-bit).
    - Pre-allocation Compute Unit (CU) balance & budget checks via ``colab usage``.
    - Both **managed persistent sessions** (``colab new`` -> ``upload`` -> ``exec``
      -> ``download`` -> guaranteed ``try...finally: colab stop``) and **ephemeral
      one-shot runs** (``colab run --gpu ...``).
    - Strict data boundary: ONLY serialized ``InferenceRequest`` JSONL or
      locally-scored ``RolloutBatch`` JSON (+ LoRA weights) cross to Colab.
"""

from __future__ import annotations

import base64
import gzip
import json
import logging
import re
import shutil
import subprocess
import tarfile
import tempfile
import time
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from obf_re_rl.cloud.base import (
    ColabCLIError,
    ComputeUnitBudgetError,
    InferenceBackend,
    RLTrainerBackend,
)
from obf_re_rl.cloud.remote_worker import GRPO_STEP_SCRIPT, PROBE_MODEL_SCRIPT
from obf_re_rl.cloud.remote_worker.probe_model import JSONL_BEGIN_MARKER, JSONL_END_MARKER
from obf_re_rl.protocol import (
    GPUTier,
    HardwareProfile,
    InferenceRequest,
    InferenceResponse,
    RolloutBatch,
    TrainStepResult,
)
from obf_re_rl.registry import INFERENCE_BACKEND_REGISTRY, TRAINER_BACKEND_REGISTRY

logger = logging.getLogger(__name__)

DEFAULT_COLAB_BIN = "/home/antigravity/.local/bin/colab"

# Allowed --gpu values accepted by `colab new` / `colab run`.
VALID_COLAB_GPU_FLAGS: frozenset[str] = frozenset({"T4", "L4", "G4", "A100", "H100"})

GPU_TIER_TO_CLI_FLAG: dict[str, str] = {
    "T4": "T4",
    "L4": "L4",
    "A100": "A100",
    "A100_80GB": "A100",
    "H100": "H100",
}

_BALANCE_RE = re.compile(r"Current balance:\s*([0-9]+(?:\.[0-9]+)?)\s*compute units", re.IGNORECASE)
_RATE_RE = re.compile(r"Usage rate:\s*([0-9]+(?:\.[0-9]+)?)\s*/\s*hr", re.IGNORECASE)
_ACTIVE_RE = re.compile(r"Active assignments:\s*([0-9]+)", re.IGNORECASE)


def resolve_colab_gpu_flag(gpu_tier: str, high_mem: bool = False) -> tuple[str, bool]:
    """Validate and translate a protocol ``GPUTier`` into ``(--gpu, --high-mem)``.

    Raises ``ValueError`` before any CLI call if ``gpu_tier`` is unsupported,
    preventing Colab CLI's silent fallback to A100 on unknown values.
    """
    if gpu_tier not in GPU_TIER_TO_CLI_FLAG:
        supported = ", ".join(sorted(GPU_TIER_TO_CLI_FLAG))
        raise ValueError(
            f"Unsupported Colab GPU tier {gpu_tier!r}. Supported tiers: {supported}."
        )
    cli_gpu = GPU_TIER_TO_CLI_FLAG[gpu_tier]
    # Per `colab new --help`, --high-mem is ignored for L4 (single machine shape).
    use_high_mem = bool(high_mem or gpu_tier == "A100_80GB") and cli_gpu != "L4"
    return cli_gpu, use_high_mem


def resolve_safe_dtype(requested_dtype: str, hardware: HardwareProfile) -> str:
    """Resolve weight/compute dtype respecting T4's lack of native BF16."""
    if hardware.gpu_tier == "T4" or not hardware.supports_bf16:
        if requested_dtype == "bfloat16":
            raise ValueError(
                "Hardware profile does not support bfloat16 (e.g. T4 Turing sm_75); "
                "use 'float16' or 'auto'."
            )
        if requested_dtype == "auto":
            return "float16"
        return requested_dtype
    if requested_dtype == "auto":
        return hardware.preferred_dtype
    return requested_dtype


@dataclass(frozen=True)
class ColabUsageInfo:
    """Structured output parsed from ``colab usage``."""

    current_balance: float
    usage_rate_per_hour: float
    active_assignments: int
    raw_output: str = ""


def parse_colab_usage(stdout: str) -> ColabUsageInfo:
    """Parse stdout of ``colab usage`` into a :class:`ColabUsageInfo`."""
    bal_m = _BALANCE_RE.search(stdout)
    if not bal_m:
        raise ColabCLIError(
            f"Failed to parse compute unit balance from `colab usage` output: {stdout!r}",
            stdout=stdout,
        )
    rate_m = _RATE_RE.search(stdout)
    active_m = _ACTIVE_RE.search(stdout)
    return ColabUsageInfo(
        current_balance=float(bal_m.group(1)),
        usage_rate_per_hour=float(rate_m.group(1)) if rate_m else 0.0,
        active_assignments=int(active_m.group(1)) if active_m else 0,
        raw_output=stdout,
    )


def extract_framed_jsonl(stdout: str) -> list[dict[str, Any]]:
    """Extract JSONL objects framed by ``JSONL_BEGIN_MARKER`` .. ``JSONL_END_MARKER``."""
    start = stdout.find(JSONL_BEGIN_MARKER)
    end = stdout.find(JSONL_END_MARKER)
    if start == -1 or end == -1 or end <= start:
        raise ColabCLIError(
            "Expected framed JSONL markers in remote worker stdout, but markers were missing.",
            stdout=stdout,
        )
    body = stdout[start + len(JSONL_BEGIN_MARKER) : end]
    return [json.loads(line) for line in body.splitlines() if line.strip()]


class ColabCLI:
    """Thin, testable subprocess wrapper around ``/home/antigravity/.local/bin/colab``."""

    def __init__(
        self,
        colab_bin: str = DEFAULT_COLAB_BIN,
        *,
        config_path: str | None = None,
        runner: Callable[..., subprocess.CompletedProcess[str]] | None = None,
    ) -> None:
        self.colab_bin = colab_bin
        self.config_path = config_path
        self._runner = runner

    def _base_cmd(self) -> list[str]:
        cmd = [self.colab_bin]
        if self.config_path:
            cmd.extend(["--config", self.config_path])
        return cmd

    def _invoke(
        self,
        args: Sequence[str],
        *,
        timeout: float | None = None,
        check: bool = True,
    ) -> subprocess.CompletedProcess[str]:
        cmd = [*self._base_cmd(), *args]
        run_fn = self._runner if self._runner is not None else subprocess.run
        try:
            proc = run_fn(
                cmd,
                capture_output=True,
                text=True,
                timeout=timeout,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise ColabCLIError(
                f"Colab CLI command timed out after {timeout}s: {' '.join(cmd)}",
                command=cmd,
                stdout=str(exc.stdout or ""),
                stderr=str(exc.stderr or ""),
            ) from exc
        except OSError as exc:
            raise ColabCLIError(
                f"Failed to execute Colab CLI {self.colab_bin!r}: {exc}",
                command=cmd,
            ) from exc

        if check and proc.returncode != 0:
            raise ColabCLIError(
                f"Colab CLI exited with code {proc.returncode}: {' '.join(cmd)}\n"
                f"stderr: {proc.stderr.strip()}",
                returncode=proc.returncode,
                stdout=proc.stdout,
                stderr=proc.stderr,
                command=cmd,
            )
        return proc

    def usage(self, *, timeout: float = 30.0) -> ColabUsageInfo:
        """Query account CU balance and usage rate (0 CU cost)."""
        proc = self._invoke(["usage"], timeout=timeout)
        return parse_colab_usage(proc.stdout)

    def sessions(self, *, timeout: float = 30.0) -> str:
        """List active server-side Colab sessions (0 CU cost)."""
        proc = self._invoke(["sessions"], timeout=timeout)
        return proc.stdout.strip()

    def new_session(
        self,
        session_name: str,
        *,
        gpu_tier: GPUTier,
        high_mem: bool = False,
        timeout: float = 180.0,
    ) -> str:
        """Provision a named Colab GPU runtime."""
        cli_gpu, use_high_mem = resolve_colab_gpu_flag(gpu_tier, high_mem=high_mem)
        args = ["new", "-s", session_name, "--gpu", cli_gpu]
        if use_high_mem:
            args.append("--high-mem")
        proc = self._invoke(args, timeout=timeout)
        return proc.stdout.strip()

    def upload(
        self,
        session_name: str,
        local_path: str | Path,
        remote_path: str,
        *,
        timeout: float = 120.0,
    ) -> None:
        self._invoke(
            ["upload", "-s", session_name, str(local_path), remote_path],
            timeout=timeout,
        )

    def download(
        self,
        session_name: str,
        remote_path: str,
        local_path: str | Path,
        *,
        timeout: float = 120.0,
    ) -> None:
        Path(local_path).parent.mkdir(parents=True, exist_ok=True)
        self._invoke(
            ["download", "-s", session_name, remote_path, str(local_path)],
            timeout=timeout,
        )

    def install(
        self,
        session_name: str,
        packages: Sequence[str],
        *,
        timeout: float = 300.0,
    ) -> str:
        if not packages:
            return ""
        proc = self._invoke(["install", "-s", session_name, *packages], timeout=timeout)
        return proc.stdout.strip()

    def exec_file(
        self,
        session_name: str,
        script_path: str | Path,
        *,
        env: Mapping[str, str] | None = None,
        timeout: float = 900.0,
    ) -> subprocess.CompletedProcess[str]:
        args = [
            "exec",
            "-s",
            session_name,
            "-f",
            str(script_path),
            "--timeout",
            str(timeout),
        ]
        if env:
            for k, v in env.items():
                args.extend(["--env", f"{k}={v}"])
        return self._invoke(args, timeout=timeout + 60.0)

    def run_ephemeral(
        self,
        script_path: str | Path,
        *,
        gpu_tier: GPUTier,
        session_name: str | None = None,
        high_mem: bool = False,
        env: Mapping[str, str] | None = None,
        timeout: float = 900.0,
        keep: bool = False,
        script_args: Sequence[str] = (),
    ) -> subprocess.CompletedProcess[str]:
        """Run a one-shot Python script via ``colab run`` with auto VM teardown."""
        cli_gpu, use_high_mem = resolve_colab_gpu_flag(gpu_tier, high_mem=high_mem)
        args: list[str] = ["run", "--gpu", cli_gpu, "--timeout", str(timeout)]
        if session_name:
            args.extend(["-s", session_name])
        if use_high_mem:
            args.append("--high-mem")
        if keep:
            args.append("--keep")
        if env:
            for k, v in env.items():
                args.extend(["--env", f"{k}={v}"])
        args.append(str(script_path))
        args.extend(script_args)
        return self._invoke(args, timeout=timeout + 120.0)

    def stop(self, session_name: str, *, timeout: float = 60.0) -> None:
        self._invoke(["stop", "-s", session_name], timeout=timeout)


class ColabBudgetGuard:
    """Enforces Compute Unit balance floors and per-run CU caps before allocation."""

    def __init__(
        self,
        cli: ColabCLI,
        hardware: HardwareProfile,
        *,
        min_balance_cu: float = 5.0,
        max_cu_budget: float | None = None,
        max_active_assignments: int | None = None,
    ) -> None:
        self.cli = cli
        self.hardware = hardware
        self.min_balance_cu = float(min_balance_cu)
        self.max_cu_budget = (
            float(max_cu_budget) if max_cu_budget is not None else float(hardware.max_cu_budget)
        )
        self.max_active_assignments = max_active_assignments
        self.cumulative_cu_used: float = 0.0
        self.last_usage: ColabUsageInfo | None = None

    @property
    def remaining_budget_cu(self) -> float:
        return max(0.0, self.max_cu_budget - self.cumulative_cu_used)

    def estimate_job_cu(self, estimated_minutes: float) -> float:
        return round((max(estimated_minutes, 0.0) / 60.0) * self.hardware.estimated_cu_per_hour, 4)

    def check_before_allocate(self, *, estimated_minutes: float = 2.0) -> ColabUsageInfo:
        """Query ``colab usage`` and verify CU balance & run cap before provisioning."""
        usage = self.cli.usage()
        self.last_usage = usage
        est_cu = self.estimate_job_cu(estimated_minutes)

        if usage.current_balance < self.min_balance_cu:
            raise ComputeUnitBudgetError(
                f"Colab CU balance ({usage.current_balance:.2f}) is below safety floor "
                f"({self.min_balance_cu:.2f} CU). Refusing to allocate {self.hardware.gpu_tier}."
            )
        if self.max_cu_budget <= 0.0 or self.cumulative_cu_used >= self.max_cu_budget:
            raise ComputeUnitBudgetError(
                f"Run CU budget exhausted ({self.cumulative_cu_used:.2f} / "
                f"{self.max_cu_budget:.2f} CU). Refusing to allocate {self.hardware.gpu_tier}."
            )
        if self.cumulative_cu_used + est_cu > self.max_cu_budget:
            raise ComputeUnitBudgetError(
                f"Estimated job cost ({est_cu:.3f} CU on {self.hardware.gpu_tier}) would exceed "
                f"remaining run budget ({self.remaining_budget_cu:.3f} CU)."
            )
        if usage.current_balance < est_cu:
            raise ComputeUnitBudgetError(
                f"Account CU balance ({usage.current_balance:.2f}) is insufficient for "
                f"estimated job cost ({est_cu:.3f} CU)."
            )
        if (
            self.max_active_assignments is not None
            and usage.active_assignments >= self.max_active_assignments
        ):
            raise ComputeUnitBudgetError(
                f"Active Colab assignments ({usage.active_assignments}) reached cap "
                f"({self.max_active_assignments}). Stop stale sessions before allocating."
            )
        return usage

    def record_elapsed_seconds(self, elapsed_sec: float) -> float:
        used = round((max(elapsed_sec, 0.0) / 3600.0) * self.hardware.estimated_cu_per_hour, 5)
        self.cumulative_cu_used = round(self.cumulative_cu_used + used, 5)
        return used


class ColabSession:
    """Managed Colab runtime lifecycle with guaranteed ``colab stop`` teardown."""

    def __init__(
        self,
        cli: ColabCLI,
        hardware: HardwareProfile,
        *,
        session_name: str,
        budget_guard: ColabBudgetGuard | None = None,
        estimated_minutes: float = 2.0,
        install_packages: Sequence[str] = (),
    ) -> None:
        self.cli = cli
        self.hardware = hardware
        self.session_name = session_name
        self.budget_guard = budget_guard
        self.estimated_minutes = estimated_minutes
        self.install_packages = list(install_packages)
        self._active = False
        self._stopped = False
        self._started_monotonic: float | None = None
        self._accounted_monotonic: float | None = None
        self.estimated_cu_used: float = 0.0

    @property
    def active(self) -> bool:
        return self._active and not self._stopped

    def record_elapsed_since_last(self) -> float:
        """Meter only elapsed wall time since the previous watermark (no double-counting)."""
        if self._started_monotonic is None:
            return 0.0
        now = time.monotonic()
        since = (
            self._accounted_monotonic
            if self._accounted_monotonic is not None
            else self._started_monotonic
        )
        delta = max(0.0, now - since)
        self._accounted_monotonic = now
        if self.budget_guard is not None:
            used = self.budget_guard.record_elapsed_seconds(delta)
        else:
            used = round((delta / 3600.0) * self.hardware.estimated_cu_per_hour, 5)
        self.estimated_cu_used = round(self.estimated_cu_used + used, 5)
        return used

    def start(self) -> ColabSession:
        if self.budget_guard is not None:
            self.budget_guard.check_before_allocate(estimated_minutes=self.estimated_minutes)
        self.cli.new_session(
            self.session_name,
            gpu_tier=self.hardware.gpu_tier,
            high_mem=self.hardware.high_mem,
        )
        self._active = True
        self._stopped = False
        now = time.monotonic()
        self._started_monotonic = now
        self._accounted_monotonic = now

        if self.install_packages:
            try:
                self.cli.install(self.session_name, self.install_packages)
            except Exception:
                self.stop(suppress_errors=True)
                raise
        return self

    def upload(self, local_path: str | Path, remote_path: str) -> None:
        self.cli.upload(self.session_name, local_path, remote_path)

    def download(self, remote_path: str, local_path: str | Path) -> None:
        self.cli.download(self.session_name, remote_path, local_path)

    def exec_file(
        self,
        script_path: str | Path,
        *,
        env: Mapping[str, str] | None = None,
        timeout: float = 900.0,
    ) -> subprocess.CompletedProcess[str]:
        return self.cli.exec_file(self.session_name, script_path, env=env, timeout=timeout)

    def stop(self, *, suppress_errors: bool = False) -> None:
        if not self._active or self._stopped:
            return
        try:
            self.cli.stop(self.session_name)
        except Exception as exc:
            logger.error("Failed to stop Colab session %s: %s", self.session_name, exc)
            if not suppress_errors:
                raise
        finally:
            self._stopped = True
            self._active = False
            self.record_elapsed_since_last()

    def __enter__(self) -> ColabSession:
        return self.start()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        # Always tear down VM even when an exception occurred inside the `with` block.
        self.stop(suppress_errors=exc_type is not None)


@INFERENCE_BACKEND_REGISTRY.register("colab")
class ColabInferenceBackend(InferenceBackend):
    """Cloud inference backend executing ONLY batch inference on Google Colab GPUs."""

    backend_kind: str = "colab"

    def __init__(
        self,
        hardware: HardwareProfile,
        *,
        colab_bin: str = DEFAULT_COLAB_BIN,
        config_path: str | None = None,
        execution_mode: Literal["managed", "ephemeral"] = "managed",
        keep_session_alive: bool = False,
        engine: Literal["auto", "vllm", "transformers"] = "auto",
        min_balance_cu: float = 5.0,
        max_cu_budget: float | None = None,
        max_active_assignments: int | None = None,
        timeout_sec: float = 900.0,
        gpu_memory_utilization: float = 0.88,
        install_packages: Sequence[str] = (),
        session_prefix: str = "obf-re-rl",
        remote_work_dir: str = "/content/obf_re_rl",
        cli: ColabCLI | None = None,
    ) -> None:
        # Validate GPU tier & precision up front before any runtime call.
        resolve_colab_gpu_flag(hardware.gpu_tier, high_mem=hardware.high_mem)
        self.hardware = hardware
        self.execution_mode = execution_mode
        self.keep_session_alive = bool(keep_session_alive)
        self.engine = engine
        self.timeout_sec = float(timeout_sec)
        self.gpu_memory_utilization = float(gpu_memory_utilization)
        self.install_packages = list(install_packages)
        self.session_prefix = session_prefix
        self.remote_work_dir = remote_work_dir.rstrip("/")

        self.cli = cli if cli is not None else ColabCLI(colab_bin=colab_bin, config_path=config_path)
        self.budget_guard = ColabBudgetGuard(
            self.cli,
            hardware,
            min_balance_cu=min_balance_cu,
            max_cu_budget=max_cu_budget,
            max_active_assignments=max_active_assignments,
        )
        self._persistent_session: ColabSession | None = None

    def _make_session_name(self, suffix: str = "infer") -> str:
        return f"{self.session_prefix}-{suffix}-{uuid.uuid4().hex[:6]}"

    def open_session(
        self,
        session_name: str | None = None,
        *,
        estimated_minutes: float = 2.0,
    ) -> ColabSession:
        return ColabSession(
            self.cli,
            self.hardware,
            session_name=session_name or self._make_session_name("infer"),
            budget_guard=self.budget_guard,
            estimated_minutes=estimated_minutes,
            install_packages=self.install_packages,
        )

    def _serialize_requests_jsonl(self, requests: Sequence[InferenceRequest]) -> str:
        lines: list[str] = []
        for req in requests:
            # Verify dtype safety against T4 before shipping.
            resolve_safe_dtype(req.model.dtype, self.hardware)
            lines.append(req.model_dump_json())
        return "\n".join(lines) + ("\n" if lines else "")

    def _resolve_quantization(self, request: InferenceRequest) -> str:
        model = request.model
        if model.quantization != "none" or "quantization" in model.model_fields_set:
            return model.quantization
        return self.hardware.default_quantization

    def _build_worker_env(
        self,
        *,
        requests: Sequence[InferenceRequest],
        remote_in: str,
        remote_out: str,
        remote_tel: str,
    ) -> dict[str, str]:
        first_model = requests[0].model
        dtype = resolve_safe_dtype(first_model.dtype, self.hardware)
        quant = self._resolve_quantization(requests[0])
        max_len = min(first_model.max_model_len, self.hardware.max_context_tokens)
        env = {
            "OBF_RE_RL_INPUT_PATH": remote_in,
            "OBF_RE_RL_OUTPUT_PATH": remote_out,
            "OBF_RE_RL_TELEMETRY_PATH": remote_tel,
            "OBF_RE_RL_ENGINE": self.engine,
            "OBF_RE_RL_DTYPE": dtype,
            "OBF_RE_RL_QUANTIZATION": quant,
            "OBF_RE_RL_MAX_MODEL_LEN": str(max_len),
            "OBF_RE_RL_GPU_MEM_UTIL": str(self.gpu_memory_utilization),
            "OBF_RE_RL_BATCH_SIZE": str(self.hardware.max_batch_size),
            "OBF_RE_RL_GPU_TIER": self.hardware.gpu_tier,
        }
        if first_model.trust_remote_code:
            env["OBF_RE_RL_TRUST_REMOTE_CODE"] = "1"
        return env

    def _parse_responses(
        self,
        raw_dicts: Sequence[dict[str, Any]],
        *,
        total_cu_used: float,
    ) -> list[InferenceResponse]:
        per_req_cu = round(total_cu_used / max(len(raw_dicts), 1), 6)
        responses: list[InferenceResponse] = []
        for item in raw_dicts:
            enriched = dict(item)
            enriched.setdefault("backend", self.backend_kind)
            enriched["gpu_tier"] = self.hardware.gpu_tier
            enriched["estimated_cu_used"] = per_req_cu
            responses.append(InferenceResponse.model_validate(enriched))
        return responses

    def _run_managed_batch(
        self,
        requests: Sequence[InferenceRequest],
        jsonl_payload: str,
    ) -> list[InferenceResponse]:
        batch_tag = uuid.uuid4().hex[:8]
        remote_in = f"{self.remote_work_dir}/{batch_tag}_requests.jsonl"
        remote_out = f"{self.remote_work_dir}/{batch_tag}_responses.jsonl"
        remote_tel = f"{self.remote_work_dir}/{batch_tag}_telemetry.json"
        worker_env = self._build_worker_env(
            requests=requests,
            remote_in=remote_in,
            remote_out=remote_out,
            remote_tel=remote_tel,
        )

        with tempfile.TemporaryDirectory(prefix="obf_re_rl_colab_") as tmpdir:
            local_in = Path(tmpdir) / "requests.jsonl"
            local_out = Path(tmpdir) / "responses.jsonl"
            local_in.write_text(jsonl_payload, encoding="utf-8")

            if self.keep_session_alive:
                if self._persistent_session is None or not self._persistent_session.active:
                    self._persistent_session = self.open_session(
                        self._make_session_name("persist"),
                        estimated_minutes=max(2.0, len(requests) * 0.25),
                    ).start()
                sess = self._persistent_session
                sess.upload(local_in, remote_in)
                sess.exec_file(PROBE_MODEL_SCRIPT, env=worker_env, timeout=self.timeout_sec)
                sess.download(remote_out, local_out)
                cu_used = sess.record_elapsed_since_last()
            else:
                with self.open_session(
                    self._make_session_name("batch"),
                    estimated_minutes=max(1.5, len(requests) * 0.25),
                ) as sess:
                    sess.upload(local_in, remote_in)
                    sess.exec_file(PROBE_MODEL_SCRIPT, env=worker_env, timeout=self.timeout_sec)
                    sess.download(remote_out, local_out)
                cu_used = sess.estimated_cu_used

            raw_lines = [
                json.loads(line)
                for line in local_out.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
        return self._parse_responses(raw_lines, total_cu_used=cu_used)

    def _run_ephemeral_batch(
        self,
        requests: Sequence[InferenceRequest],
        jsonl_payload: str,
    ) -> list[InferenceResponse]:
        self.budget_guard.check_before_allocate(
            estimated_minutes=max(1.5, len(requests) * 0.25)
        )
        compressed = base64.b64encode(gzip.compress(jsonl_payload.encode("utf-8"))).decode("ascii")
        first_model = requests[0].model
        dtype = resolve_safe_dtype(first_model.dtype, self.hardware)
        quant = self._resolve_quantization(requests[0])
        max_len = min(first_model.max_model_len, self.hardware.max_context_tokens)

        script_args = [
            "--input-b64",
            compressed,
            "--stdout-jsonl",
            "--engine",
            self.engine,
            "--dtype",
            dtype,
            "--quantization",
            quant,
            "--max-model-len",
            str(max_len),
            "--gpu-memory-utilization",
            str(self.gpu_memory_utilization),
            "--batch-size",
            str(self.hardware.max_batch_size),
            "--gpu-tier",
            self.hardware.gpu_tier,
        ]
        if first_model.trust_remote_code:
            script_args.append("--trust-remote-code")

        t0 = time.monotonic()
        proc = self.cli.run_ephemeral(
            PROBE_MODEL_SCRIPT,
            gpu_tier=self.hardware.gpu_tier,
            session_name=self._make_session_name("run"),
            high_mem=self.hardware.high_mem,
            timeout=self.timeout_sec,
            keep=False,
            script_args=script_args,
        )
        cu_used = self.budget_guard.record_elapsed_seconds(time.monotonic() - t0)
        raw_dicts = extract_framed_jsonl(proc.stdout)
        return self._parse_responses(raw_dicts, total_cu_used=cu_used)

    def generate_batch(self, requests: Sequence[InferenceRequest]) -> list[InferenceResponse]:
        req_list = list(requests)
        if not req_list:
            return []
        jsonl_payload = self._serialize_requests_jsonl(req_list)
        if self.execution_mode == "ephemeral":
            return self._run_ephemeral_batch(req_list, jsonl_payload)
        return self._run_managed_batch(req_list, jsonl_payload)

    def generate(self, request: InferenceRequest) -> InferenceResponse:
        responses = self.generate_batch([request])
        if not responses:
            raise ColabCLIError(f"Colab worker returned no response for request {request.request_id}.")
        return responses[0]

    def health_check(self) -> dict[str, Any]:
        try:
            usage = self.cli.usage()
            return {
                "status": "ok",
                "backend": self.backend_kind,
                "gpu_tier": self.hardware.gpu_tier,
                "current_balance_cu": usage.current_balance,
                "usage_rate_per_hour": usage.usage_rate_per_hour,
                "active_assignments": usage.active_assignments,
                "remaining_run_budget_cu": self.budget_guard.remaining_budget_cu,
            }
        except Exception as exc:
            return {
                "status": "degraded",
                "backend": self.backend_kind,
                "gpu_tier": self.hardware.gpu_tier,
                "error": str(exc),
            }

    def close(self) -> None:
        if self._persistent_session is not None:
            self._persistent_session.stop(suppress_errors=True)
            self._persistent_session = None


@TRAINER_BACKEND_REGISTRY.register("colab_grpo")
class ColabGRPOTrainer(RLTrainerBackend):
    """Decoupled Google Colab GPU LoRA GRPO trainer consuming locally-scored rollouts."""

    trainer_kind: str = "colab_grpo"

    def __init__(
        self,
        hardware: HardwareProfile,
        *,
        colab_bin: str = DEFAULT_COLAB_BIN,
        config_path: str | None = None,
        trainer_engine: Literal["auto", "unsloth", "peft"] = "auto",
        min_balance_cu: float = 5.0,
        max_cu_budget: float | None = None,
        max_active_assignments: int | None = None,
        timeout_sec: float = 1800.0,
        install_packages: Sequence[str] = (),
        session_prefix: str = "obf-re-rl",
        remote_work_dir: str = "/content/obf_re_rl_train",
        hall_of_fame_root: str | Path | None = None,
        cli: ColabCLI | None = None,
    ) -> None:
        resolve_colab_gpu_flag(hardware.gpu_tier, high_mem=hardware.high_mem)
        self.hardware = hardware
        self.trainer_engine = trainer_engine
        self.timeout_sec = float(timeout_sec)
        self.install_packages = list(install_packages)
        self.session_prefix = session_prefix
        self.remote_work_dir = remote_work_dir.rstrip("/")
        self.hall_of_fame_root = Path(hall_of_fame_root) if hall_of_fame_root else None

        self.cli = cli if cli is not None else ColabCLI(colab_bin=colab_bin, config_path=config_path)
        self.budget_guard = ColabBudgetGuard(
            self.cli,
            hardware,
            min_balance_cu=min_balance_cu,
            max_cu_budget=max_cu_budget,
            max_active_assignments=max_active_assignments,
        )

    def train_step(self, batch: RolloutBatch) -> TrainStepResult:
        resolve_safe_dtype(batch.model.dtype, self.hardware)
        step_tag = f"{batch.role}_s{batch.step}_{uuid.uuid4().hex[:6]}"
        remote_batch = f"{self.remote_work_dir}/{step_tag}_batch.json"
        remote_result = f"{self.remote_work_dir}/{step_tag}_result.json"
        remote_ckpt_dir = f"{self.remote_work_dir}/{step_tag}_ckpt"
        remote_ckpt_archive = f"{self.remote_work_dir}/{step_tag}_ckpt.tar.gz"
        remote_resume_archive = f"{self.remote_work_dir}/{step_tag}_resume.tar.gz"

        with tempfile.TemporaryDirectory(prefix="obf_re_rl_grpo_") as tmpdir:
            tmp = Path(tmpdir)
            local_batch = tmp / "batch.json"
            local_result = tmp / "result.json"
            local_archive = tmp / "ckpt.tar.gz"
            local_batch.write_text(batch.model_dump_json(indent=2), encoding="utf-8")

            local_resume_archive: Path | None = None
            if batch.model.lora_adapter_path and Path(batch.model.lora_adapter_path).is_dir():
                local_resume_archive = tmp / "resume.tar.gz"
                src_adapter = Path(batch.model.lora_adapter_path)
                with tarfile.open(local_resume_archive, "w:gz") as tar:
                    for item in sorted(src_adapter.rglob("*")):
                        tar.add(item, arcname=item.relative_to(src_adapter))

            env = {
                "OBF_RE_RL_BATCH_PATH": remote_batch,
                "OBF_RE_RL_RESULT_PATH": remote_result,
                "OBF_RE_RL_OUTPUT_DIR": remote_ckpt_dir,
                "OBF_RE_RL_ARCHIVE_PATH": remote_ckpt_archive,
                "OBF_RE_RL_TRAINER_ENGINE": self.trainer_engine,
            }
            if local_resume_archive is not None:
                env["OBF_RE_RL_ADAPTER_ARCHIVE"] = remote_resume_archive

            session_name = f"{self.session_prefix}-grpo-{uuid.uuid4().hex[:6]}"
            with ColabSession(
                self.cli,
                self.hardware,
                session_name=session_name,
                budget_guard=self.budget_guard,
                estimated_minutes=max(3.0, len(batch.samples) * 0.5),
                install_packages=self.install_packages,
            ) as sess:
                sess.upload(local_batch, remote_batch)
                if local_resume_archive is not None:
                    sess.upload(local_resume_archive, remote_resume_archive)
                sess.exec_file(GRPO_STEP_SCRIPT, env=env, timeout=self.timeout_sec)
                sess.download(remote_result, local_result)
                if batch.output_checkpoint_dir:
                    sess.download(remote_ckpt_archive, local_archive)

            result_dict = json.loads(local_result.read_text(encoding="utf-8"))
            result_dict["trainer_backend"] = self.trainer_kind
            result_dict["estimated_cu_used"] = sess.estimated_cu_used

            if batch.output_checkpoint_dir and local_archive.is_file():
                dest = Path(batch.output_checkpoint_dir)
                dest.mkdir(parents=True, exist_ok=True)
                with tarfile.open(local_archive, "r:gz") as tar:
                    tar.extractall(path=dest, filter="data")
                result_dict["checkpoint_path"] = str(dest)

                if batch.hall_of_fame_snapshot and self.hall_of_fame_root is not None:
                    hof_dest = self.hall_of_fame_root / f"{batch.role}_step_{batch.step}"
                    if hof_dest.exists():
                        shutil.rmtree(hof_dest)
                    shutil.copytree(dest, hof_dest)

        return TrainStepResult.model_validate(result_dict)

    def health_check(self) -> dict[str, Any]:
        try:
            usage = self.cli.usage()
            return {
                "status": "ok",
                "trainer_backend": self.trainer_kind,
                "gpu_tier": self.hardware.gpu_tier,
                "current_balance_cu": usage.current_balance,
                "remaining_run_budget_cu": self.budget_guard.remaining_budget_cu,
            }
        except Exception as exc:
            return {
                "status": "degraded",
                "trainer_backend": self.trainer_kind,
                "gpu_tier": self.hardware.gpu_tier,
                "error": str(exc),
            }
