"""Production Google Colab CLI backend for decoupled GPU inference & LoRA GRPO/GSPO.

Wraps the authenticated ``/home/antigravity/.local/bin/colab`` CLI with:
    - Strict GPU tier validation (``T4``, ``L4``, ``G4``, ``A100``, ``A100_80GB``, ``H100``)
      so unrecognized values can never silently fall back to A100.
    - Optional ``fallback_gpu_tier`` (e.g., ``G4 -> A100``) when a scarce tier returns
      HTTP 400/412/503 or quota/capacity errors.
    - Per-worker isolated ``--config /tmp/colab_worker_<id>.json`` support so concurrent
      Colab sessions NEVER corrupt ``~/.config/colab-cli/sessions.json``.
    - T4 Turing precision guard (blocks unsupported ``bfloat16``/``fp8``, enforces FP16/4-bit).
    - Pre-allocation Compute Unit (CU) balance & global budget checks via ``colab usage``.
    - Concurrent multi-worker probe sweep runner (``run_concurrent_probe_sweep``) with
      ``ThreadPoolExecutor``, strict ``max_total_cu`` cap, guaranteed ``try...finally: colab stop``,
      and automatic serialization fallback if concurrent assignment limits are reached.
    - Strict data boundary: ONLY serialized ``InferenceRequest`` JSONL or
      locally-scored ``RolloutBatch`` JSON (+ LoRA/arch-mod weights) cross to Colab.
"""

from __future__ import annotations

import asyncio
import base64
import gzip
import io
import json
import logging
import re
import shutil
import subprocess
import tarfile
import tempfile
import threading
import time
import uuid
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from obf_re_rl.cloud.base import (
    ColabCLIError,
    ComputeUnitBudgetError,
    InferenceBackend,
    RLTrainerBackend,
)
from obf_re_rl.cloud.remote_worker import GRPO_STEP_SCRIPT, PROBE_MODEL_SCRIPT, SERVE_VLLM_SCRIPT
from obf_re_rl.cloud.remote_worker.probe_model import JSONL_BEGIN_MARKER, JSONL_END_MARKER
from obf_re_rl.cloud.remote_worker.serve_vllm import plan_single_gpu_instances
from obf_re_rl.protocol import (
    GPUTier,
    HardwareProfile,
    InferenceRequest,
    InferenceResponse,
    ModelSpec,
    RolloutBatch,
    TrainStepResult,
)
from obf_re_rl.registry import INFERENCE_BACKEND_REGISTRY, TRAINER_BACKEND_REGISTRY

logger = logging.getLogger(__name__)

DEFAULT_COLAB_BIN = shutil.which("colab") or str(Path.home() / ".local" / "bin" / "colab")

# Allowed --gpu values accepted by `colab new` / `colab run`.
VALID_COLAB_GPU_FLAGS: frozenset[str] = frozenset({"T4", "L4", "G4", "A100", "H100"})

GPU_TIER_TO_CLI_FLAG: dict[str, str] = {
    "T4": "T4",
    "L4": "L4",
    "G4": "G4",
    "A100": "A100",
    "A100_80GB": "A100",
    "H100": "H100",
}

_BALANCE_RE = re.compile(r"Current balance:\s*([0-9]+(?:\.[0-9]+)?)\s*compute units", re.IGNORECASE)
_RATE_RE = re.compile(r"Usage rate:\s*([0-9]+(?:\.[0-9]+)?)\s*/\s*hr", re.IGNORECASE)
_ACTIVE_RE = re.compile(r"Active assignments:\s*([0-9]+)", re.IGNORECASE)
_SAFE_WORKER_ID_RE = re.compile(r"[^A-Za-z0-9_-]+")

_HTTP_503_RE = re.compile(
    r"(?:\bhttp(?:\s+error)?\s*503\b|\bstatus(?:\s+code)?\s*[:=]?\s*503\b|\b503\b|"
    r"service unavailable|temporarily unavailable)",
    re.IGNORECASE,
)

_GPU_UNAVAILABLE_MARKERS: tuple[str, ...] = (
    "400",
    "412",
    "503",
    "bad request",
    "unavailable",
    "not available",
    "quota",
    "capacity",
    "cannot assign",
    "no backend",
    "resource exhausted",
    "toomanyassignments",
    "too many assignments",
)

_CONCURRENCY_LIMIT_MARKERS: tuple[str, ...] = (
    "412",
    "400",
    "toomanyassignments",
    "too many assignments",
    "concurrent",
    "assignment limit",
    "max active",
    "session limit",
)


class Colab503CooldownError(ColabCLIError):
    """Raised when Colab repeatedly returns HTTP 503 cooldown errors past ``max_503_retries``."""


def isolated_worker_config_path(worker_id: str, config_dir: str | Path = "/tmp") -> str:
    """Return an isolated ``--config`` path so parallel Colab workers never share state."""
    safe = _SAFE_WORKER_ID_RE.sub("_", worker_id.strip()).strip("_") or "default"
    return str(Path(config_dir) / f"colab_worker_{safe}.json")


def _error_text_lower(exc: ColabCLIError) -> str:
    return f"{exc} {exc.stdout} {exc.stderr}".lower()


def is_http_503_error(exc: ColabCLIError) -> bool:
    """Return True iff a Colab CLI failure represents HTTP 503 / Service Unavailable."""
    return bool(_HTTP_503_RE.search(_error_text_lower(exc)))


def is_gpu_unavailable_error(exc: ColabCLIError) -> bool:
    """Return True if a Colab CLI failure indicates GPU scarcity, quota, or HTTP 400/412/503."""
    text = _error_text_lower(exc)
    return any(marker in text for marker in _GPU_UNAVAILABLE_MARKERS)


def is_concurrency_limit_error(exc: ColabCLIError) -> bool:
    """Return True if a Colab CLI failure indicates a concurrent-session limit (HTTP 400/412)."""
    text = _error_text_lower(exc)
    return any(marker in text for marker in _CONCURRENCY_LIMIT_MARKERS)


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
        worker_id: str | None = None,
        config_dir: str | Path = "/tmp",
        runner: Callable[..., subprocess.CompletedProcess[str]] | None = None,
    ) -> None:
        self.colab_bin = colab_bin
        self.worker_id = worker_id
        self.config_path = (
            config_path
            if config_path is not None
            else (isolated_worker_config_path(worker_id, config_dir=config_dir) if worker_id else None)
        )
        self._runner = runner

    def with_worker_config(
        self,
        worker_id: str,
        *,
        config_dir: str | Path = "/tmp",
        config_path: str | None = None,
    ) -> ColabCLI:
        """Return a clone bound to an isolated per-worker ``--config`` file."""
        resolved = config_path or isolated_worker_config_path(worker_id, config_dir=config_dir)
        return ColabCLI(
            colab_bin=self.colab_bin,
            config_path=resolved,
            worker_id=worker_id,
            config_dir=config_dir,
            runner=self._runner,
        )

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
        worker_id: str | None = None,
        config_dir: str | Path = "/tmp",
        fallback_gpu_tier: GPUTier | None = None,
        max_503_retries: int = 2,
        retry_503_backoff_sec: float = 5.0,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        if worker_id and cli.config_path is None:
            self.cli = cli.with_worker_config(worker_id, config_dir=config_dir)
        else:
            self.cli = cli
        self.hardware = hardware
        self.session_name = session_name
        self.budget_guard = budget_guard
        self.estimated_minutes = estimated_minutes
        self.install_packages = list(install_packages)
        self.worker_id = worker_id or self.cli.worker_id
        self.fallback_gpu_tier: GPUTier | None = (
            fallback_gpu_tier if fallback_gpu_tier is not None else hardware.fallback_gpu_tier
        )
        self.max_503_retries = max(0, int(max_503_retries))
        self.retry_503_backoff_sec = max(0.0, float(retry_503_backoff_sec))
        self._sleep_fn = sleep_fn
        self.effective_gpu_tier: GPUTier = hardware.gpu_tier
        self.used_fallback_gpu: bool = False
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

        provisioned = False
        for attempt in range(self.max_503_retries + 1):
            try:
                self.cli.new_session(
                    self.session_name,
                    gpu_tier=self.hardware.gpu_tier,
                    high_mem=self.hardware.high_mem,
                )
                self.effective_gpu_tier = self.hardware.gpu_tier
                self.used_fallback_gpu = False
                provisioned = True
                break
            except ColabCLIError as exc:
                is_503 = is_http_503_error(exc)
                if is_503 and attempt < self.max_503_retries:
                    delay = min(30.0, self.retry_503_backoff_sec * (2**attempt))
                    logger.warning(
                        "Colab HTTP 503 allocating %s for session %s (attempt %d/%d); backing off %.1fs.",
                        self.hardware.gpu_tier,
                        self.session_name,
                        attempt + 1,
                        self.max_503_retries + 1,
                        delay,
                    )
                    self._sleep_fn(delay)
                    continue

                can_fallback = (
                    self.fallback_gpu_tier is not None
                    and self.fallback_gpu_tier != self.hardware.gpu_tier
                    and self.fallback_gpu_tier in GPU_TIER_TO_CLI_FLAG
                    and (is_503 or is_gpu_unavailable_error(exc))
                )
                if can_fallback and self.fallback_gpu_tier is not None:
                    logger.warning(
                        "Primary GPU tier %s unavailable for session %s (%s); falling back to %s.",
                        self.hardware.gpu_tier,
                        self.session_name,
                        exc,
                        self.fallback_gpu_tier,
                    )
                    fallback_high_mem = bool(
                        self.hardware.high_mem or self.fallback_gpu_tier == "A100_80GB"
                    )
                    try:
                        self.cli.new_session(
                            self.session_name,
                            gpu_tier=self.fallback_gpu_tier,
                            high_mem=fallback_high_mem,
                        )
                        self.effective_gpu_tier = self.fallback_gpu_tier
                        self.used_fallback_gpu = True
                        provisioned = True
                        break
                    except ColabCLIError as fb_exc:
                        if is_503 or is_http_503_error(fb_exc):
                            raise Colab503CooldownError(
                                f"Colab HTTP 503 cooldown circuit breaker tripped for "
                                f"{self.hardware.gpu_tier} (fallback {self.fallback_gpu_tier} also failed) "
                                f"after {attempt + 1} attempts: {fb_exc}",
                                returncode=fb_exc.returncode,
                                stdout=fb_exc.stdout,
                                stderr=fb_exc.stderr,
                                command=fb_exc.command,
                            ) from fb_exc
                        raise

                if is_503:
                    raise Colab503CooldownError(
                        f"Colab HTTP 503 cooldown circuit breaker tripped for "
                        f"{self.hardware.gpu_tier} after {attempt + 1} attempts: {exc}",
                        returncode=exc.returncode,
                        stdout=exc.stdout,
                        stderr=exc.stderr,
                        command=exc.command,
                    ) from exc
                raise

        if not provisioned:
            raise ColabCLIError(f"Failed to provision Colab session {self.session_name}.")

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
        worker_id: str | None = None,
        config_dir: str | Path = "/tmp",
        fallback_gpu_tier: GPUTier | None = None,
        execution_mode: Literal["managed", "ephemeral"] = "managed",
        keep_session_alive: bool = False,
        engine: Literal["auto", "vllm", "transformers"] = "auto",
        min_balance_cu: float = 5.0,
        max_cu_budget: float | None = None,
        max_active_assignments: int | None = None,
        timeout_sec: float = 900.0,
        gpu_memory_utilization: float = 0.90,
        instances_per_gpu: int = 1,
        vllm_base_port: int = 8000,
        use_persistent_vllm_server: bool = False,
        max_num_seqs: int | None = None,
        enable_prefix_caching: bool = True,
        install_packages: Sequence[str] = (),
        session_prefix: str = "obf-re-rl",
        remote_work_dir: str = "/content/obf_re_rl",
        reuse_session_for_training: bool = True,
        vram_release_threshold_mib: int = 500,
        use_vllm_sleep_mode: bool = False,
        max_503_retries: int = 2,
        retry_503_backoff_sec: float = 5.0,
        sleep_fn: Callable[[float], None] = time.sleep,
        cli: ColabCLI | None = None,
        **plugin_params: Any,
    ) -> None:
        # Validate GPU tier & precision up front before any runtime call.
        resolve_colab_gpu_flag(hardware.gpu_tier, high_mem=hardware.high_mem)
        resolved_fallback = (
            fallback_gpu_tier if fallback_gpu_tier is not None else hardware.fallback_gpu_tier
        )
        if resolved_fallback is not None:
            resolve_colab_gpu_flag(resolved_fallback, high_mem=hardware.high_mem)

        self.hardware = hardware
        self.worker_id = worker_id
        self.config_dir = Path(config_dir)
        self.fallback_gpu_tier: GPUTier | None = resolved_fallback
        self.execution_mode = execution_mode
        self.keep_session_alive = bool(keep_session_alive)
        self.engine = engine
        self.timeout_sec = float(timeout_sec)
        self.gpu_memory_utilization = float(gpu_memory_utilization)
        self.instances_per_gpu = max(1, int(instances_per_gpu))
        self.vllm_base_port = int(vllm_base_port)
        self.use_persistent_vllm_server = bool(use_persistent_vllm_server)
        self.max_num_seqs = int(max_num_seqs) if max_num_seqs is not None else None
        self.enable_prefix_caching = bool(enable_prefix_caching)
        self.install_packages = list(install_packages)
        self.session_prefix = session_prefix
        self.remote_work_dir = remote_work_dir.rstrip("/")
        self.reuse_session_for_training = bool(reuse_session_for_training)
        self.vram_release_threshold_mib = max(64, int(vram_release_threshold_mib))
        self.use_vllm_sleep_mode = bool(use_vllm_sleep_mode)
        self.max_503_retries = max(0, int(max_503_retries))
        self._retry_503_backoff_sec = max(0.0, float(retry_503_backoff_sec))
        self._sleep_fn = sleep_fn
        self.plugin_params: dict[str, Any] = dict(plugin_params)

        if cli is not None:
            self.cli = (
                cli.with_worker_config(worker_id, config_dir=config_dir, config_path=config_path)
                if (worker_id and cli.config_path is None)
                else cli
            )
        else:
            self.cli = ColabCLI(
                colab_bin=colab_bin,
                config_path=config_path,
                worker_id=worker_id,
                config_dir=config_dir,
            )
        self.budget_guard = ColabBudgetGuard(
            self.cli,
            hardware,
            min_balance_cu=min_balance_cu,
            max_cu_budget=max_cu_budget,
            max_active_assignments=max_active_assignments,
        )
        self._persistent_session: ColabSession | None = None
        self._persistent_vllm_urls: list[str] = []
        self._persistent_vllm_models: tuple[Any, ...] = ()
        safe_wid = _SAFE_WORKER_ID_RE.sub("_", worker_id).strip("_") if worker_id else ""
        self._persistent_vllm_pid_manifest: str = (
            f"/tmp/obf_re_rl_vllm_instances_{safe_wid}.json"
            if safe_wid
            else "/tmp/obf_re_rl_vllm_instances.json"
        )
        self._session_lock = threading.RLock()

    @property
    def shared_session(self) -> ColabSession | None:
        """Return the active persistent :class:`ColabSession` for in-place training reuse."""
        with self._session_lock:
            if self._persistent_session is not None and self._persistent_session.active:
                return self._persistent_session
            return None

    @staticmethod
    def _model_serving_cache_key(m: ModelSpec) -> tuple[Any, ...]:
        raw_spec = m.extra_engine_args.get("speculative_config")
        spec_key = (
            json.dumps(raw_spec, sort_keys=True, separators=(",", ":"))
            if isinstance(raw_spec, Mapping)
            else str(raw_spec or "")
        )
        return (
            m.model_id,
            m.lora_adapter_path or "",
            m.lora_module_name or "",
            m.served_model_name or "",
            tuple((a.name, bool(a.enabled)) for a in m.arch_mods),
            spec_key,
            bool(m.extra_engine_args.get("enable_prompt_embeds", False)),
            str(m.extra_engine_args.get("guided_decoding_backend") or ""),
        )

    def plan_single_gpu_vllm_instances(
        self,
        models: Sequence[ModelSpec],
        *,
        instances_per_gpu: int | None = None,
        base_port: int | None = None,
        memory_weights: Sequence[float] | None = None,
    ) -> list[dict[str, Any]]:
        """Build a disjoint-port, split-VRAM plan for 1..N vLLM servers on ONE high-spec GPU."""
        if not models:
            raise ValueError("plan_single_gpu_vllm_instances requires at least one ModelSpec.")
        n_inst = max(
            1,
            int(instances_per_gpu if instances_per_gpu is not None else self.instances_per_gpu),
            len(models),
        )
        expanded = [models[i % len(models)] for i in range(n_inst)]
        quants = [
            (
                m.quantization
                if (m.quantization != "none" or "quantization" in m.model_fields_set)
                else self.hardware.default_quantization
            )
            for m in expanded
        ]
        max_lens = [min(m.max_model_len, self.hardware.max_context_tokens) for m in expanded]
        seq_caps = [
            int(
                m.extra_engine_args.get("max_num_seqs")
                or self.max_num_seqs
                or 0
            )
            for m in expanded
        ]
        lora_specs: list[list[str]] = []
        for idx, m in enumerate(expanded):
            if m.lora_adapter_path:
                alias = m.lora_module_name or m.served_model_name or f"adapter_{idx}"
                lora_specs.append([f"{alias}={m.lora_adapter_path}"])
            else:
                lora_specs.append([])
        served_names = [m.served_model_name for m in expanded]
        spec_configs = [m.extra_engine_args.get("speculative_config") for m in expanded]
        prompt_embeds = [
            bool(m.extra_engine_args.get("enable_prompt_embeds", False)) for m in expanded
        ]
        guided_backend = next(
            (
                str(m.extra_engine_args["guided_decoding_backend"])
                for m in expanded
                if m.extra_engine_args.get("guided_decoding_backend")
            ),
            "",
        )
        max_lora_rank = max(
            (int(m.extra_engine_args.get("max_lora_rank") or 0) for m in expanded),
            default=0,
        )
        return plan_single_gpu_instances(
            [m.model_id for m in expanded],
            instances_per_gpu=n_inst,
            base_port=base_port if base_port is not None else self.vllm_base_port,
            total_gpu_memory_utilization=self.gpu_memory_utilization,
            gpu_tier=self.hardware.gpu_tier,
            vram_gb=self.hardware.vram_gb,
            supports_bf16=self.hardware.supports_bf16,
            dtype=resolve_safe_dtype(expanded[0].dtype, self.hardware),
            quantizations=quants,
            max_model_lens=max_lens,
            max_num_seqs_list=seq_caps if any(s > 0 for s in seq_caps) else None,
            memory_weights=memory_weights,
            enable_prefix_caching=self.enable_prefix_caching,
            enable_sleep_mode=self.use_vllm_sleep_mode,
            trust_remote_code=any(m.trust_remote_code for m in expanded),
            lora_modules=lora_specs if any(lora_specs) else None,
            served_model_names=served_names if any(served_names) else None,
            speculative_configs=spec_configs if any(spec_configs) else None,
            enable_prompt_embeds=prompt_embeds if any(prompt_embeds) else False,
            guided_decoding_backend=guided_backend,
            max_lora_rank=max_lora_rank,
        )

    def _stop_vllm_on_session(
        self,
        session: ColabSession,
        *,
        vram_threshold_mib: int,
    ) -> dict[str, Any]:
        proc = session.exec_file(
            SERVE_VLLM_SCRIPT,
            env={
                "OBF_RE_RL_STOP_VLLM": "1",
                "OBF_RE_RL_PID_MANIFEST": self._persistent_vllm_pid_manifest,
                "OBF_RE_RL_VRAM_THRESHOLD_MIB": str(int(vram_threshold_mib)),
            },
            timeout=120.0,
        )
        raw_out = (proc.stdout or "").strip()
        try:
            parsed = json.loads(raw_out) if raw_out else None
        except json.JSONDecodeError:
            parsed = None
        if isinstance(parsed, dict):
            return parsed
        return {
            "stopped": True,
            "vram_released": True,
            "vram_threshold_mib": int(vram_threshold_mib),
            "hf_cache_preserved": True,
            "raw_stdout": raw_out,
        }

    def stop_persistent_vllm_instances(
        self,
        *,
        vram_threshold_mib: int | None = None,
        force: bool = False,
    ) -> dict[str, Any]:
        """Stop managed vLLM servers inside the persistent session while keeping the VM warm."""
        with self._session_lock:
            threshold = int(
                vram_threshold_mib
                if vram_threshold_mib is not None
                else self.vram_release_threshold_mib
            )
            if self._persistent_session is None or not self._persistent_session.active:
                self._persistent_vllm_urls = []
                self._persistent_vllm_models = ()
                return {
                    "stopped": True,
                    "skipped": True,
                    "reason": "no_active_session",
                    "vram_released": True,
                    "hf_cache_preserved": True,
                }
            if not self._persistent_vllm_urls and not force:
                return {
                    "stopped": True,
                    "skipped": True,
                    "reason": "no_running_vllm_instances",
                    "vram_released": True,
                    "hf_cache_preserved": True,
                }
            report = self._stop_vllm_on_session(
                self._persistent_session,
                vram_threshold_mib=threshold,
            )
            self._persistent_vllm_urls = []
            self._persistent_vllm_models = ()
            return report

    def ensure_persistent_vllm_instances(
        self,
        session: ColabSession,
        models: Sequence[ModelSpec],
    ) -> list[str]:
        """Start 1..N background ``vllm serve`` daemons on ``127.0.0.1:8000..`` inside ``session``."""
        with self._session_lock:
            unique_models: list[ModelSpec] = []
            seen_keys: set[tuple[Any, ...]] = set()
            for m in models:
                key = self._model_serving_cache_key(m)
                if key not in seen_keys:
                    seen_keys.add(key)
                    unique_models.append(m)
            model_key = tuple(self._model_serving_cache_key(m) for m in unique_models)
            if self._persistent_vllm_urls and self._persistent_vllm_models == model_key:
                return list(self._persistent_vllm_urls)

            if self._persistent_vllm_urls:
                self._stop_vllm_on_session(
                    session,
                    vram_threshold_mib=self.vram_release_threshold_mib,
                )
                self._persistent_vllm_urls = []
                self._persistent_vllm_models = ()

            staged_models: list[ModelSpec] = []
            with tempfile.TemporaryDirectory(prefix="obf_re_rl_lora_upload_") as tmpdir:
                tmp = Path(tmpdir)
                for idx, m in enumerate(unique_models):
                    if m.lora_adapter_path and Path(m.lora_adapter_path).is_dir():
                        src_dir = Path(m.lora_adapter_path)
                        alias = m.lora_module_name or m.served_model_name or f"adapter_{idx}"
                        safe_alias = _SAFE_WORKER_ID_RE.sub("_", alias).strip("_") or f"adapter_{idx}"
                        local_tar = tmp / f"lora_{safe_alias}.tar.gz"
                        with tarfile.open(local_tar, "w:gz") as tar:
                            for item in sorted(src_dir.rglob("*")):
                                tar.add(item, arcname=item.relative_to(src_dir))
                        remote_tar = (
                            f"{self.remote_work_dir}/lora_{safe_alias}_{uuid.uuid4().hex[:6]}.tar.gz"
                        )
                        session.upload(local_tar, remote_tar)
                        staged_models.append(
                            m.model_copy(update={"lora_adapter_path": remote_tar})
                        )
                    else:
                        staged_models.append(m)

            plans = self.plan_single_gpu_vllm_instances(staged_models)
            first = plans[0]
            serve_env: dict[str, str] = {
                "OBF_RE_RL_MODEL_ID": str(first["model_id"]),
                "OBF_RE_RL_INSTANCE_MODELS": ",".join(str(p["model_id"]) for p in plans),
                "OBF_RE_RL_INSTANCE_QUANTIZATIONS": ",".join(str(p["quantization"]) for p in plans),
                "OBF_RE_RL_PORT": str(self.vllm_base_port),
                "OBF_RE_RL_INSTANCES_PER_GPU": str(len(plans)),
                "OBF_RE_RL_GPU_MEM_UTIL": str(self.gpu_memory_utilization),
                "OBF_RE_RL_MAX_MODEL_LEN": str(first["max_model_len"]),
                "OBF_RE_RL_MAX_NUM_SEQS": str(first["max_num_seqs"]),
                "OBF_RE_RL_GPU_TIER": session.effective_gpu_tier,
                "OBF_RE_RL_DTYPE": resolve_safe_dtype(staged_models[0].dtype, self.hardware),
                "OBF_RE_RL_QUANTIZATION": str(first["quantization"]),
                "OBF_RE_RL_PREFIX_CACHING": "1" if self.enable_prefix_caching else "0",
                "OBF_RE_RL_PID_MANIFEST": self._persistent_vllm_pid_manifest,
                "OBF_RE_RL_DAEMON": "1",
            }
            if self.use_vllm_sleep_mode:
                serve_env["OBF_RE_RL_SLEEP_MODE"] = "1"

            plan_loras = [list(p.get("lora_modules") or []) for p in plans]
            if any(plan_loras):
                if len(plans) == 1:
                    serve_env["OBF_RE_RL_LORA_MODULES"] = ",".join(plan_loras[0])
                else:
                    serve_env["OBF_RE_RL_LORA_MODULES"] = json.dumps(plan_loras)

            plan_served = [p.get("served_model_name") for p in plans]
            if any(plan_served):
                if len(plans) == 1 and plan_served[0]:
                    serve_env["OBF_RE_RL_SERVED_MODEL_NAME"] = str(plan_served[0])
                else:
                    serve_env["OBF_RE_RL_INSTANCE_SERVED_MODEL_NAMES"] = json.dumps(plan_served)

            plan_specs = [p.get("speculative_config") for p in plans]
            if any(plan_specs):
                if len(plans) == 1 and plan_specs[0]:
                    serve_env["OBF_RE_RL_SPECULATIVE_CONFIG"] = json.dumps(
                        plan_specs[0], separators=(",", ":"), sort_keys=True
                    )
                else:
                    serve_env["OBF_RE_RL_INSTANCE_SPECULATIVE_CONFIGS"] = json.dumps(plan_specs)

            if any(bool(p.get("enable_prompt_embeds")) for p in plans):
                serve_env["OBF_RE_RL_ENABLE_PROMPT_EMBEDS"] = "1"
            guided = first.get("guided_decoding_backend")
            if guided:
                serve_env["OBF_RE_RL_GUIDED_DECODING_BACKEND"] = str(guided)
            max_lora_rank = max(
                (int(m.extra_engine_args.get("max_lora_rank") or 0) for m in staged_models),
                default=0,
            )
            if max_lora_rank > 0:
                serve_env["OBF_RE_RL_MAX_LORA_RANK"] = str(max_lora_rank)

            session.exec_file(SERVE_VLLM_SCRIPT, env=serve_env, timeout=max(360.0, self.timeout_sec))
            self._persistent_vllm_urls = [str(p["endpoint"]) for p in plans]
            self._persistent_vllm_models = model_key
            return list(self._persistent_vllm_urls)

    def reload_persistent_vllm_instances(
        self,
        models: Sequence[ModelSpec],
    ) -> dict[str, Any]:
        """Restart vLLM daemons in-place on the active persistent session with updated weights."""
        if not models:
            raise ValueError("reload_persistent_vllm_instances requires at least one ModelSpec.")
        with self._session_lock:
            if self._persistent_session is None or not self._persistent_session.active:
                self._persistent_session = self.open_session(
                    self._make_session_name("persist"),
                    estimated_minutes=max(2.0, len(models) * 1.0),
                ).start()
            stop_report = self.stop_persistent_vllm_instances(
                force=bool(self._persistent_vllm_urls),
            )
            urls = self.ensure_persistent_vllm_instances(self._persistent_session, models)
            return {
                "reloaded": True,
                "session_name": self._persistent_session.session_name,
                "endpoints": urls,
                "models": [m.model_id for m in models],
                "stop_report": stop_report,
            }

    def _make_session_name(self, suffix: str = "infer") -> str:
        prefix = f"{self.session_prefix}-{self.worker_id}" if self.worker_id else self.session_prefix
        return f"{prefix}-{suffix}-{uuid.uuid4().hex[:6]}"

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
            worker_id=self.worker_id,
            config_dir=self.config_dir,
            fallback_gpu_tier=self.fallback_gpu_tier,
            max_503_retries=self.max_503_retries,
            retry_503_backoff_sec=self._retry_503_backoff_sec,
            sleep_fn=self._sleep_fn,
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
        req_max_seqs = first_model.extra_engine_args.get("max_num_seqs") or self.max_num_seqs
        if req_max_seqs is not None and int(req_max_seqs) > 0:
            env["OBF_RE_RL_MAX_NUM_SEQS"] = str(int(req_max_seqs))
        if first_model.trust_remote_code:
            env["OBF_RE_RL_TRUST_REMOTE_CODE"] = "1"
        return env

    def _parse_responses(
        self,
        raw_dicts: Sequence[dict[str, Any]],
        *,
        total_cu_used: float,
        effective_gpu_tier: GPUTier | None = None,
    ) -> list[InferenceResponse]:
        per_req_cu = round(total_cu_used / max(len(raw_dicts), 1), 6)
        tier = effective_gpu_tier or self.hardware.gpu_tier
        responses: list[InferenceResponse] = []
        for item in raw_dicts:
            enriched = dict(item)
            enriched.setdefault("backend", self.backend_kind)
            enriched["gpu_tier"] = tier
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

        effective_tier: GPUTier = self.hardware.gpu_tier
        with tempfile.TemporaryDirectory(prefix="obf_re_rl_colab_") as tmpdir:
            local_in = Path(tmpdir) / "requests.jsonl"
            local_out = Path(tmpdir) / "responses.jsonl"
            local_in.write_text(jsonl_payload, encoding="utf-8")

            if self.keep_session_alive:
                with self._session_lock:
                    if self._persistent_session is None or not self._persistent_session.active:
                        self._persistent_session = self.open_session(
                            self._make_session_name("persist"),
                            estimated_minutes=max(2.0, len(requests) * 0.25),
                        ).start()
                    sess = self._persistent_session
                    effective_tier = sess.effective_gpu_tier
                    worker_env["OBF_RE_RL_GPU_TIER"] = effective_tier
                    if self.use_persistent_vllm_server:
                        proxy_urls = self.ensure_persistent_vllm_instances(
                            sess, [r.model for r in requests]
                        )
                        worker_env["OBF_RE_RL_PROXY_VLLM_URLS"] = ",".join(proxy_urls)
                sess.upload(local_in, remote_in)
                sess.exec_file(PROBE_MODEL_SCRIPT, env=worker_env, timeout=self.timeout_sec)
                sess.download(remote_out, local_out)
                cu_used = sess.record_elapsed_since_last()
            else:
                with self.open_session(
                    self._make_session_name("batch"),
                    estimated_minutes=max(1.5, len(requests) * 0.25),
                ) as sess:
                    effective_tier = sess.effective_gpu_tier
                    worker_env["OBF_RE_RL_GPU_TIER"] = effective_tier
                    sess.upload(local_in, remote_in)
                    sess.exec_file(PROBE_MODEL_SCRIPT, env=worker_env, timeout=self.timeout_sec)
                    sess.download(remote_out, local_out)
                cu_used = sess.estimated_cu_used

            raw_lines = [
                json.loads(line)
                for line in local_out.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
        return self._parse_responses(
            raw_lines,
            total_cu_used=cu_used,
            effective_gpu_tier=effective_tier,
        )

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

        def _build_args(tier: GPUTier) -> list[str]:
            args = [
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
                tier,
            ]
            if first_model.trust_remote_code:
                args.append("--trust-remote-code")
            return args

        effective_tier: GPUTier = self.hardware.gpu_tier
        t0 = time.monotonic()
        proc: subprocess.CompletedProcess[str] | None = None
        for attempt in range(self.max_503_retries + 1):
            try:
                proc = self.cli.run_ephemeral(
                    PROBE_MODEL_SCRIPT,
                    gpu_tier=self.hardware.gpu_tier,
                    session_name=self._make_session_name("run"),
                    high_mem=self.hardware.high_mem,
                    timeout=self.timeout_sec,
                    keep=False,
                    script_args=_build_args(self.hardware.gpu_tier),
                )
                break
            except ColabCLIError as exc:
                is_503 = is_http_503_error(exc)
                if is_503 and attempt < self.max_503_retries:
                    delay = min(30.0, self._retry_503_backoff_sec * (2**attempt))
                    logger.warning(
                        "Ephemeral HTTP 503 for %s (attempt %d/%d); backing off %.1fs.",
                        self.hardware.gpu_tier,
                        attempt + 1,
                        self.max_503_retries + 1,
                        delay,
                    )
                    self._sleep_fn(delay)
                    continue

                can_fallback = (
                    self.fallback_gpu_tier is not None
                    and self.fallback_gpu_tier != self.hardware.gpu_tier
                    and self.fallback_gpu_tier in GPU_TIER_TO_CLI_FLAG
                    and (is_503 or is_gpu_unavailable_error(exc))
                )
                if can_fallback and self.fallback_gpu_tier is not None:
                    logger.warning(
                        "Ephemeral GPU tier %s unavailable (%s); falling back to %s.",
                        self.hardware.gpu_tier,
                        exc,
                        self.fallback_gpu_tier,
                    )
                    effective_tier = self.fallback_gpu_tier
                    try:
                        proc = self.cli.run_ephemeral(
                            PROBE_MODEL_SCRIPT,
                            gpu_tier=self.fallback_gpu_tier,
                            session_name=self._make_session_name("run"),
                            high_mem=bool(
                                self.hardware.high_mem or self.fallback_gpu_tier == "A100_80GB"
                            ),
                            timeout=self.timeout_sec,
                            keep=False,
                            script_args=_build_args(self.fallback_gpu_tier),
                        )
                        break
                    except ColabCLIError as fb_exc:
                        if is_503 or is_http_503_error(fb_exc):
                            raise Colab503CooldownError(
                                f"Colab HTTP 503 cooldown circuit breaker tripped for ephemeral "
                                f"{self.hardware.gpu_tier} (fallback {self.fallback_gpu_tier} failed): {fb_exc}",
                                returncode=fb_exc.returncode,
                                stdout=fb_exc.stdout,
                                stderr=fb_exc.stderr,
                                command=fb_exc.command,
                            ) from fb_exc
                        raise
                if is_503:
                    raise Colab503CooldownError(
                        f"Colab HTTP 503 cooldown circuit breaker tripped for ephemeral "
                        f"{self.hardware.gpu_tier} after {attempt + 1} attempts: {exc}",
                        returncode=exc.returncode,
                        stdout=exc.stdout,
                        stderr=exc.stderr,
                        command=exc.command,
                    ) from exc
                raise

        assert proc is not None
        cu_used = self.budget_guard.record_elapsed_seconds(time.monotonic() - t0)
        raw_dicts = extract_framed_jsonl(proc.stdout)
        return self._parse_responses(
            raw_dicts,
            total_cu_used=cu_used,
            effective_gpu_tier=effective_tier,
        )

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

    async def agenerate_batch(self, requests: Sequence[InferenceRequest]) -> list[InferenceResponse]:
        """Async non-blocking wrapper over ``generate_batch`` for concurrent agent loops."""
        return await asyncio.to_thread(self.generate_batch, list(requests))

    async def agenerate(self, request: InferenceRequest) -> InferenceResponse:
        """Async non-blocking wrapper over ``generate``."""
        return await asyncio.to_thread(self.generate, request)

    def health_check(self) -> dict[str, Any]:
        try:
            usage = self.cli.usage()
            return {
                "status": "ok",
                "backend": self.backend_kind,
                "gpu_tier": self.hardware.gpu_tier,
                "fallback_gpu_tier": self.fallback_gpu_tier,
                "instances_per_gpu": self.instances_per_gpu,
                "use_persistent_vllm_server": self.use_persistent_vllm_server,
                "config_path": self.cli.config_path,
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
        with self._session_lock:
            if self._persistent_session is not None:
                self._persistent_session.stop(suppress_errors=True)
                self._persistent_session = None
                self._persistent_vllm_urls = []
                self._persistent_vllm_models = ()


CLOUD_SAFE_ARCH_MODS_ALLOWLIST: tuple[str, ...] = (
    "obf_re_rl/__init__.py",
    "obf_re_rl/protocol.py",
    "obf_re_rl/registry.py",
    "obf_re_rl/cloud/__init__.py",
    "obf_re_rl/cloud/arch_mods/__init__.py",
    "obf_re_rl/cloud/arch_mods/base.py",
    "obf_re_rl/cloud/arch_mods/plugins.py",
    "obf_re_rl/cloud/arch_mods/state.py",
)

_CLOUD_SAFE_STUB_INIT: bytes = (
    b'"""Minimal cloud-safe package stub for remote arch_mods imports."""\n'
)

_FORBIDDEN_TARBALL_SUBSTRINGS: tuple[str, ...] = (
    "verifier",
    "corpus",
    "orchestrator",
    "tests",
    "remote_worker",
    "colab_backend",
    "openai_compat",
    "mock_backend",
    "held_out",
    "vendor",
    "docker",
    "__pycache__",
    ".git",
    ".agents",
)

_FORBIDDEN_TARBALL_EXTS: tuple[str, ...] = (
    ".yaml",
    ".yml",
    ".json",
    ".c",
    ".h",
    ".cpp",
    ".so",
    ".o",
    ".pyc",
    ".pt",
    ".safetensors",
)


def verify_cloud_safe_arch_mods_tarball(archive_path: str | Path) -> list[str]:
    """Fail-closed verifier guaranteeing exact 8-file cloud-safe ``arch_mods`` tarball boundary."""
    path = Path(archive_path)
    if not path.is_file():
        raise ValueError(f"arch_mods archive does not exist: {path}")

    seen_names: list[str] = []
    stub_content: bytes | None = None
    with tarfile.open(path, "r:gz") as tar:
        for member in tar.getmembers():
            name = member.name
            if not member.isfile() or member.issym() or member.islnk():
                raise ValueError(f"Non-regular or link entry forbidden in arch_mods tarball: {name!r}")
            if name.startswith("/") or ".." in Path(name).parts:
                raise ValueError(f"Unsafe path traversal entry in arch_mods tarball: {name!r}")
            low = name.lower()
            if any(bad in low for bad in _FORBIDDEN_TARBALL_SUBSTRINGS):
                raise ValueError(f"Forbidden path substring in arch_mods tarball: {name!r}")
            if any(low.endswith(ext) for ext in _FORBIDDEN_TARBALL_EXTS):
                raise ValueError(f"Forbidden file extension in arch_mods tarball: {name!r}")
            seen_names.append(name)
            if name == "obf_re_rl/cloud/__init__.py":
                extracted = tar.extractfile(member)
                stub_content = extracted.read() if extracted is not None else b""

    expected_sorted = sorted(CLOUD_SAFE_ARCH_MODS_ALLOWLIST)
    if len(seen_names) != len(set(seen_names)):
        raise ValueError(f"Duplicate entries detected in arch_mods tarball: {seen_names}")
    if sorted(seen_names) != expected_sorted:
        raise ValueError(
            f"arch_mods tarball member set mismatch: got {sorted(seen_names)}, expected {expected_sorted}"
        )
    if stub_content is None:
        raise ValueError("arch_mods tarball missing synthetic obf_re_rl/cloud/__init__.py stub.")
    stub_text = stub_content.decode("utf-8", errors="replace").lower()
    for bad_import in ("colab_backend", "openai_compat", "mock_backend", "httpx"):
        if bad_import in stub_text:
            raise ValueError(
                f"arch_mods tarball obf_re_rl/cloud/__init__.py leaks forbidden dependency {bad_import!r}."
            )
    return expected_sorted


def build_cloud_safe_arch_mods_tarball(
    output_path: str | Path,
    *,
    src_root: str | Path | None = None,
) -> Path:
    """Build a deterministic, strictly allowlisted 8-file cloud-safe ``arch_mods`` tarball.

    Replaces ``obf_re_rl/cloud/__init__.py`` with a 1-line zero-import stub so remote
    Colab workers can ``import obf_re_rl.cloud.arch_mods`` without importing ``httpx``,
    ``colab_backend``, ``verifier``, ``corpus``, or ``orchestrator``.
    """
    root = Path(src_root) if src_root is not None else Path(__file__).resolve().parents[2]
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    with tarfile.open(out, "w:gz") as tar:
        for rel_path in CLOUD_SAFE_ARCH_MODS_ALLOWLIST:
            if rel_path == "obf_re_rl/cloud/__init__.py":
                data = _CLOUD_SAFE_STUB_INIT
            else:
                src_file = root / rel_path
                if not src_file.is_file():
                    raise FileNotFoundError(
                        f"Required cloud-safe arch_mods source file missing: {src_file}"
                    )
                data = src_file.read_bytes()
            info = tarfile.TarInfo(name=rel_path)
            info.size = len(data)
            info.mtime = 0
            info.uid = 0
            info.gid = 0
            info.uname = ""
            info.gname = ""
            info.mode = 0o644
            tar.addfile(info, io.BytesIO(data))

    verify_cloud_safe_arch_mods_tarball(out)
    return out


def _batch_needs_arch_mods_bundle(batch: RolloutBatch) -> bool:
    if any(spec.enabled for spec in batch.model.arch_mods):
        return True
    if batch.plugin_params.get("force_upload_arch_mods"):
        return True
    if batch.model.lora_adapter_path:
        ckpt_dir = Path(batch.model.lora_adapter_path)
        if (ckpt_dir / "arch_mods_manifest.json").is_file() or (
            ckpt_dir / "arch_mods_weights.pt"
        ).is_file():
            return True
    return False


@TRAINER_BACKEND_REGISTRY.register("colab_grpo")
class ColabGRPOTrainer(RLTrainerBackend):
    """Decoupled Google Colab GPU LoRA GRPO/GSPO trainer consuming locally-scored rollouts."""

    trainer_kind: str = "colab_grpo"

    def __init__(
        self,
        hardware: HardwareProfile,
        *,
        colab_bin: str = DEFAULT_COLAB_BIN,
        config_path: str | None = None,
        worker_id: str | None = None,
        config_dir: str | Path = "/tmp",
        fallback_gpu_tier: GPUTier | None = None,
        trainer_engine: Literal["auto", "unsloth", "peft"] = "auto",
        min_balance_cu: float = 5.0,
        max_cu_budget: float | None = None,
        max_active_assignments: int | None = None,
        timeout_sec: float = 1800.0,
        install_packages: Sequence[str] = (),
        session_prefix: str = "obf-re-rl",
        remote_work_dir: str = "/content/obf_re_rl_train",
        hall_of_fame_root: str | Path | None = None,
        reuse_session_for_training: bool = True,
        vram_release_threshold_mib: int = 500,
        use_vllm_sleep_mode: bool = False,
        max_503_retries: int = 2,
        retry_503_backoff_sec: float = 5.0,
        sleep_fn: Callable[[float], None] = time.sleep,
        cli: ColabCLI | None = None,
        **plugin_params: Any,
    ) -> None:
        resolve_colab_gpu_flag(hardware.gpu_tier, high_mem=hardware.high_mem)
        resolved_fallback = (
            fallback_gpu_tier if fallback_gpu_tier is not None else hardware.fallback_gpu_tier
        )
        if resolved_fallback is not None:
            resolve_colab_gpu_flag(resolved_fallback, high_mem=hardware.high_mem)

        self.hardware = hardware
        self.worker_id = worker_id
        self.config_dir = Path(config_dir)
        self.fallback_gpu_tier: GPUTier | None = resolved_fallback
        self.trainer_engine = trainer_engine
        self.timeout_sec = float(timeout_sec)
        self.install_packages = list(install_packages)
        self.session_prefix = session_prefix
        self.remote_work_dir = remote_work_dir.rstrip("/")
        self.hall_of_fame_root = Path(hall_of_fame_root) if hall_of_fame_root else None
        self.reuse_session_for_training = bool(reuse_session_for_training)
        self.vram_release_threshold_mib = max(64, int(vram_release_threshold_mib))
        self.use_vllm_sleep_mode = bool(use_vllm_sleep_mode)
        self.max_503_retries = max(0, int(max_503_retries))
        self._retry_503_backoff_sec = max(0.0, float(retry_503_backoff_sec))
        self._sleep_fn = sleep_fn
        self.plugin_params: dict[str, Any] = dict(plugin_params)

        if cli is not None:
            self.cli = (
                cli.with_worker_config(worker_id, config_dir=config_dir, config_path=config_path)
                if (worker_id and cli.config_path is None)
                else cli
            )
        else:
            self.cli = ColabCLI(
                colab_bin=colab_bin,
                config_path=config_path,
                worker_id=worker_id,
                config_dir=config_dir,
            )
        self.budget_guard = ColabBudgetGuard(
            self.cli,
            hardware,
            min_balance_cu=min_balance_cu,
            max_cu_budget=max_cu_budget,
            max_active_assignments=max_active_assignments,
        )

    def train_step(
        self,
        batch: RolloutBatch,
        *,
        shared_session: ColabSession | None = None,
        inference_backend: ColabInferenceBackend | None = None,
    ) -> TrainStepResult:
        resolve_safe_dtype(batch.model.dtype, self.hardware)
        step_tag = f"{batch.role}_s{batch.step}_{uuid.uuid4().hex[:6]}"
        remote_batch = f"{self.remote_work_dir}/{step_tag}_batch.json"
        remote_result = f"{self.remote_work_dir}/{step_tag}_result.json"
        remote_ckpt_dir = f"{self.remote_work_dir}/{step_tag}_ckpt"
        remote_ckpt_archive = f"{self.remote_work_dir}/{step_tag}_ckpt.tar.gz"
        remote_resume_archive = f"{self.remote_work_dir}/{step_tag}_resume.tar.gz"
        remote_arch_mods_archive = f"{self.remote_work_dir}/{step_tag}_arch_mods.tar.gz"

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

            local_arch_mods_archive: Path | None = None
            if _batch_needs_arch_mods_bundle(batch):
                local_arch_mods_archive = build_cloud_safe_arch_mods_tarball(
                    tmp / "arch_mods_bundle.tar.gz"
                )

            env = {
                "OBF_RE_RL_BATCH_PATH": remote_batch,
                "OBF_RE_RL_RESULT_PATH": remote_result,
                "OBF_RE_RL_OUTPUT_DIR": remote_ckpt_dir,
                "OBF_RE_RL_ARCHIVE_PATH": remote_ckpt_archive,
                "OBF_RE_RL_TRAINER_ENGINE": self.trainer_engine,
            }
            if local_resume_archive is not None:
                env["OBF_RE_RL_ADAPTER_ARCHIVE"] = remote_resume_archive
            if local_arch_mods_archive is not None:
                env["OBF_RE_RL_ARCH_MODS_ARCHIVE"] = remote_arch_mods_archive

            reused_sess: ColabSession | None = None
            if self.reuse_session_for_training:
                candidate = shared_session or (
                    inference_backend.shared_session if inference_backend is not None else None
                )
                if candidate is not None and candidate.active:
                    reused_sess = candidate

            vram_stop_report: dict[str, Any] | None = None
            step_cu = 0.0

            if reused_sess is not None:
                if inference_backend is not None:
                    vram_stop_report = inference_backend.stop_persistent_vllm_instances(
                        vram_threshold_mib=self.vram_release_threshold_mib
                    )
                    if vram_stop_report.get("vram_released") is False:
                        raise ColabCLIError(
                            f"vLLM failed to release VRAM below {self.vram_release_threshold_mib} MiB "
                            f"before in-place training: {vram_stop_report}"
                        )
                try:
                    reused_sess.upload(local_batch, remote_batch)
                    if local_resume_archive is not None:
                        reused_sess.upload(local_resume_archive, remote_resume_archive)
                    if local_arch_mods_archive is not None:
                        reused_sess.upload(local_arch_mods_archive, remote_arch_mods_archive)
                    reused_sess.exec_file(GRPO_STEP_SCRIPT, env=env, timeout=self.timeout_sec)
                    reused_sess.download(remote_result, local_result)
                    if batch.output_checkpoint_dir:
                        reused_sess.download(remote_ckpt_archive, local_archive)
                finally:
                    step_cu = reused_sess.record_elapsed_since_last()
                    if reused_sess.budget_guard is not self.budget_guard:
                        self.budget_guard.cumulative_cu_used = round(
                            self.budget_guard.cumulative_cu_used + step_cu, 5
                        )
            else:
                session_name = f"{self.session_prefix}-grpo-{uuid.uuid4().hex[:6]}"
                with ColabSession(
                    self.cli,
                    self.hardware,
                    session_name=session_name,
                    budget_guard=self.budget_guard,
                    estimated_minutes=max(3.0, len(batch.samples) * 0.5),
                    install_packages=self.install_packages,
                    worker_id=self.worker_id,
                    config_dir=self.config_dir,
                    fallback_gpu_tier=self.fallback_gpu_tier,
                    max_503_retries=self.max_503_retries,
                    retry_503_backoff_sec=self._retry_503_backoff_sec,
                    sleep_fn=self._sleep_fn,
                ) as sess:
                    sess.upload(local_batch, remote_batch)
                    if local_resume_archive is not None:
                        sess.upload(local_resume_archive, remote_resume_archive)
                    if local_arch_mods_archive is not None:
                        sess.upload(local_arch_mods_archive, remote_arch_mods_archive)
                    sess.exec_file(GRPO_STEP_SCRIPT, env=env, timeout=self.timeout_sec)
                    sess.download(remote_result, local_result)
                    if batch.output_checkpoint_dir:
                        sess.download(remote_ckpt_archive, local_archive)
                step_cu = sess.estimated_cu_used

            result_dict = json.loads(local_result.read_text(encoding="utf-8"))
            result_dict["trainer_backend"] = self.trainer_kind
            result_dict["estimated_cu_used"] = step_cu

            result_meta = dict(result_dict.get("metadata") or {})
            result_meta["reused_session"] = reused_sess is not None
            result_meta["arch_mods_bundle_uploaded"] = local_arch_mods_archive is not None
            if reused_sess is not None:
                result_meta["session_name"] = reused_sess.session_name
                result_meta["remote_checkpoint_dir"] = remote_ckpt_dir
                if vram_stop_report is not None:
                    result_meta["vram_stop_report"] = vram_stop_report
            result_dict["metadata"] = result_meta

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
                "fallback_gpu_tier": self.fallback_gpu_tier,
                "config_path": self.cli.config_path,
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


# ---------------------------------------------------------------------------
# Concurrent Multi-Worker Colab Probe Sweep (Isolated --config + Global CU Cap)
# ---------------------------------------------------------------------------


@dataclass
class ConcurrentWorkerSpec:
    """Declarative specification for one isolated parallel Colab probe worker."""

    worker_id: str
    hardware: HardwareProfile
    models: list[ModelSpec] = field(default_factory=list)
    requests: list[InferenceRequest] = field(default_factory=list)
    estimated_minutes: float = 10.0
    config_path: str | None = None
    fallback_gpu_tier: GPUTier | None = None
    install_packages: list[str] = field(default_factory=list)
    session_prefix: str = "obf-probe"
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def estimated_cu(self) -> float:
        return round(
            (max(self.estimated_minutes, 0.0) / 60.0) * self.hardware.estimated_cu_per_hour,
            4,
        )


@dataclass
class ConcurrentWorkerResult:
    """Outcome and hardware/CU telemetry for one concurrent sweep worker."""

    worker_id: str
    requested_gpu_tier: str
    effective_gpu_tier: str
    config_path: str
    ok: bool
    serialized_fallback: bool = False
    used_gpu_fallback: bool = False
    estimated_cu_used: float = 0.0
    elapsed_sec: float = 0.0
    output: Any = None
    error: str | None = None


@dataclass
class ConcurrentSweepResult:
    """Aggregated outcome across all workers in :func:`run_concurrent_probe_sweep`."""

    results: list[ConcurrentWorkerResult]
    total_cu_used: float
    max_total_cu: float
    serialized_fallback_triggered: bool
    workers_succeeded: int
    workers_failed: int
    elapsed_sec: float


class GlobalCUBudgetGuard:
    """Thread-safe aggregate Compute Unit cap enforced across concurrent Colab workers."""

    def __init__(
        self,
        *,
        max_total_cu: float = 15.0,
        min_balance_cu: float = 5.0,
    ) -> None:
        self.max_total_cu = float(max_total_cu)
        self.min_balance_cu = float(min_balance_cu)
        self._lock = threading.Lock()
        self._reserved_by_worker: dict[str, float] = {}
        self._spent_cu: float = 0.0
        self.last_usage: ColabUsageInfo | None = None

    @property
    def spent_cu(self) -> float:
        with self._lock:
            return round(self._spent_cu, 5)

    @property
    def reserved_cu(self) -> float:
        with self._lock:
            return round(sum(self._reserved_by_worker.values()), 5)

    @property
    def remaining_cu(self) -> float:
        with self._lock:
            return round(
                max(0.0, self.max_total_cu - self._spent_cu - sum(self._reserved_by_worker.values())),
                5,
            )

    def check_sweep_preflight(
        self,
        cli: ColabCLI,
        workers: Sequence[ConcurrentWorkerSpec],
    ) -> ColabUsageInfo:
        """Verify global CU cap and account balance before provisioning ANY worker."""
        usage = cli.usage()
        with self._lock:
            self.last_usage = usage
            total_est = round(sum(w.estimated_cu for w in workers), 4)
            if usage.current_balance < self.min_balance_cu:
                raise ComputeUnitBudgetError(
                    f"Account CU balance ({usage.current_balance:.2f}) is below safety floor "
                    f"({self.min_balance_cu:.2f} CU). Refusing to launch concurrent sweep."
                )
            if self.max_total_cu <= 0.0 or total_est > self.max_total_cu:
                raise ComputeUnitBudgetError(
                    f"Estimated concurrent sweep cost ({total_est:.3f} CU across {len(workers)} "
                    f"workers) exceeds global max_total_cu cap ({self.max_total_cu:.3f} CU)."
                )
            if usage.current_balance < total_est:
                raise ComputeUnitBudgetError(
                    f"Account CU balance ({usage.current_balance:.2f}) is insufficient for "
                    f"estimated sweep cost ({total_est:.3f} CU)."
                )
        return usage

    def reserve(self, worker_id: str, estimated_cu: float, cli: ColabCLI) -> ColabUsageInfo:
        """Atomically verify balance & global cap and reserve CU for ``worker_id``."""
        usage = cli.usage()
        with self._lock:
            self.last_usage = usage
            active_reserved = sum(self._reserved_by_worker.values())
            if usage.current_balance < self.min_balance_cu:
                raise ComputeUnitBudgetError(
                    f"Account CU balance ({usage.current_balance:.2f}) below safety floor "
                    f"({self.min_balance_cu:.2f} CU)."
                )
            projected = self._spent_cu + active_reserved + estimated_cu
            if projected > self.max_total_cu + 1e-9:
                raise ComputeUnitBudgetError(
                    f"Worker {worker_id!r} estimated cost ({estimated_cu:.3f} CU) would breach "
                    f"global max_total_cu ({self.max_total_cu:.3f} CU; spent={self._spent_cu:.3f}, "
                    f"reserved={active_reserved:.3f})."
                )
            self._reserved_by_worker[worker_id] = estimated_cu
        return usage

    def commit(self, worker_id: str, actual_cu: float) -> float:
        """Release worker reservation and record actual metered CU."""
        with self._lock:
            self._reserved_by_worker.pop(worker_id, None)
            self._spent_cu = round(self._spent_cu + max(0.0, float(actual_cu)), 5)
            return self._spent_cu

    def release(self, worker_id: str) -> None:
        """Release reservation when a worker fails or defers before spending CU."""
        with self._lock:
            self._reserved_by_worker.pop(worker_id, None)


def run_concurrent_probe_sweep(
    workers: Sequence[ConcurrentWorkerSpec],
    worker_fn: Callable[[ConcurrentWorkerSpec, ColabCLI, ColabSession | None], Any] | None = None,
    *,
    max_total_cu: float = 15.0,
    min_balance_cu: float = 5.0,
    max_workers: int | None = None,
    colab_bin: str = DEFAULT_COLAB_BIN,
    config_dir: str | Path = "/tmp",
    cli_factory: Callable[[str, str], ColabCLI] | None = None,
    manage_sessions: bool = True,
) -> ConcurrentSweepResult:
    """Execute a concurrent multi-GPU Colab probe sweep safely under a strict CU cap.

    Guarantees:
        1. Every worker runs with its own isolated ``--config /tmp/colab_worker_<id>.json``
           so parallel processes NEVER corrupt ``~/.config/colab-cli/sessions.json``.
        2. Strict global ``max_total_cu`` cap checked before allocating any GPU and
           re-checked atomically before each worker starts.
        3. Every managed :class:`ColabSession` runs inside ``try...finally: colab stop``.
        4. Supports per-worker ``fallback_gpu_tier`` (e.g. ``G4 -> A100``).
        5. If a concurrent assignment limit (HTTP 400 / 412 / ``TooManyAssignments``) hits
           during the parallel wave, deferred workers automatically run serially once
           active workers stop and release their Colab VM slots.
    """
    worker_list = list(workers)
    t_sweep_start = time.monotonic()
    if not worker_list:
        return ConcurrentSweepResult(
            results=[],
            total_cu_used=0.0,
            max_total_cu=float(max_total_cu),
            serialized_fallback_triggered=False,
            workers_succeeded=0,
            workers_failed=0,
            elapsed_sec=0.0,
        )

    # Validate GPU tiers and resolve unique isolated --config files upfront.
    resolved_configs: dict[str, str] = {}
    seen_configs: set[str] = set()
    for spec in worker_list:
        resolve_colab_gpu_flag(spec.hardware.gpu_tier, high_mem=spec.hardware.high_mem)
        fb = spec.fallback_gpu_tier or spec.hardware.fallback_gpu_tier
        if fb is not None:
            resolve_colab_gpu_flag(fb, high_mem=spec.hardware.high_mem)
        cfg_path = spec.config_path or isolated_worker_config_path(
            spec.worker_id, config_dir=config_dir
        )
        if cfg_path in seen_configs:
            raise ValueError(
                f"Concurrent workers must not share --config path {cfg_path!r}; "
                "assign distinct worker_id or config_path values."
            )
        seen_configs.add(cfg_path)
        resolved_configs[spec.worker_id] = cfg_path

    def _make_cli(spec: ConcurrentWorkerSpec) -> ColabCLI:
        cfg_path = resolved_configs[spec.worker_id]
        if cli_factory is not None:
            cli = cli_factory(spec.worker_id, cfg_path)
            if cli.config_path is None:
                cli = cli.with_worker_config(spec.worker_id, config_path=cfg_path)
            return cli
        return ColabCLI(
            colab_bin=colab_bin,
            config_path=cfg_path,
            worker_id=spec.worker_id,
            config_dir=config_dir,
        )

    global_guard = GlobalCUBudgetGuard(
        max_total_cu=max_total_cu,
        min_balance_cu=min_balance_cu,
    )
    # Pre-flight CU balance & aggregate budget check before allocating any VM.
    preflight_cli = _make_cli(worker_list[0])
    global_guard.check_sweep_preflight(preflight_cli, worker_list)

    def _run_one(
        spec: ConcurrentWorkerSpec,
        *,
        allow_defer_on_concurrency: bool,
        serialized_fallback: bool,
    ) -> tuple[ConcurrentWorkerResult | None, bool]:
        cfg_path = resolved_configs[spec.worker_id]
        cli = _make_cli(spec)
        t0 = time.monotonic()
        est_cu = spec.estimated_cu
        reserved = False
        sess: ColabSession | None = None
        effective_tier: GPUTier = spec.hardware.gpu_tier
        used_gpu_fallback = False
        cu_used = 0.0

        try:
            global_guard.reserve(spec.worker_id, est_cu, cli)
            reserved = True
            fb_tier = spec.fallback_gpu_tier or spec.hardware.fallback_gpu_tier
            delegate_to_backend = worker_fn is None and bool(spec.requests)

            if manage_sessions and not delegate_to_backend:
                sess = ColabSession(
                    cli,
                    spec.hardware,
                    session_name=f"{spec.session_prefix}-{spec.worker_id}-{uuid.uuid4().hex[:6]}",
                    budget_guard=None,
                    estimated_minutes=spec.estimated_minutes,
                    install_packages=spec.install_packages,
                    worker_id=spec.worker_id,
                    config_dir=config_dir,
                    fallback_gpu_tier=fb_tier,
                )
                sess.start()
                effective_tier = sess.effective_gpu_tier
                used_gpu_fallback = sess.used_fallback_gpu

            if worker_fn is not None:
                output = worker_fn(spec, cli, sess)
            elif delegate_to_backend:
                backend = ColabInferenceBackend(
                    spec.hardware,
                    config_path=cfg_path,
                    worker_id=spec.worker_id,
                    config_dir=config_dir,
                    fallback_gpu_tier=fb_tier,
                    min_balance_cu=min_balance_cu,
                    max_cu_budget=max_total_cu,
                    install_packages=spec.install_packages,
                    session_prefix=spec.session_prefix,
                    cli=cli,
                )
                output = backend.generate_batch(spec.requests)
                cu_used = backend.budget_guard.cumulative_cu_used
                if output and output[0].gpu_tier is not None:
                    effective_tier = output[0].gpu_tier
                    used_gpu_fallback = effective_tier != spec.hardware.gpu_tier
            else:
                output = {"worker_id": spec.worker_id, "models": [m.model_id for m in spec.models]}

            if sess is not None:
                sess.stop(suppress_errors=False)
                cu_used = max(cu_used, sess.estimated_cu_used)

            global_guard.commit(spec.worker_id, cu_used)
            reserved = False
            return (
                ConcurrentWorkerResult(
                    worker_id=spec.worker_id,
                    requested_gpu_tier=spec.hardware.gpu_tier,
                    effective_gpu_tier=effective_tier,
                    config_path=cfg_path,
                    ok=True,
                    serialized_fallback=serialized_fallback,
                    used_gpu_fallback=used_gpu_fallback,
                    estimated_cu_used=round(cu_used, 5),
                    elapsed_sec=round(time.monotonic() - t0, 3),
                    output=output,
                    error=None,
                ),
                False,
            )
        except ColabCLIError as exc:
            if sess is not None and sess.active:
                sess.stop(suppress_errors=True)
                cu_used = max(cu_used, sess.estimated_cu_used)
            if allow_defer_on_concurrency and is_concurrency_limit_error(exc) and not (
                sess is not None and sess.estimated_cu_used > 0.0
            ):
                if reserved:
                    global_guard.release(spec.worker_id)
                    reserved = False
                logger.warning(
                    "Worker %s hit concurrent assignment limit (%s); deferring to serial fallback.",
                    spec.worker_id,
                    exc,
                )
                return None, True

            if reserved:
                global_guard.commit(spec.worker_id, cu_used)
                reserved = False
            return (
                ConcurrentWorkerResult(
                    worker_id=spec.worker_id,
                    requested_gpu_tier=spec.hardware.gpu_tier,
                    effective_gpu_tier=effective_tier,
                    config_path=cfg_path,
                    ok=False,
                    serialized_fallback=serialized_fallback,
                    used_gpu_fallback=used_gpu_fallback,
                    estimated_cu_used=round(cu_used, 5),
                    elapsed_sec=round(time.monotonic() - t0, 3),
                    output=None,
                    error=str(exc),
                ),
                False,
            )
        except Exception as exc:
            if sess is not None and sess.active:
                sess.stop(suppress_errors=True)
                cu_used = max(cu_used, sess.estimated_cu_used)
            if reserved:
                global_guard.commit(spec.worker_id, cu_used)
                reserved = False
            return (
                ConcurrentWorkerResult(
                    worker_id=spec.worker_id,
                    requested_gpu_tier=spec.hardware.gpu_tier,
                    effective_gpu_tier=effective_tier,
                    config_path=cfg_path,
                    ok=False,
                    serialized_fallback=serialized_fallback,
                    used_gpu_fallback=used_gpu_fallback,
                    estimated_cu_used=round(cu_used, 5),
                    elapsed_sec=round(time.monotonic() - t0, 3),
                    output=None,
                    error=str(exc),
                ),
                False,
            )
        finally:
            if sess is not None and sess.active:
                sess.stop(suppress_errors=True)
            if reserved:
                global_guard.release(spec.worker_id)

    results_by_id: dict[str, ConcurrentWorkerResult] = {}
    deferred_specs: list[ConcurrentWorkerSpec] = []
    pool_size = max(1, min(max_workers or len(worker_list), len(worker_list)))

    # Wave 1: concurrent execution across isolated workers.
    if pool_size == 1 or len(worker_list) == 1:
        for spec in worker_list:
            res, _ = _run_one(spec, allow_defer_on_concurrency=False, serialized_fallback=False)
            assert res is not None
            results_by_id[spec.worker_id] = res
    else:
        with ThreadPoolExecutor(max_workers=pool_size) as pool:
            future_map = {
                pool.submit(
                    _run_one,
                    spec,
                    allow_defer_on_concurrency=True,
                    serialized_fallback=False,
                ): spec
                for spec in worker_list
            }
            for fut in as_completed(future_map):
                spec = future_map[fut]
                res, deferred = fut.result()
                if deferred:
                    deferred_specs.append(spec)
                elif res is not None:
                    results_by_id[spec.worker_id] = res

    # Wave 2: serialize any deferred workers cleanly after active VMs have stopped.
    serialized_triggered = bool(deferred_specs)
    if deferred_specs:
        # Preserve original submission order for deterministic execution.
        order_idx = {w.worker_id: idx for idx, w in enumerate(worker_list)}
        deferred_specs.sort(key=lambda w: order_idx[w.worker_id])
        for spec in deferred_specs:
            res, _ = _run_one(spec, allow_defer_on_concurrency=False, serialized_fallback=True)
            assert res is not None
            results_by_id[spec.worker_id] = res

    ordered_results = [results_by_id[w.worker_id] for w in worker_list]
    succeeded = sum(1 for r in ordered_results if r.ok)
    failed = len(ordered_results) - succeeded
    return ConcurrentSweepResult(
        results=ordered_results,
        total_cu_used=global_guard.spent_cu,
        max_total_cu=float(max_total_cu),
        serialized_fallback_triggered=serialized_triggered,
        workers_succeeded=succeeded,
        workers_failed=failed,
        elapsed_sec=round(time.monotonic() - t_sweep_start, 3),
    )

