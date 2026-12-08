"""Abstract base classes, exceptions, and helpers for cloud inference & RL backends.

Architectural invariant:
    Only model inference and optional GPU LoRA/GRPO updates run behind these
    interfaces. Compilation, sandboxing, differential verification, and reward
    computation stay strictly inside the local Docker verifier.
"""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from collections.abc import Sequence
from typing import Any

from obf_re_rl.protocol import (
    InferenceRequest,
    InferenceResponse,
    RolloutBatch,
    TrainStepResult,
)
from obf_re_rl.registry import TRAINER_BACKEND_REGISTRY

_THINK_TAG_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL | re.IGNORECASE)
_GEMMA_THOUGHT_RE = re.compile(
    r"<\|channel>thought\s*\n?(.*?)<channel\|>",
    re.DOTALL | re.IGNORECASE,
)
_HARMONY_ANALYSIS_RE = re.compile(
    r"<\|channel\|>analysis<\|message\|>(.*?)(?:<\|end\|>|<\|return\|>)",
    re.DOTALL | re.IGNORECASE,
)
_HARMONY_FINAL_RE = re.compile(
    r"<\|channel\|>final<\|message\|>(.*?)(?:<\|end\|>|<\|return\|>|$)",
    re.DOTALL | re.IGNORECASE,
)


class CloudBackendError(RuntimeError):
    """Base error raised by cloud inference or RL trainer backends."""


class ComputeUnitBudgetError(CloudBackendError):
    """Raised when a cloud operation would violate CU balance or budget caps."""


class ColabCLIError(CloudBackendError):
    """Raised when a ``colab`` CLI command exits non-zero or fails to parse."""

    def __init__(
        self,
        message: str,
        *,
        returncode: int | None = None,
        stdout: str = "",
        stderr: str = "",
        command: Sequence[str] | None = None,
    ) -> None:
        super().__init__(message)
        self.returncode = returncode
        self.stdout = stdout
        self.stderr = stderr
        self.command = list(command) if command is not None else []


def split_reasoning_and_content(text: str) -> tuple[str | None, str]:
    """Extract optional ``<think>...</think>``, Gemma-4 thought, or Harmony analysis trace."""
    for pattern in (_THINK_TAG_RE, _GEMMA_THOUGHT_RE):
        match = pattern.search(text)
        if match:
            trace = match.group(1).strip()
            cleaned = (text[: match.start()] + text[match.end() :]).strip()
            return (trace or None), cleaned
    harm_match = _HARMONY_ANALYSIS_RE.search(text)
    if harm_match:
        trace = harm_match.group(1).strip()
        final_match = _HARMONY_FINAL_RE.search(text)
        if final_match:
            cleaned = final_match.group(1).strip()
        else:
            cleaned = (text[: harm_match.start()] + text[harm_match.end() :]).strip()
        return (trace or None), cleaned
    if "<think>" in text and "</think>" not in text:
        before, after = text.split("<think>", 1)
        return (after.strip() or None), before.strip()
    if "<|channel>thought" in text and "<channel|>" not in text:
        before, after = text.split("<|channel>thought", 1)
        return (after.strip() or None), before.strip()
    return None, text.strip()


class InferenceBackend(ABC):
    """Abstract cloud or local model inference provider.

    Implementations register in :data:`obf_re_rl.registry.INFERENCE_BACKEND_REGISTRY`
    so new providers (Colab, OpenAI-compatible vLLM/SGLang/Ollama, Modal, RunPod,
    mock) can be selected declaratively via YAML config without editing core loops.
    """

    backend_kind: str = "custom"

    @abstractmethod
    def generate(self, request: InferenceRequest) -> InferenceResponse:
        """Run inference for a single :class:`InferenceRequest`."""

    def generate_batch(self, requests: Sequence[InferenceRequest]) -> list[InferenceResponse]:
        """Run inference for a batch of requests, preserving request order."""
        return [self.generate(req) for req in requests]

    def health_check(self) -> dict[str, Any]:
        """Return lightweight backend status without consuming GPU compute."""
        return {"status": "ok", "backend": self.backend_kind}

    def close(self) -> None:  # noqa: B027
        """Release resources (HTTP clients, persistent Colab sessions, etc.)."""
        return None

    def __enter__(self) -> InferenceBackend:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


class RLTrainerBackend(ABC):
    """Abstract decoupled cloud RL policy update backend (e.g., Colab LoRA GRPO).

    Consumes locally-scored :class:`RolloutBatch` trajectories and returns
    checkpoint + telemetry metadata in :class:`TrainStepResult`.
    """

    trainer_kind: str = "custom"

    @abstractmethod
    def train_step(self, batch: RolloutBatch) -> TrainStepResult:
        """Execute one decoupled RL update step on locally-scored rollouts."""

    def health_check(self) -> dict[str, Any]:
        """Return lightweight trainer status without consuming GPU compute."""
        return {"status": "ok", "trainer_backend": self.trainer_kind}

    def close(self) -> None:  # noqa: B027
        """Release any managed sessions or open resources."""
        return None

    def __enter__(self) -> RLTrainerBackend:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


@TRAINER_BACKEND_REGISTRY.register("noop")
class NoopRLTrainer(RLTrainerBackend):
    """Zero-CU no-op RL trainer for evaluation-only or dry-run workflows."""

    trainer_kind: str = "noop"

    def __init__(self, **kwargs: Any) -> None:
        self.plugin_params = dict(kwargs)
        self.recorded_batches: list[RolloutBatch] = []

    def train_step(self, batch: RolloutBatch) -> TrainStepResult:
        self.recorded_batches.append(batch)
        mean_reward = (
            sum(s.reward for s in batch.samples) / len(batch.samples) if batch.samples else 0.0
        )
        return TrainStepResult(
            batch_id=batch.batch_id,
            step=batch.step,
            role=batch.role,
            trainer_backend=self.trainer_kind,
            loss=0.0,
            kl_divergence=0.0,
            mean_reward=round(mean_reward, 6),
            checkpoint_path=batch.output_checkpoint_dir,
            peak_vram_gb=0.0,
            wall_time_sec=0.0,
            estimated_cu_used=0.0,
            metrics={"num_samples": float(len(batch.samples)), "noop": 1.0},
        )
