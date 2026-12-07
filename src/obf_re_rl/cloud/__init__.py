"""Cloud inference and decoupled RL trainer backends for ``obf_re_rl``.

Importing this package registers the built-in inference and RL trainer plugins:
    - Inference backends (``INFERENCE_BACKEND_REGISTRY``): ``colab``,
      ``openai_compat``, ``mock``
    - Trainer backends (``TRAINER_BACKEND_REGISTRY``): ``colab_grpo``,
      ``noop``, ``mock``
"""

from __future__ import annotations

from typing import Any

from obf_re_rl.cloud.base import (
    CloudBackendError,
    ColabCLIError,
    ComputeUnitBudgetError,
    InferenceBackend,
    NoopRLTrainer,
    RLTrainerBackend,
    split_reasoning_and_content,
)
from obf_re_rl.cloud.colab_backend import (
    DEFAULT_COLAB_BIN,
    GPU_TIER_TO_CLI_FLAG,
    VALID_COLAB_GPU_FLAGS,
    ColabBudgetGuard,
    ColabCLI,
    ColabGRPOTrainer,
    ColabInferenceBackend,
    ColabSession,
    ColabUsageInfo,
    extract_framed_jsonl,
    parse_colab_usage,
    resolve_colab_gpu_flag,
    resolve_safe_dtype,
)
from obf_re_rl.cloud.mock_backend import MockInferenceBackend, MockRLTrainer
from obf_re_rl.cloud.openai_compat import OpenAICompatBackend
from obf_re_rl.registry import INFERENCE_BACKEND_REGISTRY, TRAINER_BACKEND_REGISTRY


def create_inference_backend(kind: str, **kwargs: Any) -> InferenceBackend:
    """Instantiate a registered :class:`InferenceBackend` by plugin name."""
    backend = INFERENCE_BACKEND_REGISTRY.create(kind, **kwargs)
    if not isinstance(backend, InferenceBackend):
        raise TypeError(
            f"Registered inference backend {kind!r} did not return an InferenceBackend instance."
        )
    return backend


def create_trainer_backend(kind: str, **kwargs: Any) -> RLTrainerBackend:
    """Instantiate a registered :class:`RLTrainerBackend` by plugin name."""
    trainer = TRAINER_BACKEND_REGISTRY.create(kind, **kwargs)
    if not isinstance(trainer, RLTrainerBackend):
        raise TypeError(
            f"Registered trainer backend {kind!r} did not return an RLTrainerBackend instance."
        )
    return trainer


__all__ = [
    "DEFAULT_COLAB_BIN",
    "GPU_TIER_TO_CLI_FLAG",
    "VALID_COLAB_GPU_FLAGS",
    "CloudBackendError",
    "ColabBudgetGuard",
    "ColabCLI",
    "ColabCLIError",
    "ColabGRPOTrainer",
    "ColabInferenceBackend",
    "ColabSession",
    "ColabUsageInfo",
    "ComputeUnitBudgetError",
    "InferenceBackend",
    "MockInferenceBackend",
    "MockRLTrainer",
    "NoopRLTrainer",
    "OpenAICompatBackend",
    "RLTrainerBackend",
    "create_inference_backend",
    "create_trainer_backend",
    "extract_framed_jsonl",
    "parse_colab_usage",
    "resolve_colab_gpu_flag",
    "resolve_safe_dtype",
    "split_reasoning_and_content",
]
