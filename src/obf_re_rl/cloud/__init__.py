"""Cloud inference, decoupled RL trainer backends, and post-training arch mods.

Importing this package registers the built-in plugins:
    - Inference backends (``INFERENCE_BACKEND_REGISTRY``): ``colab``,
      ``openai_compat``, ``mock``
    - Trainer backends (``TRAINER_BACKEND_REGISTRY``): ``colab_grpo``,
      ``noop``, ``mock``
    - Architecture modification plugins (``ARCH_MOD_REGISTRY``):
      ``special_tokens_resize``, ``identity_block_expansion``,
      ``moe_shared_expert_adapter``, ``rope_yarn_scale``
"""

from __future__ import annotations

from typing import Any

from obf_re_rl.cloud.arch_mods import (
    DEFAULT_RE_SPECIAL_TOKENS,
    MANIFEST_FILENAME,
    ArchModManifest,
    ArchModPlugin,
    IdentityBlockExpansionPlugin,
    MoESharedExpertAdapterPlugin,
    RoPEYaRNScalePlugin,
    SpecialTokensResizePlugin,
    apply_arch_mods,
    freeze_moe_routers,
    freeze_ple_and_vision,
    load_arch_mod_manifest,
    save_arch_mod_manifest,
)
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
    ConcurrentSweepResult,
    ConcurrentWorkerResult,
    ConcurrentWorkerSpec,
    GlobalCUBudgetGuard,
    extract_framed_jsonl,
    is_concurrency_limit_error,
    is_gpu_unavailable_error,
    isolated_worker_config_path,
    parse_colab_usage,
    resolve_colab_gpu_flag,
    resolve_safe_dtype,
    run_concurrent_probe_sweep,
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
    "DEFAULT_RE_SPECIAL_TOKENS",
    "GPU_TIER_TO_CLI_FLAG",
    "MANIFEST_FILENAME",
    "VALID_COLAB_GPU_FLAGS",
    "ArchModManifest",
    "ArchModPlugin",
    "CloudBackendError",
    "ColabBudgetGuard",
    "ColabCLI",
    "ColabCLIError",
    "ColabGRPOTrainer",
    "ColabInferenceBackend",
    "ColabSession",
    "ColabUsageInfo",
    "ComputeUnitBudgetError",
    "ConcurrentSweepResult",
    "ConcurrentWorkerResult",
    "ConcurrentWorkerSpec",
    "GlobalCUBudgetGuard",
    "IdentityBlockExpansionPlugin",
    "InferenceBackend",
    "MoESharedExpertAdapterPlugin",
    "MockInferenceBackend",
    "MockRLTrainer",
    "NoopRLTrainer",
    "OpenAICompatBackend",
    "RLTrainerBackend",
    "RoPEYaRNScalePlugin",
    "SpecialTokensResizePlugin",
    "apply_arch_mods",
    "create_inference_backend",
    "create_trainer_backend",
    "extract_framed_jsonl",
    "freeze_moe_routers",
    "freeze_ple_and_vision",
    "is_concurrency_limit_error",
    "is_gpu_unavailable_error",
    "isolated_worker_config_path",
    "load_arch_mod_manifest",
    "parse_colab_usage",
    "resolve_colab_gpu_flag",
    "resolve_safe_dtype",
    "run_concurrent_probe_sweep",
    "save_arch_mod_manifest",
    "split_reasoning_and_content",
]
