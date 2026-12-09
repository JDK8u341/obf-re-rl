"""Cloud inference, decoupled RL trainer backends, and post-training arch mods.

Importing this package registers the built-in plugins:
    - Inference backends (``INFERENCE_BACKEND_REGISTRY``): ``colab``,
      ``openai_compat``, ``frontier_api``, ``mock``
    - Trainer backends (``TRAINER_BACKEND_REGISTRY``): ``colab_grpo``,
      ``noop``, ``mock``
    - Architecture modification plugins (``ARCH_MOD_REGISTRY``):
      ``special_tokens_resize``, ``semantic_domain_vocab_extension``,
      ``identity_block_expansion``, ``dense_top_block_expansion``,
      ``moe_shared_expert_adapter``, ``native_shared_expert_width_expansion``,
      ``native_qwen3_moe_shared_expert_injection``,
      ``aux_verifier_value_head``, ``rope_yarn_scale``
"""

from __future__ import annotations

from typing import Any

from obf_re_rl.cloud.arch_mods import (
    DEFAULT_DOMAIN_SPECIAL_TOKENS,
    DEFAULT_MLP_ATTR_NAMES,
    DEFAULT_RE_SPECIAL_TOKENS,
    DEFAULT_ZERO_INIT_PATTERNS,
    MANIFEST_FILENAME,
    WEIGHTS_FILENAME,
    ArchModManifest,
    ArchModPlugin,
    AuxVerifierValueHeadPlugin,
    DenseTopBlockExpansionPlugin,
    IdentityBlockExpansionPlugin,
    MoESharedExpertAdapterPlugin,
    NativeQwen3MoeSharedExpertInjectionPlugin,
    NativeSharedExpertWidthExpansionPlugin,
    RoPEYaRNScalePlugin,
    SemanticDomainVocabExtensionPlugin,
    SpecialTokensResizePlugin,
    apply_arch_mods,
    collect_arch_mod_parameters,
    compare_outputs_close,
    compare_prob_distributions_close,
    count_parameters,
    disable_arch_mods,
    emit_qwen3_moe_shared_auto_map,
    ensure_arch_mod_params_trainable,
    export_vllm_merged_checkpoint,
    extract_output_tensor,
    fair_cast_export_bf16,
    freeze_moe_routers,
    freeze_ple_and_vision,
    get_aux_verifier_value_head_cls,
    get_dense_swiglu_mlp_cls,
    get_native_swiglu_shared_expert_cls,
    get_shared_domain_expert_adapter_cls,
    load_arch_mod_manifest,
    load_arch_mod_state,
    run_model_forward,
    save_arch_mod_manifest,
    save_arch_mod_state,
    set_new_token_logit_mask,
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
    CLOUD_SAFE_ARCH_MODS_ALLOWLIST,
    DEFAULT_COLAB_BIN,
    GPU_TIER_TO_CLI_FLAG,
    VALID_COLAB_GPU_FLAGS,
    Colab503CooldownError,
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
    build_cloud_safe_arch_mods_tarball,
    extract_framed_jsonl,
    is_concurrency_limit_error,
    is_gpu_unavailable_error,
    is_http_503_error,
    isolated_worker_config_path,
    parse_colab_usage,
    resolve_colab_gpu_flag,
    resolve_safe_dtype,
    run_concurrent_probe_sweep,
    verify_cloud_safe_arch_mods_tarball,
)
from obf_re_rl.cloud.mock_backend import MockInferenceBackend, MockRLTrainer
from obf_re_rl.cloud.openai_compat import (
    FRONTIER_LIST_PRICING_USD_PER_1M,
    STALE_FLOATING_MODEL_ALIASES,
    FrontierAPIBackend,
    OpenAICompatBackend,
    detect_refusal,
    estimate_frontier_cost_usd,
    is_model_fallback,
)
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
    "CLOUD_SAFE_ARCH_MODS_ALLOWLIST",
    "DEFAULT_COLAB_BIN",
    "DEFAULT_DOMAIN_SPECIAL_TOKENS",
    "DEFAULT_MLP_ATTR_NAMES",
    "DEFAULT_RE_SPECIAL_TOKENS",
    "DEFAULT_ZERO_INIT_PATTERNS",
    "FRONTIER_LIST_PRICING_USD_PER_1M",
    "GPU_TIER_TO_CLI_FLAG",
    "MANIFEST_FILENAME",
    "STALE_FLOATING_MODEL_ALIASES",
    "VALID_COLAB_GPU_FLAGS",
    "WEIGHTS_FILENAME",
    "ArchModManifest",
    "ArchModPlugin",
    "AuxVerifierValueHeadPlugin",
    "CloudBackendError",
    "Colab503CooldownError",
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
    "DenseTopBlockExpansionPlugin",
    "FrontierAPIBackend",
    "GlobalCUBudgetGuard",
    "IdentityBlockExpansionPlugin",
    "InferenceBackend",
    "MoESharedExpertAdapterPlugin",
    "MockInferenceBackend",
    "MockRLTrainer",
    "NativeQwen3MoeSharedExpertInjectionPlugin",
    "NativeSharedExpertWidthExpansionPlugin",
    "NoopRLTrainer",
    "OpenAICompatBackend",
    "RLTrainerBackend",
    "RoPEYaRNScalePlugin",
    "SemanticDomainVocabExtensionPlugin",
    "SpecialTokensResizePlugin",
    "apply_arch_mods",
    "build_cloud_safe_arch_mods_tarball",
    "collect_arch_mod_parameters",
    "compare_outputs_close",
    "compare_prob_distributions_close",
    "count_parameters",
    "create_inference_backend",
    "create_trainer_backend",
    "detect_refusal",
    "disable_arch_mods",
    "emit_qwen3_moe_shared_auto_map",
    "ensure_arch_mod_params_trainable",
    "estimate_frontier_cost_usd",
    "export_vllm_merged_checkpoint",
    "extract_framed_jsonl",
    "extract_output_tensor",
    "fair_cast_export_bf16",
    "freeze_moe_routers",
    "freeze_ple_and_vision",
    "get_aux_verifier_value_head_cls",
    "get_dense_swiglu_mlp_cls",
    "get_native_swiglu_shared_expert_cls",
    "get_shared_domain_expert_adapter_cls",
    "is_concurrency_limit_error",
    "is_gpu_unavailable_error",
    "is_http_503_error",
    "is_model_fallback",
    "isolated_worker_config_path",
    "load_arch_mod_manifest",
    "load_arch_mod_state",
    "parse_colab_usage",
    "resolve_colab_gpu_flag",
    "resolve_safe_dtype",
    "run_concurrent_probe_sweep",
    "run_model_forward",
    "save_arch_mod_manifest",
    "save_arch_mod_state",
    "set_new_token_logit_mask",
    "split_reasoning_and_content",
    "verify_cloud_safe_arch_mods_tarball",
]
