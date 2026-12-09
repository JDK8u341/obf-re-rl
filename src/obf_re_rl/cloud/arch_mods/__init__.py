"""First-class post-training architecture customization plugins (``ARCH_MOD_REGISTRY``).

Importing this package registers all 9 built-in PyTorch architecture
modification plugins in :data:`obf_re_rl.registry.ARCH_MOD_REGISTRY`:
    - ``special_tokens_resize``
    - ``semantic_domain_vocab_extension`` (ARCH-3)
    - ``identity_block_expansion``
    - ``dense_top_block_expansion`` (ARCH-4)
    - ``moe_shared_expert_adapter``
    - ``native_shared_expert_width_expansion`` (ARCH-1+)
    - ``native_qwen3_moe_shared_expert_injection`` (ARCH-2)
    - ``aux_verifier_value_head`` (ARCH-5)
    - ``rope_yarn_scale``
"""

from __future__ import annotations

from obf_re_rl.cloud.arch_mods.base import (
    MANIFEST_FILENAME,
    ArchModManifest,
    ArchModPlugin,
    apply_arch_mods,
    compare_outputs_close,
    compare_prob_distributions_close,
    count_parameters,
    extract_output_tensor,
    load_arch_mod_manifest,
    run_model_forward,
    save_arch_mod_manifest,
)
from obf_re_rl.cloud.arch_mods.plugins import (
    DEFAULT_DOMAIN_SPECIAL_TOKENS,
    DEFAULT_MLP_ATTR_NAMES,
    DEFAULT_RE_SPECIAL_TOKENS,
    DEFAULT_ZERO_INIT_PATTERNS,
    AuxVerifierValueHeadPlugin,
    DenseTopBlockExpansionPlugin,
    IdentityBlockExpansionPlugin,
    MoESharedExpertAdapterPlugin,
    NativeQwen3MoeSharedExpertInjectionPlugin,
    NativeSharedExpertWidthExpansionPlugin,
    RoPEYaRNScalePlugin,
    SemanticDomainVocabExtensionPlugin,
    SpecialTokensResizePlugin,
    freeze_moe_routers,
    freeze_ple_and_vision,
    get_aux_verifier_value_head_cls,
    get_dense_swiglu_mlp_cls,
    get_native_swiglu_shared_expert_cls,
    get_shared_domain_expert_adapter_cls,
    set_new_token_logit_mask,
)
from obf_re_rl.cloud.arch_mods.state import (
    WEIGHTS_FILENAME,
    collect_arch_mod_parameters,
    disable_arch_mods,
    emit_qwen3_moe_shared_auto_map,
    ensure_arch_mod_params_trainable,
    export_vllm_merged_checkpoint,
    fair_cast_export_bf16,
    load_arch_mod_state,
    save_arch_mod_state,
)

__all__ = [
    "DEFAULT_DOMAIN_SPECIAL_TOKENS",
    "DEFAULT_MLP_ATTR_NAMES",
    "DEFAULT_RE_SPECIAL_TOKENS",
    "DEFAULT_ZERO_INIT_PATTERNS",
    "MANIFEST_FILENAME",
    "WEIGHTS_FILENAME",
    "ArchModManifest",
    "ArchModPlugin",
    "AuxVerifierValueHeadPlugin",
    "DenseTopBlockExpansionPlugin",
    "IdentityBlockExpansionPlugin",
    "MoESharedExpertAdapterPlugin",
    "NativeQwen3MoeSharedExpertInjectionPlugin",
    "NativeSharedExpertWidthExpansionPlugin",
    "RoPEYaRNScalePlugin",
    "SemanticDomainVocabExtensionPlugin",
    "SpecialTokensResizePlugin",
    "apply_arch_mods",
    "collect_arch_mod_parameters",
    "compare_outputs_close",
    "compare_prob_distributions_close",
    "count_parameters",
    "disable_arch_mods",
    "emit_qwen3_moe_shared_auto_map",
    "ensure_arch_mod_params_trainable",
    "export_vllm_merged_checkpoint",
    "extract_output_tensor",
    "fair_cast_export_bf16",
    "freeze_moe_routers",
    "freeze_ple_and_vision",
    "get_aux_verifier_value_head_cls",
    "get_dense_swiglu_mlp_cls",
    "get_native_swiglu_shared_expert_cls",
    "get_shared_domain_expert_adapter_cls",
    "load_arch_mod_manifest",
    "load_arch_mod_state",
    "run_model_forward",
    "save_arch_mod_manifest",
    "save_arch_mod_state",
    "set_new_token_logit_mask",
]
