"""First-class post-training architecture customization plugins (``ARCH_MOD_REGISTRY``).

Importing this package registers all 4 built-in PyTorch architecture
modification plugins in :data:`obf_re_rl.registry.ARCH_MOD_REGISTRY`:
    - ``special_tokens_resize``
    - ``identity_block_expansion``
    - ``moe_shared_expert_adapter``
    - ``rope_yarn_scale``
"""

from __future__ import annotations

from obf_re_rl.cloud.arch_mods.base import (
    MANIFEST_FILENAME,
    ArchModManifest,
    ArchModPlugin,
    apply_arch_mods,
    compare_outputs_close,
    count_parameters,
    extract_output_tensor,
    load_arch_mod_manifest,
    run_model_forward,
    save_arch_mod_manifest,
)
from obf_re_rl.cloud.arch_mods.plugins import (
    DEFAULT_MLP_ATTR_NAMES,
    DEFAULT_RE_SPECIAL_TOKENS,
    DEFAULT_ZERO_INIT_PATTERNS,
    IdentityBlockExpansionPlugin,
    MoESharedExpertAdapterPlugin,
    RoPEYaRNScalePlugin,
    SpecialTokensResizePlugin,
    freeze_moe_routers,
    freeze_ple_and_vision,
    get_shared_domain_expert_adapter_cls,
)

__all__ = [
    "DEFAULT_MLP_ATTR_NAMES",
    "DEFAULT_RE_SPECIAL_TOKENS",
    "DEFAULT_ZERO_INIT_PATTERNS",
    "MANIFEST_FILENAME",
    "ArchModManifest",
    "ArchModPlugin",
    "IdentityBlockExpansionPlugin",
    "MoESharedExpertAdapterPlugin",
    "RoPEYaRNScalePlugin",
    "SpecialTokensResizePlugin",
    "apply_arch_mods",
    "compare_outputs_close",
    "count_parameters",
    "extract_output_tensor",
    "freeze_moe_routers",
    "freeze_ple_and_vision",
    "get_shared_domain_expert_adapter_cls",
    "load_arch_mod_manifest",
    "run_model_forward",
    "save_arch_mod_manifest",
]
