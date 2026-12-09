#!/usr/bin/env python3
"""Standalone decoupled LoRA GRPO/GSPO update script for Colab/remote GPUs.

Consumes a locally-scored ``RolloutBatch`` JSON file (where all compilation,
sandboxing, differential testing, and reward scoring already ran inside the
local Docker verifier) and runs a GPU-only LoRA / Arch-Mod RL update with KL
anchoring against the frozen base policy (using ``disable_adapter()`` so no
second copy of base weights is needed in VRAM).

Phase-2 Upgrades:
    - **Fixes 32 GiB OOM**: Replaces full-sequence ``shift_logits.float()`` with
      512-token chunked ``lm_head`` log-prob computation strictly on
      ``action_mask == 1`` assistant tokens (zero full-sequence logit spike!).
    - **Strict Multi-Turn Tool Masking**: Masks prompt AND ``<tool_response>``
      tokens (``action_mask == 0``) from BOTH policy gradient AND KL penalty.
    - **Real MoE GSPO**: Sequence-level geometric-mean importance sampling ratio
      (``importance_sampling_level="sequence"``), tight GSPO clip bounds
      (``eps_low=3e-4, eps_high=4e-4``), frozen MoE routers, ``aux_loss_coef=0.0``,
      DAPO zero-variance group filtering, Dr.GRPO constant length normalization,
      and ``adamw_8bit`` optimizer preference.
    - **First-Class Architecture Customization**: Applies ``model.arch_mods`` via
      ``ARCH_MOD_REGISTRY`` before optimizer creation and persists
      ``arch_mods_manifest.json`` + custom weights alongside LoRA checkpoints.
    - **0-CU Local CPU Testing**: Supports ``--dry-run`` and clean PyTorch CPU
      helper APIs for testing chunked logprobs, GSPO, tool masking, and arch mods.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import re
import shutil
import sys
import tarfile
import tempfile
import time
from collections import defaultdict
from collections.abc import Callable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

_TOOL_RESPONSE_SPAN_RE = re.compile(
    r"<tool_response\b[^>]*>.*?</tool_response>",
    re.DOTALL | re.IGNORECASE,
)

_COMPACTED_MEMORY_SPAN_RE = re.compile(
    r"<compacted_working_memory\b[^>]*>.*?</compacted_working_memory>",
    re.DOTALL | re.IGNORECASE,
)

_MASKED_INLINE_SPAN_RE = re.compile(
    r"<(tool_response|compacted_working_memory)\b[^>]*>.*?</\1>",
    re.DOTALL | re.IGNORECASE,
)

_SEQ_ALGORITHMS: frozenset[str] = frozenset({"gspo", "seq_cispo"})

_NO_WEIGHT_DECAY_MODULE_ATTRS: tuple[str, ...] = (
    "_obf_re_rl_expanded_shared_expert",
    "_obf_re_rl_resized_embedding",
    "_obf_re_rl_resized_lm_head",
)

_ARCH_MOD_MODEL_MARKER_ATTRS: tuple[str, ...] = (
    "_obf_re_rl_expanded_shared_expert",
    "_obf_re_rl_native_shared_expert",
    "_obf_re_rl_expanded_block",
    "_obf_re_rl_resized_lm_head",
    "_obf_re_rl_resized_embedding",
    "shared_domain_expert_down",
)

_ROUTER_PARAM_TOKENS: tuple[str, ...] = (
    ".router.",
    ".mlp.gate.",
    ".block_sparse_moe.gate.",
    ".moe.gate.",
    ".feed_forward.gate.",
)

_VISION_AUDIO_PATH_TOKENS: tuple[str, ...] = (
    ".vision_tower.",
    ".vision_model.",
    ".visual.",
    ".visual_",
    ".multi_modal_projector.",
    ".mm_projector.",
    ".audio_tower.",
    ".audio_model.",
    ".embed_vision.",
    ".embed_audio.",
)

_UNSUPPORTED_LORA_WRAPPER_TOKENS: tuple[str, ...] = (
    "clippablelinear",
)

DEFAULT_LORA_TARGET_LEAVES: tuple[str, ...] = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)

_DOWNLOAD_IGNORE_PATTERNS: tuple[tuple[str, list[str]], ...] = (
    ("gpt-oss", ["original/*"]),
    ("devstral-small-2", ["consolidated*.safetensors"]),
    ("ministral-3", ["consolidated*.safetensors"]),
    ("magistral", ["consolidated*.safetensors"]),
    ("autodecompiler", ["rng_state*", "zero_to_fp32.py", "optimizer*", "scheduler*"]),
)


def _env_bool(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def resolve_ignore_patterns(model_id: str) -> list[str]:
    """Return HF download ``ignore_patterns`` to skip duplicate/trainer-dump weights."""
    lower = model_id.lower()
    patterns: list[str] = []
    for needle, pats in _DOWNLOAD_IGNORE_PATTERNS:
        if needle in lower:
            patterns.extend(pats)
    return list(dict.fromkeys(patterns))


def _is_peft_supported_linear_module(mod: Any) -> bool:
    """Return True only for actual PEFT-supported linear layers (excluding ``*ClippableLinear`` wrappers)."""
    import torch.nn as nn  # type: ignore[import-not-found]

    cls_name = type(mod).__name__
    cls_low = cls_name.lower()
    if any(tok in cls_low for tok in _UNSUPPORTED_LORA_WRAPPER_TOKENS):
        return False
    return isinstance(mod, nn.Linear) or cls_name == "Conv1D"


def _is_excluded_lora_path(
    mod_name: str,
    *,
    exclude_vision: bool = True,
    exclude_routers: bool = True,
) -> bool:
    dotted = f".{mod_name.lower()}."
    if exclude_vision and any(tok in dotted for tok in _VISION_AUDIO_PATH_TOKENS):
        return True
    if "aux_verifier_head" in dotted or "shared_expert_gate" in dotted:
        return True
    if exclude_routers:
        if "shared_domain_expert" in dotted:
            return True
        if any(tok in dotted for tok in _ROUTER_PARAM_TOKENS):
            return True
        leaf = mod_name.split(".")[-1].lower()
        if leaf in {"gate", "router"}:
            return True
    return False


def select_lora_target_modules(
    model: Any,
    candidate_leaves: Sequence[str] | None = None,
    *,
    exclude_vision: bool = True,
    exclude_routers: bool = True,
    exclude_expanded_blocks: bool = False,
    exclude_arch_mod_modules: bool = True,
) -> list[str]:
    """Select PEFT-safe LoRA ``target_modules`` on text-only AND multimodal/VLM models.

    On multimodal/VLM models like ``google/gemma-4-26B-A4B-it``, vision-tower layers
    use ``Gemma4ClippableLinear`` wrappers named ``q_proj``/``k_proj``/``v_proj``/``o_proj``.
    Passing bare leaf names to PEFT crashes with ``ValueError: Target module
    Gemma4ClippableLinear is not supported``.

    Also excludes training-only ``ARCH-5`` ``aux_verifier_head``, ``shared_expert_gate``,
    and densely trained ``ARCH-1+`` / ``ARCH-2`` native ``shared_expert`` subtrees so
    LoRA never double-wraps natively trained architecture modifications.
    """
    leaves = tuple(candidate_leaves) if candidate_leaves is not None else DEFAULT_LORA_TARGET_LEAVES
    leaf_set = set(leaves)

    excluded_prefixes_list: list[str] = []
    if exclude_expanded_blocks:
        for mname, m in model.named_modules():
            if mname and getattr(m, "_obf_re_rl_expanded_block", False):
                excluded_prefixes_list.append(f"{mname}.")
    if exclude_arch_mod_modules:
        for mname, m in model.named_modules():
            if not mname:
                continue
            if getattr(m, "_obf_re_rl_aux_verifier_head", False):
                excluded_prefixes_list.append(f"{mname}.")
            if getattr(m, "_obf_re_rl_expanded_shared_expert", False):
                excluded_prefixes_list.append(f"{mname}.")
            if getattr(m, "_obf_re_rl_native_shared_expert", False):
                excluded_prefixes_list.append(f"{mname}.shared_expert.")
                excluded_prefixes_list.append(f"{mname}.shared_expert_gate.")
    excluded_prefixes: tuple[str, ...] = tuple(dict.fromkeys(excluded_prefixes_list))

    accepted_full: list[str] = []
    accepted_leaves: set[str] = set()
    rejected_matching_leaf: list[str] = []
    wrapper_inner_fallbacks: list[str] = []

    for mod_name, mod in model.named_modules():
        if not mod_name:
            continue
        leaf = mod_name.split(".")[-1]
        if leaf not in leaf_set:
            continue

        in_excluded_prefix = bool(
            excluded_prefixes
            and any(
                mod_name.startswith(pref) or f"{mod_name}." == pref
                for pref in excluded_prefixes
            )
        )
        excluded = in_excluded_prefix or _is_excluded_lora_path(
            mod_name,
            exclude_vision=exclude_vision,
            exclude_routers=exclude_routers,
        )
        supported = _is_peft_supported_linear_module(mod)

        if not excluded and supported:
            accepted_full.append(mod_name)
            accepted_leaves.add(leaf)
        else:
            rejected_matching_leaf.append(mod_name)
            if not excluded and not supported:
                inner_lin = getattr(mod, "linear", None)
                if inner_lin is not None and _is_peft_supported_linear_module(inner_lin):
                    wrapper_inner_fallbacks.append(f"{mod_name}.linear")

    if not accepted_full and wrapper_inner_fallbacks:
        return wrapper_inner_fallbacks

    if not accepted_full:
        return list(leaves)

    if rejected_matching_leaf:
        # Must use exact full module paths so PEFT never matches rejected vision/arch-mod leaves!
        return accepted_full

    return [leaf for leaf in leaves if leaf in accepted_leaves]


def compute_group_advantages(
    samples: list[dict[str, Any]],
    eps: float = 1e-6,
    *,
    scale_by_std: bool = True,
) -> list[float]:
    """Compute GRPO/GSPO/Dr.GRPO group-relative advantages for each rollout sample.

    For each ``group_id`` (falling back to ``task_id``):
        - Standard GRPO/GSPO (``scale_by_std=True``):
          ``A_i = (r_i - mean(r_g)) / (std(r_g) + eps)``
        - Dr.GRPO (``scale_by_std=False``):
          ``A_i = r_i - mean(r_g)`` (eliminates difficulty-std bias)

    If a sample already carries a non-null ``advantage``, that value is preserved.
    If all rewards in a multi-sample group are equal (``std <= eps``), advantages
    in that group are ``0.0``. For singleton groups, advantages are centered around
    the global batch mean.
    """
    if not samples:
        return []

    all_rewards = [float(s["reward"]) for s in samples]
    global_mean = sum(all_rewards) / len(all_rewards)

    groups: dict[str, list[int]] = defaultdict(list)
    for idx, sample in enumerate(samples):
        gid = str(sample.get("group_id") or sample.get("task_id") or f"sample_{idx}")
        groups[gid].append(idx)

    advantages = [0.0] * len(samples)
    for indices in groups.values():
        if len(indices) == 1:
            i = indices[0]
            pre = samples[i].get("advantage")
            advantages[i] = float(pre) if pre is not None else float(samples[i]["reward"]) - global_mean
            continue

        group_rewards = [float(samples[i]["reward"]) for i in indices]
        mean_r = sum(group_rewards) / len(group_rewards)
        var_r = sum((r - mean_r) ** 2 for r in group_rewards) / len(group_rewards)
        std_r = math.sqrt(var_r)

        for i, r in zip(indices, group_rewards, strict=True):
            pre = samples[i].get("advantage")
            if pre is not None:
                advantages[i] = float(pre)
            elif std_r <= eps:
                advantages[i] = 0.0
            elif scale_by_std:
                advantages[i] = (r - mean_r) / (std_r + eps)
            else:
                advantages[i] = r - mean_r

    return advantages


def filter_zero_variance_groups(
    samples: list[dict[str, Any]],
    advantages: list[float],
    eps: float = 1e-6,
) -> tuple[list[dict[str, Any]], list[float], int]:
    """DAPO dynamic sampling: drop multi-sample prompt groups with zero reward variance.

    Returns ``(kept_samples, kept_advantages, dropped_count)``.
    """
    if len(samples) != len(advantages):
        raise ValueError("samples and advantages must have equal length.")
    if not samples:
        return [], [], 0

    groups: dict[str, list[int]] = defaultdict(list)
    for idx, sample in enumerate(samples):
        gid = str(sample.get("group_id") or sample.get("task_id") or f"sample_{idx}")
        groups[gid].append(idx)

    drop_indices: set[int] = set()
    for indices in groups.values():
        if len(indices) < 2:
            continue
        # Preserve explicitly provided non-zero advantages even if rewards match.
        if any(
            samples[i].get("advantage") is not None and abs(float(samples[i]["advantage"])) > eps
            for i in indices
        ):
            continue
        rewards = [float(samples[i]["reward"]) for i in indices]
        mean_r = sum(rewards) / len(rewards)
        var_r = sum((r - mean_r) ** 2 for r in rewards) / len(rewards)
        if math.sqrt(var_r) <= eps:
            drop_indices.update(indices)

    kept_samples: list[dict[str, Any]] = []
    kept_advs: list[float] = []
    for idx, (s, a) in enumerate(zip(samples, advantages, strict=True)):
        if idx not in drop_indices:
            kept_samples.append(s)
            kept_advs.append(a)
    return kept_samples, kept_advs, len(drop_indices)


def assert_privileged_split_is_train(
    sample: Mapping[str, Any],
    batch_split: str | None = None,
) -> None:
    """Fail closed if privileged HDPO/DualOPSD conditioning is attempted outside ``train``."""
    if batch_split in {"val", "final_held_out"}:
        raise ValueError(
            f"DualOPSD/HDPO privileged conditioning is strictly forbidden on batch split={batch_split!r}."
        )
    sample_split = sample.get("split")
    if sample_split != "train":
        raise ValueError(
            "DualOPSD/HDPO privileged conditioning requires sample.split == 'train' "
            f"(got {sample_split!r}); refusing val/final_held_out/missing split."
        )


def validate_batch_split_guard(batch: Mapping[str, Any]) -> None:
    """Reject ``final_held_out`` training batches and non-train privileged references."""
    batch_split = batch.get("split")
    if batch_split == "final_held_out":
        raise ValueError("Training on 'final_held_out' split is strictly forbidden.")
    for sample in batch.get("samples") or []:
        if not isinstance(sample, Mapping):
            continue
        if sample.get("split") == "final_held_out":
            raise ValueError(
                f"Sample {sample.get('task_id')!r} belongs to 'final_held_out' split; refusing training."
            )
        if sample.get("privileged_reference_c") is not None:
            assert_privileged_split_is_train(sample, batch_split=batch_split)


def partition_zero_variance_for_hdpo(
    samples: list[dict[str, Any]],
    advantages: list[float],
    *,
    batch_split: str | None = None,
    eps: float = 1e-6,
) -> tuple[list[dict[str, Any]], list[float], list[dict[str, Any]], int]:
    """DAPO/HDPO partitioner: rescue train-only zero-variance cliff groups with privileged refs."""
    if len(samples) != len(advantages):
        raise ValueError("samples and advantages must have equal length.")
    if not samples:
        return [], [], [], 0

    groups: dict[str, list[int]] = defaultdict(list)
    for idx, sample in enumerate(samples):
        gid = str(sample.get("group_id") or sample.get("task_id") or f"sample_{idx}")
        groups[gid].append(idx)

    zero_var_indices: set[int] = set()
    for indices in groups.values():
        if len(indices) < 2:
            continue
        if any(
            samples[i].get("advantage") is not None and abs(float(samples[i]["advantage"])) > eps
            for i in indices
        ):
            continue
        rewards = [float(samples[i]["reward"]) for i in indices]
        mean_r = sum(rewards) / len(rewards)
        var_r = sum((r - mean_r) ** 2 for r in rewards) / len(rewards)
        if math.sqrt(var_r) <= eps:
            zero_var_indices.update(indices)

    kept_samples: list[dict[str, Any]] = []
    kept_advs: list[float] = []
    opsd_cliff_samples: list[dict[str, Any]] = []
    dropped_count = 0

    for idx, (s, a) in enumerate(zip(samples, advantages, strict=True)):
        if idx not in zero_var_indices:
            kept_samples.append(s)
            kept_advs.append(a)
        else:
            dropped_count += 1
            if s.get("privileged_reference_c"):
                assert_privileged_split_is_train(s, batch_split=batch_split)
                opsd_cliff_samples.append(s)

    return kept_samples, kept_advs, opsd_cliff_samples, dropped_count


def resolve_rl_hyperparams(
    batch: dict[str, Any],
    args: argparse.Namespace | None = None,
) -> dict[str, Any]:
    """Resolve effective GSPO/GRPO/DAPO/Dr.GRPO/SAPO/Seq-CISPO settings from batch + CLI."""
    plugin_params = dict(batch.get("plugin_params") or {})

    cli_algo = str(getattr(args, "algorithm", "") or "") if args is not None else ""
    algorithm = str(cli_algo or batch.get("algorithm") or "grpo").lower()

    cli_is_level = str(getattr(args, "importance_sampling_level", "") or "") if args is not None else ""
    batch_is_level = batch.get("importance_sampling_level")
    if cli_is_level:
        is_level = cli_is_level.lower()
    elif batch_is_level:
        is_level = str(batch_is_level).lower()
    else:
        is_level = "sequence" if algorithm in _SEQ_ALGORITHMS else "token"

    is_sequence = algorithm in _SEQ_ALGORITHMS or is_level == "sequence"

    eps_low = (
        args.clip_eps_low
        if args is not None and getattr(args, "clip_eps_low", None) is not None
        else batch.get("eps_low")
    )
    eps_high = (
        args.clip_eps_high
        if args is not None and getattr(args, "clip_eps_high", None) is not None
        else batch.get("eps_high")
    )
    if eps_low is None:
        if is_sequence:
            eps_low = 3e-4
        elif args is not None and getattr(args, "clip_eps", None) is not None:
            eps_low = float(args.clip_eps)
        else:
            eps_low = 0.2
    if eps_high is None:
        if is_sequence:
            eps_high = 4e-4
        elif args is not None and getattr(args, "clip_eps", None) is not None:
            eps_high = float(args.clip_eps)
        else:
            eps_high = 0.2

    freeze_routers = bool(
        batch.get("freeze_routers", False)
        or (args is not None and getattr(args, "freeze_routers", False))
    )
    aux_loss_coef = float(
        args.aux_loss_coef
        if args is not None and getattr(args, "aux_loss_coef", None) is not None
        else batch.get("aux_loss_coef", 0.0)
    )
    filter_zero_var = bool(
        batch.get("filter_zero_variance_groups", False)
        or algorithm == "dapo"
        or (args is not None and getattr(args, "filter_zero_variance_groups", False))
    )
    cli_len_norm = str(getattr(args, "length_norm_mode", "") or "") if args is not None else ""
    length_norm_mode = str(
        cli_len_norm
        or batch.get("length_norm_mode")
        or ("dr_grpo" if algorithm == "dr_grpo" else "token")
    ).lower()
    chunk_size_tokens = int(
        args.chunk_size_tokens
        if args is not None and getattr(args, "chunk_size_tokens", None) is not None
        else batch.get("chunk_size_tokens", 512)
    )
    mask_tool_tokens = bool(batch.get("mask_tool_tokens", True))

    cli_seg_weight = str(getattr(args, "segment_weighting", "") or "") if args is not None else ""
    segment_weighting = str(
        cli_seg_weight
        or batch.get("segment_weighting")
        or plugin_params.get("segment_weighting")
        or "token_proportional"
    ).lower()

    cli_fp32_head = getattr(args, "fp32_lm_head", None) if args is not None else None
    fp32_lm_head = (
        bool(cli_fp32_head)
        if cli_fp32_head is not None
        else bool(plugin_params.get("fp32_lm_head", True))
    )
    cli_tis = getattr(args, "tis_clip_max", None) if args is not None else None
    tis_clip_max = float(
        cli_tis if cli_tis is not None else plugin_params.get("tis_clip_max", 2.0)
    )
    fair_cast = bool(
        (args is not None and getattr(args, "fair_cast", False))
        or plugin_params.get("fair_cast", False)
    )
    use_rslora = bool(
        (args is not None and getattr(args, "use_rslora", False))
        or plugin_params.get("use_rslora", False)
    )
    merged_export_dir = str(
        (getattr(args, "merged_export_dir", "") if args is not None else "")
        or plugin_params.get("merged_export_dir", "")
    )

    return {
        "algorithm": algorithm,
        "importance_sampling_level": is_level,
        "eps_low": float(eps_low),
        "eps_high": float(eps_high),
        "freeze_routers": freeze_routers,
        "aux_loss_coef": aux_loss_coef,
        "filter_zero_variance_groups": filter_zero_var,
        "length_norm_mode": length_norm_mode,
        "chunk_size_tokens": max(1, chunk_size_tokens),
        "mask_tool_tokens": mask_tool_tokens,
        "segment_weighting": segment_weighting,
        "sapo_tau_pos": float(plugin_params.get("sapo_tau_pos", 1.0)),
        "sapo_tau_neg": float(plugin_params.get("sapo_tau_neg", 1.05)),
        "tis_clip_max": tis_clip_max,
        "pos_nll_coef": float(plugin_params.get("pos_nll_coef", 0.0)),
        "fp32_lm_head": fp32_lm_head,
        "fair_cast": fair_cast,
        "use_rslora": use_rslora,
        "weight_decay": float(plugin_params.get("weight_decay", 0.01)),
        "dual_opsd_enabled": bool(
            plugin_params.get("dual_opsd_enabled", plugin_params.get("hdpo_enabled", False))
        ),
        "dual_opsd_coef": float(plugin_params.get("dual_opsd_coef", 0.1)),
        "dual_opsd_topk": max(1, int(plugin_params.get("dual_opsd_topk", 64))),
        "dual_opsd_tau": float(plugin_params.get("dual_opsd_tau", 1e-7)),
        "dual_opsd_kl_cap": float(plugin_params.get("dual_opsd_kl_cap", 10.0)),
        "dual_opsd_teacher_lr": float(
            plugin_params.get("dual_opsd_teacher_lr", batch.get("learning_rate", 1e-5))
        ),
        "suffice_coef": float(plugin_params.get("suffice_coef", 0.0)),
        "trigrpo_enabled": bool(plugin_params.get("trigrpo_enabled", False)),
        "trigrpo_sibling_weight": float(plugin_params.get("trigrpo_sibling_weight", 0.5)),
        "trigrpo_alpha_prog": float(plugin_params.get("trigrpo_alpha_prog", 0.15)),
        "trigrpo_alpha_reg": float(plugin_params.get("trigrpo_alpha_reg", 0.25)),
        "trigrpo_failing_ceiling": float(plugin_params.get("trigrpo_failing_ceiling", -0.05)),
        "aux_value_loss_coef": float(plugin_params.get("aux_value_loss_coef", 0.0)),
        "aux_value_detach_hidden": bool(plugin_params.get("aux_value_detach_hidden", True)),
        "merged_export_dir": merged_export_dir,
    }


def configure_moe_aux_loss(model: Any, *, aux_loss_coef: float = 0.0) -> None:
    """Configure MoE router auxiliary load-balancing loss on HF configs without freezing."""
    roots = [model]
    if hasattr(model, "get_base_model") and callable(model.get_base_model):
        with contextlib.suppress(Exception):
            roots.append(model.get_base_model())
    for root in roots:
        cfg = getattr(root, "config", None)
        for c in (cfg, getattr(cfg, "text_config", None)):
            if c is None:
                continue
            if hasattr(c, "router_aux_loss_coef"):
                c.router_aux_loss_coef = float(aux_loss_coef)
            if hasattr(c, "aux_loss_coef"):
                c.aux_loss_coef = float(aux_loss_coef)
            if hasattr(c, "output_router_logits"):
                c.output_router_logits = bool(aux_loss_coef > 0.0)


def freeze_moe_router_params(model: Any, *, aux_loss_coef: float = 0.0) -> list[str]:
    """Freeze MoE router gate weights/biases and configure ``router_aux_loss_coef``."""
    frozen: list[str] = []
    for name, param in model.named_parameters():
        dotted = f".{name}"
        if (
            "gate_proj" in name
            or "shared_domain_expert" in name
            or "shared_expert_gate" in name
            or "shared_expert." in name
            or ".shared_expert." in dotted
            or "aux_verifier_head" in name
        ):
            continue
        is_router = (
            any(tok in dotted for tok in _ROUTER_PARAM_TOKENS)
            or ".base_module.gate." in dotted
            or (
                (name.endswith(".gate.weight") or name.endswith(".gate.bias"))
                and "shared_expert_gate" not in name
                and "adapter" not in name
            )
        )
        if is_router:
            if param.requires_grad:
                param.requires_grad = False
            frozen.append(name)

    configure_moe_aux_loss(model, aux_loss_coef=aux_loss_coef)
    return frozen


def _bootstrap_arch_mods_import(archive_path: str | None = None) -> Path | None:
    """Prepend ``OBF_RE_RL_PYTHONPATH`` and safely extract ``--arch-mods-archive`` onto ``sys.path``."""
    extra_py = os.environ.get("OBF_RE_RL_PYTHONPATH", "").strip()
    if extra_py:
        for entry in reversed(extra_py.split(os.pathsep)):
            clean = entry.strip()
            if clean and clean not in sys.path:
                sys.path.insert(0, clean)

    raw_archive = str(
        archive_path
        if archive_path is not None
        else os.environ.get("OBF_RE_RL_ARCH_MODS_ARCHIVE", "")
    ).strip()
    if not raw_archive:
        return None

    arch_file = Path(raw_archive)
    if not arch_file.is_file():
        raise RuntimeError(
            f"Configured arch_mods archive does not exist: {arch_file}. "
            "Failing closed instead of silently skipping architecture modifications."
        )
    extract_dir = Path(tempfile.mkdtemp(prefix="obf_re_rl_arch_mods_"))
    try:
        with tarfile.open(arch_file, "r:gz") as tar:
            tar.extractall(path=extract_dir, filter="data")
    except (tarfile.TarError, OSError, ValueError) as exc:
        shutil.rmtree(extract_dir, ignore_errors=True)
        raise RuntimeError(f"Failed to extract arch_mods archive {arch_file}: {exc}") from exc

    expected_pkg = extract_dir / "obf_re_rl" / "cloud" / "arch_mods" / "__init__.py"
    if not expected_pkg.is_file():
        shutil.rmtree(extract_dir, ignore_errors=True)
        raise RuntimeError(
            f"Invalid arch_mods archive {arch_file}: missing obf_re_rl/cloud/arch_mods/__init__.py."
        )

    extract_str = str(extract_dir)
    if extract_str not in sys.path:
        sys.path.insert(0, extract_str)
    return extract_dir


def _has_arch_mod_markers(model: Any) -> bool:
    """Return True if ``model`` (or unwrapped base) carries any active ``ARCH_MOD`` markers."""
    roots = [model]
    if hasattr(model, "get_base_model") and callable(model.get_base_model):
        with contextlib.suppress(Exception):
            base = model.get_base_model()
            if base is not None and base is not model:
                roots.append(base)
    elif hasattr(model, "base_model") and hasattr(model.base_model, "model"):
        base = model.base_model.model
        if base is not None and base is not model:
            roots.append(base)

    seen: set[int] = set()
    for root in roots:
        if not hasattr(root, "modules"):
            continue
        for mod in root.modules():
            mid = id(mod)
            if mid in seen:
                continue
            seen.add(mid)
            base_layer = getattr(mod, "base_layer", None)
            if any(
                hasattr(mod, attr) and bool(getattr(mod, attr, False))
                for attr in _ARCH_MOD_MODEL_MARKER_ATTRS
            ):
                return True
            if base_layer is not None and any(
                hasattr(base_layer, attr) and bool(getattr(base_layer, attr, False))
                for attr in _ARCH_MOD_MODEL_MARKER_ATTRS
            ):
                return True
    return False


@contextlib.contextmanager
def _disable_adapters_and_arch_mods(model: Any) -> Iterator[None]:
    """Compose ``model.disable_adapter()`` and ``disable_arch_mods(model)`` for drift-free ``ref_lp``."""
    with contextlib.ExitStack() as stack:
        if hasattr(model, "disable_adapter") and callable(model.disable_adapter):
            stack.enter_context(model.disable_adapter())
        if _has_arch_mod_markers(model):
            try:
                from obf_re_rl.cloud.arch_mods.state import disable_arch_mods
            except ImportError as exc:
                raise RuntimeError(
                    "Model carries active ARCH_MOD markers but obf_re_rl.cloud.arch_mods.state "
                    "is not importable; refusing drifted ref_lp calculation."
                ) from exc
            stack.enter_context(disable_arch_mods(model))
        yield


def _apply_arch_mods_if_configured(
    model: Any,
    tokenizer: Any | None,
    arch_mods: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Apply configured ``ARCH_MOD_REGISTRY`` plugins fail-closed before PEFT/optimizer creation."""
    if not arch_mods:
        return []
    enabled_mods = [m for m in arch_mods if m.get("enabled", True)]
    if not enabled_mods:
        return [
            {
                "name": str(m.get("name", "")),
                "applied": False,
                "added_params": 0,
                "trainable_params": 0,
                "identity_verified": False,
                "details": {"skipped": True, "reason": "disabled"},
            }
            for m in arch_mods
        ]
    try:
        from obf_re_rl.cloud.arch_mods import apply_arch_mods
    except ImportError as exc:
        names = [str(m.get("name", "")) for m in enabled_mods]
        raise RuntimeError(
            f"Enabled arch_mods {names} require importable 'obf_re_rl.cloud.arch_mods', "
            "but import failed. Pass --arch-mods-archive (OBF_RE_RL_ARCH_MODS_ARCHIVE) "
            "or install obf_re_rl. Refusing silent standalone no-op."
        ) from exc

    reports = apply_arch_mods(model, tokenizer, arch_mods)
    return [r.model_dump(mode="json") for r in reports]


def _apply_standalone_arch_mods(
    model: Any,
    tokenizer: Any | None,
    arch_mods: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Fail-closed stub replacing legacy silent-noop standalone arch_mods fallback."""
    del model, tokenizer
    enabled = [str(s.get("name", "")) for s in arch_mods if s.get("enabled", True)]
    if enabled:
        raise RuntimeError(
            f"Standalone arch_mods fallback is disabled (fail-closed) for enabled mods {enabled}. "
            "Bundle obf_re_rl.cloud.arch_mods via --arch-mods-archive / OBF_RE_RL_ARCH_MODS_ARCHIVE."
        )
    return [
        {
            "name": str(s.get("name", "")),
            "applied": False,
            "added_params": 0,
            "trainable_params": 0,
            "identity_verified": False,
            "details": {"skipped": True, "reason": "disabled"},
        }
        for s in arch_mods
    ]


def _save_arch_mod_artifacts(
    out_dir: Path,
    arch_mods: list[dict[str, Any]],
    arch_mod_reports: list[dict[str, Any]],
    model: Any | None = None,
    tokenizer: Any | None = None,
) -> Path | None:
    """Persist ``arch_mods_manifest.json`` and (when ``model`` is live) strict ``arch_mods_weights.pt``."""
    if not arch_mods and not arch_mod_reports:
        return None
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "arch_mods_manifest.json"

    if model is not None:
        # Strict fail-closed persistence: NEVER swallow save errors with except Exception: pass!
        from obf_re_rl.cloud.arch_mods.state import save_arch_mod_state

        save_arch_mod_state(
            model,
            tokenizer,
            out_dir,
            arch_mod_reports,
            specs=arch_mods,
        )
        return manifest_path

    # Dry-run path (model is None): manifest-only write.
    try:
        from obf_re_rl.cloud.arch_mods import save_arch_mod_manifest

        save_arch_mod_manifest(out_dir, arch_mods, arch_mod_reports)
    except ImportError:
        manifest_path.write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "specs": arch_mods,
                    "reports": arch_mod_reports,
                    "metadata": {},
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
    return manifest_path


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Decoupled GPU LoRA GRPO/GSPO update worker consuming locally-scored rollouts."
    )
    parser.add_argument(
        "--batch",
        default=os.environ.get("OBF_RE_RL_BATCH_PATH", ""),
        help="Path to RolloutBatch JSON file.",
    )
    parser.add_argument(
        "--output-result",
        default=os.environ.get("OBF_RE_RL_RESULT_PATH", ""),
        help="Path to write TrainStepResult JSON file.",
    )
    parser.add_argument(
        "--output-dir",
        default=os.environ.get("OBF_RE_RL_OUTPUT_DIR", ""),
        help="Directory to write LoRA checkpoint (overrides batch.output_checkpoint_dir).",
    )
    parser.add_argument(
        "--archive-output",
        default=os.environ.get("OBF_RE_RL_ARCHIVE_PATH", ""),
        help="Optional .tar.gz path bundling the saved LoRA checkpoint for download.",
    )
    parser.add_argument(
        "--adapter-archive",
        default=os.environ.get("OBF_RE_RL_ADAPTER_ARCHIVE", ""),
        help="Optional .tar.gz path of previous LoRA checkpoint to extract & resume from.",
    )
    parser.add_argument(
        "--hof-dir",
        default=os.environ.get("OBF_RE_RL_HOF_DIR", ""),
        help="Optional Hall-of-Fame snapshot root directory.",
    )
    parser.add_argument(
        "--trainer-engine",
        choices=["auto", "unsloth", "peft"],
        default=os.environ.get("OBF_RE_RL_TRAINER_ENGINE", "auto"),
        help="Training library backend.",
    )
    parser.add_argument(
        "--algorithm",
        choices=["", "grpo", "gspo", "dapo", "dr_grpo", "sapo", "seq_cispo", "sft", "dpo"],
        default=os.environ.get("OBF_RE_RL_ALGORITHM", ""),
        help="Override RL algorithm from RolloutBatch.",
    )
    parser.add_argument(
        "--importance-sampling-level",
        choices=["", "token", "sequence"],
        default=os.environ.get("OBF_RE_RL_IS_LEVEL", ""),
        help="Importance sampling granularity (token for GRPO, sequence for GSPO/Seq-CISPO).",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=int(os.environ.get("OBF_RE_RL_GRPO_EPOCHS", "1")),
        help="Policy update epochs per RolloutBatch.",
    )
    parser.add_argument(
        "--grad-accum-steps",
        type=int,
        default=int(os.environ.get("OBF_RE_RL_GRAD_ACCUM", "4")),
        help="Gradient accumulation steps (counted strictly in whole episodes).",
    )
    parser.add_argument(
        "--max-grad-norm",
        type=float,
        default=float(os.environ.get("OBF_RE_RL_MAX_GRAD_NORM", "1.0")),
        help="Gradient norm clipping threshold.",
    )
    parser.add_argument(
        "--clip-eps",
        type=float,
        default=None,
        help="Symmetric fallback clip epsilon (overridden by --clip-eps-low/--clip-eps-high).",
    )
    parser.add_argument(
        "--clip-eps-low",
        type=float,
        default=None,
        help="Lower IS ratio clip bound (GSPO/Seq-CISPO default: 3e-4; GRPO default: 0.2).",
    )
    parser.add_argument(
        "--clip-eps-high",
        type=float,
        default=None,
        help="Upper IS ratio clip bound (GSPO/Seq-CISPO default: 4e-4; GRPO default: 0.2).",
    )
    parser.add_argument(
        "--freeze-routers",
        action="store_true",
        default=_env_bool("OBF_RE_RL_FREEZE_ROUTERS", False),
        help="Freeze MoE router gate weights during RL updates.",
    )
    parser.add_argument(
        "--aux-loss-coef",
        type=float,
        default=None,
        help="MoE auxiliary load-balancing loss coefficient (recommended 0.0 for RL).",
    )
    parser.add_argument(
        "--filter-zero-variance-groups",
        action="store_true",
        default=_env_bool("OBF_RE_RL_FILTER_ZERO_VAR", False),
        help="DAPO dynamic sampling: drop zero-variance prompt groups.",
    )
    parser.add_argument(
        "--length-norm-mode",
        choices=["", "token", "dr_grpo", "sequence"],
        default=os.environ.get("OBF_RE_RL_LENGTH_NORM_MODE", ""),
        help="Loss length normalization mode (token, dr_grpo, or sequence).",
    )
    parser.add_argument(
        "--chunk-size-tokens",
        type=int,
        default=None,
        help="Token chunk size for memory-safe lm_head log-prob projection (default 512).",
    )
    parser.add_argument(
        "--arch-mods-archive",
        default=os.environ.get("OBF_RE_RL_ARCH_MODS_ARCHIVE", ""),
        help="Optional cloud-safe arch_mods .tar.gz bundle extracted onto sys.path.",
    )
    parser.add_argument(
        "--merged-export-dir",
        default=os.environ.get("OBF_RE_RL_MERGED_EXPORT_DIR", ""),
        help="Optional directory to write Fair-Cast merged vLLM export after step.",
    )
    parser.add_argument(
        "--fair-cast",
        action="store_true",
        default=_env_bool("OBF_RE_RL_FAIR_CAST", False),
        help="Enable unbiased Fair Cast BF16 served-copy forward and export.",
    )
    parser.add_argument(
        "--tis-clip-max",
        type=float,
        default=None,
        help="Truncated Importance Sampling cap C for off-policy rollouts (default 2.0).",
    )
    parser.add_argument(
        "--segment-weighting",
        choices=["", "token_proportional", "uniform"],
        default=os.environ.get("OBF_RE_RL_SEGMENT_WEIGHTING", ""),
        help="Per-segment weighting for compacted trajectory_segments.",
    )
    parser.add_argument(
        "--fp32-lm-head",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Execute plain nn.Linear lm_head chunk projection in true FP32 (default True).",
    )
    parser.add_argument(
        "--use-rslora",
        action="store_true",
        default=_env_bool("OBF_RE_RL_USE_RSLORA", False),
        help="Enable rank-stabilized LoRA (use_rslora=True).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        default=_env_bool("OBF_RE_RL_DRY_RUN", False),
        help="Compute group advantages, GSPO/DAPO metadata, and mock checkpoint without CUDA.",
    )
    return parser.parse_args(argv)


def _extract_archive_if_present(archive_path: str, extract_dir: Path) -> str | None:
    if not archive_path or not Path(archive_path).is_file():
        return None
    extract_dir.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive_path, "r:gz") as tar:
        tar.extractall(path=extract_dir, filter="data")
    return str(extract_dir)


def _package_directory(src_dir: Path, archive_path: Path) -> None:
    archive_path.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive_path, "w:gz") as tar:
        for item in sorted(src_dir.rglob("*")):
            tar.add(item, arcname=item.relative_to(src_dir))


def _format_messages(tokenizer: Any, messages: list[dict[str, str]]) -> str:
    if hasattr(tokenizer, "apply_chat_template") and getattr(tokenizer, "chat_template", None):
        try:
            return str(
                tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                )
            )
        except TypeError:
            pass
    parts = [f"{m.get('role', 'user').upper()}:\n{m.get('content', '')}" for m in messages]
    parts.append("ASSISTANT:\n")
    return "\n\n".join(parts)


def _tokenize_with_inline_tool_mask(
    tokenizer: Any,
    text: str,
    *,
    is_assistant: bool,
    mask_tool_tokens: bool,
) -> tuple[list[int], list[int]]:
    """Tokenize ``text`` masking ``<tool_response>`` and ``<compacted_working_memory>`` to 0."""
    if not text:
        return [], []
    if not is_assistant:
        ids = list(tokenizer(text, add_special_tokens=False)["input_ids"])
        return ids, [0] * len(ids)

    lower = text.lower()
    has_masked_tag = "<tool_response" in lower or "<compacted_working_memory" in lower
    if not mask_tool_tokens or not has_masked_tag:
        ids = list(tokenizer(text, add_special_tokens=False)["input_ids"])
        return ids, [1] * len(ids)

    ids_out: list[int] = []
    mask_out: list[int] = []
    cursor = 0
    for match in _MASKED_INLINE_SPAN_RE.finditer(text):
        prefix = text[cursor : match.start()]
        if prefix:
            p_ids = list(tokenizer(prefix, add_special_tokens=False)["input_ids"])
            ids_out.extend(p_ids)
            mask_out.extend([1] * len(p_ids))
        masked_chunk = match.group(0)
        t_ids = list(tokenizer(masked_chunk, add_special_tokens=False)["input_ids"])
        ids_out.extend(t_ids)
        mask_out.extend([0] * len(t_ids))
        cursor = match.end()
    tail = text[cursor:]
    if tail:
        tail_ids = list(tokenizer(tail, add_special_tokens=False)["input_ids"])
        ids_out.extend(tail_ids)
        mask_out.extend([1] * len(tail_ids))
    return ids_out, mask_out


def build_multiturn_tokens_mask_and_spans(
    tokenizer: Any,
    sample: Mapping[str, Any],
    *,
    max_seq_len: int = 8192,
    mask_tool_tokens: bool = True,
) -> tuple[list[int], list[int], list[dict[str, Any]]]:
    """Build ``(input_ids, action_mask, turn_token_spans)`` aligned with rollout formatting.

    When ``tokenizer.apply_chat_template`` and ``tokenizer.chat_template`` are present,
    formats multi-turn sequences incrementally via ``apply_chat_template`` mapping
    ``role in {"tool", "tool_response"} -> "user"`` (verbatim match to vLLM rollouts),
    preserving ``role="assistant"`` tags on carried-over ``is_assistant=False`` prefix
    turns with mask ``0``, including ``<|im_end|>`` in active assistant masks, and
    zeroing inline ``<tool_response>`` / ``<compacted_working_memory>`` spans via
    cumulative-prefix tokenization (zero BPE boundary drift).
    """
    turns = list(sample.get("turns") or [])
    full_ids: list[int] = []
    mask: list[int] = []
    turn_token_spans: list[dict[str, Any]] = []

    has_chat_template = hasattr(tokenizer, "apply_chat_template") and bool(
        getattr(tokenizer, "chat_template", None)
    )

    if turns:
        if has_chat_template:
            chat_msgs: list[dict[str, str]] = []
            prev_ids: list[int] = []
            for idx, turn in enumerate(turns):
                raw_role = str(turn.get("role", "user")).lower()
                mapped_role = "user" if raw_role in {"tool", "tool_response"} else raw_role
                content = str(turn.get("content", ""))
                is_asst = bool(turn.get("is_assistant", raw_role == "assistant"))
                turn_index = int(turn.get("turn_index", idx))

                if is_asst:
                    try:
                        gen_prefix_str = str(
                            tokenizer.apply_chat_template(
                                chat_msgs,
                                tokenize=False,
                                add_generation_prompt=True,
                            )
                        )
                    except Exception:
                        gen_prefix_str = (
                            str(
                                tokenizer.apply_chat_template(
                                    chat_msgs,
                                    tokenize=False,
                                    add_generation_prompt=False,
                                )
                            )
                            if chat_msgs
                            else ""
                        )
                    gen_prefix_ids = (
                        list(tokenizer(gen_prefix_str, add_special_tokens=False)["input_ids"])
                        if gen_prefix_str
                        else []
                    )
                    if len(gen_prefix_ids) > len(mask):
                        mask.extend([0] * (len(gen_prefix_ids) - len(mask)))
                    elif len(gen_prefix_ids) < len(mask):
                        mask = mask[: len(gen_prefix_ids)]

                    chat_msgs.append({"role": mapped_role, "content": content})
                    after_str = str(
                        tokenizer.apply_chat_template(
                            chat_msgs,
                            tokenize=False,
                            add_generation_prompt=False,
                        )
                    )
                    after_ids = list(tokenizer(after_str, add_special_tokens=False)["input_ids"])
                    turn_start = min(len(gen_prefix_ids), len(after_ids))
                    turn_end = len(after_ids)
                    if turn_end > len(mask):
                        mask.extend([1] * (turn_end - len(mask)))
                    elif turn_end < len(mask):
                        mask = mask[:turn_end]

                    lower_content = content.lower()
                    if mask_tool_tokens and (
                        "<tool_response" in lower_content
                        or "<compacted_working_memory" in lower_content
                    ):
                        if gen_prefix_str and after_str.startswith(gen_prefix_str):
                            delta_str = after_str[len(gen_prefix_str) :]
                            prefix_base = gen_prefix_str
                        else:
                            delta_str = content
                            prefix_base = gen_prefix_str
                        for match in _MASKED_INLINE_SPAN_RE.finditer(delta_str):
                            s_tok = len(
                                tokenizer(
                                    prefix_base + delta_str[: match.start()],
                                    add_special_tokens=False,
                                )["input_ids"]
                            )
                            e_tok = len(
                                tokenizer(
                                    prefix_base + delta_str[: match.end()],
                                    add_special_tokens=False,
                                )["input_ids"]
                            )
                            lo = max(turn_start, s_tok)
                            hi = min(turn_end, e_tok)
                            for pos in range(lo, hi):
                                mask[pos] = 0
                    prev_ids = after_ids
                else:
                    chat_msgs.append({"role": mapped_role, "content": content})
                    after_str = str(
                        tokenizer.apply_chat_template(
                            chat_msgs,
                            tokenize=False,
                            add_generation_prompt=False,
                        )
                    )
                    after_ids = list(tokenizer(after_str, add_special_tokens=False)["input_ids"])
                    turn_start = min(len(prev_ids), len(after_ids))
                    turn_end = len(after_ids)
                    if turn_end > len(mask):
                        mask.extend([0] * (turn_end - len(mask)))
                    elif turn_end < len(mask):
                        mask = mask[:turn_end]
                    prev_ids = after_ids

                turn_token_spans.append(
                    {
                        "turn_idx_in_seg": idx,
                        "turn_index": turn_index,
                        "role": raw_role,
                        "is_assistant": is_asst,
                        "start": turn_start,
                        "end": turn_end,
                    }
                )
            full_ids = prev_ids
        else:
            for idx, turn in enumerate(turns):
                role = str(turn.get("role", "user")).lower()
                content = str(turn.get("content", ""))
                is_asst = bool(turn.get("is_assistant", role == "assistant"))
                turn_index = int(turn.get("turn_index", idx))
                header = f"\n{role.upper()}:\n"
                h_ids = list(tokenizer(header, add_special_tokens=False)["input_ids"])
                full_ids.extend(h_ids)
                mask.extend([0] * len(h_ids))
                turn_start = len(full_ids)
                c_ids, c_mask = _tokenize_with_inline_tool_mask(
                    tokenizer,
                    content,
                    is_assistant=is_asst,
                    mask_tool_tokens=mask_tool_tokens,
                )
                full_ids.extend(c_ids)
                mask.extend(c_mask)
                turn_end = len(full_ids)
                turn_token_spans.append(
                    {
                        "turn_idx_in_seg": idx,
                        "turn_index": turn_index,
                        "role": role,
                        "is_assistant": is_asst,
                        "start": turn_start,
                        "end": turn_end,
                    }
                )
    else:
        prompt_str = _format_messages(tokenizer, list(sample.get("messages") or []))
        completion_str = str(sample.get("completion", ""))
        prompt_ids = list(tokenizer(prompt_str, add_special_tokens=False)["input_ids"])
        comp_ids, comp_mask = _tokenize_with_inline_tool_mask(
            tokenizer,
            completion_str,
            is_assistant=True,
            mask_tool_tokens=mask_tool_tokens,
        )
        full_ids = prompt_ids + comp_ids
        mask = [0] * len(prompt_ids) + comp_mask
        turn_token_spans.append(
            {
                "turn_idx_in_seg": 0,
                "turn_index": 0,
                "role": "assistant",
                "is_assistant": True,
                "start": len(prompt_ids),
                "end": len(full_ids),
            }
        )

    meta = sample.get("metadata") or {}
    # Guard against accidental word-count coincidence on multi-turn trajectories.
    explicit_mask = sample.get("assistant_token_mask")
    allow_explicit_mask = (not turns) or bool(meta.get("token_mask_is_bpe"))
    if allow_explicit_mask and isinstance(explicit_mask, list) and len(explicit_mask) == len(full_ids):
        mask = [1 if int(v) != 0 else 0 for v in explicit_mask]
    else:
        spans = sample.get("action_token_spans") or []
        allow_spans = (not turns) or bool(meta.get("token_spans_are_bpe"))
        if allow_spans and spans and full_ids:
            span_mask = [0] * len(full_ids)
            for span in spans:
                if isinstance(span, (list, tuple)) and len(span) == 2:
                    s_idx = max(0, int(span[0]))
                    e_idx = min(len(full_ids), int(span[1]))
                    for pos in range(s_idx, e_idx):
                        span_mask[pos] = 1
            mask = span_mask

    # Preserve completion/recent assistant tokens when truncating to max_seq_len.
    if len(full_ids) > max_seq_len:
        drop = len(full_ids) - max_seq_len
        full_ids = full_ids[drop:]
        mask = mask[drop:]
        shifted_spans: list[dict[str, Any]] = []
        for sp in turn_token_spans:
            new_s = max(0, min(max_seq_len, int(sp["start"]) - drop))
            new_e = max(new_s, min(max_seq_len, int(sp["end"]) - drop))
            updated = dict(sp)
            updated["start"] = new_s
            updated["end"] = new_e
            shifted_spans.append(updated)
        turn_token_spans = shifted_spans

    return full_ids, mask, turn_token_spans


def build_multiturn_tokens_and_mask(
    tokenizer: Any,
    sample: dict[str, Any],
    *,
    max_seq_len: int = 8192,
    mask_tool_tokens: bool = True,
) -> tuple[list[int], list[int]]:
    """Build ``(input_ids, action_mask)`` masking prompts, tool responses, and compacted memory to 0."""
    full_ids, mask, _spans = build_multiturn_tokens_mask_and_spans(
        tokenizer,
        sample,
        max_seq_len=max_seq_len,
        mask_tool_tokens=mask_tool_tokens,
    )
    return full_ids, mask


def expand_trajectory_segments(
    tokenizer: Any,
    sample: Mapping[str, Any],
    *,
    max_seq_len: int = 8192,
    mask_tool_tokens: bool = True,
    segment_weighting: str = "token_proportional",
) -> list[dict[str, Any]]:
    """Expand compacted ``metadata.trajectory_segments`` into weighted traceable training segments.

    Weights active segments so ``sum_k w_k == 1.0``:
        - ``"token_proportional"`` (default): ``w_k = N_k / N_ep``
        - ``"uniform"``: ``w_k = 1.0 / K_active``
    """
    meta = sample.get("metadata") or {}
    raw_segments = meta.get("trajectory_segments")
    weighting = str(sample.get("segment_weighting") or segment_weighting or "token_proportional").lower()
    if weighting not in {"token_proportional", "uniform"}:
        raise ValueError(
            f"Unsupported segment_weighting={weighting!r}; expected 'token_proportional' or 'uniform'."
        )

    if isinstance(raw_segments, list) and raw_segments:
        raw_built: list[dict[str, Any]] = []
        for seg_idx, seg_entry in enumerate(raw_segments):
            if isinstance(seg_entry, Mapping) and "turns" in seg_entry:
                seg_turns = list(seg_entry.get("turns") or [])
                seg_meta = dict(seg_entry.get("metadata") or {})
            elif isinstance(seg_entry, list):
                seg_turns = list(seg_entry)
                seg_meta = {}
            else:
                continue
            ids, mask, spans = build_multiturn_tokens_mask_and_spans(
                tokenizer,
                {"turns": seg_turns, "metadata": seg_meta},
                max_seq_len=max_seq_len,
                mask_tool_tokens=mask_tool_tokens,
            )
            active_tokens = sum(1 for v in mask[1:] if int(v) != 0) if len(ids) > 1 else 0
            if len(ids) <= 1 or active_tokens == 0:
                continue
            prefix_tokens = next((i for i, v in enumerate(mask) if int(v) != 0), len(mask))
            raw_built.append(
                {
                    "segment_index": seg_idx,
                    "input_ids": ids,
                    "action_mask": mask,
                    "active_tokens": active_tokens,
                    "prefix_tokens": prefix_tokens,
                    "turn_token_spans": spans,
                    "segment_metadata": seg_meta,
                }
            )
        if not raw_built:
            return []
        episode_active_tokens = sum(int(item["active_tokens"]) for item in raw_built)
        n_active_segs = len(raw_built)
        for item in raw_built:
            item["episode_active_tokens"] = episode_active_tokens
            if weighting == "uniform":
                item["segment_weight"] = 1.0 / float(n_active_segs)
            else:
                item["segment_weight"] = float(item["active_tokens"]) / float(
                    max(episode_active_tokens, 1)
                )
        return raw_built

    ids, mask, spans = build_multiturn_tokens_mask_and_spans(
        tokenizer,
        sample,
        max_seq_len=max_seq_len,
        mask_tool_tokens=mask_tool_tokens,
    )
    active_tokens = sum(1 for v in mask[1:] if int(v) != 0) if len(ids) > 1 else 0
    if len(ids) <= 1 or active_tokens == 0:
        return []
    prefix_tokens = next((i for i, v in enumerate(mask) if int(v) != 0), len(mask))
    return [
        {
            "segment_index": 0,
            "input_ids": ids,
            "action_mask": mask,
            "active_tokens": active_tokens,
            "prefix_tokens": prefix_tokens,
            "episode_active_tokens": active_tokens,
            "segment_weight": 1.0,
            "turn_token_spans": spans,
            "segment_metadata": {},
        }
    ]


# ---------------------------------------------------------------------------
# Memory-Safe Chunked Masked `lm_head` Log-Probs (Eliminates 32 GiB OOM Bomb!)
# ---------------------------------------------------------------------------


def _extract_backbone_and_lm_head(model: Any) -> tuple[Any | None, Any | None, float | None]:
    """Locate separable ``(backbone, lm_head, final_logit_softcapping)`` if available."""
    import torch.nn as nn  # type: ignore[import-not-found]

    root = model
    if hasattr(model, "get_base_model") and callable(model.get_base_model):
        try:
            base = model.get_base_model()
            if base is not None:
                root = base
        except Exception:
            pass
    elif hasattr(model, "base_model") and hasattr(model.base_model, "model"):
        root = model.base_model.model

    lm_head: Any = None
    for attr in ("lm_head", "embed_out", "output", "head"):
        cand = getattr(root, attr, None)
        if isinstance(cand, nn.Module):
            lm_head = cand
            break
    if lm_head is None and hasattr(root, "get_output_embeddings"):
        cand = root.get_output_embeddings()
        if isinstance(cand, nn.Module):
            lm_head = cand

    backbone: Any = None
    for path in ("model.language_model", "language_model.model", "model", "transformer", "backbone"):
        cur: Any = root
        ok = True
        for part in path.split("."):
            if not hasattr(cur, part):
                ok = False
                break
            cur = getattr(cur, part)
        if ok and isinstance(cur, nn.Module) and type(cur).forward is not nn.Module.forward:
            backbone = cur
            break

    softcap: float | None = None
    cfg = getattr(root, "config", None)
    text_cfg = getattr(cfg, "text_config", None) if cfg is not None else None
    for c in (text_cfg, cfg):
        if c is not None:
            sc = getattr(c, "final_logit_softcapping", None)
            if isinstance(sc, (int, float)) and float(sc) > 0:
                softcap = float(sc)
                break

    return backbone, lm_head, softcap


def _project_lm_head_chunk(
    lm_head: Any,
    h_chunk: Any,
    *,
    fp32_lm_head: bool = True,
) -> Any:
    """Project one hidden chunk through ``lm_head`` in true FP32 while firing forward hooks."""
    import torch.nn as nn  # type: ignore[import-not-found]
    import torch.nn.functional as F  # type: ignore[import-not-found]

    if (
        fp32_lm_head
        and type(lm_head) is nn.Linear
        and not getattr(lm_head, "_forward_pre_hooks", None)
        and not getattr(lm_head, "_forward_hooks_with_kwargs", None)
    ):
        h_f32 = h_chunk.float()
        w_f32 = lm_head.weight.float()
        b_f32 = lm_head.bias.float() if lm_head.bias is not None else None
        logits = F.linear(h_f32, w_f32, b_f32)
        fwd_hooks = getattr(lm_head, "_forward_hooks", None)
        if fwd_hooks:
            for hook in list(fwd_hooks.values()):
                hook_out = hook(lm_head, (h_f32,), logits)
                if hook_out is not None:
                    logits = hook_out
        return logits.float()
    return lm_head(h_chunk).float()


def _forward_backbone_hidden(backbone: Any, input_ids: Any) -> Any | None:
    """Run ``backbone`` and extract 3-D ``(B, T, H)`` hidden states if available."""
    import torch  # type: ignore[import-not-found]

    bsz, seq_len = input_ids.shape
    try:
        bb_out = backbone(input_ids=input_ids, use_cache=False)
    except TypeError:
        try:
            bb_out = backbone(input_ids=input_ids)
        except TypeError:
            bb_out = backbone(input_ids)

    if isinstance(bb_out, torch.Tensor):
        hidden = bb_out
    elif hasattr(bb_out, "last_hidden_state") and bb_out.last_hidden_state is not None:
        hidden = bb_out.last_hidden_state
    elif isinstance(bb_out, (tuple, list)) and bb_out:
        hidden = bb_out[0]
    else:
        return None
    if hidden.ndim == 3 and hidden.shape[:2] == (bsz, seq_len):
        return hidden
    return None


def chunked_masked_token_logprobs(
    model: Any,
    input_ids: Any,
    action_mask: Any,
    *,
    chunk_size: int = 512,
    fp32_lm_head: bool = True,
    return_last_hidden: bool = False,
) -> Any:
    """Compute per-token log-probs strictly on ``action_mask == 1`` tokens in ``chunk_size`` chunks.

    Avoids materializing full-sequence ``(B, T-1, V)`` FP32 logits (which spikes to
    32 GiB at 16K context on 248K-262K vocab models like Qwen3.5 / Gemma 4).

    When ``return_last_hidden=False`` (default), returns ``FloatTensor(B, T - 1)``.
    When ``return_last_hidden=True``, returns ``(logprobs, last_active_hidden)`` where
    ``last_active_hidden`` has shape ``(B, H)`` (or ``None`` on ``_NoBackboneLM`` fallback)
    so ``ARCH-5`` ``AuxVerifierValueHead`` reuses backbone hidden states with zero extra pass.
    """
    import torch  # type: ignore[import-not-found]

    if input_ids.ndim != 2:
        raise ValueError(f"Expected 2D input_ids (B, T), got shape {tuple(input_ids.shape)}.")
    if action_mask.shape != input_ids.shape:
        raise ValueError(
            f"action_mask shape {tuple(action_mask.shape)} must match input_ids shape "
            f"{tuple(input_ids.shape)}."
        )

    bsz, seq_len = input_ids.shape
    if seq_len <= 1:
        empty = torch.zeros((bsz, 0), dtype=torch.float32, device=input_ids.device)
        return (empty, None) if return_last_hidden else empty

    shift_labels = input_ids[:, 1:].reshape(-1)
    shift_mask_2d = action_mask[:, 1:].bool()
    shift_mask = shift_mask_2d.reshape(-1)
    active_idx = shift_mask.nonzero(as_tuple=False).squeeze(-1)
    n_total = bsz * (seq_len - 1)

    if active_idx.numel() == 0:
        zeros_out = torch.zeros((bsz, seq_len - 1), dtype=torch.float32, device=input_ids.device)
        return (zeros_out, None) if return_last_hidden else zeros_out

    step = max(1, int(chunk_size))
    backbone, lm_head, softcap = _extract_backbone_and_lm_head(model)

    active_logprobs_chunks: list[Any] = []
    last_active_hidden: Any | None = None
    used_hidden_path = False

    if backbone is not None and lm_head is not None:
        try:
            hidden = _forward_backbone_hidden(backbone, input_ids)
            if hidden is not None:
                shift_hidden_3d = hidden[:, :-1, :]
                shift_hidden = shift_hidden_3d.reshape(n_total, hidden.shape[-1])
                active_hidden = shift_hidden.index_select(0, active_idx)
                active_labels = shift_labels.index_select(0, active_idx)

                if return_last_hidden:
                    row_last_list: list[Any] = []
                    for b in range(bsz):
                        nz = shift_mask_2d[b].nonzero(as_tuple=False).squeeze(-1)
                        if nz.numel() > 0:
                            last_pos = int(nz[-1].item())
                            row_last_list.append(shift_hidden_3d[b, last_pos])
                        else:
                            row_last_list.append(shift_hidden_3d[b, -1])
                    last_active_hidden = torch.stack(row_last_list, dim=0)

                for start in range(0, active_hidden.shape[0], step):
                    end = min(start + step, active_hidden.shape[0])
                    h_chunk = active_hidden[start:end]
                    y_chunk = active_labels[start:end]
                    logits_chunk = _project_lm_head_chunk(
                        lm_head,
                        h_chunk,
                        fp32_lm_head=fp32_lm_head,
                    )
                    if softcap is not None:
                        logits_chunk = softcap * torch.tanh(logits_chunk / softcap)
                    target_logits = logits_chunk.gather(-1, y_chunk.unsqueeze(-1)).squeeze(-1)
                    lse = torch.logsumexp(logits_chunk, dim=-1)
                    active_logprobs_chunks.append(target_logits - lse)
                used_hidden_path = True
        except Exception:
            active_logprobs_chunks = []
            last_active_hidden = None
            used_hidden_path = False

    if not used_hidden_path:
        try:
            outputs = model(input_ids=input_ids)
        except TypeError:
            outputs = model(input_ids)
        raw_logits = outputs.logits if hasattr(outputs, "logits") else outputs
        if isinstance(raw_logits, (tuple, list)):
            raw_logits = raw_logits[0]
        shift_logits_flat = raw_logits[:, :-1, :].reshape(n_total, raw_logits.shape[-1])
        active_labels = shift_labels.index_select(0, active_idx)
        for start in range(0, active_idx.shape[0], step):
            end = min(start + step, active_idx.shape[0])
            idx_chunk = active_idx[start:end]
            y_chunk = active_labels[start:end]
            logits_chunk = shift_logits_flat.index_select(0, idx_chunk).float()
            target_logits = logits_chunk.gather(-1, y_chunk.unsqueeze(-1)).squeeze(-1)
            lse = torch.logsumexp(logits_chunk, dim=-1)
            active_logprobs_chunks.append(target_logits - lse)

    active_lp = torch.cat(active_logprobs_chunks, dim=0)
    flat_out = torch.zeros(n_total, dtype=active_lp.dtype, device=active_lp.device)
    flat_out = flat_out.index_copy(0, active_idx, active_lp)
    out_lp = flat_out.view(bsz, seq_len - 1)
    if return_last_hidden:
        return out_lp, last_active_hidden
    return out_lp


def _completion_token_logprobs(
    model: Any,
    input_ids: Any,
    prompt_len: int,
    *,
    action_mask: Any | None = None,
    chunk_size: int = 512,
    fp32_lm_head: bool = True,
) -> Any:
    """Backward-compatible wrapper computing masked chunked log-probs over completion span."""
    import torch  # type: ignore[import-not-found]

    if action_mask is None:
        mask = torch.zeros_like(input_ids, dtype=torch.long)
        mask[:, max(prompt_len, 1) :] = 1
        all_lp = chunked_masked_token_logprobs(
            model,
            input_ids,
            mask,
            chunk_size=chunk_size,
            fp32_lm_head=fp32_lm_head,
        )
        start_idx = max(prompt_len - 1, 0)
        return all_lp[:, start_idx:]
    return chunked_masked_token_logprobs(
        model,
        input_ids,
        action_mask,
        chunk_size=chunk_size,
        fp32_lm_head=fp32_lm_head,
    )


# ---------------------------------------------------------------------------
# GSPO / GRPO / DAPO / Dr.GRPO / SAPO / Seq-CISPO + TIS + VAPO Policy Loss
# ---------------------------------------------------------------------------


def compute_rl_policy_loss(
    new_lp: Any,
    old_lp: Any,
    ref_lp: Any,
    action_mask: Any,
    advantage: float | Any,
    *,
    algorithm: str = "grpo",
    importance_sampling_level: str = "token",
    eps_low: float | None = None,
    eps_high: float | None = None,
    kl_coef: float = 0.04,
    length_norm_mode: str = "token",
    max_completion_len: int | None = None,
    sapo_tau_pos: float = 1.0,
    sapo_tau_neg: float = 1.05,
    rollout_lp: Any | None = None,
    tis_clip_max: float = 2.0,
    positive_mask: Any | None = None,
    pos_nll_coef: float = 0.0,
) -> tuple[Any, dict[str, float]]:
    """Compute strictly masked policy gradient + k3 KL loss for GRPO/GSPO/DAPO/Dr.GRPO/SAPO/Seq-CISPO.

    Supports scalar, ``(B,)`` sequence-level, AND ``(B, L)`` per-token advantage tensors
    (for TriGRPO / SuffiCE), Off-Policy Truncated Importance Sampling (``rollout_lp``,
    detached ``C=tis_clip_max``), and optional VAPO positive-example NLL auxiliary loss.
    """
    import torch  # type: ignore[import-not-found]

    was_1d = new_lp.ndim == 1
    if was_1d:
        new_lp = new_lp.unsqueeze(0)
        old_lp = old_lp.unsqueeze(0)
        ref_lp = ref_lp.unsqueeze(0)
        action_mask = action_mask.unsqueeze(0)
        if rollout_lp is not None and rollout_lp.ndim == 1:
            rollout_lp = rollout_lp.unsqueeze(0)

    bsz, seq_l = new_lp.shape
    mask_bool = action_mask > 0
    mask = mask_bool.float()
    active_per_seq = mask.sum(dim=-1)
    total_active = float(active_per_seq.sum().item())

    if total_active <= 0.0:
        zero = new_lp.sum() * 0.0
        return zero, {
            "pg_loss": 0.0,
            "kl_est": 0.0,
            "mean_is_ratio": 1.0,
            "clipped_frac": 0.0,
            "active_tokens": 0.0,
            "mean_tis_weight": 1.0,
            "pos_nll_loss": 0.0,
        }

    algo = algorithm.lower()
    is_seq = algo in _SEQ_ALGORITHMS or importance_sampling_level.lower() == "sequence"
    e_low = float(eps_low if eps_low is not None else (3e-4 if is_seq else 0.2))
    e_high = float(eps_high if eps_high is not None else (4e-4 if is_seq else 0.2))

    has_token_adv = False
    if isinstance(advantage, torch.Tensor):
        adv_raw = advantage.to(device=new_lp.device, dtype=torch.float32)
        if adv_raw.ndim == 2:
            if tuple(adv_raw.shape) != (bsz, seq_l):
                raise ValueError(
                    f"2D advantage shape {tuple(adv_raw.shape)} must match {(bsz, seq_l)}."
                )
            has_token_adv = True
            adv_tok = adv_raw
            adv_seq = (torch.where(mask_bool, adv_tok, torch.zeros_like(adv_tok)).sum(dim=-1)
                       / active_per_seq.clamp(min=1.0))
        elif adv_raw.ndim == 1 and was_1d and adv_raw.shape[0] == seq_l and seq_l > 1:
            has_token_adv = True
            adv_tok = adv_raw.unsqueeze(0)
            adv_seq = (torch.where(mask_bool, adv_tok, torch.zeros_like(adv_tok)).sum(dim=-1)
                       / active_per_seq.clamp(min=1.0))
        elif adv_raw.ndim == 0:
            adv_seq = adv_raw.expand(bsz)
            adv_tok = adv_seq.unsqueeze(-1).expand(bsz, seq_l)
        else:
            adv_seq = adv_raw.reshape(bsz)
            adv_tok = adv_seq.unsqueeze(-1).expand(bsz, seq_l)
    else:
        adv_seq = torch.full((bsz,), float(advantage), dtype=torch.float32, device=new_lp.device)
        adv_tok = adv_seq.unsqueeze(-1).expand(bsz, seq_l)

    zeros = torch.zeros_like(new_lp, dtype=torch.float32)

    # Sanitize masked (action_mask == 0) positions BEFORE subtraction/clamp/exp.
    safe_new_lp = torch.where(mask_bool, new_lp.float(), zeros)
    safe_old_lp = torch.where(mask_bool, old_lp.float(), zeros)
    safe_ref_lp = torch.where(mask_bool, ref_lp.float(), zeros)

    token_log_diff = torch.where(
        mask_bool,
        torch.clamp(safe_new_lp - safe_old_lp, min=-10.0, max=10.0),
        zeros,
    )
    ref_diff = torch.where(
        mask_bool,
        torch.clamp(safe_ref_lp - safe_new_lp, min=-10.0, max=10.0),
        zeros,
    )
    kl_tok = torch.where(mask_bool, torch.exp(ref_diff) - ref_diff - 1.0, zeros)
    kl_per_seq = kl_tok.sum(dim=-1) / active_per_seq.clamp(min=1.0)
    valid_seq_mask = (active_per_seq > 0).float()
    valid_seq_denom = valid_seq_mask.sum().clamp(min=1.0)
    kl_est = (kl_per_seq * valid_seq_mask).sum() / valid_seq_denom

    # Off-policy Truncated Importance Sampling (TIS): detached pi_train / pi_rollout <= C.
    if rollout_lp is not None:
        safe_rollout_lp = torch.where(mask_bool, rollout_lp.float(), zeros)
        tis_log_diff = torch.where(
            mask_bool,
            torch.clamp(safe_old_lp - safe_rollout_lp, min=-10.0, max=10.0),
            zeros,
        )
        tis_w_tok = torch.where(
            mask_bool,
            torch.clamp(torch.exp(tis_log_diff), max=float(tis_clip_max)),
            zeros,
        ).detach()
        seq_tis_log = tis_log_diff.sum(dim=-1) / active_per_seq.clamp(min=1.0)
        seq_tis_w = torch.clamp(
            torch.exp(torch.clamp(seq_tis_log, min=-10.0, max=10.0)),
            max=float(tis_clip_max),
        ).detach()
        mean_tis_weight = float(
            (
                (seq_tis_w * valid_seq_mask).sum() / valid_seq_denom
                if is_seq
                else (tis_w_tok.sum() / mask.sum().clamp(min=1.0))
            ).item()
        )
    else:
        tis_w_tok = torch.ones_like(new_lp, dtype=torch.float32)
        seq_tis_w = torch.ones((bsz,), dtype=torch.float32, device=new_lp.device)
        mean_tis_weight = 1.0

    const_denom = float(
        max_completion_len
        if (max_completion_len is not None and max_completion_len > 0)
        else seq_l
    )

    if algo == "sft":
        nll_per_seq = -safe_new_lp.sum(dim=-1) / active_per_seq.clamp(min=1.0)
        pg_loss = (nll_per_seq * valid_seq_mask).sum() / valid_seq_denom
        mean_ratio = 1.0
        clipped_frac = 0.0
    elif algo == "seq_cispo":
        # Seq-CISPO: detached clipped sequence ratio keeps 100% of token gradients active!
        seq_log_ratio = token_log_diff.sum(dim=-1) / active_per_seq.clamp(min=1.0)
        seq_ratio = torch.exp(torch.clamp(seq_log_ratio, min=-10.0, max=10.0))
        cispo_weight = torch.clamp(seq_ratio, 1.0 - e_low, 1.0 + e_high).detach() * seq_tis_w
        tok_obj = torch.where(mask_bool, cispo_weight.unsqueeze(-1) * adv_tok * safe_new_lp, zeros)
        denom = (
            torch.full_like(active_per_seq, max(const_denom, 1.0))
            if length_norm_mode.lower() == "dr_grpo"
            else active_per_seq.clamp(min=1.0)
        )
        pg_per_seq = tok_obj.sum(dim=-1) / denom
        pg_loss = -(pg_per_seq * valid_seq_mask).sum() / valid_seq_denom
        clipped_frac = float(
            (
                (((seq_ratio < 1.0 - e_low) | (seq_ratio > 1.0 + e_high)) & (active_per_seq > 0))
                .float()
                .sum()
                / valid_seq_denom
            ).item()
        )
        mean_ratio = float(((seq_ratio * valid_seq_mask).sum() / valid_seq_denom).item())
    elif is_seq:
        # GSPO / Sequence-SAPO: s_i(theta) = exp(mean_{t in M_i} log_ratio_t)
        seq_log_ratio = token_log_diff.sum(dim=-1) / active_per_seq.clamp(min=1.0)
        seq_ratio = torch.exp(torch.clamp(seq_log_ratio, min=-10.0, max=10.0))
        if has_token_adv:
            # Exact GSPO Eq. 11 per-token ratio preserving turn-specific credit without smearing.
            seq_ratio_tok = torch.exp(
                torch.clamp(
                    seq_log_ratio.detach().unsqueeze(-1) + (safe_new_lp - safe_new_lp.detach()),
                    min=-10.0,
                    max=10.0,
                )
            )
            if algo == "sapo":
                tau_tok = torch.where(adv_tok >= 0, sapo_tau_pos, sapo_tau_neg)
                soft_gate_tok = (4.0 / tau_tok) * torch.sigmoid(tau_tok * (seq_ratio_tok - 1.0))
                pg_tok = torch.where(
                    mask_bool,
                    soft_gate_tok * adv_tok * seq_tis_w.unsqueeze(-1),
                    zeros,
                )
                clipped_frac = 0.0
            else:
                clipped_tok = torch.clamp(seq_ratio_tok, 1.0 - e_low, 1.0 + e_high)
                pg_tok = torch.where(
                    mask_bool,
                    torch.minimum(seq_ratio_tok * adv_tok, clipped_tok * adv_tok)
                    * seq_tis_w.unsqueeze(-1),
                    zeros,
                )
                clipped_frac = float(
                    (
                        (
                            ((seq_ratio < 1.0 - e_low) | (seq_ratio > 1.0 + e_high))
                            & (active_per_seq > 0)
                        )
                        .float()
                        .sum()
                        / valid_seq_denom
                    ).item()
                )
            pg_per_seq = pg_tok.sum(dim=-1) / active_per_seq.clamp(min=1.0)
            pg_loss = -(pg_per_seq * valid_seq_mask).sum() / valid_seq_denom
        else:
            if algo == "sapo":
                tau = torch.where(adv_seq >= 0, sapo_tau_pos, sapo_tau_neg)
                soft_gate = (4.0 / tau) * torch.sigmoid(tau * (seq_ratio - 1.0))
                pg_obj = soft_gate * adv_seq * seq_tis_w * valid_seq_mask
                clipped_frac = 0.0
            else:
                seq_clipped = torch.clamp(seq_ratio, 1.0 - e_low, 1.0 + e_high)
                pg_obj = (
                    torch.minimum(seq_ratio * adv_seq, seq_clipped * adv_seq)
                    * seq_tis_w
                    * valid_seq_mask
                )
                clipped_frac = float(
                    (
                        (
                            ((seq_ratio < 1.0 - e_low) | (seq_ratio > 1.0 + e_high))
                            & (active_per_seq > 0)
                        )
                        .float()
                        .sum()
                        / valid_seq_denom
                    ).item()
                )
            pg_loss = -pg_obj.sum() / valid_seq_denom
        mean_ratio = float(((seq_ratio * valid_seq_mask).sum() / valid_seq_denom).item())
    else:
        # Token-level GRPO / DAPO / Dr.GRPO / SAPO
        ratio = torch.exp(token_log_diff)
        if algo == "sapo":
            tau = torch.where(adv_tok >= 0, sapo_tau_pos, sapo_tau_neg)
            pg_tok = torch.where(
                mask_bool,
                (4.0 / tau) * torch.sigmoid(tau * (ratio - 1.0)) * adv_tok * tis_w_tok,
                zeros,
            )
            clipped_frac = 0.0
        else:
            clipped = torch.clamp(ratio, 1.0 - e_low, 1.0 + e_high)
            pg_tok = torch.where(
                mask_bool,
                torch.minimum(ratio * adv_tok, clipped * adv_tok) * tis_w_tok,
                zeros,
            )
            clipped_frac = float(
                (
                    (((ratio < 1.0 - e_low) | (ratio > 1.0 + e_high)) & mask_bool).float().sum()
                    / mask.sum().clamp(min=1.0)
                ).item()
            )

        if algo == "dr_grpo" or length_norm_mode.lower() == "dr_grpo":
            pg_per_seq = pg_tok.sum(dim=-1) / max(const_denom, 1.0)
            pg_loss = -(pg_per_seq * valid_seq_mask).sum() / valid_seq_denom
        else:
            pg_per_seq = pg_tok.sum(dim=-1) / active_per_seq.clamp(min=1.0)
            pg_loss = -(pg_per_seq * valid_seq_mask).sum() / valid_seq_denom
        mean_ratio = float(
            (torch.where(mask_bool, ratio, zeros).sum() / mask.sum().clamp(min=1.0)).item()
        )

    pos_nll_val = 0.0
    total_loss = pg_loss + float(kl_coef) * kl_est
    if float(pos_nll_coef) > 0.0 and positive_mask is not None:
        pos_t = (
            positive_mask.to(device=new_lp.device, dtype=torch.float32)
            if isinstance(positive_mask, torch.Tensor)
            else torch.as_tensor(positive_mask, dtype=torch.float32, device=new_lp.device)
        )
        pos_t = pos_t.expand(bsz) if pos_t.ndim == 0 else pos_t.reshape(bsz)
        eff_pos = (pos_t > 0).float() * valid_seq_mask
        if float(eff_pos.sum().item()) > 0.0:
            nll_per_seq = -safe_new_lp.sum(dim=-1) / active_per_seq.clamp(min=1.0)
            pos_nll_loss = (nll_per_seq * eff_pos).sum() / eff_pos.sum().clamp(min=1.0)
            total_loss = total_loss + float(pos_nll_coef) * pos_nll_loss
            pos_nll_val = float(pos_nll_loss.detach().item())

    return total_loss, {
        "pg_loss": float(pg_loss.detach().item()),
        "kl_est": float(kl_est.detach().item()),
        "mean_is_ratio": mean_ratio,
        "clipped_frac": clipped_frac,
        "active_tokens": total_active,
        "mean_tis_weight": mean_tis_weight,
        "pos_nll_loss": pos_nll_val,
    }


# ---------------------------------------------------------------------------
# Frontier Post-Training Helpers: DualOPSD, SuffiCE, TriGRPO, FairCast, ARCH-5
# ---------------------------------------------------------------------------


def bregman_topk_kl_from_logits(
    p_logits: Any,
    q_logits: Any,
    *,
    topk: int = 64,
    tau: float = 1e-7,
    kl_cap: float | None = 10.0,
    direction: str = "forward",
) -> Any:
    """Compute exact non-negative additive-smoothed Bregman top-k divergence.

    Uses ``d_tau(p || q) = (p + tau) * log((p + tau) / (q + tau)) - p + q >= 0``:
        - Strictly non-negative for all ``p, q >= 0`` (equality iff ``p == q``).
        - Exact gradient wrt ``q`` is ``(q - p) / (q + tau)`` — strictly negative
          whenever ``q < p`` even when ``q < tau`` (ZERO sign inversion!).
        - ``direction="forward"``: teacher ``p`` detached; student ``q`` receives gradients.
        - ``direction="reverse"``: student ``q`` detached; teacher ``p`` receives gradients.
    """
    import torch  # type: ignore[import-not-found]
    import torch.nn.functional as F  # type: ignore[import-not-found]

    if p_logits.shape != q_logits.shape:
        raise ValueError(
            f"p_logits shape {tuple(p_logits.shape)} must match q_logits shape {tuple(q_logits.shape)}."
        )
    if p_logits.numel() == 0:
        return (p_logits.sum() + q_logits.sum()) * 0.0

    p_f32 = p_logits.float()
    q_f32 = q_logits.float()
    vocab_size = int(p_f32.shape[-1])
    k = max(1, min(int(topk), vocab_size))
    tau_f = max(float(tau), 1e-12)

    dir_low = direction.lower()
    if dir_low == "forward":
        p_probs = F.softmax(p_f32, dim=-1).detach()
        q_probs = F.softmax(q_f32, dim=-1)
        topk_idx = torch.topk(p_probs, k=k, dim=-1).indices
    elif dir_low == "reverse":
        p_probs = F.softmax(p_f32, dim=-1)
        q_probs = F.softmax(q_f32, dim=-1).detach()
        topk_idx = torch.topk(p_probs.detach(), k=k, dim=-1).indices
    else:
        raise ValueError(f"Unsupported direction={direction!r}; expected 'forward' or 'reverse'.")

    p_k = p_probs.gather(-1, topk_idx)
    q_k = q_probs.gather(-1, topk_idx)
    p_s = p_k + tau_f
    q_s = q_k + tau_f
    d_pw = p_s * (torch.log(p_s) - torch.log(q_s)) - p_k + q_k
    if kl_cap is not None and float(kl_cap) > 0.0:
        d_pw = torch.clamp(d_pw, max=float(kl_cap))
    return d_pw.sum(dim=-1).mean()


def _extract_active_logit_chunks(
    model: Any,
    input_ids: Any,
    action_mask: Any,
    *,
    chunk_size: int = 512,
    fp32_lm_head: bool = True,
    no_grad: bool = False,
) -> tuple[list[Any], int]:
    """Yield active-position FP32 logit chunks ``[(chunk_N, V), ...]`` without ``(B, T, V)`` spike."""
    import torch  # type: ignore[import-not-found]

    bsz, seq_len = input_ids.shape
    if seq_len <= 1:
        return [], 0
    shift_mask = action_mask[:, 1:].bool().reshape(-1)
    active_idx = shift_mask.nonzero(as_tuple=False).squeeze(-1)
    n_active = int(active_idx.numel())
    if n_active == 0:
        return [], 0

    n_total = bsz * (seq_len - 1)
    step = max(1, int(chunk_size))
    backbone, lm_head, softcap = _extract_backbone_and_lm_head(model)
    chunks: list[Any] = []

    ctx = torch.no_grad() if no_grad else contextlib.nullcontext()
    with ctx:
        used_hidden = False
        if backbone is not None and lm_head is not None:
            try:
                hidden = _forward_backbone_hidden(backbone, input_ids)
                if hidden is not None:
                    shift_hidden = hidden[:, :-1, :].reshape(n_total, hidden.shape[-1])
                    active_hidden = shift_hidden.index_select(0, active_idx)
                    for start in range(0, n_active, step):
                        end = min(start + step, n_active)
                        logits_c = _project_lm_head_chunk(
                            lm_head,
                            active_hidden[start:end],
                            fp32_lm_head=fp32_lm_head,
                        )
                        if softcap is not None:
                            logits_c = softcap * torch.tanh(logits_c / softcap)
                        chunks.append(logits_c)
                    used_hidden = True
            except Exception:
                chunks = []
                used_hidden = False

        if not used_hidden:
            try:
                outputs = model(input_ids=input_ids)
            except TypeError:
                outputs = model(input_ids)
            raw_logits = outputs.logits if hasattr(outputs, "logits") else outputs
            if isinstance(raw_logits, (tuple, list)):
                raw_logits = raw_logits[0]
            shift_logits = raw_logits[:, :-1, :].reshape(n_total, raw_logits.shape[-1])
            for start in range(0, n_active, step):
                end = min(start + step, n_active)
                idx_c = active_idx[start:end]
                chunks.append(shift_logits.index_select(0, idx_c).float())

    return chunks, n_active


def compute_dual_opsd_student_loss(
    student_model: Any,
    teacher_model: Any,
    student_ids: Any,
    student_mask: Any,
    teacher_ids: Any,
    teacher_mask: Any,
    *,
    chunk_size: int = 512,
    topk: int = 64,
    tau: float = 1e-7,
    kl_cap: float | None = 10.0,
    fp32_lm_head: bool = True,
    sample: Mapping[str, Any] | None = None,
    batch_split: str | None = None,
) -> tuple[Any, dict[str, float]]:
    """Train-only DualOPSD student forward-KL step (chunked top-k additive-smoothed Bregman)."""
    import torch  # type: ignore[import-not-found]

    if sample is not None:
        assert_privileged_split_is_train(sample, batch_split=batch_split)
    elif batch_split is not None and batch_split != "train":
        raise ValueError(
            f"DualOPSD/HDPO student loss requires train split (got batch_split={batch_split!r})."
        )

    teacher_chunks, n_t = _extract_active_logit_chunks(
        teacher_model,
        teacher_ids,
        teacher_mask,
        chunk_size=chunk_size,
        fp32_lm_head=fp32_lm_head,
        no_grad=True,
    )
    student_chunks, n_s = _extract_active_logit_chunks(
        student_model,
        student_ids,
        student_mask,
        chunk_size=chunk_size,
        fp32_lm_head=fp32_lm_head,
        no_grad=False,
    )
    if n_s != n_t:
        raise ValueError(
            f"DualOPSD active token count mismatch: student={n_s}, teacher={n_t}."
        )
    if n_s == 0:
        zero = torch.zeros((), dtype=torch.float32, device=student_ids.device)
        return zero, {"dual_opsd_student_kl": 0.0, "active_tokens": 0.0}

    weighted_sum = None
    for t_chunk, s_chunk in zip(teacher_chunks, student_chunks, strict=True):
        c_len = int(s_chunk.shape[0])
        c_loss = bregman_topk_kl_from_logits(
            t_chunk,
            s_chunk,
            topk=topk,
            tau=tau,
            kl_cap=kl_cap,
            direction="forward",
        )
        term = c_loss * (float(c_len) / float(n_s))
        weighted_sum = term if weighted_sum is None else (weighted_sum + term)

    assert weighted_sum is not None
    return weighted_sum, {
        "dual_opsd_student_kl": float(weighted_sum.detach().item()),
        "active_tokens": float(n_s),
    }


def compute_dual_opsd_teacher_reverse_kl(
    teacher_model: Any,
    student_model: Any,
    teacher_ids: Any,
    teacher_mask: Any,
    student_ids: Any,
    student_mask: Any,
    *,
    chunk_size: int = 512,
    topk: int = 64,
    tau: float = 1e-7,
    kl_cap: float | None = 10.0,
    fp32_lm_head: bool = True,
    sample: Mapping[str, Any] | None = None,
    batch_split: str | None = None,
) -> tuple[Any, dict[str, float]]:
    """Train-only DualOPSD teacher reverse-KL alignment step (updates teacher toward student)."""
    import torch  # type: ignore[import-not-found]

    if sample is not None:
        assert_privileged_split_is_train(sample, batch_split=batch_split)
    elif batch_split is not None and batch_split != "train":
        raise ValueError(
            f"DualOPSD/HDPO teacher loss requires train split (got batch_split={batch_split!r})."
        )

    student_chunks, n_s = _extract_active_logit_chunks(
        student_model,
        student_ids,
        student_mask,
        chunk_size=chunk_size,
        fp32_lm_head=fp32_lm_head,
        no_grad=True,
    )
    teacher_chunks, n_t = _extract_active_logit_chunks(
        teacher_model,
        teacher_ids,
        teacher_mask,
        chunk_size=chunk_size,
        fp32_lm_head=fp32_lm_head,
        no_grad=False,
    )
    if n_s != n_t:
        raise ValueError(
            f"DualOPSD active token count mismatch: teacher={n_t}, student={n_s}."
        )
    if n_t == 0:
        zero = torch.zeros((), dtype=torch.float32, device=teacher_ids.device)
        return zero, {"dual_opsd_teacher_reverse_kl": 0.0, "active_tokens": 0.0}

    weighted_sum = None
    for t_chunk, s_chunk in zip(teacher_chunks, student_chunks, strict=True):
        c_len = int(t_chunk.shape[0])
        c_loss = bregman_topk_kl_from_logits(
            t_chunk,
            s_chunk,
            topk=topk,
            tau=tau,
            kl_cap=kl_cap,
            direction="reverse",
        )
        term = c_loss * (float(c_len) / float(n_t))
        weighted_sum = term if weighted_sum is None else (weighted_sum + term)

    assert weighted_sum is not None
    return weighted_sum, {
        "dual_opsd_teacher_reverse_kl": float(weighted_sum.detach().item()),
        "active_tokens": float(n_t),
    }


def _mark_suffix_turns_only(
    turns: Sequence[Mapping[str, Any]],
    suffix_turn_count: int,
) -> list[dict[str, Any]]:
    """Mark ONLY the final ``suffix_turn_count`` assistant turns as ``is_assistant=True``."""
    turn_list = [dict(t) for t in turns]
    n_suffix = max(1, int(suffix_turn_count))
    asst_indices = [
        i
        for i, t in enumerate(turn_list)
        if bool(t.get("is_assistant", str(t.get("role", "")).lower() == "assistant"))
    ]
    active_set = set(asst_indices[-n_suffix:]) if asst_indices else set(range(max(0, len(turn_list) - n_suffix), len(turn_list)))
    for i, t in enumerate(turn_list):
        t["is_assistant"] = i in active_set
    return turn_list


def compute_suffice_rewards(
    model: Any,
    tokenizer: Any,
    samples: Sequence[Mapping[str, Any]],
    *,
    max_seq_len: int = 8192,
    chunk_size: int = 512,
    fp32_lm_head: bool = True,
    mask_tool_tokens: bool = True,
) -> dict[tuple[int, int, int], float]:
    """Compute normalized SuffiCE compaction rewards ``(log pi(sigma|H') - log pi(sigma|H)) / |sigma|``."""
    import torch  # type: ignore[import-not-found]

    device = next(model.parameters()).device
    raw_scores: dict[tuple[int, int, int], float] = {}

    with torch.no_grad():
        for sample_idx, sample in enumerate(samples):
            windows = sample.get("suffice_windows") or []
            if not isinstance(windows, Sequence):
                continue
            for win in windows:
                if not isinstance(win, Mapping):
                    continue
                raw_turns = win.get("raw_context_turns") or []
                comp_turns = win.get("compacted_context_turns") or []
                if not raw_turns or not comp_turns:
                    continue
                suffix_n = int(win.get("suffix_turn_count", 1))
                seg_idx = int(win.get("summary_segment_idx", 0))
                turn_idx = int(win.get("summary_turn_index", 0))

                raw_marked = _mark_suffix_turns_only(raw_turns, suffix_n)
                comp_marked = _mark_suffix_turns_only(comp_turns, suffix_n)

                r_ids, r_mask = build_multiturn_tokens_and_mask(
                    tokenizer,
                    {"turns": raw_marked},
                    max_seq_len=max_seq_len,
                    mask_tool_tokens=mask_tool_tokens,
                )
                c_ids, c_mask = build_multiturn_tokens_and_mask(
                    tokenizer,
                    {"turns": comp_marked},
                    max_seq_len=max_seq_len,
                    mask_tool_tokens=mask_tool_tokens,
                )
                r_active = sum(1 for v in r_mask[1:] if v) if len(r_ids) > 1 else 0
                c_active = sum(1 for v in c_mask[1:] if v) if len(c_ids) > 1 else 0
                if r_active == 0 or c_active == 0:
                    continue

                r_ids_t = torch.tensor([r_ids], dtype=torch.long, device=device)
                r_mask_t = torch.tensor([r_mask], dtype=torch.long, device=device)
                c_ids_t = torch.tensor([c_ids], dtype=torch.long, device=device)
                c_mask_t = torch.tensor([c_mask], dtype=torch.long, device=device)

                r_lp = chunked_masked_token_logprobs(
                    model, r_ids_t, r_mask_t, chunk_size=chunk_size, fp32_lm_head=fp32_lm_head
                )
                c_lp = chunked_masked_token_logprobs(
                    model, c_ids_t, c_mask_t, chunk_size=chunk_size, fp32_lm_head=fp32_lm_head
                )
                mean_raw = float(r_lp.sum().item()) / float(r_active)
                mean_comp = float(c_lp.sum().item()) / float(c_active)
                raw_scores[(sample_idx, seg_idx, turn_idx)] = mean_comp - mean_raw

    if not raw_scores:
        return {}
    vals = list(raw_scores.values())
    if len(vals) == 1:
        only_key = next(iter(raw_scores))
        return {only_key: max(-2.0, min(2.0, vals[0]))}

    mean_v = sum(vals) / len(vals)
    var_v = sum((v - mean_v) ** 2 for v in vals) / len(vals)
    std_v = math.sqrt(var_v)
    normalized: dict[tuple[int, int, int], float] = {}
    for key, val in raw_scores.items():
        if std_v <= 1e-6:
            normalized[key] = 0.0
        else:
            z = (val - mean_v) / (std_v + 1e-6)
            normalized[key] = max(-2.0, min(2.0, z))
    return normalized


def apply_suffice_to_token_advantages(
    base_adv_tok: Any,
    turn_token_spans: Sequence[Mapping[str, Any]],
    shift_mask: Any,
    *,
    target_turn_index: int,
    suffice_adv: float,
    suffice_coef: float,
) -> Any:
    """Inject ``suffice_coef * suffice_adv`` STRICTLY onto active tokens of summary turn ``z``."""
    import torch  # type: ignore[import-not-found]

    delta = float(suffice_coef) * float(suffice_adv)
    out = base_adv_tok.clone().float()
    if delta == 0.0:
        return out

    is_1d = out.ndim == 1
    out_2d = out.unsqueeze(0) if is_1d else out
    sm_2d = (shift_mask.unsqueeze(0) if shift_mask.ndim == 1 else shift_mask) > 0
    seq_l = int(out_2d.shape[-1])

    turn_mask = torch.zeros((1, seq_l), dtype=torch.bool, device=out_2d.device)
    for sp in turn_token_spans:
        if not bool(sp.get("is_assistant", False)):
            continue
        if int(sp.get("turn_index", -1)) != int(target_turn_index):
            continue
        s_shift = max(0, int(sp.get("start", 0)) - 1)
        e_shift = max(s_shift, min(seq_l, int(sp.get("end", 0)) - 1))
        if e_shift > s_shift:
            turn_mask[:, s_shift:e_shift] = True

    active_turn = turn_mask & sm_2d
    out_2d = torch.where(active_turn, out_2d + delta, out_2d)
    return out_2d.squeeze(0) if is_1d else out_2d


def compute_trigrpo_advantages(
    samples: Sequence[Mapping[str, Any]],
    *,
    scale_by_std: bool = True,
    root_weight: float = 1.0,
    sibling_weight: float = 0.5,
    alpha_prog: float = 0.15,
    alpha_reg: float = 0.25,
    failing_ceiling: float = -0.05,
    eps: float = 1e-6,
) -> list[dict[str, Any]]:
    """Compute TriGRPO 3-level credit (root + sibling counterfactual + progress/regression).

    Hard invariant: every failing episode (``not sla_passed``) is capped at
    ``shaped_return <= failing_ceiling < 0.0`` (default ``-0.05``) by scaling down
    positive turn bonuses proportionally so a failing episode NEVER attains ``>= 0``
    or outranks any passing episode!
    """
    if not samples:
        return []
    ceil_val = min(float(failing_ceiling), -1e-6)

    shaped_returns: list[float] = []
    sla_flags: list[bool] = []
    turn_shaping_list: list[dict[int, float]] = []
    branch_turn_indices: list[int] = []
    root_groups: dict[str, list[int]] = defaultdict(list)
    sibling_groups: dict[tuple[str, str], list[int]] = defaultdict(list)

    for idx, sample in enumerate(samples):
        meta = sample.get("metadata") or {}
        rb = sample.get("reward_breakdown")
        if isinstance(rb, Mapping) and "sla_passed" in rb:
            sla_passed = bool(rb["sla_passed"])
        elif "sla_passed" in meta:
            sla_passed = bool(meta["sla_passed"])
        else:
            sla_passed = float(sample["reward"]) >= 0.0
        sla_flags.append(sla_passed)

        raw_prog = meta.get("turn_progress") or []
        best_so_far = 0.0
        turn_deltas: dict[int, float] = {}
        for pos_i, entry in enumerate(raw_prog):
            if isinstance(entry, Mapping):
                t_idx = int(entry.get("turn_index", pos_i))
                val = float(entry.get("pass_rate", entry.get("progress", 0.0)))
            else:
                t_idx = pos_i
                val = float(entry)
            if val > best_so_far:
                delta = float(alpha_prog) * (val - best_so_far)
                best_so_far = val
            elif val < best_so_far:
                delta = -float(alpha_reg) * (best_so_far - val)
            else:
                delta = 0.0
            turn_deltas[t_idx] = turn_deltas.get(t_idx, 0.0) + delta

        base_r = float(sample["reward"])
        if not sla_passed:
            pos_sum = sum(v for v in turn_deltas.values() if v > 0.0)
            neg_sum = sum(v for v in turn_deltas.values() if v < 0.0)
            max_allowed_pos = max(0.0, ceil_val - (base_r + neg_sum))
            if pos_sum > max_allowed_pos and pos_sum > 0.0:
                scale = max_allowed_pos / pos_sum
                turn_deltas = {
                    k: (v * scale if v > 0.0 else v) for k, v in turn_deltas.items()
                }
            shaped_r = min(base_r + sum(turn_deltas.values()), ceil_val)
        else:
            shaped_r = base_r + sum(turn_deltas.values())

        shaped_returns.append(shaped_r)
        turn_shaping_list.append(turn_deltas)
        branch_turn_indices.append(int(meta.get("branch_turn_index", 0)))

        root_id = str(
            meta.get("tree_root_id")
            or sample.get("group_id")
            or sample.get("task_id")
            or f"root_{idx}"
        )
        root_groups[root_id].append(idx)
        parent_id = meta.get("tree_parent_id")
        if parent_id is not None and str(parent_id).strip():
            sibling_groups[(root_id, str(parent_id))].append(idx)

    global_mean = sum(shaped_returns) / len(shaped_returns)
    root_advs = [0.0] * len(samples)
    for indices in root_groups.values():
        if len(indices) == 1:
            i = indices[0]
            root_advs[i] = shaped_returns[i] - global_mean
            continue
        grp_r = [shaped_returns[i] for i in indices]
        mean_r = sum(grp_r) / len(grp_r)
        std_r = math.sqrt(sum((r - mean_r) ** 2 for r in grp_r) / len(grp_r))
        for i, r in zip(indices, grp_r, strict=True):
            if std_r <= eps:
                root_advs[i] = 0.0
            elif scale_by_std:
                root_advs[i] = (r - mean_r) / (std_r + eps)
            else:
                root_advs[i] = r - mean_r

    sibling_advs = [0.0] * len(samples)
    for indices in sibling_groups.values():
        if len(indices) < 2:
            continue
        grp_r = [shaped_returns[i] for i in indices]
        mean_r = sum(grp_r) / len(grp_r)
        std_r = math.sqrt(sum((r - mean_r) ** 2 for r in grp_r) / len(grp_r))
        for i, r in zip(indices, grp_r, strict=True):
            if std_r <= eps:
                sibling_advs[i] = 0.0
            elif scale_by_std:
                sibling_advs[i] = (r - mean_r) / (std_r + eps)
            else:
                sibling_advs[i] = r - mean_r

    results: list[dict[str, Any]] = []
    for idx in range(len(samples)):
        results.append(
            {
                "shaped_return": shaped_returns[idx],
                "sla_passed": sla_flags[idx],
                "root_advantage": root_advs[idx],
                "sibling_advantage": sibling_advs[idx],
                "branch_turn_index": branch_turn_indices[idx],
                "turn_shaping": turn_shaping_list[idx],
                "root_weight": float(root_weight),
                "sibling_weight": float(sibling_weight),
            }
        )
    return results


def build_trigrpo_token_advantages(
    seq_len_minus_1: int,
    shift_mask: Any,
    turn_token_spans: Sequence[Mapping[str, Any]],
    credit: Mapping[str, Any],
    *,
    device: Any | None = None,
) -> Any:
    """Materialize a ``(1, L)`` per-token advantage tensor from TriGRPO 3-level credit."""
    import torch  # type: ignore[import-not-found]

    sm = shift_mask if isinstance(shift_mask, torch.Tensor) else torch.as_tensor(shift_mask)
    dev = device if device is not None else sm.device
    sm_2d = (sm.unsqueeze(0) if sm.ndim == 1 else sm).to(device=dev) > 0
    seq_l = int(seq_len_minus_1)

    root_w = float(credit.get("root_weight", 1.0))
    sib_w = float(credit.get("sibling_weight", 0.5))
    root_adv = float(credit.get("root_advantage", 0.0))
    sib_adv = float(credit.get("sibling_advantage", 0.0))
    branch_turn = int(credit.get("branch_turn_index", 0))
    turn_shaping: Mapping[int, float] = credit.get("turn_shaping") or {}

    adv = torch.full((1, seq_l), root_w * root_adv, dtype=torch.float32, device=dev)
    for sp in turn_token_spans:
        if not bool(sp.get("is_assistant", False)):
            continue
        t_idx = int(sp.get("turn_index", 0))
        s_shift = max(0, int(sp.get("start", 0)) - 1)
        e_shift = max(s_shift, min(seq_l, int(sp.get("end", 0)) - 1))
        if e_shift <= s_shift:
            continue
        bonus = 0.0
        if t_idx >= branch_turn:
            bonus += sib_w * sib_adv
        if t_idx in turn_shaping:
            bonus += float(turn_shaping[t_idx])
        if bonus != 0.0:
            adv[:, s_shift:e_shift] = adv[:, s_shift:e_shift] + bonus

    return torch.where(sm_2d, adv, torch.zeros_like(adv))


def fair_cast_bf16(
    fp32_params: Any,
    bf16_target: Any | None = None,
    seed: int = 0,
    error_feedback: Any | None = None,
) -> Any:
    """Unbiased IEEE-754 stochastic rounding FP32 -> BF16 (delegates to ``arch_mods.state``)."""
    try:
        from obf_re_rl.cloud.arch_mods.state import fair_cast_export_bf16

        return fair_cast_export_bf16(
            fp32_params,
            bf16_target=bf16_target,
            seed=seed,
            error_feedback=error_feedback,
        )
    except ImportError:
        pass

    import torch  # type: ignore[import-not-found]

    if not isinstance(fp32_params, torch.Tensor):
        raise TypeError("Standalone fair_cast_bf16 fallback supports torch.Tensor.")
    x_f32 = fp32_params.detach().to(torch.float32)
    x_eff = (
        x_f32 + error_feedback.detach().to(device=x_f32.device, dtype=torch.float32)
        if error_feedback is not None
        else x_f32
    )
    finite_mask = torch.isfinite(x_eff)
    bf16_max = float(torch.finfo(torch.bfloat16).max)
    x_clamped = torch.clamp(x_eff, min=-bf16_max, max=bf16_max)
    safe_x = torch.where(finite_mask, x_clamped, torch.zeros_like(x_eff))
    bits_u32 = safe_x.contiguous().view(torch.int32).to(torch.int64) & 0xFFFFFFFF
    gen = torch.Generator(device=safe_x.device)
    gen.manual_seed(int(seed) & 0x7FFFFFFFFFFFFFFF)
    rand16 = torch.randint(0, 1 << 16, safe_x.shape, dtype=torch.int64, device=safe_x.device, generator=gen)
    rounded_f32 = ((bits_u32 + rand16) & 0xFFFF0000).to(torch.int32).view(torch.float32)
    out_bf16 = torch.where(finite_mask, rounded_f32.to(torch.bfloat16), x_eff.to(torch.bfloat16))
    if error_feedback is not None:
        residual = torch.where(finite_mask, x_clamped - out_bf16.to(torch.float32), torch.zeros_like(x_eff))
        with torch.no_grad():
            error_feedback.copy_(residual.to(device=error_feedback.device, dtype=error_feedback.dtype))
    if bf16_target is not None:
        with torch.no_grad():
            bf16_target.copy_(out_bf16.to(device=bf16_target.device, dtype=bf16_target.dtype))
        return bf16_target
    return out_bf16


class FairCastServedCopyContext:
    """Straight-through served-copy forward context swapping unbiased Fair-Cast BF16 into ``.data``.

    Restores exact FP32 master weights in ``__exit__`` while preserving accumulated ``.grad``
    so RL log-probs are evaluated on the exact served BF16 policy copy while AdamW updates
    maintain full FP32 master precision.
    """

    def __init__(
        self,
        model: Any,
        *,
        seed: int = 0,
        error_feedback_map: dict[str, Any] | None = None,
        trainable_only: bool = True,
    ) -> None:
        self.model = model
        self.seed = int(seed)
        self.error_feedback_map = error_feedback_map
        self.trainable_only = bool(trainable_only)
        self._backups: list[tuple[Any, Any]] = []

    def __enter__(self) -> FairCastServedCopyContext:
        import torch  # type: ignore[import-not-found]

        self._backups = []
        seen_ids: set[int] = set()
        idx = 0
        for name, param in self.model.named_parameters():
            pid = id(param)
            if pid in seen_ids:
                continue
            if self.trainable_only and not param.requires_grad:
                continue
            if not param.is_floating_point() or param.dtype == torch.bfloat16:
                continue
            seen_ids.add(pid)
            ef = (
                self.error_feedback_map.get(name)
                if self.error_feedback_map is not None
                else None
            )
            backup = param.data.detach().clone()
            cast_bf16 = fair_cast_bf16(param.data, seed=self.seed + idx, error_feedback=ef)
            with torch.no_grad():
                param.data.copy_(cast_bf16.to(device=param.device, dtype=param.dtype))
            self._backups.append((param, backup))
            idx += 1
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        import torch  # type: ignore[import-not-found]

        with torch.no_grad():
            for param, backup in reversed(self._backups):
                param.data.copy_(backup)
        self._backups = []


def _find_aux_verifier_head(model: Any) -> Any | None:
    """Locate ``ARCH-5`` ``AuxVerifierValueHead`` on ``model`` or its unwrapped base."""
    roots = [model]
    if hasattr(model, "get_base_model") and callable(model.get_base_model):
        with contextlib.suppress(Exception):
            base = model.get_base_model()
            if base is not None and base is not model:
                roots.append(base)
    elif hasattr(model, "base_model") and hasattr(model.base_model, "model"):
        base = model.base_model.model
        if base is not None and base is not model:
            roots.append(base)

    for root in roots:
        head = getattr(root, "aux_verifier_head", None)
        if head is not None:
            return head
        if hasattr(root, "modules"):
            for mod in root.modules():
                if getattr(mod, "_obf_re_rl_aux_verifier_head", False):
                    return mod
    return None


def compute_aux_value_loss(
    model: Any,
    last_hidden: Any,
    targets: Any,
    *,
    loss_coef: float = 0.1,
    detach_hidden: bool = True,
    huber_delta: float = 1.0,
) -> tuple[Any, dict[str, float]]:
    """Compute ``ARCH-5`` auxiliary verifier value-head loss from cached backbone hidden states."""
    import torch  # type: ignore[import-not-found]
    import torch.nn.functional as F  # type: ignore[import-not-found]

    head = _find_aux_verifier_head(model)
    if head is None or last_hidden is None or float(loss_coef) <= 0.0:
        dev = last_hidden.device if isinstance(last_hidden, torch.Tensor) else "cpu"
        return torch.zeros((), dtype=torch.float32, device=dev), {"aux_value_loss": 0.0}

    if hasattr(head, "compute_aux_loss") and callable(head.compute_aux_loss):
        loss = head.compute_aux_loss(
            last_hidden,
            targets,
            loss_coef=float(loss_coef),
            detach_hidden=bool(detach_hidden),
            huber_delta=float(huber_delta),
        )
        raw_metrics = dict(getattr(head, "_last_aux_loss_metrics", {}) or {})
        raw_metrics["aux_value_loss"] = float(loss.detach().item())
        return loss, raw_metrics

    h = last_hidden.detach() if detach_hidden else last_hidden
    preds = head(h).float()
    tgt = (
        targets.to(device=preds.device, dtype=torch.float32)
        if isinstance(targets, torch.Tensor)
        else torch.as_tensor(targets, dtype=torch.float32, device=preds.device)
    )
    bce = F.binary_cross_entropy_with_logits(preds[..., 0], tgt[..., 0])
    huber = (
        F.huber_loss(preds[..., 1:], tgt[..., 1:], delta=float(huber_delta))
        if preds.shape[-1] > 1
        else preds.new_zeros(())
    )
    loss = (bce + huber) * float(loss_coef)
    return loss, {
        "bce": float(bce.detach().item()),
        "huber": float(huber.detach().item()),
        "aux_value_loss": float(loss.detach().item()),
    }


def _collect_no_weight_decay_param_ids(
    trainable_params: Sequence[Any],
    model: Any | None = None,
) -> set[int]:
    """Identify grad-hooked and ARCH-1+/ARCH-3 base-slice parameters requiring ``weight_decay=0.0``."""
    no_decay_ids: set[int] = set()
    # 1. Direct backward-hook detection (works even with model=None or arbitrary wrappers).
    for p in trainable_params:
        hooks = getattr(p, "_backward_hooks", None)
        if isinstance(hooks, Mapping) and len(hooks) > 0:
            no_decay_ids.add(id(p))

    # 2. Module-marker traversal across both PEFT wrapper and unwrapped base model.
    if model is not None:
        roots = [model]
        if hasattr(model, "get_base_model") and callable(model.get_base_model):
            with contextlib.suppress(Exception):
                base = model.get_base_model()
                if base is not None and base is not model:
                    roots.append(base)
        elif hasattr(model, "base_model") and hasattr(model.base_model, "model"):
            base = model.base_model.model
            if base is not None and base is not model:
                roots.append(base)
        seen_mods: set[int] = set()
        for root in roots:
            if not hasattr(root, "modules"):
                continue
            for mod in root.modules():
                mid = id(mod)
                if mid in seen_mods:
                    continue
                seen_mods.add(mid)
                base_layer = getattr(mod, "base_layer", None)
                base_marked = base_layer is not None and any(
                    getattr(base_layer, attr, False) for attr in _NO_WEIGHT_DECAY_MODULE_ATTRS
                )
                mod_marked = any(
                    getattr(mod, attr, False) for attr in _NO_WEIGHT_DECAY_MODULE_ATTRS
                )
                if not (mod_marked or base_marked):
                    continue
                target_mod = base_layer if base_marked else mod
                for local_name, p in target_mod.named_parameters(remove_duplicate=False):
                    dotted = f".{local_name}"
                    if any(
                        tok in dotted
                        for tok in (".lora_A.", ".lora_B.", ".lora_magnitude_vector.", ".lora_embedding_")
                    ):
                        continue
                    no_decay_ids.add(id(p))
                mts = getattr(mod, "modules_to_save", None)
                if mts is not None and hasattr(mts, "parameters"):
                    for p in mts.parameters():
                        no_decay_ids.add(id(p))
    return no_decay_ids


def _build_optimizer(
    trainable_params: list[Any],
    lr: float,
    *,
    use_cuda: bool,
    model: Any | None = None,
    weight_decay: float = 0.01,
) -> tuple[Any, str]:
    """Build AdamW/AdamW8bit exempting grad-hooked ARCH-1+/ARCH-3 base slices from weight decay."""
    import torch  # type: ignore[import-not-found]

    deduped: list[Any] = []
    seen: set[int] = set()
    for p in trainable_params:
        pid = id(p)
        if pid not in seen:
            seen.add(pid)
            deduped.append(p)

    no_decay_ids = _collect_no_weight_decay_param_ids(deduped, model=model)
    decay_params = [p for p in deduped if id(p) not in no_decay_ids]
    no_decay_params = [p for p in deduped if id(p) in no_decay_ids]

    wd = float(weight_decay)
    if no_decay_params:
        opt_params: Any = []
        if decay_params:
            opt_params.append({"params": decay_params, "weight_decay": wd})
        opt_params.append({"params": no_decay_params, "weight_decay": 0.0})
    else:
        opt_params = deduped

    if use_cuda:
        try:
            import bitsandbytes as bnb  # type: ignore[import-not-found]

            return bnb.optim.AdamW8bit(opt_params, lr=lr, weight_decay=wd), "adamw_8bit"
        except Exception:
            pass
    return torch.optim.AdamW(opt_params, lr=lr, weight_decay=wd), "adamw"


def run_episode_grouped_rl_step(
    episodes: Sequence[Sequence[dict[str, Any]]],
    loss_fn: Callable[[dict[str, Any]], tuple[Any, dict[str, float]]],
    optimizer: Any,
    trainable_params: Sequence[Any],
    *,
    grad_accum: int = 4,
    max_grad_norm: float = 1.0,
    scaler: Any | None = None,
    epochs: int = 1,
    on_step_callback: Callable[[int, int], None] | None = None,
) -> dict[str, float]:
    """Run episode-grouped gradient accumulation stepping optimizer strictly at episode boundaries.

    Every episode ``e`` containing ``K_e`` compacted segments accumulates:
        ``(seg_loss * segment_weight) / window_episodes``
    where ``window_episodes = min(grad_accum, len(episodes) - window_start)`` fixes
    trailing partial-window under-weighting when ``len(episodes) % grad_accum != 0``.
    """
    import torch  # type: ignore[import-not-found]

    non_empty_episodes = [list(ep) for ep in episodes if ep]
    if not non_empty_episodes:
        return {
            "total_loss": 0.0,
            "total_kl": 0.0,
            "total_active_tokens": 0.0,
            "total_segments": 0.0,
            "total_episodes": 0.0,
            "optimizer_steps": 0.0,
        }

    accum = max(1, int(grad_accum))
    n_eps = len(non_empty_episodes)
    total_loss = 0.0
    total_kl = 0.0
    total_active_tokens = 0.0
    total_segments = 0
    optimizer_steps = 0

    optimizer.zero_grad(set_to_none=True)
    for _epoch in range(max(1, int(epochs))):
        for ep_idx, ep_segments in enumerate(non_empty_episodes):
            window_start = (ep_idx // accum) * accum
            window_episodes = min(accum, n_eps - window_start)
            ep_loss_sum = 0.0
            ep_kl_sum = 0.0
            for seg in ep_segments:
                seg_loss, stats = loss_fn(seg)
                seg_w = float(seg.get("segment_weight", 1.0))
                scaled_loss = (seg_loss * seg_w) / float(window_episodes)
                if scaler is not None:
                    scaler.scale(scaled_loss).backward()
                else:
                    scaled_loss.backward()
                ep_loss_sum += float(seg_loss.detach().item()) * seg_w
                ep_kl_sum += float(stats.get("kl_est", 0.0)) * seg_w
                total_active_tokens += float(stats.get("active_tokens", 0.0))
                total_segments += 1

            total_loss += ep_loss_sum
            total_kl += ep_kl_sum

            if (ep_idx + 1) % accum == 0 or (ep_idx + 1) == n_eps:
                if scaler is not None:
                    scaler.unscale_(optimizer)
                if float(max_grad_norm) > 0.0:
                    torch.nn.utils.clip_grad_norm_(trainable_params, float(max_grad_norm))
                if scaler is not None:
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                optimizer_steps += 1
                if on_step_callback is not None:
                    on_step_callback(ep_idx, window_episodes)

    return {
        "total_loss": total_loss,
        "total_kl": total_kl,
        "total_active_tokens": total_active_tokens,
        "total_segments": float(total_segments),
        "total_episodes": float(n_eps * max(1, int(epochs))),
        "optimizer_steps": float(optimizer_steps),
    }


def _load_trainable_model(
    model_cfg: dict[str, Any],
    batch: dict[str, Any],
    resume_adapter_dir: str | None,
    trainer_engine: str,
    *,
    freeze_routers: bool = False,
    aux_loss_coef: float = 0.0,
    arch_mods: Sequence[dict[str, Any]] = (),
    use_rslora: bool = False,
    dual_opsd_enabled: bool = False,
) -> tuple[Any, Any, Any, str, bool, list[dict[str, Any]]]:
    """Load base model -> apply ``arch_mods`` -> attach/resume PEFT -> load ``arch_mods`` state -> routers.

    Strictly enforces Contract C4:
        1. Base model loads FIRST (never attaches PEFT before ``arch_mods``!).
        2. ``arch_mods`` structure applies BEFORE PEFT attachment/resume.
        3. ``ensure_arch_mod_params_trainable`` + fail-closed ``load_arch_mod_state`` run AFTER PEFT.
        4. Router freezing respects ``freeze_routers`` strictly (NEVER forced solely by ``architecture == "moe"``).
    """
    import torch  # type: ignore[import-not-found]

    cuda_ok = torch.cuda.is_available()
    supports_bf16 = (
        cuda_ok
        and torch.cuda.get_device_properties(0).major >= 8
        and bool(torch.cuda.is_bf16_supported())
    )
    req_dtype = str(model_cfg.get("dtype", "auto"))
    if req_dtype == "bfloat16" and not supports_bf16:
        print(
            "[grpo_step] WARNING: GPU lacks native BF16; switching to float16.",
            file=sys.stderr,
        )
        dtype_name = "float16"
    elif req_dtype == "auto":
        dtype_name = "bfloat16" if supports_bf16 else ("float16" if cuda_ok else "float32")
    else:
        dtype_name = req_dtype if cuda_ok else "float32"

    torch_dtype = {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }[dtype_name]

    model_id = str(model_cfg["model_id"])
    architecture = str(model_cfg.get("architecture", "dense")).lower()
    max_seq_len = int(model_cfg.get("max_model_len", 8192))
    quant = str(model_cfg.get("quantization", "none")).lower()

    is_standard_moe = architecture == "moe" and "gpt-oss" not in model_id.lower()
    if is_standard_moe and quant in {"nf4", "fp4"}:
        print(
            "[grpo_step] WARNING: Disabling 4-bit BnB QLoRA for standard MoE; using BF16 LoRA.",
            file=sys.stderr,
        )
        load_in_4bit = False
    else:
        load_in_4bit = quant in {"nf4", "fp4", "mxfp4"} or (cuda_ok and not supports_bf16)

    lora_rank = int(batch.get("lora_rank", 16))
    lora_alpha = int(batch.get("lora_alpha", 32))
    trust_remote = bool(model_cfg.get("trust_remote_code", False))

    ignore_pats = resolve_ignore_patterns(model_id)
    local_model_ref = model_id
    if ignore_pats and not Path(model_id).exists():
        try:
            from huggingface_hub import snapshot_download  # type: ignore[import-not-found]

            local_model_ref = snapshot_download(repo_id=model_id, ignore_patterns=ignore_pats)
        except Exception:
            local_model_ref = model_id

    candidate_leaves = list(DEFAULT_LORA_TARGET_LEAVES)
    arch_mods_list = list(arch_mods)
    has_enabled_arch_mods = any(m.get("enabled", True) for m in arch_mods_list)
    has_resume_arch_state = bool(
        resume_adapter_dir
        and (
            (Path(resume_adapter_dir) / "arch_mods_manifest.json").is_file()
            or (Path(resume_adapter_dir) / "arch_mods_weights.pt").is_file()
        )
    )

    use_unsloth = trainer_engine == "unsloth"
    if trainer_engine == "auto":
        try:
            import unsloth  # type: ignore[import-not-found]  # noqa: F401

            use_unsloth = cuda_ok
        except Exception:
            use_unsloth = False
    # Never let Unsloth load resume_adapter_dir before arch_mods are applied!
    if has_enabled_arch_mods or has_resume_arch_state or dual_opsd_enabled:
        use_unsloth = False

    if use_unsloth:
        from unsloth import FastLanguageModel  # type: ignore[import-not-found]

        load_target = resume_adapter_dir or local_model_ref
        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=load_target,
            max_seq_length=max_seq_len,
            dtype=torch_dtype,
            load_in_4bit=load_in_4bit,
            trust_remote_code=trust_remote,
        )
        arch_mod_reports = _apply_arch_mods_if_configured(model, tokenizer, arch_mods_list)
        if not resume_adapter_dir:
            target_modules = select_lora_target_modules(
                model,
                candidate_leaves=candidate_leaves,
                exclude_vision=True,
                exclude_routers=True,
                exclude_expanded_blocks=True,
                exclude_arch_mod_modules=True,
            )
            model = FastLanguageModel.get_peft_model(
                model,
                r=lora_rank,
                lora_alpha=lora_alpha,
                lora_dropout=0.0,
                target_modules=target_modules,
                use_rslora=use_rslora,
                use_gradient_checkpointing="unsloth",
                random_state=42,
            )
        engine_used = "unsloth"
    else:
        from peft import (  # type: ignore[import-not-found]
            LoraConfig,
            PeftModel,
            get_peft_model,
            prepare_model_for_kbit_training,
        )
        from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore[import-not-found]

        tokenizer = AutoTokenizer.from_pretrained(local_model_ref, trust_remote_code=trust_remote)
        load_kwargs: dict[str, Any] = {
            "trust_remote_code": trust_remote,
            "device_map": "auto" if cuda_ok else None,
        }
        if load_in_4bit and cuda_ok:
            from transformers import BitsAndBytesConfig  # type: ignore[import-not-found]

            load_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch_dtype,
            )
        else:
            load_kwargs["torch_dtype"] = torch_dtype

        try:
            base_model = AutoModelForCausalLM.from_pretrained(local_model_ref, **load_kwargs)
        except ValueError as exc:
            try:
                from transformers import AutoModelForImageTextToText  # type: ignore[import-not-found]
            except ImportError:
                raise exc from None
            print(
                f"[grpo_step] AutoModelForCausalLM failed ({exc}); "
                "retrying with AutoModelForImageTextToText.",
                file=sys.stderr,
            )
            base_model = AutoModelForImageTextToText.from_pretrained(local_model_ref, **load_kwargs)

        if load_in_4bit and cuda_ok:
            base_model = prepare_model_for_kbit_training(base_model)

        # Phase 2: Apply arch_mods structure strictly BEFORE PEFT attach/resume!
        arch_mod_reports = _apply_arch_mods_if_configured(base_model, tokenizer, arch_mods_list)

        # Phase 3: Attach or resume PEFT LoRA.
        target_modules = select_lora_target_modules(
            base_model,
            candidate_leaves=candidate_leaves,
            exclude_vision=True,
            exclude_routers=True,
            exclude_expanded_blocks=True,
            exclude_arch_mod_modules=True,
        )
        lora_cfg = LoraConfig(
            r=lora_rank,
            lora_alpha=lora_alpha,
            lora_dropout=0.0,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=target_modules,
            use_rslora=use_rslora,
        )
        if resume_adapter_dir:
            model = PeftModel.from_pretrained(base_model, resume_adapter_dir, is_trainable=True)
        else:
            model = get_peft_model(base_model, lora_cfg)

        if dual_opsd_enabled and hasattr(model, "add_adapter"):
            teacher_dir = (
                Path(resume_adapter_dir) / "teacher" if resume_adapter_dir else None
            )
            if teacher_dir is not None and teacher_dir.is_dir() and hasattr(model, "load_adapter"):
                model.load_adapter(str(teacher_dir), adapter_name="teacher", is_trainable=True)
            else:
                model.add_adapter("teacher", lora_cfg)
            if hasattr(model, "set_adapter"):
                model.set_adapter("default")

        # Phase 4 & 5: Restore arch-mod trainability and fail-closed arch-mod weights on resume.
        if has_enabled_arch_mods or has_resume_arch_state:
            from obf_re_rl.cloud.arch_mods.state import (
                ensure_arch_mod_params_trainable,
                load_arch_mod_state,
            )

            ensure_arch_mod_params_trainable(model)
            if resume_adapter_dir and (Path(resume_adapter_dir) / "arch_mods_manifest.json").is_file():
                load_arch_mod_state(model, Path(resume_adapter_dir))
                ensure_arch_mod_params_trainable(model)

        engine_used = "peft"

    # Phase 6: Configure MoE aux loss always; freeze routers STRICTLY ONLY if freeze_routers is True!
    configure_moe_aux_loss(model, aux_loss_coef=aux_loss_coef)
    if freeze_routers:
        freeze_moe_router_params(model, aux_loss_coef=aux_loss_coef)

    if tokenizer.pad_token is None and tokenizer.eos_token is not None:
        tokenizer.pad_token = tokenizer.eos_token

    return model, tokenizer, torch_dtype, engine_used, dtype_name == "float16", arch_mod_reports


def run_grpo_training(
    batch: dict[str, Any],
    args: argparse.Namespace,
    out_dir: Path,
) -> dict[str, Any]:
    import torch  # type: ignore[import-not-found]

    t0 = time.perf_counter()
    validate_batch_split_guard(batch)
    samples = list(batch.get("samples") or [])
    if not samples:
        raise ValueError("RolloutBatch contains zero samples.")

    rl_cfg = resolve_rl_hyperparams(batch, args)
    scale_by_std = rl_cfg["algorithm"] != "dr_grpo" and rl_cfg["length_norm_mode"] != "dr_grpo"
    trigrpo_credits: list[dict[str, Any]] | None = None
    if rl_cfg["trigrpo_enabled"]:
        trigrpo_credits = compute_trigrpo_advantages(
            samples,
            scale_by_std=scale_by_std,
            sibling_weight=rl_cfg["trigrpo_sibling_weight"],
            alpha_prog=rl_cfg["trigrpo_alpha_prog"],
            alpha_reg=rl_cfg["trigrpo_alpha_reg"],
            failing_ceiling=rl_cfg["trigrpo_failing_ceiling"],
        )
        advantages = [float(c["root_advantage"]) for c in trigrpo_credits]
    else:
        advantages = compute_group_advantages(samples, scale_by_std=scale_by_std)
    mean_reward = sum(float(s["reward"]) for s in samples) / len(samples)

    dropped_zero_var = 0
    opsd_cliff_samples: list[dict[str, Any]] = []
    if rl_cfg["filter_zero_variance_groups"]:
        if rl_cfg["dual_opsd_enabled"]:
            samples, advantages, opsd_cliff_samples, dropped_zero_var = (
                partition_zero_variance_for_hdpo(
                    samples,
                    advantages,
                    batch_split=batch.get("split"),
                )
            )
            if trigrpo_credits is not None:
                kept_ids = {id(s) for s in samples}
                trigrpo_credits = [
                    c for s, c in zip(batch.get("samples") or [], trigrpo_credits, strict=True)
                    if id(s) in kept_ids
                ]
        else:
            orig_samples = list(samples)
            samples, advantages, dropped_zero_var = filter_zero_variance_groups(samples, advantages)
            if trigrpo_credits is not None:
                kept_ids = {id(s) for s in samples}
                trigrpo_credits = [
                    c for s, c in zip(orig_samples, trigrpo_credits, strict=True)
                    if id(s) in kept_ids
                ]

    model_cfg = dict(batch["model"])
    arch_mods = list(model_cfg.get("arch_mods") or [])
    resume_dir: str | None = model_cfg.get("lora_adapter_path")
    if args.adapter_archive:
        resume_dir = _extract_archive_if_present(
            args.adapter_archive,
            out_dir.parent / "_resume_adapter",
        )

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    (
        model,
        tokenizer,
        _dtype,
        engine_used,
        use_fp16_scaler,
        arch_mod_reports,
    ) = _load_trainable_model(
        model_cfg=model_cfg,
        batch=batch,
        resume_adapter_dir=resume_dir,
        trainer_engine=args.trainer_engine,
        freeze_routers=rl_cfg["freeze_routers"],
        aux_loss_coef=rl_cfg["aux_loss_coef"],
        arch_mods=arch_mods,
        use_rslora=rl_cfg["use_rslora"],
        dual_opsd_enabled=rl_cfg["dual_opsd_enabled"],
    )

    frozen_router_names: list[str] = []
    if rl_cfg["freeze_routers"]:
        frozen_router_names = freeze_moe_router_params(model, aux_loss_coef=rl_cfg["aux_loss_coef"])

    model.train()

    lr = float(batch.get("learning_rate", 1e-5))
    kl_coef = float(batch.get("kl_coef", 0.04))
    max_seq_len = int(model_cfg.get("max_model_len", 8192))

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    no_decay_ids = _collect_no_weight_decay_param_ids(trainable_params, model=model)
    optimizer, optim_name = _build_optimizer(
        trainable_params,
        lr=lr,
        use_cuda=torch.cuda.is_available(),
        model=model,
        weight_decay=rl_cfg["weight_decay"],
    )
    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=use_fp16_scaler and torch.cuda.is_available(),
    )

    device = next(model.parameters()).device
    chunk_size = rl_cfg["chunk_size_tokens"]
    mask_tool = rl_cfg["mask_tool_tokens"]
    fp32_head = rl_cfg["fp32_lm_head"]
    has_ref_base = hasattr(model, "disable_adapter") or _has_arch_mod_markers(model)
    fair_cast_enabled = bool(rl_cfg["fair_cast"])
    fair_cast_step_seed = int(batch.get("step", 0)) * 9973
    fair_cast_ef_map: dict[str, Any] = {}

    suffice_map: dict[tuple[int, int, int], float] = {}
    if float(rl_cfg["suffice_coef"]) > 0.0:
        suffice_map = compute_suffice_rewards(
            model,
            tokenizer,
            samples,
            max_seq_len=max_seq_len,
            chunk_size=chunk_size,
            fp32_lm_head=fp32_head,
            mask_tool_tokens=mask_tool,
        )

    episodes: list[list[dict[str, Any]]] = []
    all_segments_count = 0
    for sample_idx, (sample, adv) in enumerate(zip(samples, advantages, strict=True)):
        expanded = expand_trajectory_segments(
            tokenizer,
            sample,
            max_seq_len=max_seq_len,
            mask_tool_tokens=mask_tool,
            segment_weighting=rl_cfg["segment_weighting"],
        )
        if not expanded:
            continue

        sample_meta = sample.get("metadata") or {}
        raw_rollout_lps = sample_meta.get("rollout_logprobs")
        rb = sample.get("reward_breakdown")
        is_positive = (
            bool(rb.get("sla_passed"))
            if isinstance(rb, Mapping) and "sla_passed" in rb
            else float(sample["reward"]) > 0.0
        )
        aux_targets_raw = sample_meta.get("aux_verifier_targets")
        credit = trigrpo_credits[sample_idx] if trigrpo_credits is not None else None

        ep_items: list[dict[str, Any]] = []
        for seg in expanded:
            full_ids = torch.tensor([seg["input_ids"]], dtype=torch.long, device=device)
            action_mask = torch.tensor([seg["action_mask"]], dtype=torch.long, device=device)
            shift_mask = action_mask[:, 1:]
            seq_l = int(shift_mask.shape[-1])

            with torch.no_grad():
                fc_ctx = (
                    FairCastServedCopyContext(model, seed=fair_cast_step_seed, error_feedback_map=fair_cast_ef_map)
                    if fair_cast_enabled
                    else contextlib.nullcontext()
                )
                with fc_ctx:
                    old_lp = chunked_masked_token_logprobs(
                        model,
                        full_ids,
                        action_mask,
                        chunk_size=chunk_size,
                        fp32_lm_head=fp32_head,
                    ).detach()
                if kl_coef > 0.0 and has_ref_base:
                    with _disable_adapters_and_arch_mods(model):
                        ref_lp = chunked_masked_token_logprobs(
                            model,
                            full_ids,
                            action_mask,
                            chunk_size=chunk_size,
                            fp32_lm_head=fp32_head,
                        ).detach()
                else:
                    ref_lp = old_lp.clone()

            if credit is not None:
                adv_obj: float | Any = build_trigrpo_token_advantages(
                    seq_l,
                    shift_mask,
                    seg["turn_token_spans"],
                    credit,
                    device=device,
                )
            else:
                adv_obj = float(adv)

            if float(rl_cfg["suffice_coef"]) > 0.0:
                seg_idx_val = int(seg["segment_index"])
                for (s_i, sg_i, t_i), s_adv in suffice_map.items():
                    if s_i == sample_idx and sg_i == seg_idx_val:
                        if not isinstance(adv_obj, torch.Tensor):
                            adv_obj = torch.full(
                                (1, seq_l), float(adv_obj), dtype=torch.float32, device=device
                            )
                        adv_obj = apply_suffice_to_token_advantages(
                            adv_obj,
                            seg["turn_token_spans"],
                            shift_mask,
                            target_turn_index=t_i,
                            suffice_adv=s_adv,
                            suffice_coef=float(rl_cfg["suffice_coef"]),
                        )

            seg_rollout_lp = None
            if isinstance(raw_rollout_lps, list):
                if len(raw_rollout_lps) == seq_l and not isinstance(raw_rollout_lps[0], list):
                    seg_rollout_lp = torch.tensor(
                        [raw_rollout_lps], dtype=torch.float32, device=device
                    )
                elif seg["segment_index"] < len(raw_rollout_lps):
                    cand_rlp = raw_rollout_lps[seg["segment_index"]]
                    if isinstance(cand_rlp, list) and len(cand_rlp) == seq_l:
                        seg_rollout_lp = torch.tensor(
                            [cand_rlp], dtype=torch.float32, device=device
                        )

            ep_items.append(
                {
                    "input_ids": full_ids,
                    "action_mask": action_mask,
                    "shift_mask": shift_mask,
                    "advantage": adv_obj,
                    "old_lp": old_lp,
                    "ref_lp": ref_lp,
                    "rollout_lp": seg_rollout_lp,
                    "segment_weight": float(seg["segment_weight"]),
                    "segment_index": int(seg["segment_index"]),
                    "active_tokens": int(seg["active_tokens"]),
                    "prefix_tokens": int(seg["prefix_tokens"]),
                    "episode_active_tokens": int(seg["episode_active_tokens"]),
                    "is_positive": is_positive,
                    "aux_targets": aux_targets_raw,
                }
            )
            all_segments_count += 1
        if ep_items:
            episodes.append(ep_items)

    grad_accum = max(1, int(args.grad_accum_steps))
    total_loss = 0.0
    total_kl = 0.0
    total_active_tokens = 0.0
    total_updates = 0
    optimizer_steps = 0

    if episodes:
        max_comp_len = max(
            int(seg["shift_mask"].sum().item()) for ep in episodes for seg in ep
        )
        want_aux_head = (
            float(rl_cfg["aux_value_loss_coef"]) > 0.0
            and _find_aux_verifier_head(model) is not None
        )

        def _segment_loss_fn(item: dict[str, Any]) -> tuple[Any, dict[str, float]]:
            fc_ctx = (
                FairCastServedCopyContext(
                    model,
                    seed=fair_cast_step_seed,
                    error_feedback_map=fair_cast_ef_map,
                )
                if fair_cast_enabled
                else contextlib.nullcontext()
            )
            with fc_ctx:
                lp_out = chunked_masked_token_logprobs(
                    model,
                    item["input_ids"],
                    item["action_mask"],
                    chunk_size=chunk_size,
                    fp32_lm_head=fp32_head,
                    return_last_hidden=want_aux_head,
                )
            if want_aux_head:
                new_lp, last_hidden = lp_out
            else:
                new_lp, last_hidden = lp_out, None

            pos_mask = (
                torch.tensor([1.0 if item["is_positive"] else 0.0], device=device)
                if float(rl_cfg["pos_nll_coef"]) > 0.0
                else None
            )
            seg_loss, stats = compute_rl_policy_loss(
                new_lp=new_lp,
                old_lp=item["old_lp"],
                ref_lp=item["ref_lp"],
                action_mask=item["shift_mask"],
                advantage=item["advantage"],
                algorithm=rl_cfg["algorithm"],
                importance_sampling_level=rl_cfg["importance_sampling_level"],
                eps_low=rl_cfg["eps_low"],
                eps_high=rl_cfg["eps_high"],
                kl_coef=kl_coef,
                length_norm_mode=rl_cfg["length_norm_mode"],
                max_completion_len=max_comp_len,
                sapo_tau_pos=rl_cfg["sapo_tau_pos"],
                sapo_tau_neg=rl_cfg["sapo_tau_neg"],
                rollout_lp=item["rollout_lp"],
                tis_clip_max=rl_cfg["tis_clip_max"],
                positive_mask=pos_mask,
                pos_nll_coef=rl_cfg["pos_nll_coef"],
            )
            if want_aux_head and last_hidden is not None and item.get("aux_targets") is not None:
                aux_loss, _aux_m = compute_aux_value_loss(
                    model,
                    last_hidden,
                    [item["aux_targets"]],
                    loss_coef=float(rl_cfg["aux_value_loss_coef"]),
                    detach_hidden=bool(rl_cfg["aux_value_detach_hidden"]),
                )
                seg_loss = seg_loss + aux_loss
            return seg_loss, stats

        step_summary = run_episode_grouped_rl_step(
            episodes,
            _segment_loss_fn,
            optimizer,
            trainable_params,
            grad_accum=grad_accum,
            max_grad_norm=float(args.max_grad_norm),
            scaler=scaler,
            epochs=max(1, int(args.epochs)),
        )
        total_loss = step_summary["total_loss"]
        total_kl = step_summary["total_kl"]
        total_active_tokens = step_summary["total_active_tokens"]
        total_updates = int(step_summary["total_episodes"])
        optimizer_steps = int(step_summary["optimizer_steps"])

    dual_opsd_student_kl_sum = 0.0
    dual_opsd_teacher_kl_sum = 0.0
    dual_opsd_steps = 0
    if rl_cfg["dual_opsd_enabled"]:
        seen_opsd_ids: set[int] = set()
        opsd_candidates: list[dict[str, Any]] = []
        for cand in [*opsd_cliff_samples, *samples]:
            if cand.get("privileged_reference_c") and id(cand) not in seen_opsd_ids:
                assert_privileged_split_is_train(cand, batch_split=batch.get("split"))
                seen_opsd_ids.add(id(cand))
                opsd_candidates.append(cand)

        if opsd_candidates and hasattr(model, "set_adapter"):
            # Build a teacher-only optimizer over teacher LoRA parameters.
            model.set_adapter("teacher")
            teacher_params = [
                p for name, p in model.named_parameters() if p.requires_grad and "teacher" in name
            ]
            teacher_opt = (
                _build_optimizer(
                    teacher_params,
                    lr=rl_cfg["dual_opsd_teacher_lr"],
                    use_cuda=torch.cuda.is_available(),
                    model=model,
                    weight_decay=rl_cfg["weight_decay"],
                )[0]
                if teacher_params
                else None
            )
            model.set_adapter("default")

            class _AdapterView:
                def __init__(self, base_peft: Any, adapter_name: str) -> None:
                    self._peft = base_peft
                    self._adapter = adapter_name

                def __getattr__(self, item: str) -> Any:
                    return getattr(self._peft, item)

                def __call__(self, *call_args: Any, **call_kwargs: Any) -> Any:
                    self._peft.set_adapter(self._adapter)
                    return self._peft(*call_args, **call_kwargs)

            student_view = _AdapterView(model, "default")
            teacher_view = _AdapterView(model, "teacher")
            n_opsd = len(opsd_candidates)
            optimizer.zero_grad(set_to_none=True)
            if teacher_opt is not None:
                teacher_opt.zero_grad(set_to_none=True)

            for cand in opsd_candidates:
                ref_c = str(cand["privileged_reference_c"])
                priv_msg = {
                    "role": "user",
                    "content": f"<privileged_reference_c>\n{ref_c}\n</privileged_reference_c>",
                    "is_assistant": False,
                }
                if cand.get("turns"):
                    teacher_sample = dict(cand)
                    teacher_sample["turns"] = [priv_msg, *list(cand["turns"])]
                else:
                    teacher_sample = dict(cand)
                    teacher_sample["messages"] = [
                        {"role": "user", "content": priv_msg["content"]},
                        *list(cand.get("messages") or []),
                    ]

                s_ids_l, s_mask_l = build_multiturn_tokens_and_mask(
                    tokenizer, cand, max_seq_len=max_seq_len, mask_tool_tokens=mask_tool
                )
                t_ids_l, t_mask_l = build_multiturn_tokens_and_mask(
                    tokenizer, teacher_sample, max_seq_len=max_seq_len, mask_tool_tokens=mask_tool
                )
                if sum(s_mask_l[1:]) == 0 or sum(s_mask_l[1:]) != sum(t_mask_l[1:]):
                    continue
                s_ids_t = torch.tensor([s_ids_l], dtype=torch.long, device=device)
                s_mask_t = torch.tensor([s_mask_l], dtype=torch.long, device=device)
                t_ids_t = torch.tensor([t_ids_l], dtype=torch.long, device=device)
                t_mask_t = torch.tensor([t_mask_l], dtype=torch.long, device=device)

                model.set_adapter("teacher")
                teacher_chunks, n_t = _extract_active_logit_chunks(
                    teacher_view, t_ids_t, t_mask_t, chunk_size=chunk_size, fp32_lm_head=fp32_head, no_grad=True
                )
                model.set_adapter("default")
                student_chunks, n_s = _extract_active_logit_chunks(
                    student_view, s_ids_t, s_mask_t, chunk_size=chunk_size, fp32_lm_head=fp32_head, no_grad=False
                )
                if n_s > 0 and n_s == n_t:
                    s_kl = None
                    for tc, sc in zip(teacher_chunks, student_chunks, strict=True):
                        c_l = bregman_topk_kl_from_logits(
                            tc,
                            sc,
                            topk=rl_cfg["dual_opsd_topk"],
                            tau=rl_cfg["dual_opsd_tau"],
                            kl_cap=rl_cfg["dual_opsd_kl_cap"],
                            direction="forward",
                        )
                        term = c_l * (float(sc.shape[0]) / float(n_s))
                        s_kl = term if s_kl is None else (s_kl + term)
                    assert s_kl is not None
                    scaler.scale((s_kl * float(rl_cfg["dual_opsd_coef"])) / float(n_opsd)).backward()
                    dual_opsd_student_kl_sum += float(s_kl.detach().item())

                if teacher_opt is not None:
                    model.set_adapter("default")
                    s_det_chunks, n_s2 = _extract_active_logit_chunks(
                        student_view, s_ids_t, s_mask_t, chunk_size=chunk_size, fp32_lm_head=fp32_head, no_grad=True
                    )
                    model.set_adapter("teacher")
                    t_live_chunks, n_t2 = _extract_active_logit_chunks(
                        teacher_view, t_ids_t, t_mask_t, chunk_size=chunk_size, fp32_lm_head=fp32_head, no_grad=False
                    )
                    if n_t2 > 0 and n_t2 == n_s2:
                        t_kl = None
                        for tc, sc in zip(t_live_chunks, s_det_chunks, strict=True):
                            c_l = bregman_topk_kl_from_logits(
                                tc,
                                sc,
                                topk=rl_cfg["dual_opsd_topk"],
                                tau=rl_cfg["dual_opsd_tau"],
                                kl_cap=rl_cfg["dual_opsd_kl_cap"],
                                direction="reverse",
                            )
                            term = c_l * (float(tc.shape[0]) / float(n_t2))
                            t_kl = term if t_kl is None else (t_kl + term)
                        assert t_kl is not None
                        scaler.scale(t_kl / float(n_opsd)).backward()
                        dual_opsd_teacher_kl_sum += float(t_kl.detach().item())
                dual_opsd_steps += 1

            if dual_opsd_steps > 0:
                model.set_adapter("default")
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(trainable_params, float(args.max_grad_norm))
                scaler.step(optimizer)
                if teacher_opt is not None:
                    model.set_adapter("teacher")
                    scaler.unscale_(teacher_opt)
                    torch.nn.utils.clip_grad_norm_(teacher_params, float(args.max_grad_norm))
                    scaler.step(teacher_opt)
                    teacher_opt.zero_grad(set_to_none=True)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                model.set_adapter("default")

    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(out_dir))
    tokenizer.save_pretrained(str(out_dir))
    _save_arch_mod_artifacts(
        out_dir,
        arch_mods,
        arch_mod_reports,
        model=model,
        tokenizer=tokenizer,
    )

    merged_export_meta: dict[str, Any] | None = None
    if rl_cfg["merged_export_dir"]:
        from obf_re_rl.cloud.arch_mods.state import export_vllm_merged_checkpoint

        merged_export_meta = export_vllm_merged_checkpoint(
            model,
            tokenizer,
            Path(rl_cfg["merged_export_dir"]),
            fair_cast=fair_cast_enabled,
            fair_cast_seed=fair_cast_step_seed,
        )

    if batch.get("hall_of_fame_snapshot") and args.hof_dir:
        hof_target = Path(args.hof_dir) / f"{batch['role']}_step_{batch['step']}"
        if hof_target.exists():
            shutil.rmtree(hof_target)
        shutil.copytree(out_dir, hof_target)

    if args.archive_output:
        _package_directory(out_dir, Path(args.archive_output))

    peak_vram = (
        round(torch.cuda.max_memory_allocated() / (1024**3), 3)
        if torch.cuda.is_available()
        else 0.0
    )
    wall_sec = round(time.perf_counter() - t0, 3)

    adv_mean = sum(advantages) / len(advantages) if advantages else 0.0
    adv_std = (
        math.sqrt(sum((a - adv_mean) ** 2 for a in advantages) / len(advantages))
        if advantages
        else 0.0
    )

    result_metadata: dict[str, Any] = {
        "segment_weighting": rl_cfg["segment_weighting"],
        "fp32_lm_head": fp32_head,
        "fair_cast": fair_cast_enabled,
        "use_rslora": rl_cfg["use_rslora"],
    }
    if merged_export_meta is not None:
        result_metadata["merged_export"] = merged_export_meta

    return {
        "batch_id": str(batch["batch_id"]),
        "step": int(batch["step"]),
        "role": str(batch["role"]),
        "trainer_backend": str(batch.get("trainer_backend", "colab_grpo")),
        "algorithm": rl_cfg["algorithm"],
        "importance_sampling_level": rl_cfg["importance_sampling_level"],
        "eps_low": rl_cfg["eps_low"],
        "eps_high": rl_cfg["eps_high"],
        "freeze_routers": rl_cfg["freeze_routers"],
        "aux_loss_coef": rl_cfg["aux_loss_coef"],
        "loss": round(total_loss / max(total_updates, 1), 6),
        "kl_divergence": round(total_kl / max(total_updates, 1), 6),
        "mean_reward": round(mean_reward, 6),
        "checkpoint_path": str(out_dir),
        "peak_vram_gb": peak_vram,
        "wall_time_sec": wall_sec,
        "estimated_cu_used": 0.0,
        "arch_mod_reports": arch_mod_reports,
        "metrics": {
            "num_samples": float(len(episodes)),
            "num_segments": float(all_segments_count),
            "optimizer_steps": float(optimizer_steps),
            "dropped_zero_variance_samples": float(dropped_zero_var),
            "opsd_cliff_samples": float(len(opsd_cliff_samples)),
            "dual_opsd_steps": float(dual_opsd_steps),
            "dual_opsd_student_kl": round(
                dual_opsd_student_kl_sum / max(dual_opsd_steps, 1), 6
            ),
            "dual_opsd_teacher_kl": round(
                dual_opsd_teacher_kl_sum / max(dual_opsd_steps, 1), 6
            ),
            "active_assistant_tokens": float(total_active_tokens),
            "frozen_router_param_count": float(len(frozen_router_names)),
            "no_weight_decay_param_count": float(len(no_decay_ids)),
            "advantage_std": round(adv_std, 6),
            "chunk_size_tokens": float(chunk_size),
            "engine_unsloth": 1.0 if engine_used == "unsloth" else 0.0,
            "optimizer_8bit": 1.0 if optim_name == "adamw_8bit" else 0.0,
        },
        "error": None,
        "metadata": result_metadata,
    }


def run_dry(batch: dict[str, Any], args: argparse.Namespace, out_dir: Path) -> dict[str, Any]:
    validate_batch_split_guard(batch)
    samples = list(batch.get("samples") or [])
    rl_cfg = resolve_rl_hyperparams(batch, args)
    scale_by_std = rl_cfg["algorithm"] != "dr_grpo" and rl_cfg["length_norm_mode"] != "dr_grpo"
    advantages = compute_group_advantages(samples, scale_by_std=scale_by_std)
    mean_reward = (
        sum(float(s["reward"]) for s in samples) / len(samples) if samples else 0.0
    )

    dropped_zero_var = 0
    kept_samples = samples
    kept_advs = advantages
    if rl_cfg["filter_zero_variance_groups"]:
        kept_samples, kept_advs, dropped_zero_var = filter_zero_variance_groups(samples, advantages)

    model_cfg = dict(batch.get("model") or {})
    arch_mods = list(model_cfg.get("arch_mods") or [])
    dry_arch_reports: list[dict[str, Any]] = [
        {
            "name": str(m.get("name", "")),
            "applied": bool(m.get("enabled", True)),
            "added_params": 0,
            "trainable_params": 0,
            "identity_verified": bool(m.get("enabled", True)),
            "details": {"dry_run": True, "params": dict(m.get("params") or {})},
        }
        for m in arch_mods
    ]

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "adapter_config.json").write_text(
        json.dumps(
            {
                "dry_run": True,
                "base_model_name_or_path": model_cfg.get("model_id", ""),
                "r": batch.get("lora_rank", 16),
                "lora_alpha": batch.get("lora_alpha", 32),
                "algorithm": rl_cfg["algorithm"],
                "importance_sampling_level": rl_cfg["importance_sampling_level"],
                "eps_low": rl_cfg["eps_low"],
                "eps_high": rl_cfg["eps_high"],
                "freeze_routers": rl_cfg["freeze_routers"],
                "aux_loss_coef": rl_cfg["aux_loss_coef"],
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    _save_arch_mod_artifacts(out_dir, arch_mods, dry_arch_reports, model=None)

    if batch.get("hall_of_fame_snapshot") and args.hof_dir:
        hof_target = Path(args.hof_dir) / f"{batch['role']}_step_{batch['step']}"
        if hof_target.exists():
            shutil.rmtree(hof_target)
        shutil.copytree(out_dir, hof_target)
    if args.archive_output:
        _package_directory(out_dir, Path(args.archive_output))

    return {
        "batch_id": str(batch["batch_id"]),
        "step": int(batch["step"]),
        "role": str(batch["role"]),
        "trainer_backend": str(batch.get("trainer_backend", "colab_grpo")),
        "algorithm": rl_cfg["algorithm"],
        "importance_sampling_level": rl_cfg["importance_sampling_level"],
        "eps_low": rl_cfg["eps_low"],
        "eps_high": rl_cfg["eps_high"],
        "freeze_routers": rl_cfg["freeze_routers"],
        "aux_loss_coef": rl_cfg["aux_loss_coef"],
        "loss": 0.0,
        "kl_divergence": 0.0,
        "mean_reward": round(mean_reward, 6),
        "checkpoint_path": str(out_dir),
        "peak_vram_gb": 0.0,
        "wall_time_sec": 0.01,
        "estimated_cu_used": 0.0,
        "arch_mod_reports": dry_arch_reports,
        "metrics": {
            "num_samples": float(len(kept_samples)),
            "dropped_zero_variance_samples": float(dropped_zero_var),
            "mean_abs_advantage": round(
                sum(abs(a) for a in kept_advs) / max(len(kept_advs), 1), 6
            ),
            "chunk_size_tokens": float(rl_cfg["chunk_size_tokens"]),
            "dry_run": 1.0,
        },
        "error": None,
    }


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    _bootstrap_arch_mods_import(args.arch_mods_archive or None)
    if not args.batch:
        raise ValueError("--batch (or OBF_RE_RL_BATCH_PATH) is required.")
    batch = json.loads(Path(args.batch).read_text(encoding="utf-8"))
    validate_batch_split_guard(batch)
    out_dir = Path(
        args.output_dir
        or batch.get("output_checkpoint_dir")
        or f"/content/checkpoints/{batch['role']}_step_{batch['step']}"
    )

    if args.dry_run:
        result = run_dry(batch, args, out_dir)
    else:
        result = run_grpo_training(batch, args, out_dir)

    rendered = json.dumps(result, indent=2) + "\n"
    if args.output_result:
        res_path = Path(args.output_result)
        res_path.parent.mkdir(parents=True, exist_ok=True)
        res_path.write_text(rendered, encoding="utf-8")
    print(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
