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
import time
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

_TOOL_RESPONSE_SPAN_RE = re.compile(
    r"<tool_response\b[^>]*>.*?</tool_response>",
    re.DOTALL | re.IGNORECASE,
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
) -> list[str]:
    """Select PEFT-safe LoRA ``target_modules`` on text-only AND multimodal/VLM models.

    On multimodal/VLM models like ``google/gemma-4-26B-A4B-it``, vision-tower layers
    use ``Gemma4ClippableLinear`` wrappers named ``q_proj``/``k_proj``/``v_proj``/``o_proj``.
    Passing bare leaf names to PEFT crashes with ``ValueError: Target module
    Gemma4ClippableLinear is not supported``.

    When every matching leaf in ``model`` is a clean, non-excluded linear layer,
    returns the concise leaf-name list (optimal for PEFT & Unsloth). Whenever ANY
    matching leaf is an unsupported wrapper (e.g. ``*ClippableLinear``) or resides
    inside an excluded vision/audio/router/expanded subtree, returns the exact full
    dotted module names of ONLY the supported language-model linear modules.
    """
    leaves = tuple(candidate_leaves) if candidate_leaves is not None else DEFAULT_LORA_TARGET_LEAVES
    leaf_set = set(leaves)

    expanded_prefixes: tuple[str, ...] = ()
    if exclude_expanded_blocks:
        expanded_prefixes = tuple(
            f"{mname}."
            for mname, m in model.named_modules()
            if mname and getattr(m, "_obf_re_rl_expanded_block", False)
        )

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

        in_expanded = bool(
            expanded_prefixes
            and any(mod_name.startswith(pref) or f"{mod_name}." == pref for pref in expanded_prefixes)
        )
        excluded = in_expanded or _is_excluded_lora_path(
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
            # If a non-excluded language wrapper (e.g. ClippableLinear) wraps an inner `.linear`,
            # record it as a fallback in case no direct nn.Linear matches exist.
            if not excluded and not supported:
                inner_lin = getattr(mod, "linear", None)
                if inner_lin is not None and _is_peft_supported_linear_module(inner_lin):
                    wrapper_inner_fallbacks.append(f"{mod_name}.linear")

    if not accepted_full and wrapper_inner_fallbacks:
        return wrapper_inner_fallbacks

    if not accepted_full:
        return list(leaves)

    if rejected_matching_leaf:
        # Must use exact full module paths so PEFT never matches rejected vision/ClippableLinear leaves!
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


def resolve_rl_hyperparams(
    batch: dict[str, Any],
    args: argparse.Namespace | None = None,
) -> dict[str, Any]:
    """Resolve effective GSPO/GRPO/DAPO/Dr.GRPO settings from batch + CLI overrides."""
    cli_algo = str(getattr(args, "algorithm", "") or "") if args is not None else ""
    algorithm = str(cli_algo or batch.get("algorithm") or "grpo").lower()

    cli_is_level = str(getattr(args, "importance_sampling_level", "") or "") if args is not None else ""
    batch_is_level = batch.get("importance_sampling_level")
    if cli_is_level:
        is_level = cli_is_level.lower()
    elif batch_is_level:
        is_level = str(batch_is_level).lower()
    else:
        is_level = "sequence" if algorithm == "gspo" else "token"

    is_sequence = algorithm == "gspo" or is_level == "sequence"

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
    }


def freeze_moe_router_params(model: Any, *, aux_loss_coef: float = 0.0) -> list[str]:
    """Freeze MoE router gate weights/biases and configure ``router_aux_loss_coef``."""
    frozen: list[str] = []
    for name, param in model.named_parameters():
        dotted = f".{name}"
        if "gate_proj" in name or "shared_domain_expert" in name:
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

    # Zero / configure auxiliary load-balancing loss on HF MoE configs.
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
    return frozen


def _apply_arch_mods_if_configured(
    model: Any,
    tokenizer: Any | None,
    arch_mods: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Apply configured ``ARCH_MOD_REGISTRY`` plugins before optimizer creation."""
    if not arch_mods:
        return []
    try:
        from obf_re_rl.cloud.arch_mods import apply_arch_mods

        reports = apply_arch_mods(model, tokenizer, arch_mods)
        return [r.model_dump(mode="json") for r in reports]
    except ImportError:
        # Standalone Colab fallback when running grpo_step.py outside the local package.
        return _apply_standalone_arch_mods(model, tokenizer, arch_mods)


def _apply_standalone_arch_mods(
    model: Any,
    tokenizer: Any | None,
    arch_mods: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Minimal standalone fallback for core arch mods on fresh Colab VMs."""
    reports: list[dict[str, Any]] = []
    for spec in arch_mods:
        name = str(spec.get("name", ""))
        if not spec.get("enabled", True):
            reports.append(
                {
                    "name": name,
                    "applied": False,
                    "added_params": 0,
                    "trainable_params": 0,
                    "identity_verified": False,
                    "details": {"skipped": True, "reason": "disabled"},
                }
            )
            continue
        params = dict(spec.get("params") or {})
        if name == "special_tokens_resize" and tokenizer is not None:
            tokens = [
                str(t)
                for t in params.get(
                    "tokens",
                    [
                        "<tool_call>",
                        "</tool_call>",
                        "<tool_response>",
                        "</tool_response>",
                        "<re_plan>",
                        "</re_plan>",
                        "<obf_pipeline>",
                        "</obf_pipeline>",
                    ],
                )
            ]
            old_n = len(tokenizer)
            added = int(tokenizer.add_special_tokens({"additional_special_tokens": tokens}))
            if added > 0 and hasattr(model, "resize_token_embeddings"):
                model.resize_token_embeddings(len(tokenizer), mean_resizing=True)
            reports.append(
                {
                    "name": name,
                    "applied": True,
                    "added_params": 0,
                    "trainable_params": sum(p.numel() for p in model.parameters() if p.requires_grad),
                    "identity_verified": True,
                    "details": {"old_vocab_size": old_n, "new_vocab_size": len(tokenizer), "standalone": True},
                }
            )
        elif name == "rope_yarn_scale":
            factor = float(params.get("factor", 2.0))
            scaling_type = str(params.get("scaling_type", "yarn"))
            cfg = getattr(model, "config", None)
            if cfg is not None:
                raw_orig = params.get("original_max_position_embeddings")
                orig = int(
                    raw_orig
                    if raw_orig is not None
                    else (getattr(cfg, "max_position_embeddings", 4096) or 4096)
                )
                cfg.rope_scaling = {
                    "type": scaling_type,
                    "rope_type": scaling_type,
                    "factor": factor,
                    "original_max_position_embeddings": orig,
                }
                if params.get("update_max_position_embeddings", True):
                    cfg.max_position_embeddings = int(round(orig * factor))
            reports.append(
                {
                    "name": name,
                    "applied": cfg is not None,
                    "added_params": 0,
                    "trainable_params": sum(p.numel() for p in model.parameters() if p.requires_grad),
                    "identity_verified": factor == 1.0,
                    "details": {"factor": factor, "scaling_type": scaling_type, "standalone": True},
                }
            )
        elif name == "moe_shared_expert_adapter":
            frozen = freeze_moe_router_params(model) if params.get("freeze_routers", True) else []
            reports.append(
                {
                    "name": name,
                    "applied": True,
                    "added_params": 0,
                    "trainable_params": sum(p.numel() for p in model.parameters() if p.requires_grad),
                    "identity_verified": True,
                    "details": {"frozen_router_params": frozen, "standalone": True},
                }
            )
        else:
            reports.append(
                {
                    "name": name,
                    "applied": False,
                    "added_params": 0,
                    "trainable_params": sum(p.numel() for p in model.parameters() if p.requires_grad),
                    "identity_verified": False,
                    "details": {"reason": "obf_re_rl.cloud.arch_mods unavailable in standalone mode"},
                }
            )
    return reports


def _save_arch_mod_artifacts(
    out_dir: Path,
    arch_mods: list[dict[str, Any]],
    arch_mod_reports: list[dict[str, Any]],
    model: Any | None = None,
) -> Path | None:
    """Persist ``arch_mods_manifest.json`` (and custom arch-mod state tensors when present)."""
    if not arch_mods and not arch_mod_reports:
        return None
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "arch_mods_manifest.json"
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

    # Persist trainable custom arch-mod parameters (e.g., shared_domain_expert / expanded blocks)
    # alongside PEFT adapter weights so modified checkpoints remain fully reproducible.
    if model is not None:
        try:
            import torch  # type: ignore[import-not-found]

            custom_state: dict[str, Any] = {}
            for name, param in model.named_parameters():
                if not param.requires_grad:
                    continue
                if "shared_domain_expert" in name or "_obf_re_rl_expanded" in name:
                    custom_state[name] = param.detach().cpu()
            for mod_name, mod in model.named_modules():
                if getattr(mod, "_obf_re_rl_expanded_block", False):
                    for pname, param in mod.named_parameters():
                        full_name = f"{mod_name}.{pname}" if mod_name else pname
                        custom_state[full_name] = param.detach().cpu()
            if custom_state:
                torch.save(custom_state, out_dir / "arch_mods_weights.pt")
        except Exception:
            pass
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
        choices=["", "grpo", "gspo", "dapo", "dr_grpo", "sapo", "sft", "dpo"],
        default=os.environ.get("OBF_RE_RL_ALGORITHM", ""),
        help="Override RL algorithm from RolloutBatch.",
    )
    parser.add_argument(
        "--importance-sampling-level",
        choices=["", "token", "sequence"],
        default=os.environ.get("OBF_RE_RL_IS_LEVEL", ""),
        help="Importance sampling granularity (token for GRPO, sequence for GSPO).",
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
        help="Gradient accumulation steps.",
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
        help="Lower IS ratio clip bound (GSPO default: 3e-4; GRPO default: 0.2).",
    )
    parser.add_argument(
        "--clip-eps-high",
        type=float,
        default=None,
        help="Upper IS ratio clip bound (GSPO default: 4e-4; GRPO default: 0.2).",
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
    """Tokenize ``text`` and return ``(token_ids, action_mask)`` masking ``<tool_response>``."""
    if not text:
        return [], []
    if not is_assistant:
        ids = list(tokenizer(text, add_special_tokens=False)["input_ids"])
        return ids, [0] * len(ids)

    if not mask_tool_tokens or "<tool_response" not in text.lower():
        ids = list(tokenizer(text, add_special_tokens=False)["input_ids"])
        return ids, [1] * len(ids)

    ids_out: list[int] = []
    mask_out: list[int] = []
    cursor = 0
    for match in _TOOL_RESPONSE_SPAN_RE.finditer(text):
        prefix = text[cursor : match.start()]
        if prefix:
            p_ids = list(tokenizer(prefix, add_special_tokens=False)["input_ids"])
            ids_out.extend(p_ids)
            mask_out.extend([1] * len(p_ids))
        tool_chunk = match.group(0)
        t_ids = list(tokenizer(tool_chunk, add_special_tokens=False)["input_ids"])
        ids_out.extend(t_ids)
        mask_out.extend([0] * len(t_ids))
        cursor = match.end()
    tail = text[cursor:]
    if tail:
        tail_ids = list(tokenizer(tail, add_special_tokens=False)["input_ids"])
        ids_out.extend(tail_ids)
        mask_out.extend([1] * len(tail_ids))
    return ids_out, mask_out


def build_multiturn_tokens_and_mask(
    tokenizer: Any,
    sample: dict[str, Any],
    *,
    max_seq_len: int = 8192,
    mask_tool_tokens: bool = True,
) -> tuple[list[int], list[int]]:
    """Build ``(input_ids, action_mask)`` masking prompts and ``<tool_response>`` tokens to 0.

    Supports:
        1. Structured multi-turn ``sample["turns"]`` (role == ``assistant`` -> 1;
           ``system`` / ``user`` / ``tool`` / ``tool_response`` -> 0).
        2. Single-turn ``messages`` + ``completion`` (prompt -> 0, completion -> 1,
           inline ``<tool_response>...</tool_response>`` -> 0).
        3. Explicit ``sample["assistant_token_mask"]`` or ``action_token_spans`` overrides.
    """
    turns = sample.get("turns") or []
    full_ids: list[int] = []
    mask: list[int] = []

    if turns:
        for turn in turns:
            role = str(turn.get("role", "user")).lower()
            content = str(turn.get("content", ""))
            is_asst = bool(turn.get("is_assistant", role == "assistant"))
            header = f"\n{role.upper()}:\n"
            h_ids = list(tokenizer(header, add_special_tokens=False)["input_ids"])
            full_ids.extend(h_ids)
            mask.extend([0] * len(h_ids))
            c_ids, c_mask = _tokenize_with_inline_tool_mask(
                tokenizer,
                content,
                is_assistant=is_asst,
                mask_tool_tokens=mask_tool_tokens,
            )
            full_ids.extend(c_ids)
            mask.extend(c_mask)
    else:
        prompt_str = _format_messages(tokenizer, sample.get("messages") or [])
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

    # Apply explicit assistant_token_mask or action_token_spans if aligned with sequence.
    explicit_mask = sample.get("assistant_token_mask")
    if isinstance(explicit_mask, list) and len(explicit_mask) == len(full_ids):
        mask = [1 if int(v) != 0 else 0 for v in explicit_mask]
    else:
        spans = sample.get("action_token_spans") or []
        if spans and full_ids:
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
        full_ids = full_ids[-max_seq_len:]
        mask = mask[-max_seq_len:]

    return full_ids, mask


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


def chunked_masked_token_logprobs(
    model: Any,
    input_ids: Any,
    action_mask: Any,
    *,
    chunk_size: int = 512,
) -> Any:
    """Compute per-token log-probs strictly on ``action_mask == 1`` tokens in ``chunk_size`` chunks.

    Avoids materializing full-sequence ``(B, T-1, V)`` FP32 logits (which spikes to
    32 GiB at 16K context on 248K-262K vocab models like Qwen3.5 / Gemma 4).

    Args:
        model: Causal LM (HF transformers, PEFT, Unsloth, or PyTorch ``nn.Module``).
        input_ids: ``LongTensor`` of shape ``(B, T)``.
        action_mask: Binary tensor of shape ``(B, T)`` where ``1`` marks assistant
            tokens and ``0`` marks prompt or ``<tool_response>`` tokens.
        chunk_size: Maximum number of active assistant tokens projected through
            ``lm_head`` per chunk (default ``512``).

    Returns:
        ``FloatTensor`` of shape ``(B, T - 1)`` aligned with ``input_ids[:, 1:]``
        where masked positions (``action_mask[:, 1:] == 0``) are exact ``0.0``
        with zero gradient contribution, and active positions match dense
        ``log_softmax`` to ``< 1e-6``.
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
        return torch.zeros((bsz, 0), dtype=torch.float32, device=input_ids.device)

    shift_labels = input_ids[:, 1:].reshape(-1)
    shift_mask = action_mask[:, 1:].bool().reshape(-1)
    active_idx = shift_mask.nonzero(as_tuple=False).squeeze(-1)
    n_total = bsz * (seq_len - 1)

    if active_idx.numel() == 0:
        return torch.zeros((bsz, seq_len - 1), dtype=torch.float32, device=input_ids.device)

    step = max(1, int(chunk_size))
    backbone, lm_head, softcap = _extract_backbone_and_lm_head(model)

    active_logprobs_chunks: list[Any] = []
    used_hidden_path = False

    if backbone is not None and lm_head is not None:
        try:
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
                hidden = None

            if hidden is not None and hidden.ndim == 3 and hidden.shape[:2] == (bsz, seq_len):
                shift_hidden = hidden[:, :-1, :].reshape(n_total, hidden.shape[-1])
                active_hidden = shift_hidden.index_select(0, active_idx)
                active_labels = shift_labels.index_select(0, active_idx)

                for start in range(0, active_hidden.shape[0], step):
                    end = min(start + step, active_hidden.shape[0])
                    h_chunk = active_hidden[start:end]
                    y_chunk = active_labels[start:end]
                    logits_chunk = lm_head(h_chunk).float()
                    if softcap is not None:
                        logits_chunk = softcap * torch.tanh(logits_chunk / softcap)
                    target_logits = logits_chunk.gather(-1, y_chunk.unsqueeze(-1)).squeeze(-1)
                    lse = torch.logsumexp(logits_chunk, dim=-1)
                    active_logprobs_chunks.append(target_logits - lse)
                used_hidden_path = True
        except Exception:
            active_logprobs_chunks = []
            used_hidden_path = False

    if not used_hidden_path:
        # Generic fallback for custom toy models without a separate backbone.forward():
        # never cast full-sequence logits to FP32 — only slice active positions in chunks!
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
    return flat_out.view(bsz, seq_len - 1)


def _completion_token_logprobs(
    model: Any,
    input_ids: Any,
    prompt_len: int,
    *,
    action_mask: Any | None = None,
    chunk_size: int = 512,
) -> Any:
    """Backward-compatible wrapper computing masked chunked log-probs over completion span."""
    import torch  # type: ignore[import-not-found]

    if action_mask is None:
        mask = torch.zeros_like(input_ids, dtype=torch.long)
        mask[:, max(prompt_len, 1) :] = 1
        all_lp = chunked_masked_token_logprobs(model, input_ids, mask, chunk_size=chunk_size)
        start_idx = max(prompt_len - 1, 0)
        return all_lp[:, start_idx:]
    return chunked_masked_token_logprobs(model, input_ids, action_mask, chunk_size=chunk_size)


# ---------------------------------------------------------------------------
# GSPO / GRPO / DAPO / Dr.GRPO / SAPO Policy Loss (Strictly Masked PG & KL)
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
) -> tuple[Any, dict[str, float]]:
    """Compute strictly masked policy gradient + k3 KL loss for GRPO/GSPO/DAPO/Dr.GRPO/SAPO.

    Args:
        new_lp: Current policy log-probs ``(B, L)`` or ``(L,)``.
        old_lp: Behavior/old policy log-probs ``(B, L)`` or ``(L,)``.
        ref_lp: Reference base policy log-probs ``(B, L)`` or ``(L,)``.
        action_mask: Binary mask ``(B, L)`` or ``(L,)`` aligned with ``new_lp``
            (``1`` = assistant action token; ``0`` = prompt / ``<tool_response>``).
        advantage: Scalar or ``(B,)`` group-relative advantage tensor.
        algorithm: ``"grpo" | "gspo" | "dapo" | "dr_grpo" | "sapo" | "sft" | "dpo"``.
        importance_sampling_level: ``"sequence"`` (GSPO) or ``"token"`` (GRPO).
        eps_low: Lower clip epsilon (defaults to ``3e-4`` for sequence/GSPO, ``0.2`` for token).
        eps_high: Upper clip epsilon (defaults to ``4e-4`` for sequence/GSPO, ``0.2`` for token).
        kl_coef: Weight on unbiased k3 KL divergence over active assistant tokens.
        length_norm_mode: ``"token"``, ``"dr_grpo"`` (constant length normalizer), or ``"sequence"``.
        max_completion_len: Constant denominator for ``dr_grpo`` length normalization.

    Returns:
        ``(total_loss, stats_dict)`` where ``action_mask == 0`` tokens contribute
        EXACTLY ``0`` to both policy gradient and KL divergence (and ``0`` gradient).
    """
    import torch  # type: ignore[import-not-found]

    if new_lp.ndim == 1:
        new_lp = new_lp.unsqueeze(0)
        old_lp = old_lp.unsqueeze(0)
        ref_lp = ref_lp.unsqueeze(0)
        action_mask = action_mask.unsqueeze(0)

    mask = (action_mask > 0).float()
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
        }

    algo = algorithm.lower()
    is_seq = algo == "gspo" or importance_sampling_level.lower() == "sequence"
    e_low = float(eps_low if eps_low is not None else (3e-4 if is_seq else 0.2))
    e_high = float(eps_high if eps_high is not None else (4e-4 if is_seq else 0.2))

    if isinstance(advantage, torch.Tensor):
        adv_t = advantage.to(device=new_lp.device, dtype=torch.float32)
        if adv_t.ndim == 0:
            adv_t = adv_t.expand(new_lp.shape[0])
    else:
        adv_t = torch.full(
            (new_lp.shape[0],),
            float(advantage),
            dtype=torch.float32,
            device=new_lp.device,
        )

    mask_bool = action_mask > 0
    mask = mask_bool.float()
    zeros = torch.zeros_like(new_lp, dtype=torch.float32)

    # Sanitize masked (action_mask == 0) positions via torch.where BEFORE any
    # subtraction, clamp, or exponentiation so NaN/+-inf at prompt or <tool_response>
    # tokens can never poison PG loss, KL divergence, or gradients (0.0 * inf == nan).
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
    kl_est = (kl_per_seq * valid_seq_mask).sum() / valid_seq_mask.sum().clamp(min=1.0)

    if algo == "sft":
        nll_per_seq = -safe_new_lp.sum(dim=-1) / active_per_seq.clamp(min=1.0)
        pg_loss = (nll_per_seq * valid_seq_mask).sum() / valid_seq_mask.sum().clamp(min=1.0)
        mean_ratio = 1.0
        clipped_frac = 0.0
    elif is_seq:
        # GSPO: sequence-level geometric mean IS ratio s_i(theta) = exp(mean_{t in M_i} log_ratio_t)
        seq_log_ratio = token_log_diff.sum(dim=-1) / active_per_seq.clamp(min=1.0)
        seq_ratio = torch.exp(torch.clamp(seq_log_ratio, min=-10.0, max=10.0))
        if algo == "sapo":
            tau = torch.where(adv_t >= 0, sapo_tau_pos, sapo_tau_neg)
            soft_gate = (4.0 / tau) * torch.sigmoid(tau * (seq_ratio - 1.0))
            pg_obj = soft_gate * adv_t * valid_seq_mask
            clipped_frac = 0.0
        else:
            seq_clipped = torch.clamp(seq_ratio, 1.0 - e_low, 1.0 + e_high)
            pg_obj = torch.minimum(seq_ratio * adv_t, seq_clipped * adv_t) * valid_seq_mask
            clipped_frac = float(
                (((seq_ratio < 1.0 - e_low) | (seq_ratio > 1.0 + e_high)) & (active_per_seq > 0))
                .float()
                .mean()
                .item()
            )
        pg_loss = -pg_obj.sum() / valid_seq_mask.sum().clamp(min=1.0)
        mean_ratio = float(
            ((seq_ratio * valid_seq_mask).sum() / valid_seq_mask.sum().clamp(min=1.0)).item()
        )
    else:
        # Token-level GRPO / DAPO / Dr.GRPO / SAPO
        ratio = torch.exp(token_log_diff)
        adv_col = adv_t.unsqueeze(-1)
        if algo == "sapo":
            tau = torch.where(adv_col >= 0, sapo_tau_pos, sapo_tau_neg)
            pg_tok = torch.where(
                mask_bool,
                (4.0 / tau) * torch.sigmoid(tau * (ratio - 1.0)) * adv_col,
                zeros,
            )
            clipped_frac = 0.0
        else:
            clipped = torch.clamp(ratio, 1.0 - e_low, 1.0 + e_high)
            pg_tok = torch.where(
                mask_bool,
                torch.minimum(ratio * adv_col, clipped * adv_col),
                zeros,
            )
            clipped_frac = float(
                ((((ratio < 1.0 - e_low) | (ratio > 1.0 + e_high)) & mask_bool).float().sum()
                 / mask.sum().clamp(min=1.0)).item()
            )

        if algo == "dr_grpo" or length_norm_mode.lower() == "dr_grpo":
            # Dr.GRPO constant length normalizer removes negative length bias on failed runs.
            const_denom = float(
                max_completion_len if (max_completion_len is not None and max_completion_len > 0) else new_lp.shape[-1]
            )
            pg_per_seq = pg_tok.sum(dim=-1) / max(const_denom, 1.0)
            pg_loss = -(pg_per_seq * valid_seq_mask).sum() / valid_seq_mask.sum().clamp(min=1.0)
        else:
            pg_per_seq = pg_tok.sum(dim=-1) / active_per_seq.clamp(min=1.0)
            pg_loss = -(pg_per_seq * valid_seq_mask).sum() / valid_seq_mask.sum().clamp(min=1.0)
        mean_ratio = float((torch.where(mask_bool, ratio, zeros).sum() / mask.sum().clamp(min=1.0)).item())

    total_loss = pg_loss + float(kl_coef) * kl_est
    return total_loss, {
        "pg_loss": float(pg_loss.detach().item()),
        "kl_est": float(kl_est.detach().item()),
        "mean_is_ratio": mean_ratio,
        "clipped_frac": clipped_frac,
        "active_tokens": total_active,
    }


def _build_optimizer(trainable_params: list[Any], lr: float, *, use_cuda: bool) -> tuple[Any, str]:
    """Prefer ``adamw_8bit`` (bitsandbytes) on CUDA for MoE/large models; fallback to AdamW."""
    import torch  # type: ignore[import-not-found]

    if use_cuda:
        try:
            import bitsandbytes as bnb  # type: ignore[import-not-found]

            return bnb.optim.AdamW8bit(trainable_params, lr=lr, weight_decay=0.01), "adamw_8bit"
        except Exception:
            pass
    return torch.optim.AdamW(trainable_params, lr=lr, weight_decay=0.01), "adamw"


def _load_trainable_model(
    model_cfg: dict[str, Any],
    batch: dict[str, Any],
    resume_adapter_dir: str | None,
    trainer_engine: str,
    *,
    freeze_routers: bool = False,
    aux_loss_coef: float = 0.0,
) -> tuple[Any, Any, Any, str, bool]:
    """Load base model + LoRA adapter cleanly for T4 (FP16/4bit) or L4/A100/G4 (BF16)."""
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

    # BitsAndBytes 4-bit QLoRA is unsupported on standard transformers v5 MoE 3D experts
    # (exception: openai/gpt-oss-20b native MXFP4); keep non-MXFP4 MoEs in BF16 Split-LoRA!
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

    # Pre-download with ignore_patterns for gpt-oss-20b / Devstral / AutoDecompiler traps.
    ignore_pats = resolve_ignore_patterns(model_id)
    local_model_ref = model_id
    if ignore_pats and not Path(model_id).exists():
        try:
            from huggingface_hub import snapshot_download  # type: ignore[import-not-found]

            local_model_ref = snapshot_download(repo_id=model_id, ignore_patterns=ignore_pats)
        except Exception:
            local_model_ref = model_id

    # Router gate weights, vision/audio towers, and unsupported wrappers (e.g.
    # Gemma4ClippableLinear) are strictly excluded from LoRA target_modules.
    candidate_leaves = list(DEFAULT_LORA_TARGET_LEAVES)

    use_unsloth = trainer_engine == "unsloth"
    if trainer_engine == "auto":
        try:
            import unsloth  # type: ignore[import-not-found]  # noqa: F401

            use_unsloth = cuda_ok
        except Exception:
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
        if not resume_adapter_dir:
            target_modules = select_lora_target_modules(
                model,
                candidate_leaves=candidate_leaves,
                exclude_vision=True,
                exclude_routers=True,
            )
            model = FastLanguageModel.get_peft_model(
                model,
                r=lora_rank,
                lora_alpha=lora_alpha,
                lora_dropout=0.0,
                target_modules=target_modules,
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

        base_model = None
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
        if resume_adapter_dir:
            model = PeftModel.from_pretrained(base_model, resume_adapter_dir, is_trainable=True)
        else:
            target_modules = select_lora_target_modules(
                base_model,
                candidate_leaves=candidate_leaves,
                exclude_vision=True,
                exclude_routers=True,
            )
            lora_cfg = LoraConfig(
                r=lora_rank,
                lora_alpha=lora_alpha,
                lora_dropout=0.0,
                bias="none",
                task_type="CAUSAL_LM",
                target_modules=target_modules,
            )
            model = get_peft_model(base_model, lora_cfg)
        engine_used = "peft"

    if freeze_routers or architecture == "moe":
        freeze_moe_router_params(model, aux_loss_coef=aux_loss_coef)

    if tokenizer.pad_token is None and tokenizer.eos_token is not None:
        tokenizer.pad_token = tokenizer.eos_token

    return model, tokenizer, torch_dtype, engine_used, dtype_name == "float16"


def run_grpo_training(
    batch: dict[str, Any],
    args: argparse.Namespace,
    out_dir: Path,
) -> dict[str, Any]:
    import torch  # type: ignore[import-not-found]

    t0 = time.perf_counter()
    samples = list(batch.get("samples") or [])
    if not samples:
        raise ValueError("RolloutBatch contains zero samples.")

    rl_cfg = resolve_rl_hyperparams(batch, args)
    scale_by_std = rl_cfg["algorithm"] != "dr_grpo" and rl_cfg["length_norm_mode"] != "dr_grpo"
    advantages = compute_group_advantages(samples, scale_by_std=scale_by_std)
    mean_reward = sum(float(s["reward"]) for s in samples) / len(samples)

    dropped_zero_var = 0
    if rl_cfg["filter_zero_variance_groups"]:
        samples, advantages, dropped_zero_var = filter_zero_variance_groups(samples, advantages)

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

    model, tokenizer, _dtype, engine_used, use_fp16_scaler = _load_trainable_model(
        model_cfg=model_cfg,
        batch=batch,
        resume_adapter_dir=resume_dir,
        trainer_engine=args.trainer_engine,
        freeze_routers=rl_cfg["freeze_routers"],
        aux_loss_coef=rl_cfg["aux_loss_coef"],
    )

    # Apply architecture modifications BEFORE optimizer creation so newly added
    # parameters (expanded blocks, shared domain experts, resized embeddings) are trained!
    arch_mod_reports = _apply_arch_mods_if_configured(model, tokenizer, arch_mods)

    # Enforce router freezing AFTER arch mods as well.
    frozen_router_names: list[str] = []
    if rl_cfg["freeze_routers"]:
        frozen_router_names = freeze_moe_router_params(model, aux_loss_coef=rl_cfg["aux_loss_coef"])

    model.train()

    lr = float(batch.get("learning_rate", 1e-5))
    kl_coef = float(batch.get("kl_coef", 0.04))
    max_seq_len = int(model_cfg.get("max_model_len", 8192))

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer, optim_name = _build_optimizer(
        trainable_params, lr=lr, use_cuda=torch.cuda.is_available()
    )
    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=use_fp16_scaler and torch.cuda.is_available(),
    )

    # Pre-tokenize and compute reference & old-policy chunked masked logprobs.
    prepared: list[dict[str, Any]] = []
    device = next(model.parameters()).device
    chunk_size = rl_cfg["chunk_size_tokens"]
    mask_tool = rl_cfg["mask_tool_tokens"]

    for sample, adv in zip(samples, advantages, strict=True):
        full_ids_list, mask_list = build_multiturn_tokens_and_mask(
            tokenizer,
            sample,
            max_seq_len=max_seq_len,
            mask_tool_tokens=mask_tool,
        )
        if len(full_ids_list) <= 1 or sum(mask_list[1:]) == 0:
            continue

        full_ids = torch.tensor([full_ids_list], dtype=torch.long, device=device)
        action_mask = torch.tensor([mask_list], dtype=torch.long, device=device)

        with torch.no_grad():
            old_lp = chunked_masked_token_logprobs(
                model, full_ids, action_mask, chunk_size=chunk_size
            ).detach()
            if kl_coef > 0.0 and hasattr(model, "disable_adapter"):
                with model.disable_adapter():
                    ref_lp = chunked_masked_token_logprobs(
                        model, full_ids, action_mask, chunk_size=chunk_size
                    ).detach()
            else:
                ref_lp = old_lp.clone()

        prepared.append(
            {
                "input_ids": full_ids,
                "action_mask": action_mask,
                "shift_mask": action_mask[:, 1:],
                "advantage": adv,
                "old_lp": old_lp,
                "ref_lp": ref_lp,
            }
        )

    total_loss = 0.0
    total_kl = 0.0
    total_updates = 0
    total_active_tokens = 0.0
    grad_accum = max(1, int(args.grad_accum_steps))

    if prepared:
        max_comp_len = max(int(item["shift_mask"].sum().item()) for item in prepared)
        optimizer.zero_grad(set_to_none=True)
        for _epoch in range(max(1, int(args.epochs))):
            for step_idx, item in enumerate(prepared):
                new_lp = chunked_masked_token_logprobs(
                    model,
                    item["input_ids"],
                    item["action_mask"],
                    chunk_size=chunk_size,
                )
                step_loss, stats = compute_rl_policy_loss(
                    new_lp=new_lp,
                    old_lp=item["old_lp"],
                    ref_lp=item["ref_lp"],
                    action_mask=item["shift_mask"],
                    advantage=float(item["advantage"]),
                    algorithm=rl_cfg["algorithm"],
                    importance_sampling_level=rl_cfg["importance_sampling_level"],
                    eps_low=rl_cfg["eps_low"],
                    eps_high=rl_cfg["eps_high"],
                    kl_coef=kl_coef,
                    length_norm_mode=rl_cfg["length_norm_mode"],
                    max_completion_len=max_comp_len,
                )

                loss = step_loss / grad_accum
                scaler.scale(loss).backward()

                total_loss += float(step_loss.detach().item())
                total_kl += float(stats["kl_est"])
                total_active_tokens += float(stats["active_tokens"])
                total_updates += 1

                if (step_idx + 1) % grad_accum == 0 or (step_idx + 1) == len(prepared):
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(trainable_params, args.max_grad_norm)
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad(set_to_none=True)

    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(out_dir))
    tokenizer.save_pretrained(str(out_dir))
    _save_arch_mod_artifacts(out_dir, arch_mods, arch_mod_reports, model=model)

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
            "num_samples": float(len(prepared)),
            "dropped_zero_variance_samples": float(dropped_zero_var),
            "active_assistant_tokens": float(total_active_tokens),
            "frozen_router_param_count": float(len(frozen_router_names)),
            "advantage_std": round(adv_std, 6),
            "chunk_size_tokens": float(chunk_size),
            "engine_unsloth": 1.0 if engine_used == "unsloth" else 0.0,
            "optimizer_8bit": 1.0 if optim_name == "adamw_8bit" else 0.0,
        },
        "error": None,
    }


def run_dry(batch: dict[str, Any], args: argparse.Namespace, out_dir: Path) -> dict[str, Any]:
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
    if not args.batch:
        raise ValueError("--batch (or OBF_RE_RL_BATCH_PATH) is required.")
    batch = json.loads(Path(args.batch).read_text(encoding="utf-8"))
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
