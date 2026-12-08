"""Built-in PyTorch architecture customization plugins for post-training & RL.

Registered in :data:`obf_re_rl.registry.ARCH_MOD_REGISTRY`:
    1. ``special_tokens_resize``: Domain RE/tool/pass special tokens + mean-init
       embedding & ``lm_head`` resizing preserving Step-0 output distributions.
    2. ``identity_block_expansion``: LLaMA-Pro style zero-initialized residual
       transformer block insertion (exact Step-0 identity + fresh RE capacity).
    3. ``moe_shared_expert_adapter``: Zero-initialized gated shared domain expert
       adapter (``gate * W_down(SiLU(W_up(x)))`` with ``W_down = 0``) plus
       optional MoE router freezing & PLE/vision-tower freezing.
    4. ``rope_yarn_scale``: Safe YaRN / dynamic NTK RoPE scaling config patching
       for extended disassembly and multi-turn tool trajectories.
"""

from __future__ import annotations

import copy
import math
from types import SimpleNamespace
from typing import Any

from obf_re_rl.cloud.arch_mods.base import (
    ArchModPlugin,
    compare_outputs_close,
    count_parameters,
    run_model_forward,
)
from obf_re_rl.protocol import ArchModReport
from obf_re_rl.registry import ARCH_MOD_REGISTRY

DEFAULT_RE_SPECIAL_TOKENS: tuple[str, ...] = (
    "<tool_call>",
    "</tool_call>",
    "<tool_response>",
    "</tool_response>",
    "<re_plan>",
    "</re_plan>",
    "<obf_pipeline>",
    "</obf_pipeline>",
)

DEFAULT_ZERO_INIT_PATTERNS: tuple[str, ...] = (
    "o_proj",
    "out_proj",
    "c_proj",
    "down_proj",
    "w2",
    "fc2",
    "linear2",
    "proj_out",
    "dense_4h_to_h",
)

DEFAULT_MLP_ATTR_NAMES: tuple[str, ...] = (
    "mlp",
    "block_sparse_moe",
    "moe",
    "feed_forward",
    "ffn",
)

_ROUTER_PARAM_TOKENS: tuple[str, ...] = (
    ".router.",
    ".mlp.gate.",
    ".block_sparse_moe.gate.",
    ".moe.gate.",
    ".feed_forward.gate.",
)

_PLE_VISION_TOKENS: tuple[str, ...] = (
    "per_layer",
    "ple_",
    "ngram_embed",
    "engram",
    "vision_tower",
    "vision_model",
    "visual.",
    "multi_modal_projector",
)


# ---------------------------------------------------------------------------
# Generic PyTorch / Hugging Face model introspection helpers
# ---------------------------------------------------------------------------


def _unwrap_peft_model(model: Any) -> Any:
    """Return underlying base model if wrapped by PEFT, else ``model`` itself."""
    if hasattr(model, "get_base_model") and callable(model.get_base_model):
        try:
            base = model.get_base_model()
            if base is not None:
                return base
        except Exception:
            pass
    if hasattr(model, "base_model") and hasattr(model.base_model, "model"):
        return model.base_model.model
    return model


def _get_nested_attr(obj: Any, dotted_path: str) -> Any | None:
    cur = obj
    for part in dotted_path.split("."):
        if not hasattr(cur, part):
            return None
        cur = getattr(cur, part)
    return cur


def _set_nested_attr(obj: Any, dotted_path: str, value: Any) -> None:
    parts = dotted_path.split(".")
    parent = obj
    for part in parts[:-1]:
        parent = getattr(parent, part)
    setattr(parent, parts[-1], value)


def _find_transformer_layers(model: Any) -> tuple[Any, str, Any]:
    """Locate the transformer decoder ``nn.ModuleList`` across HF & toy PyTorch models."""
    import torch.nn as nn  # type: ignore[import-not-found]

    root = _unwrap_peft_model(model)
    candidate_paths = (
        "model.layers",
        "model.language_model.layers",
        "language_model.model.layers",
        "language_model.layers",
        "transformer.h",
        "gpt_neox.layers",
        "decoder.layers",
        "layers",
        "blocks",
    )
    for path in candidate_paths:
        mod = _get_nested_attr(root, path)
        if isinstance(mod, nn.ModuleList) and len(mod) > 0:
            return root, path, mod

    # Fallback: scan named_modules for the largest ModuleList whose entries look like blocks.
    best: tuple[str, Any] | None = None
    for name, mod in root.named_modules():
        if isinstance(mod, nn.ModuleList) and len(mod) > 0 and (
            best is None or len(mod) > len(best[1])
        ):
            best = (name, mod)
    if best is not None and best[0]:
        return root, best[0], best[1]

    raise ValueError(
        "Could not locate transformer layer ModuleList (e.g. model.model.layers or model.layers)."
    )


def _find_input_embedding(model: Any) -> tuple[Any, str | None, Any]:
    """Locate the input token ``nn.Embedding`` layer and its attribute path."""
    import torch.nn as nn  # type: ignore[import-not-found]

    root = _unwrap_peft_model(model)
    candidate_paths = (
        "model.embed_tokens",
        "model.language_model.embed_tokens",
        "language_model.model.embed_tokens",
        "transformer.wte",
        "gpt_neox.embed_in",
        "embed_tokens",
        "tok_embeddings",
        "embedding",
        "token_embedding",
    )
    for path in candidate_paths:
        mod = _get_nested_attr(root, path)
        if isinstance(mod, nn.Embedding):
            return root, path, mod

    if hasattr(root, "get_input_embeddings") and callable(root.get_input_embeddings):
        emb = root.get_input_embeddings()
        if isinstance(emb, nn.Embedding):
            for name, mod in root.named_modules():
                if mod is emb and name:
                    return root, name, emb
            return root, None, emb

    for name, mod in root.named_modules():
        if isinstance(mod, nn.Embedding) and name:
            return root, name, mod

    raise ValueError("Could not locate an nn.Embedding input token embedding layer on model.")


def _find_lm_head(model: Any) -> tuple[Any, str | None, Any] | None:
    """Locate the output LM head ``nn.Linear`` layer if present."""
    import torch.nn as nn  # type: ignore[import-not-found]

    root = _unwrap_peft_model(model)
    candidate_paths = (
        "lm_head",
        "language_model.lm_head",
        "output",
        "embed_out",
        "head",
    )
    for path in candidate_paths:
        mod = _get_nested_attr(root, path)
        if isinstance(mod, nn.Linear):
            return root, path, mod

    if hasattr(root, "get_output_embeddings") and callable(root.get_output_embeddings):
        out_emb = root.get_output_embeddings()
        if isinstance(out_emb, nn.Linear):
            for name, mod in root.named_modules():
                if mod is out_emb and name:
                    return root, name, out_emb
            return root, None, out_emb

    return None


def _get_text_config(model: Any) -> Any | None:
    root = _unwrap_peft_model(model)
    cfg = getattr(root, "config", None)
    if cfg is None:
        return None
    text_cfg = getattr(cfg, "text_config", None)
    return text_cfg if text_cfg is not None else cfg


def _infer_hidden_size(model: Any, module: Any | None = None) -> int:
    import torch.nn as nn  # type: ignore[import-not-found]

    cfg = _get_text_config(model)
    if cfg is not None:
        for attr in ("hidden_size", "d_model", "n_embd", "dim"):
            val = cfg.get(attr) if isinstance(cfg, dict) else getattr(cfg, attr, None)
            if isinstance(val, int) and val > 0:
                return val

    if module is not None:
        for attr in ("hidden_size", "d_model", "dim"):
            val = getattr(module, attr, None)
            if isinstance(val, int) and val > 0:
                return val
        for sub in module.modules():
            if isinstance(sub, nn.Linear):
                return int(sub.in_features)

    try:
        _, _, emb = _find_input_embedding(model)
        return int(emb.embedding_dim)
    except Exception:
        pass

    raise ValueError("Unable to infer hidden_size from model config or module weights.")


def freeze_moe_routers(model: Any) -> list[str]:
    """Freeze MoE router gate weights/biases without freezing SwiGLU ``gate_proj`` or domain adapters."""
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
    return frozen


def freeze_ple_and_vision(model: Any) -> list[str]:
    """Freeze Per-Layer Embeddings (PLE/engram) and unused vision tower parameters."""
    frozen: list[str] = []
    for name, param in model.named_parameters():
        lower = name.lower()
        if any(tok in lower for tok in _PLE_VISION_TOKENS):
            if param.requires_grad:
                param.requires_grad = False
            frozen.append(name)
    return frozen


# ---------------------------------------------------------------------------
# Plugin 1: special_tokens_resize
# ---------------------------------------------------------------------------


@ARCH_MOD_REGISTRY.register("special_tokens_resize")
class SpecialTokensResizePlugin(ArchModPlugin):
    """Add domain RE/tool/pass special tokens and resize embeddings with mean init.

    Preserves Step-0 output distributions over the original vocabulary (existing
    embedding and ``lm_head`` rows are copied bit-for-bit, while newly added
    token rows are initialized to the mean of existing embeddings).
    """

    name: str = "special_tokens_resize"

    def __init__(self) -> None:
        self._old_vocab_size: int | None = None

    def apply(
        self,
        model: Any,
        tokenizer: Any | None,
        params: dict[str, Any],
    ) -> ArchModReport:
        import torch  # type: ignore[import-not-found]
        import torch.nn as nn  # type: ignore[import-not-found]

        tokens = [str(t) for t in params.get("tokens", DEFAULT_RE_SPECIAL_TOKENS)]
        init_strategy = str(params.get("init_strategy", "mean")).lower()
        if init_strategy not in {"mean", "zero", "normal"}:
            raise ValueError(
                f"Unsupported init_strategy {init_strategy!r}; expected 'mean', 'zero', or 'normal'."
            )
        train_embeddings = bool(params.get("train_embeddings", True))
        train_new_tokens_only = bool(params.get("train_new_tokens_only", False))
        pad_to_multiple = params.get("pad_to_multiple_of")

        root, emb_path, old_emb = _find_input_embedding(model)
        lm_head_info = _find_lm_head(model)

        old_vocab_size = int(old_emb.num_embeddings)
        emb_dim = int(old_emb.embedding_dim)
        self._old_vocab_size = old_vocab_size

        added_tokens_count = 0
        if tokenizer is not None:
            if hasattr(tokenizer, "add_special_tokens"):
                existing_special: list[str] = []
                if hasattr(tokenizer, "additional_special_tokens") and tokenizer.additional_special_tokens:
                    existing_special = list(tokenizer.additional_special_tokens)
                merged = list(dict.fromkeys([*existing_special, *tokens]))
                added_tokens_count = int(
                    tokenizer.add_special_tokens({"additional_special_tokens": merged})
                )
            elif hasattr(tokenizer, "add_tokens"):
                added_tokens_count = int(tokenizer.add_tokens(tokens))
            target_vocab_size = max(old_vocab_size, len(tokenizer))
        else:
            added_tokens_count = len(tokens)
            target_vocab_size = old_vocab_size + added_tokens_count

        if pad_to_multiple is not None and int(pad_to_multiple) > 1:
            mult = int(pad_to_multiple)
            target_vocab_size = int(math.ceil(target_vocab_size / mult) * mult)

        if target_vocab_size <= old_vocab_size:
            _, trainable_now = count_parameters(model)
            return ArchModReport(
                name=self.name,
                applied=True,
                added_params=0,
                trainable_params=trainable_now,
                identity_verified=True,
                details={
                    "old_vocab_size": old_vocab_size,
                    "new_vocab_size": old_vocab_size,
                    "tokens_requested": tokens,
                    "tokens_added": added_tokens_count,
                    "resized": False,
                },
            )

        total_before, _ = count_parameters(model)
        device = old_emb.weight.device
        dtype = old_emb.weight.dtype
        emb_cls_name = type(old_emb).__name__
        preserved_emb_subclass = type(old_emb) is not nn.Embedding

        tied_weights = False
        if lm_head_info is not None:
            _, _, old_head = lm_head_info
            tied_weights = old_head.weight.data_ptr() == old_emb.weight.data_ptr()

        # Resize input embedding IN-PLACE so custom nn.Embedding subclasses (e.g.
        # Gemma4TextScaledWordEmbedding with embed_scale = sqrt(hidden_size)) and any
        # accelerate device hooks keep their exact class, buffers, and forward() intact!
        new_emb_weight = torch.empty(
            (target_vocab_size, emb_dim),
            device=device,
            dtype=dtype,
        )
        with torch.no_grad():
            new_emb_weight[:old_vocab_size].copy_(old_emb.weight)
            n_new = target_vocab_size - old_vocab_size
            if init_strategy == "mean":
                mean_vec = old_emb.weight.float().mean(dim=0, keepdim=True).to(dtype)
                new_emb_weight[old_vocab_size:].copy_(mean_vec.expand(n_new, -1))
            elif init_strategy == "zero":
                new_emb_weight[old_vocab_size:].zero_()
            else:
                std = float(old_emb.weight.float().std().item()) or 0.02
                new_emb_weight[old_vocab_size:].normal_(mean=0.0, std=std)

        old_emb.weight = nn.Parameter(new_emb_weight, requires_grad=train_embeddings)
        old_emb.num_embeddings = target_vocab_size

        if train_embeddings and train_new_tokens_only:
            cut = old_vocab_size

            def _mask_old_rows(grad: Any, _cut: int = cut) -> Any:
                masked = grad.clone()
                masked[:_cut] = 0
                return masked

            old_emb.weight.register_hook(_mask_old_rows)

        # Resize lm_head IN-PLACE if present, preserving tied weights and custom subclasses/hooks.
        lm_head_resized = False
        if lm_head_info is not None:
            _, _head_path, old_head = lm_head_info
            has_bias = old_head.bias is not None
            old_head.out_features = target_vocab_size
            if tied_weights:
                old_head.weight = old_emb.weight
            else:
                head_device = old_head.weight.device
                head_dtype = old_head.weight.dtype
                new_head_weight = torch.empty(
                    (target_vocab_size, old_head.in_features),
                    device=head_device,
                    dtype=head_dtype,
                )
                with torch.no_grad():
                    new_head_weight[:old_vocab_size].copy_(old_head.weight)
                    n_new = target_vocab_size - old_vocab_size
                    if init_strategy == "mean":
                        mean_w = old_head.weight.float().mean(dim=0, keepdim=True).to(head_dtype)
                        new_head_weight[old_vocab_size:].copy_(mean_w.expand(n_new, -1))
                    elif init_strategy == "zero":
                        new_head_weight[old_vocab_size:].zero_()
                    else:
                        std = float(old_head.weight.float().std().item()) or 0.02
                        new_head_weight[old_vocab_size:].normal_(mean=0.0, std=std)
                old_head.weight = nn.Parameter(new_head_weight, requires_grad=train_embeddings)
                if train_embeddings and train_new_tokens_only:
                    cut = old_vocab_size

                    def _mask_old_head_rows(grad: Any, _cut: int = cut) -> Any:
                        masked = grad.clone()
                        masked[:_cut] = 0
                        return masked

                    old_head.weight.register_hook(_mask_old_head_rows)

            if has_bias and old_head.bias is not None:
                bias_device = old_head.bias.device
                bias_dtype = old_head.bias.dtype
                new_bias = torch.empty((target_vocab_size,), device=bias_device, dtype=bias_dtype)
                with torch.no_grad():
                    new_bias[:old_vocab_size].copy_(old_head.bias)
                    if init_strategy == "mean":
                        mean_b = old_head.bias.float().mean().to(bias_dtype)
                        new_bias[old_vocab_size:].fill_(float(mean_b.item()))
                    else:
                        new_bias[old_vocab_size:].zero_()
                old_head.bias = nn.Parameter(new_bias, requires_grad=train_embeddings)
                if train_embeddings and train_new_tokens_only:
                    cut = old_vocab_size

                    def _mask_old_head_bias(grad: Any, _cut: int = cut) -> Any:
                        masked = grad.clone()
                        masked[:_cut] = 0
                        return masked

                    old_head.bias.register_hook(_mask_old_head_bias)

            lm_head_resized = True

        # Update config vocab_size cleanly.
        cfg = _get_text_config(model)
        if cfg is not None:
            if isinstance(cfg, dict):
                cfg["vocab_size"] = target_vocab_size
            elif hasattr(cfg, "vocab_size"):
                cfg.vocab_size = target_vocab_size
        top_cfg = getattr(root, "config", None)
        if top_cfg is not None and top_cfg is not cfg and hasattr(top_cfg, "vocab_size"):
            top_cfg.vocab_size = target_vocab_size

        total_after, trainable_after = count_parameters(model)
        added_params = max(0, total_after - total_before)
        return ArchModReport(
            name=self.name,
            applied=True,
            added_params=added_params,
            trainable_params=trainable_after,
            identity_verified=True,
            details={
                "old_vocab_size": old_vocab_size,
                "new_vocab_size": target_vocab_size,
                "tokens_requested": tokens,
                "tokens_added": added_tokens_count,
                "init_strategy": init_strategy,
                "tied_weights": tied_weights,
                "lm_head_resized": lm_head_resized,
                "embedding_class": emb_cls_name,
                "preserved_embedding_subclass": preserved_emb_subclass,
                "train_embeddings": train_embeddings,
                "train_new_tokens_only": train_new_tokens_only,
            },
        )

    def verify_step0_identity(
        self,
        model: Any,
        sample_inputs: Any,
        reference_outputs: Any,
        *,
        atol: float = 1e-5,
        rtol: float = 1e-4,
    ) -> bool:
        """Verify original-vocabulary logits are preserved identically after resizing."""
        new_outputs = run_model_forward(model, sample_inputs)
        is_close, _ = compare_outputs_close(
            reference_outputs,
            new_outputs,
            atol=atol,
            rtol=rtol,
            vocab_slice=self._old_vocab_size,
        )
        return is_close


# ---------------------------------------------------------------------------
# Plugin 2: identity_block_expansion (LLaMA-Pro style zero-init block insertion)
# ---------------------------------------------------------------------------


_QUANTIZED_LINEAR_CLASS_TOKENS: tuple[str, ...] = (
    "linear4bit",
    "linearnf4",
    "linearfp4",
    "linear8bit",
)
_QUANTIZED_PARAM_CLASS_NAMES: tuple[str, ...] = ("Params4bit", "Int8Params")


def _parse_torch_dtype(spec: Any) -> Any | None:
    import torch  # type: ignore[import-not-found]

    if spec is None:
        return None
    if isinstance(spec, torch.dtype):
        return spec if spec.is_floating_point else None
    if isinstance(spec, str):
        mapping = {
            "bfloat16": torch.bfloat16,
            "bf16": torch.bfloat16,
            "float16": torch.float16,
            "fp16": torch.float16,
            "float32": torch.float32,
            "fp32": torch.float32,
        }
        return mapping.get(spec.strip().lower())
    return None


def _is_quantized_linear_module(mod: Any) -> bool:
    """Return True for bitsandbytes 4-bit/8-bit or non-float quantized linear modules."""
    import torch  # type: ignore[import-not-found]

    cls_low = type(mod).__name__.lower()
    if any(tok in cls_low for tok in _QUANTIZED_LINEAR_CLASS_TOKENS):
        return True
    w = getattr(mod, "weight", None)
    return bool(
        isinstance(w, torch.Tensor)
        and hasattr(mod, "in_features")
        and hasattr(mod, "out_features")
        and (
            not w.is_floating_point()
            or hasattr(w, "quant_state")
            or type(w).__name__ in _QUANTIZED_PARAM_CLASS_NAMES
        )
    )


def _infer_float_dtype(
    mod: Any,
    *,
    fallback_module: Any = None,
    explicit_dtype: Any = None,
) -> Any:
    """Infer target floating-point dtype for dequantizing a quantized module."""
    import torch  # type: ignore[import-not-found]

    parsed = _parse_torch_dtype(explicit_dtype)
    if parsed is not None:
        return parsed

    for cand in (
        getattr(mod, "compute_dtype", None),
        getattr(getattr(getattr(mod, "weight", None), "quant_state", None), "dtype", None),
    ):
        if isinstance(cand, torch.dtype) and cand.is_floating_point:
            return cand

    bias = getattr(mod, "bias", None)
    if isinstance(bias, torch.Tensor) and bias.is_floating_point():
        return bias.dtype

    if fallback_module is not None:
        for param in fallback_module.parameters():
            if param.is_floating_point():
                return param.dtype

    return torch.float32


def _dequantize_linear_module(mod: Any, *, target_dtype: Any) -> Any:
    """Dequantize a 4-bit/8-bit or non-float linear module into a standard float ``nn.Linear``."""
    import torch  # type: ignore[import-not-found]
    import torch.nn as nn  # type: ignore[import-not-found]

    in_features = int(mod.in_features)
    out_features = int(mod.out_features)
    total_elems = out_features * in_features
    w = mod.weight
    device = w.device
    w_fp: Any | None = None

    def _valid_dequant(cand: Any) -> bool:
        return (
            isinstance(cand, torch.Tensor)
            and cand.is_floating_point()
            and int(cand.numel()) == total_elems
        )

    # 1. Real bitsandbytes 4-bit Params4bit + quant_state path (always try before generic hooks!).
    qstate = getattr(w, "quant_state", None)
    if qstate is not None:
        try:
            import bitsandbytes.functional as bnb_f  # type: ignore[import-not-found]

            cand = bnb_f.dequantize_4bit(w.data, qstate)
            if _valid_dequant(cand):
                w_fp = cand
        except Exception:
            w_fp = None

    # 2. Real bitsandbytes 8-bit Int8Params / Linear8bitLt path.
    if w_fp is None:
        state_obj = getattr(mod, "state", None)
        cb = getattr(w, "CB", None)
        if cb is None and state_obj is not None:
            cb = getattr(state_obj, "CB", None)
        scb = getattr(w, "SCB", None)
        if scb is None and state_obj is not None:
            scb = getattr(state_obj, "SCB", None)
        if scb is not None:
            base_i8 = cb if cb is not None else w.data
            cand = base_i8.to(torch.float32) * (scb.to(torch.float32).reshape(-1, 1) / 127.0)
            if _valid_dequant(cand):
                w_fp = cand

    # 3. Module-level or overridden parameter dequantize() hook (NEVER invoke default
    #    torch.Tensor.dequantize on non-qint uint8 Params4bit tensors!).
    if w_fp is None and callable(getattr(mod, "dequantize", None)):
        try:
            cand = mod.dequantize()
            if _valid_dequant(cand):
                w_fp = cand
        except Exception:
            w_fp = None
    if w_fp is None:
        w_dequant_attr = getattr(type(w), "dequantize", None)
        if (
            callable(getattr(w, "dequantize", None))
            and (w_dequant_attr is not torch.Tensor.dequantize or bool(getattr(w, "is_quantized", False)))
        ):
            try:
                cand = w.dequantize()
                if _valid_dequant(cand):
                    w_fp = cand
            except Exception:
                w_fp = None

    # 4. Generic fallback for non-float / packed uint8 quantized weights without bnb runtime.
    if w_fp is None:
        scale = getattr(w, "absmax", None)
        if scale is None and qstate is not None:
            scale = getattr(qstate, "absmax", None)

        if tuple(w.shape) == (out_features, in_features):
            w_fp = w.data.to(torch.float32)
        elif w.numel() == total_elems:
            w_fp = w.data.reshape(out_features, in_features).to(torch.float32)
        elif w.dtype == torch.uint8 and w.numel() * 2 >= total_elems:
            flat_u8 = w.data.reshape(-1)
            lo = (flat_u8 & 0x0F).to(torch.float32)
            hi = ((flat_u8 >> 4) & 0x0F).to(torch.float32)
            unpacked = torch.stack((lo, hi), dim=-1).reshape(-1)[:total_elems]
            w_fp = ((unpacked - 7.5) / 7.5).reshape(out_features, in_features)
        else:
            w_fp = torch.zeros((out_features, in_features), device=device, dtype=torch.float32)

        if isinstance(scale, torch.Tensor):
            s_fp = scale.detach().to(device=device, dtype=torch.float32)
            if s_fp.ndim == 0 or s_fp.numel() == 1:
                w_fp = w_fp * s_fp.reshape(())
            elif s_fp.numel() == out_features:
                w_fp = w_fp * s_fp.reshape(out_features, 1)

    w_fp = w_fp.detach().to(device=device, dtype=target_dtype)
    if tuple(w_fp.shape) != (out_features, in_features):
        w_fp = w_fp.reshape(out_features, in_features)

    bias = getattr(mod, "bias", None)
    new_lin = nn.Linear(
        in_features,
        out_features,
        bias=(bias is not None),
        device=device,
        dtype=target_dtype,
    )
    with torch.no_grad():
        new_lin.weight.copy_(w_fp)
        if bias is not None and new_lin.bias is not None:
            new_lin.bias.copy_(bias.detach().to(device=device, dtype=target_dtype))
    return new_lin


def _dequantize_cloned_block(
    block: Any,
    *,
    fallback_model: Any = None,
    explicit_dtype: Any = None,
) -> list[str]:
    """Recursively replace 4-bit/8-bit quantized linear submodules in ``block`` with float ``nn.Linear``."""
    dequantized: list[str] = []

    def _walk(parent: Any, prefix: str) -> None:
        for child_name, child in list(parent.named_children()):
            full_name = f"{prefix}.{child_name}" if prefix else child_name
            if _is_quantized_linear_module(child):
                target_dtype = _infer_float_dtype(
                    child,
                    fallback_module=block if any(p.is_floating_point() for p in block.parameters()) else fallback_model,
                    explicit_dtype=explicit_dtype,
                )
                new_lin = _dequantize_linear_module(child, target_dtype=target_dtype)
                setattr(parent, child_name, new_lin)
                dequantized.append(full_name)
            else:
                _walk(child, full_name)

    _walk(block, "")
    return dequantized


def _select_insertion_sources(
    num_existing: int,
    num_new: int,
    strategy: str,
) -> list[int]:
    """Select source layer indices to clone after, returning sorted indices."""
    if num_new <= 0:
        return []
    if strategy == "top":
        return [num_existing - 1] * num_new
    if strategy == "bottom":
        return [0] * num_new
    # LLaMA-Pro interleaved block expansion: evenly split existing depth into `num_new` spans
    # and clone the top layer of each span.
    indices: list[int] = []
    for k in range(1, num_new + 1):
        idx = min(num_existing - 1, max(0, int(round(k * num_existing / num_new)) - 1))
        indices.append(idx)
    return indices


def _zero_init_residual_outputs(
    block: Any,
    zero_init_patterns: tuple[str, ...],
) -> list[str]:
    """Zero-initialize output projections of residual branches inside ``block``."""
    import torch  # type: ignore[import-not-found]
    import torch.nn as nn  # type: ignore[import-not-found]

    zeroed: list[str] = []
    for mod_name, submod in block.named_modules():
        if not mod_name or not isinstance(submod, nn.Linear):
            continue
        leaf = mod_name.split(".")[-1].lower()
        matched = leaf == "dense" or any(
            (leaf == "dense" if pat == "dense" else pat in leaf)
            for pat in zero_init_patterns
        )
        if matched:
            with torch.no_grad():
                if submod.weight.is_floating_point():
                    submod.weight.zero_()
                if submod.bias is not None and submod.bias.is_floating_point():
                    submod.bias.zero_()
            zeroed.append(mod_name)

    # Also zero any 3D packed MoE down_proj parameters (transformers v5 MoE).
    for pname, param in block.named_parameters():
        leaf = pname.split(".")[-2].lower() if "." in pname else pname.lower()
        if (
            any(pat in leaf for pat in ("down_proj", "o_proj", "w2"))
            and pname not in zeroed
            and not any(pname.startswith(f"{z}.") for z in zeroed)
            and param.is_floating_point()
        ):
            with torch.no_grad():
                param.zero_()
            zeroed.append(pname)

    # Fallback for custom toy residual blocks that don't use standard HF naming:
    # zero the final nn.Linear in each direct child submodule.
    if not zeroed:
        for child_name, child in block.named_children():
            linears = [(n, m) for n, m in child.named_modules() if isinstance(m, nn.Linear)]
            if linears:
                last_n, last_m = linears[-1]
                full_name = f"{child_name}.{last_n}" if last_n else child_name
                with torch.no_grad():
                    if last_m.weight.is_floating_point():
                        last_m.weight.zero_()
                    if last_m.bias is not None and last_m.bias.is_floating_point():
                        last_m.bias.zero_()
                zeroed.append(full_name)

    return zeroed


def _probe_block_identity(block: Any, hidden_size: int) -> bool:
    """Run a quick Step-0 residual identity probe ``block(x) == x`` when supported."""
    import torch  # type: ignore[import-not-found]

    was_training = bool(getattr(block, "training", False))
    param = next((p for p in block.parameters() if p.is_floating_point()), None)
    if param is None:
        return False
    device, dtype = param.device, param.dtype

    try:
        block.eval()
        x = torch.randn(1, 4, hidden_size, device=device, dtype=dtype)
        with torch.no_grad():
            out = block(x)
        y = out[0] if isinstance(out, tuple) else out
        if not isinstance(y, torch.Tensor) or y.shape != x.shape:
            return False
        return bool(torch.allclose(x.float(), y.float(), atol=1e-5, rtol=1e-4))
    except Exception:
        return False
    finally:
        if was_training:
            block.train()


@ARCH_MOD_REGISTRY.register("identity_block_expansion")
class IdentityBlockExpansionPlugin(ArchModPlugin):
    """LLaMA-Pro style zero-initialized residual transformer block expansion.

    Clones selected decoder layers, safely dequantizes any 4-bit/8-bit quantized
    linear modules inside cloned blocks back to float ``nn.Linear``, and
    zero-initializes their attention/MLP output projections (``o_proj``,
    ``down_proj``, etc.), guaranteeing bit-exact Step-0 identity on BOTH BF16
    and 4-bit QLoRA models while injecting fresh trainable capacity.
    """

    name: str = "identity_block_expansion"

    def apply(
        self,
        model: Any,
        tokenizer: Any | None,
        params: dict[str, Any],
    ) -> ArchModReport:
        import torch.nn as nn  # type: ignore[import-not-found]

        root, layers_path, old_layers = _find_transformer_layers(model)
        num_existing = len(old_layers)
        strategy = str(params.get("strategy", "interleaved")).lower()
        freeze_base = bool(params.get("freeze_base_layers", False))
        train_new = bool(params.get("train_new_layers", True))
        explicit_dtype = params.get("expanded_block_dtype")
        zero_patterns = tuple(
            str(p).lower() for p in params.get("zero_init_patterns", DEFAULT_ZERO_INIT_PATTERNS)
        )

        if "insert_after_indices" in params and params["insert_after_indices"] is not None:
            raw_indices = [int(i) for i in params["insert_after_indices"]]
            for i in raw_indices:
                if i < 0 or i >= num_existing:
                    raise ValueError(
                        f"insert_after_indices entry {i} out of range [0, {num_existing - 1}]."
                    )
            source_indices = sorted(raw_indices)
        else:
            num_new = int(params.get("num_new_layers", 2))
            if num_new < 0:
                raise ValueError(f"num_new_layers must be >= 0, got {num_new}.")
            source_indices = _select_insertion_sources(num_existing, num_new, strategy)

        total_before, _ = count_parameters(model)

        if freeze_base:
            for layer in old_layers:
                for param in layer.parameters():
                    if param.requires_grad:
                        param.requires_grad = False

        # Build expanded layer list cleanly.
        insert_counts: dict[int, int] = {}
        for idx in source_indices:
            insert_counts[idx] = insert_counts.get(idx, 0) + 1

        new_layer_list: list[Any] = []
        inserted_positions: list[int] = []
        zeroed_by_layer: dict[str, list[str]] = {}
        dequantized_by_layer: dict[str, list[str]] = {}
        cloned_blocks: list[Any] = []

        for orig_idx, layer in enumerate(old_layers):
            new_layer_list.append(layer)
            for _copy_k in range(insert_counts.get(orig_idx, 0)):
                cloned = copy.deepcopy(layer)
                # Dequantize any BnB 4-bit/8-bit quantized modules in the cloned block BEFORE
                # zero-initializing outputs and enabling gradients (non-float Params4bit cannot
                # require gradients and NF4 byte 0x00 does not decode to 0.0!).
                dequantized_names = _dequantize_cloned_block(
                    cloned,
                    fallback_model=root,
                    explicit_dtype=explicit_dtype,
                )
                zeroed_names = _zero_init_residual_outputs(cloned, zero_patterns)
                for param in cloned.parameters():
                    if param.is_floating_point() or param.is_complex():
                        param.requires_grad = train_new
                cloned._obf_re_rl_expanded_block = True
                pos = len(new_layer_list)
                new_layer_list.append(cloned)
                inserted_positions.append(pos)
                zeroed_by_layer[str(pos)] = zeroed_names
                if dequantized_names:
                    dequantized_by_layer[str(pos)] = dequantized_names
                cloned_blocks.append(cloned)

        # Re-index layer_idx across all blocks so KV caches & HF attention stay consistent.
        for new_idx, blk in enumerate(new_layer_list):
            if hasattr(blk, "layer_idx"):
                blk.layer_idx = new_idx
            for sub in blk.modules():
                if sub is not blk and hasattr(sub, "layer_idx"):
                    sub.layer_idx = new_idx

        _set_nested_attr(root, layers_path, nn.ModuleList(new_layer_list))

        # Update config layer count and hybrid layer_types (e.g. Qwen3.5/3.8, Gemma-4).
        new_num_layers = len(new_layer_list)
        cfg = _get_text_config(model)
        if cfg is not None:
            if isinstance(cfg, dict):
                cfg["num_hidden_layers"] = new_num_layers
            elif hasattr(cfg, "num_hidden_layers"):
                cfg.num_hidden_layers = new_num_layers
            elif hasattr(cfg, "n_layer"):
                cfg.n_layer = new_num_layers
        top_cfg = getattr(root, "config", None)
        if top_cfg is not None and top_cfg is not cfg and hasattr(top_cfg, "num_hidden_layers"):
            top_cfg.num_hidden_layers = new_num_layers
        for cfg_obj in (cfg, top_cfg):
            if cfg_obj is None:
                continue
            lt = (
                cfg_obj.get("layer_types")
                if isinstance(cfg_obj, dict)
                else getattr(cfg_obj, "layer_types", None)
            )
            if isinstance(lt, list) and len(lt) == num_existing:
                new_lt: list[Any] = []
                for orig_idx, entry in enumerate(lt):
                    new_lt.append(entry)
                    for _ in range(insert_counts.get(orig_idx, 0)):
                        new_lt.append(entry)
                if isinstance(cfg_obj, dict):
                    cfg_obj["layer_types"] = new_lt
                else:
                    cfg_obj.layer_types = new_lt

        # Verify block-level Step-0 residual identity directly on cloned blocks.
        block_identity_ok = False
        if cloned_blocks:
            try:
                h_size = _infer_hidden_size(model, cloned_blocks[0])
                block_identity_ok = all(_probe_block_identity(b, h_size) for b in cloned_blocks)
            except Exception:
                block_identity_ok = False
        else:
            block_identity_ok = True

        total_after, trainable_after = count_parameters(model)
        return ArchModReport(
            name=self.name,
            applied=True,
            added_params=max(0, total_after - total_before),
            trainable_params=trainable_after,
            identity_verified=block_identity_ok,
            details={
                "layers_path": layers_path,
                "old_num_layers": num_existing,
                "new_num_layers": new_num_layers,
                "inserted_positions": inserted_positions,
                "source_indices": source_indices,
                "strategy": strategy,
                "freeze_base_layers": freeze_base,
                "zeroed_projections": zeroed_by_layer,
                "dequantized_modules": dequantized_by_layer,
            },
        )


# ---------------------------------------------------------------------------
# Plugin 3: moe_shared_expert_adapter
# ---------------------------------------------------------------------------


class SharedDomainExpertAdapter:
    """Factory marker replaced below by real ``torch.nn.Module`` subclass."""


def _build_shared_domain_expert_class() -> type[Any]:
    import torch  # type: ignore[import-not-found]
    import torch.nn as nn  # type: ignore[import-not-found]
    import torch.nn.functional as F  # type: ignore[import-not-found]

    class _SharedDomainExpertAdapter(nn.Module):
        """Zero-initialized gated shared domain expert wrapping an MoE/MLP block.

        Computes:
            ``y = base_module(x) + gate * W_down(SiLU(W_up(x)))``

        Initialized with ``W_down = 0`` and ``gate = gate_init`` (default ``1.0``),
        guaranteeing:
            1. Bit-exact Step-0 identity (``delta == 0`` for all inputs ``x``).
            2. Non-zero gradients into ``W_down`` on the very first backward pass.
        """

        def __init__(
            self,
            base_module: nn.Module,
            hidden_size: int,
            intermediate_size: int = 256,
            *,
            gate_init: float = 1.0,
            dtype: Any = None,
            device: Any = None,
        ) -> None:
            super().__init__()
            self.base_module = base_module
            self.hidden_size = int(hidden_size)
            self.intermediate_size = int(intermediate_size)
            self.shared_domain_expert_up = nn.Linear(
                self.hidden_size,
                self.intermediate_size,
                bias=False,
                dtype=dtype,
                device=device,
            )
            self.shared_domain_expert_down = nn.Linear(
                self.intermediate_size,
                self.hidden_size,
                bias=False,
                dtype=dtype,
                device=device,
            )
            self.shared_domain_expert_gate = nn.Parameter(
                torch.full(
                    (1,),
                    float(gate_init),
                    dtype=dtype or torch.float32,
                    device=device,
                )
            )
            nn.init.kaiming_uniform_(self.shared_domain_expert_up.weight, a=math.sqrt(5))
            nn.init.zeros_(self.shared_domain_expert_down.weight)

        # Clean convenience aliases so external code can inspect up_proj/down_proj/gate.
        @property
        def up_proj(self) -> nn.Linear:
            return self.shared_domain_expert_up

        @property
        def down_proj(self) -> nn.Linear:
            return self.shared_domain_expert_down

        @property
        def gate(self) -> nn.Parameter:
            return self.shared_domain_expert_gate

        def forward(self, x: Any, *args: Any, **kwargs: Any) -> Any:
            base_out = self.base_module(x, *args, **kwargs)
            w_dtype = self.shared_domain_expert_up.weight.dtype
            x_in = x if getattr(x, "dtype", w_dtype) == w_dtype else x.to(w_dtype)
            delta = self.shared_domain_expert_gate * self.shared_domain_expert_down(
                F.silu(self.shared_domain_expert_up(x_in))
            )
            if isinstance(base_out, tuple):
                out0 = base_out[0]
                if getattr(delta, "dtype", None) != getattr(out0, "dtype", None):
                    delta = delta.to(out0.dtype)
                return (out0 + delta, *base_out[1:])
            if getattr(delta, "dtype", None) != getattr(base_out, "dtype", None):
                delta = delta.to(base_out.dtype)
            return base_out + delta

    return _SharedDomainExpertAdapter


_SHARED_EXPERT_CLS_CACHE: type[Any] | None = None


def get_shared_domain_expert_adapter_cls() -> type[Any]:
    """Lazily construct and cache the ``nn.Module`` class for shared domain experts."""
    global _SHARED_EXPERT_CLS_CACHE
    if _SHARED_EXPERT_CLS_CACHE is None:
        _SHARED_EXPERT_CLS_CACHE = _build_shared_domain_expert_class()
    return _SHARED_EXPERT_CLS_CACHE


@ARCH_MOD_REGISTRY.register("moe_shared_expert_adapter")
class MoESharedExpertAdapterPlugin(ArchModPlugin):
    """Wrap MoE/MLP blocks with a zero-init gated shared domain expert adapter.

    Also supports freezing MoE routers (``freeze_routers=True``) and freezing
    Per-Layer Embeddings / unused vision towers (``freeze_ple=True``).
    """

    name: str = "moe_shared_expert_adapter"

    def apply(
        self,
        model: Any,
        tokenizer: Any | None,
        params: dict[str, Any],
    ) -> ArchModReport:
        import torch  # type: ignore[import-not-found]

        adapter_cls = get_shared_domain_expert_adapter_cls()
        intermediate_size = int(params.get("intermediate_size", 256))
        if intermediate_size <= 0:
            raise ValueError(f"intermediate_size must be > 0, got {intermediate_size}.")
        gate_init = float(params.get("gate_init", 1.0))
        freeze_base_mlp = bool(params.get("freeze_base_mlp", False))
        freeze_routers = bool(params.get("freeze_routers", True))
        freeze_ple = bool(params.get("freeze_ple", True))
        target_attr_names = tuple(
            str(a) for a in params.get("target_attr_names", DEFAULT_MLP_ATTR_NAMES)
        )
        layer_indices_raw = params.get("layer_indices")
        selected_indices = set(int(i) for i in layer_indices_raw) if layer_indices_raw is not None else None

        root, layers_path, layers = _find_transformer_layers(model)
        total_before, _ = count_parameters(model)

        wrapped_layers: list[str] = []
        identity_checks: list[bool] = []

        for idx, layer in enumerate(layers):
            if selected_indices is not None and idx not in selected_indices:
                continue
            target_attr: str | None = None
            target_mod: Any = None
            for attr in target_attr_names:
                if hasattr(layer, attr):
                    candidate = getattr(layer, attr)
                    if candidate is not None:
                        target_attr = attr
                        target_mod = candidate
                        break
            if target_attr is None or target_mod is None:
                continue
            if isinstance(target_mod, adapter_cls):
                continue

            if freeze_base_mlp:
                for param in target_mod.parameters():
                    if param.requires_grad:
                        param.requires_grad = False

            hidden_size = _infer_hidden_size(model, target_mod)
            any_param = next(iter(target_mod.parameters()), None)
            float_param = next((p for p in target_mod.parameters() if p.is_floating_point()), None)
            if float_param is None:
                float_param = next((p for p in root.parameters() if p.is_floating_point()), None)
            device = any_param.device if any_param is not None else (float_param.device if float_param is not None else None)
            dtype = float_param.dtype if float_param is not None else torch.float32

            adapter = adapter_cls(
                base_module=target_mod,
                hidden_size=hidden_size,
                intermediate_size=intermediate_size,
                gate_init=gate_init,
                dtype=dtype,
                device=device,
            )
            setattr(layer, target_attr, adapter)
            wrapped_layers.append(f"{layers_path}.{idx}.{target_attr}")

            # Verify local adapter Step-0 identity: adapter(x) == base_module(x).
            try:
                was_train = bool(adapter.training)
                adapter.eval()
                probe_x = torch.randn(1, 3, hidden_size, device=device, dtype=dtype or torch.float32)
                with torch.no_grad():
                    base_y = target_mod(probe_x)
                    wrap_y = adapter(probe_x)
                ok, _ = compare_outputs_close(base_y, wrap_y, atol=1e-5, rtol=1e-4)
                identity_checks.append(ok)
                if was_train:
                    adapter.train()
            except Exception:
                identity_checks.append(False)

        frozen_routers = freeze_moe_routers(model) if freeze_routers else []
        frozen_ple = freeze_ple_and_vision(model) if freeze_ple else []

        total_after, trainable_after = count_parameters(model)
        return ArchModReport(
            name=self.name,
            applied=bool(wrapped_layers),
            added_params=max(0, total_after - total_before),
            trainable_params=trainable_after,
            identity_verified=bool(identity_checks) and all(identity_checks),
            details={
                "wrapped_modules": wrapped_layers,
                "intermediate_size": intermediate_size,
                "gate_init": gate_init,
                "freeze_base_mlp": freeze_base_mlp,
                "freeze_routers": freeze_routers,
                "frozen_router_params": frozen_routers,
                "freeze_ple": freeze_ple,
                "frozen_ple_vision_params": frozen_ple,
            },
        )


# ---------------------------------------------------------------------------
# Plugin 4: rope_yarn_scale
# ---------------------------------------------------------------------------


@ARCH_MOD_REGISTRY.register("rope_yarn_scale")
class RoPEYaRNScalePlugin(ArchModPlugin):
    """Safely patch RoPE ``rope_scaling`` config (YaRN / dynamic NTK / linear).

    Extends context length cleanly for long obfuscated x86-64 disassemblies and
    multi-turn RE tool trajectories without mutating base transformer weights.
    """

    name: str = "rope_yarn_scale"

    def apply(
        self,
        model: Any,
        tokenizer: Any | None,
        params: dict[str, Any],
    ) -> ArchModReport:
        scaling_type = str(params.get("scaling_type", "yarn")).lower()
        if scaling_type not in {"yarn", "dynamic", "linear"}:
            raise ValueError(
                f"Unsupported RoPE scaling_type {scaling_type!r}; expected 'yarn', 'dynamic', or 'linear'."
            )
        factor = float(params.get("factor", 2.0))
        if factor < 1.0:
            raise ValueError(f"RoPE scaling factor must be >= 1.0, got {factor}.")

        beta_fast = float(params.get("beta_fast", 32.0))
        beta_slow = float(params.get("beta_slow", 1.0))
        mscale = float(params.get("mscale", 1.0))
        mscale_all_dim = float(params.get("mscale_all_dim", 0.0))
        update_max_pos = bool(params.get("update_max_position_embeddings", True))

        root = _unwrap_peft_model(model)
        cfg = _get_text_config(model)
        if cfg is None:
            cfg = SimpleNamespace(max_position_embeddings=4096, rope_scaling=None)
            root.config = cfg

        def _cfg_get(c: Any, key: str, default: Any = None) -> Any:
            if isinstance(c, dict):
                return c.get(key, default)
            return getattr(c, key, default)

        def _cfg_set(c: Any, key: str, value: Any) -> None:
            if isinstance(c, dict):
                c[key] = value
            else:
                setattr(c, key, value)

        orig_max_pos = params.get("original_max_position_embeddings")
        if orig_max_pos is None:
            orig_max_pos = _cfg_get(cfg, "max_position_embeddings", 4096) or 4096
        orig_max_pos = int(orig_max_pos)
        new_max_pos = int(round(orig_max_pos * factor))

        prev_rope_scaling = copy.deepcopy(_cfg_get(cfg, "rope_scaling", None))
        rope_scaling: dict[str, Any] = {
            "type": scaling_type,
            "rope_type": scaling_type,
            "factor": factor,
            "original_max_position_embeddings": orig_max_pos,
        }
        if scaling_type == "yarn":
            rope_scaling.update(
                {
                    "beta_fast": beta_fast,
                    "beta_slow": beta_slow,
                    "mscale": mscale,
                    "mscale_all_dim": mscale_all_dim,
                }
            )

        _cfg_set(cfg, "rope_scaling", rope_scaling)
        if update_max_pos:
            _cfg_set(cfg, "max_position_embeddings", new_max_pos)

        top_cfg = getattr(root, "config", None)
        if top_cfg is not None and top_cfg is not cfg:
            _cfg_set(top_cfg, "rope_scaling", dict(rope_scaling))
            if update_max_pos and _cfg_get(top_cfg, "max_position_embeddings") is not None:
                _cfg_set(top_cfg, "max_position_embeddings", new_max_pos)

        # Update any RoPE submodules exposing scaling metadata (for HF or toy models).
        updated_rotary_modules: list[str] = []
        for mod_name, submod in root.named_modules():
            if "rotary" in mod_name.lower() or "rope" in mod_name.lower():
                changed = False
                if hasattr(submod, "scaling_factor"):
                    submod.scaling_factor = factor
                    changed = True
                if hasattr(submod, "max_position_embeddings") and update_max_pos:
                    submod.max_position_embeddings = new_max_pos
                    changed = True
                if hasattr(submod, "rope_scaling"):
                    submod.rope_scaling = dict(rope_scaling)
                    changed = True
                if changed:
                    updated_rotary_modules.append(mod_name)

        _, trainable_after = count_parameters(model)
        return ArchModReport(
            name=self.name,
            applied=True,
            added_params=0,
            trainable_params=trainable_after,
            identity_verified=(factor == 1.0),
            details={
                "previous_rope_scaling": prev_rope_scaling,
                "rope_scaling": rope_scaling,
                "original_max_position_embeddings": orig_max_pos,
                "new_max_position_embeddings": new_max_pos if update_max_pos else orig_max_pos,
                "updated_rotary_modules": updated_rotary_modules,
            },
        )
