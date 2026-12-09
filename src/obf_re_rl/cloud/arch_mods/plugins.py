"""Built-in PyTorch architecture customization plugins for post-training & RL.

Registered in :data:`obf_re_rl.registry.ARCH_MOD_REGISTRY`:
    1. ``special_tokens_resize`` / ``semantic_domain_vocab_extension`` (ARCH-3):
       Domain RE/tool/pass special tokens + mean / ``subword_mean`` embedding &
       ``lm_head`` resizing, optional Step-0 negative logit masking, and split
       ``logits_identity_verified`` vs ``prob_distribution_identity_verified``.
    2. ``identity_block_expansion`` / ``dense_top_block_expansion`` (ARCH-4):
       LLaMA-Pro style zero-initialized residual transformer block insertion
       (including 4-bit BnB dequantization and dense ``mlp_only_layers`` top blocks).
    3. ``moe_shared_expert_adapter``: Zero-initialized gated shared domain expert
       adapter (legacy wrapper plus ``mode="native_widen"`` / ``"native_inject"``).
    4. ``rope_yarn_scale``: Safe YaRN / dynamic NTK / linear RoPE scaling config
       patching for extended disassembly and multi-turn tool trajectories.
    5. ``native_shared_expert_width_expansion`` (ARCH-1+): Native width co-expansion
       of decoder AND ``mtp.layers.*`` ``shared_expert`` SwiGLU layers with zero-init
       new ``down_proj`` slice and ``Qwen3_5MoeForConditionalGeneration`` preservation.
    6. ``native_qwen3_moe_shared_expert_injection`` (ARCH-2): Zero-``.base_module``
       native ``shared_expert`` + ``shared_expert_gate`` injection matching ``vllm``.
    7. ``aux_verifier_value_head`` (ARCH-5): Training-only 2-layer SwiGLU verifier
       value head (zero LM logit impact; stripped on vLLM merged export).
"""

from __future__ import annotations

import contextlib
import copy
import math
from collections.abc import Mapping
from types import SimpleNamespace
from typing import Any

from obf_re_rl.cloud.arch_mods.base import (
    ArchModPlugin,
    compare_outputs_close,
    compare_prob_distributions_close,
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

DEFAULT_DOMAIN_SPECIAL_TOKENS: tuple[str, ...] = (
    *DEFAULT_RE_SPECIAL_TOKENS,
    "<compacted_working_memory>",
    "</compacted_working_memory>",
    "<compact_context>",
    "</compact_context>",
    "<cfg_profile>",
    "</cfg_profile>",
    "<boost_critique>",
    "</boost_critique>",
    "<draft_c>",
    "</draft_c>",
    "<final_c>",
    "</final_c>",
    "<disasm>",
    "</disasm>",
    "<z3_solve>",
    "</z3_solve>",
    "<counterexample>",
    "</counterexample>",
    "<obf_mba>",
    "<obf_const_enc>",
    "<obf_bcf>",
    "<obf_cff>",
    "<obf_ind_br>",
    "<obf_inst_sub>",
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
# Top-level pickleable backward / forward hook classes (never closures!)
# ---------------------------------------------------------------------------


class _RowSliceGradMaskHook:
    """Pickleable backward hook zeroing ``grad[:cut]`` so existing rows stay frozen."""

    def __init__(self, cut: int) -> None:
        self.cut = int(cut)

    def __call__(self, grad: Any) -> Any:
        masked = grad.clone()
        masked[: self.cut] = 0
        return masked


class _ColSliceGradMaskHook:
    """Pickleable backward hook zeroing ``grad[:, :cut]`` so existing columns stay frozen."""

    def __init__(self, cut: int) -> None:
        self.cut = int(cut)

    def __call__(self, grad: Any) -> Any:
        masked = grad.clone()
        masked[:, : self.cut] = 0
        return masked


class _NewTokenLogitBiasHook:
    """Pickleable forward post-hook applying a finite bias to newly added vocab logits.

    Uses out-of-place ``tensor + bias_vec`` for autograd safety while keeping
    ``lm_head.bias`` untouched (``None``) for native vLLM weight compatibility.
    """

    def __init__(self, old_vocab_size: int, bias: float = -50.0, active: bool = True) -> None:
        self.old_vocab_size = int(old_vocab_size)
        self.bias = float(bias)
        if not math.isfinite(self.bias):
            raise ValueError(
                f"new_token_logit_bias must be finite (not NaN or inf), got {self.bias!r}."
            )
        self.active = bool(active)

    def _apply_tensor(self, tensor: Any) -> Any:
        import torch  # type: ignore[import-not-found]

        if not isinstance(tensor, torch.Tensor) or tensor.ndim == 0:
            return tensor
        vocab_dim = int(tensor.shape[-1])
        if self.old_vocab_size >= vocab_dim:
            return tensor
        bias_vec = torch.zeros((vocab_dim,), device=tensor.device, dtype=tensor.dtype)
        bias_vec[self.old_vocab_size :] = self.bias
        return tensor + bias_vec

    def __call__(self, module: Any, inputs: Any, output: Any) -> Any:
        if not self.active:
            return output
        import torch  # type: ignore[import-not-found]

        if isinstance(output, torch.Tensor):
            return self._apply_tensor(output)
        if isinstance(output, tuple) and output and isinstance(output[0], torch.Tensor):
            return (self._apply_tensor(output[0]), *output[1:])
        return output


class _NativeSharedExpertForwardHook:
    """Pickleable ``with_kwargs=True`` hook adding native Qwen3Moe shared-expert deltas.

    Computes ``output + sigmoid(shared_expert_gate(x)) * shared_expert(x)``
    matching ``vllm v0.34.0`` ``qwen3_moe.py:177-197`` without wrapping ``layer.mlp``
    in a ``.base_module`` container.
    """

    def __call__(
        self,
        module: Any,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
        output: Any,
    ) -> Any:
        if getattr(module, "_obf_re_rl_arch_mod_disabled", False):
            return output
        shared_expert = getattr(module, "shared_expert", None)
        shared_gate = getattr(module, "shared_expert_gate", None)
        if shared_expert is None or shared_gate is None:
            return output

        import torch  # type: ignore[import-not-found]

        hidden_states: Any = None
        if args and isinstance(args[0], torch.Tensor):
            hidden_states = args[0]
        elif kwargs:
            for key in ("hidden_states", "x", "input", "inputs"):
                val = kwargs.get(key)
                if isinstance(val, torch.Tensor):
                    hidden_states = val
                    break
            if hidden_states is None:
                for val in kwargs.values():
                    if isinstance(val, torch.Tensor):
                        hidden_states = val
                        break
        if not isinstance(hidden_states, torch.Tensor):
            return output

        ref_param = next(
            (p for p in shared_expert.parameters() if p.is_floating_point()),
            None,
        )
        x_in = hidden_states
        if ref_param is not None and (
            x_in.device != ref_param.device or x_in.dtype != ref_param.dtype
        ):
            x_in = x_in.to(device=ref_param.device, dtype=ref_param.dtype)

        delta = torch.sigmoid(shared_gate(x_in)) * shared_expert(x_in)
        if isinstance(output, tuple) and output and isinstance(output[0], torch.Tensor):
            out0 = output[0]
            if delta.device != out0.device or delta.dtype != out0.dtype:
                delta = delta.to(device=out0.device, dtype=out0.dtype)
            return (out0 + delta, *output[1:])
        if isinstance(output, torch.Tensor):
            if delta.device != output.device or delta.dtype != output.dtype:
                delta = delta.to(device=output.device, dtype=output.dtype)
            return output + delta
        return output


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
    text_cfg = (
        cfg.get("text_config") if isinstance(cfg, dict) else getattr(cfg, "text_config", None)
    )
    return text_cfg if text_cfg is not None else cfg


def _call_module_with_probe(module: Any, probe_x: Any) -> Any:
    """Call ``module(probe_x)``, falling back to ``module(hidden_states=probe_x)`` on ``TypeError``."""
    try:
        return module(probe_x)
    except TypeError:
        return module(hidden_states=probe_x)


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
    """Freeze MoE router gate weights/biases without freezing SwiGLU ``gate_proj``, shared experts, or value heads."""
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


def set_new_token_logit_mask(model: Any, active: bool) -> int:
    """Enable or disable attached ``_NewTokenLogitBiasHook`` instances on ``model``.

    Returns the number of unique logit-mask hooks updated.
    """
    seen_hooks: set[int] = set()
    updated = 0
    roots = [model]
    unwrapped = _unwrap_peft_model(model)
    if unwrapped is not model:
        roots.append(unwrapped)
    for root in roots:
        for mod in root.modules():
            hook = getattr(mod, "_obf_re_rl_new_token_logit_hook", None)
            if hook is not None and id(hook) not in seen_hooks:
                seen_hooks.add(id(hook))
                hook.active = bool(active)
                updated += 1
    return updated


# ---------------------------------------------------------------------------
# Plugin 1: special_tokens_resize
# ---------------------------------------------------------------------------


@ARCH_MOD_REGISTRY.register("special_tokens_resize")
class SpecialTokensResizePlugin(ArchModPlugin):
    """Add domain RE/tool/pass special tokens and resize embeddings & ``lm_head`` in-place.

    Supports ``mean``, ``subword_mean``, ``zero``, and ``normal`` initialization,
    independent ``lm_head_init``, optional Step-0 negative logit masking
    (``mask_new_tokens_step0`` / ``new_token_logit_bias``), and split verification
    reporting ``logits_identity_verified`` vs ``prob_distribution_identity_verified``.
    """

    name: str = "special_tokens_resize"
    _default_tokens: tuple[str, ...] = DEFAULT_RE_SPECIAL_TOKENS
    _default_init_strategy: str = "mean"
    _default_mask_new_tokens_step0: bool = False

    def __init__(self) -> None:
        self._old_vocab_size: int | None = None
        self._require_prob_identity: bool = False
        self._last_verify_details: dict[str, Any] | None = None

    def apply(
        self,
        model: Any,
        tokenizer: Any | None,
        params: dict[str, Any],
    ) -> ArchModReport:
        import torch  # type: ignore[import-not-found]
        import torch.nn as nn  # type: ignore[import-not-found]

        tokens = [str(t) for t in params.get("tokens", self._default_tokens)]
        init_strategy = str(params.get("init_strategy", self._default_init_strategy)).strip().lower()
        if init_strategy not in {"mean", "zero", "normal", "subword_mean"}:
            raise ValueError(
                f"Unsupported init_strategy {init_strategy!r}; expected 'mean', 'zero', 'normal', or 'subword_mean'."
            )
        lm_head_init_raw = params.get("lm_head_init")
        if lm_head_init_raw is None:
            lm_head_init = "zero" if init_strategy == "subword_mean" else "match"
        else:
            lm_head_init = str(lm_head_init_raw).strip().lower()
        if lm_head_init not in {"match", "zero", "mean", "normal", "subword_mean"}:
            raise ValueError(
                f"Unsupported lm_head_init {lm_head_init!r}; expected 'match', 'zero', 'mean', 'normal', or 'subword_mean'."
            )

        train_embeddings = bool(params.get("train_embeddings", True))
        train_new_tokens_only = bool(params.get("train_new_tokens_only", False))
        pad_to_multiple = params.get("pad_to_multiple_of")
        mask_new_tokens_step0 = bool(
            params.get("mask_new_tokens_step0", self._default_mask_new_tokens_step0)
        )
        raw_bias = params.get("new_token_logit_bias")
        new_token_logit_bias: float | None
        if raw_bias is not None:
            new_token_logit_bias = float(raw_bias)
            if not math.isfinite(new_token_logit_bias):
                raise ValueError(
                    f"new_token_logit_bias must be finite (not NaN or inf), got {new_token_logit_bias!r}."
                )
        elif mask_new_tokens_step0:
            new_token_logit_bias = -50.0
        else:
            new_token_logit_bias = None
        require_prob_identity = bool(params.get("require_prob_identity", False))
        self._require_prob_identity = bool(
            require_prob_identity or mask_new_tokens_step0 or (new_token_logit_bias is not None)
        )

        root, _emb_path, old_emb = _find_input_embedding(model)
        lm_head_info = _find_lm_head(model)

        old_vocab_size = int(old_emb.num_embeddings)
        emb_dim = int(old_emb.embedding_dim)
        self._old_vocab_size = old_vocab_size

        # CRITICAL: Encode constituent subwords BEFORE adding the new tokens to tokenizer,
        # otherwise tokenizer.encode(tok) would encode to [new_token_id] >= old_vocab_size.
        pre_encoded_subwords: dict[str, list[int]] = {}
        if (
            (init_strategy == "subword_mean" or lm_head_init == "subword_mean")
            and tokenizer is not None
            and callable(getattr(tokenizer, "encode", None))
        ):
            for tok in tokens:
                cleaned = tok.strip("<>[]/ ").replace("_", " ").replace("-", " ").strip() or tok
                try:
                    raw_ids = tokenizer.encode(cleaned, add_special_tokens=False)
                except TypeError:
                    raw_ids = tokenizer.encode(cleaned)
                except Exception:
                    raw_ids = []
                valid_ids = [int(i) for i in raw_ids if 0 <= int(i) < old_vocab_size]
                if valid_ids:
                    pre_encoded_subwords[tok] = valid_ids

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

        # Map each newly assigned row index [old_vocab_size, target_vocab_size) to its pre-encoded subwords.
        row_to_subwords: dict[int, list[int]] = {}
        if pre_encoded_subwords:
            vocab_map: Mapping[str, Any] | None = None
            if tokenizer is not None:
                if callable(getattr(tokenizer, "get_vocab", None)):
                    with contextlib.suppress(Exception):
                        cand_vocab = tokenizer.get_vocab()
                        if isinstance(cand_vocab, Mapping):
                            vocab_map = cand_vocab
                if vocab_map is None and isinstance(getattr(tokenizer, "_vocab", None), Mapping):
                    vocab_map = tokenizer._vocab
            for idx, tok in enumerate(tokens):
                sub_ids = pre_encoded_subwords.get(tok)
                if not sub_ids:
                    continue
                tid: Any = None
                if tokenizer is not None and callable(getattr(tokenizer, "convert_tokens_to_ids", None)):
                    with contextlib.suppress(Exception):
                        tid = tokenizer.convert_tokens_to_ids(tok)
                if not isinstance(tid, int) and vocab_map is not None:
                    tid = vocab_map.get(tok)
                if not isinstance(tid, int) and tokenizer is None:
                    tid = old_vocab_size + idx
                if isinstance(tid, int) and old_vocab_size <= tid < target_vocab_size:
                    row_to_subwords[tid] = sub_ids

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
            elif init_strategy == "subword_mean":
                mean_vec = old_emb.weight.float().mean(dim=0, keepdim=True).to(dtype)
                new_emb_weight[old_vocab_size:].copy_(mean_vec.expand(n_new, -1))
                for tid, sub_ids in row_to_subwords.items():
                    sub_vec = old_emb.weight[sub_ids].float().mean(dim=0).to(dtype)
                    new_emb_weight[tid].copy_(sub_vec)
            elif init_strategy == "zero":
                new_emb_weight[old_vocab_size:].zero_()
            else:
                std = float(old_emb.weight.float().std().item()) or 0.02
                new_emb_weight[old_vocab_size:].normal_(mean=0.0, std=std)

        old_emb.weight = nn.Parameter(new_emb_weight, requires_grad=train_embeddings)
        old_emb.num_embeddings = target_vocab_size
        old_emb._obf_re_rl_resized_embedding = True
        old_emb._obf_re_rl_old_vocab_size = old_vocab_size
        old_emb._obf_re_rl_new_vocab_size = target_vocab_size
        old_emb._obf_re_rl_train_enabled = train_embeddings
        old_emb._obf_re_rl_train_new_tokens_only = train_new_tokens_only

        if train_embeddings and train_new_tokens_only:
            old_emb.weight.register_hook(_RowSliceGradMaskHook(old_vocab_size))

        # Resize lm_head IN-PLACE if present, preserving tied weights and custom subclasses/hooks.
        lm_head_resized = False
        logit_bias_hook_attached = False
        effective_head_init = init_strategy if lm_head_init == "match" else lm_head_init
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
                    if effective_head_init == "mean":
                        mean_w = old_head.weight.float().mean(dim=0, keepdim=True).to(head_dtype)
                        new_head_weight[old_vocab_size:].copy_(mean_w.expand(n_new, -1))
                    elif effective_head_init == "subword_mean":
                        mean_w = old_head.weight.float().mean(dim=0, keepdim=True).to(head_dtype)
                        new_head_weight[old_vocab_size:].copy_(mean_w.expand(n_new, -1))
                        for tid, sub_ids in row_to_subwords.items():
                            sub_w = old_head.weight[sub_ids].float().mean(dim=0).to(head_dtype)
                            new_head_weight[tid].copy_(sub_w)
                    elif effective_head_init == "zero":
                        new_head_weight[old_vocab_size:].zero_()
                    else:
                        std = float(old_head.weight.float().std().item()) or 0.02
                        new_head_weight[old_vocab_size:].normal_(mean=0.0, std=std)
                old_head.weight = nn.Parameter(new_head_weight, requires_grad=train_embeddings)
                if train_embeddings and train_new_tokens_only:
                    old_head.weight.register_hook(_RowSliceGradMaskHook(old_vocab_size))

            # Clean up any previously attached logit-bias hook before configuring masking.
            stale_handle = getattr(old_head, "_obf_re_rl_new_token_logit_handle", None)
            if stale_handle is not None and callable(getattr(stale_handle, "remove", None)):
                with contextlib.suppress(Exception):
                    stale_handle.remove()
                old_head._obf_re_rl_new_token_logit_handle = None
                old_head._obf_re_rl_new_token_logit_hook = None

            if has_bias and old_head.bias is not None:
                bias_device = old_head.bias.device
                bias_dtype = old_head.bias.dtype
                new_bias = torch.empty((target_vocab_size,), device=bias_device, dtype=bias_dtype)
                with torch.no_grad():
                    new_bias[:old_vocab_size].copy_(old_head.bias)
                    if new_token_logit_bias is not None:
                        new_bias[old_vocab_size:].fill_(new_token_logit_bias)
                    elif effective_head_init == "mean":
                        mean_b = old_head.bias.float().mean().to(bias_dtype)
                        new_bias[old_vocab_size:].fill_(float(mean_b.item()))
                    elif effective_head_init == "subword_mean":
                        mean_b = old_head.bias.float().mean().to(bias_dtype)
                        new_bias[old_vocab_size:].fill_(float(mean_b.item()))
                        for tid, sub_ids in row_to_subwords.items():
                            new_bias[tid] = old_head.bias[sub_ids].float().mean().to(bias_dtype)
                    else:
                        new_bias[old_vocab_size:].zero_()
                old_head.bias = nn.Parameter(new_bias, requires_grad=train_embeddings)
                if train_embeddings and train_new_tokens_only:
                    old_head.bias.register_hook(_RowSliceGradMaskHook(old_vocab_size))
            elif new_token_logit_bias is not None:
                # Keep lm_head.bias as None for vLLM compatibility; mask via pickleable forward hook.
                bias_hook = _NewTokenLogitBiasHook(
                    old_vocab_size=old_vocab_size,
                    bias=new_token_logit_bias,
                    active=True,
                )
                bias_handle = old_head.register_forward_hook(bias_hook)
                old_head._obf_re_rl_new_token_logit_hook = bias_hook
                old_head._obf_re_rl_new_token_logit_handle = bias_handle
                logit_bias_hook_attached = True

            old_head._obf_re_rl_resized_lm_head = True
            old_head._obf_re_rl_old_vocab_size = old_vocab_size
            old_head._obf_re_rl_new_vocab_size = target_vocab_size
            old_head._obf_re_rl_train_enabled = train_embeddings
            old_head._obf_re_rl_train_new_tokens_only = train_new_tokens_only
            old_head._obf_re_rl_tied_embedding = tied_weights
            lm_head_resized = True

        # Update config vocab_size cleanly.
        cfg = _get_text_config(model)
        if cfg is not None:
            if isinstance(cfg, dict):
                cfg["vocab_size"] = target_vocab_size
            elif hasattr(cfg, "vocab_size"):
                cfg.vocab_size = target_vocab_size
        top_cfg = getattr(root, "config", None)
        if top_cfg is not None and top_cfg is not cfg:
            if isinstance(top_cfg, dict) and "vocab_size" in top_cfg:
                top_cfg["vocab_size"] = target_vocab_size
            elif hasattr(top_cfg, "vocab_size"):
                top_cfg.vocab_size = target_vocab_size

        reported_lm_head_init: str | None = (
            "tied" if tied_weights else (effective_head_init if lm_head_resized else None)
        )
        total_after, trainable_after = count_parameters(model)
        added_params = max(0, total_after - total_before)
        initial_verified = not (require_prob_identity and new_token_logit_bias is None)
        return ArchModReport(
            name=self.name,
            applied=True,
            added_params=added_params,
            trainable_params=trainable_after,
            identity_verified=initial_verified,
            details={
                "old_vocab_size": old_vocab_size,
                "new_vocab_size": target_vocab_size,
                "tokens_requested": tokens,
                "tokens_added": added_tokens_count,
                "init_strategy": init_strategy,
                "lm_head_init": reported_lm_head_init,
                "tied_weights": tied_weights,
                "lm_head_resized": lm_head_resized,
                "embedding_class": emb_cls_name,
                "preserved_embedding_subclass": preserved_emb_subclass,
                "train_embeddings": train_embeddings,
                "train_new_tokens_only": train_new_tokens_only,
                "new_token_logit_bias": new_token_logit_bias,
                "mask_new_tokens_step0": mask_new_tokens_step0,
                "require_prob_identity": require_prob_identity,
                "logit_bias_hook_attached": logit_bias_hook_attached,
                "subword_initialized_rows": len(row_to_subwords),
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
        """Verify both original-vocabulary logits and full softmax probability distribution."""
        new_outputs = run_model_forward(model, sample_inputs)
        logits_ok, max_logit_diff = compare_outputs_close(
            reference_outputs,
            new_outputs,
            atol=atol,
            rtol=rtol,
            vocab_slice=self._old_vocab_size,
        )
        prob_info = compare_prob_distributions_close(
            reference_outputs,
            new_outputs,
            vocab_slice=self._old_vocab_size,
            prob_atol=atol,
            mass_atol=atol,
        )
        prob_ok = bool(prob_info["prob_distribution_identity_verified"])
        self._last_verify_details = {
            "logits_identity_verified": bool(logits_ok),
            "prob_distribution_identity_verified": prob_ok,
            "max_logit_diff": float(max_logit_diff),
            "max_prob_diff": float(prob_info["max_prob_diff"]),
            "new_token_prob_mass": float(prob_info["new_token_prob_mass"]),
        }
        if self._require_prob_identity:
            return bool(logits_ok and prob_ok)
        return bool(logits_ok)


@ARCH_MOD_REGISTRY.register("semantic_domain_vocab_extension")
class SemanticDomainVocabExtensionPlugin(SpecialTokensResizePlugin):
    """ARCH-3 semantic domain vocabulary extension with ``subword_mean`` & Step-0 prob identity."""

    name: str = "semantic_domain_vocab_extension"
    _default_tokens: tuple[str, ...] = DEFAULT_DOMAIN_SPECIAL_TOKENS
    _default_init_strategy: str = "subword_mean"
    _default_mask_new_tokens_step0: bool = True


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

    # Also zero any 3D packed MoE down_proj / non-Linear residual output parameters
    # (e.g. transformers v5 `mlp.experts.down_proj` nn.Parameter or `custom.down_proj.weight`).
    def _matches_pat(seg: str) -> bool:
        if not seg or "norm" in seg or seg.startswith("ln_"):
            return False
        return any((seg == "dense" if pat == "dense" else pat in seg) for pat in zero_init_patterns)

    for pname, param in block.named_parameters():
        if pname in zeroed or any(pname.startswith(f"{z}.") for z in zeroed):
            continue
        if not param.is_floating_point():
            continue
        parts = [part.lower() for part in pname.split(".")]
        param_leaf = parts[-1]
        parent_leaf = parts[-2] if len(parts) >= 2 else ""
        matched_packed = _matches_pat(param_leaf) or (
            param_leaf in {"weight", "bias"} and _matches_pat(parent_leaf)
        )
        if matched_packed:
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


def _build_dense_swiglu_mlp_class() -> type[Any]:
    import torch.nn as nn  # type: ignore[import-not-found]
    import torch.nn.functional as F  # type: ignore[import-not-found]

    class _DenseSwiGLUMLP(nn.Module):
        """Native vLLM-compatible dense SwiGLU MLP for ``mlp_only_layers`` (ARCH-4)."""

        def __init__(
            self,
            hidden_size: int,
            intermediate_size: int,
            *,
            return_tuple: bool = False,
            dtype: Any = None,
            device: Any = None,
        ) -> None:
            super().__init__()
            self.hidden_size = int(hidden_size)
            self.intermediate_size = int(intermediate_size)
            self.return_tuple = bool(return_tuple)
            self._obf_re_rl_dense_mlp = True
            self.gate_proj = nn.Linear(
                self.hidden_size,
                self.intermediate_size,
                bias=False,
                dtype=dtype,
                device=device,
            )
            self.up_proj = nn.Linear(
                self.hidden_size,
                self.intermediate_size,
                bias=False,
                dtype=dtype,
                device=device,
            )
            self.down_proj = nn.Linear(
                self.intermediate_size,
                self.hidden_size,
                bias=False,
                dtype=dtype,
                device=device,
            )
            nn.init.kaiming_uniform_(self.gate_proj.weight, a=math.sqrt(5))
            nn.init.kaiming_uniform_(self.up_proj.weight, a=math.sqrt(5))
            nn.init.zeros_(self.down_proj.weight)

        def forward(self, x: Any) -> Any:
            w_dtype = self.gate_proj.weight.dtype
            w_device = self.gate_proj.weight.device
            x_in = x if (x.dtype == w_dtype and x.device == w_device) else x.to(device=w_device, dtype=w_dtype)
            out = self.down_proj(F.silu(self.gate_proj(x_in)) * self.up_proj(x_in))
            if out.dtype != x.dtype:
                out = out.to(x.dtype)
            if self.return_tuple:
                return (out, None)
            return out

    _DenseSwiGLUMLP.__qualname__ = "_DenseSwiGLUMLP"
    _DenseSwiGLUMLP.__module__ = __name__
    globals()["_DenseSwiGLUMLP"] = _DenseSwiGLUMLP
    return _DenseSwiGLUMLP


_DENSE_SWIGLU_MLP_CLS_CACHE: type[Any] | None = None


def get_dense_swiglu_mlp_cls() -> type[Any]:
    """Lazily construct and cache the pickleable ``_DenseSwiGLUMLP`` class."""
    global _DENSE_SWIGLU_MLP_CLS_CACHE
    if _DENSE_SWIGLU_MLP_CLS_CACHE is None:
        _DENSE_SWIGLU_MLP_CLS_CACHE = _build_dense_swiglu_mlp_class()
    return _DENSE_SWIGLU_MLP_CLS_CACHE


@ARCH_MOD_REGISTRY.register("identity_block_expansion")
class IdentityBlockExpansionPlugin(ArchModPlugin):
    """LLaMA-Pro style zero-initialized residual transformer block expansion.

    Clones selected decoder layers, safely dequantizes any 4-bit/8-bit quantized
    linear modules inside cloned blocks back to float ``nn.Linear``, optionally
    replaces MoE MLPs with dense SwiGLU blocks (``dense_mlp_only=True``, ARCH-4),
    and zero-initializes attention/MLP output projections (``o_proj``, ``down_proj``,
    etc.), guaranteeing bit-exact Step-0 identity while injecting trainable capacity.
    """

    name: str = "identity_block_expansion"
    _default_strategy: str = "interleaved"
    _default_dense_mlp_only: bool = False

    def apply(
        self,
        model: Any,
        tokenizer: Any | None,
        params: dict[str, Any],
    ) -> ArchModReport:
        import torch  # type: ignore[import-not-found]
        import torch.nn as nn  # type: ignore[import-not-found]

        root, layers_path, old_layers = _find_transformer_layers(model)
        num_existing = len(old_layers)
        strategy = str(params.get("strategy", self._default_strategy)).lower()
        dense_mlp_only = bool(params.get("dense_mlp_only", self._default_dense_mlp_only))
        explicit_inter_raw = params.get("intermediate_size")
        explicit_inter: int | None = None
        if explicit_inter_raw is not None:
            explicit_inter = int(explicit_inter_raw)
            if explicit_inter <= 0:
                raise ValueError(f"intermediate_size must be > 0, got {explicit_inter}.")
        freeze_base = bool(params.get("freeze_base_layers", False))
        train_new = bool(params.get("train_new_layers", True))
        explicit_dtype = params.get("expanded_block_dtype")
        zero_patterns = tuple(
            str(p).lower() for p in params.get("zero_init_patterns", DEFAULT_ZERO_INIT_PATTERNS)
        )
        target_attr_names = tuple(
            str(a) for a in params.get("target_attr_names", DEFAULT_MLP_ATTR_NAMES)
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

        # Build expanded layer list cleanly while tracking original -> new index mapping.
        insert_counts: dict[int, int] = {}
        for idx in source_indices:
            insert_counts[idx] = insert_counts.get(idx, 0) + 1

        cfg = _get_text_config(model)
        dense_cls = get_dense_swiglu_mlp_cls() if dense_mlp_only else None
        dense_inter_used: int | None = None

        new_layer_list: list[Any] = []
        orig_to_all_new_indices: dict[int, list[int]] = {}
        inserted_positions: list[int] = []
        zeroed_by_layer: dict[str, list[str]] = {}
        dequantized_by_layer: dict[str, list[str]] = {}
        cloned_blocks: list[Any] = []

        for orig_idx, layer in enumerate(old_layers):
            orig_pos = len(new_layer_list)
            orig_to_all_new_indices[orig_idx] = [orig_pos]
            new_layer_list.append(layer)
            for _copy_k in range(insert_counts.get(orig_idx, 0)):
                cloned = copy.deepcopy(layer)
                # Dequantize any BnB 4-bit/8-bit quantized modules in the cloned block BEFORE
                # replacing/zero-initializing outputs and enabling gradients.
                dequantized_names = _dequantize_cloned_block(
                    cloned,
                    fallback_model=root,
                    explicit_dtype=explicit_dtype,
                )

                source_returned_tuple = False
                replaced_dense_mlp: Any = None
                probe_x: Any = None

                if dense_mlp_only and dense_cls is not None:
                    target_attr: str | None = None
                    source_mlp: Any = None
                    for attr in target_attr_names:
                        cand = getattr(cloned, attr, None)
                        if cand is not None:
                            target_attr = attr
                            source_mlp = cand
                            break
                    if target_attr is not None and source_mlp is not None:
                        h_size = _infer_hidden_size(model, cloned)
                        float_p = next(
                            (p for p in source_mlp.parameters() if p.is_floating_point()),
                            None,
                        )
                        if float_p is None:
                            float_p = next(
                                (p for p in cloned.parameters() if p.is_floating_point()),
                                None,
                            )
                        if float_p is None:
                            float_p = next(
                                (p for p in root.parameters() if p.is_floating_point()),
                                None,
                            )
                        dev = float_p.device if float_p is not None else None
                        dt = _parse_torch_dtype(explicit_dtype) or (
                            float_p.dtype if float_p is not None else torch.float32
                        )

                        if explicit_inter is not None:
                            dense_inter = explicit_inter
                        else:
                            cfg_inter = (
                                cfg.get("intermediate_size")
                                if isinstance(cfg, dict)
                                else getattr(cfg, "intermediate_size", None)
                            )
                            src_gate = getattr(source_mlp, "gate_proj", None)
                            src_out = getattr(src_gate, "out_features", None)
                            if isinstance(cfg_inter, int) and cfg_inter > 0:
                                dense_inter = int(cfg_inter)
                            elif isinstance(src_out, int) and src_out > 0:
                                dense_inter = int(src_out)
                            else:
                                dense_inter = 4 * h_size
                        dense_inter_used = dense_inter

                        # Probe with batch size 1 so 2-tuple unpacking cannot accidentally slice batch dim!
                        probe_x = torch.zeros(1, 3, h_size, device=dev, dtype=dt)
                        src_was_train = bool(getattr(source_mlp, "training", False))
                        try:
                            source_mlp.eval()
                            with torch.no_grad():
                                src_out_val = _call_module_with_probe(source_mlp, probe_x)
                            source_returned_tuple = isinstance(src_out_val, tuple)
                        except Exception:
                            source_returned_tuple = False
                        finally:
                            if src_was_train:
                                source_mlp.train()

                        replaced_dense_mlp = dense_cls(
                            hidden_size=h_size,
                            intermediate_size=dense_inter,
                            return_tuple=False,
                            dtype=dt,
                            device=dev,
                        )
                        setattr(cloned, target_attr, replaced_dense_mlp)

                zeroed_names = _zero_init_residual_outputs(cloned, zero_patterns)

                # Auto-detect if cloned decoder layer unconditionally unpacks a 2-tuple from its MLP.
                if (
                    dense_mlp_only
                    and source_returned_tuple
                    and replaced_dense_mlp is not None
                    and probe_x is not None
                ):
                    blk_was_train = bool(getattr(cloned, "training", False))
                    mlp_returned = False
                    candidate_need_tuple = False
                    need_tuple = False

                    def _mark_mlp_returned(_mod: Any, _inp: Any, _out: Any) -> None:
                        nonlocal mlp_returned
                        mlp_returned = True

                    try:
                        probe_handle = replaced_dense_mlp.register_forward_hook(_mark_mlp_returned)
                        try:
                            cloned.eval()
                            with torch.no_grad():
                                blk_out = cloned(probe_x)
                            blk_t = blk_out[0] if isinstance(blk_out, tuple) else blk_out
                            if mlp_returned and (
                                not isinstance(blk_t, torch.Tensor) or blk_t.shape != probe_x.shape
                            ):
                                candidate_need_tuple = True
                        except (TypeError, ValueError):
                            # Only treat unpacking TypeError/ValueError as tuple-return evidence if
                            # replaced_dense_mlp actually ran and returned a bare Tensor during cloned(probe_x)!
                            candidate_need_tuple = mlp_returned
                        except Exception:
                            candidate_need_tuple = False
                        finally:
                            probe_handle.remove()

                        if candidate_need_tuple:
                            replaced_dense_mlp.return_tuple = True
                            try:
                                cloned.eval()
                                with torch.no_grad():
                                    retry_out = cloned(probe_x)
                                retry_t = (
                                    retry_out[0] if isinstance(retry_out, tuple) else retry_out
                                )
                                need_tuple = (
                                    isinstance(retry_t, torch.Tensor)
                                    and retry_t.shape == probe_x.shape
                                )
                            except Exception:
                                need_tuple = False
                            finally:
                                replaced_dense_mlp.return_tuple = need_tuple
                    finally:
                        if blk_was_train:
                            cloned.train()

                for param in cloned.parameters():
                    if param.is_floating_point() or param.is_complex():
                        param.requires_grad = train_new
                cloned._obf_re_rl_expanded_block = True
                cloned._obf_re_rl_zeroed_projections = list(zeroed_names)
                cloned._obf_re_rl_train_enabled = train_new
                if dense_mlp_only:
                    cloned._obf_re_rl_dense_expanded_block = True

                pos = len(new_layer_list)
                new_layer_list.append(cloned)
                orig_to_all_new_indices[orig_idx].append(pos)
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

        # Update config layer count, hybrid layer_types, mlp_only_layers, and intermediate_size.
        def _cfg_has(c: Any, key: str) -> bool:
            return (key in c) if isinstance(c, dict) else hasattr(c, key)

        def _cfg_get(c: Any, key: str, default: Any = None) -> Any:
            return c.get(key, default) if isinstance(c, dict) else getattr(c, key, default)

        def _cfg_set(c: Any, key: str, value: Any) -> None:
            if isinstance(c, dict):
                c[key] = value
            else:
                setattr(c, key, value)

        new_num_layers = len(new_layer_list)
        if cfg is not None:
            if isinstance(cfg, dict):
                cfg["num_hidden_layers"] = new_num_layers
            elif hasattr(cfg, "num_hidden_layers"):
                cfg.num_hidden_layers = new_num_layers
            elif hasattr(cfg, "n_layer"):
                cfg.n_layer = new_num_layers
        top_cfg = getattr(root, "config", None)
        has_distinct_top = top_cfg is not None and top_cfg is not cfg
        if has_distinct_top and _cfg_has(top_cfg, "num_hidden_layers"):
            _cfg_set(top_cfg, "num_hidden_layers", new_num_layers)

        # Expand hybrid layer_types wherever it is already defined with length == num_existing.
        for cfg_obj in (cfg, top_cfg) if has_distinct_top else (cfg,):
            if cfg_obj is None:
                continue
            lt = _cfg_get(cfg_obj, "layer_types", None)
            if isinstance(lt, list) and len(lt) == num_existing:
                new_lt: list[Any] = []
                for orig_idx, entry in enumerate(lt):
                    new_lt.append(entry)
                    for _ in range(insert_counts.get(orig_idx, 0)):
                        new_lt.append(entry)
                _cfg_set(cfg_obj, "layer_types", new_lt)

        # Compute merged mlp_only_layers ONCE from primary text config (never clobbered by top_cfg!).
        updated_mlp_only: list[int] | None = None
        existing_mlp_only = _cfg_get(cfg, "mlp_only_layers", None) if cfg is not None else None
        if existing_mlp_only is not None or dense_mlp_only:
            remapped: list[int] = []
            for i in existing_mlp_only or []:
                remapped.extend(orig_to_all_new_indices.get(int(i), [int(i)]))
            if dense_mlp_only:
                remapped.extend(inserted_positions)
            updated_mlp_only = sorted(set(remapped))
            if cfg is not None:
                _cfg_set(cfg, "mlp_only_layers", list(updated_mlp_only))
            if has_distinct_top and _cfg_has(top_cfg, "mlp_only_layers"):
                _cfg_set(top_cfg, "mlp_only_layers", list(updated_mlp_only))

        if dense_mlp_only and dense_inter_used is not None:
            if cfg is not None:
                _cfg_set(cfg, "intermediate_size", dense_inter_used)
            if has_distinct_top and _cfg_has(top_cfg, "intermediate_size"):
                _cfg_set(top_cfg, "intermediate_size", dense_inter_used)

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
        details: dict[str, Any] = {
            "layers_path": layers_path,
            "old_num_layers": num_existing,
            "new_num_layers": new_num_layers,
            "inserted_positions": inserted_positions,
            "source_indices": source_indices,
            "strategy": strategy,
            "dense_mlp_only": dense_mlp_only,
            "freeze_base_layers": freeze_base,
            "zeroed_projections": zeroed_by_layer,
            "dequantized_modules": dequantized_by_layer,
        }
        if dense_mlp_only and dense_inter_used is not None:
            details["dense_intermediate_size"] = dense_inter_used
        if updated_mlp_only is not None:
            details["mlp_only_layers"] = updated_mlp_only

        return ArchModReport(
            name=self.name,
            applied=True,
            added_params=max(0, total_after - total_before),
            trainable_params=trainable_after,
            identity_verified=block_identity_ok,
            details=details,
        )


@ARCH_MOD_REGISTRY.register("dense_top_block_expansion")
class DenseTopBlockExpansionPlugin(IdentityBlockExpansionPlugin):
    """ARCH-4 zero-init dense SwiGLU top-block expansion updating ``mlp_only_layers``."""

    name: str = "dense_top_block_expansion"
    _default_strategy: str = "top"
    _default_dense_mlp_only: bool = True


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
            self._obf_re_rl_arch_mod_disabled = False
            self._obf_re_rl_train_enabled = True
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
            if getattr(self, "_obf_re_rl_arch_mod_disabled", False):
                return base_out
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

    _SharedDomainExpertAdapter.__qualname__ = "_SharedDomainExpertAdapter"
    _SharedDomainExpertAdapter.__module__ = __name__
    globals()["_SharedDomainExpertAdapter"] = _SharedDomainExpertAdapter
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

    Also supports ``mode="native_widen"`` (ARCH-1+) and ``mode="native_inject"``
    (ARCH-2) delegation, plus freezing MoE routers and PLE/vision towers.
    """

    name: str = "moe_shared_expert_adapter"

    def apply(
        self,
        model: Any,
        tokenizer: Any | None,
        params: dict[str, Any],
    ) -> ArchModReport:
        raw_mode = params.get("mode")
        mode = "legacy" if raw_mode is None else str(raw_mode).strip().lower()
        if mode == "native_widen":
            rep = NativeSharedExpertWidthExpansionPlugin().apply(model, tokenizer, params)
            rep.name = self.name
            rep.details["mode"] = "native_widen"
            rep.details["delegated_plugin"] = "native_shared_expert_width_expansion"
            return rep
        if mode == "native_inject":
            rep = NativeQwen3MoeSharedExpertInjectionPlugin().apply(model, tokenizer, params)
            rep.name = self.name
            rep.details["mode"] = "native_inject"
            rep.details["delegated_plugin"] = "native_qwen3_moe_shared_expert_injection"
            return rep
        if mode not in {"legacy", "adapter", "wrapper"}:
            raise ValueError(
                f"Unsupported moe_shared_expert_adapter mode {mode!r}; "
                "expected 'legacy', 'native_widen', or 'native_inject'."
            )

        import torch  # type: ignore[import-not-found]

        adapter_cls = get_shared_domain_expert_adapter_cls()
        intermediate_size = int(params.get("intermediate_size", 256))
        if intermediate_size <= 0:
            raise ValueError(f"intermediate_size must be > 0, got {intermediate_size}.")
        gate_init = float(params.get("gate_init", 1.0))
        if not math.isfinite(gate_init):
            raise ValueError(f"gate_init must be finite, got {gate_init!r}.")
        freeze_base_mlp = bool(params.get("freeze_base_mlp", False))
        freeze_routers = bool(params.get("freeze_routers", True))
        freeze_ple = bool(params.get("freeze_ple", True))
        target_attr_names = tuple(
            str(a) for a in params.get("target_attr_names", DEFAULT_MLP_ATTR_NAMES)
        )
        layer_indices_raw = params.get("layer_indices")
        selected_indices = (
            {int(i) for i in layer_indices_raw} if layer_indices_raw is not None else None
        )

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
            was_train = bool(adapter.training)
            try:
                adapter.eval()
                probe_x = torch.randn(1, 3, hidden_size, device=device, dtype=dtype or torch.float32)
                with torch.no_grad():
                    base_y = target_mod(probe_x)
                    wrap_y = adapter(probe_x)
                ok, _ = compare_outputs_close(base_y, wrap_y, atol=1e-5, rtol=1e-4)
                identity_checks.append(ok)
            except Exception:
                identity_checks.append(False)
            finally:
                if was_train:
                    adapter.train()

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
        def _parse_finite_float(raw: Any, param_name: str) -> float:
            if isinstance(raw, bool):
                raise ValueError(
                    f"RoPE parameter {param_name} must be a finite number, got {raw!r}."
                )
            try:
                val = float(raw)
            except (TypeError, ValueError, OverflowError) as exc:
                raise ValueError(
                    f"RoPE parameter {param_name} must be a finite number, got {raw!r}."
                ) from exc
            if not math.isfinite(val):
                raise ValueError(f"RoPE parameter {param_name} must be finite, got {val!r}.")
            return val

        def _parse_positive_int(raw: Any, param_name: str) -> int:
            if isinstance(raw, bool):
                raise ValueError(
                    f"{param_name} must be a finite positive integer, got {raw!r}."
                )
            if isinstance(raw, int):
                parsed = raw
            elif isinstance(raw, float):
                if not math.isfinite(raw) or not raw.is_integer():
                    raise ValueError(
                        f"{param_name} must be a finite positive integer, got {raw!r}."
                    )
                parsed = int(raw)
            elif isinstance(raw, str):
                stripped = raw.strip()
                try:
                    parsed = int(stripped)
                except ValueError:
                    try:
                        parsed_f = float(stripped)
                    except (ValueError, OverflowError) as exc:
                        raise ValueError(
                            f"{param_name} must be a finite positive integer, got {raw!r}."
                        ) from exc
                    if not math.isfinite(parsed_f) or not parsed_f.is_integer():
                        raise ValueError(
                            f"{param_name} must be a finite positive integer, got {raw!r}."
                        ) from None
                    parsed = int(parsed_f)
            else:
                raise ValueError(
                    f"{param_name} must be a finite positive integer, got {raw!r}."
                )
            if parsed <= 0:
                raise ValueError(f"{param_name} must be > 0, got {parsed}.")
            return parsed

        # --- Phase 1: Pure read-only validation (zero mutation to root/config/submodules) ---
        scaling_type = str(params.get("scaling_type", "yarn")).lower()
        if scaling_type not in {"yarn", "dynamic", "linear"}:
            raise ValueError(
                f"Unsupported RoPE scaling_type {scaling_type!r}; expected 'yarn', 'dynamic', or 'linear'."
            )

        factor = _parse_finite_float(params.get("factor", 2.0), "factor")
        if factor < 1.0:
            raise ValueError(f"RoPE scaling factor must be finite and >= 1.0, got {factor!r}.")

        beta_fast = _parse_finite_float(params.get("beta_fast", 32.0), "beta_fast")
        beta_slow = _parse_finite_float(params.get("beta_slow", 1.0), "beta_slow")
        mscale = _parse_finite_float(params.get("mscale", 1.0), "mscale")
        mscale_all_dim = _parse_finite_float(params.get("mscale_all_dim", 0.0), "mscale_all_dim")
        update_max_pos = bool(params.get("update_max_position_embeddings", True))

        def _cfg_get(c: Any, key: str, default: Any = None) -> Any:
            if isinstance(c, dict):
                return c.get(key, default)
            return getattr(c, key, default)

        def _cfg_set(c: Any, key: str, value: Any) -> None:
            if isinstance(c, dict):
                c[key] = value
            else:
                setattr(c, key, value)

        root = _unwrap_peft_model(model)
        cfg = _get_text_config(model)  # Pure read-only; defer root.config synthesis to Phase 2.

        raw_orig_max_pos = params.get("original_max_position_embeddings")
        if raw_orig_max_pos is None:
            cfg_max_pos = (
                _cfg_get(cfg, "max_position_embeddings", None) if cfg is not None else None
            )
            raw_orig_max_pos = 4096 if cfg_max_pos is None else cfg_max_pos
        orig_max_pos = _parse_positive_int(raw_orig_max_pos, "original_max_position_embeddings")

        try:
            scaled_max_pos_f = float(orig_max_pos) * factor
        except OverflowError as exc:
            raise ValueError(
                f"Scaled max_position_embeddings overflows finite range "
                f"(original_max_position_embeddings={orig_max_pos!r}, factor={factor!r})."
            ) from exc
        if not math.isfinite(scaled_max_pos_f) or scaled_max_pos_f <= 0.0:
            raise ValueError(
                f"Scaled max_position_embeddings must be finite and > 0 "
                f"(original_max_position_embeddings={orig_max_pos!r}, factor={factor!r}, "
                f"got {scaled_max_pos_f!r})."
            )
        new_max_pos = int(round(scaled_max_pos_f))
        if new_max_pos <= 0:
            raise ValueError(f"Scaled max_position_embeddings must be > 0, got {new_max_pos}.")

        prev_rope_scaling = (
            copy.deepcopy(_cfg_get(cfg, "rope_scaling", None)) if cfg is not None else None
        )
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

        # --- Phase 2: Commit mutations (only reached after all validations pass) ---
        if cfg is None:
            cfg = SimpleNamespace(max_position_embeddings=orig_max_pos, rope_scaling=None)
            root.config = cfg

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


# ---------------------------------------------------------------------------
# Plugin 5 (ARCH-1+): native_shared_expert_width_expansion (decoder + MTP)
# ---------------------------------------------------------------------------


def _find_mtp_layers(root: Any) -> list[tuple[str, Any]]:
    """Discover multi-token-prediction (MTP) layers for co-expanding ``shared_expert``."""
    import torch.nn as nn  # type: ignore[import-not-found]

    found: list[tuple[str, Any]] = []
    seen_ids: set[int] = set()
    list_paths = (
        "mtp.layers",
        "model.mtp.layers",
        "model.language_model.mtp.layers",
        "language_model.mtp.layers",
        "language_model.model.mtp.layers",
    )
    for path in list_paths:
        mod = _get_nested_attr(root, path)
        if isinstance(mod, nn.ModuleList) and len(mod) > 0:
            for idx, layer in enumerate(mod):
                if id(layer) not in seen_ids:
                    seen_ids.add(id(layer))
                    found.append((f"{path}.{idx}", layer))

    if not found:
        single_paths = (
            "mtp",
            "model.mtp",
            "model.language_model.mtp",
            "language_model.mtp",
        )
        for path in single_paths:
            mod = _get_nested_attr(root, path)
            if mod is not None and id(mod) not in seen_ids:
                for attr in DEFAULT_MLP_ATTR_NAMES:
                    mlp = getattr(mod, attr, None)
                    if mlp is not None and getattr(mlp, "shared_expert", None) is not None:
                        seen_ids.add(id(mod))
                        found.append((path, mod))
                        break
    return found


def _unwrap_linear_module(
    parent: Any,
    attr_name: str,
    fallback_model: Any,
    *,
    dequantize: bool = True,
) -> Any:
    """Resolve ``getattr(parent, attr_name)``, unwrapping ``.base_layer`` and optionally dequantizing."""
    raw = getattr(parent, attr_name, None)
    if raw is None:
        return None
    mod = raw.base_layer if hasattr(raw, "base_layer") else raw
    if dequantize and _is_quantized_linear_module(mod):
        dt = _infer_float_dtype(mod, fallback_module=fallback_model)
        deq = _dequantize_linear_module(mod, target_dtype=dt)
        if hasattr(raw, "base_layer"):
            raw.base_layer = deq
        else:
            setattr(parent, attr_name, deq)
        return deq
    return mod


def _expand_linear_rows(
    linear: Any,
    old_d: int,
    target_d: int,
    *,
    init_std: float | None,
    train_enabled: bool,
    train_new_slice_only: bool,
) -> None:
    import torch  # type: ignore[import-not-found]
    import torch.nn as nn  # type: ignore[import-not-found]

    w = linear.weight
    new_w = torch.empty((target_d, int(linear.in_features)), device=w.device, dtype=w.dtype)
    with torch.no_grad():
        new_w[:old_d].copy_(w)
        if init_std is not None:
            new_w[old_d:].normal_(mean=0.0, std=float(init_std))
        else:
            nn.init.kaiming_uniform_(new_w[old_d:], a=math.sqrt(5))
    linear.weight = nn.Parameter(new_w, requires_grad=train_enabled)
    linear.out_features = target_d
    if train_enabled and train_new_slice_only:
        linear.weight.register_hook(_RowSliceGradMaskHook(old_d))

    if linear.bias is not None:
        b = linear.bias
        new_b = torch.zeros((target_d,), device=b.device, dtype=b.dtype)
        with torch.no_grad():
            new_b[:old_d].copy_(b)
        linear.bias = nn.Parameter(new_b, requires_grad=train_enabled)
        if train_enabled and train_new_slice_only:
            linear.bias.register_hook(_RowSliceGradMaskHook(old_d))


def _expand_linear_cols_zero(
    linear: Any,
    old_d: int,
    target_d: int,
    *,
    train_enabled: bool,
    train_new_slice_only: bool,
) -> None:
    import torch  # type: ignore[import-not-found]
    import torch.nn as nn  # type: ignore[import-not-found]

    w = linear.weight
    new_w = torch.zeros((int(linear.out_features), target_d), device=w.device, dtype=w.dtype)
    with torch.no_grad():
        new_w[:, :old_d].copy_(w)
    linear.weight = nn.Parameter(new_w, requires_grad=train_enabled)
    linear.in_features = target_d
    if train_enabled and train_new_slice_only:
        linear.weight.register_hook(_ColSliceGradMaskHook(old_d))

    if linear.bias is not None:
        linear.bias.requires_grad = False if train_new_slice_only else train_enabled


@ARCH_MOD_REGISTRY.register("native_shared_expert_width_expansion")
class NativeSharedExpertWidthExpansionPlugin(ArchModPlugin):
    """ARCH-1+: Native width co-expansion of decoder & MTP ``shared_expert`` SwiGLU layers.

    Widens ``shared_expert.{gate_proj, up_proj, down_proj}`` in-place with
    zero-initialized ``down_proj[:, old_d:]`` (exact Step-0 identity), optional
    new-slice-only gradient masks, and automatic ``mtp.layers.*.mlp.shared_expert``
    co-expansion so stock ``vllm`` ``qwen3_5_mtp`` speculative decoding loads natively.
    """

    name: str = "native_shared_expert_width_expansion"

    def apply(
        self,
        model: Any,
        tokenizer: Any | None,
        params: dict[str, Any],
    ) -> ArchModReport:
        import torch  # type: ignore[import-not-found]

        raw_target = params.get("target_intermediate_size")
        if raw_target is None:
            raw_target = params.get("intermediate_size")
        add_intermediate_size = int(params.get("add_intermediate_size", 1024))
        expand_mtp = bool(params.get("expand_mtp", True))
        train_new_slice_only = bool(params.get("train_new_slice_only", True))
        train_shared_expert = bool(params.get("train_shared_expert", True))
        train_shared_expert_gate = bool(params.get("train_shared_expert_gate", False))
        freeze_routers = bool(params.get("freeze_routers", True))
        freeze_ple = bool(params.get("freeze_ple", True))
        init_std_raw = params.get("init_std")
        init_std: float | None = None
        if init_std_raw is not None:
            init_std = float(init_std_raw)
            if not math.isfinite(init_std) or init_std <= 0.0:
                raise ValueError(f"init_std must be finite and > 0, got {init_std!r}.")
        target_attr_names = tuple(
            str(a) for a in params.get("target_attr_names", DEFAULT_MLP_ATTR_NAMES)
        )
        layer_indices_raw = params.get("layer_indices")
        selected_indices = (
            {int(i) for i in layer_indices_raw} if layer_indices_raw is not None else None
        )

        root, layers_path, layers = _find_transformer_layers(model)

        # Collect and validate all targets transactionally BEFORE mutating any weights.
        plan: list[tuple[str, Any, Any, int, int, bool]] = []
        decoder_targets_count = 0

        def _collect_from_layer(layer_prefix: str, layer: Any, *, is_mtp: bool) -> None:
            nonlocal decoder_targets_count
            for attr in target_attr_names:
                mlp_mod = getattr(layer, attr, None)
                if mlp_mod is None:
                    continue
                shared_mod = getattr(mlp_mod, "shared_expert", None)
                if shared_mod is None:
                    continue
                gate_p = _unwrap_linear_module(shared_mod, "gate_proj", root, dequantize=False)
                up_p = _unwrap_linear_module(shared_mod, "up_proj", root, dequantize=False)
                down_p = _unwrap_linear_module(shared_mod, "down_proj", root, dequantize=False)
                if (
                    gate_p is None
                    or up_p is None
                    or down_p is None
                    or not (
                        hasattr(gate_p, "out_features")
                        and hasattr(up_p, "out_features")
                        and hasattr(down_p, "in_features")
                    )
                ):
                    continue
                old_d = int(gate_p.out_features)
                if int(up_p.out_features) != old_d or int(down_p.in_features) != old_d:
                    raise ValueError(
                        f"Inconsistent shared_expert dimensions at {layer_prefix}.{attr}.shared_expert: "
                        f"gate_proj.out={gate_p.out_features}, up_proj.out={up_p.out_features}, "
                        f"down_proj.in={down_p.in_features}."
                    )
                target_d = int(raw_target) if raw_target is not None else old_d + add_intermediate_size
                if target_d <= old_d:
                    raise ValueError(
                        f"target_intermediate_size ({target_d}) must be strictly greater than "
                        f"current shared_expert intermediate size ({old_d}) at "
                        f"{layer_prefix}.{attr}.shared_expert."
                    )
                plan.append((f"{layer_prefix}.{attr}.shared_expert", mlp_mod, shared_mod, old_d, target_d, is_mtp))
                if not is_mtp:
                    decoder_targets_count += 1
                break

        for idx, layer in enumerate(layers):
            if selected_indices is not None and idx not in selected_indices:
                continue
            _collect_from_layer(f"{layers_path}.{idx}", layer, is_mtp=False)

        if decoder_targets_count == 0:
            raise ValueError(
                "No native decoder shared_expert modules found to widen; for models without a "
                "pretrained shared_expert (e.g. Qwen3-Coder-30B-A3B), use "
                "'native_qwen3_moe_shared_expert_injection' (ARCH-2) instead."
            )

        if expand_mtp:
            for mtp_prefix, mtp_layer in _find_mtp_layers(root):
                _collect_from_layer(mtp_prefix, mtp_layer, is_mtp=True)

        total_before, _ = count_parameters(model)
        expanded_modules: list[str] = []
        expanded_mtp_modules: list[str] = []
        decoder_old_dims: set[int] = set()
        decoder_target_dims: set[int] = set()
        identity_checks: list[bool] = []

        for mod_path, mlp_mod, shared_mod, old_d, target_d, is_mtp in plan:
            gate_p = _unwrap_linear_module(shared_mod, "gate_proj", root)
            up_p = _unwrap_linear_module(shared_mod, "up_proj", root)
            down_p = _unwrap_linear_module(shared_mod, "down_proj", root)

            # Capture pre-expansion probe output for local Step-0 identity check.
            probe_x: Any = None
            pre_out: Any = None
            was_train = bool(getattr(shared_mod, "training", False))
            try:
                shared_mod.eval()
                h_dim = int(gate_p.in_features)
                probe_x = torch.randn(
                    1, 3, h_dim, device=gate_p.weight.device, dtype=gate_p.weight.dtype
                )
                with torch.no_grad():
                    pre_out = _call_module_with_probe(shared_mod, probe_x)
            except Exception:
                probe_x = None
                pre_out = None
            finally:
                if was_train:
                    shared_mod.train()

            _expand_linear_rows(
                gate_p,
                old_d,
                target_d,
                init_std=init_std,
                train_enabled=train_shared_expert,
                train_new_slice_only=train_new_slice_only,
            )
            _expand_linear_rows(
                up_p,
                old_d,
                target_d,
                init_std=init_std,
                train_enabled=train_shared_expert,
                train_new_slice_only=train_new_slice_only,
            )
            _expand_linear_cols_zero(
                down_p,
                old_d,
                target_d,
                train_enabled=train_shared_expert,
                train_new_slice_only=train_new_slice_only,
            )

            if hasattr(shared_mod, "intermediate_size"):
                shared_mod.intermediate_size = target_d
            shared_mod._obf_re_rl_expanded_shared_expert = True
            shared_mod._obf_re_rl_old_intermediate_size = old_d
            shared_mod._obf_re_rl_new_intermediate_size = target_d
            shared_mod._obf_re_rl_train_enabled = train_shared_expert
            shared_mod._obf_re_rl_train_new_slice_only = train_new_slice_only
            shared_mod._obf_re_rl_is_mtp = is_mtp

            shared_gate = getattr(mlp_mod, "shared_expert_gate", None)
            if shared_gate is not None and train_shared_expert_gate:
                for p in shared_gate.parameters():
                    if p.is_floating_point():
                        p.requires_grad = True
                shared_gate._obf_re_rl_expanded_shared_expert_gate = True
                shared_gate._obf_re_rl_train_enabled = True

            if probe_x is not None and pre_out is not None:
                try:
                    shared_mod.eval()
                    with torch.no_grad():
                        post_out = _call_module_with_probe(shared_mod, probe_x)
                    ok, _ = compare_outputs_close(pre_out, post_out, atol=1e-5, rtol=1e-4)
                    identity_checks.append(ok)
                except Exception:
                    identity_checks.append(False)
                finally:
                    if was_train:
                        shared_mod.train()
            else:
                identity_checks.append(False)

            if is_mtp:
                expanded_mtp_modules.append(mod_path)
            else:
                expanded_modules.append(mod_path)
                decoder_old_dims.add(old_d)
                decoder_target_dims.add(target_d)

        # Scan ALL decoder AND MTP layers post-apply (read-only: dequantize=False) to verify
        # uniform shared_expert width across the entire model before updating config.json!
        def _inspect_shared_expert_width(layer: Any) -> int | None:
            for attr in target_attr_names:
                mlp_mod = getattr(layer, attr, None)
                if mlp_mod is None:
                    continue
                shared_mod = getattr(mlp_mod, "shared_expert", None)
                if shared_mod is None:
                    continue
                gate_p = _unwrap_linear_module(shared_mod, "gate_proj", root, dequantize=False)
                if gate_p is not None and hasattr(gate_p, "out_features"):
                    return int(gate_p.out_features)
            return None

        all_decoder_widths: set[int] = set()
        for layer in layers:
            w = _inspect_shared_expert_width(layer)
            if w is not None:
                all_decoder_widths.add(w)

        all_mtp_widths: set[int] = set()
        for _mtp_prefix, mtp_layer in _find_mtp_layers(root):
            w = _inspect_shared_expert_width(mtp_layer)
            if w is not None:
                all_mtp_widths.add(w)

        all_shared_widths = all_decoder_widths | all_mtp_widths
        uniform_model_width = (
            next(iter(all_shared_widths)) if len(all_shared_widths) == 1 else None
        )

        # Update text_config.shared_expert_intermediate_size ONLY when all decoder & MTP
        # shared_expert layers share a single uniform width, without touching architectures!
        config_updated = False
        uniform_target = next(iter(decoder_target_dims)) if len(decoder_target_dims) == 1 else None
        uniform_old = next(iter(decoder_old_dims)) if len(decoder_old_dims) == 1 else None
        cfg = _get_text_config(model)
        if uniform_model_width is not None and cfg is not None:
            if isinstance(cfg, dict):
                cfg["shared_expert_intermediate_size"] = uniform_model_width
            else:
                cfg.shared_expert_intermediate_size = uniform_model_width
            config_updated = True
            top_cfg = getattr(root, "config", None)
            if top_cfg is not None and top_cfg is not cfg:
                if isinstance(top_cfg, dict) and "shared_expert_intermediate_size" in top_cfg:
                    top_cfg["shared_expert_intermediate_size"] = uniform_model_width
                elif hasattr(top_cfg, "shared_expert_intermediate_size"):
                    top_cfg.shared_expert_intermediate_size = uniform_model_width

        frozen_routers = freeze_moe_routers(model) if freeze_routers else []
        frozen_ple = freeze_ple_and_vision(model) if freeze_ple else []

        total_after, trainable_after = count_parameters(model)
        return ArchModReport(
            name=self.name,
            applied=True,
            added_params=max(0, total_after - total_before),
            trainable_params=trainable_after,
            identity_verified=bool(identity_checks) and all(identity_checks),
            details={
                "expanded_modules": expanded_modules,
                "expanded_mtp_modules": expanded_mtp_modules,
                "old_intermediate_size": uniform_old,
                "target_intermediate_size": uniform_target,
                "expand_mtp": expand_mtp,
                "train_shared_expert": train_shared_expert,
                "train_new_slice_only": train_new_slice_only,
                "train_shared_expert_gate": train_shared_expert_gate,
                "freeze_routers": freeze_routers,
                "frozen_router_params": frozen_routers,
                "freeze_ple": freeze_ple,
                "frozen_ple_vision_params": frozen_ple,
                "config_updated": config_updated,
            },
        )


# ---------------------------------------------------------------------------
# Plugin 6 (ARCH-2): native_qwen3_moe_shared_expert_injection
# ---------------------------------------------------------------------------


def _build_native_swiglu_shared_expert_class() -> type[Any]:
    import torch.nn as nn  # type: ignore[import-not-found]
    import torch.nn.functional as F  # type: ignore[import-not-found]

    class _NativeSwiGLUSharedExpert(nn.Module):
        """Native vLLM ``Qwen3MoeMLP`` shared expert (zero-init ``down_proj``)."""

        def __init__(
            self,
            hidden_size: int,
            intermediate_size: int,
            *,
            dtype: Any = None,
            device: Any = None,
        ) -> None:
            super().__init__()
            self.hidden_size = int(hidden_size)
            self.intermediate_size = int(intermediate_size)
            self.gate_proj = nn.Linear(
                self.hidden_size,
                self.intermediate_size,
                bias=False,
                dtype=dtype,
                device=device,
            )
            self.up_proj = nn.Linear(
                self.hidden_size,
                self.intermediate_size,
                bias=False,
                dtype=dtype,
                device=device,
            )
            self.down_proj = nn.Linear(
                self.intermediate_size,
                self.hidden_size,
                bias=False,
                dtype=dtype,
                device=device,
            )
            nn.init.kaiming_uniform_(self.gate_proj.weight, a=math.sqrt(5))
            nn.init.kaiming_uniform_(self.up_proj.weight, a=math.sqrt(5))
            nn.init.zeros_(self.down_proj.weight)

        def forward(self, x: Any) -> Any:
            return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))

    _NativeSwiGLUSharedExpert.__qualname__ = "_NativeSwiGLUSharedExpert"
    _NativeSwiGLUSharedExpert.__module__ = __name__
    globals()["_NativeSwiGLUSharedExpert"] = _NativeSwiGLUSharedExpert
    return _NativeSwiGLUSharedExpert


_NATIVE_SWIGLU_SHARED_EXPERT_CLS_CACHE: type[Any] | None = None


def get_native_swiglu_shared_expert_cls() -> type[Any]:
    """Lazily construct and cache the pickleable ``_NativeSwiGLUSharedExpert`` class."""
    global _NATIVE_SWIGLU_SHARED_EXPERT_CLS_CACHE
    if _NATIVE_SWIGLU_SHARED_EXPERT_CLS_CACHE is None:
        _NATIVE_SWIGLU_SHARED_EXPERT_CLS_CACHE = _build_native_swiglu_shared_expert_class()
    return _NATIVE_SWIGLU_SHARED_EXPERT_CLS_CACHE


@ARCH_MOD_REGISTRY.register("native_qwen3_moe_shared_expert_injection")
class NativeQwen3MoeSharedExpertInjectionPlugin(ArchModPlugin):
    """ARCH-2: Zero-``.base_module`` native ``shared_expert`` + ``shared_expert_gate`` injection.

    Attaches ``shared_expert`` (SwiGLU, zero-init ``down_proj``) and
    ``shared_expert_gate`` (zero-init ``Linear(H, 1, bias=False)`` -> ``sigmoid(0)=0.5``)
    directly onto each MoE block matching ``vllm v0.34.0`` ``qwen3_moe.py:177-197``
    parameter keys, driven by a pickleable ``with_kwargs=True`` forward hook.
    """

    name: str = "native_qwen3_moe_shared_expert_injection"

    def apply(
        self,
        model: Any,
        tokenizer: Any | None,
        params: dict[str, Any],
    ) -> ArchModReport:
        import torch  # type: ignore[import-not-found]
        import torch.nn as nn  # type: ignore[import-not-found]

        d_sh_raw = params.get("shared_expert_intermediate_size", params.get("intermediate_size", 1024))
        d_sh = int(d_sh_raw)
        if d_sh <= 0:
            raise ValueError(f"shared_expert_intermediate_size must be > 0, got {d_sh}.")
        freeze_base_mlp = bool(params.get("freeze_base_mlp", False))
        freeze_routers = bool(params.get("freeze_routers", True))
        freeze_ple = bool(params.get("freeze_ple", True))
        target_attr_names = tuple(
            str(a) for a in params.get("target_attr_names", DEFAULT_MLP_ATTR_NAMES)
        )
        layer_indices_raw = params.get("layer_indices")
        selected_indices = (
            {int(i) for i in layer_indices_raw} if layer_indices_raw is not None else None
        )

        root, layers_path, layers = _find_transformer_layers(model)
        cfg = _get_text_config(model)
        raw_mlp_only = (
            cfg.get("mlp_only_layers")
            if isinstance(cfg, dict)
            else getattr(cfg, "mlp_only_layers", None)
        )
        mlp_only_set = {int(i) for i in (raw_mlp_only or [])}

        # Validate targets transactionally before mutating any layer.
        targets: list[tuple[int, str, Any]] = []
        skipped_dense_layers: list[int] = []
        for idx, layer in enumerate(layers):
            if selected_indices is not None and idx not in selected_indices:
                continue
            if idx in mlp_only_set or getattr(layer, "_obf_re_rl_dense_expanded_block", False):
                skipped_dense_layers.append(idx)
                continue
            target_attr: str | None = None
            target_mod: Any = None
            for attr in target_attr_names:
                cand = getattr(layer, attr, None)
                if cand is not None:
                    target_attr = attr
                    target_mod = cand
                    break
            if target_attr is None or target_mod is None:
                continue
            if getattr(target_mod, "_obf_re_rl_dense_mlp", False):
                skipped_dense_layers.append(idx)
                continue
            if getattr(target_mod, "shared_expert", None) is not None:
                raise ValueError(
                    f"Module {layers_path}.{idx}.{target_attr} already has a native shared_expert; "
                    "use 'native_shared_expert_width_expansion' (ARCH-1+) to widen it instead."
                )
            targets.append((idx, target_attr, target_mod))

        if not targets:
            raise ValueError(
                "No eligible MoE layers found for native_qwen3_moe_shared_expert_injection."
            )

        shared_cls = get_native_swiglu_shared_expert_cls()
        total_before, _ = count_parameters(model)
        injected_modules: list[str] = []
        identity_checks: list[bool] = []

        for idx, target_attr, target_mod in targets:
            if freeze_base_mlp:
                for param in target_mod.parameters():
                    if param.requires_grad:
                        param.requires_grad = False

            hidden_size = _infer_hidden_size(model, target_mod)
            any_param = next(iter(target_mod.parameters()), None)
            float_param = next((p for p in target_mod.parameters() if p.is_floating_point()), None)
            if float_param is None:
                float_param = next((p for p in root.parameters() if p.is_floating_point()), None)
            device = (
                any_param.device
                if any_param is not None
                else (float_param.device if float_param is not None else None)
            )
            dtype = float_param.dtype if float_param is not None else torch.float32

            shared_expert = shared_cls(
                hidden_size=hidden_size,
                intermediate_size=d_sh,
                dtype=dtype,
                device=device,
            )
            shared_gate = nn.Linear(hidden_size, 1, bias=False, dtype=dtype, device=device)
            nn.init.zeros_(shared_gate.weight)

            shared_expert._obf_re_rl_train_enabled = True
            shared_gate._obf_re_rl_train_enabled = True

            target_mod.shared_expert = shared_expert
            target_mod.shared_expert_gate = shared_gate
            target_mod._obf_re_rl_native_shared_expert = True
            target_mod._obf_re_rl_shared_expert_intermediate_size = d_sh
            target_mod._obf_re_rl_arch_mod_disabled = False
            target_mod._obf_re_rl_train_enabled = True

            stale_handle = getattr(target_mod, "_obf_re_rl_native_shared_expert_handle", None)
            if stale_handle is not None and callable(getattr(stale_handle, "remove", None)):
                with contextlib.suppress(Exception):
                    stale_handle.remove()
            handle = target_mod.register_forward_hook(
                _NativeSharedExpertForwardHook(),
                with_kwargs=True,
            )
            target_mod._obf_re_rl_native_shared_expert_handle = handle
            injected_modules.append(f"{layers_path}.{idx}.{target_attr}")

            # Verify local Step-0 identity: active hook == bypassed hook.
            was_train = bool(getattr(target_mod, "training", False))
            try:
                target_mod.eval()
                probe_x = torch.randn(1, 3, hidden_size, device=device, dtype=dtype)
                with torch.no_grad():
                    target_mod._obf_re_rl_arch_mod_disabled = True
                    base_y = _call_module_with_probe(target_mod, probe_x)
                    target_mod._obf_re_rl_arch_mod_disabled = False
                    inj_y = _call_module_with_probe(target_mod, probe_x)
                ok, _ = compare_outputs_close(base_y, inj_y, atol=1e-5, rtol=1e-4)
                identity_checks.append(ok)
            except Exception:
                target_mod._obf_re_rl_arch_mod_disabled = False
                identity_checks.append(False)
            finally:
                target_mod._obf_re_rl_arch_mod_disabled = False
                if was_train:
                    target_mod.train()

        # Scan ALL eligible (non-dense) MoE decoder layers post-apply; only update config
        # when EVERY eligible MoE layer has a shared_expert AND all share one uniform width.
        all_eligible_have_shared = True
        eligible_shared_widths: set[int] = set()
        for idx, layer in enumerate(layers):
            if idx in mlp_only_set or getattr(layer, "_obf_re_rl_dense_expanded_block", False):
                continue
            cand_mod: Any = None
            for attr in target_attr_names:
                cand = getattr(layer, attr, None)
                if cand is not None:
                    cand_mod = cand
                    break
            if cand_mod is None or getattr(cand_mod, "_obf_re_rl_dense_mlp", False):
                continue
            se = getattr(cand_mod, "shared_expert", None)
            if se is None:
                all_eligible_have_shared = False
                continue
            gate_p = _unwrap_linear_module(se, "gate_proj", root, dequantize=False)
            if gate_p is not None and hasattr(gate_p, "out_features"):
                eligible_shared_widths.add(int(gate_p.out_features))
            elif isinstance(getattr(se, "intermediate_size", None), int):
                eligible_shared_widths.add(int(se.intermediate_size))
            else:
                all_eligible_have_shared = False

        uniform_shared_width = (
            next(iter(eligible_shared_widths))
            if (all_eligible_have_shared and len(eligible_shared_widths) == 1)
            else None
        )
        config_updated = False
        if uniform_shared_width is not None and cfg is not None:
            if isinstance(cfg, dict):
                cfg["shared_expert_intermediate_size"] = uniform_shared_width
            else:
                cfg.shared_expert_intermediate_size = uniform_shared_width
            config_updated = True
            top_cfg = getattr(root, "config", None)
            if top_cfg is not None and top_cfg is not cfg:
                if isinstance(top_cfg, dict) and "shared_expert_intermediate_size" in top_cfg:
                    top_cfg["shared_expert_intermediate_size"] = uniform_shared_width
                elif hasattr(top_cfg, "shared_expert_intermediate_size"):
                    top_cfg.shared_expert_intermediate_size = uniform_shared_width

        frozen_routers = freeze_moe_routers(model) if freeze_routers else []
        frozen_ple = freeze_ple_and_vision(model) if freeze_ple else []

        total_after, trainable_after = count_parameters(model)
        return ArchModReport(
            name=self.name,
            applied=True,
            added_params=max(0, total_after - total_before),
            trainable_params=trainable_after,
            identity_verified=bool(identity_checks) and all(identity_checks),
            details={
                "injected_modules": injected_modules,
                "skipped_dense_layers": skipped_dense_layers,
                "shared_expert_intermediate_size": d_sh,
                "freeze_base_mlp": freeze_base_mlp,
                "freeze_routers": freeze_routers,
                "frozen_router_params": frozen_routers,
                "freeze_ple": freeze_ple,
                "frozen_ple_vision_params": frozen_ple,
                "config_updated": config_updated,
            },
        )


# ---------------------------------------------------------------------------
# Plugin 7 (ARCH-5): aux_verifier_value_head (training-only auxiliary value head)
# ---------------------------------------------------------------------------


def _build_aux_verifier_value_head_class() -> type[Any]:
    import torch  # type: ignore[import-not-found]
    import torch.nn as nn  # type: ignore[import-not-found]
    import torch.nn.functional as F  # type: ignore[import-not-found]

    class _AuxVerifierValueHead(nn.Module):
        """2-layer SwiGLU auxiliary verifier/value prediction head (ARCH-5).

        Predicts verifier signals from final transformer hidden states
        (column 0: binary pass/compile logit trained via BCE-with-logits;
        columns 1..: continuous progress/quality targets trained via Huber loss).
        """

        def __init__(
            self,
            hidden_size: int,
            hidden_dim: int = 512,
            num_outputs: int = 3,
            *,
            zero_init: bool = True,
            dtype: Any = None,
            device: Any = None,
        ) -> None:
            super().__init__()
            self.hidden_size = int(hidden_size)
            self.hidden_dim = int(hidden_dim)
            self.num_outputs = int(num_outputs)
            self.gate_proj = nn.Linear(
                self.hidden_size,
                self.hidden_dim,
                bias=False,
                dtype=dtype,
                device=device,
            )
            self.up_proj = nn.Linear(
                self.hidden_size,
                self.hidden_dim,
                bias=False,
                dtype=dtype,
                device=device,
            )
            self.down_proj = nn.Linear(
                self.hidden_dim,
                self.num_outputs,
                bias=True,
                dtype=dtype,
                device=device,
            )
            nn.init.kaiming_uniform_(self.gate_proj.weight, a=math.sqrt(5))
            nn.init.kaiming_uniform_(self.up_proj.weight, a=math.sqrt(5))
            if zero_init:
                nn.init.zeros_(self.down_proj.weight)
                nn.init.zeros_(self.down_proj.bias)
            self._last_aux_loss_metrics: dict[str, float] = {}

        def forward(self, hidden_states: Any) -> Any:
            w = self.gate_proj.weight
            h = (
                hidden_states
                if (hidden_states.device == w.device and hidden_states.dtype == w.dtype)
                else hidden_states.to(device=w.device, dtype=w.dtype)
            )
            return self.down_proj(F.silu(self.gate_proj(h)) * self.up_proj(h))

        def compute_aux_loss(
            self,
            hidden_states: Any,
            targets: Any,
            *,
            loss_coef: float = 0.1,
            detach_hidden: bool = True,
            huber_delta: float = 1.0,
        ) -> Any:
            h = hidden_states.detach() if detach_hidden else hidden_states
            tgt = targets if isinstance(targets, torch.Tensor) else torch.as_tensor(targets)
            if h.ndim == 3 and tgt.ndim <= 2:
                h = h[:, -1, :]
            preds = self.forward(h).float()
            tgt = tgt.to(device=preds.device, dtype=torch.float32)
            if tgt.ndim == preds.ndim - 1 and preds.shape[-1] == 1:
                tgt = tgt.unsqueeze(-1)
            if preds.shape != tgt.shape:
                raise ValueError(
                    f"AuxVerifierValueHead target shape {tuple(tgt.shape)} does not match "
                    f"prediction shape {tuple(preds.shape)}."
                )

            bce = F.binary_cross_entropy_with_logits(preds[..., 0], tgt[..., 0])
            if preds.shape[-1] > 1:
                huber = F.huber_loss(preds[..., 1:], tgt[..., 1:], delta=float(huber_delta))
                raw_loss = bce + huber
            else:
                huber = preds.new_zeros(())
                raw_loss = bce

            self._last_aux_loss_metrics = {
                "bce": float(bce.detach().item()),
                "huber": float(huber.detach().item()),
                "total": float(raw_loss.detach().item()),
            }
            return raw_loss * float(loss_coef)

    _AuxVerifierValueHead.__qualname__ = "_AuxVerifierValueHead"
    _AuxVerifierValueHead.__module__ = __name__
    globals()["_AuxVerifierValueHead"] = _AuxVerifierValueHead
    return _AuxVerifierValueHead


_AUX_VERIFIER_HEAD_CLS_CACHE: type[Any] | None = None


def get_aux_verifier_value_head_cls() -> type[Any]:
    """Lazily construct and cache the pickleable ``_AuxVerifierValueHead`` class."""
    global _AUX_VERIFIER_HEAD_CLS_CACHE
    if _AUX_VERIFIER_HEAD_CLS_CACHE is None:
        _AUX_VERIFIER_HEAD_CLS_CACHE = _build_aux_verifier_value_head_class()
    return _AUX_VERIFIER_HEAD_CLS_CACHE


@ARCH_MOD_REGISTRY.register("aux_verifier_value_head")
class AuxVerifierValueHeadPlugin(ArchModPlugin):
    """ARCH-5: Attach a training-only 2-layer SwiGLU verifier value head on the model root.

    Zero impact on LM forward logits; persisted in ``save_arch_mod_state`` and
    stripped non-destructively during ``export_vllm_merged_checkpoint``.
    """

    name: str = "aux_verifier_value_head"

    def apply(
        self,
        model: Any,
        tokenizer: Any | None,
        params: dict[str, Any],
    ) -> ArchModReport:
        import torch  # type: ignore[import-not-found]

        hidden_dim = int(params.get("hidden_dim", 512))
        num_outputs = int(params.get("num_outputs", 3))
        zero_init = bool(params.get("zero_init", True))
        train_head = bool(params.get("train_head", True))
        attr_name = str(params.get("attr_name", "aux_verifier_head")).strip()
        if hidden_dim <= 0:
            raise ValueError(f"hidden_dim must be > 0, got {hidden_dim}.")
        if num_outputs <= 0:
            raise ValueError(f"num_outputs must be > 0, got {num_outputs}.")
        if not attr_name:
            raise ValueError("attr_name must be a non-empty attribute name.")

        root = _unwrap_peft_model(model)
        hidden_size = _infer_hidden_size(model)

        # Infer (device, dtype) from lm_head -> input_embedding -> root float params -> fp32.
        ref_param: Any = None
        lm_head_info = _find_lm_head(model)
        if lm_head_info is not None:
            w = getattr(lm_head_info[2], "weight", None)
            if isinstance(w, torch.Tensor) and w.is_floating_point():
                ref_param = w
        if ref_param is None:
            with contextlib.suppress(Exception):
                _, _, emb = _find_input_embedding(model)
                if emb.weight.is_floating_point():
                    ref_param = emb.weight
        if ref_param is None:
            ref_param = next((p for p in root.parameters() if p.is_floating_point()), None)

        device = ref_param.device if ref_param is not None else None
        dtype = ref_param.dtype if ref_param is not None else torch.float32

        total_before, _ = count_parameters(model)
        head_cls = get_aux_verifier_value_head_cls()
        head = head_cls(
            hidden_size=hidden_size,
            hidden_dim=hidden_dim,
            num_outputs=num_outputs,
            zero_init=zero_init,
            dtype=dtype,
            device=device,
        )
        for p in head.parameters():
            if p.is_floating_point():
                p.requires_grad = train_head
        head._obf_re_rl_aux_verifier_head = True
        head._obf_re_rl_train_enabled = train_head

        setattr(root, attr_name, head)

        total_after, trainable_after = count_parameters(model)
        return ArchModReport(
            name=self.name,
            applied=True,
            added_params=max(0, total_after - total_before),
            trainable_params=trainable_after,
            identity_verified=True,
            details={
                "attr_name": attr_name,
                "hidden_size": hidden_size,
                "hidden_dim": hidden_dim,
                "num_outputs": num_outputs,
                "zero_init": zero_init,
                "train_head": train_head,
            },
        )
