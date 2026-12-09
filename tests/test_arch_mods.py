"""CPU 0-CU PyTorch tests for Phase-2 post-training architecture customization (`ARCH_MOD_REGISTRY`).

Verifies all 4 built-in plugins on real small PyTorch transformer & MoE models:
    1. ``special_tokens_resize``: mean-init embedding/lm_head resize, Step-0 original-vocab
       distribution preservation, tied-weight safety, and targeted new-token gradients.
    2. ``identity_block_expansion``: LLaMA-Pro zero-init residual block insertion, exact Step-0
       numerical identity (``atol=1e-5``), ``layer_idx``/``num_hidden_layers`` consistency,
       and non-zero backward gradients into newly inserted blocks.
    3. ``moe_shared_expert_adapter``: zero-init gated shared domain expert wrapper on both
       dense MLPs and tuple-returning MoE blocks, exact Step-0 numerical identity (``atol=1e-5``),
       non-zero backward gradients, MoE router freezing, and PLE/vision freezing.
    4. ``rope_yarn_scale``: YaRN / dynamic NTK / linear ``rope_scaling`` & ``max_position_embeddings``
       config and rotary-module patching.
    5. ``apply_arch_mods`` pipeline & portable ``arch_mods_manifest.json`` save/load round-trip.
"""

from __future__ import annotations

import ast
import contextlib
import copy
import importlib.util
import json
import math
import pickle
import sys
from collections.abc import Iterator
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

import obf_re_rl.cloud  # noqa: F401 - ensures ARCH_MOD_REGISTRY plugins register
from obf_re_rl.cloud.arch_mods import (
    DEFAULT_DOMAIN_SPECIAL_TOKENS,
    DEFAULT_RE_SPECIAL_TOKENS,
    MANIFEST_FILENAME,
    WEIGHTS_FILENAME,
    ArchModManifest,
    apply_arch_mods,
    collect_arch_mod_parameters,
    compare_outputs_close,
    compare_prob_distributions_close,
    disable_arch_mods,
    emit_qwen3_moe_shared_auto_map,
    ensure_arch_mod_params_trainable,
    export_vllm_merged_checkpoint,
    fair_cast_export_bf16,
    load_arch_mod_manifest,
    load_arch_mod_state,
    save_arch_mod_manifest,
    save_arch_mod_state,
    set_new_token_logit_mask,
)
from obf_re_rl.protocol import ARCH_MOD_REPORT_DETAIL_KEYS, ArchModSpec
from obf_re_rl.registry import ARCH_MOD_REGISTRY

# ---------------------------------------------------------------------------
# Minimal real PyTorch Transformer & MoE test models (CPU, 0 CU)
# ---------------------------------------------------------------------------


class _FakeTokenizer:
    """Minimal HF-compatible tokenizer stub for testing ``special_tokens_resize``."""

    def __init__(self, vocab_size: int) -> None:
        self._vocab: dict[str, int] = {f"tok_{i}": i for i in range(vocab_size)}
        self.additional_special_tokens: list[str] = []

    def __len__(self) -> int:
        return len(self._vocab)

    def add_special_tokens(self, special_tokens_dict: dict[str, list[str]]) -> int:
        added = 0
        for tok in special_tokens_dict.get("additional_special_tokens", []):
            if tok not in self._vocab:
                self._vocab[tok] = len(self._vocab)
                added += 1
            if tok not in self.additional_special_tokens:
                self.additional_special_tokens.append(tok)
        return added


class _TinyRotaryEmb(nn.Module):
    def __init__(self, max_position_embeddings: int = 2048) -> None:
        super().__init__()
        self.scaling_factor = 1.0
        self.max_position_embeddings = max_position_embeddings
        self.rope_scaling: dict[str, Any] | None = None


class _TinySelfAttention(nn.Module):
    def __init__(self, hidden_size: int, layer_idx: int) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.q_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.k_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.v_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.o_proj = nn.Linear(hidden_size, hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)
        scale = float(x.shape[-1]) ** -0.5
        scores = torch.matmul(q, k.transpose(-2, -1)) * scale
        t = x.shape[1]
        causal = torch.triu(torch.ones(t, t, device=x.device, dtype=torch.bool), diagonal=1)
        scores = scores.masked_fill(causal, float("-inf"))
        attn = torch.softmax(scores, dim=-1)
        out: torch.Tensor = self.o_proj(torch.matmul(attn, v))
        return out


class _TinySwiGLUMLP(nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out: torch.Tensor = self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))
        return out


class _TinyDecoderLayer(nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int, layer_idx: int) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.input_layernorm = nn.LayerNorm(hidden_size)
        self.self_attn = _TinySelfAttention(hidden_size, layer_idx=layer_idx)
        self.post_attention_layernorm = nn.LayerNorm(hidden_size)
        self.mlp = _TinySwiGLUMLP(hidden_size, intermediate_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.self_attn(self.input_layernorm(x))
        x = x + self.mlp(self.post_attention_layernorm(x))
        return x


class _TinyBackbone(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        hidden_size: int,
        intermediate_size: int,
        num_layers: int,
        max_pos: int = 2048,
    ) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab_size, hidden_size)
        self.rotary_emb = _TinyRotaryEmb(max_position_embeddings=max_pos)
        self.layers = nn.ModuleList(
            [_TinyDecoderLayer(hidden_size, intermediate_size, i) for i in range(num_layers)]
        )
        self.norm = nn.LayerNorm(hidden_size)

    def forward(self, input_ids: torch.Tensor, use_cache: bool = False) -> SimpleNamespace:
        _ = use_cache
        h = self.embed_tokens(input_ids)
        for layer in self.layers:
            h = layer(h)
        h = self.norm(h)
        return SimpleNamespace(last_hidden_state=h)


class TinyCausalLM(nn.Module):
    """Small HF-like CausalLM with ``model.layers``, ``model.embed_tokens``, and ``lm_head``."""

    def __init__(
        self,
        vocab_size: int = 64,
        hidden_size: int = 32,
        intermediate_size: int = 64,
        num_layers: int = 3,
        *,
        tied_weights: bool = False,
        lm_head_bias: bool = False,
        max_pos: int = 2048,
    ) -> None:
        super().__init__()
        self.config = SimpleNamespace(
            vocab_size=vocab_size,
            hidden_size=hidden_size,
            num_hidden_layers=num_layers,
            max_position_embeddings=max_pos,
            rope_scaling=None,
            final_logit_softcapping=None,
        )
        self.model = _TinyBackbone(
            vocab_size=vocab_size,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            num_layers=num_layers,
            max_pos=max_pos,
        )
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=lm_head_bias)
        if tied_weights:
            self.lm_head.weight = self.model.embed_tokens.weight

    def forward(self, input_ids: torch.Tensor) -> SimpleNamespace:
        hidden = self.model(input_ids=input_ids).last_hidden_state
        logits = self.lm_head(hidden)
        return SimpleNamespace(logits=logits)


class _TinySparseMoE(nn.Module):
    """Top-k sparse MoE block returning ``(hidden_states, router_logits)`` tuple."""

    def __init__(self, hidden_size: int, expert_dim: int, num_experts: int = 4) -> None:
        super().__init__()
        self.gate = nn.Linear(hidden_size, num_experts, bias=False)
        self.experts = nn.ModuleList(
            [_TinySwiGLUMLP(hidden_size, expert_dim) for _ in range(num_experts)]
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        router_logits = self.gate(x)
        weights = torch.softmax(router_logits, dim=-1)
        out = torch.zeros_like(x)
        for idx, expert in enumerate(self.experts):
            out = out + weights[..., idx : idx + 1] * expert(x)
        return out, router_logits


class _TinyMoEDecoderLayer(nn.Module):
    def __init__(self, hidden_size: int, expert_dim: int, layer_idx: int) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.input_layernorm = nn.LayerNorm(hidden_size)
        self.self_attn = _TinySelfAttention(hidden_size, layer_idx=layer_idx)
        self.post_attention_layernorm = nn.LayerNorm(hidden_size)
        self.block_sparse_moe: Any = _TinySparseMoE(hidden_size, expert_dim, num_experts=4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.self_attn(self.input_layernorm(x))
        moe_out, _router_logits = self.block_sparse_moe(self.post_attention_layernorm(x))
        out: torch.Tensor = x + moe_out
        return out


class _TinyMoEBackbone(nn.Module):
    def __init__(self, vocab_size: int, hidden_size: int, num_layers: int) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab_size, hidden_size)
        self.per_layer_embeddings = nn.Embedding(vocab_size, hidden_size)
        self.layers = nn.ModuleList(
            [_TinyMoEDecoderLayer(hidden_size, expert_dim=32, layer_idx=i) for i in range(num_layers)]
        )
        self.norm = nn.LayerNorm(hidden_size)


class TinyMoECausalLM(nn.Module):
    """Small MoE CausalLM with router gates, PLE embedding, and unused vision tower."""

    def __init__(self, vocab_size: int = 48, hidden_size: int = 24, num_layers: int = 2) -> None:
        super().__init__()
        self.config = SimpleNamespace(
            vocab_size=vocab_size,
            hidden_size=hidden_size,
            num_hidden_layers=num_layers,
            max_position_embeddings=2048,
            rope_scaling=None,
            router_aux_loss_coef=0.05,
            output_router_logits=True,
        )
        self.model = _TinyMoEBackbone(vocab_size, hidden_size, num_layers)
        self.vision_tower = nn.Linear(hidden_size, hidden_size)
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)

    def forward(self, input_ids: torch.Tensor) -> SimpleNamespace:
        h = self.model.embed_tokens(input_ids)
        for layer in self.model.layers:
            h = layer(h)
        h = self.model.norm(h)
        return SimpleNamespace(logits=self.lm_head(h))


class _TinyGPTNeoXAttn(nn.Module):
    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        self.query_key_value = nn.Linear(hidden_size, hidden_size, bias=False)
        self.dense = nn.Linear(hidden_size, hidden_size, bias=False)


class _TinyGPTNeoXMLP(nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int) -> None:
        super().__init__()
        self.dense_h_to_4h = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.dense_4h_to_h = nn.Linear(intermediate_size, hidden_size, bias=False)


class _TinyGPTNeoXLayer(nn.Module):
    """GPT-NeoX/Falcon/GLM-named layer using ``dense_h_to_4h`` + ``dense_4h_to_h``."""

    def __init__(self, hidden_size: int, intermediate_size: int, layer_idx: int) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.norm1 = nn.LayerNorm(hidden_size)
        self.attention = _TinyGPTNeoXAttn(hidden_size)
        self.norm2 = nn.LayerNorm(hidden_size)
        self.mlp = _TinyGPTNeoXMLP(hidden_size, intermediate_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attention.dense(F.gelu(self.attention.query_key_value(self.norm1(x))))
        x = x + self.mlp.dense_4h_to_h(F.gelu(self.mlp.dense_h_to_4h(self.norm2(x))))
        return x


class TinyGPTNeoXLM(nn.Module):
    def __init__(self, vocab_size: int = 32, hidden_size: int = 16, num_layers: int = 2) -> None:
        super().__init__()
        self.config = SimpleNamespace(
            vocab_size=vocab_size,
            hidden_size=hidden_size,
            num_hidden_layers=num_layers,
        )
        self.embed_tokens = nn.Embedding(vocab_size, hidden_size)
        self.layers = nn.ModuleList(
            [_TinyGPTNeoXLayer(hidden_size, hidden_size * 2, i) for i in range(num_layers)]
        )
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)

    def forward(self, input_ids: torch.Tensor) -> SimpleNamespace:
        h = self.embed_tokens(input_ids)
        for layer in self.layers:
            h = layer(h)
        return SimpleNamespace(logits=self.lm_head(h))


# ---------------------------------------------------------------------------
# 1. Registry completeness
# ---------------------------------------------------------------------------


def test_arch_mod_registry_has_all_four_plugins() -> None:
    names = set(ARCH_MOD_REGISTRY.list_names())
    assert {
        "special_tokens_resize",
        "identity_block_expansion",
        "moe_shared_expert_adapter",
        "rope_yarn_scale",
    }.issubset(names)


# ---------------------------------------------------------------------------
# 2. Plugin 1: special_tokens_resize
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("tied_weights", [False, True])
def test_special_tokens_resize_step0_identity_and_grads(tied_weights: bool) -> None:
    torch.manual_seed(7)
    old_vocab = 64
    model = TinyCausalLM(vocab_size=old_vocab, hidden_size=32, num_layers=2, tied_weights=tied_weights)
    tok = _FakeTokenizer(old_vocab)
    x = torch.tensor([[1, 5, 12, 33, 40]], dtype=torch.long)

    model.eval()
    with torch.no_grad():
        logits_before = model(x).logits.clone()
        mean_emb_expected = model.model.embed_tokens.weight.float().mean(dim=0)

    specs = [
        ArchModSpec(
            name="special_tokens_resize",
            params={
                "tokens": list(DEFAULT_RE_SPECIAL_TOKENS),
                "init_strategy": "mean",
                "train_embeddings": True,
                "train_new_tokens_only": True,
            },
        )
    ]
    reports = apply_arch_mods(model, tok, specs, sample_inputs={"input_ids": x}, verify_identity=True)
    assert len(reports) == 1
    rep = reports[0]
    assert rep.applied is True
    assert rep.identity_verified is True
    new_vocab = old_vocab + len(DEFAULT_RE_SPECIAL_TOKENS)
    assert len(tok) == new_vocab
    assert model.model.embed_tokens.num_embeddings == new_vocab
    assert model.lm_head.out_features == new_vocab
    assert model.config.vocab_size == new_vocab
    assert rep.details["tied_weights"] is tied_weights

    # Mean-of-existing-embeddings initialization check on newly added rows.
    for row_idx in range(old_vocab, new_vocab):
        assert torch.allclose(
            model.model.embed_tokens.weight[row_idx].detach().float(),
            mean_emb_expected,
            atol=1e-5,
        )

    # Tied weights stay tied after resize.
    if tied_weights:
        assert model.lm_head.weight.data_ptr() == model.model.embed_tokens.weight.data_ptr()

    # Step-0 logits on original vocabulary slice match bit-for-bit.
    model.eval()
    with torch.no_grad():
        logits_after = model(x).logits
    assert logits_after.shape[-1] == new_vocab
    assert torch.allclose(logits_before, logits_after[..., :old_vocab], atol=1e-5)

    # Backward pass with new special token IDs: gradients flow into new rows, old rows masked to 0!
    model.train()
    x_new = torch.tensor([[1, old_vocab, old_vocab + 1, 5]], dtype=torch.long)
    out = model(x_new).logits
    loss = out.pow(2).mean()
    loss.backward()

    emb_grad = model.model.embed_tokens.weight.grad
    assert emb_grad is not None
    assert float(emb_grad[:old_vocab].abs().max().item()) == 0.0
    assert float(emb_grad[old_vocab:].abs().sum().item()) > 0.0


def test_special_tokens_resize_train_new_tokens_only_masks_lm_head_bias() -> None:
    """When lm_head has bias=True and train_new_tokens_only=True, old vocab bias rows must stay frozen."""
    torch.manual_seed(11)
    old_vocab = 32
    model = TinyCausalLM(vocab_size=old_vocab, hidden_size=16, num_layers=1, lm_head_bias=True)
    tok = _FakeTokenizer(old_vocab)

    apply_arch_mods(
        model,
        tok,
        [
            ArchModSpec(
                name="special_tokens_resize",
                params={"tokens": ["<tool_call>", "</tool_call>"], "train_new_tokens_only": True},
            )
        ],
    )
    x = torch.tensor([[1, 2, old_vocab]], dtype=torch.long)
    loss = model(x).logits.pow(2).mean()
    loss.backward()

    assert model.lm_head.bias is not None and model.lm_head.bias.grad is not None
    assert float(model.lm_head.bias.grad[:old_vocab].abs().max().item()) == 0.0, (
        "train_new_tokens_only=True leaked non-zero gradient into old lm_head.bias rows!"
    )
    assert float(model.lm_head.bias.grad[old_vocab:].abs().sum().item()) > 0.0


# ---------------------------------------------------------------------------
# 3. Plugin 2: identity_block_expansion (LLaMA-Pro style)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("strategy", ["interleaved", "top", "bottom"])
def test_identity_block_expansion_step0_identity_and_nonzero_grads(strategy: str) -> None:
    torch.manual_seed(42)
    model = TinyCausalLM(vocab_size=64, hidden_size=32, intermediate_size=64, num_layers=3)
    x = torch.tensor([[2, 9, 17, 25, 31], [4, 8, 15, 16, 23]], dtype=torch.long)

    model.eval()
    with torch.no_grad():
        out_before = model(x).logits.clone()

    spec = ArchModSpec(
        name="identity_block_expansion",
        params={"num_new_layers": 2, "strategy": strategy, "freeze_base_layers": True},
    )
    reports = apply_arch_mods(model, None, [spec], sample_inputs={"input_ids": x}, verify_identity=True)
    rep = reports[0]
    assert rep.applied is True
    assert rep.identity_verified is True
    assert rep.added_params > 0
    assert len(model.model.layers) == 5
    assert model.config.num_hidden_layers == 5

    # Verify layer_idx was cleanly re-indexed 0..4 across blocks & attention submodules.
    for idx, layer in enumerate(model.model.layers):
        blk_any: Any = layer
        assert blk_any.layer_idx == idx
        assert blk_any.self_attn.layer_idx == idx

    # Strict Step-0 numerical identity: torch.allclose(out_before, out_after, atol=1e-5)!
    model.eval()
    with torch.no_grad():
        out_after = model(x).logits
    assert torch.allclose(out_before, out_after, atol=1e-5), (
        f"identity_block_expansion ({strategy}) broke Step-0 identity: "
        f"max_diff={(out_before - out_after).abs().max().item():.2e}"
    )

    # Verify non-zero gradients flow into newly inserted block projections on backward pass!
    inserted_positions: list[int] = rep.details["inserted_positions"]
    assert len(inserted_positions) == 2

    model.train()
    model.zero_grad(set_to_none=True)
    logits = model(x).logits
    targets = torch.tensor([[9, 17, 25, 31, 0], [8, 15, 16, 23, 1]], dtype=torch.long)
    loss = F.cross_entropy(logits.view(-1, logits.shape[-1]), targets.view(-1))
    loss.backward()

    for pos in inserted_positions:
        blk: Any = model.model.layers[pos]
        o_grad = blk.self_attn.o_proj.weight.grad
        d_grad = blk.mlp.down_proj.weight.grad
        assert o_grad is not None and float(o_grad.abs().sum().item()) > 0.0, (
            f"Inserted layer {pos} o_proj received zero gradient!"
        )
        assert d_grad is not None and float(d_grad.abs().sum().item()) > 0.0, (
            f"Inserted layer {pos} down_proj received zero gradient!"
        )

    # Base layers were frozen when freeze_base_layers=True.
    for idx, layer in enumerate(model.model.layers):
        if idx not in inserted_positions:
            assert all(not p.requires_grad for p in layer.parameters())


def test_identity_block_expansion_preserves_gradients_on_gpt_neox_dense_naming() -> None:
    """GPT-NeoX/Falcon/GLM layers (`dense_h_to_4h`, `dense_4h_to_h`) must not zero the up-proj."""
    torch.manual_seed(99)
    model = TinyGPTNeoXLM(vocab_size=32, hidden_size=16, num_layers=2)
    x = torch.tensor([[1, 3, 7, 11]], dtype=torch.long)

    model.eval()
    with torch.no_grad():
        out_before = model(x).logits.clone()

    reports = apply_arch_mods(
        model,
        None,
        [ArchModSpec(name="identity_block_expansion", params={"num_new_layers": 1})],
        sample_inputs={"input_ids": x},
        verify_identity=True,
    )
    rep = reports[0]
    assert rep.applied and rep.identity_verified

    model.eval()
    with torch.no_grad():
        out_after = model(x).logits
    assert torch.allclose(out_before, out_after, atol=1e-5)

    # Backward pass: dense_4h_to_h MUST receive non-zero gradients (fails if dense_h_to_4h was zeroed!)
    inserted_pos = rep.details["inserted_positions"][0]
    model.train()
    loss = model(x).logits.pow(2).mean()
    loss.backward()

    new_blk: Any = model.layers[inserted_pos]
    assert new_blk.mlp.dense_4h_to_h.weight.grad is not None
    assert float(new_blk.mlp.dense_4h_to_h.weight.grad.abs().sum().item()) > 0.0, (
        "dense_h_to_4h was mistakenly zero-initialized by substring 'dense', killing MLP gradients!"
    )


# ---------------------------------------------------------------------------
# 4. Plugin 3: moe_shared_expert_adapter
# ---------------------------------------------------------------------------


def test_moe_shared_expert_adapter_step0_identity_grads_and_router_ple_freezing() -> None:
    torch.manual_seed(123)
    model = TinyMoECausalLM(vocab_size=48, hidden_size=24, num_layers=2)
    x = torch.tensor([[1, 4, 9, 16, 25], [2, 6, 12, 20, 30]], dtype=torch.long)

    model.eval()
    with torch.no_grad():
        out_before = model(x).logits.clone()

    spec = ArchModSpec(
        name="moe_shared_expert_adapter",
        params={
            "intermediate_size": 48,
            "gate_init": 1.0,
            "freeze_base_mlp": True,
            "freeze_routers": True,
            "freeze_ple": True,
        },
    )
    reports = apply_arch_mods(model, None, [spec], sample_inputs={"input_ids": x}, verify_identity=True)
    rep = reports[0]
    assert rep.applied is True
    assert rep.identity_verified is True
    assert rep.added_params > 0
    assert len(rep.details["wrapped_modules"]) == 2

    # Strict Step-0 numerical identity: torch.allclose(out_before, out_after, atol=1e-5)!
    model.eval()
    with torch.no_grad():
        out_after = model(x).logits
    assert torch.allclose(out_before, out_after, atol=1e-5), (
        f"moe_shared_expert_adapter broke Step-0 identity: "
        f"max_diff={(out_before - out_after).abs().max().item():.2e}"
    )

    # Verify MoE router gates AND PLE/vision tower are frozen, while shared domain expert is trainable.
    for layer in model.model.layers:
        wrapper: Any = layer.block_sparse_moe
        assert wrapper.base_module.gate.weight.requires_grad is False
        assert wrapper.shared_domain_expert_up.weight.requires_grad is True
        assert wrapper.shared_domain_expert_down.weight.requires_grad is True
        assert wrapper.shared_domain_expert_gate.requires_grad is True
    assert model.model.per_layer_embeddings.weight.requires_grad is False
    assert model.vision_tower.weight.requires_grad is False

    # Backward pass Step 0: W_down MUST receive non-zero gradients immediately!
    model.train()
    opt = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=1e-1)
    opt.zero_grad()
    loss0 = model(x).logits.pow(2).mean()
    loss0.backward()

    for layer in model.model.layers:
        wrapper = layer.block_sparse_moe
        assert wrapper.shared_domain_expert_down.weight.grad is not None
        assert float(wrapper.shared_domain_expert_down.weight.grad.abs().sum().item()) > 0.0
        assert wrapper.base_module.gate.weight.grad is None

    # After 1 optimizer step (W_down becomes non-zero), W_up and gate MUST also receive non-zero grads!
    opt.step()
    opt.zero_grad()
    loss1 = model(x).logits.pow(2).mean()
    loss1.backward()
    for layer in model.model.layers:
        wrapper = layer.block_sparse_moe
        assert wrapper.shared_domain_expert_up.weight.grad is not None
        assert float(wrapper.shared_domain_expert_up.weight.grad.abs().sum().item()) > 0.0
        assert wrapper.shared_domain_expert_gate.grad is not None
        assert float(wrapper.shared_domain_expert_gate.grad.abs().sum().item()) > 0.0


# ---------------------------------------------------------------------------
# 5. Plugin 4: rope_yarn_scale
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("scaling_type", ["yarn", "dynamic", "linear"])
def test_rope_yarn_scale_patches_config_and_rotary_modules(scaling_type: str) -> None:
    model = TinyCausalLM(vocab_size=32, hidden_size=16, num_layers=1, max_pos=4096)
    reports = apply_arch_mods(
        model,
        None,
        [
            ArchModSpec(
                name="rope_yarn_scale",
                params={"scaling_type": scaling_type, "factor": 4.0, "beta_fast": 32.0, "beta_slow": 1.0},
            )
        ],
    )
    rep = reports[0]
    assert rep.applied is True
    assert rep.added_params == 0
    assert model.config.max_position_embeddings == 16384
    assert model.config.rope_scaling["type"] == scaling_type
    assert model.config.rope_scaling["rope_type"] == scaling_type
    assert model.config.rope_scaling["factor"] == pytest.approx(4.0)
    assert model.config.rope_scaling["original_max_position_embeddings"] == 4096
    assert model.model.rotary_emb.scaling_factor == pytest.approx(4.0)
    assert model.model.rotary_emb.max_position_embeddings == 16384
    assert "model.rotary_emb" in rep.details["updated_rotary_modules"]

    with pytest.raises(ValueError, match="factor"):
        apply_arch_mods(model, None, [ArchModSpec(name="rope_yarn_scale", params={"factor": 0.5})])
    with pytest.raises(ValueError, match="scaling_type"):
        apply_arch_mods(
            model, None, [ArchModSpec(name="rope_yarn_scale", params={"scaling_type": "bogus"})]
        )


# ---------------------------------------------------------------------------
# 6. Full composed pipeline + portable manifest save/load round-trip
# ---------------------------------------------------------------------------


def test_arch_mods_composed_pipeline_and_manifest_roundtrip(tmp_path: Path) -> None:
    torch.manual_seed(2026)
    old_vocab = 48
    model = TinyCausalLM(vocab_size=old_vocab, hidden_size=24, intermediate_size=48, num_layers=2)
    tok = _FakeTokenizer(old_vocab)
    x = torch.tensor([[1, 5, 10, 20]], dtype=torch.long)

    model.eval()
    with torch.no_grad():
        logits_before = model(x).logits.clone()

    specs = [
        ArchModSpec(name="special_tokens_resize", params={"tokens": ["<tool_call>", "</tool_call>"]}),
        ArchModSpec(name="identity_block_expansion", params={"num_new_layers": 1}),
        ArchModSpec(name="moe_shared_expert_adapter", params={"intermediate_size": 32}),
        ArchModSpec(name="rope_yarn_scale", params={"scaling_type": "yarn", "factor": 2.0}),
        ArchModSpec(name="identity_block_expansion", enabled=False, params={"num_new_layers": 5}),
    ]
    reports = apply_arch_mods(model, tok, specs, sample_inputs={"input_ids": x}, verify_identity=True)
    assert len(reports) == 5
    assert reports[0].applied and reports[0].identity_verified
    assert reports[1].applied and reports[1].identity_verified
    assert reports[2].applied and reports[2].identity_verified
    assert reports[3].applied
    assert reports[4].applied is False and reports[4].details["skipped"] is True

    # Even after composing special_tokens_resize + identity_block_expansion + moe_shared_expert_adapter,
    # original-vocab Step-0 logits remain numerically identical!
    model.eval()
    with torch.no_grad():
        logits_after = model(x).logits
    assert torch.allclose(logits_before, logits_after[..., :old_vocab], atol=1e-5)

    # Manifest round-trip (directory path AND explicit JSON path).
    ckpt_dir = tmp_path / "custom_ckpt"
    manifest_path = save_arch_mod_manifest(
        ckpt_dir, specs, reports, metadata={"model_id": "tiny-test"}
    )
    assert manifest_path.is_file()
    loaded_from_dir = load_arch_mod_manifest(ckpt_dir)
    loaded_from_file = load_arch_mod_manifest(manifest_path)
    assert isinstance(loaded_from_dir, ArchModManifest)
    assert loaded_from_dir == loaded_from_file
    assert loaded_from_dir.specs == specs
    assert loaded_from_dir.reports == reports
    assert loaded_from_dir.metadata == {"model_id": "tiny-test"}

    # Unknown plugin raises KeyError cleanly.
    with pytest.raises(KeyError, match="nonexistent_arch_mod"):
        apply_arch_mods(model, None, [ArchModSpec(name="nonexistent_arch_mod")])


# ---------------------------------------------------------------------------
# 7. Real-hardware regressions: 4-bit BnB QLoRA Params4bit & Gemma-4 ScaledWordEmbedding
# ---------------------------------------------------------------------------


class _FakeQuantState:
    """Minimal stand-in for ``bitsandbytes.functional.QuantState``."""

    def __init__(self, dtype: torch.dtype, absmax: torch.Tensor) -> None:
        self.dtype = dtype
        self.absmax = absmax


class _FakeParams4bit(nn.Parameter):
    """Simulates ``bitsandbytes.nn.Params4bit`` (uint8 non-float tensor that cannot require_grad)."""

    quant_state: _FakeQuantState

    def __new__(
        cls,
        data: torch.Tensor,
        *,
        quant_state: _FakeQuantState,
    ) -> _FakeParams4bit:
        obj = super().__new__(cls, data, requires_grad=False)
        obj.quant_state = quant_state
        return obj

    def __deepcopy__(self, memo: dict[int, Any]) -> _FakeParams4bit:
        cloned = _FakeParams4bit(
            self.data.clone(),
            quant_state=_FakeQuantState(self.quant_state.dtype, self.quant_state.absmax.clone()),
        )
        memo[id(self)] = cloned
        return cloned


class _FakeLinear4bit(nn.Linear):
    """Simulates ``bitsandbytes.nn.Linear4bit`` with packed uint8 ``Params4bit`` weight."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        compute_dtype: torch.dtype = torch.float32,
        expose_dequantize: bool = True,
    ) -> None:
        super().__init__(in_features, out_features, bias=False)
        self.compute_dtype = compute_dtype
        self._expose_dequantize = expose_dequantize
        # Pack two 4-bit nibbles per uint8 byte like BnB 4-bit storage.
        total = in_features * out_features
        assert total % 2 == 0
        packed = torch.randint(0, 256, (total // 2, 1), dtype=torch.uint8)
        absmax = torch.tensor(0.25, dtype=torch.float32)
        qstate = _FakeQuantState(dtype=compute_dtype, absmax=absmax)
        self.weight = _FakeParams4bit(packed, quant_state=qstate)  # type: ignore[assignment]

    def _unpack_fp(self) -> torch.Tensor:
        w_any: Any = self.weight
        flat = w_any.data.reshape(-1)
        lo = (flat & 0x0F).float()
        hi = ((flat >> 4) & 0x0F).float()
        vals = torch.stack((lo, hi), dim=-1).reshape(self.out_features, self.in_features)
        out: torch.Tensor = ((vals - 7.5) / 7.5 * w_any.quant_state.absmax).to(self.compute_dtype)
        return out

    def dequantize(self) -> torch.Tensor:
        if not self._expose_dequantize:
            raise AttributeError("simulated module without native dequantize()")
        return self._unpack_fp()

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        w = self._unpack_fp().to(input.dtype)
        return F.linear(input, w, self.bias)


class _FakeLinear4bitNoHook(_FakeLinear4bit):
    """Simulates a 4-bit module without a `.dequantize()` method (exercises packed-uint8 fallback)."""

    dequantize = None  # type: ignore[assignment]

    def __init__(self, in_features: int, out_features: int, *, compute_dtype: torch.dtype = torch.float32) -> None:
        super().__init__(in_features, out_features, compute_dtype=compute_dtype, expose_dequantize=False)


class _Tiny4bitDecoderLayer(nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int, layer_idx: int, *, with_hook: bool = True) -> None:
        super().__init__()
        lin_cls = _FakeLinear4bit if with_hook else _FakeLinear4bitNoHook
        self.layer_idx = layer_idx
        self.input_layernorm = nn.LayerNorm(hidden_size)
        self.self_attn = nn.Module()
        self.self_attn.layer_idx = layer_idx  # type: ignore[assignment]
        self.self_attn.q_proj = lin_cls(hidden_size, hidden_size)
        self.self_attn.k_proj = lin_cls(hidden_size, hidden_size)
        self.self_attn.v_proj = lin_cls(hidden_size, hidden_size)
        self.self_attn.o_proj = lin_cls(hidden_size, hidden_size)
        self.post_attention_layernorm = nn.LayerNorm(hidden_size)
        self.mlp = nn.Module()
        self.mlp.gate_proj = lin_cls(hidden_size, intermediate_size)
        self.mlp.up_proj = lin_cls(hidden_size, intermediate_size)
        self.mlp.down_proj = lin_cls(intermediate_size, hidden_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.input_layernorm(x)
        q = self.self_attn.q_proj(h)  # type: ignore[operator]
        k = self.self_attn.k_proj(h)  # type: ignore[operator]
        v = self.self_attn.v_proj(h)  # type: ignore[operator]
        scores = torch.matmul(q, k.transpose(-2, -1)) * (float(x.shape[-1]) ** -0.5)
        attn_out = self.self_attn.o_proj(torch.matmul(torch.softmax(scores, dim=-1), v))  # type: ignore[operator]
        x = x + attn_out
        m = self.post_attention_layernorm(x)
        mlp_out = self.mlp.down_proj(F.silu(self.mlp.gate_proj(m)) * self.mlp.up_proj(m))  # type: ignore[operator]
        out: torch.Tensor = x + mlp_out
        return out


class _Tiny4bitCausalLM(nn.Module):
    def __init__(self, *, with_hook: bool = True) -> None:
        super().__init__()
        vocab_size, hidden_size, inter = 48, 16, 32
        self.config = SimpleNamespace(
            vocab_size=vocab_size,
            hidden_size=hidden_size,
            num_hidden_layers=2,
            layer_types=["linear_attention", "full_attention"],
        )
        self.model = nn.Module()
        self.model.embed_tokens = nn.Embedding(vocab_size, hidden_size)
        self.model.layers = nn.ModuleList(
            [_Tiny4bitDecoderLayer(hidden_size, inter, i, with_hook=with_hook) for i in range(2)]
        )
        self.model.norm = nn.LayerNorm(hidden_size)
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)

    def forward(self, input_ids: torch.Tensor) -> SimpleNamespace:
        h = self.model.embed_tokens(input_ids)  # type: ignore[operator]
        for layer in self.model.layers:  # type: ignore[union-attr]
            h = layer(h)
        h = self.model.norm(h)  # type: ignore[operator]
        return SimpleNamespace(logits=self.lm_head(h))


@pytest.mark.parametrize("with_hook", [True, False])
def test_identity_block_expansion_dequantizes_4bit_bnb_params_without_nonfloat_grad_crash(
    with_hook: bool,
) -> None:
    """Regression for L4 4-bit QLoRA crash: cloned uint8 Params4bit must dequantize to float nn.Linear."""
    torch.manual_seed(2026)
    model = _Tiny4bitCausalLM(with_hook=with_hook)
    x = torch.tensor([[1, 7, 13, 29]], dtype=torch.long)

    # Confirm the simulated 4-bit weight genuinely reproduces PyTorch's non-float requires_grad error.
    layers_before: Any = model.model.layers
    base_top: Any = layers_before[-1]
    assert base_top.self_attn.o_proj.weight.dtype == torch.uint8
    with pytest.raises(RuntimeError, match="floating point"):
        base_top.self_attn.o_proj.weight.requires_grad = True

    model.eval()
    with torch.no_grad():
        logits_before = model(x).logits.clone()

    reports = apply_arch_mods(
        model,
        None,
        [
            ArchModSpec(
                name="identity_block_expansion",
                params={"num_new_layers": 1, "strategy": "top", "freeze_base_layers": True, "train_new_layers": True},
            )
        ],
        sample_inputs={"input_ids": x},
        verify_identity=True,
    )
    rep = reports[0]
    assert rep.applied is True
    assert rep.identity_verified is True
    layers_after: Any = model.model.layers
    assert len(layers_after) == 3
    assert model.config.num_hidden_layers == 3
    assert model.config.layer_types == ["linear_attention", "full_attention", "full_attention"]

    inserted_pos = rep.details["inserted_positions"][0]
    dequantized = rep.details["dequantized_modules"][str(inserted_pos)]
    assert "self_attn.o_proj" in dequantized
    assert "mlp.down_proj" in dequantized

    # Cloned block must now hold standard floating-point trainable nn.Linear modules (zeroed outputs).
    cloned_blk: Any = layers_after[inserted_pos]
    for sub_lin in (
        cloned_blk.self_attn.q_proj,
        cloned_blk.self_attn.o_proj,
        cloned_blk.mlp.gate_proj,
        cloned_blk.mlp.down_proj,
    ):
        assert type(sub_lin) is nn.Linear
        assert sub_lin.weight.is_floating_point()
        assert sub_lin.weight.requires_grad is True
    assert float(cloned_blk.self_attn.o_proj.weight.abs().max().item()) == 0.0
    assert float(cloned_blk.mlp.down_proj.weight.abs().max().item()) == 0.0

    # Base 4-bit layers stay quantized uint8 & frozen.
    assert base_top.self_attn.o_proj.weight.dtype == torch.uint8
    assert base_top.self_attn.o_proj.weight.requires_grad is False

    # Step-0 logits match bit-for-bit on the 4-bit model!
    model.eval()
    with torch.no_grad():
        logits_after = model(x).logits
    assert torch.allclose(logits_before, logits_after, atol=1e-5)

    # Backward pass flows non-zero finite gradients into the dequantized cloned block.
    model.train()
    model.zero_grad(set_to_none=True)
    loss = model(x).logits.pow(2).mean()
    loss.backward()
    assert cloned_blk.self_attn.o_proj.weight.grad is not None
    assert float(cloned_blk.self_attn.o_proj.weight.grad.abs().sum().item()) > 0.0
    assert cloned_blk.mlp.down_proj.weight.grad is not None
    assert float(cloned_blk.mlp.down_proj.weight.grad.abs().sum().item()) > 0.0


class _FakeGemma4TextScaledWordEmbedding(nn.Embedding):
    """Simulates HF ``Gemma4TextScaledWordEmbedding`` scaling embeddings by ``sqrt(hidden_size)``."""

    def __init__(self, num_embeddings: int, embedding_dim: int, embed_scale: float) -> None:
        super().__init__(num_embeddings, embedding_dim, padding_idx=0)
        self.register_buffer("embed_scale", torch.tensor(float(embed_scale)), persistent=False)

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        scale: torch.Tensor = self.embed_scale  # type: ignore[assignment]
        return super().forward(input) * scale.to(self.weight.dtype)


class _TinyGemma4MoELM(nn.Module):
    """Simulates Gemma-4-26B-A4B-it: ScaledWordEmbedding + tied lm_head + softcap + MoE."""

    def __init__(self, vocab_size: int = 48, hidden_size: int = 24, num_layers: int = 2) -> None:
        super().__init__()
        import math

        self.config = SimpleNamespace(
            text_config=SimpleNamespace(
                vocab_size=vocab_size,
                hidden_size=hidden_size,
                num_hidden_layers=num_layers,
                final_logit_softcapping=30.0,
            ),
            vocab_size=vocab_size,
        )
        lang = nn.Module()
        lang.embed_tokens = _FakeGemma4TextScaledWordEmbedding(
            vocab_size, hidden_size, embed_scale=math.sqrt(hidden_size)
        )
        lang.layers = nn.ModuleList(
            [_TinyMoEDecoderLayer(hidden_size, expert_dim=32, layer_idx=i) for i in range(num_layers)]
        )
        lang.norm = nn.LayerNorm(hidden_size)

        self.model = nn.Module()
        self.model.language_model = lang
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)
        # Gemma-4 ties lm_head.weight to embed_tokens.weight
        self.lm_head.weight = lang.embed_tokens.weight

    def forward(self, input_ids: torch.Tensor) -> SimpleNamespace:
        lang: Any = self.model.language_model
        h = lang.embed_tokens(input_ids)
        for layer in lang.layers:
            h = layer(h)
        h = lang.norm(h)
        logits = self.lm_head(h)
        softcap = float(self.config.text_config.final_logit_softcapping)
        logits = softcap * torch.tanh(logits / softcap)
        return SimpleNamespace(logits=logits)


def test_gemma4_scaled_embedding_and_moe_adapter_preserve_step0_identity() -> None:
    """Regression for A100 Gemma-4-26B-A4B-it Step-0 diff=42.875 caused by dropping ScaledWordEmbedding."""
    torch.manual_seed(404)
    old_vocab = 48
    model = _TinyGemma4MoELM(vocab_size=old_vocab, hidden_size=24, num_layers=2)
    tok = _FakeTokenizer(old_vocab)
    x = torch.tensor([[1, 5, 11, 23, 37]], dtype=torch.long)

    model.eval()
    with torch.no_grad():
        logits_before = model(x).logits.clone()

    specs = [
        ArchModSpec(
            name="moe_shared_expert_adapter",
            params={"intermediate_size": 32, "freeze_routers": True, "freeze_ple": True},
        ),
        ArchModSpec(
            name="special_tokens_resize",
            params={
                "tokens": list(DEFAULT_RE_SPECIAL_TOKENS),
                "init_strategy": "mean",
                "train_embeddings": True,
                "train_new_tokens_only": True,
            },
        ),
    ]
    reports = apply_arch_mods(model, tok, specs, sample_inputs={"input_ids": x}, verify_identity=True)
    assert len(reports) == 2
    assert reports[0].applied and reports[0].identity_verified
    assert reports[1].applied and reports[1].identity_verified
    assert reports[1].details["tied_weights"] is True
    assert reports[1].details["preserved_embedding_subclass"] is True
    assert reports[1].details["embedding_class"] == "_FakeGemma4TextScaledWordEmbedding"

    emb_mod: Any = model.model.language_model.embed_tokens  # type: ignore[union-attr]
    assert isinstance(emb_mod, _FakeGemma4TextScaledWordEmbedding)
    assert emb_mod.num_embeddings == old_vocab + len(DEFAULT_RE_SPECIAL_TOKENS)
    assert model.lm_head.weight.data_ptr() == emb_mod.weight.data_ptr()

    # Exact Step-0 numerical identity across original vocabulary (max_abs_diff == 0, NOT 42.875!).
    model.eval()
    with torch.no_grad():
        logits_after = model(x).logits
    max_diff = float((logits_before - logits_after[..., :old_vocab]).abs().max().item())
    assert max_diff < 1e-5, f"Gemma-4 Step-0 identity broken after resize: max_abs_diff={max_diff}"

    # New special tokens forward + backward only update new token rows & shared domain expert.
    model.train()
    model.zero_grad(set_to_none=True)
    x_new = torch.tensor([[1, old_vocab, old_vocab + 1, 7]], dtype=torch.long)
    loss = model(x_new).logits.pow(2).mean()
    loss.backward()
    assert emb_mod.weight.grad is not None
    assert float(emb_mod.weight.grad[:old_vocab].abs().max().item()) == 0.0
    assert float(emb_mod.weight.grad[old_vocab:].abs().sum().item()) > 0.0


# ---------------------------------------------------------------------------
# M3a v2 Fixtures: Subword Tokenizer, Qwen3.5 VLM+MTP, Qwen3Moe, Mock PEFT
# ---------------------------------------------------------------------------


class _FakeSubwordTokenizer(_FakeTokenizer):
    """Deterministic subword-encoding tokenizer stub for testing ``subword_mean`` & save."""

    def __init__(self, vocab_size: int) -> None:
        super().__init__(vocab_size)
        self._base_vocab_size = vocab_size

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        del add_special_tokens
        ids: list[int] = []
        for idx, ch in enumerate(text.strip()):
            ids.append((ord(ch) * 7 + idx * 3) % self._base_vocab_size)
        return ids or [0]

    def get_vocab(self) -> dict[str, int]:
        return dict(self._vocab)

    def convert_tokens_to_ids(self, token: str) -> int:
        return self._vocab.get(token, -1)

    def save_pretrained(self, save_directory: str) -> None:
        out = Path(save_directory)
        out.mkdir(parents=True, exist_ok=True)
        (out / "tokenizer_config.json").write_text(
            json.dumps({"vocab_size": len(self._vocab)}, indent=2) + "\n",
            encoding="utf-8",
        )


class _TinyQwen3_5MoeMLP(nn.Module):
    """Simulates Qwen3.6-35B-A3B MoE block with native ``shared_expert`` + ``shared_expert_gate``."""

    def __init__(self, hidden_size: int, expert_dim: int = 24, shared_dim: int = 16) -> None:
        super().__init__()
        self.gate = nn.Linear(hidden_size, 2, bias=False)
        self.experts = nn.ModuleList([_TinySwiGLUMLP(hidden_size, expert_dim) for _ in range(2)])
        self.shared_expert = _TinySwiGLUMLP(hidden_size, shared_dim)
        self.shared_expert_gate = nn.Linear(hidden_size, 1, bias=False)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        router_logits = self.gate(x)
        weights = torch.softmax(router_logits, dim=-1)
        routed = weights[..., 0:1] * self.experts[0](x) + weights[..., 1:2] * self.experts[1](x)
        shared = torch.sigmoid(self.shared_expert_gate(x)) * self.shared_expert(x)
        return routed + shared, router_logits


class _TinyQwen3_5MoeDecoderLayer(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        expert_dim: int = 24,
        shared_dim: int = 16,
        layer_idx: int = 0,
    ) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.input_layernorm = nn.LayerNorm(hidden_size)
        self.self_attn = _TinySelfAttention(hidden_size, layer_idx=layer_idx)
        self.post_attention_layernorm = nn.LayerNorm(hidden_size)
        self.mlp = _TinyQwen3_5MoeMLP(hidden_size, expert_dim=expert_dim, shared_dim=shared_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.self_attn(self.input_layernorm(x))
        mlp_out = self.mlp(self.post_attention_layernorm(x))
        y = mlp_out[0] if isinstance(mlp_out, tuple) else mlp_out
        return x + y


class _TinyQwen3_5MoeVLM(nn.Module):
    """Simulates Qwen/Qwen3.6-35B-A3B VLM wrapper with ``text_config`` and ``mtp.layers.0``."""

    def __init__(
        self,
        vocab_size: int = 48,
        hidden_size: int = 16,
        num_layers: int = 2,
        expert_dim: int = 24,
        shared_dim: int = 16,
    ) -> None:
        super().__init__()
        self.config = SimpleNamespace(
            architectures=["Qwen3_5MoeForConditionalGeneration"],
            model_type="qwen3_5_moe",
            text_config=SimpleNamespace(
                vocab_size=vocab_size,
                hidden_size=hidden_size,
                num_hidden_layers=num_layers,
                shared_expert_intermediate_size=shared_dim,
                intermediate_size=expert_dim,
            ),
        )
        lang = nn.Module()
        lang.embed_tokens = nn.Embedding(vocab_size, hidden_size)
        lang.layers = nn.ModuleList(
            [
                _TinyQwen3_5MoeDecoderLayer(
                    hidden_size,
                    expert_dim=expert_dim,
                    shared_dim=shared_dim,
                    layer_idx=i,
                )
                for i in range(num_layers)
            ]
        )
        lang.norm = nn.LayerNorm(hidden_size)

        self.model = nn.Module()
        self.model.language_model = lang
        self.vision_tower = nn.Linear(hidden_size, hidden_size, bias=False)
        self.mtp = nn.Module()
        self.mtp.layers = nn.ModuleList(
            [
                _TinyQwen3_5MoeDecoderLayer(
                    hidden_size,
                    expert_dim=expert_dim,
                    shared_dim=shared_dim,
                    layer_idx=0,
                )
            ]
        )
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)

    def forward(self, input_ids: torch.Tensor) -> SimpleNamespace:
        lang: Any = self.model.language_model
        h = lang.embed_tokens(input_ids)
        for layer in lang.layers:
            h = layer(h)
        h = lang.norm(h)
        logits = self.lm_head(h)
        return SimpleNamespace(logits=logits, last_hidden_state=h)

    def forward_mtp(self, hidden_states: torch.Tensor) -> torch.Tensor:
        h = hidden_states
        mtp_layers: Any = self.mtp.layers
        for layer in mtp_layers:
            h = layer(h)
        return h


class _TinyQwen3MoeDecoderLayer(nn.Module):
    """Simulates HF Qwen3MoeDecoderLayer handling both tuple MoE and tensor dense MLPs."""

    def __init__(self, hidden_size: int, expert_dim: int, layer_idx: int) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.input_layernorm = nn.LayerNorm(hidden_size)
        self.self_attn = _TinySelfAttention(hidden_size, layer_idx=layer_idx)
        self.post_attention_layernorm = nn.LayerNorm(hidden_size)
        self.mlp = _TinySparseMoE(hidden_size, expert_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.self_attn(self.input_layernorm(x))
        mlp_out = self.mlp(self.post_attention_layernorm(x))
        y = mlp_out[0] if isinstance(mlp_out, tuple) else mlp_out
        return x + y


class _TinyQwen3MoeLM(nn.Module):
    """Simulates Qwen/Qwen3-Coder-30B-A3B-Instruct (no initial shared_expert, mlp_only_layers=[])."""

    def __init__(
        self,
        vocab_size: int = 48,
        hidden_size: int = 16,
        num_layers: int = 2,
        expert_dim: int = 24,
        dense_intermediate_size: int = 32,
        tied_weights: bool = False,
    ) -> None:
        super().__init__()
        self.config = SimpleNamespace(
            architectures=["Qwen3MoeForCausalLM"],
            model_type="qwen3_moe",
            vocab_size=vocab_size,
            hidden_size=hidden_size,
            num_hidden_layers=num_layers,
            intermediate_size=dense_intermediate_size,
            shared_expert_intermediate_size=0,
            mlp_only_layers=[],
            router_aux_loss_coef=0.05,
            output_router_logits=True,
        )
        self.model = nn.Module()
        self.model.embed_tokens = nn.Embedding(vocab_size, hidden_size)
        self.model.layers = nn.ModuleList(
            [_TinyQwen3MoeDecoderLayer(hidden_size, expert_dim, layer_idx=i) for i in range(num_layers)]
        )
        self.model.norm = nn.LayerNorm(hidden_size)
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)
        if tied_weights:
            self.lm_head.weight = self.model.embed_tokens.weight

    def forward(self, input_ids: torch.Tensor) -> SimpleNamespace:
        h = self.model.embed_tokens(input_ids)  # type: ignore[operator]
        for layer in self.model.layers:  # type: ignore[union-attr]
            h = layer(h)
        h = self.model.norm(h)  # type: ignore[operator]
        logits = self.lm_head(h)
        return SimpleNamespace(logits=logits, last_hidden_state=h)


class _MockLoraLinear(nn.Module):
    """Minimal pure-PyTorch LoRA wrapper matching PEFT ``base_layer`` + ``lora_A``/``lora_B`` layout."""

    def __init__(self, base_layer: nn.Linear, r: int = 4, alpha: float = 8.0) -> None:
        super().__init__()
        self.base_layer = base_layer
        for p in self.base_layer.parameters():
            p.requires_grad = False
        dev = base_layer.weight.device
        dt = base_layer.weight.dtype
        self.r = int(r)
        self.scaling = {"default": float(alpha) / float(r)}
        self.disable_adapters = False
        self.lora_A = nn.ModuleDict(
            {"default": nn.Linear(base_layer.in_features, self.r, bias=False, device=dev, dtype=dt)}
        )
        self.lora_B = nn.ModuleDict(
            {"default": nn.Linear(self.r, base_layer.out_features, bias=False, device=dev, dtype=dt)}
        )
        nn.init.kaiming_uniform_(self.lora_A["default"].weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B["default"].weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base_layer(x)
        if self.disable_adapters:
            return out
        delta = self.lora_B["default"](self.lora_A["default"](x)) * self.scaling["default"]
        return out + delta

    def merge_and_unload_linear(self) -> nn.Linear:
        has_bias = self.base_layer.bias is not None
        merged = nn.Linear(
            self.base_layer.in_features,
            self.base_layer.out_features,
            bias=has_bias,
            device=self.base_layer.weight.device,
            dtype=self.base_layer.weight.dtype,
        )
        with torch.no_grad():
            delta_w = (self.lora_B["default"].weight @ self.lora_A["default"].weight) * self.scaling["default"]
            merged.weight.copy_(self.base_layer.weight + delta_w)
            if has_bias and self.base_layer.bias is not None and merged.bias is not None:
                merged.bias.copy_(self.base_layer.bias)
        return merged


class _MockPeftModel(nn.Module):
    """Zero-dependency PEFT wrapper reproducing ``get_peft_model`` base freezing & adapter paths."""

    def __init__(
        self,
        base_model: nn.Module,
        *,
        target_leaves: tuple[str, ...] = ("q_proj", "v_proj"),
        r: int = 4,
        alpha: float = 8.0,
        exclude_subtrees: tuple[str, ...] = (
            "shared_expert",
            "shared_domain_expert",
            "aux_verifier_head",
        ),
    ) -> None:
        super().__init__()
        # Reproduce real PEFT behavior: freeze ALL base parameters first!
        for p in base_model.parameters():
            if p.requires_grad:
                p.requires_grad = False

        self.base_model = nn.Module()
        self.base_model.model = base_model
        self._lora_modules: list[_MockLoraLinear] = []
        self._wrapped_paths: list[str] = []

        def _inject(parent: nn.Module, prefix: str) -> None:
            for child_name, child in list(parent.named_children()):
                full = f"{prefix}.{child_name}" if prefix else child_name
                if any(ex in full for ex in exclude_subtrees):
                    continue
                if isinstance(child, nn.Linear) and child_name in target_leaves:
                    wrapped = _MockLoraLinear(child, r=r, alpha=alpha)
                    setattr(parent, child_name, wrapped)
                    self._lora_modules.append(wrapped)
                    self._wrapped_paths.append(full)
                else:
                    _inject(child, full)

        _inject(base_model, "")

    def get_base_model(self) -> nn.Module:
        return self.base_model.model  # type: ignore[return-value]

    @contextlib.contextmanager
    def disable_adapter(self) -> Iterator[None]:
        prev = [m.disable_adapters for m in self._lora_modules]
        for m in self._lora_modules:
            m.disable_adapters = True
        try:
            yield
        finally:
            for m, state in zip(self._lora_modules, prev, strict=True):
                m.disable_adapters = state

    def merge_and_unload(self) -> nn.Module:
        root = self.get_base_model()

        def _merge(parent: nn.Module) -> None:
            for child_name, child in list(parent.named_children()):
                if isinstance(child, _MockLoraLinear):
                    setattr(parent, child_name, child.merge_and_unload_linear())
                else:
                    _merge(child)

        _merge(root)
        self._lora_modules.clear()
        return root

    def save_pretrained(self, out_dir: str | Path) -> None:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        adapter_sd = {
            k: v.detach().cpu().clone()
            for k, v in self.state_dict().items()
            if ".lora_A." in k or ".lora_B." in k
        }
        torch.save(adapter_sd, out / "adapter_model.pt")
        (out / "adapter_config.json").write_text(
            json.dumps({"wrapped_paths": self._wrapped_paths}, indent=2) + "\n",
            encoding="utf-8",
        )

    def load_adapter_weights(self, ckpt_dir: str | Path) -> None:
        adapter_sd = torch.load(Path(ckpt_dir) / "adapter_model.pt", map_location="cpu", weights_only=True)
        own = dict(self.named_parameters())
        with torch.no_grad():
            for k, v in adapter_sd.items():
                own[k].copy_(v.to(device=own[k].device, dtype=own[k].dtype))

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        return self.base_model.model(*args, **kwargs)


# ---------------------------------------------------------------------------
# M3a Tests: Registry, ARCH-1+..5, Fail-Closed state.py, PEFT, KL, Fair Cast
# ---------------------------------------------------------------------------


def test_arch_mod_registry_has_all_v2_plugins() -> None:
    names = set(ARCH_MOD_REGISTRY.list_names())
    expected = {
        "special_tokens_resize",
        "semantic_domain_vocab_extension",
        "identity_block_expansion",
        "dense_top_block_expansion",
        "moe_shared_expert_adapter",
        "native_shared_expert_width_expansion",
        "native_qwen3_moe_shared_expert_injection",
        "aux_verifier_value_head",
        "rope_yarn_scale",
    }
    assert expected.issubset(names)
    assert len(DEFAULT_DOMAIN_SPECIAL_TOKENS) == 32
    assert len(set(DEFAULT_DOMAIN_SPECIAL_TOKENS)) == 32
    assert set(DEFAULT_RE_SPECIAL_TOKENS).issubset(DEFAULT_DOMAIN_SPECIAL_TOKENS)


@pytest.mark.parametrize("target_d", [32, 48])
@pytest.mark.parametrize("train_new_slice_only", [True, False])
def test_arch1_native_shared_expert_width_expansion_and_mtp_coexpansion(
    target_d: int,
    train_new_slice_only: bool,
) -> None:
    torch.manual_seed(1101 + target_d)
    old_d = 16
    model = _TinyQwen3_5MoeVLM(vocab_size=48, hidden_size=16, num_layers=2, shared_dim=old_d)
    x = torch.tensor([[1, 5, 11, 23]], dtype=torch.long)
    h_mtp = torch.randn(1, 4, 16)

    model.eval()
    with torch.no_grad():
        logits_before = model(x).logits.clone()
        mtp_before = model.forward_mtp(h_mtp).clone()

    specs = [
        ArchModSpec(
            name="native_shared_expert_width_expansion",
            params={
                "target_intermediate_size": target_d,
                "expand_mtp": True,
                "train_new_slice_only": train_new_slice_only,
                "freeze_routers": True,
                "freeze_ple": True,
            },
        )
    ]
    reports = apply_arch_mods(model, None, specs, sample_inputs={"input_ids": x}, verify_identity=True)
    assert len(reports) == 1
    rep = reports[0]
    assert rep.applied is True
    assert rep.identity_verified is True
    assert rep.added_params > 0
    assert rep.details["logits_identity_verified"] is True
    assert rep.details["prob_distribution_identity_verified"] is True
    assert rep.details["max_logit_diff"] < 1e-5
    assert rep.details["max_prob_diff"] < 1e-5
    assert len(rep.details["expanded_modules"]) == 2
    assert len(rep.details["expanded_mtp_modules"]) == 1

    # Preserves Qwen3_5MoeForConditionalGeneration wrapper and updates text_config.
    assert model.config.architectures == ["Qwen3_5MoeForConditionalGeneration"]
    assert model.config.text_config.shared_expert_intermediate_size == target_d

    # Exact Step-0 identity on BOTH main LM logits AND MTP layer!
    model.eval()
    with torch.no_grad():
        logits_after = model(x).logits
        mtp_after = model.forward_mtp(h_mtp)
    assert torch.allclose(logits_before, logits_after, atol=1e-5)
    assert torch.allclose(mtp_before, mtp_after, atol=1e-5)

    # Check expanded shapes, zero-init new down_proj slice, router/vision freeze, shared_expert_gate trainable.
    lang: Any = model.model.language_model
    mtp0: Any = model.mtp.layers[0]
    for blk in [*lang.layers, mtp0]:
        se = blk.mlp.shared_expert
        assert se.gate_proj.out_features == target_d
        assert se.up_proj.out_features == target_d
        assert se.down_proj.in_features == target_d
        assert float(se.down_proj.weight[:, old_d:].abs().max().item()) == 0.0
        assert blk.mlp.gate.weight.requires_grad is False
        assert blk.mlp.shared_expert_gate.weight.requires_grad is True
    assert model.vision_tower.weight.requires_grad is False

    # Step-0 and Step-1 gradient mask verification on BOTH decoder and MTP!
    model.train()
    model.zero_grad(set_to_none=True)
    loss = model(x).logits.pow(2).mean() + model.forward_mtp(h_mtp).pow(2).mean()
    loss.backward()

    for blk in [lang.layers[0], mtp0]:
        dg = blk.mlp.shared_expert.down_proj.weight.grad
        assert dg is not None
        assert float(dg[:, old_d:].abs().sum().item()) > 0.0
        if train_new_slice_only:
            assert float(dg[:, :old_d].abs().max().item()) == 0.0
        else:
            assert float(dg[:, :old_d].abs().sum().item()) > 0.0

    # Step 1: update down_proj so gate_proj & up_proj receive gradients through non-zero down_proj[:, old_d:].
    with torch.no_grad():
        for blk in [*lang.layers, mtp0]:
            se = blk.mlp.shared_expert
            if se.down_proj.weight.grad is not None:
                se.down_proj.weight -= 0.1 * se.down_proj.weight.grad

    model.zero_grad(set_to_none=True)
    loss2 = model(x).logits.pow(2).mean() + model.forward_mtp(h_mtp).pow(2).mean()
    loss2.backward()
    for blk in [lang.layers[0], mtp0]:
        for proj in (blk.mlp.shared_expert.gate_proj, blk.mlp.shared_expert.up_proj):
            assert proj.weight.grad is not None
            assert float(proj.weight.grad[old_d:].abs().sum().item()) > 0.0
            if train_new_slice_only:
                assert float(proj.weight.grad[:old_d].abs().max().item()) == 0.0


def test_arch1_mode_alias_expand_mtp_false_and_fail_closed_errors() -> None:
    torch.manual_seed(1102)
    model = _TinyQwen3_5MoeVLM(vocab_size=48, hidden_size=16, num_layers=2, shared_dim=16)
    x = torch.tensor([[1, 2, 3]], dtype=torch.long)

    reps = apply_arch_mods(
        model,
        None,
        [
            ArchModSpec(
                name="moe_shared_expert_adapter",
                params={
                    "mode": "native_widen",
                    "target_intermediate_size": 24,
                    "expand_mtp": False,
                },
            )
        ],
        sample_inputs={"input_ids": x},
        verify_identity=True,
    )
    rep = reps[0]
    assert rep.name == "moe_shared_expert_adapter"
    assert rep.applied and rep.identity_verified
    assert rep.details["mode"] == "native_widen"
    assert rep.details["delegated_plugin"] == "native_shared_expert_width_expansion"
    assert rep.details["expanded_mtp_modules"] == []
    lang: Any = model.model.language_model
    mtp0: Any = model.mtp.layers[0]
    assert lang.layers[0].mlp.shared_expert.gate_proj.out_features == 24
    assert mtp0.mlp.shared_expert.gate_proj.out_features == 16

    # Fail-closed: target <= old_d
    with pytest.raises(ValueError, match="target_intermediate_size"):
        apply_arch_mods(
            model,
            None,
            [ArchModSpec(name="native_shared_expert_width_expansion", params={"target_intermediate_size": 24})],
        )

    # Fail-closed: model lacking native shared_expert
    qwen3 = _TinyQwen3MoeLM(vocab_size=48, hidden_size=16, num_layers=2)
    with pytest.raises(ValueError, match="native_qwen3_moe_shared_expert_injection"):
        apply_arch_mods(
            qwen3,
            None,
            [ArchModSpec(name="native_shared_expert_width_expansion", params={"target_intermediate_size": 32})],
        )

    # Fail-closed: unsupported mode on moe_shared_expert_adapter
    with pytest.raises(ValueError, match="Unsupported moe_shared_expert_adapter mode"):
        apply_arch_mods(
            qwen3,
            None,
            [ArchModSpec(name="moe_shared_expert_adapter", params={"mode": "bogus"})],
        )


def test_arch2_native_qwen3_moe_shared_expert_injection_no_base_module() -> None:
    torch.manual_seed(1201)
    model = _TinyQwen3MoeLM(vocab_size=48, hidden_size=16, num_layers=2)
    x = torch.tensor([[2, 9, 17, 31]], dtype=torch.long)

    model.eval()
    with torch.no_grad():
        logits_before = model(x).logits.clone()

    reps = apply_arch_mods(
        model,
        None,
        [
            ArchModSpec(
                name="native_qwen3_moe_shared_expert_injection",
                params={"shared_expert_intermediate_size": 32, "freeze_routers": True},
            )
        ],
        sample_inputs={"input_ids": x},
        verify_identity=True,
    )
    rep = reps[0]
    assert rep.applied is True
    assert rep.identity_verified is True
    assert rep.details["logits_identity_verified"] is True
    assert rep.details["prob_distribution_identity_verified"] is True
    assert rep.details["max_logit_diff"] < 1e-5
    assert model.config.shared_expert_intermediate_size == 32

    # ZERO .base_module wrapping + exact vLLM state dict keys!
    sd_keys = set(model.state_dict().keys())
    for i, layer in enumerate(model.model.layers):  # type: ignore[union-attr]
        assert type(layer.mlp) is _TinySparseMoE
        assert not hasattr(layer.mlp, "base_module")
        assert f"model.layers.{i}.mlp.shared_expert.gate_proj.weight" in sd_keys
        assert f"model.layers.{i}.mlp.shared_expert.up_proj.weight" in sd_keys
        assert f"model.layers.{i}.mlp.shared_expert.down_proj.weight" in sd_keys
        assert f"model.layers.{i}.mlp.shared_expert_gate.weight" in sd_keys
        assert float(layer.mlp.shared_expert.down_proj.weight.abs().max().item()) == 0.0
        assert float(layer.mlp.shared_expert_gate.weight.abs().max().item()) == 0.0
        assert layer.mlp.gate.weight.requires_grad is False
        assert layer.mlp.shared_expert_gate.weight.requires_grad is True

    model.eval()
    with torch.no_grad():
        logits_after = model(x).logits
    assert torch.allclose(logits_before, logits_after, atol=1e-5)

    # Pickle / deepcopy compatibility (hook + module class are pickleable!)
    cloned_model = copy.deepcopy(model)
    cloned_model.eval()
    with torch.no_grad():
        assert torch.allclose(cloned_model(x).logits, logits_after, atol=1e-6)

    # Step-0 and Step-1 gradient flow
    model.train()
    model.zero_grad(set_to_none=True)
    model(x).logits.pow(2).mean().backward()
    l0_mlp: Any = model.model.layers[0].mlp  # type: ignore[index]
    assert l0_mlp.shared_expert.down_proj.weight.grad is not None
    assert float(l0_mlp.shared_expert.down_proj.weight.grad.abs().sum().item()) > 0.0
    assert l0_mlp.gate.weight.grad is None

    with torch.no_grad():
        for layer in model.model.layers:  # type: ignore[union-attr]
            layer.mlp.shared_expert.down_proj.weight -= 0.1 * layer.mlp.shared_expert.down_proj.weight.grad

    model.zero_grad(set_to_none=True)
    model(x).logits.pow(2).mean().backward()
    assert float(l0_mlp.shared_expert.gate_proj.weight.grad.abs().sum().item()) > 0.0
    assert float(l0_mlp.shared_expert.up_proj.weight.grad.abs().sum().item()) > 0.0
    assert float(l0_mlp.shared_expert_gate.weight.grad.abs().sum().item()) > 0.0

    # Mode alias native_inject on fresh model
    fresh = _TinyQwen3MoeLM(vocab_size=48, hidden_size=16, num_layers=2)
    alias_reps = apply_arch_mods(
        fresh,
        None,
        [
            ArchModSpec(
                name="moe_shared_expert_adapter",
                params={"mode": "native_inject", "shared_expert_intermediate_size": 24},
            )
        ],
        sample_inputs={"input_ids": x},
        verify_identity=True,
    )
    assert alias_reps[0].name == "moe_shared_expert_adapter"
    assert alias_reps[0].identity_verified is True
    assert alias_reps[0].details["mode"] == "native_inject"
    assert alias_reps[0].details["delegated_plugin"] == "native_qwen3_moe_shared_expert_injection"

    # Fail-closed on model that already has native shared_expert
    vlm = _TinyQwen3_5MoeVLM(vocab_size=48, hidden_size=16, num_layers=2)
    with pytest.raises(ValueError, match="native_shared_expert_width_expansion"):
        apply_arch_mods(
            vlm,
            None,
            [ArchModSpec(name="native_qwen3_moe_shared_expert_injection", params={"shared_expert_intermediate_size": 32})],
        )


def test_arch2_and_arch4_compose_in_both_orders() -> None:
    x = torch.tensor([[1, 6, 13, 27]], dtype=torch.long)

    # Order A: ARCH-2 -> ARCH-4
    torch.manual_seed(1202)
    m_a = _TinyQwen3MoeLM(vocab_size=48, hidden_size=16, num_layers=2)
    reps_a = apply_arch_mods(
        m_a,
        None,
        [
            ArchModSpec(name="native_qwen3_moe_shared_expert_injection", params={"shared_expert_intermediate_size": 24}),
            ArchModSpec(name="dense_top_block_expansion", params={"num_new_layers": 2, "intermediate_size": 36}),
        ],
        sample_inputs={"input_ids": x},
        verify_identity=True,
    )
    assert all(r.applied and r.identity_verified for r in reps_a)
    assert len(m_a.model.layers) == 4  # type: ignore[arg-type]
    assert m_a.config.mlp_only_layers == [2, 3]
    assert hasattr(m_a.model.layers[0].mlp, "shared_expert")  # type: ignore[index]
    assert not hasattr(m_a.model.layers[2].mlp, "shared_expert")  # type: ignore[index]

    # Order B: ARCH-4 -> ARCH-2
    torch.manual_seed(1202)
    m_b = _TinyQwen3MoeLM(vocab_size=48, hidden_size=16, num_layers=2)
    reps_b = apply_arch_mods(
        m_b,
        None,
        [
            ArchModSpec(name="dense_top_block_expansion", params={"num_new_layers": 2, "intermediate_size": 36}),
            ArchModSpec(name="native_qwen3_moe_shared_expert_injection", params={"shared_expert_intermediate_size": 24}),
        ],
        sample_inputs={"input_ids": x},
        verify_identity=True,
    )
    assert all(r.applied and r.identity_verified for r in reps_b)
    assert reps_b[1].details["skipped_dense_layers"] == [2, 3]
    assert len(reps_b[1].details["injected_modules"]) == 2
    assert hasattr(m_b.model.layers[1].mlp, "shared_expert")  # type: ignore[index]
    assert not hasattr(m_b.model.layers[2].mlp, "shared_expert")  # type: ignore[index]
    assert not hasattr(m_b.model.layers[3].mlp, "shared_expert")  # type: ignore[index]


def test_emit_qwen3_moe_shared_auto_map_valid_ast_offline_import_and_config_patch(
    tmp_path: Path,
) -> None:
    cfg_in = {
        "architectures": ["Qwen3MoeForCausalLM"],
        "model_type": "qwen3_moe",
        "hidden_size": 16,
        "shared_expert_intermediate_size": 32,
        "mlp_only_layers": [2, 3],
    }
    mod_path = emit_qwen3_moe_shared_auto_map(tmp_path, config_dict=cfg_in)
    assert mod_path == tmp_path / "modeling_qwen3_moe_shared.py"
    assert mod_path.is_file()

    source = mod_path.read_text(encoding="utf-8")
    tree = ast.parse(source)
    class_names = {node.name for node in ast.walk(tree) if isinstance(node, ast.ClassDef)}
    assert {
        "Qwen3MoeSharedConfig",
        "Qwen3MoeSharedExpertMLP",
        "_Qwen3MoeSharedForwardHook",
        "Qwen3MoeSharedForCausalLM",
    }.issubset(class_names)

    # Offline importlib execution without transformers installed!
    spec = importlib.util.spec_from_file_location("test_emitted_qwen3_moe_shared", mod_path)
    assert spec is not None and spec.loader is not None
    loaded_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loaded_mod)
    assert loaded_mod._HAS_TRANSFORMERS is False

    # Verify emitted MLP + hook math on both bare Tensor and tuple MoE output!
    mlp_host = _TinySparseMoE(16, 24)
    mlp_host.shared_expert = loaded_mod.Qwen3MoeSharedExpertMLP(16, 32)
    mlp_host.shared_expert_gate = nn.Linear(16, 1, bias=False)
    nn.init.zeros_(mlp_host.shared_expert.down_proj.weight)
    nn.init.zeros_(mlp_host.shared_expert_gate.weight)
    mlp_host.register_forward_hook(loaded_mod._Qwen3MoeSharedForwardHook(), with_kwargs=True)

    probe = torch.randn(1, 3, 16)
    out_step0, router_logits = mlp_host(probe)
    mlp_host._obf_re_rl_arch_mod_disabled = True
    out_disabled, _ = mlp_host(probe)
    assert torch.allclose(out_step0, out_disabled, atol=1e-6)
    assert router_logits.shape == (1, 3, 4)

    # Verify config.json patching preserves Qwen3MoeForCausalLM & adds auto_map!
    patched = json.loads((tmp_path / "config.json").read_text(encoding="utf-8"))
    assert patched["architectures"] == ["Qwen3MoeForCausalLM"]
    assert patched["model_type"] == "qwen3_moe"
    assert patched["shared_expert_intermediate_size"] == 32
    assert patched["mlp_only_layers"] == [2, 3]
    assert patched["auto_map"] == {
        "AutoConfig": "modeling_qwen3_moe_shared.Qwen3MoeSharedConfig",
        "AutoModelForCausalLM": "modeling_qwen3_moe_shared.Qwen3MoeSharedForCausalLM",
    }


@pytest.mark.parametrize("tied_weights", [False, True])
@pytest.mark.parametrize("lm_head_bias", [False, True])
def test_arch3_split_logits_vs_prob_distribution_identity_and_subword_mean(
    tied_weights: bool,
    lm_head_bias: bool,
) -> None:
    old_vocab = 48
    x = torch.tensor([[1, 7, 19, 33]], dtype=torch.long)

    # 1. Unmasked mean init: logits identity True, prob identity False, legacy identity_verified True.
    torch.manual_seed(1301)
    m_unmasked = TinyCausalLM(
        vocab_size=old_vocab,
        hidden_size=16,
        num_layers=2,
        tied_weights=tied_weights,
        lm_head_bias=lm_head_bias,
    )
    tok1 = _FakeSubwordTokenizer(old_vocab)
    rep1 = apply_arch_mods(
        m_unmasked,
        tok1,
        [ArchModSpec(name="special_tokens_resize", params={"init_strategy": "mean"})],
        sample_inputs={"input_ids": x},
        verify_identity=True,
    )[0]
    assert rep1.identity_verified is True
    assert rep1.details["logits_identity_verified"] is True
    assert rep1.details["prob_distribution_identity_verified"] is False
    assert rep1.details["new_token_prob_mass"] > 1e-5
    assert rep1.details["max_prob_diff"] > 1e-5
    for k in ARCH_MOD_REPORT_DETAIL_KEYS:
        if k != "weights_sha256":
            assert k in rep1.details

    # 2. Unmasked + require_prob_identity=True -> identity_verified False!
    torch.manual_seed(1301)
    m_strict = TinyCausalLM(
        vocab_size=old_vocab,
        hidden_size=16,
        num_layers=2,
        tied_weights=tied_weights,
        lm_head_bias=lm_head_bias,
    )
    tok2 = _FakeSubwordTokenizer(old_vocab)
    rep2 = apply_arch_mods(
        m_strict,
        tok2,
        [
            ArchModSpec(
                name="special_tokens_resize",
                params={"init_strategy": "mean", "require_prob_identity": True},
            )
        ],
        sample_inputs={"input_ids": x},
        verify_identity=True,
    )[0]
    assert rep2.identity_verified is False
    assert rep2.details["logits_identity_verified"] is True
    assert rep2.details["prob_distribution_identity_verified"] is False

    # 3. ARCH-3 semantic_domain_vocab_extension (subword_mean + mask_new_tokens_step0=True).
    torch.manual_seed(1301)
    m_sem = TinyCausalLM(
        vocab_size=old_vocab,
        hidden_size=16,
        num_layers=2,
        tied_weights=tied_weights,
        lm_head_bias=lm_head_bias,
    )
    tok3 = _FakeSubwordTokenizer(old_vocab)
    orig_emb = m_sem.model.embed_tokens.weight.detach().clone()
    global_mean = orig_emb.float().mean(dim=0)
    expected_sub_ids = tok3.encode("tool call", add_special_tokens=False)
    expected_first_row = orig_emb[expected_sub_ids].float().mean(dim=0)

    m_sem.eval()
    with torch.no_grad():
        ref_logits = m_sem(x).logits.clone()

    rep3 = apply_arch_mods(
        m_sem,
        tok3,
        [
            ArchModSpec(
                name="semantic_domain_vocab_extension",
                params={"train_embeddings": True, "train_new_tokens_only": True},
            )
        ],
        sample_inputs={"input_ids": x},
        verify_identity=True,
    )[0]
    assert rep3.name == "semantic_domain_vocab_extension"
    assert rep3.applied is True
    assert rep3.identity_verified is True
    assert rep3.details["logits_identity_verified"] is True
    assert rep3.details["prob_distribution_identity_verified"] is True
    assert rep3.details["max_logit_diff"] < 1e-5
    assert rep3.details["max_prob_diff"] < 1e-6
    assert rep3.details["new_token_prob_mass"] < 1e-12
    assert rep3.details["subword_initialized_rows"] == len(DEFAULT_DOMAIN_SPECIAL_TOKENS)

    # First added token (<tool_call>) uses subword_mean, distinct from global mean!
    first_tid = tok3.convert_tokens_to_ids(DEFAULT_DOMAIN_SPECIAL_TOKENS[0])
    assert first_tid == old_vocab
    assert torch.allclose(m_sem.model.embed_tokens.weight[first_tid], expected_first_row, atol=1e-5)
    assert not torch.allclose(m_sem.model.embed_tokens.weight[first_tid], global_mean, atol=1e-3)

    if not lm_head_bias:
        assert m_sem.lm_head.bias is None
        assert rep3.details["logit_bias_hook_attached"] is True
        assert set_new_token_logit_mask(m_sem, False) == 1
        m_sem.eval()
        with torch.no_grad():
            unmasked_info = compare_prob_distributions_close(
                ref_logits, m_sem(x).logits, vocab_slice=old_vocab
            )
        assert unmasked_info["prob_distribution_identity_verified"] is False
        assert unmasked_info["new_token_prob_mass"] > 1e-5

        assert set_new_token_logit_mask(m_sem, True) == 1
        with torch.no_grad():
            remasked_info = compare_prob_distributions_close(
                ref_logits, m_sem(x).logits, vocab_slice=old_vocab
            )
        assert remasked_info["prob_distribution_identity_verified"] is True
        assert remasked_info["new_token_prob_mass"] < 1e-12
    else:
        assert m_sem.lm_head.bias is not None
        assert torch.allclose(
            m_sem.lm_head.bias[old_vocab:],
            torch.full((len(DEFAULT_DOMAIN_SPECIAL_TOKENS),), -50.0),
            atol=1e-5,
        )


def test_arch4_dense_top_block_expansion_on_moe_and_4bit() -> None:
    x = torch.tensor([[1, 5, 9, 17]], dtype=torch.long)

    # 1. ARCH-4 on _TinyQwen3MoeLM
    torch.manual_seed(1401)
    qwen3 = _TinyQwen3MoeLM(vocab_size=48, hidden_size=16, num_layers=2, dense_intermediate_size=32)
    reps = apply_arch_mods(
        qwen3,
        None,
        [
            ArchModSpec(
                name="dense_top_block_expansion",
                params={"num_new_layers": 2, "intermediate_size": 40, "freeze_base_layers": True},
            )
        ],
        sample_inputs={"input_ids": x},
        verify_identity=True,
    )
    rep = reps[0]
    assert rep.name == "dense_top_block_expansion"
    assert rep.applied and rep.identity_verified
    assert len(qwen3.model.layers) == 4  # type: ignore[arg-type]
    assert qwen3.config.num_hidden_layers == 4
    assert qwen3.config.mlp_only_layers == [2, 3]
    assert qwen3.config.intermediate_size == 40
    for pos in (2, 3):
        blk: Any = qwen3.model.layers[pos]  # type: ignore[index]
        assert not hasattr(blk.mlp, "experts")
        assert not hasattr(blk.mlp, "gate")
        assert blk.mlp.gate_proj.out_features == 40
        assert getattr(blk, "_obf_re_rl_dense_expanded_block", False) is True
    for base_pos in (0, 1):
        for p in qwen3.model.layers[base_pos].parameters():  # type: ignore[index]
            assert not p.requires_grad

    qwen3.train()
    qwen3.zero_grad(set_to_none=True)
    qwen3(x).logits.pow(2).mean().backward()
    for pos in (2, 3):
        blk = qwen3.model.layers[pos]  # type: ignore[index]
        assert float(blk.self_attn.o_proj.weight.grad.abs().sum().item()) > 0.0
        assert float(blk.mlp.down_proj.weight.grad.abs().sum().item()) > 0.0

    # 2. identity_block_expansion(dense_mlp_only=True) on tuple-unpacking TinyMoECausalLM!
    torch.manual_seed(1402)
    tup_moe = TinyMoECausalLM(vocab_size=48, hidden_size=16, num_layers=2)
    reps_tup = apply_arch_mods(
        tup_moe,
        None,
        [
            ArchModSpec(
                name="identity_block_expansion",
                params={"num_new_layers": 1, "strategy": "top", "dense_mlp_only": True, "intermediate_size": 28},
            )
        ],
        sample_inputs={"input_ids": x},
        verify_identity=True,
    )
    assert reps_tup[0].applied and reps_tup[0].identity_verified
    new_blk: Any = tup_moe.model.layers[-1]
    assert new_blk.block_sparse_moe.return_tuple is True

    # 3. ARCH-4 on 4-bit BnB quantized model (_Tiny4bitCausalLM)
    torch.manual_seed(1403)
    q4 = _Tiny4bitCausalLM(with_hook=True)
    reps_q4 = apply_arch_mods(
        q4,
        None,
        [ArchModSpec(name="dense_top_block_expansion", params={"num_new_layers": 1, "intermediate_size": 32})],
        sample_inputs={"input_ids": x},
        verify_identity=True,
    )
    assert reps_q4[0].applied and reps_q4[0].identity_verified
    assert len(q4.model.layers) == 3
    q4.train()
    q4.zero_grad(set_to_none=True)
    q4(x).logits.pow(2).mean().backward()
    assert float(q4.model.layers[-1].mlp.down_proj.weight.grad.abs().sum().item()) > 0.0


def test_arch5_aux_verifier_value_head_identity_and_aux_loss_grads() -> None:
    torch.manual_seed(1501)
    model = _TinyQwen3_5MoeVLM(vocab_size=48, hidden_size=16, num_layers=2)
    x = torch.tensor([[1, 4, 8, 12], [2, 6, 10, 14]], dtype=torch.long)

    reps = apply_arch_mods(
        model,
        None,
        [
            ArchModSpec(
                name="aux_verifier_value_head",
                params={"hidden_dim": 32, "num_outputs": 3, "zero_init": True},
            )
        ],
        sample_inputs={"input_ids": x},
        verify_identity=True,
    )
    rep = reps[0]
    assert rep.applied and rep.identity_verified
    assert rep.details["max_logit_diff"] == 0.0
    assert rep.details["max_prob_diff"] == 0.0
    head: Any = model.aux_verifier_head
    assert getattr(head, "_obf_re_rl_aux_verifier_head", False) is True

    out = model(x)
    h_3d = out.last_hidden_state.detach().clone().requires_grad_(True)
    assert float(head(h_3d).abs().max().item()) == 0.0
    assert float(head(h_3d[:, -1, :]).abs().max().item()) == 0.0

    # detach_hidden=True: head trains, hidden receives no grad.
    targets = torch.tensor([[1.0, 0.8, 0.2], [0.0, 0.1, 0.9]], dtype=torch.float32)
    head.zero_grad(set_to_none=True)
    loss_det = head.compute_aux_loss(h_3d, targets, loss_coef=0.1, detach_hidden=True)
    assert torch.isfinite(loss_det) and float(loss_det.item()) > 0.0
    loss_det.backward()
    assert head.down_proj.weight.grad is not None
    assert float(head.down_proj.weight.grad.abs().sum().item()) > 0.0
    assert h_3d.grad is None

    # Step down_proj, then detach_hidden=False flows grads into gate_proj, up_proj, AND hidden!
    with torch.no_grad():
        head.down_proj.weight -= 0.1 * head.down_proj.weight.grad
    h_2d = out.last_hidden_state[:, -1, :].detach().clone().requires_grad_(True)
    head.zero_grad(set_to_none=True)
    loss_att = head.compute_aux_loss(h_2d, targets, loss_coef=0.2, detach_hidden=False)
    loss_att.backward()
    assert float(head.gate_proj.weight.grad.abs().sum().item()) > 0.0
    assert float(head.up_proj.weight.grad.abs().sum().item()) > 0.0
    assert h_2d.grad is not None and float(h_2d.grad.abs().sum().item()) > 0.0


def test_state_save_load_forward_equivalence_all_plugins(tmp_path: Path) -> None:
    x = torch.tensor([[1, 5, 11, 19]], dtype=torch.long)
    h_mtp = torch.randn(1, 4, 16)

    # (a) _TinyQwen3_5MoeVLM: ARCH-1+ (with MTP) + ARCH-3 + ARCH-5
    torch.manual_seed(1601)
    vlm_base = _TinyQwen3_5MoeVLM(vocab_size=48, hidden_size=16, num_layers=2, shared_dim=16)
    vlm_a = copy.deepcopy(vlm_base)
    vlm_b = copy.deepcopy(vlm_base)
    tok_a = _FakeSubwordTokenizer(48)
    tok_b = _FakeSubwordTokenizer(48)
    specs_vlm = [
        ArchModSpec(
            name="native_shared_expert_width_expansion",
            params={"target_intermediate_size": 32, "expand_mtp": True, "train_new_slice_only": True},
        ),
        ArchModSpec(
            name="semantic_domain_vocab_extension",
            params={"train_embeddings": True, "train_new_tokens_only": True},
        ),
        ArchModSpec(name="aux_verifier_value_head", params={"hidden_dim": 24, "num_outputs": 3}),
    ]
    reps_a = apply_arch_mods(vlm_a, tok_a, specs_vlm, sample_inputs={"input_ids": x}, verify_identity=True)
    # Train ONLY arch-mod parameters for 2 SGD steps (including MTP + aux head + new vocab token!).
    for p in vlm_a.parameters():
        p.requires_grad = False
    ensure_arch_mod_params_trainable(vlm_a)
    arch_params_a = [p for p in vlm_a.parameters() if p.requires_grad]
    opt_a = torch.optim.SGD(arch_params_a, lr=0.2)
    x_new_vlm = torch.tensor([[1, 48, 49, 11]], dtype=torch.long)
    targets = torch.tensor([[1.0, 0.7, 0.3]])
    for _ in range(2):
        opt_a.zero_grad(set_to_none=True)
        out = vlm_a(x_new_vlm)
        loss = (
            out.logits.pow(2).mean()
            + vlm_a.forward_mtp(h_mtp).pow(2).mean()
            + vlm_a.aux_verifier_head.compute_aux_loss(out.last_hidden_state, targets)  # type: ignore[operator]
        )
        loss.backward()
        opt_a.step()

    ckpt_a = tmp_path / "ckpt_vlm"
    weights_p = save_arch_mod_state(vlm_a, tok_a, ckpt_a, reports=reps_a, specs=specs_vlm)
    assert weights_p == ckpt_a / WEIGHTS_FILENAME
    assert (ckpt_a / MANIFEST_FILENAME).is_file()
    assert (ckpt_a / "tokenizer_config.json").is_file()
    manifest_a = load_arch_mod_manifest(ckpt_a)
    sha_a = manifest_a.metadata["arch_mod_state"]["weights_sha256"]
    assert all(r.details["weights_sha256"] == sha_a for r in reps_a if r.applied)
    assert all(r.details["weights_sha256"] == sha_a for r in manifest_a.reports if r.applied)

    apply_arch_mods(vlm_b, tok_b, specs_vlm)
    vlm_a.eval()
    vlm_b.eval()
    with torch.no_grad():
        assert not torch.allclose(vlm_a(x_new_vlm).logits, vlm_b(x_new_vlm).logits, atol=1e-4)

    load_info_a = load_arch_mod_state(vlm_b, ckpt_a)
    assert load_info_a["weights_sha256"] == sha_a
    assert load_info_a["loaded_tensors"] > 0
    with torch.no_grad():
        out_a = vlm_a(x_new_vlm)
        out_b = vlm_b(x_new_vlm)
        assert torch.equal(out_a.logits, out_b.logits)
        assert torch.equal(vlm_a.forward_mtp(h_mtp), vlm_b.forward_mtp(h_mtp))
        assert torch.equal(
            vlm_a.aux_verifier_head(out_a.last_hidden_state),  # type: ignore[operator]
            vlm_b.aux_verifier_head(out_b.last_hidden_state),  # type: ignore[operator]
        )

    # Verify in-place reload preserved backward grad-mask hooks!
    vlm_b.train()
    vlm_b.zero_grad(set_to_none=True)
    (vlm_b(x_new_vlm).logits.pow(2).mean() + vlm_b.forward_mtp(h_mtp).pow(2).mean()).backward()
    lang_b: Any = vlm_b.model.language_model
    assert float(lang_b.embed_tokens.weight.grad[:48].abs().max().item()) == 0.0
    assert float(lang_b.embed_tokens.weight.grad[48:].abs().sum().item()) > 0.0
    assert float(lang_b.layers[0].mlp.shared_expert.down_proj.weight.grad[:, :16].abs().max().item()) == 0.0
    assert float(lang_b.layers[0].mlp.shared_expert.down_proj.weight.grad[:, 16:].abs().sum().item()) > 0.0

    # (b) _TinyQwen3MoeLM (tied weights): ARCH-2 + ARCH-4 + ARCH-3
    torch.manual_seed(1602)
    q3_base = _TinyQwen3MoeLM(vocab_size=48, hidden_size=16, num_layers=2, tied_weights=True)
    q3_a = copy.deepcopy(q3_base)
    q3_b = copy.deepcopy(q3_base)
    tok_q3_a = _FakeSubwordTokenizer(48)
    tok_q3_b = _FakeSubwordTokenizer(48)
    specs_q3 = [
        ArchModSpec(name="native_qwen3_moe_shared_expert_injection", params={"shared_expert_intermediate_size": 24}),
        ArchModSpec(name="dense_top_block_expansion", params={"num_new_layers": 1, "intermediate_size": 32}),
        ArchModSpec(name="semantic_domain_vocab_extension", params={"train_new_tokens_only": True}),
    ]
    apply_arch_mods(q3_a, tok_q3_a, specs_q3)
    for p in q3_a.parameters():
        p.requires_grad = False
    ensure_arch_mod_params_trainable(q3_a)
    opt_q3 = torch.optim.SGD([p for p in q3_a.parameters() if p.requires_grad], lr=0.2)
    for _ in range(2):
        opt_q3.zero_grad(set_to_none=True)
        q3_a(x_new_vlm).logits.pow(2).mean().backward()
        opt_q3.step()

    ckpt_q3 = tmp_path / "ckpt_q3"
    save_arch_mod_state(q3_a, tok_q3_a, ckpt_q3)
    manifest_q3 = load_arch_mod_manifest(ckpt_q3)
    assert manifest_q3.metadata["arch_mod_state"]["tied_pairs"]

    apply_arch_mods(q3_b, tok_q3_b, specs_q3)
    load_arch_mod_state(q3_b, ckpt_q3)
    assert q3_b.lm_head.weight.data_ptr() == q3_b.model.embed_tokens.weight.data_ptr()  # type: ignore[union-attr]
    q3_a.eval()
    q3_b.eval()
    with torch.no_grad():
        assert torch.equal(q3_a(x_new_vlm).logits, q3_b(x_new_vlm).logits)

    # (c) Legacy moe_shared_expert_adapter + identity_block_expansion
    torch.manual_seed(1603)
    leg_base = TinyMoECausalLM(vocab_size=48, hidden_size=16, num_layers=2)
    leg_a = copy.deepcopy(leg_base)
    leg_b = copy.deepcopy(leg_base)
    specs_leg = [
        ArchModSpec(name="moe_shared_expert_adapter", params={"intermediate_size": 20}),
        ArchModSpec(name="identity_block_expansion", params={"num_new_layers": 1, "strategy": "top"}),
    ]
    apply_arch_mods(leg_a, None, specs_leg)
    for p in leg_a.parameters():
        p.requires_grad = False
    ensure_arch_mod_params_trainable(leg_a)
    opt_leg = torch.optim.SGD([p for p in leg_a.parameters() if p.requires_grad], lr=0.2)
    for _ in range(2):
        opt_leg.zero_grad(set_to_none=True)
        leg_a(x).logits.pow(2).mean().backward()
        opt_leg.step()

    ckpt_leg = tmp_path / "ckpt_leg"
    save_arch_mod_state(leg_a, None, ckpt_leg)
    apply_arch_mods(leg_b, None, specs_leg)
    load_arch_mod_state(leg_b, ckpt_leg)
    leg_a.eval()
    leg_b.eval()
    with torch.no_grad():
        assert torch.equal(leg_a(x).logits, leg_b(x).logits)

    # (d) rope_yarn_scale-only (0 arch-mod tensors) saves & reloads cleanly.
    torch.manual_seed(1604)
    rope_m = TinyCausalLM(vocab_size=48, hidden_size=16, num_layers=2)
    apply_arch_mods(rope_m, None, [ArchModSpec(name="rope_yarn_scale", params={"factor": 2.0})])
    ckpt_rope = tmp_path / "ckpt_rope"
    save_arch_mod_state(rope_m, None, ckpt_rope)
    rope_info = load_arch_mod_state(rope_m, ckpt_rope)
    assert rope_info["loaded_tensors"] == 0


def test_mock_peft_plus_arch_mods_combined_roundtrip_and_base_layer_mapping(tmp_path: Path) -> None:
    torch.manual_seed(1701)
    base_orig = _TinyQwen3_5MoeVLM(vocab_size=48, hidden_size=16, num_layers=2, shared_dim=16)
    m_train = copy.deepcopy(base_orig)
    m_reload = copy.deepcopy(base_orig)
    tok_train = _FakeSubwordTokenizer(48)
    tok_reload = _FakeSubwordTokenizer(48)

    specs = [
        ArchModSpec(
            name="native_shared_expert_width_expansion",
            params={"target_intermediate_size": 32, "expand_mtp": True, "train_new_slice_only": True},
        ),
        ArchModSpec(
            name="semantic_domain_vocab_extension",
            params={"train_embeddings": True, "train_new_tokens_only": True},
        ),
        ArchModSpec(name="aux_verifier_value_head", params={"hidden_dim": 24, "num_outputs": 3}),
    ]
    # Exact Contract C4 order: base -> apply_arch_mods -> PEFT -> ensure_arch_mod_params_trainable!
    reps = apply_arch_mods(m_train, tok_train, specs)
    peft_train = _MockPeftModel(m_train, target_leaves=("q_proj", "v_proj"), r=4, alpha=8.0)

    # Before ensure_arch_mod_params_trainable, PEFT froze all arch-mod params!
    lang_t: Any = m_train.model.language_model
    assert lang_t.layers[0].mlp.shared_expert.down_proj.weight.requires_grad is False
    assert m_train.aux_verifier_head.down_proj.weight.requires_grad is False  # type: ignore[union-attr]

    re_enabled = ensure_arch_mod_params_trainable(peft_train)
    assert len(re_enabled) > 0
    assert lang_t.layers[0].mlp.shared_expert.down_proj.weight.requires_grad is True
    assert m_train.mtp.layers[0].mlp.shared_expert.down_proj.weight.requires_grad is True  # type: ignore[index]
    assert m_train.aux_verifier_head.down_proj.weight.requires_grad is True  # type: ignore[union-attr]
    # Routers, vision_tower, and frozen base projections MUST remain frozen!
    assert lang_t.layers[0].mlp.gate.weight.requires_grad is False
    assert m_train.vision_tower.weight.requires_grad is False
    assert lang_t.layers[0].self_attn.k_proj.weight.requires_grad is False

    # Train BOTH LoRA and arch-mod params together!
    x_new = torch.tensor([[1, 48, 49, 11]], dtype=torch.long)
    h_mtp = torch.randn(1, 4, 16)
    targets = torch.tensor([[1.0, 0.6, 0.4]])
    opt = torch.optim.SGD([p for p in peft_train.parameters() if p.requires_grad], lr=0.15)
    for _ in range(3):
        opt.zero_grad(set_to_none=True)
        out = peft_train(x_new)
        loss = (
            out.logits.pow(2).mean()
            + m_train.forward_mtp(h_mtp).pow(2).mean()
            + m_train.aux_verifier_head.compute_aux_loss(out.last_hidden_state, targets)  # type: ignore[operator]
        )
        loss.backward()
        opt.step()

    # Save PEFT + save_arch_mod_state using RAW DICTS (matching grpo_step.py:460!).
    ckpt_dir = tmp_path / "peft_arch_ckpt"
    peft_train.save_pretrained(ckpt_dir)
    raw_specs = [s.model_dump(mode="json") for s in specs]
    raw_reports = [r.model_dump(mode="json") for r in reps]
    save_arch_mod_state(peft_train, tok_train, ckpt_dir, reports=raw_reports, specs=raw_specs)
    assert all("weights_sha256" in r["details"] for r in raw_reports if r["applied"])

    # Rebuild and reload BOTH PEFT + arch_mods!
    apply_arch_mods(m_reload, tok_reload, specs)
    peft_reload = _MockPeftModel(m_reload, target_leaves=("q_proj", "v_proj"), r=4, alpha=8.0)
    ensure_arch_mod_params_trainable(peft_reload)
    peft_reload.load_adapter_weights(ckpt_dir)
    load_arch_mod_state(peft_reload, ckpt_dir)

    peft_train.eval()
    peft_reload.eval()
    with torch.no_grad():
        out_t = peft_train(x_new)
        out_r = peft_reload(x_new)
        assert torch.equal(out_t.logits, out_r.logits)
        assert torch.equal(m_train.forward_mtp(h_mtp), m_reload.forward_mtp(h_mtp))
        assert torch.equal(
            m_train.aux_verifier_head(out_t.last_hidden_state),  # type: ignore[operator]
            m_reload.aux_verifier_head(out_r.last_hidden_state),  # type: ignore[operator]
        )

    # .base_layer. stress test: wrap shared_expert.down_proj with _MockLoraLinear!
    # Verify canonical keys have NO .base_layer. and NO .lora_A/.lora_B, and reload works into
    # BOTH a PEFT-wrapped target AND a plain unwrapped target!
    m_bl_src = copy.deepcopy(base_orig)
    apply_arch_mods(
        m_bl_src,
        None,
        [ArchModSpec(name="native_shared_expert_width_expansion", params={"target_intermediate_size": 32})],
    )
    peft_bl_src = _MockPeftModel(
        m_bl_src, target_leaves=("down_proj",), r=2, alpha=4.0, exclude_subtrees=()
    )
    ensure_arch_mod_params_trainable(peft_bl_src)
    with torch.no_grad():
        m_bl_src.model.language_model.layers[0].mlp.shared_expert.down_proj.base_layer.weight.add_(0.25)  # type: ignore[union-attr]

    collected_bl, _ = collect_arch_mod_parameters(peft_bl_src)
    assert any(k.endswith("shared_expert.down_proj.weight") for k in collected_bl)
    assert not any(".base_layer." in k or ".lora_A." in k or ".lora_B." in k for k in collected_bl)

    bl_ckpt = tmp_path / "base_layer_ckpt"
    save_arch_mod_state(peft_bl_src, None, bl_ckpt)

    # Reload PEFT -> PEFT
    m_bl_peft_dst = copy.deepcopy(base_orig)
    apply_arch_mods(
        m_bl_peft_dst,
        None,
        [ArchModSpec(name="native_shared_expert_width_expansion", params={"target_intermediate_size": 32})],
    )
    peft_bl_dst = _MockPeftModel(
        m_bl_peft_dst, target_leaves=("down_proj",), r=2, alpha=4.0, exclude_subtrees=()
    )
    load_arch_mod_state(peft_bl_dst, bl_ckpt)
    assert torch.equal(
        m_bl_src.model.language_model.layers[0].mlp.shared_expert.down_proj.base_layer.weight,  # type: ignore[union-attr]
        m_bl_peft_dst.model.language_model.layers[0].mlp.shared_expert.down_proj.base_layer.weight,  # type: ignore[union-attr]
    )

    # Reload PEFT -> PLAIN (no PEFT wrapper!)
    m_bl_plain_dst = copy.deepcopy(base_orig)
    apply_arch_mods(
        m_bl_plain_dst,
        None,
        [ArchModSpec(name="native_shared_expert_width_expansion", params={"target_intermediate_size": 32})],
    )
    load_arch_mod_state(m_bl_plain_dst, bl_ckpt)
    assert torch.equal(
        m_bl_src.model.language_model.layers[0].mlp.shared_expert.down_proj.base_layer.weight,  # type: ignore[union-attr]
        m_bl_plain_dst.model.language_model.layers[0].mlp.shared_expert.down_proj.weight,  # type: ignore[union-attr]
    )


def test_load_arch_mod_state_fail_closed_on_corruption_and_mismatches(tmp_path: Path) -> None:
    torch.manual_seed(1801)
    model = _TinyQwen3_5MoeVLM(vocab_size=48, hidden_size=16, num_layers=2, shared_dim=16)
    unexpanded = copy.deepcopy(model)
    apply_arch_mods(
        model,
        None,
        [ArchModSpec(name="native_shared_expert_width_expansion", params={"target_intermediate_size": 32})],
    )
    good_dir = tmp_path / "good"
    save_arch_mod_state(model, None, good_dir)

    # 1. Missing manifest
    d1 = tmp_path / "missing_manifest"
    d1.mkdir()
    with pytest.raises(RuntimeError, match="Missing arch_mod manifest"):
        load_arch_mod_state(model, d1)

    # 2. Missing .pt weights
    d2 = tmp_path / "missing_weights"
    d2.mkdir()
    (d2 / MANIFEST_FILENAME).write_text((good_dir / MANIFEST_FILENAME).read_text(encoding="utf-8"), encoding="utf-8")
    with pytest.raises(RuntimeError, match="Missing arch_mod weights"):
        load_arch_mod_state(model, d2)

    # 3. Missing metadata["arch_mod_state"]
    d3 = tmp_path / "missing_state_meta"
    d3.mkdir()
    raw_m = json.loads((good_dir / MANIFEST_FILENAME).read_text(encoding="utf-8"))
    raw_m["metadata"] = {}
    (d3 / MANIFEST_FILENAME).write_text(json.dumps(raw_m), encoding="utf-8")
    with pytest.raises(RuntimeError, match="arch_mod_state"):
        load_arch_mod_state(model, d3)

    # 4. Tampered tensor byte -> per-tensor SHA-256 mismatch + ZERO mutation on target!
    d4 = tmp_path / "tampered_tensor"
    d4.mkdir()
    (d4 / MANIFEST_FILENAME).write_text((good_dir / MANIFEST_FILENAME).read_text(encoding="utf-8"), encoding="utf-8")
    sd4 = torch.load(good_dir / WEIGHTS_FILENAME, map_location="cpu", weights_only=True)
    first_key = sorted(sd4.keys())[0]
    sd4[first_key] = sd4[first_key].clone()
    sd4[first_key].view(-1)[0] += 1.0
    torch.save(sd4, d4 / WEIGHTS_FILENAME)

    target_m = copy.deepcopy(model)
    snap_before = {k: v.detach().clone() for k, v in target_m.named_parameters()}
    with pytest.raises(RuntimeError, match="SHA-256 checksum mismatch"):
        load_arch_mod_state(target_m, d4)
    for k, p in target_m.named_parameters():
        assert torch.equal(p, snap_before[k]), f"Transactional violation: {k} mutated on failed load"

    # 5. Tampered aggregate weights_sha256 in manifest
    d5 = tmp_path / "tampered_agg"
    d5.mkdir()
    raw_m5 = json.loads((good_dir / MANIFEST_FILENAME).read_text(encoding="utf-8"))
    raw_m5["metadata"]["arch_mod_state"]["weights_sha256"] = "0" * 64
    (d5 / MANIFEST_FILENAME).write_text(json.dumps(raw_m5), encoding="utf-8")
    (d5 / WEIGHTS_FILENAME).write_bytes((good_dir / WEIGHTS_FILENAME).read_bytes())
    with pytest.raises(RuntimeError, match="Aggregate arch_mod weights_sha256 mismatch"):
        load_arch_mod_state(target_m, d5)

    # 6. Missing tensor key in .pt
    d6 = tmp_path / "missing_key"
    d6.mkdir()
    (d6 / MANIFEST_FILENAME).write_text((good_dir / MANIFEST_FILENAME).read_text(encoding="utf-8"), encoding="utf-8")
    sd6 = torch.load(good_dir / WEIGHTS_FILENAME, map_location="cpu", weights_only=True)
    del sd6[first_key]
    torch.save(sd6, d6 / WEIGHTS_FILENAME)
    with pytest.raises(RuntimeError, match="key mismatch"):
        load_arch_mod_state(target_m, d6)

    # 7. Unexpected extra tensor key in .pt
    d7 = tmp_path / "extra_key"
    d7.mkdir()
    (d7 / MANIFEST_FILENAME).write_text((good_dir / MANIFEST_FILENAME).read_text(encoding="utf-8"), encoding="utf-8")
    sd7 = torch.load(good_dir / WEIGHTS_FILENAME, map_location="cpu", weights_only=True)
    sd7["rogue.extra.weight"] = torch.zeros(2, 2)
    torch.save(sd7, d7 / WEIGHTS_FILENAME)
    with pytest.raises(RuntimeError, match="key mismatch"):
        load_arch_mod_state(target_m, d7)

    # 8. Shape mismatch (unexpanded target model)
    with pytest.raises(RuntimeError, match="shape mismatch"):
        load_arch_mod_state(unexpanded, good_dir)

    # 9. Dtype mismatch (bfloat16 target vs float32 checkpoint): strict_dtype=True fails, False succeeds!
    bf16_target = copy.deepcopy(model).to(torch.bfloat16)
    with pytest.raises(RuntimeError, match="dtype mismatch"):
        load_arch_mod_state(bf16_target, good_dir, strict_dtype=True)
    ok_info = load_arch_mod_state(bf16_target, good_dir, strict_dtype=False)
    assert ok_info["loaded_tensors"] > 0


@pytest.mark.parametrize("stack_kind", ["vlm_arch1_arch3", "qwen3_arch2_arch4", "legacy_adapter_expand"])
def test_disable_arch_mods_plus_disable_adapter_zero_kl_drift_and_exception_safety(
    stack_kind: str,
) -> None:
    x_old = torch.tensor([[1, 5, 11, 23]], dtype=torch.long)
    h_mtp = torch.randn(1, 4, 16)
    old_vocab = 48
    check_mtp = False

    if stack_kind == "vlm_arch1_arch3":
        torch.manual_seed(1901)
        base_model: nn.Module = _TinyQwen3_5MoeVLM(
            vocab_size=old_vocab, hidden_size=16, num_layers=2, shared_dim=16
        )
        specs = [
            ArchModSpec(
                name="native_shared_expert_width_expansion",
                params={"target_intermediate_size": 32, "expand_mtp": True, "train_new_slice_only": True},
            ),
            ArchModSpec(
                name="semantic_domain_vocab_extension",
                params={"train_embeddings": True, "train_new_tokens_only": True},
            ),
        ]
        tok: Any = _FakeSubwordTokenizer(old_vocab)
        check_mtp = True
    elif stack_kind == "qwen3_arch2_arch4":
        torch.manual_seed(1902)
        base_model = _TinyQwen3MoeLM(vocab_size=old_vocab, hidden_size=16, num_layers=2)
        specs = [
            ArchModSpec(
                name="native_qwen3_moe_shared_expert_injection",
                params={"shared_expert_intermediate_size": 24},
            ),
            ArchModSpec(
                name="dense_top_block_expansion",
                params={"num_new_layers": 1, "intermediate_size": 32},
            ),
        ]
        tok = None
    else:
        torch.manual_seed(1903)
        base_model = TinyMoECausalLM(vocab_size=old_vocab, hidden_size=16, num_layers=2)
        specs = [
            ArchModSpec(name="moe_shared_expert_adapter", params={"intermediate_size": 20}),
            ArchModSpec(name="identity_block_expansion", params={"num_new_layers": 1, "strategy": "top"}),
        ]
        tok = None

    base_model.eval()
    with torch.no_grad():
        step0_logits = base_model(x_old).logits.clone()
        step0_log_probs = F.log_softmax(step0_logits.float(), dim=-1)
        step0_mtp = base_model.forward_mtp(h_mtp).clone() if check_mtp else None  # type: ignore[operator]

    apply_arch_mods(base_model, tok, specs)
    peft = _MockPeftModel(base_model, target_leaves=("q_proj", "v_proj"), r=4, alpha=8.0)
    ensure_arch_mod_params_trainable(peft)

    # Train LoRA + arch-mods aggressively so active logits diverge markedly!
    opt = torch.optim.SGD([p for p in peft.parameters() if p.requires_grad], lr=0.2)
    for _ in range(5):
        opt.zero_grad(set_to_none=True)
        loss = peft(x_old).logits.pow(2).mean()
        if check_mtp:
            loss = loss + base_model.forward_mtp(h_mtp).pow(2).mean()  # type: ignore[operator]
        loss.backward()
        opt.step()

    peft.eval()
    with torch.no_grad():
        trained_logits = peft(x_old).logits.clone()
    assert float((trained_logits[..., :old_vocab] - step0_logits).abs().max().item()) > 0.01

    # Inside combined disable_adapter() + disable_arch_mods(): exact Step-0 ref_lp!
    with peft.disable_adapter(), disable_arch_mods(peft), torch.no_grad():
        ref_logits = peft(x_old).logits
        ref_log_probs = F.log_softmax(ref_logits.float(), dim=-1)[..., :old_vocab]
        assert torch.allclose(ref_logits[..., :old_vocab], step0_logits, atol=1e-5)
        assert torch.allclose(ref_log_probs, step0_log_probs, atol=1e-5)
        if check_mtp and step0_mtp is not None:
            assert torch.allclose(base_model.forward_mtp(h_mtp), step0_mtp, atol=1e-5)  # type: ignore[operator]

    # After normal exit: trained logits restored bit-for-bit!
    with torch.no_grad():
        assert torch.equal(peft(x_old).logits, trained_logits)

    # Exception safety: raising inside the context manager still restores bit-for-bit!
    with pytest.raises(RuntimeError, match="forced_boom"), peft.disable_adapter(), disable_arch_mods(peft):
        raise RuntimeError("forced_boom")
    with torch.no_grad():
        assert torch.equal(peft(x_old).logits, trained_logits)


def test_fair_cast_export_bf16_unbiased_determinism_error_feedback_and_nonfinite() -> None:
    # 1. Determinism & seed sensitivity
    t = torch.full((4096,), 1.0 + 2.0**-10, dtype=torch.float32)
    c1 = fair_cast_export_bf16(t, seed=42)
    c2 = fair_cast_export_bf16(t, seed=42)
    c3 = fair_cast_export_bf16(t, seed=43)
    assert c1.dtype == torch.bfloat16
    assert torch.equal(c1, c2)
    assert not torch.equal(c1, c3)

    # 2. Unbiasedness vs RTN bias on BOTH positive and negative sub-half-ULP tensors!
    for sign in (1.0, -1.0):
        val = sign * (1.0 + 2.0**-10)  # 1/8 of a BF16 ULP past +/-1.0
        big = torch.full((65536,), val, dtype=torch.float32)
        fc_mean = float(fair_cast_export_bf16(big, seed=1234).float().mean().item())
        rtn_mean = float(big.to(torch.bfloat16).float().mean().item())
        assert abs(fc_mean - val) < 1e-4, f"FairCast biased for sign={sign}: {fc_mean} vs {val}"
        assert abs(rtn_mean - val) > 9e-4

    # 3. Exact BF16 representable values preserved bit-exact across 10 seeds (incl. -0.0 sign bit!).
    bf16_max = float(torch.finfo(torch.bfloat16).max)
    min_sub = float(torch.tensor(1, dtype=torch.int16).view(torch.bfloat16).float().item())
    exact_vals = torch.tensor(
        [0.0, -0.0, 1.0, -1.0, 0.5, -0.5, bf16_max, -bf16_max, min_sub, -min_sub],
        dtype=torch.float32,
    )
    for seed in range(10):
        out = fair_cast_export_bf16(exact_vals, seed=seed)
        assert torch.equal(out.float(), exact_vals)
        assert math.copysign(1.0, float(out[1].item())) == -1.0

    # 4. > BF16_MAX safely clamped to +/- BF16_MAX (no overflow to inf!) + non-finite preserved.
    fp32_max = float(torch.finfo(torch.float32).max)
    special = torch.tensor(
        [fp32_max, -fp32_max, float("inf"), float("-inf"), float("nan")],
        dtype=torch.float32,
    )
    ef_special = torch.zeros_like(special)
    out_special = fair_cast_export_bf16(special, seed=7, error_feedback=ef_special)
    assert torch.isfinite(out_special[0]) and float(out_special[0].item()) == bf16_max
    assert torch.isfinite(out_special[1]) and float(out_special[1].item()) == -bf16_max
    assert math.isinf(float(out_special[2].item())) and float(out_special[2].item()) > 0
    assert math.isinf(float(out_special[3].item())) and float(out_special[3].item()) < 0
    assert math.isnan(float(out_special[4].item()))
    # Error feedback MUST stay completely finite (no inf - inf = NaN poisoning!).
    assert bool(torch.isfinite(ef_special).all().item())
    assert float(ef_special[2:].abs().max().item()) == 0.0

    # 5. Error-feedback prevents stalling on tiny sub-ULP increments!
    target_val = 1.0 + 1e-4
    x_tiny = torch.full((512,), target_val, dtype=torch.float32)
    ef = torch.zeros_like(x_tiny)
    acc = 0.0
    steps = 100
    for s in range(steps):
        out_step = fair_cast_export_bf16(x_tiny, seed=1000 + s, error_feedback=ef)
        acc += float(out_step.float().mean().item())
    assert abs((acc / steps) - target_val) < 1e-5

    # 6. Container modes: Mapping (order-independent!), Sequence, bf16_target, empty & 0-D scalar.
    a = torch.randn(8, 8)
    b = torch.randn(4, 4)
    out_map_1 = fair_cast_export_bf16({"b": b, "a": a}, seed=99)
    out_map_2 = fair_cast_export_bf16({"a": a, "b": b}, seed=99)
    assert torch.equal(out_map_1["a"], out_map_2["a"])
    assert torch.equal(out_map_1["b"], out_map_2["b"])

    tgt_map = {"a": torch.empty_like(a, dtype=torch.bfloat16), "b": torch.empty_like(b, dtype=torch.bfloat16)}
    ret_map = fair_cast_export_bf16({"a": a, "b": b}, bf16_target=tgt_map, seed=99)
    assert ret_map is tgt_map
    assert torch.equal(tgt_map["a"], out_map_1["a"])

    out_seq = fair_cast_export_bf16([a, b], seed=5)
    assert isinstance(out_seq, list) and len(out_seq) == 2 and all(z.dtype == torch.bfloat16 for z in out_seq)

    empty_out = fair_cast_export_bf16(torch.empty(0, dtype=torch.float32), seed=1)
    assert empty_out.shape == (0,) and empty_out.dtype == torch.bfloat16
    scalar_out = fair_cast_export_bf16(torch.tensor(1.25, dtype=torch.float32), seed=1)
    assert scalar_out.ndim == 0 and float(scalar_out.item()) == 1.25


def test_export_vllm_merged_checkpoint_qwen3_5_and_qwen3_moe(tmp_path: Path) -> None:
    x = torch.tensor([[1, 5, 11, 23]], dtype=torch.long)

    # (a) _TinyQwen3_5MoeVLM + ARCH-1+ (MTP) + ARCH-5 + _MockPeftModel
    torch.manual_seed(2001)
    vlm = _TinyQwen3_5MoeVLM(vocab_size=48, hidden_size=16, num_layers=2, shared_dim=16)
    tok_vlm = _FakeSubwordTokenizer(48)
    apply_arch_mods(
        vlm,
        tok_vlm,
        [
            ArchModSpec(name="native_shared_expert_width_expansion", params={"target_intermediate_size": 32, "expand_mtp": True}),
            ArchModSpec(name="aux_verifier_value_head", params={"hidden_dim": 24, "num_outputs": 3}),
        ],
    )
    peft_vlm = _MockPeftModel(vlm, target_leaves=("q_proj", "v_proj"), r=4, alpha=8.0)
    ensure_arch_mod_params_trainable(peft_vlm)
    opt_vlm = torch.optim.SGD([p for p in peft_vlm.parameters() if p.requires_grad], lr=0.1)
    for _ in range(2):
        opt_vlm.zero_grad(set_to_none=True)
        peft_vlm(x).logits.pow(2).mean().backward()
        opt_vlm.step()

    out_vlm = tmp_path / "export_vlm"
    info_vlm = export_vllm_merged_checkpoint(peft_vlm, tok_vlm, out_vlm, fair_cast=True, fair_cast_seed=7)
    assert info_vlm["vllm_native"] is True
    assert info_vlm["fair_cast_applied"] is True
    assert info_vlm["auto_map_path"] is None
    assert len(info_vlm["stripped_aux_keys"]) == 4
    assert hasattr(vlm, "aux_verifier_head")  # Non-destructive strip!
    assert (out_vlm / "tokenizer_config.json").is_file()

    sd_vlm = torch.load(out_vlm / "pytorch_model.bin", map_location="cpu", weights_only=True)
    assert not any("aux_verifier_head" in k or ".lora_A." in k or ".lora_B." in k for k in sd_vlm)
    assert all(t.dtype == torch.bfloat16 for t in sd_vlm.values() if t.is_floating_point())
    assert tuple(sd_vlm["mtp.layers.0.mlp.shared_expert.down_proj.weight"].shape) == (16, 32)
    cfg_vlm = json.loads((out_vlm / "config.json").read_text(encoding="utf-8"))
    assert cfg_vlm["architectures"] == ["Qwen3_5MoeForConditionalGeneration"]
    assert cfg_vlm["text_config"]["shared_expert_intermediate_size"] == 32

    # (b) _TinyQwen3MoeLM + ARCH-2 + ARCH-4 + ARCH-5 + _MockPeftModel
    torch.manual_seed(2002)
    qwen3 = _TinyQwen3MoeLM(vocab_size=48, hidden_size=16, num_layers=2)
    tok_q3 = _FakeSubwordTokenizer(48)
    apply_arch_mods(
        qwen3,
        tok_q3,
        [
            ArchModSpec(name="native_qwen3_moe_shared_expert_injection", params={"shared_expert_intermediate_size": 32}),
            ArchModSpec(name="dense_top_block_expansion", params={"num_new_layers": 2, "intermediate_size": 40}),
            ArchModSpec(name="aux_verifier_value_head", params={"hidden_dim": 24, "num_outputs": 3}),
        ],
    )
    peft_q3 = _MockPeftModel(qwen3, target_leaves=("q_proj", "v_proj"), r=4, alpha=8.0)
    ensure_arch_mod_params_trainable(peft_q3)
    opt_q3 = torch.optim.SGD([p for p in peft_q3.parameters() if p.requires_grad], lr=0.1)
    for _ in range(2):
        opt_q3.zero_grad(set_to_none=True)
        peft_q3(x).logits.pow(2).mean().backward()
        opt_q3.step()

    out_q3 = tmp_path / "export_qwen3"
    info_q3 = export_vllm_merged_checkpoint(
        peft_q3, tok_q3, out_q3, fair_cast=True, fair_cast_seed=11, emit_auto_map=True
    )
    assert info_q3["vllm_native"] is True
    assert info_q3["auto_map_path"] == str(out_q3 / "modeling_qwen3_moe_shared.py")
    assert len(info_q3["stripped_aux_keys"]) == 4
    ast.parse(Path(info_q3["auto_map_path"]).read_text(encoding="utf-8"))

    sd_q3 = torch.load(out_q3 / "pytorch_model.bin", map_location="cpu", weights_only=True)
    for i in (0, 1):
        assert f"model.layers.{i}.mlp.shared_expert.gate_proj.weight" in sd_q3
        assert f"model.layers.{i}.mlp.shared_expert.up_proj.weight" in sd_q3
        assert f"model.layers.{i}.mlp.shared_expert.down_proj.weight" in sd_q3
        assert f"model.layers.{i}.mlp.shared_expert_gate.weight" in sd_q3
    assert not any(
        ".base_module." in k or "aux_verifier_head" in k or ".lora_A." in k or ".lora_B." in k
        for k in sd_q3
    )
    cfg_q3 = json.loads((out_q3 / "config.json").read_text(encoding="utf-8"))
    assert cfg_q3["architectures"] == ["Qwen3MoeForCausalLM"]
    assert cfg_q3["shared_expert_intermediate_size"] == 32
    assert cfg_q3["mlp_only_layers"] == [2, 3]
    assert "auto_map" in cfg_q3


def test_arch_mods_package_has_zero_non_cloud_safe_imports() -> None:
    arch_mods_dir = Path(__file__).resolve().parents[1] / "src" / "obf_re_rl" / "cloud" / "arch_mods"
    py_files = sorted(arch_mods_dir.glob("*.py"))
    assert {p.name for p in py_files} == {"__init__.py", "base.py", "plugins.py", "state.py"}

    forbidden_roots = {
        "numpy",
        "httpx",
        "transformers",
        "peft",
        "safetensors",
    }
    forbidden_substrings = (
        "colab_backend",
        "openai_compat",
        "mock_backend",
        "remote_worker",
        "orchestrator",
        "verifier",
        "corpus",
    )

    for py_file in py_files:
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        # Verify zero top-level torch imports (must remain lazy for lightweight host imports).
        for top_node in tree.body:
            if isinstance(top_node, ast.Import):
                for alias in top_node.names:
                    assert alias.name.split(".")[0] != "torch", f"Top-level torch import in {py_file.name}"
            elif isinstance(top_node, ast.ImportFrom) and top_node.module:
                assert top_node.module.split(".")[0] != "torch", f"Top-level torch import in {py_file.name}"

        for node in ast.walk(tree):
            imported_names: list[str] = []
            if isinstance(node, ast.Import):
                imported_names.extend(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported_names.append(node.module)
            for mod_name in imported_names:
                root_pkg = mod_name.split(".")[0]
                assert root_pkg not in forbidden_roots, f"Forbidden import {mod_name!r} in {py_file.name}"
                for bad in forbidden_substrings:
                    assert bad not in mod_name, f"Forbidden internal import {mod_name!r} in {py_file.name}"


def test_compare_prob_distributions_close_edge_cases() -> None:
    # 0-D scalars -> invalid
    res_0d = compare_prob_distributions_close(torch.tensor(1.0), torch.tensor(1.0))
    assert res_0d["prob_distribution_identity_verified"] is False
    assert math.isinf(res_0d["max_prob_diff"])

    # Prefix shape mismatch -> invalid
    res_shape = compare_prob_distributions_close(torch.zeros(1, 2, 8), torch.zeros(1, 3, 8))
    assert res_shape["prob_distribution_identity_verified"] is False

    # NaN logits -> non-finite -> False
    nan_t = torch.tensor([[0.0, float("nan"), 1.0]])
    res_nan = compare_prob_distributions_close(torch.zeros(1, 3), nan_t)
    assert res_nan["prob_distribution_identity_verified"] is False

    # Empty batch -> vacuously True with 0.0 diffs
    res_empty = compare_prob_distributions_close(torch.zeros(0, 8), torch.zeros(0, 12), vocab_slice=8)
    assert res_empty["prob_distribution_identity_verified"] is True
    assert res_empty["max_prob_diff"] == 0.0
    assert res_empty["new_token_prob_mass"] == 0.0


def test_arch1_biased_linears_and_train_shared_expert_gate_under_peft() -> None:
    torch.manual_seed(2101)
    model = _TinyQwen3_5MoeVLM(vocab_size=48, hidden_size=16, num_layers=1, shared_dim=8)
    # Give shared_expert projections explicit biases to verify bias expansion & grad masks!
    lang: Any = model.model.language_model
    se = lang.layers[0].mlp.shared_expert
    se.gate_proj = nn.Linear(16, 8, bias=True)
    se.up_proj = nn.Linear(16, 8, bias=True)
    se.down_proj = nn.Linear(8, 16, bias=True)

    x = torch.tensor([[1, 3, 7]], dtype=torch.long)
    reps = apply_arch_mods(
        model,
        None,
        [
            ArchModSpec(
                name="native_shared_expert_width_expansion",
                params={
                    "target_intermediate_size": 16,
                    "train_new_slice_only": True,
                    "train_shared_expert_gate": True,
                },
            )
        ],
        sample_inputs={"input_ids": x},
        verify_identity=True,
    )
    assert reps[0].applied and reps[0].identity_verified
    assert se.gate_proj.bias is not None and se.gate_proj.bias.shape == (16,)
    assert se.up_proj.bias is not None and se.up_proj.bias.shape == (16,)
    assert se.down_proj.bias is not None and se.down_proj.bias.requires_grad is False

    peft = _MockPeftModel(model, target_leaves=("q_proj",), r=2, alpha=4.0)
    ensure_arch_mod_params_trainable(peft)
    # down_proj.bias stays frozen under train_new_slice_only=True, while shared_expert_gate is re-enabled!
    assert se.down_proj.bias.requires_grad is False
    assert se.gate_proj.bias.requires_grad is True
    assert lang.layers[0].mlp.shared_expert_gate.weight.requires_grad is True


def test_state_slice_view_sha256_isolation_and_load_reties_untied_weights(tmp_path: Path) -> None:
    from obf_re_rl.cloud.arch_mods.state import _tensor_sha256

    # Contiguous slice view MUST hash only its own slice, NEVER parent storage!
    parent = torch.arange(100, dtype=torch.float32).reshape(10, 10)
    slice_view = parent[2:5]
    assert slice_view.is_contiguous() and slice_view.storage_offset() == 20
    assert _tensor_sha256(slice_view) == _tensor_sha256(slice_view.clone())
    assert _tensor_sha256(slice_view) != _tensor_sha256(parent)

    # Save tied ARCH-3 model, then reload into a target whose weights were accidentally untied:
    # load_arch_mod_state MUST re-establish exact weight tying (data_ptr() equality)!
    torch.manual_seed(2201)
    src = TinyCausalLM(vocab_size=48, hidden_size=16, num_layers=1, tied_weights=True)
    tok_src = _FakeSubwordTokenizer(48)
    spec = [ArchModSpec(name="semantic_domain_vocab_extension", params={"train_new_tokens_only": True})]
    apply_arch_mods(src, tok_src, spec)
    with torch.no_grad():
        src.model.embed_tokens.weight[48:].add_(0.5)
    save_arch_mod_state(src, tok_src, tmp_path / "tied_ckpt")

    dst = TinyCausalLM(vocab_size=48, hidden_size=16, num_layers=1, tied_weights=False)
    tok_dst = _FakeSubwordTokenizer(48)
    apply_arch_mods(dst, tok_dst, spec)
    assert dst.lm_head.weight.data_ptr() != dst.model.embed_tokens.weight.data_ptr()
    load_arch_mod_state(dst, tmp_path / "tied_ckpt")
    assert dst.lm_head.weight.data_ptr() == dst.model.embed_tokens.weight.data_ptr()
    assert torch.equal(dst.model.embed_tokens.weight, src.model.embed_tokens.weight)


# ---------------------------------------------------------------------------
# M3a Iteration 2 Regression Tests (C1-F1..3, C2-F1..8, R1/R2 Obs, O-1, Unchallenged)
# ---------------------------------------------------------------------------


def test_fair_cast_export_bf16_transactional_and_type_validation() -> None:
    """C1-F1: Pre-validate all containers/elements/shapes before any mutation; never leak AttributeError."""
    # 1. Mapping bf16_target shape mismatch on later key "b" leaves "a" & error_feedback untouched.
    fp32_map = {
        "a": torch.full((4,), 1.0001, dtype=torch.float32),
        "b": torch.full((4,), 1.0001, dtype=torch.float32),
    }
    tgt_a = torch.full((4,), -99.0, dtype=torch.bfloat16)
    tgt_b_bad = torch.zeros((5,), dtype=torch.bfloat16)
    ef_a = torch.full((4,), 0.25, dtype=torch.float32)
    ef_b = torch.full((4,), -0.5, dtype=torch.float32)
    tgt_a_snap, ef_a_snap, ef_b_snap = tgt_a.clone(), ef_a.clone(), ef_b.clone()

    with pytest.raises(ValueError, match="shape"):
        fair_cast_export_bf16(
            fp32_map,
            bf16_target={"a": tgt_a, "b": tgt_b_bad},
            seed=1,
            error_feedback={"a": ef_a, "b": ef_b},
        )
    assert torch.equal(tgt_a, tgt_a_snap)
    assert torch.equal(ef_a, ef_a_snap)
    assert torch.equal(ef_b, ef_b_snap)

    # 2. Mapping error_feedback shape mismatch on later key "b" leaves "a" untouched.
    tgt_b_ok = torch.full((4,), -77.0, dtype=torch.bfloat16)
    ef_b_bad = torch.zeros((5,), dtype=torch.float32)
    with pytest.raises(ValueError, match="shape"):
        fair_cast_export_bf16(
            fp32_map,
            bf16_target={"a": tgt_a, "b": tgt_b_ok},
            seed=1,
            error_feedback={"a": ef_a, "b": ef_b_bad},
        )
    assert torch.equal(tgt_a, tgt_a_snap)
    assert torch.equal(ef_a, ef_a_snap)

    # 3. Sequence bf16_target shape mismatch on index 1 leaves index 0 & error_feedback untouched.
    fp32_seq = [
        torch.full((4,), 1.0001, dtype=torch.float32),
        torch.full((4,), 1.0001, dtype=torch.float32),
    ]
    stgt_0 = torch.full((4,), -99.0, dtype=torch.bfloat16)
    stgt_1_bad = torch.zeros((5,), dtype=torch.bfloat16)
    sef_0 = torch.full((4,), 0.25, dtype=torch.float32)
    sef_1 = torch.full((4,), -0.5, dtype=torch.float32)
    stgt_0_snap, sef_0_snap, sef_1_snap = stgt_0.clone(), sef_0.clone(), sef_1.clone()

    with pytest.raises(ValueError, match="shape"):
        fair_cast_export_bf16(
            fp32_seq,
            bf16_target=[stgt_0, stgt_1_bad],
            seed=1,
            error_feedback=[sef_0, sef_1],
        )
    assert torch.equal(stgt_0, stgt_0_snap)
    assert torch.equal(sef_0, sef_0_snap)
    assert torch.equal(sef_1, sef_1_snap)

    # 4. Sequence error_feedback shape mismatch on index 1 leaves index 0 untouched.
    stgt_1_ok = torch.full((4,), -77.0, dtype=torch.bfloat16)
    sef_1_bad = torch.zeros((5,), dtype=torch.float32)
    with pytest.raises(ValueError, match="shape"):
        fair_cast_export_bf16(
            fp32_seq,
            bf16_target=[stgt_0, stgt_1_ok],
            seed=1,
            error_feedback=[sef_0, sef_1_bad],
        )
    assert torch.equal(stgt_0, stgt_0_snap)
    assert torch.equal(sef_0, sef_0_snap)

    # 5. Malformed container/element types must raise TypeError (never AttributeError).
    bad_calls: list[tuple[Any, Any, Any]] = [
        ([torch.ones(4), torch.ones(4)], "ab", None),
        ([torch.ones(4), torch.ones(4)], b"ab", None),
        ([torch.ones(4), torch.ones(4)], bytearray(b"ab"), None),
        ([torch.ones(4), torch.ones(4)], None, "ab"),
        ([torch.ones(4), torch.ones(4)], None, b"ab"),
        ([torch.ones(4), torch.ones(4)], None, bytearray(b"ab")),
        ({"a": torch.ones(4)}, {"a": 123}, None),
        ({"a": torch.ones(4)}, {"a": None}, None),
        ({"a": torch.ones(4)}, None, {"a": None}),
        ([torch.ones(4)], [123], None),
        ([torch.ones(4)], [None], None),
        ([torch.ones(4)], None, [None]),
        (torch.ones(4), None, "bad"),
        ({"a": 123}, None, None),
        ([123], None, None),
        (bytearray(b"ab"), None, None),
    ]
    for src_in, tgt_in, ef_in in bad_calls:
        with pytest.raises(TypeError):
            fair_cast_export_bf16(src_in, bf16_target=tgt_in, error_feedback=ef_in)


def test_load_arch_mod_state_rejects_corrupt_metadata_tied_pairs_and_path_traversal(
    tmp_path: Path,
) -> None:
    """C1-F2 + Unchallenged #1: Strict RuntimeError schema checks & path-traversal rejection."""
    torch.manual_seed(2300)
    model = _TinyQwen3_5MoeVLM(vocab_size=32, hidden_size=8, num_layers=1, shared_dim=8)
    apply_arch_mods(
        model,
        None,
        [
            ArchModSpec(
                name="native_shared_expert_width_expansion",
                params={"target_intermediate_size": 16, "expand_mtp": True},
            )
        ],
    )
    good_dir = tmp_path / "good"
    save_arch_mod_state(model, None, good_dir)

    # Anti-cheat setup: place a real valid copy of weights outside sub_dir so traversal WOULD succeed
    # if path-traversal validation were missing!
    evil_pt = tmp_path / "evil.pt"
    evil_pt.write_bytes((good_dir / WEIGHTS_FILENAME).read_bytes())

    good_manifest_raw = json.loads((good_dir / MANIFEST_FILENAME).read_text(encoding="utf-8"))
    tensor_keys = sorted(good_manifest_raw["metadata"]["arch_mod_state"]["tensors"].keys())
    k0 = tensor_keys[0]
    k_diff_shape = next(
        k
        for k in tensor_keys[1:]
        if good_manifest_raw["metadata"]["arch_mod_state"]["tensors"][k]["shape"]
        != good_manifest_raw["metadata"]["arch_mod_state"]["tensors"][k0]["shape"]
    )

    target_m = copy.deepcopy(model)
    snap_before = {name: p.detach().clone() for name, p in target_m.named_parameters()}

    def _write_mutated_case(name: str, mutator: Any) -> Path:
        case_dir = tmp_path / name
        case_dir.mkdir(parents=True, exist_ok=True)
        (case_dir / WEIGHTS_FILENAME).write_bytes((good_dir / WEIGHTS_FILENAME).read_bytes())
        mutated = copy.deepcopy(good_manifest_raw)
        mutator(mutated)
        (case_dir / MANIFEST_FILENAME).write_text(json.dumps(mutated), encoding="utf-8")
        return case_dir

    # 1-4. Corrupt tensor metadata records (must ALWAYS raise RuntimeError, never KeyError/ValueError/TypeError).
    corrupt_tensor_mutators: list[tuple[str, Any]] = [
        ("empty_rec", lambda d: d["metadata"]["arch_mod_state"]["tensors"].__setitem__(k0, {})),
        ("missing_sha", lambda d: d["metadata"]["arch_mod_state"]["tensors"][k0].pop("sha256")),
        ("missing_dtype", lambda d: d["metadata"]["arch_mod_state"]["tensors"][k0].pop("dtype")),
        ("missing_shape", lambda d: d["metadata"]["arch_mod_state"]["tensors"][k0].pop("shape")),
        (
            "shape_str",
            lambda d: d["metadata"]["arch_mod_state"]["tensors"][k0].__setitem__("shape", "bad"),
        ),
        (
            "shape_str_elem",
            lambda d: d["metadata"]["arch_mod_state"]["tensors"][k0].__setitem__("shape", ["x"]),
        ),
        (
            "shape_bool_elem",
            lambda d: d["metadata"]["arch_mod_state"]["tensors"][k0].__setitem__("shape", [True]),
        ),
        (
            "shape_neg_elem",
            lambda d: d["metadata"]["arch_mod_state"]["tensors"][k0].__setitem__("shape", [-1, 8]),
        ),
        (
            "empty_dtype",
            lambda d: d["metadata"]["arch_mod_state"]["tensors"][k0].__setitem__("dtype", ""),
        ),
        (
            "empty_sha",
            lambda d: d["metadata"]["arch_mod_state"]["tensors"][k0].__setitem__("sha256", ""),
        ),
    ]
    for case_name, fn in corrupt_tensor_mutators:
        cdir = _write_mutated_case(case_name, fn)
        with pytest.raises(RuntimeError):
            load_arch_mod_state(target_m, cdir)

    # 5. Corrupt tied_pairs (must NEVER be silently ignored!).
    bad_tied_cases: list[tuple[str, Any]] = [
        ("tied_int", 123),
        ("tied_str", "bad"),
        ("tied_none", None),
        ("tied_dict", {"a": "b"}),
        ("tied_str_pair", ["ab"]),
        ("tied_int_pair", [[1, 2]]),
        ("tied_incompat_shape", [[k0, k_diff_shape]]),
    ]
    for case_name, bad_val in bad_tied_cases:
        cdir = _write_mutated_case(
            case_name,
            lambda d, v=bad_val: d["metadata"]["arch_mod_state"].__setitem__("tied_pairs", v),
        )
        with pytest.raises(RuntimeError):
            load_arch_mod_state(target_m, cdir)

    # 6. Path-traversal weights_file (including valid external file targets!).
    bad_weights_files = [
        ("trav_rel", "../evil.pt"),
        ("trav_abs_valid", str(evil_pt.resolve())),
        ("trav_abs_etc", "/etc/passwd"),
        ("trav_subdir", "sub/arch_mods_weights.pt"),
        ("trav_dot", "."),
        ("trav_dotdot", ".."),
        ("trav_backslash", "..\\evil.pt"),
        ("trav_null", "arch_mods_weights.pt\x00.bak"),
    ]
    for case_name, bad_wf in bad_weights_files:
        cdir = _write_mutated_case(
            case_name,
            lambda d, wf=bad_wf: d["metadata"]["arch_mod_state"].__setitem__("weights_file", wf),
        )
        with pytest.raises(RuntimeError, match="Invalid arch_mod weights_file"):
            load_arch_mod_state(target_m, cdir)

    # Confirm zero live parameter mutation across every rejected call.
    for name, param in target_m.named_parameters():
        assert torch.equal(param.detach(), snap_before[name])


def test_emit_qwen3_moe_shared_auto_map_stub_none_shared_expert_and_nonzero_parity(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """C1-F3 + Reviewer 2 §4.4: Inject even when base sets shared_expert=None & verify non-zero parity."""
    registered_auto: list[tuple[str, str]] = []

    class _StubQwen3MoeConfig:
        def __init__(self, **kwargs: Any) -> None:
            self.hidden_size = int(kwargs.get("hidden_size", 16))
            self.num_hidden_layers = int(kwargs.get("num_hidden_layers", 3))
            self.mlp_only_layers = list(kwargs.get("mlp_only_layers", []))

        @classmethod
        def register_for_auto_class(cls, auto_class: str = "AutoConfig") -> None:
            registered_auto.append((cls.__name__, auto_class))

    class _StubMoEWithNoneShared(_TinySparseMoE):
        def __init__(self, hidden_size: int, expert_dim: int) -> None:
            super().__init__(hidden_size, expert_dim)
            # Exact C1-F3 trigger: attribute exists on instance with value None!
            self.shared_expert = None

    class _StubLayer(nn.Module):
        def __init__(self, mlp: nn.Module) -> None:
            super().__init__()
            self.mlp = mlp

    class _StubQwen3MoeForCausalLM(nn.Module):
        def __init__(self, config: Any) -> None:
            super().__init__()
            self.config = config
            mlp_only = {int(i) for i in (getattr(config, "mlp_only_layers", None) or ())}
            layers: list[nn.Module] = []
            for idx in range(int(config.num_hidden_layers)):
                if idx in mlp_only:
                    layers.append(_StubLayer(_TinySwiGLUMLP(config.hidden_size, 32)))
                else:
                    layers.append(_StubLayer(_StubMoEWithNoneShared(config.hidden_size, 24)))
            self.model = SimpleNamespace(layers=nn.ModuleList(layers))

        @classmethod
        def register_for_auto_class(cls, auto_class: str = "AutoModelForCausalLM") -> None:
            registered_auto.append((cls.__name__, auto_class))

    fake_tf = ModuleType("transformers")
    fake_tf.Qwen3MoeConfig = _StubQwen3MoeConfig  # type: ignore[attr-defined]
    fake_tf.Qwen3MoeForCausalLM = _StubQwen3MoeForCausalLM  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "transformers", fake_tf)

    mod_path = emit_qwen3_moe_shared_auto_map(
        tmp_path,
        config_dict={
            "architectures": ["Qwen3MoeForCausalLM"],
            "model_type": "qwen3_moe",
            "hidden_size": 16,
            "shared_expert_intermediate_size": 24,
            "mlp_only_layers": [2],
        },
    )
    spec = importlib.util.spec_from_file_location("test_emitted_qwen3_moe_shared_stub_none", mod_path)
    assert spec is not None and spec.loader is not None
    loaded_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loaded_mod)

    assert loaded_mod._HAS_TRANSFORMERS is True
    assert ("Qwen3MoeSharedConfig", "AutoConfig") in registered_auto
    assert ("Qwen3MoeSharedForCausalLM", "AutoModelForCausalLM") in registered_auto

    cfg = loaded_mod.Qwen3MoeSharedConfig(
        shared_expert_intermediate_size=24,
        hidden_size=16,
        num_hidden_layers=3,
        mlp_only_layers=[2],
    )
    stub_model = loaded_mod.Qwen3MoeSharedForCausalLM(cfg)
    layers: Any = stub_model.model.layers

    # Layers 0 & 1 (which started with self.shared_expert = None) MUST now have real shared experts!
    for idx in (0, 1):
        mlp = layers[idx].mlp
        assert isinstance(mlp.shared_expert, loaded_mod.Qwen3MoeSharedExpertMLP)
        assert isinstance(mlp.shared_expert_gate, nn.Linear)
        assert mlp.shared_expert.gate_proj.out_features == 24
        assert float(mlp.shared_expert.down_proj.weight.abs().max().item()) == 0.0
        assert float(mlp.shared_expert_gate.weight.abs().max().item()) == 0.0
    # Dense layer 2 (in mlp_only_layers) remains untouched.
    assert getattr(layers[2].mlp, "shared_expert", None) is None

    # Non-zero down_proj & shared_expert_gate forward parity (positional AND kwargs!).
    torch.manual_seed(2301)
    mlp0 = layers[0].mlp
    with torch.no_grad():
        mlp0.shared_expert.down_proj.weight.normal_(std=0.25)
        mlp0.shared_expert_gate.weight.normal_(std=0.25)
    probe = torch.randn(2, 4, 16)
    with torch.no_grad():
        mlp0._obf_re_rl_arch_mod_disabled = True
        base_out, base_router = mlp0(probe)
        mlp0._obf_re_rl_arch_mod_disabled = False
        active_out, active_router = mlp0(probe)
        expected = base_out + torch.sigmoid(mlp0.shared_expert_gate(probe)) * mlp0.shared_expert(probe)
        kw_out, kw_router = mlp0(x=probe)

    assert float((active_out - base_out).abs().max().item()) > 1e-3
    assert torch.allclose(active_out, expected, atol=1e-6)
    assert torch.equal(active_router, base_router)
    assert torch.allclose(kw_out, expected, atol=1e-6)
    assert torch.equal(kw_router, base_router)


def test_arch1_and_arch2_subset_layer_indices_preserve_shared_expert_config() -> None:
    """C2-F1: Subset layer_indices must not overwrite shared_expert_intermediate_size until uniform."""
    x = torch.tensor([[1, 4, 9, 15]], dtype=torch.long)

    # 1. ARCH-1+ with layer_indices=[0] (both expand_mtp=False and True).
    for expand_mtp in (False, True):
        torch.manual_seed(2310 + int(expand_mtp))
        vlm = _TinyQwen3_5MoeVLM(vocab_size=48, hidden_size=16, num_layers=2, shared_dim=12)
        reps = apply_arch_mods(
            vlm,
            None,
            [
                ArchModSpec(
                    name="native_shared_expert_width_expansion",
                    params={
                        "target_intermediate_size": 24,
                        "layer_indices": [0],
                        "expand_mtp": expand_mtp,
                    },
                )
            ],
            sample_inputs={"input_ids": x},
            verify_identity=True,
        )
        rep = reps[0]
        assert rep.applied is True and rep.identity_verified is True
        lang: Any = vlm.model.language_model
        assert lang.layers[0].mlp.shared_expert.gate_proj.out_features == 24
        assert lang.layers[1].mlp.shared_expert.gate_proj.out_features == 12
        assert vlm.config.text_config.shared_expert_intermediate_size == 12
        assert rep.details["config_updated"] is False

        # Widening the remaining layer (and MTP if not yet widened) achieves uniformity -> config updates!
        reps2 = apply_arch_mods(
            vlm,
            None,
            [
                ArchModSpec(
                    name="native_shared_expert_width_expansion",
                    params={
                        "target_intermediate_size": 24,
                        "layer_indices": [1],
                        "expand_mtp": not expand_mtp,
                    },
                )
            ],
            sample_inputs={"input_ids": x},
            verify_identity=True,
        )
        assert reps2[0].applied is True and reps2[0].identity_verified is True
        assert vlm.config.text_config.shared_expert_intermediate_size == 24
        assert reps2[0].details["config_updated"] is True

    # 2. ARCH-2 with layer_indices=[0] on 2-layer MoE.
    torch.manual_seed(2312)
    qwen3 = _TinyQwen3MoeLM(vocab_size=48, hidden_size=16, num_layers=2)
    assert qwen3.config.shared_expert_intermediate_size == 0
    reps_a2 = apply_arch_mods(
        qwen3,
        None,
        [
            ArchModSpec(
                name="native_qwen3_moe_shared_expert_injection",
                params={"shared_expert_intermediate_size": 24, "layer_indices": [0]},
            )
        ],
        sample_inputs={"input_ids": x},
        verify_identity=True,
    )
    rep_a2 = reps_a2[0]
    assert rep_a2.applied is True and rep_a2.identity_verified is True
    assert getattr(qwen3.model.layers[0].mlp, "shared_expert", None) is not None  # type: ignore[index]
    assert getattr(qwen3.model.layers[1].mlp, "shared_expert", None) is None  # type: ignore[index]
    assert qwen3.config.shared_expert_intermediate_size == 0
    assert rep_a2.details["config_updated"] is False

    # Injecting layer 1 with the same width completes uniformity -> config updates!
    reps_a2_rest = apply_arch_mods(
        qwen3,
        None,
        [
            ArchModSpec(
                name="native_qwen3_moe_shared_expert_injection",
                params={"shared_expert_intermediate_size": 24, "layer_indices": [1]},
            )
        ],
        sample_inputs={"input_ids": x},
        verify_identity=True,
    )
    assert reps_a2_rest[0].applied is True and reps_a2_rest[0].identity_verified is True
    assert qwen3.config.shared_expert_intermediate_size == 24
    assert reps_a2_rest[0].details["config_updated"] is True

    # 3. Positive control: layer 1 is dense (mlp_only_layers=[1]), so layer_indices=[0] covers all MoE layers.
    torch.manual_seed(2313)
    qwen3_mixed = _TinyQwen3MoeLM(vocab_size=48, hidden_size=16, num_layers=2)
    qwen3_mixed.model.layers[1].mlp = _TinySwiGLUMLP(16, 32)  # type: ignore[index]
    qwen3_mixed.config.mlp_only_layers = [1]
    reps_pos = apply_arch_mods(
        qwen3_mixed,
        None,
        [
            ArchModSpec(
                name="native_qwen3_moe_shared_expert_injection",
                params={"shared_expert_intermediate_size": 24, "layer_indices": [0]},
            )
        ],
        sample_inputs={"input_ids": x},
        verify_identity=True,
    )
    assert reps_pos[0].applied is True and reps_pos[0].identity_verified is True
    assert qwen3_mixed.config.shared_expert_intermediate_size == 24
    assert reps_pos[0].details["config_updated"] is True


def test_arch4_vlm_mlp_only_layers_isolation_and_interleaved_dense_clone_tracking() -> None:
    """C2-F2: Preserve VLM text_config.mlp_only_layers without polluting root.config & track dense clones."""
    x = torch.tensor([[1, 5, 11, 20]], dtype=torch.long)

    # 1. VLM with text_config.mlp_only_layers=[0] absent on root.config.
    torch.manual_seed(2320)
    vlm = _TinyQwen3_5MoeVLM(vocab_size=48, hidden_size=16, num_layers=2, shared_dim=16)
    lang: Any = vlm.model.language_model
    lang.layers[0].mlp = _TinySwiGLUMLP(16, 24)
    vlm.config.text_config.mlp_only_layers = [0]
    assert not hasattr(vlm.config, "mlp_only_layers")
    assert not hasattr(vlm.config, "intermediate_size")

    reps = apply_arch_mods(
        vlm,
        None,
        [
            ArchModSpec(
                name="dense_top_block_expansion",
                params={"num_new_layers": 2, "intermediate_size": 36},
            )
        ],
        sample_inputs={"input_ids": x},
        verify_identity=True,
    )
    rep = reps[0]
    assert rep.applied is True and rep.identity_verified is True
    assert vlm.config.text_config.mlp_only_layers == [0, 2, 3]
    assert rep.details["mlp_only_layers"] == [0, 2, 3]
    assert vlm.config.text_config.intermediate_size == 36
    assert not hasattr(vlm.config, "mlp_only_layers")
    assert not hasattr(vlm.config, "intermediate_size")

    # 2. identity_block_expansion(dense_mlp_only=False, strategy="interleaved") cloning a dense layer.
    torch.manual_seed(2321)
    qwen3 = _TinyQwen3MoeLM(vocab_size=48, hidden_size=16, num_layers=2)
    qwen3.model.layers[0].mlp = _TinySwiGLUMLP(16, 32)  # type: ignore[index]
    qwen3.config.mlp_only_layers = [0]
    reps2 = apply_arch_mods(
        qwen3,
        None,
        [
            ArchModSpec(
                name="identity_block_expansion",
                params={
                    "num_new_layers": 2,
                    "strategy": "interleaved",
                    "dense_mlp_only": False,
                },
            )
        ],
        sample_inputs={"input_ids": x},
        verify_identity=True,
    )
    rep2 = reps2[0]
    assert rep2.applied is True and rep2.identity_verified is True
    assert len(qwen3.model.layers) == 4  # type: ignore[arg-type]
    assert rep2.details["inserted_positions"] == [1, 3]
    assert qwen3.config.mlp_only_layers == [0, 1]
    assert rep2.details["mlp_only_layers"] == [0, 1]
    actual_dense = [
        i for i, blk in enumerate(qwen3.model.layers) if not hasattr(blk.mlp, "experts")  # type: ignore[arg-type]
    ]
    assert actual_dense == [0, 1]


class _TinyHFPosEmbMoEDecoderLayer(nn.Module):
    """HF transformers >= 4.49 style decoder layer requiring ``position_embeddings``."""

    def __init__(self, hidden_size: int, expert_dim: int, layer_idx: int) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.input_layernorm = nn.LayerNorm(hidden_size)
        self.self_attn = _TinySelfAttention(hidden_size, layer_idx=layer_idx)
        self.post_attention_layernorm = nn.LayerNorm(hidden_size)
        self.mlp: nn.Module = _TinySparseMoE(hidden_size, expert_dim, num_experts=4)

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
    ) -> torch.Tensor:
        cos, sin = position_embeddings
        h = hidden_states + self.self_attn(self.input_layernorm(hidden_states)) + 0.0 * (cos + sin)
        mlp_in = self.post_attention_layernorm(h)
        if isinstance(self.mlp, _TinySparseMoE):
            y, _router_logits = self.mlp(mlp_in)
        else:
            y = self.mlp(mlp_in)
        return h + y


class _TinyHFPosEmbMoELM(nn.Module):
    def __init__(self, vocab_size: int = 48, hidden_size: int = 16, num_layers: int = 2) -> None:
        super().__init__()
        self.config = SimpleNamespace(
            model_type="qwen3_moe",
            vocab_size=vocab_size,
            hidden_size=hidden_size,
            intermediate_size=32,
            num_hidden_layers=num_layers,
            mlp_only_layers=[],
        )
        self.model = nn.Module()
        self.model.embed_tokens = nn.Embedding(vocab_size, hidden_size)
        self.model.layers = nn.ModuleList(
            [_TinyHFPosEmbMoEDecoderLayer(hidden_size, 24, i) for i in range(num_layers)]
        )
        self.model.norm = nn.LayerNorm(hidden_size)
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)

    def forward(self, input_ids: torch.Tensor) -> SimpleNamespace:
        h = self.model.embed_tokens(input_ids)  # type: ignore[operator]
        pos_emb = (torch.ones_like(h), torch.zeros_like(h))
        for layer in self.model.layers:  # type: ignore[union-attr]
            h = layer(h, pos_emb)
        return SimpleNamespace(logits=self.lm_head(self.model.norm(h)))  # type: ignore[operator]


def test_arch4_hf_position_embeddings_decoder_layer_does_not_force_return_tuple() -> None:
    """C2-F3: Missing position_embeddings in probe must NOT falsely flip return_tuple=True."""
    torch.manual_seed(2330)
    model = _TinyHFPosEmbMoELM(vocab_size=48, hidden_size=16, num_layers=2)
    x = torch.tensor([[1, 7, 13, 29]], dtype=torch.long)

    model.eval()
    with torch.no_grad():
        logits_before = model(x).logits.clone()

    reps = apply_arch_mods(
        model,
        None,
        [
            ArchModSpec(
                name="dense_top_block_expansion",
                params={"num_new_layers": 1, "intermediate_size": 32},
            )
        ],
        sample_inputs={"input_ids": x},
        verify_identity=True,
    )
    rep = reps[0]
    assert rep.applied is True and rep.identity_verified is True
    assert len(model.model.layers) == 3  # type: ignore[arg-type]
    assert model.config.mlp_only_layers == [2]
    new_blk: Any = model.model.layers[2]  # type: ignore[index]
    assert new_blk.mlp.return_tuple is False

    # Full forward preserves Step-0 identity and full backward produces non-zero gradients!
    model.eval()
    with torch.no_grad():
        assert torch.allclose(model(x).logits, logits_before, atol=1e-5)

    model.train()
    model.zero_grad(set_to_none=True)
    model(x).logits.pow(2).mean().backward()
    assert new_blk.mlp.down_proj.weight.grad is not None
    assert torch.isfinite(new_blk.mlp.down_proj.weight.grad).all()
    assert float(new_blk.mlp.down_proj.weight.grad.abs().sum().item()) > 0.0
    assert new_blk.self_attn.o_proj.weight.grad is not None
    assert torch.isfinite(new_blk.self_attn.o_proj.weight.grad).all()
    assert float(new_blk.self_attn.o_proj.weight.grad.abs().sum().item()) > 0.0

    # Confirm tuple-unpacking MoE decoder layers still auto-detect return_tuple=True.
    moe_tuple_m = TinyMoECausalLM(vocab_size=48, hidden_size=24, num_layers=2)
    reps_t = apply_arch_mods(
        moe_tuple_m,
        None,
        [ArchModSpec(name="dense_top_block_expansion", params={"num_new_layers": 1})],
        sample_inputs={"input_ids": x},
        verify_identity=True,
    )
    assert reps_t[0].applied is True and reps_t[0].identity_verified is True
    assert moe_tuple_m.model.layers[2].block_sparse_moe.return_tuple is True  # type: ignore[index]


@pytest.mark.parametrize("bad_bias", [float("inf"), float("-inf"), float("nan")])
@pytest.mark.parametrize("lm_head_bias", [False, True])
def test_arch3_rejects_nonfinite_new_token_logit_bias(
    bad_bias: float,
    lm_head_bias: bool,
) -> None:
    """C2-F4 + R1-Obs2: Reject NaN/+-inf new_token_logit_bias and report tied lm_head_init honestly."""
    for plugin_name in ("special_tokens_resize", "semantic_domain_vocab_extension"):
        model = TinyCausalLM(vocab_size=48, hidden_size=16, num_layers=1, lm_head_bias=lm_head_bias)
        tok = _FakeSubwordTokenizer(48)
        with pytest.raises(ValueError, match="new_token_logit_bias"):
            apply_arch_mods(
                model,
                tok,
                [ArchModSpec(name=plugin_name, params={"new_token_logit_bias": bad_bias})],
            )
        assert model.model.embed_tokens.num_embeddings == 48
        assert model.lm_head.out_features == 48
        assert len(tok) == 48

    # R1-Obs2: Tied lm_head reports lm_head_init == "tied", untied reports effective init strategy.
    if not lm_head_bias and math.isnan(bad_bias):
        tied_m = TinyCausalLM(vocab_size=48, hidden_size=16, num_layers=1, tied_weights=True)
        tok_t = _FakeSubwordTokenizer(48)
        reps_tied = apply_arch_mods(
            tied_m,
            tok_t,
            [ArchModSpec(name="semantic_domain_vocab_extension", params={"lm_head_init": "zero"})],
        )
        assert reps_tied[0].details["tied_weights"] is True
        assert reps_tied[0].details["lm_head_init"] == "tied"

        untied_m = TinyCausalLM(vocab_size=48, hidden_size=16, num_layers=1, tied_weights=False)
        tok_u = _FakeSubwordTokenizer(48)
        reps_untied = apply_arch_mods(
            untied_m,
            tok_u,
            [ArchModSpec(name="semantic_domain_vocab_extension", params={"lm_head_init": "zero"})],
        )
        assert reps_untied[0].details["tied_weights"] is False
        assert reps_untied[0].details["lm_head_init"] == "zero"


def test_arch1_4bit_validation_is_transactional_on_later_layer_failure() -> None:
    """C2-F5: Validation scan uses dequantize=False so failed ARCH-1+ leaves 4-bit layer 0 intact."""
    torch.manual_seed(2340)
    model = _TinyQwen3_5MoeVLM(vocab_size=48, hidden_size=16, num_layers=2, shared_dim=12)
    lang: Any = model.model.language_model
    se0 = lang.layers[0].mlp.shared_expert
    l0_gate = _FakeLinear4bit(16, 12)
    l0_up = _FakeLinear4bit(16, 12)
    l0_down = _FakeLinear4bit(12, 16)
    se0.gate_proj, se0.up_proj, se0.down_proj = l0_gate, l0_up, l0_down
    gate_snap = l0_gate.weight.data.clone()
    up_snap = l0_up.weight.data.clone()
    down_snap = l0_down.weight.data.clone()

    # Layer 1 has old_d=32 >= target_d=24 -> validation MUST fail before dequantizing layer 0!
    se1 = lang.layers[1].mlp.shared_expert
    se1.gate_proj = nn.Linear(16, 32, bias=False)
    se1.up_proj = nn.Linear(16, 32, bias=False)
    se1.down_proj = nn.Linear(32, 16, bias=False)

    with pytest.raises(ValueError, match="target_intermediate_size"):
        apply_arch_mods(
            model,
            None,
            [
                ArchModSpec(
                    name="native_shared_expert_width_expansion",
                    params={"target_intermediate_size": 24, "expand_mtp": False},
                )
            ],
        )

    assert se0.gate_proj is l0_gate and type(se0.gate_proj) is _FakeLinear4bit
    assert se0.up_proj is l0_up and type(se0.up_proj) is _FakeLinear4bit
    assert se0.down_proj is l0_down and type(se0.down_proj) is _FakeLinear4bit
    assert se0.gate_proj.weight.dtype == torch.uint8
    assert torch.equal(se0.gate_proj.weight.data, gate_snap)
    assert torch.equal(se0.up_proj.weight.data, up_snap)
    assert torch.equal(se0.down_proj.weight.data, down_snap)
    assert model.config.text_config.shared_expert_intermediate_size == 12

    # Positive control: valid 4-bit expansion dequantizes & passes Step-0 identity cleanly.
    torch.manual_seed(2341)
    ok_model = _TinyQwen3_5MoeVLM(vocab_size=48, hidden_size=16, num_layers=1, shared_dim=12)
    ok_se0 = ok_model.model.language_model.layers[0].mlp.shared_expert  # type: ignore[index,union-attr]
    ok_se0.gate_proj = _FakeLinear4bit(16, 12)
    ok_se0.up_proj = _FakeLinear4bit(16, 12)
    ok_se0.down_proj = _FakeLinear4bit(12, 16)
    x = torch.tensor([[1, 3, 5]], dtype=torch.long)
    reps_ok = apply_arch_mods(
        ok_model,
        None,
        [
            ArchModSpec(
                name="native_shared_expert_width_expansion",
                params={"target_intermediate_size": 24, "expand_mtp": False},
            )
        ],
        sample_inputs={"input_ids": x},
        verify_identity=True,
    )
    assert reps_ok[0].applied is True and reps_ok[0].identity_verified is True
    assert isinstance(ok_se0.gate_proj, nn.Linear)
    assert ok_se0.gate_proj.out_features == 24


def test_compare_outputs_close_invalid_vocab_slice_and_interleaved_peft_audit(
    tmp_path: Path,
) -> None:
    """C2-F6, C2-F7, and R1-Obs1: vocab_slice bounds, interleaved PEFT->base->PEFT audit, & external alias."""
    # 1. C2-F6: Invalid vocab_slice must fail closed with (False, inf).
    ok, diff = compare_outputs_close(torch.ones(2, 4), torch.zeros(2, 4), vocab_slice=0)
    assert ok is False and math.isinf(diff)

    ok_neg, diff_neg = compare_outputs_close(
        torch.tensor([[1.0, 2.0, 99.0]]),
        torch.tensor([[1.0, 2.0, -99.0]]),
        vocab_slice=-1,
    )
    assert ok_neg is False and math.isinf(diff_neg)

    ok_hi, diff_hi = compare_outputs_close(torch.ones(2, 4), torch.ones(2, 4), vocab_slice=99)
    assert ok_hi is False and math.isinf(diff_hi)

    ok_hi2, diff_hi2 = compare_outputs_close(torch.ones(2, 4), torch.ones(2, 6), vocab_slice=5)
    assert ok_hi2 is False and math.isinf(diff_hi2)

    ok_0d, diff_0d = compare_outputs_close(torch.tensor(1.0), torch.tensor(1.0), vocab_slice=1)
    assert ok_0d is False and math.isinf(diff_0d)

    ok_bool, diff_bool = compare_outputs_close(torch.ones(2, 4), torch.ones(2, 4), vocab_slice=True)
    assert ok_bool is False and math.isinf(diff_bool)

    assert compare_outputs_close(torch.ones(2, 4), torch.ones(2, 6), vocab_slice=4) == (True, 0.0)

    # 2. C2-F7: Interleaved PEFT -> base -> PEFT audit accumulation (+ state.py recovery sync).
    base = TinyCausalLM(vocab_size=48, hidden_size=16, num_layers=1)
    peft = _MockPeftModel(base, target_leaves=("q_proj",), r=2, alpha=4.0)
    tok = _FakeSubwordTokenizer(48)

    apply_arch_mods(peft, tok, [ArchModSpec(name="rope_yarn_scale", params={"factor": 2.0})])
    apply_arch_mods(
        base,
        tok,
        [ArchModSpec(name="aux_verifier_value_head", params={"hidden_dim": 24, "num_outputs": 3})],
    )
    # Before 3rd PEFT call, save_arch_mod_state(peft) must already recover BOTH specs via base!
    save_arch_mod_state(peft, tok, tmp_path / "mid_ckpt")
    mid_manifest = load_arch_mod_manifest(tmp_path / "mid_ckpt")
    assert [s.name for s in mid_manifest.specs] == ["rope_yarn_scale", "aux_verifier_value_head"]

    apply_arch_mods(
        peft,
        tok,
        [ArchModSpec(name="special_tokens_resize", params={"tokens": ["<t1>", "<t2>"]})],
    )
    expected = ["rope_yarn_scale", "aux_verifier_value_head", "special_tokens_resize"]
    for audit_obj in (peft._obf_re_rl_arch_mods, base._obf_re_rl_arch_mods):  # type: ignore[attr-defined]
        assert [s["name"] for s in audit_obj["specs"]] == expected
        assert [r["name"] for r in audit_obj["reports"]] == expected

    # 3. R1-Obs1: External third-party registry alias sets report.name == spec.name unconditionally.
    from obf_re_rl.cloud.arch_mods.plugins import RoPEYaRNScalePlugin

    alias_name = "_test_external_rope_alias_iter2"
    ARCH_MOD_REGISTRY.register_plugin(alias_name, RoPEYaRNScalePlugin, overwrite=True)
    try:
        m_alias = TinyCausalLM(vocab_size=32, hidden_size=16, num_layers=1)
        reps_alias = apply_arch_mods(
            m_alias, None, [ArchModSpec(name=alias_name, params={"factor": 2.0})]
        )
        assert len(reps_alias) == 1
        assert reps_alias[0].applied is True
        assert reps_alias[0].name == alias_name
    finally:
        ARCH_MOD_REGISTRY.unregister(alias_name)


def test_arch2_strict_kwonly_moe_passes_local_step0_identity_probe() -> None:
    """C2-F8 + Auditor Note: Kw-only MoE/shared_expert local probes pass; failed ARCH-1+ pre-probe fails closed."""

    class _StrictKwOnlySparseMoE(_TinySparseMoE):
        def forward(self, *, hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:  # type: ignore[override]
            return super().forward(hidden_states)

    torch.manual_seed(2350)
    model = _TinyQwen3MoeLM(vocab_size=48, hidden_size=16, num_layers=1)
    model.model.layers[0].mlp = _StrictKwOnlySparseMoE(16, 24)  # type: ignore[index]

    probe = torch.randn(1, 3, 16)
    with pytest.raises(TypeError):
        model.model.layers[0].mlp(probe)  # type: ignore[index,operator]

    # MUST pass verify_identity=False so base.py does not overwrite ARCH-2's own local Step-0 probe!
    reps = apply_arch_mods(
        model,
        None,
        [
            ArchModSpec(
                name="native_qwen3_moe_shared_expert_injection",
                params={"shared_expert_intermediate_size": 24},
            )
        ],
        verify_identity=False,
    )
    assert reps[0].applied is True
    assert reps[0].identity_verified is True

    mlp: Any = model.model.layers[0].mlp  # type: ignore[index]
    with torch.no_grad():
        mlp.shared_expert.down_proj.weight.normal_(std=0.25)
        mlp.shared_expert_gate.weight.normal_(std=0.25)
        mlp._obf_re_rl_arch_mod_disabled = True
        base_out, base_router = mlp(hidden_states=probe)
        mlp._obf_re_rl_arch_mod_disabled = False
        active_out, active_router = mlp(hidden_states=probe)
        expected = base_out + torch.sigmoid(mlp.shared_expert_gate(probe)) * mlp.shared_expert(probe)
    assert float((active_out - base_out).abs().max().item()) > 1e-3
    assert torch.allclose(active_out, expected, atol=1e-6)
    assert torch.equal(active_router, base_router)

    # ARCH-1+ on strict kw-only shared_expert succeeds; partial pre-probe failure sets identity_verified=False.
    class _StrictKwOnlySwiGLU(_TinySwiGLUMLP):
        def forward(self, *, hidden_states: torch.Tensor) -> torch.Tensor:  # type: ignore[override]
            return super().forward(hidden_states)

    class _BoomSwiGLU(_TinySwiGLUMLP):
        def forward(self, x: torch.Tensor) -> torch.Tensor:  # type: ignore[override]
            raise RuntimeError("preprobe_boom")

    vlm_kw = _TinyQwen3_5MoeVLM(vocab_size=48, hidden_size=16, num_layers=1, shared_dim=12)
    vlm_kw.model.language_model.layers[0].mlp.shared_expert = _StrictKwOnlySwiGLU(16, 12)  # type: ignore[index,union-attr]
    reps_kw = apply_arch_mods(
        vlm_kw,
        None,
        [
            ArchModSpec(
                name="native_shared_expert_width_expansion",
                params={"target_intermediate_size": 24, "expand_mtp": False},
            )
        ],
        verify_identity=False,
    )
    assert reps_kw[0].applied is True and reps_kw[0].identity_verified is True

    vlm_partial = _TinyQwen3_5MoeVLM(vocab_size=48, hidden_size=16, num_layers=2, shared_dim=12)
    vlm_partial.model.language_model.layers[1].mlp.shared_expert = _BoomSwiGLU(16, 12)  # type: ignore[index,union-attr]
    reps_partial = apply_arch_mods(
        vlm_partial,
        None,
        [
            ArchModSpec(
                name="native_shared_expert_width_expansion",
                params={"target_intermediate_size": 24, "expand_mtp": False},
            )
        ],
        verify_identity=False,
    )
    assert reps_partial[0].applied is True
    assert reps_partial[0].identity_verified is False


@pytest.mark.parametrize("bad_factor", [float("nan"), float("inf"), float("-inf")])
@pytest.mark.parametrize("update_max_pos", [True, False])
def test_rope_yarn_scale_rejects_nonfinite_factor(
    bad_factor: float,
    update_max_pos: bool,
) -> None:
    """Unchallenged #3: RoPEYaRNScalePlugin rejects non-finite factor/params and non-positive orig_max_pos."""
    model = TinyCausalLM(vocab_size=32, hidden_size=16, num_layers=1)
    with pytest.raises(ValueError, match="factor"):
        apply_arch_mods(
            model,
            None,
            [
                ArchModSpec(
                    name="rope_yarn_scale",
                    params={
                        "factor": bad_factor,
                        "update_max_position_embeddings": update_max_pos,
                    },
                )
            ],
        )
    assert model.config.rope_scaling is None
    assert model.config.max_position_embeddings == 2048

    if update_max_pos and math.isnan(bad_factor):
        for bad_params in (
            {"factor": 2.0, "beta_fast": float("nan")},
            {"factor": 2.0, "mscale": float("inf")},
            {"factor": 2.0, "original_max_position_embeddings": 0},
        ):
            with pytest.raises(ValueError):
                apply_arch_mods(model, None, [ArchModSpec(name="rope_yarn_scale", params=bad_params)])


class _TinyPacked3DMoEExperts(nn.Module):
    """transformers v5-style packed 3D MoE experts with direct nn.Parameter down_proj."""

    def __init__(self, num_experts: int, hidden_size: int, expert_dim: int) -> None:
        super().__init__()
        self.num_experts = num_experts
        self.hidden_size = hidden_size
        self.expert_dim = expert_dim
        self.gate_up_proj = nn.Parameter(torch.randn(num_experts, 2 * expert_dim, hidden_size) * 0.1)
        self.down_proj = nn.Parameter(torch.randn(num_experts, hidden_size, expert_dim) * 0.1)

    def forward(self, x: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        out = torch.zeros_like(x)
        for e in range(self.num_experts):
            gu = F.linear(x, self.gate_up_proj[e])
            gate, up = gu.chunk(2, dim=-1)
            expert_out = F.linear(F.silu(gate) * up, self.down_proj[e])
            out = out + weights[..., e : e + 1] * expert_out
        return out


class _TinyPacked3DMoEMLP(nn.Module):
    def __init__(self, hidden_size: int, expert_dim: int, num_experts: int = 2) -> None:
        super().__init__()
        self.gate = nn.Linear(hidden_size, num_experts, bias=False)
        self.experts = _TinyPacked3DMoEExperts(num_experts, hidden_size, expert_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weights = torch.softmax(self.gate(x), dim=-1)
        return self.experts(x, weights)


class _TinyPacked3DMoEDecoderLayer(nn.Module):
    def __init__(self, hidden_size: int, expert_dim: int, layer_idx: int) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.input_layernorm = nn.LayerNorm(hidden_size)
        self.self_attn = _TinySelfAttention(hidden_size, layer_idx=layer_idx)
        self.post_attention_layernorm = nn.LayerNorm(hidden_size)
        self.mlp = _TinyPacked3DMoEMLP(hidden_size, expert_dim, num_experts=2)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        h = hidden_states + self.self_attn(self.input_layernorm(hidden_states))
        return h + self.mlp(self.post_attention_layernorm(h))


class _TinyPacked3DMoELM(nn.Module):
    def __init__(self, vocab_size: int = 48, hidden_size: int = 16, num_layers: int = 2) -> None:
        super().__init__()
        self.config = SimpleNamespace(
            model_type="qwen3_moe",
            vocab_size=vocab_size,
            hidden_size=hidden_size,
            num_hidden_layers=num_layers,
        )
        self.model = nn.Module()
        self.model.embed_tokens = nn.Embedding(vocab_size, hidden_size)
        self.model.layers = nn.ModuleList(
            [_TinyPacked3DMoEDecoderLayer(hidden_size, 24, i) for i in range(num_layers)]
        )
        self.model.norm = nn.LayerNorm(hidden_size)
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)

    def forward(self, input_ids: torch.Tensor) -> SimpleNamespace:
        h = self.model.embed_tokens(input_ids)  # type: ignore[operator]
        for layer in self.model.layers:  # type: ignore[union-attr]
            h = layer(h)
        return SimpleNamespace(logits=self.lm_head(self.model.norm(h)))  # type: ignore[operator]


def test_packed_3d_moe_down_proj_zeroed_by_block_expansion_and_disabled_restored() -> None:
    """Unchallenged #4: 3D packed MoE down_proj zeroed at Step 0 & bit-exact restored by disable_arch_mods."""
    torch.manual_seed(2360)
    model = _TinyPacked3DMoELM(vocab_size=48, hidden_size=16, num_layers=2)
    x = torch.tensor([[1, 5, 11, 23]], dtype=torch.long)

    base_down0: Any = model.model.layers[0].mlp.experts.down_proj  # type: ignore[index]
    assert base_down0.ndim == 3 and float(base_down0.abs().max().item()) > 0.0

    model.eval()
    with torch.no_grad():
        step0_logits = model(x).logits.clone()

    reps = apply_arch_mods(
        model,
        None,
        [
            ArchModSpec(
                name="identity_block_expansion",
                params={"num_new_layers": 1, "strategy": "top", "dense_mlp_only": False},
            )
        ],
        sample_inputs={"input_ids": x},
        verify_identity=True,
    )
    rep = reps[0]
    assert rep.applied is True and rep.identity_verified is True
    assert len(model.model.layers) == 3  # type: ignore[arg-type]

    new_blk: Any = model.model.layers[2]  # type: ignore[index]
    new_down = new_blk.mlp.experts.down_proj
    assert new_down.ndim == 3
    assert float(new_down.abs().max().item()) == 0.0
    assert float(new_blk.mlp.experts.gate_up_proj.abs().max().item()) > 0.0
    assert "mlp.experts.down_proj" in new_blk._obf_re_rl_zeroed_projections
    assert float(model.model.layers[1].mlp.experts.down_proj.abs().max().item()) > 0.0  # type: ignore[index]

    model.eval()
    with torch.no_grad():
        assert torch.allclose(model(x).logits, step0_logits, atol=1e-5)

    # Train new_blk so 3D packed down_proj moves away from zero.
    model.train()
    opt = torch.optim.SGD([p for p in new_blk.parameters() if p.requires_grad], lr=0.2)
    for _ in range(3):
        opt.zero_grad(set_to_none=True)
        model(x).logits.pow(2).mean().backward()
        opt.step()

    assert float(new_down.abs().max().item()) > 0.0
    model.eval()
    with torch.no_grad():
        trained_logits = model(x).logits.clone()
    down_trained = new_down.detach().clone()
    assert float((trained_logits - step0_logits).abs().max().item()) > 1e-2

    # disable_arch_mods zeros the 3D packed down_proj -> exact Step-0 logits, then restores bit-exact!
    with disable_arch_mods(model), torch.no_grad():
        assert float(new_down.abs().max().item()) == 0.0
        assert torch.allclose(model(x).logits, step0_logits, atol=1e-5)

    assert torch.equal(new_down, down_trained)
    with torch.no_grad():
        assert torch.equal(model(x).logits, trained_logits)

    # Exception safety: restoration must hold even when the with-body raises.
    with pytest.raises(RuntimeError, match="packed3d_boom"), disable_arch_mods(model):
        assert float(new_down.abs().max().item()) == 0.0
        raise RuntimeError("packed3d_boom")

    assert torch.equal(new_down, down_trained)
    with torch.no_grad():
        assert torch.equal(model(x).logits, trained_logits)


def test_ensure_arch_mod_params_trainable_reattaches_grad_mask_hooks_after_deepcopy() -> None:
    """O-1: ensure_arch_mod_params_trainable idempotently heals grad-mask hooks after deepcopy/pickle."""
    from obf_re_rl.cloud.arch_mods.plugins import _ColSliceGradMaskHook, _RowSliceGradMaskHook

    def _count_hooks(param: nn.Parameter, hook_cls: type[Any]) -> int:
        hooks = getattr(param, "_backward_hooks", None) or {}
        return sum(1 for h in hooks.values() if isinstance(h, hook_cls))

    # Part A: Combined ARCH-1+ (bias=True, expand_mtp=True) + untied ARCH-3 (lm_head bias=True).
    torch.manual_seed(2370)
    model = _TinyQwen3_5MoeVLM(vocab_size=48, hidden_size=16, num_layers=1, shared_dim=8)
    lang: Any = model.model.language_model
    se0 = lang.layers[0].mlp.shared_expert
    se0.gate_proj = nn.Linear(16, 8, bias=True)
    se0.up_proj = nn.Linear(16, 8, bias=True)
    se0.down_proj = nn.Linear(8, 16, bias=True)
    model.lm_head = nn.Linear(16, 48, bias=True)
    tok = _FakeSubwordTokenizer(48)

    apply_arch_mods(
        model,
        tok,
        [
            ArchModSpec(
                name="native_shared_expert_width_expansion",
                params={
                    "target_intermediate_size": 16,
                    "expand_mtp": True,
                    "train_new_slice_only": True,
                },
            ),
            ArchModSpec(
                name="semantic_domain_vocab_extension",
                params={"train_embeddings": True, "train_new_tokens_only": True},
            ),
        ],
    )

    for variant_name, cloned in (
        ("deepcopy", copy.deepcopy(model)),
        ("pickle", pickle.loads(pickle.dumps(model))),
    ):
        lang_c: Any = cloned.model.language_model
        se_c = lang_c.layers[0].mlp.shared_expert
        mtp_se_c = cloned.mtp.layers[0].mlp.shared_expert

        # Verify PyTorch dropped tensor-level hooks during deepcopy / pickle.
        for p in (
            se_c.down_proj.weight,
            se_c.gate_proj.weight,
            se_c.gate_proj.bias,
            se_c.up_proj.weight,
            se_c.up_proj.bias,
            mtp_se_c.down_proj.weight,
            lang_c.embed_tokens.weight,
            cloned.lm_head.weight,
            cloned.lm_head.bias,
        ):
            assert _count_hooks(p, _RowSliceGradMaskHook) == 0, variant_name
            assert _count_hooks(p, _ColSliceGradMaskHook) == 0, variant_name

        # Call TWICE on cloned (and on already-hooked original) to verify strict idempotency!
        ensure_arch_mod_params_trainable(cloned)
        ensure_arch_mod_params_trainable(cloned)
        ensure_arch_mod_params_trainable(model)

        for target_m in (cloned, model):
            t_lang: Any = target_m.model.language_model
            t_se = t_lang.layers[0].mlp.shared_expert
            t_mtp_se = target_m.mtp.layers[0].mlp.shared_expert
            assert _count_hooks(t_se.down_proj.weight, _ColSliceGradMaskHook) == 1
            assert _count_hooks(t_mtp_se.down_proj.weight, _ColSliceGradMaskHook) == 1
            assert _count_hooks(t_se.gate_proj.weight, _RowSliceGradMaskHook) == 1
            assert _count_hooks(t_se.gate_proj.bias, _RowSliceGradMaskHook) == 1
            assert _count_hooks(t_se.up_proj.weight, _RowSliceGradMaskHook) == 1
            assert _count_hooks(t_se.up_proj.bias, _RowSliceGradMaskHook) == 1
            assert _count_hooks(t_lang.embed_tokens.weight, _RowSliceGradMaskHook) == 1
            assert _count_hooks(target_m.lm_head.weight, _RowSliceGradMaskHook) == 1
            assert _count_hooks(target_m.lm_head.bias, _RowSliceGradMaskHook) == 1
            assert t_se.down_proj.bias.requires_grad is False

        # Step-0 backward on healed clone: old slices have EXACT zero gradient; new slices non-zero.
        x_new = torch.tensor([[1, 48, 49, 11]], dtype=torch.long)
        h_mtp = torch.randn(1, 4, 16)
        cloned.train()
        cloned.zero_grad(set_to_none=True)
        (cloned(x_new).logits.pow(2).mean() + cloned.forward_mtp(h_mtp).pow(2).mean()).backward()

        assert float(se_c.down_proj.weight.grad[:, :8].abs().max().item()) == 0.0
        assert float(se_c.down_proj.weight.grad[:, 8:].abs().sum().item()) > 0.0
        assert float(mtp_se_c.down_proj.weight.grad[:, :8].abs().max().item()) == 0.0
        assert float(mtp_se_c.down_proj.weight.grad[:, 8:].abs().sum().item()) > 0.0
        assert float(lang_c.embed_tokens.weight.grad[:48].abs().max().item()) == 0.0
        assert float(lang_c.embed_tokens.weight.grad[48:].abs().sum().item()) > 0.0
        assert float(cloned.lm_head.weight.grad[:48].abs().max().item()) == 0.0
        assert float(cloned.lm_head.weight.grad[48:].abs().sum().item()) > 0.0
        assert float(cloned.lm_head.bias.grad[:48].abs().max().item()) == 0.0
        assert float(cloned.lm_head.bias.grad[48:].abs().sum().item()) > 0.0
        assert se_c.down_proj.bias.grad is None

        # Step 1: update down_proj so gate_proj & up_proj gradients flow through new slice only.
        with torch.no_grad():
            se_c.down_proj.weight -= 0.1 * se_c.down_proj.weight.grad
        cloned.zero_grad(set_to_none=True)
        cloned(x_new).logits.pow(2).mean().backward()
        assert float(se_c.gate_proj.weight.grad[:8].abs().max().item()) == 0.0
        assert float(se_c.gate_proj.weight.grad[8:].abs().sum().item()) > 0.0
        assert float(se_c.up_proj.weight.grad[:8].abs().max().item()) == 0.0
        assert float(se_c.up_proj.weight.grad[8:].abs().sum().item()) > 0.0
        assert float(se_c.gate_proj.bias.grad[:8].abs().max().item()) == 0.0
        assert float(se_c.gate_proj.bias.grad[8:].abs().sum().item()) > 0.0

    # Part B: Tied-weights ARCH-3 idempotency (shared parameter never double-hooked).
    torch.manual_seed(2371)
    tied = TinyCausalLM(vocab_size=48, hidden_size=16, num_layers=1, tied_weights=True)
    tok_tied = _FakeSubwordTokenizer(48)
    apply_arch_mods(
        tied,
        tok_tied,
        [ArchModSpec(name="semantic_domain_vocab_extension", params={"train_new_tokens_only": True})],
    )
    tied_c = copy.deepcopy(tied)
    ensure_arch_mod_params_trainable(tied_c)
    ensure_arch_mod_params_trainable(tied_c)
    assert tied_c.lm_head.weight is tied_c.model.embed_tokens.weight
    assert _count_hooks(tied_c.model.embed_tokens.weight, _RowSliceGradMaskHook) == 1

    x_new = torch.tensor([[1, 48, 49, 11]], dtype=torch.long)
    tied_c.train()
    tied_c.zero_grad(set_to_none=True)
    tied_c(x_new).logits.pow(2).mean().backward()
    assert tied_c.model.embed_tokens.weight.grad is not None
    assert float(tied_c.model.embed_tokens.weight.grad[:48].abs().max().item()) == 0.0
    assert float(tied_c.model.embed_tokens.weight.grad[48:].abs().sum().item()) > 0.0


def test_load_arch_mod_state_rejects_invalid_tied_pairs_graphs_and_value_mismatch(
    tmp_path: Path,
) -> None:
    """C1-I2-F1 + adjacent fail-closed guards on tied_pairs graphs, values, aliasing & live dtypes."""
    from obf_re_rl.cloud.arch_mods.state import (
        _aggregate_state_sha256,
        _resolve_parent_and_leaf,
        _tensor_sha256,
    )

    class _FourParamSub(nn.Module):
        def __init__(
            self, vals: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
        ) -> None:
            super().__init__()
            self._obf_re_rl_aux_verifier_head = True
            self.w_a = nn.Parameter(vals[0].clone())
            self.w_b = nn.Parameter(vals[1].clone())
            self.w_c = nn.Parameter(vals[2].clone())
            self.w_d = nn.Parameter(vals[3].clone())

    class _FourParamModel(nn.Module):
        def __init__(
            self, vals: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
        ) -> None:
            super().__init__()
            self.aux_verifier_head = _FourParamSub(vals)

    base_val = torch.arange(16, dtype=torch.float32).reshape(4, 4) + 1.0
    src_model = _FourParamModel((base_val, base_val, base_val, base_val))
    good_dir = tmp_path / "good_base"
    save_arch_mod_state(src_model, None, good_dir)

    good_manifest = json.loads((good_dir / MANIFEST_FILENAME).read_text(encoding="utf-8"))
    k_a = "aux_verifier_head.w_a"
    k_b = "aux_verifier_head.w_b"
    k_c = "aux_verifier_head.w_c"
    k_d = "aux_verifier_head.w_d"
    assert sorted(good_manifest["metadata"]["arch_mod_state"]["tensors"].keys()) == [
        k_a,
        k_b,
        k_c,
        k_d,
    ]

    def _fresh_untied_target() -> _FourParamModel:
        return _FourParamModel(
            (
                torch.full((4, 4), 100.0, dtype=torch.float32),
                torch.full((4, 4), 200.0, dtype=torch.float32),
                torch.full((4, 4), 300.0, dtype=torch.float32),
                torch.full((4, 4), 400.0, dtype=torch.float32),
            )
        )

    def _write_tied_case(name: str, tied_pairs: list[list[str]]) -> Path:
        case_dir = tmp_path / name
        case_dir.mkdir(parents=True, exist_ok=True)
        (case_dir / WEIGHTS_FILENAME).write_bytes((good_dir / WEIGHTS_FILENAME).read_bytes())
        mutated = copy.deepcopy(good_manifest)
        mutated["metadata"]["arch_mod_state"]["tied_pairs"] = tied_pairs
        (case_dir / MANIFEST_FILENAME).write_text(json.dumps(mutated), encoding="utf-8")
        return case_dir

    def _snapshot(model: nn.Module) -> tuple[dict[str, torch.Tensor], dict[str, int], dict[str, nn.Parameter]]:
        vals = {name: p.detach().clone() for name, p in model.named_parameters(remove_duplicate=False)}
        ptrs = {name: int(p.data_ptr()) for name, p in model.named_parameters(remove_duplicate=False)}
        objs = dict(model.named_parameters(remove_duplicate=False))
        return vals, ptrs, objs

    def _assert_zero_mutation(
        model: nn.Module,
        snap: tuple[dict[str, torch.Tensor], dict[str, int], dict[str, nn.Parameter]],
    ) -> None:
        snap_vals, snap_ptrs, snap_objs = snap
        cur_params = dict(model.named_parameters(remove_duplicate=False))
        assert set(cur_params.keys()) == set(snap_vals.keys())
        for name, param in cur_params.items():
            assert param is snap_objs[name]
            assert int(param.data_ptr()) == snap_ptrs[name]
            assert torch.equal(param.detach(), snap_vals[name])

    tgt = _fresh_untied_target()
    tgt_snap = _snapshot(tgt)
    assert len(set(tgt_snap[1].values())) == 4

    # 1. Graph-topology attacks with identical saved tensor bytes (isolates graph validator).
    bad_graph_cases: list[tuple[str, list[list[str]]]] = [
        ("self_tie", [[k_a, k_a]]),
        ("duplicate_pair", [[k_a, k_b], [k_a, k_b]]),
        ("reverse_2_cycle", [[k_a, k_b], [k_b, k_a]]),
        ("three_cycle", [[k_a, k_b], [k_b, k_c], [k_c, k_a]]),
        ("three_cycle_permuted", [[k_b, k_c], [k_c, k_a], [k_a, k_b]]),
        ("conflicting_target", [[k_a, k_c], [k_b, k_c]]),
        ("diamond_conflict", [[k_a, k_b], [k_a, k_c], [k_b, k_d], [k_c, k_d]]),
    ]
    for case_name, bad_pairs in bad_graph_cases:
        cdir = _write_tied_case(case_name, bad_pairs)
        with pytest.raises(RuntimeError):
            load_arch_mod_state(tgt, cdir)
        _assert_zero_mutation(tgt, tgt_snap)

    # 2. Saved tensor value/SHA-256 mismatch with valid recomputed per-tensor + aggregate hashes.
    mismatch_dir = tmp_path / "value_mismatch"
    mismatch_dir.mkdir(parents=True, exist_ok=True)
    pt = torch.load(good_dir / WEIGHTS_FILENAME, map_location="cpu", weights_only=True)
    pt[k_b] = pt[k_a] + 10.0
    torch.save(pt, mismatch_dir / WEIGHTS_FILENAME)
    recomputed_recs = {
        k: {
            "shape": [int(d) for d in t.shape],
            "dtype": str(t.dtype),
            "numel": int(t.numel()),
            "sha256": _tensor_sha256(t),
        }
        for k, t in sorted(pt.items())
    }
    mismatch_manifest = copy.deepcopy(good_manifest)
    mismatch_manifest["metadata"]["arch_mod_state"]["tensors"] = recomputed_recs
    mismatch_manifest["metadata"]["arch_mod_state"]["weights_sha256"] = _aggregate_state_sha256(
        recomputed_recs
    )
    mismatch_manifest["metadata"]["arch_mod_state"]["tied_pairs"] = [[k_a, k_b]]
    (mismatch_dir / MANIFEST_FILENAME).write_text(json.dumps(mismatch_manifest), encoding="utf-8")

    for strict_flag in (True, False):
        with pytest.raises(RuntimeError):
            load_arch_mod_state(tgt, mismatch_dir, strict_hash=strict_flag)
        _assert_zero_mutation(tgt, tgt_snap)

    with pytest.raises(RuntimeError):
        load_arch_mod_state(tgt, mismatch_dir, strict_hash=False, strict_dtype=False)
    _assert_zero_mutation(tgt, tgt_snap)

    # Even a forged manifest claiming identical sha256 strings must fail under strict_hash=False.
    forged_dir = tmp_path / "value_mismatch_forged_sha"
    forged_dir.mkdir(parents=True, exist_ok=True)
    (forged_dir / WEIGHTS_FILENAME).write_bytes((mismatch_dir / WEIGHTS_FILENAME).read_bytes())
    forged_manifest = copy.deepcopy(mismatch_manifest)
    forged_manifest["metadata"]["arch_mod_state"]["tensors"][k_b]["sha256"] = forged_manifest[
        "metadata"
    ]["arch_mod_state"]["tensors"][k_a]["sha256"]
    (forged_dir / MANIFEST_FILENAME).write_text(json.dumps(forged_manifest), encoding="utf-8")
    with pytest.raises(RuntimeError):
        load_arch_mod_state(tgt, forged_dir, strict_hash=False)
    _assert_zero_mutation(tgt, tgt_snap)

    # 3. Adjacent Fail-Open #1: Untied checkpoint (tied_pairs=[], saved[a] != saved[b]) loaded
    # into an already-tied live model MUST fail closed with zero mutation (no silent data loss).
    untied_diff_dir = tmp_path / "untied_diff_checkpoint"
    untied_diff_dir.mkdir(parents=True, exist_ok=True)
    (untied_diff_dir / WEIGHTS_FILENAME).write_bytes((mismatch_dir / WEIGHTS_FILENAME).read_bytes())
    untied_diff_manifest = copy.deepcopy(mismatch_manifest)
    untied_diff_manifest["metadata"]["arch_mod_state"]["tied_pairs"] = []
    (untied_diff_dir / MANIFEST_FILENAME).write_text(
        json.dumps(untied_diff_manifest), encoding="utf-8"
    )
    tied_live = _fresh_untied_target()
    tied_live.aux_verifier_head.w_b = tied_live.aux_verifier_head.w_a
    tied_live_snap = _snapshot(tied_live)
    with pytest.raises(RuntimeError):
        load_arch_mod_state(tied_live, untied_diff_dir)
    _assert_zero_mutation(tied_live, tied_live_snap)

    # Positive control for #1: untied checkpoint with identical saved tensors loads into tied live model.
    untied_same_dir = _write_tied_case("untied_same_checkpoint", [])
    res_same = load_arch_mod_state(tied_live, untied_same_dir)
    assert res_same["loaded_tensors"] == 4
    assert tied_live.aux_verifier_head.w_a is tied_live.aux_verifier_head.w_b
    assert torch.equal(tied_live.aux_verifier_head.w_a.detach(), base_val)

    # 4. Adjacent Fail-Open #2: _resolve_parent_and_leaf rejects empty/nonexistent leaves & ghost retie.
    assert _resolve_parent_and_leaf(tgt, "") is None
    assert _resolve_parent_and_leaf(tgt, "aux_verifier_head.") is None
    assert _resolve_parent_and_leaf(tgt, ".w_a") is None
    assert _resolve_parent_and_leaf(tgt, "aux_verifier_head.ghost_leaf") is None

    class _GhostLeafSub(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self._obf_re_rl_aux_verifier_head = True
            self.w_a = nn.Parameter(torch.full((4, 4), 100.0, dtype=torch.float32))
            self._hidden_ghost = nn.Parameter(torch.full((4, 4), 200.0, dtype=torch.float32))
            self.w_c = nn.Parameter(torch.full((4, 4), 300.0, dtype=torch.float32))
            self.w_d = nn.Parameter(torch.full((4, 4), 400.0, dtype=torch.float32))

    class _GhostLeafModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.aux_verifier_head = _GhostLeafSub()

        def named_parameters(self, prefix: str = "", recurse: bool = True, remove_duplicate: bool = True):
            for name, param in super().named_parameters(
                prefix=prefix, recurse=recurse, remove_duplicate=remove_duplicate
            ):
                if name.endswith("._hidden_ghost"):
                    yield name.replace("._hidden_ghost", ".w_b"), param
                else:
                    yield name, param

    ghost_model = _GhostLeafModel()
    pair_ab_dir = _write_tied_case("pair_ab", [[k_a, k_b]])
    ghost_a_before = ghost_model.aux_verifier_head.w_a.detach().clone()
    ghost_h_before = ghost_model.aux_verifier_head._hidden_ghost.detach().clone()
    with pytest.raises(RuntimeError):
        load_arch_mod_state(ghost_model, pair_ab_dir)
    assert not hasattr(ghost_model.aux_verifier_head, "w_b")
    assert torch.equal(ghost_model.aux_verifier_head.w_a.detach(), ghost_a_before)
    assert torch.equal(ghost_model.aux_verifier_head._hidden_ghost.detach(), ghost_h_before)

    # 5. Adjacent Fail-Open #3: Mixed live dtype (strict_dtype=False, w_a float32 vs w_b bfloat16)
    # with tied_pairs=[[k_a, k_b]] MUST fail closed with zero mutation.
    mixed_dtype_model = _fresh_untied_target()
    mixed_dtype_model.aux_verifier_head.w_b = nn.Parameter(
        torch.full((4, 4), 200.0, dtype=torch.bfloat16)
    )
    mixed_snap = _snapshot(mixed_dtype_model)
    with pytest.raises(RuntimeError):
        load_arch_mod_state(mixed_dtype_model, pair_ab_dir, strict_dtype=False)
    _assert_zero_mutation(mixed_dtype_model, mixed_snap)

    # Positive control for #3: uniform bfloat16 target under strict_dtype=False re-ties cleanly.
    bf16_uniform = _fresh_untied_target().to(dtype=torch.bfloat16)
    orig_bf16_a = bf16_uniform.aux_verifier_head.w_a
    res_bf16 = load_arch_mod_state(bf16_uniform, pair_ab_dir, strict_dtype=False)
    assert res_bf16["loaded_tensors"] == 4
    assert bf16_uniform.aux_verifier_head.w_a is orig_bf16_a
    assert bf16_uniform.aux_verifier_head.w_b is orig_bf16_a
    assert torch.equal(bf16_uniform.aux_verifier_head.w_a.detach(), base_val.to(torch.bfloat16))

    # 6. Positive controls: valid star, forward chain, reversed chain (both untied & pre-tied b is c)
    # plus PEFT .base_layer. wrapped transitive chain.
    valid_topologies: list[tuple[str, list[list[str]], bool]] = [
        ("valid_star", [[k_a, k_b], [k_a, k_c]], False),
        ("valid_chain_forward_untied", [[k_a, k_b], [k_b, k_c]], False),
        ("valid_chain_forward_pretied_bc", [[k_a, k_b], [k_b, k_c]], True),
        ("valid_chain_reversed_untied", [[k_b, k_c], [k_a, k_b]], False),
        ("valid_chain_reversed_pretied_bc", [[k_b, k_c], [k_a, k_b]], True),
    ]
    for case_name, valid_pairs, pretie_bc in valid_topologies:
        cdir = _write_tied_case(case_name, valid_pairs)
        fresh = _fresh_untied_target()
        if pretie_bc:
            fresh.aux_verifier_head.w_c = fresh.aux_verifier_head.w_b
        orig_a = fresh.aux_verifier_head.w_a
        orig_d = fresh.aux_verifier_head.w_d
        orig_a_ptr = int(orig_a.data_ptr())
        orig_d_ptr = int(orig_d.data_ptr())

        res = load_arch_mod_state(fresh, cdir)
        assert res["loaded_tensors"] == 4
        sub = fresh.aux_verifier_head
        assert sub.w_a is orig_a
        assert sub.w_b is orig_a
        assert sub.w_c is orig_a
        assert sub.w_d is orig_d
        assert sub.w_d is not orig_a
        assert int(sub.w_a.data_ptr()) == orig_a_ptr
        assert int(sub.w_b.data_ptr()) == orig_a_ptr
        assert int(sub.w_c.data_ptr()) == orig_a_ptr
        assert int(sub.w_d.data_ptr()) == orig_d_ptr
        assert torch.equal(sub.w_a.detach(), base_val)
        assert torch.equal(sub.w_d.detach(), base_val)

    class _BaseLayerHolder(nn.Module):
        def __init__(self, inner: nn.Module) -> None:
            super().__init__()
            self.base_layer = inner
            self.lora_A = nn.Parameter(torch.full((2, 4), 7.0, dtype=torch.float32))

    class _PeftBaseLayerModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.aux_verifier_head = _BaseLayerHolder(_fresh_untied_target().aux_verifier_head)

    peft_like = _PeftBaseLayerModel()
    peft_inner = peft_like.aux_verifier_head.base_layer
    peft_orig_a = peft_inner.w_a
    peft_lora_before = peft_like.aux_verifier_head.lora_A.detach().clone()
    rev_chain_dir = tmp_path / "valid_chain_reversed_untied"
    res_peft = load_arch_mod_state(peft_like, rev_chain_dir)
    assert res_peft["loaded_tensors"] == 4
    assert peft_inner.w_a is peft_orig_a
    assert peft_inner.w_b is peft_orig_a
    assert peft_inner.w_c is peft_orig_a
    assert torch.equal(peft_inner.w_a.detach(), base_val)
    assert torch.equal(peft_like.aux_verifier_head.lora_A.detach(), peft_lora_before)


def test_rope_yarn_scale_rejects_overflow_and_preserves_none_config_on_error() -> None:
    """RoPEYaRNScalePlugin raises ValueError (never OverflowError/TypeError) and preserves config on error."""
    # Part A: Standard TinyCausalLM validation — bad orig_max_pos, overflow, bools & corrupted config.
    model = TinyCausalLM(vocab_size=32, hidden_size=16, num_layers=1)
    bad_standard_cases: tuple[dict[str, Any], ...] = (
        {"factor": 2.0, "original_max_position_embeddings": float("inf")},
        {"factor": 2.0, "original_max_position_embeddings": float("-inf")},
        {"factor": 2.0, "original_max_position_embeddings": float("nan")},
        {"factor": 2.0, "original_max_position_embeddings": 0.5},
        {"factor": 2.0, "original_max_position_embeddings": 4096.5},
        {"factor": 2.0, "original_max_position_embeddings": True},
        {"factor": 2.0, "original_max_position_embeddings": False},
        {"factor": 2.0, "original_max_position_embeddings": 10**400},
        {"factor": 2.0, "original_max_position_embeddings": "inf"},
        {"factor": 2.0, "original_max_position_embeddings": "abc"},
        {"factor": 2.0, "original_max_position_embeddings": object()},
        {"factor": 1e308, "update_max_position_embeddings": True},
        {"factor": 1e308, "update_max_position_embeddings": False},
        {"factor": 10.0, "original_max_position_embeddings": 1e308},
        {"factor": True},
        {"factor": False},
        {"factor": 10**400},
        {"factor": None},
        {"factor": 2.0, "beta_fast": True},
        {"factor": 2.0, "beta_fast": 10**400},
    )
    for bad_params in bad_standard_cases:
        with pytest.raises(ValueError):
            apply_arch_mods(model, None, [ArchModSpec(name="rope_yarn_scale", params=bad_params)])
        assert model.config.rope_scaling is None
        assert model.config.max_position_embeddings == 2048

    # Corrupted cfg.max_position_embeddings fails closed unless explicitly overridden in params.
    for bad_cfg_val in (0, -10, False, float("inf"), float("nan")):
        corrupted = TinyCausalLM(vocab_size=32, hidden_size=16, num_layers=1)
        corrupted.config.max_position_embeddings = bad_cfg_val
        with pytest.raises(ValueError):
            apply_arch_mods(
                corrupted, None, [ArchModSpec(name="rope_yarn_scale", params={"factor": 2.0})]
            )
        assert corrupted.config.rope_scaling is None
        assert (
            corrupted.config.max_position_embeddings is bad_cfg_val
            if isinstance(bad_cfg_val, bool)
            else str(corrupted.config.max_position_embeddings) == str(bad_cfg_val)
        )

    override_model = TinyCausalLM(vocab_size=32, hidden_size=16, num_layers=1)
    override_model.config.max_position_embeddings = 0
    override_reports = apply_arch_mods(
        override_model,
        None,
        [
            ArchModSpec(
                name="rope_yarn_scale",
                params={"factor": 2.0, "original_max_position_embeddings": 4096},
            )
        ],
    )
    assert override_reports[0].applied is True
    assert override_model.config.max_position_embeddings == 8192

    # Part B: Bare model with config=None AND bare model without config attr stay untouched on error.
    class _BareNoneConfigModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.config: Any = None

    class _BareNoConfigAttrModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()

    bare_none = _BareNoneConfigModel()
    bare_no_attr = _BareNoConfigAttrModel()
    for bad_params in (
        {"factor": 2.0, "original_max_position_embeddings": 0},
        {"factor": 2.0, "original_max_position_embeddings": -16},
        {"factor": 2.0, "original_max_position_embeddings": float("inf")},
        {"factor": 2.0, "original_max_position_embeddings": 0.5},
        {"factor": 2.0, "original_max_position_embeddings": True},
        {"factor": 1e308},
        {"factor": 1e308, "original_max_position_embeddings": 4096},
        {"factor": float("nan")},
        {"factor": 2.0, "beta_fast": float("inf")},
    ):
        with pytest.raises(ValueError):
            apply_arch_mods(
                bare_none, None, [ArchModSpec(name="rope_yarn_scale", params=bad_params)]
            )
        assert bare_none.config is None
        assert not hasattr(bare_none, "_obf_re_rl_arch_mods")

        with pytest.raises(ValueError):
            apply_arch_mods(
                bare_no_attr, None, [ArchModSpec(name="rope_yarn_scale", params=bad_params)]
            )
        assert not hasattr(bare_no_attr, "config")
        assert not hasattr(bare_no_attr, "_obf_re_rl_arch_mods")

    # Part C: Positive controls — valid params cleanly synthesize config on both bare models.
    reports_none = apply_arch_mods(
        bare_none,
        None,
        [
            ArchModSpec(
                name="rope_yarn_scale",
                params={"factor": 2.0, "original_max_position_embeddings": 4096},
            )
        ],
    )
    assert len(reports_none) == 1
    assert reports_none[0].applied is True
    assert bare_none.config is not None
    assert bare_none.config.max_position_embeddings == 8192
    assert bare_none.config.rope_scaling["type"] == "yarn"
    assert bare_none.config.rope_scaling["factor"] == 2.0
    assert bare_none.config.rope_scaling["original_max_position_embeddings"] == 4096
    assert reports_none[0].details["new_max_position_embeddings"] == 8192

    reports_no_attr = apply_arch_mods(
        bare_no_attr,
        None,
        [
            ArchModSpec(
                name="rope_yarn_scale",
                params={
                    "factor": 2.0,
                    "original_max_position_embeddings": 8192,
                    "update_max_position_embeddings": False,
                },
            )
        ],
    )
    assert reports_no_attr[0].applied is True
    assert bare_no_attr.config.max_position_embeddings == 8192
    assert reports_no_attr[0].details["new_max_position_embeddings"] == 8192


def test_load_arch_mod_state_rejects_physical_slot_aliasing_peft_and_shared_submodules(
    tmp_path: Path,
) -> None:
    """R2-I3-F1 / C1-I3-F1: physical (parent, leaf) slot aliasing fails closed with zero mutation."""
    from obf_re_rl.cloud.arch_mods.state import (
        _aggregate_state_sha256,
        _tensor_sha256,
    )

    def _snapshot(
        model: nn.Module,
    ) -> tuple[dict[str, torch.Tensor], dict[str, int], dict[str, torch.Tensor]]:
        vals = {
            name: p.detach().clone()
            for name, p in model.named_parameters(remove_duplicate=False)
        }
        ptrs = {
            name: int(p.data_ptr())
            for name, p in model.named_parameters(remove_duplicate=False)
        }
        objs: dict[str, torch.Tensor] = dict(model.named_parameters(remove_duplicate=False))
        return vals, ptrs, objs

    def _assert_zero_mutation(
        model: nn.Module,
        snap: tuple[dict[str, torch.Tensor], dict[str, int], dict[str, torch.Tensor]],
    ) -> None:
        snap_vals, snap_ptrs, snap_objs = snap
        cur_params = dict(model.named_parameters(remove_duplicate=False))
        assert set(cur_params.keys()) == set(snap_vals.keys())
        for name, param in cur_params.items():
            assert param is snap_objs[name]
            assert int(param.data_ptr()) == snap_ptrs[name]
            assert torch.equal(param.detach(), snap_vals[name])

    def _write_recomputed_ckpt(
        case_dir: Path,
        base_manifest: dict[str, Any],
        tensors: dict[str, torch.Tensor],
        tied_pairs: list[list[str]],
    ) -> Path:
        case_dir.mkdir(parents=True, exist_ok=True)
        cpu_tensors = {k: v.detach().cpu().contiguous().clone() for k, v in sorted(tensors.items())}
        torch.save(cpu_tensors, case_dir / WEIGHTS_FILENAME)
        recs = {
            k: {
                "shape": [int(d) for d in t.shape],
                "dtype": str(t.dtype),
                "numel": int(t.numel()),
                "sha256": _tensor_sha256(t),
            }
            for k, t in sorted(cpu_tensors.items())
        }
        mutated = copy.deepcopy(base_manifest)
        mutated["metadata"]["arch_mod_state"]["tensor_count"] = len(recs)
        mutated["metadata"]["arch_mod_state"]["tensors"] = recs
        mutated["metadata"]["arch_mod_state"]["weights_sha256"] = _aggregate_state_sha256(recs)
        mutated["metadata"]["arch_mod_state"]["tied_pairs"] = tied_pairs
        (case_dir / MANIFEST_FILENAME).write_text(json.dumps(mutated), encoding="utf-8")
        return case_dir

    # 1. Standard PEFT .base_layer. dual-key slot aliasing (zero shared submodules required).
    class _PeftSlotInner(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self._obf_re_rl_aux_verifier_head = True
            self.w_a = nn.Parameter(torch.full((4, 4), 10.0, dtype=torch.float32))
            self.w_b = nn.Parameter(torch.full((4, 4), 20.0, dtype=torch.float32))

    class _PeftSlotHolder(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.base_layer = _PeftSlotInner()
            self.lora_A = nn.Parameter(torch.full((2, 4), 7.0, dtype=torch.float32))

    class _PeftSlotModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.aux_verifier_head = _PeftSlotHolder()

    peft_base_dir = tmp_path / "peft_base"
    save_arch_mod_state(_PeftSlotModel(), None, peft_base_dir)
    peft_base_manifest = json.loads((peft_base_dir / MANIFEST_FILENAME).read_text(encoding="utf-8"))

    k_peft_a = "aux_verifier_head.w_a"
    k_peft_b = "aux_verifier_head.w_b"
    k_peft_base_b = "aux_verifier_head.base_layer.w_b"
    val_1 = torch.full((4, 4), 1.0, dtype=torch.float32)
    val_2 = torch.full((4, 4), 2.0, dtype=torch.float32)

    peft_dual_dir = _write_recomputed_ckpt(
        tmp_path / "peft_dual_key_conflict",
        peft_base_manifest,
        {k_peft_a: val_1, k_peft_b: val_1, k_peft_base_b: val_2},
        [[k_peft_a, k_peft_b]],
    )
    peft_tgt = _PeftSlotModel()
    peft_snap = _snapshot(peft_tgt)
    for strict_flag in (True, False):
        with pytest.raises(RuntimeError):
            load_arch_mod_state(peft_tgt, peft_dual_dir, strict_hash=strict_flag)
        _assert_zero_mutation(peft_tgt, peft_snap)
        assert peft_tgt.aux_verifier_head.base_layer.w_a is not peft_tgt.aux_verifier_head.base_layer.w_b

    # Non-tautological sanity control: without the conflicting base_layer.w_b key, load succeeds.
    peft_clean_dir = _write_recomputed_ckpt(
        tmp_path / "peft_clean_tied",
        peft_base_manifest,
        {k_peft_a: val_1, k_peft_b: val_1},
        [[k_peft_a, k_peft_b]],
    )
    peft_orig_a = peft_tgt.aux_verifier_head.base_layer.w_a
    peft_lora_before = peft_tgt.aux_verifier_head.lora_A.detach().clone()
    res_peft_clean = load_arch_mod_state(peft_tgt, peft_clean_dir)
    assert res_peft_clean["loaded_tensors"] == 2
    assert peft_tgt.aux_verifier_head.base_layer.w_a is peft_orig_a
    assert peft_tgt.aux_verifier_head.base_layer.w_b is peft_orig_a
    assert torch.equal(peft_tgt.aux_verifier_head.base_layer.w_a.detach(), val_1)
    assert torch.equal(peft_tgt.aux_verifier_head.lora_A.detach(), peft_lora_before)

    # Shared-submodule fixtures for D1, D2, D3, and positive control.
    class _LeafW(nn.Module):
        def __init__(self, fill_val: float) -> None:
            super().__init__()
            self.w = nn.Parameter(torch.full((4, 4), fill_val, dtype=torch.float32))

    class _ThreeSubHead(nn.Module):
        def __init__(self, *, share_sub: bool) -> None:
            super().__init__()
            self._obf_re_rl_aux_verifier_head = True
            self.other = _LeafW(10.0)
            self.sub1 = _LeafW(20.0)
            self.sub2 = self.sub1 if share_sub else _LeafW(30.0)

    class _ThreeSubModel(nn.Module):
        def __init__(self, *, share_sub: bool) -> None:
            super().__init__()
            self.aux_verifier_head = _ThreeSubHead(share_sub=share_sub)

    class _FourSubHead(nn.Module):
        def __init__(self, *, share_sub: bool) -> None:
            super().__init__()
            self._obf_re_rl_aux_verifier_head = True
            self.other1 = _LeafW(10.0)
            self.other2 = _LeafW(20.0)
            self.sub1 = _LeafW(30.0)
            self.sub2 = self.sub1 if share_sub else _LeafW(40.0)

    class _FourSubModel(nn.Module):
        def __init__(self, *, share_sub: bool) -> None:
            super().__init__()
            self.aux_verifier_head = _FourSubHead(share_sub=share_sub)

    # 2. D1: Honest save_arch_mod_state -> load_arch_mod_state into shared-submodule target.
    d1_src = _ThreeSubModel(share_sub=False)
    with torch.no_grad():
        d1_src.aux_verifier_head.other.w.fill_(1.0)
        d1_src.aux_verifier_head.sub2.w.fill_(2.0)
    d1_src.aux_verifier_head.sub1.w = d1_src.aux_verifier_head.other.w
    d1_dir = tmp_path / "d1_honest"
    save_arch_mod_state(d1_src, None, d1_dir)
    d1_manifest = json.loads((d1_dir / MANIFEST_FILENAME).read_text(encoding="utf-8"))
    assert d1_manifest["metadata"]["arch_mod_state"]["tied_pairs"] == [
        ["aux_verifier_head.other.w", "aux_verifier_head.sub1.w"]
    ]

    d1_unshared = _ThreeSubModel(share_sub=False)
    assert load_arch_mod_state(d1_unshared, d1_dir)["loaded_tensors"] == 3
    assert d1_unshared.aux_verifier_head.sub1.w is d1_unshared.aux_verifier_head.other.w
    assert torch.equal(d1_unshared.aux_verifier_head.sub2.w.detach(), val_2)

    d1_shared = _ThreeSubModel(share_sub=True)
    d1_snap = _snapshot(d1_shared)
    with pytest.raises(RuntimeError):
        load_arch_mod_state(d1_shared, d1_dir)
    _assert_zero_mutation(d1_shared, d1_snap)
    assert d1_shared.aux_verifier_head.sub2 is d1_shared.aux_verifier_head.sub1
    assert d1_shared.aux_verifier_head.sub1.w is not d1_shared.aux_verifier_head.other.w

    # 3. D2: Conflicting tied_pairs onto shared submodule (both differing & identical saved values).
    d2_src = _FourSubModel(share_sub=False)
    with torch.no_grad():
        d2_src.aux_verifier_head.other1.w.fill_(1.0)
        d2_src.aux_verifier_head.other2.w.fill_(2.0)
    d2_src.aux_verifier_head.sub1.w = d2_src.aux_verifier_head.other1.w
    d2_src.aux_verifier_head.sub2.w = d2_src.aux_verifier_head.other2.w
    d2_dir = tmp_path / "d2_honest"
    save_arch_mod_state(d2_src, None, d2_dir)
    d2_manifest = json.loads((d2_dir / MANIFEST_FILENAME).read_text(encoding="utf-8"))
    assert d2_manifest["metadata"]["arch_mod_state"]["tied_pairs"] == [
        ["aux_verifier_head.other1.w", "aux_verifier_head.sub1.w"],
        ["aux_verifier_head.other2.w", "aux_verifier_head.sub2.w"],
    ]

    d2_unshared = _FourSubModel(share_sub=False)
    assert load_arch_mod_state(d2_unshared, d2_dir)["loaded_tensors"] == 4
    assert d2_unshared.aux_verifier_head.sub1.w is d2_unshared.aux_verifier_head.other1.w
    assert d2_unshared.aux_verifier_head.sub2.w is d2_unshared.aux_verifier_head.other2.w

    d2_shared = _FourSubModel(share_sub=True)
    d2_snap = _snapshot(d2_shared)
    with pytest.raises(RuntimeError):
        load_arch_mod_state(d2_shared, d2_dir)
    _assert_zero_mutation(d2_shared, d2_snap)

    k_o1 = "aux_verifier_head.other1.w"
    k_o2 = "aux_verifier_head.other2.w"
    k_s1 = "aux_verifier_head.sub1.w"
    k_s2 = "aux_verifier_head.sub2.w"
    d2_same_vals_dir = _write_recomputed_ckpt(
        tmp_path / "d2_same_vals",
        d2_manifest,
        {k_o1: val_1, k_o2: val_1, k_s1: val_1, k_s2: val_1},
        [[k_o1, k_s1], [k_o2, k_s2]],
    )
    assert load_arch_mod_state(_FourSubModel(share_sub=False), d2_same_vals_dir)["loaded_tensors"] == 4
    with pytest.raises(RuntimeError):
        load_arch_mod_state(d2_shared, d2_same_vals_dir)
    _assert_zero_mutation(d2_shared, d2_snap)

    # 4. D3: Root slot overwritten via shared submodule (even with identical saved values!).
    d3_dir = _write_recomputed_ckpt(
        tmp_path / "d3_root_overwritten",
        d2_manifest,
        {k_o1: val_1, k_o2: val_1, k_s1: val_1, k_s2: val_1},
        [[k_s1, k_o1], [k_o2, k_s2]],
    )
    d3_unshared = _FourSubModel(share_sub=False)
    assert load_arch_mod_state(d3_unshared, d3_dir)["loaded_tensors"] == 4
    assert d3_unshared.aux_verifier_head.other1.w is d3_unshared.aux_verifier_head.sub1.w
    assert d3_unshared.aux_verifier_head.sub2.w is d3_unshared.aux_verifier_head.other2.w

    d3_shared = _FourSubModel(share_sub=True)
    d3_snap = _snapshot(d3_shared)
    with pytest.raises(RuntimeError):
        load_arch_mod_state(d3_shared, d3_dir)
    _assert_zero_mutation(d3_shared, d3_snap)

    d3_shared_pretied = _FourSubModel(share_sub=True)
    d3_shared_pretied.aux_verifier_head.other1.w = d3_shared_pretied.aux_verifier_head.sub1.w
    d3_pretied_snap = _snapshot(d3_shared_pretied)
    with pytest.raises(RuntimeError):
        load_arch_mod_state(d3_shared_pretied, d3_dir)
    _assert_zero_mutation(d3_shared_pretied, d3_pretied_snap)

    # 5. Positive control: shared-submodule target with consistent same root loads cleanly.
    val_5 = torch.full((4, 4), 5.0, dtype=torch.float32)
    pos_src = _ThreeSubModel(share_sub=True)
    with torch.no_grad():
        pos_src.aux_verifier_head.other.w.copy_(val_5)
    pos_src.aux_verifier_head.sub1.w = pos_src.aux_verifier_head.other.w
    pos_dir = tmp_path / "shared_pos_control"
    save_arch_mod_state(pos_src, None, pos_dir)
    pos_manifest = json.loads((pos_dir / MANIFEST_FILENAME).read_text(encoding="utf-8"))
    assert pos_manifest["metadata"]["arch_mod_state"]["tied_pairs"] == [
        ["aux_verifier_head.other.w", "aux_verifier_head.sub1.w"],
        ["aux_verifier_head.other.w", "aux_verifier_head.sub2.w"],
    ]

    pos_tgt = _ThreeSubModel(share_sub=True)
    orig_other_w = pos_tgt.aux_verifier_head.other.w
    assert pos_tgt.aux_verifier_head.sub1.w is not orig_other_w
    res_pos = load_arch_mod_state(pos_tgt, pos_dir)
    assert res_pos["loaded_tensors"] == 3
    assert pos_tgt.aux_verifier_head.sub2 is pos_tgt.aux_verifier_head.sub1
    assert pos_tgt.aux_verifier_head.other.w is orig_other_w
    assert pos_tgt.aux_verifier_head.sub1.w is orig_other_w
    assert pos_tgt.aux_verifier_head.sub2.w is orig_other_w
    assert torch.equal(pos_tgt.aux_verifier_head.other.w.detach(), val_5)


def test_arch_mod_state_transposed_and_overlapping_storage_views(tmp_path: Path) -> None:
    """C1-I3-F2 / R2-I3-N1: strided, transposed, overlapping & expanded storage views."""

    def _snapshot(
        model: nn.Module,
    ) -> tuple[dict[str, torch.Tensor], dict[str, int], dict[str, torch.Tensor]]:
        vals = {
            name: p.detach().clone()
            for name, p in model.named_parameters(remove_duplicate=False)
        }
        ptrs = {
            name: int(p.data_ptr())
            for name, p in model.named_parameters(remove_duplicate=False)
        }
        objs: dict[str, torch.Tensor] = dict(model.named_parameters(remove_duplicate=False))
        return vals, ptrs, objs

    def _assert_zero_mutation(
        model: nn.Module,
        snap: tuple[dict[str, torch.Tensor], dict[str, int], dict[str, torch.Tensor]],
    ) -> None:
        snap_vals, snap_ptrs, snap_objs = snap
        cur_params = dict(model.named_parameters(remove_duplicate=False))
        assert set(cur_params.keys()) == set(snap_vals.keys())
        for name, param in cur_params.items():
            assert param is snap_objs[name]
            assert int(param.data_ptr()) == snap_ptrs[name]
            assert torch.equal(param.detach(), snap_vals[name])

    def _make_two_param_model(w_a: nn.Parameter, w_b: nn.Parameter) -> nn.Module:
        model = nn.Module()
        head = nn.Module()
        head._obf_re_rl_aux_verifier_head = True
        head.w_a = w_a
        head.w_b = w_b
        model.aux_verifier_head = head
        return model

    mat = torch.arange(16, dtype=torch.float32).reshape(4, 4) + 1.0
    assert not torch.equal(mat, mat.t())

    # 1. collect_arch_mod_parameters + save_arch_mod_state on transposed view w_b = w_a.data.t().
    src_w_a = nn.Parameter(mat.clone())
    src_w_b = nn.Parameter(src_w_a.data.t())
    assert int(src_w_a.data_ptr()) == int(src_w_b.data_ptr())
    assert src_w_a.stride() == (4, 1)
    assert src_w_b.stride() == (1, 4)
    src_trans = _make_two_param_model(src_w_a, src_w_b)

    collected, aux = collect_arch_mod_parameters(src_trans)
    assert sorted(collected.keys()) == ["aux_verifier_head.w_a", "aux_verifier_head.w_b"]
    assert aux["tied_pairs"] == []

    # Genuine same-stride tie alongside a transposed view is still detected cleanly.
    src_trans.aux_verifier_head.w_c = src_trans.aux_verifier_head.w_a
    _, aux_with_tie = collect_arch_mod_parameters(src_trans)
    assert aux_with_tie["tied_pairs"] == [["aux_verifier_head.w_a", "aux_verifier_head.w_c"]]
    delattr(src_trans.aux_verifier_head, "w_c")

    trans_dir = tmp_path / "transposed_ckpt"
    save_arch_mod_state(src_trans, None, trans_dir)
    trans_manifest = json.loads((trans_dir / MANIFEST_FILENAME).read_text(encoding="utf-8"))
    assert trans_manifest["metadata"]["arch_mod_state"]["tied_pairs"] == []

    tgt_untied = _make_two_param_model(
        nn.Parameter(torch.full((4, 4), 99.0, dtype=torch.float32)),
        nn.Parameter(torch.full((4, 4), -99.0, dtype=torch.float32)),
    )
    res_untied = load_arch_mod_state(tgt_untied, trans_dir)
    assert res_untied["loaded_tensors"] == 2
    assert tgt_untied.aux_verifier_head.w_a is not tgt_untied.aux_verifier_head.w_b
    assert torch.equal(tgt_untied.aux_verifier_head.w_a.detach(), mat)
    assert torch.equal(tgt_untied.aux_verifier_head.w_b.detach(), mat.t())
    assert not torch.equal(tgt_untied.aux_verifier_head.w_b.detach(), mat)

    # 2a. load_arch_mod_state into live transposed view (both differing & identical saved values).
    same_mat_dir = tmp_path / "same_mat_ckpt"
    save_arch_mod_state(
        _make_two_param_model(nn.Parameter(mat.clone()), nn.Parameter(mat.clone())),
        None,
        same_mat_dir,
    )
    live_t_a = nn.Parameter(torch.arange(16, dtype=torch.float32).reshape(4, 4) + 100.0)
    live_t_b = nn.Parameter(live_t_a.data.t())
    live_trans = _make_two_param_model(live_t_a, live_t_b)
    live_trans_snap = _snapshot(live_trans)

    with pytest.raises(RuntimeError):
        load_arch_mod_state(live_trans, trans_dir)
    _assert_zero_mutation(live_trans, live_trans_snap)

    for strict_flag in (True, False):
        with pytest.raises(RuntimeError):
            load_arch_mod_state(live_trans, same_mat_dir, strict_hash=strict_flag)
        _assert_zero_mutation(live_trans, live_trans_snap)

    # 2b. load_arch_mod_state into live overlapping slices buf[:6] / buf[2:] (diff & same values).
    ov_diff_dir = tmp_path / "overlap_diff_ckpt"
    save_arch_mod_state(
        _make_two_param_model(
            nn.Parameter(torch.full((6,), 1.0, dtype=torch.float32)),
            nn.Parameter(torch.full((6,), 2.0, dtype=torch.float32)),
        ),
        None,
        ov_diff_dir,
    )
    ov_same_vec = torch.arange(6, dtype=torch.float32) + 1.0
    ov_same_dir = tmp_path / "overlap_same_ckpt"
    save_arch_mod_state(
        _make_two_param_model(
            nn.Parameter(ov_same_vec.clone()),
            nn.Parameter(ov_same_vec.clone()),
        ),
        None,
        ov_same_dir,
    )
    for ckpt in (ov_diff_dir, ov_same_dir):
        sanity_6 = _make_two_param_model(
            nn.Parameter(torch.zeros(6, dtype=torch.float32)),
            nn.Parameter(torch.zeros(6, dtype=torch.float32)),
        )
        assert load_arch_mod_state(sanity_6, ckpt)["loaded_tensors"] == 2

    ov_buf = torch.arange(8, dtype=torch.float32) + 100.0
    ov_buf_before = ov_buf.clone()
    ov_a = nn.Parameter(ov_buf[:6])
    ov_b = nn.Parameter(ov_buf[2:])
    assert int(ov_a.untyped_storage().data_ptr()) == int(ov_b.untyped_storage().data_ptr())
    assert int(ov_a.data_ptr()) != int(ov_b.data_ptr())
    live_ov = _make_two_param_model(ov_a, ov_b)
    live_ov_snap = _snapshot(live_ov)

    for ckpt in (ov_diff_dir, ov_same_dir):
        with pytest.raises(RuntimeError):
            load_arch_mod_state(live_ov, ckpt)
        _assert_zero_mutation(live_ov, live_ov_snap)
        assert torch.equal(ov_buf, ov_buf_before)

    # 2c. load_arch_mod_state into live 0-stride expanded view (proves pre-mutation guard!).
    exp_base = torch.arange(4, dtype=torch.float32) + 50.0
    live_exp_a = nn.Parameter(torch.full((4, 4), 100.0, dtype=torch.float32))
    live_exp_b = nn.Parameter(exp_base.unsqueeze(0).expand(4, 4))
    assert live_exp_b.stride() == (0, 1)
    live_exp = _make_two_param_model(live_exp_a, live_exp_b)
    live_exp_snap = _snapshot(live_exp)

    with pytest.raises(RuntimeError):
        load_arch_mod_state(live_exp, same_mat_dir)
    _assert_zero_mutation(live_exp, live_exp_snap)

    exp_shared_base = torch.arange(4, dtype=torch.float32) + 70.0
    live_exp_pair = _make_two_param_model(
        nn.Parameter(exp_shared_base.unsqueeze(0).expand(4, 4)),
        nn.Parameter(exp_shared_base.unsqueeze(1).expand(4, 4)),
    )
    live_exp_pair_snap = _snapshot(live_exp_pair)
    with pytest.raises(RuntimeError):
        load_arch_mod_state(live_exp_pair, same_mat_dir)
    _assert_zero_mutation(live_exp_pair, live_exp_pair_snap)

    # 2d. Positive-stride internal memory overlap (as_strided((3, 3), (1, 1))) fails closed pre-mutation.
    pos_ov_dir = tmp_path / "pos_stride_ov_ckpt"
    mat3 = torch.arange(9, dtype=torch.float32).reshape(3, 3) + 1.0
    save_arch_mod_state(
        _make_two_param_model(nn.Parameter(mat3.clone()), nn.Parameter(mat3.clone())),
        None,
        pos_ov_dir,
    )
    pos_ov_buf = torch.arange(5, dtype=torch.float32) + 50.0
    live_pos_ov = _make_two_param_model(
        nn.Parameter(torch.full((3, 3), 100.0, dtype=torch.float32)),
        nn.Parameter(pos_ov_buf.as_strided((3, 3), (1, 1))),
    )
    assert live_pos_ov.aux_verifier_head.w_b.stride() == (1, 1)
    live_pos_ov_snap = _snapshot(live_pos_ov)
    with pytest.raises(RuntimeError):
        load_arch_mod_state(live_pos_ov, pos_ov_dir)
    _assert_zero_mutation(live_pos_ov, live_pos_ov_snap)

    # 3. Positive control: disjoint slices buf[:4] & buf[4:] of the same storage roundtrip cleanly.
    src_disjoint_buf = torch.arange(8, dtype=torch.float32) + 1.0
    src_disjoint = _make_two_param_model(
        nn.Parameter(src_disjoint_buf[:4]),
        nn.Parameter(src_disjoint_buf[4:]),
    )
    assert collect_arch_mod_parameters(src_disjoint)[1]["tied_pairs"] == []
    disjoint_dir = tmp_path / "disjoint_slices_ckpt"
    save_arch_mod_state(src_disjoint, None, disjoint_dir)

    tgt_disjoint_buf = torch.full((8,), -1.0, dtype=torch.float32)
    tgt_d_a = nn.Parameter(tgt_disjoint_buf[:4])
    tgt_d_b = nn.Parameter(tgt_disjoint_buf[4:])
    assert int(tgt_d_a.untyped_storage().data_ptr()) == int(tgt_d_b.untyped_storage().data_ptr())
    assert int(tgt_d_a.data_ptr()) != int(tgt_d_b.data_ptr())
    tgt_disjoint = _make_two_param_model(tgt_d_a, tgt_d_b)

    res_disjoint = load_arch_mod_state(tgt_disjoint, disjoint_dir)
    assert res_disjoint["loaded_tensors"] == 2
    assert torch.equal(tgt_disjoint.aux_verifier_head.w_a.detach(), src_disjoint_buf[:4])
    assert torch.equal(tgt_disjoint.aux_verifier_head.w_b.detach(), src_disjoint_buf[4:])
    assert torch.equal(tgt_disjoint_buf, src_disjoint_buf)

    # 4. export_vllm_merged_checkpoint preserves transposed w_b as M.T (fair_cast=False & True).
    export_model = nn.Module()
    export_model.w_a = nn.Parameter(mat.clone())
    export_model.w_b = nn.Parameter(export_model.w_a.data.t())
    export_model.w_tie_1 = nn.Parameter(mat.clone() + 0.123456)
    export_model.w_tie_2 = export_model.w_tie_1

    exp_fp32_dir = tmp_path / "export_transposed_fp32"
    export_vllm_merged_checkpoint(
        export_model, None, exp_fp32_dir, fair_cast=False, emit_auto_map=False
    )
    sd_fp32 = torch.load(exp_fp32_dir / "pytorch_model.bin", map_location="cpu", weights_only=True)
    assert sd_fp32["w_a"].dtype == torch.float32
    assert sd_fp32["w_b"].dtype == torch.float32
    assert torch.equal(sd_fp32["w_a"], mat)
    assert torch.equal(sd_fp32["w_b"], mat.t())
    assert not torch.equal(sd_fp32["w_b"], mat)
    assert torch.equal(sd_fp32["w_tie_1"], sd_fp32["w_tie_2"])

    exp_bf16_dir = tmp_path / "export_transposed_bf16"
    export_vllm_merged_checkpoint(
        export_model,
        None,
        exp_bf16_dir,
        fair_cast=True,
        fair_cast_seed=42,
        emit_auto_map=False,
    )
    sd_bf16 = torch.load(exp_bf16_dir / "pytorch_model.bin", map_location="cpu", weights_only=True)
    assert sd_bf16["w_a"].dtype == torch.bfloat16
    assert sd_bf16["w_b"].dtype == torch.bfloat16
    assert torch.equal(sd_bf16["w_a"], mat.to(torch.bfloat16))
    assert torch.equal(sd_bf16["w_b"], mat.t().to(torch.bfloat16))
    assert not torch.equal(sd_bf16["w_b"], mat.to(torch.bfloat16))
    assert torch.equal(sd_bf16["w_tie_1"], sd_bf16["w_tie_2"])


def test_arch_mod_state_meta_device_and_non_parameter_root_guard(tmp_path: Path) -> None:
    """R2-I3-N2 (meta-device collect & load guard) + R2-I3-N3 (non-Parameter root_param guard)."""

    # 1. R2-I3-N2: collect_arch_mod_parameters on meta-device parameters (data_ptr() == 0).
    class _ThreeParamMetaModel(nn.Module):
        def __init__(self, *, device: str) -> None:
            super().__init__()
            head = nn.Module()
            head._obf_re_rl_aux_verifier_head = True
            head.w_a = nn.Parameter(torch.empty((4, 4), dtype=torch.float32, device=device))
            head.w_b = nn.Parameter(torch.empty((4, 4), dtype=torch.float32, device=device))
            head.w_c = nn.Parameter(torch.empty((4, 4), dtype=torch.float32, device=device))
            self.aux_verifier_head = head

    meta_model = _ThreeParamMetaModel(device="meta")
    assert meta_model.aux_verifier_head.w_a.device.type == "meta"
    assert int(meta_model.aux_verifier_head.w_a.data_ptr()) == 0
    assert int(meta_model.aux_verifier_head.w_b.data_ptr()) == 0
    assert int(meta_model.aux_verifier_head.w_c.data_ptr()) == 0

    meta_collected, meta_aux = collect_arch_mod_parameters(meta_model)
    assert sorted(meta_collected.keys()) == [
        "aux_verifier_head.w_a",
        "aux_verifier_head.w_b",
        "aux_verifier_head.w_c",
    ]
    assert meta_aux["tied_pairs"] == []

    meta_model.aux_verifier_head.w_c = meta_model.aux_verifier_head.w_b
    _, meta_tied_aux = collect_arch_mod_parameters(meta_model)
    assert meta_tied_aux["tied_pairs"] == [["aux_verifier_head.w_b", "aux_verifier_head.w_c"]]

    # 2. meta-device target in load_arch_mod_state fails closed without mutating ties or CPU params.
    cpu_src = _ThreeParamMetaModel(device="cpu")
    with torch.no_grad():
        cpu_src.aux_verifier_head.w_a.fill_(1.0)
        cpu_src.aux_verifier_head.w_b.fill_(2.0)
    cpu_src.aux_verifier_head.w_c = cpu_src.aux_verifier_head.w_b
    cpu_tied_dir = tmp_path / "cpu_tied_for_meta"
    save_arch_mod_state(cpu_src, None, cpu_tied_dir)

    # Sanity: same checkpoint loads cleanly into an untied CPU target.
    cpu_tgt = _ThreeParamMetaModel(device="cpu")
    assert load_arch_mod_state(cpu_tgt, cpu_tied_dir)["loaded_tensors"] == 3
    assert cpu_tgt.aux_verifier_head.w_b is cpu_tgt.aux_verifier_head.w_c

    meta_tgt = _ThreeParamMetaModel(device="meta")
    orig_meta_a = meta_tgt.aux_verifier_head.w_a
    orig_meta_b = meta_tgt.aux_verifier_head.w_b
    orig_meta_c = meta_tgt.aux_verifier_head.w_c
    with pytest.raises(RuntimeError):
        load_arch_mod_state(meta_tgt, cpu_tied_dir)
    assert meta_tgt.aux_verifier_head.w_a is orig_meta_a
    assert meta_tgt.aux_verifier_head.w_b is orig_meta_b
    assert meta_tgt.aux_verifier_head.w_c is orig_meta_c
    assert meta_tgt.aux_verifier_head.w_b is not meta_tgt.aux_verifier_head.w_c

    # Mixed CPU + meta target with untied checkpoint must also fail before copying into CPU w_a.
    cpu_untied_src = _ThreeParamMetaModel(device="cpu")
    with torch.no_grad():
        cpu_untied_src.aux_verifier_head.w_a.fill_(3.0)
        cpu_untied_src.aux_verifier_head.w_b.fill_(4.0)
        cpu_untied_src.aux_verifier_head.w_c.fill_(5.0)
    cpu_untied_dir = tmp_path / "cpu_untied_for_mixed_meta"
    save_arch_mod_state(cpu_untied_src, None, cpu_untied_dir)

    mixed_meta_tgt = _ThreeParamMetaModel(device="cpu")
    with torch.no_grad():
        mixed_meta_tgt.aux_verifier_head.w_a.fill_(100.0)
    mixed_meta_tgt.aux_verifier_head.w_b = nn.Parameter(
        torch.empty((4, 4), dtype=torch.float32, device="meta")
    )
    mixed_cpu_a_before = mixed_meta_tgt.aux_verifier_head.w_a.detach().clone()
    with pytest.raises(RuntimeError):
        load_arch_mod_state(mixed_meta_tgt, cpu_untied_dir)
    assert torch.equal(mixed_meta_tgt.aux_verifier_head.w_a.detach(), mixed_cpu_a_before)

    # 3. R2-I3-N3: Non-nn.Parameter root_param in retie_ops raises RuntimeError (not TypeError)
    # with zero mutation (pair 1 stays untied and all tensors stay untouched).
    class _FourParamCleanModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            head = nn.Module()
            head._obf_re_rl_aux_verifier_head = True
            head.w_a = nn.Parameter(torch.full((4, 4), 1.0, dtype=torch.float32))
            head.w_b = nn.Parameter(torch.full((4, 4), 1.0, dtype=torch.float32))
            head.w_c = nn.Parameter(torch.full((4, 4), 2.0, dtype=torch.float32))
            head.w_d = nn.Parameter(torch.full((4, 4), 2.0, dtype=torch.float32))
            self.aux_verifier_head = head

    four_src = _FourParamCleanModel()
    four_src.aux_verifier_head.w_b = four_src.aux_verifier_head.w_a
    four_src.aux_verifier_head.w_d = four_src.aux_verifier_head.w_c
    four_tied_dir = tmp_path / "four_tied_for_non_param_root"
    save_arch_mod_state(four_src, None, four_tied_dir)
    four_manifest = json.loads((four_tied_dir / MANIFEST_FILENAME).read_text(encoding="utf-8"))
    assert four_manifest["metadata"]["arch_mod_state"]["tied_pairs"] == [
        ["aux_verifier_head.w_a", "aux_verifier_head.w_b"],
        ["aux_verifier_head.w_c", "aux_verifier_head.w_d"],
    ]

    # Sanity: same checkpoint loads cleanly into a normal untied 4-parameter model.
    four_clean_tgt = _FourParamCleanModel()
    assert load_arch_mod_state(four_clean_tgt, four_tied_dir)["loaded_tensors"] == 4
    assert four_clean_tgt.aux_verifier_head.w_a is four_clean_tgt.aux_verifier_head.w_b
    assert four_clean_tgt.aux_verifier_head.w_c is four_clean_tgt.aux_verifier_head.w_d

    class _NonParamRootSub(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self._obf_re_rl_aux_verifier_head = True
            self.w_a = nn.Parameter(torch.full((4, 4), 10.0, dtype=torch.float32))
            self.w_b = nn.Parameter(torch.full((4, 4), 20.0, dtype=torch.float32))
            self.register_buffer("w_c", torch.full((4, 4), 30.0, dtype=torch.float32))
            self.w_d = nn.Parameter(torch.full((4, 4), 40.0, dtype=torch.float32))

    class _NonParamRootModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.aux_verifier_head = _NonParamRootSub()

        def named_parameters(
            self,
            prefix: str = "",
            recurse: bool = True,
            remove_duplicate: bool = True,
        ) -> Iterator[tuple[str, Any]]:
            yield from super().named_parameters(
                prefix=prefix,
                recurse=recurse,
                remove_duplicate=remove_duplicate,
            )
            full_name = f"{prefix}aux_verifier_head.w_c"
            yield full_name, self.aux_verifier_head.w_c

    non_param_model = _NonParamRootModel()
    assert not isinstance(non_param_model.aux_verifier_head.w_c, nn.Parameter)
    assert isinstance(non_param_model.aux_verifier_head.w_c, torch.Tensor)
    np_vals = {
        name: t.detach().clone()
        for name, t in non_param_model.named_parameters(remove_duplicate=False)
    }
    np_ptrs = {
        name: int(t.data_ptr())
        for name, t in non_param_model.named_parameters(remove_duplicate=False)
    }
    np_objs: dict[str, torch.Tensor] = dict(
        non_param_model.named_parameters(remove_duplicate=False)
    )

    with pytest.raises(RuntimeError):
        load_arch_mod_state(non_param_model, four_tied_dir)

    assert non_param_model.aux_verifier_head.w_a is not non_param_model.aux_verifier_head.w_b
    cur_np = dict(non_param_model.named_parameters(remove_duplicate=False))
    assert set(cur_np.keys()) == set(np_vals.keys())
    for name, tensor in cur_np.items():
        assert tensor is np_objs[name]
        assert int(tensor.data_ptr()) == np_ptrs[name]
        assert torch.equal(tensor.detach(), np_vals[name])
