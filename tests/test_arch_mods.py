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

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

import obf_re_rl.cloud  # noqa: F401 - ensures ARCH_MOD_REGISTRY plugins register
from obf_re_rl.cloud.arch_mods import (
    DEFAULT_RE_SPECIAL_TOKENS,
    ArchModManifest,
    apply_arch_mods,
    load_arch_mod_manifest,
    save_arch_mod_manifest,
)
from obf_re_rl.protocol import ArchModSpec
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
