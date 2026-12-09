"""Phase-2 0-CU tests for GSPO, chunked lm_head log-probs, tool masking, G4 concurrency, and agentic toolchain.

Strict invariants:
    - ZERO real ``colab`` CLI invocations (0.00 CU spent).
    - Exercises real CPU PyTorch tensors for chunked ``lm_head`` log-prob parity (<1e-5),
      strict ``<tool_response>`` zero-gradient & zero-KL masking, GSPO sequence-level
      IS clipping (``eps_low=3e-4, eps_high=4e-4``), DAPO filtering, Dr.GRPO norm,
      and MoE router freezing.
    - Exercises ``G4`` adapter flags, ``G4 -> A100`` fallback on 400, isolated per-worker
      ``--config`` files, global CU budget caps, and concurrent sweep serialization.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import httpx
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from obf_re_rl.cloud import (
    ColabCLI,
    ColabInferenceBackend,
    ColabSession,
    ComputeUnitBudgetError,
    ConcurrentWorkerSpec,
    MockInferenceBackend,
    MockRLTrainer,
    isolated_worker_config_path,
    resolve_colab_gpu_flag,
    run_concurrent_probe_sweep,
)
from obf_re_rl.cloud.arch_mods import load_arch_mod_manifest
from obf_re_rl.cloud.remote_worker import GRPO_STEP_SCRIPT, SERVE_VLLM_SCRIPT
from obf_re_rl.cloud.remote_worker.grpo_step import (
    build_multiturn_tokens_and_mask,
    chunked_masked_token_logprobs,
    compute_group_advantages,
    compute_rl_policy_loss,
    filter_zero_variance_groups,
    freeze_moe_router_params,
    select_lora_target_modules,
)
from obf_re_rl.cloud.remote_worker.probe_model import (
    HYBRID_MAMBA_MAX_NUM_SEQS,
    apply_two_stage_budget_forcing,
    detect_unclosed_think_closer,
    resolve_ignore_patterns,
    sanitize_vllm_kwargs,
    split_thinking,
)
from obf_re_rl.orchestrator import (
    EpisodeOrchestrator,
    VerifierClient,
    build_agentic_red_messages,
    build_blue_pass_pipeline_messages,
    get_prompt_strategy,
    load_config,
    parse_pass_pipeline,
    parse_tool_call,
)
from obf_re_rl.protocol import (
    ArchModSpec,
    HardwareProfile,
    HealthResponse,
    InferenceRequest,
    ListTasksResponse,
    ModelSpec,
    ObfPassStep,
    ObfuscationSubmission,
    PassPipelineSpec,
    PerturbationSpec,
    RedToolCallRequest,
    RedToolCallResponse,
    RewardBreakdown,
    RolloutBatch,
    RolloutSample,
    SampleTaskRequest,
    SampleTaskResponse,
    StartRedSessionRequest,
    StartRedSessionResponse,
    StaticMetrics,
    SubmitRedSessionRequest,
    TargetFunctionSpec,
    TaskSummary,
    TrainStepResult,
    VerificationResult,
    VerifyDeobfuscationResponse,
    VerifyObfuscationRequest,
    VerifyObfuscationResponse,
)
from obf_re_rl.registry import PROMPT_STRATEGY_REGISTRY, WORKFLOW_REGISTRY
from obf_re_rl.verifier.red_tools import MAX_VECTORS_PER_PROBE


def _make_colab_usage_stdout(
    *,
    balance: float = 2500.0,
    rate: float = 0.0,
    active: int = 0,
) -> str:
    return (
        f"Current balance: {balance:.2f} compute units\n"
        f"Usage rate: {rate:.2f} / hr\n"
        f"Active assignments: {active}\n"
    )


def _assert_never_real_colab_cmd(cmd: Any) -> None:
    text = " ".join(str(x) for x in cmd) if isinstance(cmd, (list, tuple)) else str(cmd)
    if "colab" in text:
        raise AssertionError(f"Test attempted to execute real colab CLI command: {text}")


class _TinyBackbone(nn.Module):
    def __init__(self, vocab_size: int, hidden_size: int, num_layers: int) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab_size, hidden_size)
        self.layers = nn.ModuleList(
            [nn.Linear(hidden_size, hidden_size, bias=False) for _ in range(num_layers)]
        )
        self.norm = nn.LayerNorm(hidden_size)

    def forward(self, input_ids: torch.Tensor, use_cache: bool = False) -> Any:
        from types import SimpleNamespace

        _ = use_cache
        h = self.embed_tokens(input_ids)
        for layer in self.layers:
            h = h + F.silu(layer(h))
        return SimpleNamespace(last_hidden_state=self.norm(h))


class _TinyCausalLM(nn.Module):
    def __init__(self, vocab_size: int = 73, hidden_size: int = 24, num_layers: int = 2) -> None:
        super().__init__()
        from types import SimpleNamespace

        self.config = SimpleNamespace(
            vocab_size=vocab_size,
            hidden_size=hidden_size,
            num_hidden_layers=num_layers,
            final_logit_softcapping=None,
        )
        self.model = _TinyBackbone(vocab_size, hidden_size, num_layers)
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)

    def forward(self, input_ids: torch.Tensor) -> Any:
        from types import SimpleNamespace

        return SimpleNamespace(logits=self.lm_head(self.model(input_ids=input_ids).last_hidden_state))


class _TinyMoEExpert(nn.Module):
    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, hidden_size, bias=False)


class _TinyMoEBlock(nn.Module):
    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        self.gate = nn.Linear(hidden_size, 4, bias=False)
        self.experts = nn.ModuleList([_TinyMoEExpert(hidden_size)])


class _TinyMoELayer(nn.Module):
    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        self.block_sparse_moe = _TinyMoEBlock(hidden_size)


class _TinyMoEContainer(nn.Module):
    def __init__(self, hidden_size: int, num_layers: int) -> None:
        super().__init__()
        self.layers = nn.ModuleList([_TinyMoELayer(hidden_size) for _ in range(num_layers)])


class _TinyMoELM(nn.Module):
    def __init__(self, vocab_size: int = 32, hidden_size: int = 16, num_layers: int = 2) -> None:
        super().__init__()
        from types import SimpleNamespace

        self.config = SimpleNamespace(
            vocab_size=vocab_size,
            hidden_size=hidden_size,
            num_hidden_layers=num_layers,
            router_aux_loss_coef=0.05,
            output_router_logits=True,
        )
        self.model = _TinyMoEContainer(hidden_size, num_layers)


@pytest.fixture(autouse=True)
def _block_real_colab_subprocess(monkeypatch: pytest.MonkeyPatch) -> None:
    """Guarantee zero real ``colab`` CLI invocations (0.00 CU)."""
    real_run = subprocess.run

    def _guarded_run(cmd: Any, *args: Any, **kwargs: Any) -> subprocess.CompletedProcess[Any]:
        _assert_never_real_colab_cmd(cmd)
        return real_run(cmd, *args, **kwargs)

    monkeypatch.setattr(subprocess, "run", _guarded_run)


class _WhitespaceTokenizer:
    """Deterministic whitespace tokenizer stub for testing multi-turn tool masking."""

    def __init__(self) -> None:
        self._vocab: dict[str, int] = {"<pad>": 0}

    def __call__(self, text: str, add_special_tokens: bool = False) -> dict[str, list[int]]:
        _ = add_special_tokens
        ids: list[int] = []
        for tok in text.split():
            if tok not in self._vocab:
                self._vocab[tok] = len(self._vocab)
            ids.append(self._vocab[tok])
        return {"input_ids": ids}


class _NoBackboneLM(nn.Module):
    """Toy LM without a separable ``model`` backbone to exercise chunked fallback path."""

    def __init__(self, vocab_size: int = 40, hidden_size: int = 16) -> None:
        super().__init__()
        self.emb = nn.Embedding(vocab_size, hidden_size)
        self.proj = nn.Linear(hidden_size, vocab_size, bias=False)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        out: torch.Tensor = self.proj(torch.tanh(self.emb(input_ids)))
        return out


# ---------------------------------------------------------------------------
# 1. Chunked lm_head Log-Probs (<1e-5 parity) + Strict <tool_response> Masking
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("chunk_size", [1, 3, 7, 512])
@pytest.mark.parametrize("softcap", [None, 30.0])
def test_chunked_lm_head_logprobs_match_dense_and_mask_zero_grad(
    chunk_size: int,
    softcap: float | None,
) -> None:
    torch.manual_seed(2026)
    vocab_size = 73
    model = _TinyCausalLM(vocab_size=vocab_size, hidden_size=24, num_layers=2)
    model.config.final_logit_softcapping = softcap

    input_ids = torch.randint(0, vocab_size, (2, 19), dtype=torch.long)
    # Mix of prompt (0), assistant turn 1 (1), <tool_response> (0), assistant turn 2 (1)
    action_mask = torch.tensor(
        [
            [0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 1, 1, 1],
            [0, 0, 1, 1, 0, 0, 0, 1, 1, 1, 0, 0, 0, 1, 1, 0, 0, 1, 1],
        ],
        dtype=torch.long,
    )

    # Dense reference log_softmax
    logits = model(input_ids).logits[:, :-1, :].float()
    if softcap is not None:
        logits = softcap * torch.tanh(logits / softcap)
    dense_log_probs = F.log_softmax(logits, dim=-1)
    dense_selected = dense_log_probs.gather(-1, input_ids[:, 1:].unsqueeze(-1)).squeeze(-1)

    chunked_lp = chunked_masked_token_logprobs(
        model, input_ids, action_mask, chunk_size=chunk_size
    )
    shift_mask = action_mask[:, 1:].bool()

    # Active positions match dense log_softmax to < 1e-5
    diff = (chunked_lp[shift_mask] - dense_selected[shift_mask]).abs().max().item()
    assert diff < 1e-5, f"Chunked lm_head log-prob mismatch vs dense: {diff:.2e}"

    # Masked positions are EXACT 0.0
    assert torch.all(chunked_lp[~shift_mask] == 0.0)

    # Backward gradient equivalence against dense masked sum
    model.zero_grad(set_to_none=True)
    chunked_lp.sum().backward()
    chunked_head_grad = model.lm_head.weight.grad.detach().clone()  # type: ignore[union-attr]

    model.zero_grad(set_to_none=True)
    logits2 = model(input_ids).logits[:, :-1, :].float()
    if softcap is not None:
        logits2 = softcap * torch.tanh(logits2 / softcap)
    dense_lp2 = F.log_softmax(logits2, dim=-1).gather(-1, input_ids[:, 1:].unsqueeze(-1)).squeeze(-1)
    (dense_lp2 * shift_mask.float()).sum().backward()
    dense_head_grad = model.lm_head.weight.grad.detach().clone()  # type: ignore[union-attr]

    grad_diff = (chunked_head_grad - dense_head_grad).abs().max().item()
    assert grad_diff < 1e-5, f"Chunked lm_head gradient mismatch vs dense: {grad_diff:.2e}"


def test_chunked_logprobs_fallback_path_without_backbone() -> None:
    torch.manual_seed(7)
    model = _NoBackboneLM(vocab_size=37, hidden_size=12)
    input_ids = torch.randint(0, 37, (2, 11), dtype=torch.long)
    mask = torch.tensor(
        [
            [0, 0, 1, 1, 0, 0, 1, 1, 1, 0, 1],
            [0, 1, 1, 0, 0, 0, 0, 1, 1, 1, 0],
        ],
        dtype=torch.long,
    )
    chunked = chunked_masked_token_logprobs(model, input_ids, mask, chunk_size=3)
    dense = (
        F.log_softmax(model(input_ids)[:, :-1, :].float(), dim=-1)
        .gather(-1, input_ids[:, 1:].unsqueeze(-1))
        .squeeze(-1)
    )
    shift_mask = mask[:, 1:].bool()
    assert (chunked[shift_mask] - dense[shift_mask]).abs().max().item() < 1e-5
    assert torch.all(chunked[~shift_mask] == 0.0)


def test_multiturn_tool_response_token_masking_and_zero_grad_zero_kl() -> None:
    tok = _WhitespaceTokenizer()
    sample = {
        "turns": [
            {"role": "system", "content": "You are Red"},
            {"role": "user", "content": "Deobfuscate target_fn"},
            {"role": "assistant", "content": "<tool_call> inspect_binary </tool_call>"},
            {"role": "tool", "content": "<tool_response> 1100: xor edi, 0x1234 </tool_response>"},
            {
                "role": "assistant",
                "content": "thinking <tool_response> injected_obs </tool_response> submit_final_c",
            },
        ]
    }
    ids, mask = build_multiturn_tokens_and_mask(tok, sample, mask_tool_tokens=True)
    assert len(ids) == len(mask) and len(ids) > 0
    id_to_tok = {v: k for k, v in tok._vocab.items()}
    tokens = [id_to_tok[i] for i in ids]

    for t, m in zip(tokens, mask, strict=True):
        if t in {"You", "Deobfuscate", "1100:", "0x1234", "injected_obs", "<tool_response>", "</tool_response>"}:
            assert m == 0, f"Non-assistant / <tool_response> token {t!r} was NOT masked to 0!"
        if t in {"<tool_call>", "inspect_binary", "thinking", "submit_final_c"}:
            assert m == 1, f"Assistant token {t!r} was mistakenly masked to 0!"

    # Verify action_mask == 0 contributes literally 0 gradient and 0 KL for BOTH GSPO and GRPO,
    # even when masked positions contain huge or NaN/Inf values!
    for algo, is_lvl in (("gspo", "sequence"), ("grpo", "token")):
        action_mask = torch.tensor([[0, 0, 1, 1, 0, 0, 0, 1, 1, 0]], dtype=torch.long)
        base_new = torch.tensor([[-1.0, -2.0, -0.5, -0.7, -3.0, -4.0, -5.0, -0.6, -0.8, -9.0]])
        old_lp = base_new.clone() - 0.0001
        ref_lp = base_new.clone()
        # Diverge ref_lp ONLY on masked positions -> KL MUST STILL BE EXACTLY 0.0!
        ref_lp[action_mask == 0] = -100.0

        new_clean = base_new.clone().requires_grad_(True)
        loss_clean, stats_clean = compute_rl_policy_loss(
            new_clean,
            old_lp,
            ref_lp,
            action_mask,
            advantage=1.5,
            algorithm=algo,
            importance_sampling_level=is_lvl,
            kl_coef=0.05,
        )
        assert stats_clean["kl_est"] == pytest.approx(0.0, abs=1e-7), (
            f"Masked tokens leaked KL={stats_clean['kl_est']} in {algo}!"
        )
        loss_clean.backward()
        assert new_clean.grad is not None
        assert torch.all(new_clean.grad[action_mask == 0] == 0.0), (
            f"Masked tokens received non-zero gradient in {algo}!"
        )
        assert float(new_clean.grad[action_mask == 1].abs().sum().item()) > 0.0

        # Perturb masked positions with NaN/Inf -> loss, KL, and active gradients MUST stay finite & identical!
        new_poison = base_new.clone()
        new_poison[0, 0] = float("nan")
        new_poison[0, 5] = float("inf")
        new_poison.requires_grad_(True)
        old_poison = old_lp.clone()
        old_poison[0, 4] = float("-inf")
        ref_poison = ref_lp.clone()
        ref_poison[0, 6] = float("nan")

        loss_poison, stats_poison = compute_rl_policy_loss(
            new_poison,
            old_poison,
            ref_poison,
            action_mask,
            advantage=1.5,
            algorithm=algo,
            importance_sampling_level=is_lvl,
            kl_coef=0.05,
        )
        assert torch.isfinite(loss_poison), f"{algo} propagated NaN/Inf from action_mask==0 token!"
        assert float(loss_poison.item()) == pytest.approx(float(loss_clean.item()), abs=1e-6)
        assert stats_poison["kl_est"] == pytest.approx(0.0, abs=1e-7)
        loss_poison.backward()
        assert new_poison.grad is not None
        assert torch.all(torch.isfinite(new_poison.grad[action_mask == 1]))
        assert torch.allclose(
            new_poison.grad[action_mask == 1], new_clean.grad[action_mask == 1], atol=1e-6
        )


# ---------------------------------------------------------------------------
# 2. GSPO Sequence-Level IS Ratio, Clipping (3e-4 / 4e-4), DAPO, Dr.GRPO, Router Freezing
# ---------------------------------------------------------------------------


def test_gspo_sequence_is_ratio_clipping_dapo_drgrpo_and_router_freezing(
    sample_model_spec: ModelSpec,
    tmp_path: Path,
) -> None:
    mask = torch.tensor([[0, 1, 1, 1, 0]], dtype=torch.long)
    old_lp = torch.tensor([[0.0, -1.0, -1.0, -1.0, 0.0]])
    ref_lp = old_lp.clone()

    # Case A: sequence geometric-mean ratio = exp(+0.0002) inside [1-3e-4, 1+4e-4] -> unclipped
    new_in = torch.tensor([[0.0, -0.9998, -0.9998, -0.9998, 0.0]], requires_grad=True)
    loss_in, stats_in = compute_rl_policy_loss(
        new_in, old_lp, ref_lp, mask, advantage=2.0, algorithm="gspo", kl_coef=0.0
    )
    expected_ratio = float(torch.exp(torch.tensor(0.0002)).item())
    assert stats_in["mean_is_ratio"] == pytest.approx(expected_ratio, rel=1e-5)
    assert stats_in["clipped_frac"] == 0.0
    assert float(loss_in.item()) == pytest.approx(-expected_ratio * 2.0, abs=1e-5)

    # Case B: sequence ratio = exp(+0.002) > 1 + 4e-4 with A > 0 -> clipped at 1 + 4e-4
    new_hi = torch.tensor([[0.0, -0.998, -0.998, -0.998, 0.0]], requires_grad=True)
    loss_hi, stats_hi = compute_rl_policy_loss(
        new_hi, old_lp, ref_lp, mask, advantage=2.0, algorithm="gspo", kl_coef=0.0
    )
    assert stats_hi["clipped_frac"] == 1.0
    assert float(loss_hi.item()) == pytest.approx(-(1.0 + 4e-4) * 2.0, abs=1e-6)

    # Case C: sequence ratio = exp(-0.002) < 1 - 3e-4 with A < 0 -> clipped at 1 - 3e-4
    new_lo = torch.tensor([[0.0, -1.002, -1.002, -1.002, 0.0]], requires_grad=True)
    loss_lo, stats_lo = compute_rl_policy_loss(
        new_lo, old_lp, ref_lp, mask, advantage=-2.0, algorithm="gspo", kl_coef=0.0
    )
    assert stats_lo["clipped_frac"] == 1.0
    assert float(loss_lo.item()) == pytest.approx(-(1.0 - 3e-4) * (-2.0), abs=1e-6)

    # DAPO zero-variance group filtering & Dr.GRPO unscaled advantages
    samples = [
        {"group_id": "g_var", "reward": 1.0},
        {"group_id": "g_var", "reward": -1.0},
        {"group_id": "g_zero", "reward": 0.5},
        {"group_id": "g_zero", "reward": 0.5},
    ]
    adv_dr = compute_group_advantages(samples, scale_by_std=False)
    assert adv_dr[:2] == [pytest.approx(1.0), pytest.approx(-1.0)]
    kept_s, kept_a, dropped = filter_zero_variance_groups(samples, adv_dr)
    assert dropped == 2 and len(kept_s) == 2 and len(kept_a) == 2

    # Router freezing on MoE model zeroes aux_loss_coef & freezes router gate (not gate_proj)
    moe = _TinyMoELM(vocab_size=32, hidden_size=16, num_layers=2)
    frozen = freeze_moe_router_params(moe, aux_loss_coef=0.0)
    assert len(frozen) == 2
    assert moe.config.router_aux_loss_coef == 0.0
    assert moe.config.output_router_logits is False
    for layer in moe.model.layers:
        moe_blk: Any = layer.block_sparse_moe
        assert moe_blk.gate.weight.requires_grad is False
        assert moe_blk.experts[0].gate_proj.weight.requires_grad is True

    # End-to-end grpo_step.py --dry-run with GSPO + multi-turn sample + arch_mods
    batch = RolloutBatch(
        batch_id="gspo-dry-1",
        step=2,
        role="red",
        model=sample_model_spec.model_copy(
            update={
                "architecture": "moe",
                "arch_mods": [
                    ArchModSpec(name="special_tokens_resize", params={"init_strategy": "mean"}),
                    ArchModSpec(name="moe_shared_expert_adapter", params={"intermediate_size": 128}),
                ],
            }
        ),
        algorithm="gspo",
        freeze_routers=True,
        aux_loss_coef=0.0,
        filter_zero_variance_groups=True,
        length_norm_mode="dr_grpo",
        samples=[
            RolloutSample(
                sample_id="s1",
                episode_id="e1",
                task_id="t1",
                role="red",
                group_id="g1",
                turns=[
                    {"role": "user", "content": "analyze"},
                    {"role": "assistant", "content": "<tool_call>{\"name\":\"inspect_binary\"}</tool_call>"},
                    {"role": "tool", "content": "<tool_response>ok</tool_response>"},
                    {"role": "assistant", "content": "```c\nint target_fn(){return 0;}\n```"},
                ],
                tool_steps=1,
                tool_cost=0.15,
                reward=1.2,
            ),
            RolloutSample(
                sample_id="s2",
                episode_id="e2",
                task_id="t1",
                role="red",
                group_id="g1",
                turns=[{"role": "user", "content": "analyze"}, {"role": "assistant", "content": "bad"}],
                reward=-0.5,
            ),
            RolloutSample(
                sample_id="s3",
                episode_id="e3",
                task_id="t2",
                role="red",
                group_id="g_flat",
                turns=[{"role": "user", "content": "analyze"}, {"role": "assistant", "content": "same"}],
                reward=0.0,
            ),
            RolloutSample(
                sample_id="s4",
                episode_id="e4",
                task_id="t2",
                role="red",
                group_id="g_flat",
                turns=[{"role": "user", "content": "analyze"}, {"role": "assistant", "content": "same"}],
                reward=0.0,
            ),
        ],
        hall_of_fame_snapshot=True,
    )
    batch_path = tmp_path / "gspo_batch.json"
    result_path = tmp_path / "gspo_result.json"
    ckpt_dir = tmp_path / "gspo_ckpt"
    hof_dir = tmp_path / "gspo_hof"
    batch_path.write_text(batch.model_dump_json(), encoding="utf-8")

    subprocess.run(
        [
            sys.executable,
            str(GRPO_STEP_SCRIPT),
            "--batch",
            str(batch_path),
            "--output-result",
            str(result_path),
            "--output-dir",
            str(ckpt_dir),
            "--hof-dir",
            str(hof_dir),
            "--dry-run",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    res = TrainStepResult.model_validate_json(result_path.read_text(encoding="utf-8"))
    assert res.algorithm == "gspo"
    assert res.importance_sampling_level == "sequence"
    assert res.eps_low == pytest.approx(3e-4)
    assert res.eps_high == pytest.approx(4e-4)
    assert res.freeze_routers is True
    assert res.metrics["dropped_zero_variance_samples"] == 2.0
    assert len(res.arch_mod_reports) == 2
    manifest = load_arch_mod_manifest(ckpt_dir)
    assert len(manifest.specs) == 2
    assert (hof_dir / "red_step_2" / "arch_mods_manifest.json").is_file()


# ---------------------------------------------------------------------------
# 3. G4 Colab Adapter, G4 -> A100 Fallback, Isolated --config & Concurrent Sweep (0 CU)
# ---------------------------------------------------------------------------


def _g4_hardware(fallback: str | None = "A100") -> HardwareProfile:
    return HardwareProfile(
        name="test_g4",
        gpu_tier="G4",
        vram_gb=96.0,
        supports_bf16=True,
        supports_fp8=True,
        preferred_dtype="bfloat16",
        default_quantization="none",
        high_mem=True,
        fallback_gpu_tier=fallback,  # type: ignore[arg-type]
        estimated_cu_per_hour=12.0,
        max_cu_budget=20.0,
        max_batch_size=16,
        max_context_tokens=16384,
        recommended_param_range_b=(14.0, 36.0),
    )


def test_g4_flag_mapping_isolated_config_and_fallback_to_a100_on_400(
    sample_model_spec: ModelSpec,
) -> None:
    assert resolve_colab_gpu_flag("G4", high_mem=False) == ("G4", False)
    assert resolve_colab_gpu_flag("G4", high_mem=True) == ("G4", True)

    expected_cfg = isolated_worker_config_path("w4_g4", config_dir="/tmp")
    assert expected_cfg == "/tmp/colab_worker_w4_g4.json"

    recorded_cmds: list[list[str]] = []

    def _runner_g4_400(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        recorded_cmds.append(list(cmd))
        # Every CLI invocation must pass isolated --config before subcommand!
        assert "--config" in cmd
        assert cmd[cmd.index("--config") + 1] == expected_cfg
        sub = cmd[cmd.index("--config") + 2]
        if sub == "usage":
            return subprocess.CompletedProcess(cmd, 0, stdout=_make_colab_usage_stdout(), stderr="")
        if sub == "new":
            gpu = cmd[cmd.index("--gpu") + 1]
            if gpu == "G4":
                return subprocess.CompletedProcess(
                    cmd, 1, stdout="", stderr="HTTP 400 Bad Request: G4 capacity unavailable"
                )
            return subprocess.CompletedProcess(cmd, 0, stdout="assigned A100", stderr="")
        if sub == "download":
            local_dest = Path(cmd[-1])
            local_dest.write_text(
                json.dumps(
                    {
                        "request_id": "req-g4-fb",
                        "model_id": sample_model_spec.model_id,
                        "completions": ["ok"],
                    }
                )
                + "\n",
                encoding="utf-8",
            )
        return subprocess.CompletedProcess(cmd, 0, stdout="ok", stderr="")

    cli = ColabCLI(worker_id="w4_g4", runner=_runner_g4_400)
    hw = _g4_hardware(fallback="A100")
    backend = ColabInferenceBackend(hw, execution_mode="managed", worker_id="w4_g4", cli=cli)
    resp = backend.generate(
        InferenceRequest(
            request_id="req-g4-fb",
            model=sample_model_spec,
            messages=[{"role": "user", "content": "hi"}],
        )
    )
    assert resp.gpu_tier == "A100"
    new_cmds = [c for c in recorded_cmds if c[c.index("--config") + 2] == "new"]
    assert len(new_cmds) == 2
    assert new_cmds[0][new_cmds[0].index("--gpu") + 1] == "G4"
    assert new_cmds[1][new_cmds[1].index("--gpu") + 1] == "A100"
    stop_cmds = [c for c in recorded_cmds if c[c.index("--config") + 2] == "stop"]
    assert len(stop_cmds) == 1


def test_concurrent_probe_sweep_isolation_budget_cap_stop_and_serial_fallback(
    t4_hardware: HardwareProfile,
    l4_hardware: HardwareProfile,
) -> None:
    g4_hw = _g4_hardware(fallback="A100")
    workers = [
        ConcurrentWorkerSpec(worker_id="w1_t4", hardware=t4_hardware, estimated_minutes=30.0),
        ConcurrentWorkerSpec(worker_id="w2_l4", hardware=l4_hardware, estimated_minutes=30.0),
        ConcurrentWorkerSpec(worker_id="w3_l4", hardware=l4_hardware, estimated_minutes=30.0),
        ConcurrentWorkerSpec(worker_id="w4_g4", hardware=g4_hw, estimated_minutes=30.0),
    ]

    # 1. Global max_total_cu cap MUST block BEFORE any `colab new` is called!
    preflight_cmds: list[list[str]] = []

    def _preflight_runner(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        preflight_cmds.append(list(cmd))
        return subprocess.CompletedProcess(cmd, 0, stdout=_make_colab_usage_stdout(), stderr="")

    with pytest.raises(ComputeUnitBudgetError, match="max_total_cu"):
        run_concurrent_probe_sweep(
            workers,
            max_total_cu=5.0,
            cli_factory=lambda wid, cfg: ColabCLI(config_path=cfg, worker_id=wid, runner=_preflight_runner),
        )
    assert all("new" not in c for c in preflight_cmds)

    # 2. Duplicate --config path MUST be rejected upfront!
    dup_workers = [
        ConcurrentWorkerSpec(worker_id="a", hardware=t4_hardware, config_path="/tmp/shared.json"),
        ConcurrentWorkerSpec(worker_id="b", hardware=l4_hardware, config_path="/tmp/shared.json"),
    ]
    with pytest.raises(ValueError, match="must not share --config"):
        run_concurrent_probe_sweep(dup_workers, max_total_cu=20.0)

    # 3. Concurrent assignment limit (412) on >2 simultaneous VMs -> deferred workers serialize cleanly,
    #    AND a worker raising an exception still runs `colab stop`!
    lock = threading.Lock()
    active_sessions: set[str] = set()
    seen_configs: dict[str, str] = {}
    stopped_sessions: list[str] = []

    def _concurrency_runner(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        cfg_idx = cmd.index("--config")
        cfg_file = cmd[cfg_idx + 1]
        sub = cmd[cfg_idx + 2]
        if sub == "usage":
            return subprocess.CompletedProcess(cmd, 0, stdout=_make_colab_usage_stdout(), stderr="")
        if sub == "new":
            sname = cmd[cmd.index("-s") + 1]
            with lock:
                seen_configs[sname] = cfg_file
                if len(active_sessions) >= 2:
                    return subprocess.CompletedProcess(
                        cmd, 1, stdout="", stderr="HTTP 412 TooManyAssignmentsError: concurrent limit"
                    )
                active_sessions.add(sname)
            return subprocess.CompletedProcess(cmd, 0, stdout="started", stderr="")
        if sub == "stop":
            sname = cmd[cmd.index("-s") + 1]
            with lock:
                active_sessions.discard(sname)
                stopped_sessions.append(sname)
            return subprocess.CompletedProcess(cmd, 0, stdout="stopped", stderr="")
        return subprocess.CompletedProcess(cmd, 0, stdout="ok", stderr="")

    def _worker_fn(spec: ConcurrentWorkerSpec, cli: ColabCLI, sess: ColabSession | None) -> dict[str, Any]:
        assert sess is not None and sess.active
        assert cli.config_path == f"/tmp/colab_worker_{spec.worker_id}.json"
        time.sleep(0.05)
        if spec.worker_id == "w2_l4":
            raise RuntimeError("simulated worker boom")
        return {"worker": spec.worker_id, "gpu": sess.effective_gpu_tier}

    sweep = run_concurrent_probe_sweep(
        workers,
        worker_fn=_worker_fn,
        max_total_cu=15.0,
        max_workers=4,
        cli_factory=lambda wid, cfg: ColabCLI(config_path=cfg, worker_id=wid, runner=_concurrency_runner),
    )
    assert sweep.serialized_fallback_triggered is True
    assert sweep.workers_succeeded == 3
    assert sweep.workers_failed == 1
    assert len(active_sessions) == 0, "Leaked active Colab session after concurrent sweep!"
    assert len(stopped_sessions) == 4, "Not all started sessions ran `colab stop`!"
    assert len(set(seen_configs.values())) == 4
    w2_res = next(r for r in sweep.results if r.worker_id == "w2_l4")
    assert not w2_res.ok and "simulated worker boom" in (w2_res.error or "")


def test_concurrent_probe_sweep_with_requests_does_not_double_allocate_vm(
    l4_hardware: HardwareProfile,
    sample_model_spec: ModelSpec,
) -> None:
    """Default manage_sessions=True with spec.requests (worker_fn=None) must NOT call `colab new` twice."""
    recorded_cmds: list[list[str]] = []

    def _runner(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        recorded_cmds.append(list(cmd))
        sub = cmd[cmd.index("--config") + 2]
        if sub == "usage":
            return subprocess.CompletedProcess(cmd, 0, stdout=_make_colab_usage_stdout(), stderr="")
        if sub == "download":
            Path(cmd[-1]).write_text(
                json.dumps(
                    {
                        "request_id": "req-sweep-1",
                        "model_id": sample_model_spec.model_id,
                        "completions": ["ok"],
                    }
                )
                + "\n",
                encoding="utf-8",
            )
        return subprocess.CompletedProcess(cmd, 0, stdout="ok", stderr="")

    worker = ConcurrentWorkerSpec(
        worker_id="w_req",
        hardware=l4_hardware,
        estimated_minutes=5.0,
        requests=[
            InferenceRequest(
                request_id="req-sweep-1",
                model=sample_model_spec,
                messages=[{"role": "user", "content": "hi"}],
            )
        ],
    )
    sweep = run_concurrent_probe_sweep(
        [worker],
        max_total_cu=10.0,
        cli_factory=lambda wid, cfg: ColabCLI(config_path=cfg, worker_id=wid, runner=_runner),
    )
    assert sweep.workers_succeeded == 1
    new_count = sum(1 for c in recorded_cmds if c[c.index("--config") + 2] == "new")
    stop_count = sum(1 for c in recorded_cmds if c[c.index("--config") + 2] == "stop")
    assert new_count == 1, f"Expected 1 `colab new` per worker, got {new_count} (double VM allocation!)"
    assert stop_count == 1, f"Expected 1 `colab stop` per worker, got {stop_count}"


# ---------------------------------------------------------------------------
# 4. 2026 Configs, Blackwell sm_120 Safety, Prompt Parsers & Mock Agentic Workflow
# ---------------------------------------------------------------------------


def test_g4_and_probe_sweep_2026_configs_and_blackwell_guards(configs_dir: Path) -> None:
    cfg_g4 = load_config(configs_dir / "default_g4.yaml")
    assert cfg_g4.hardware.gpu_tier == "G4"
    assert cfg_g4.hardware.vram_gb == 96.0
    assert cfg_g4.hardware.supports_bf16 is True
    assert cfg_g4.hardware.supports_fp8 is True
    assert cfg_g4.grpo.algorithm == "gspo"
    assert cfg_g4.grpo.eps_low == pytest.approx(3e-4)
    assert cfg_g4.grpo.eps_high == pytest.approx(4e-4)
    assert cfg_g4.grpo.freeze_routers is True
    assert cfg_g4.workflow in WORKFLOW_REGISTRY

    cfg_sweep = load_config(configs_dir / "probe_sweep_2026.yaml")
    assert cfg_sweep.concurrent_probe is not None
    assert cfg_sweep.concurrent_probe.max_total_cu <= 15.0
    assert len(cfg_sweep.concurrent_probe.workers) == 4
    total_est = sum(
        (w.estimated_minutes / 60.0) * w.hardware.estimated_cu_per_hour
        for w in cfg_sweep.concurrent_probe.workers
    )
    assert total_est <= cfg_sweep.concurrent_probe.max_total_cu
    cfg_paths = [w.config_path for w in cfg_sweep.concurrent_probe.workers]
    assert len(set(cfg_paths)) == 4
    for w in cfg_sweep.concurrent_probe.workers:
        for m in w.models:
            assert m.prompt_strategy in PROMPT_STRATEGY_REGISTRY

    # probe_model.py ignore_patterns & G4 sm_120 FP8 KV cache guard
    assert "original/*" in resolve_ignore_patterns("openai/gpt-oss-20b")
    sanitized = sanitize_vllm_kwargs(
        {"kv_cache_dtype": "fp8", "enable_prefix_caching": True},
        {"compute_capability": (12, 0), "inferred_tier": "G4"},
        gpu_tier="G4",
    )
    assert sanitized["kv_cache_dtype"] == "auto"

    # serve_vllm.py --dry-run blocks --kv-cache-dtype fp8 on G4
    proc = subprocess.run(
        [
            sys.executable,
            str(SERVE_VLLM_SCRIPT),
            "--model-id",
            "Qwen/Qwen3-Coder-30B-A3B-Instruct",
            "--gpu-tier",
            "G4",
            "--kv-cache-dtype",
            "fp8",
            "--dry-run",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    cmd = json.loads(proc.stdout)["command"]
    assert "fp8" not in cmd
    assert "--kv-cache-dtype" in cmd and cmd[cmd.index("--kv-cache-dtype") + 1] == "auto"


def test_phase2_prompt_strategies_tool_call_and_pipeline_parsers(
    sample_target_task: TargetFunctionSpec,
) -> None:
    assert {"gemma4", "qwen3_coder", "gpt_oss"}.issubset(set(PROMPT_STRATEGY_REGISTRY.list_names()))
    assert {"agentic_re_probe", "agentic_self_play"}.issubset(set(WORKFLOW_REGISTRY.list_names()))

    # Tool-call parsing across all 4 supported formats
    tc_json = parse_tool_call('<tool_call>{"name": "inspect_binary", "arguments": {"mode": "cfg"}}</tool_call>')
    assert tc_json is not None and tc_json.name == "inspect_binary" and tc_json.arguments["mode"] == "cfg"

    tc_xml = parse_tool_call(
        "<tool_call><function=run_python_analysis><parameter=script>print(1)</parameter></function></tool_call>"
    )
    assert tc_xml is not None and tc_xml.name == "run_python_analysis" and tc_xml.arguments["script"] == "print(1)"

    tc_g4 = parse_tool_call('<|call:probe_emulate{inputs:[<|"|>0102<|"|>]}<call|>')
    assert tc_g4 is not None and tc_g4.name == "probe_emulate" and tc_g4.arguments["inputs"] == ["0102"]

    tc_harm = parse_tool_call(
        '<|channel|>analysis<|message|>plan<|end|><|channel|>commentary to=functions.inspect_binary '
        '<|constrain|>json<|message|>{"mode":"rodata"}<|call|>'
    )
    assert tc_harm is not None and tc_harm.name == "inspect_binary" and tc_harm.arguments["mode"] == "rodata"

    # Blue Level-2 PassPipelineSpec parsing
    pipe = parse_pass_pipeline(
        '<obf_pipeline>{"toolchain":"x86_64_clang18_obfpass","seed":9,"passes":["mba_sub",{"name":"cff","params":{"prob":1.0}}]}</obf_pipeline>'
    )
    assert pipe is not None and len(pipe.passes) == 2 and pipe.passes[0].name == "mba_sub"

    # Anti-leakage in build_agentic_red_messages across new strategies
    session_info = StartRedSessionResponse(
        session_id="sess-test",
        task_id=sample_target_task.task_id,
        abi_header=sample_target_task.abi_header,
        available_tools=["inspect_binary", "run_python_analysis", "submit_final_c"],
        initial_summary="stripped libobf.so",
    )
    for strat in ("gemma4", "qwen3_coder", "gpt_oss"):
        mspec = ModelSpec(model_id=f"org/{strat}", prompt_strategy=strat, supports_thinking=True, thinking_mode="medium")
        red_msgs = build_agentic_red_messages(sample_target_task, session_info, mspec)
        joined = "\n".join(m["content"] for m in red_msgs)
        assert "0x9e3779b9u" not in joined
        assert "acc = (acc * 0x85ebca6bu)" not in joined
        blue_msgs = build_blue_pass_pipeline_messages(sample_target_task, mspec)
        assert any("mba_sub" in m["content"] for m in blue_msgs)
        assert isinstance(get_prompt_strategy(mspec).format_request_overrides(mspec), dict)


def test_agentic_workflows_with_mock_verifier_http(
    configs_dir: Path,
    sample_target_task: TargetFunctionSpec,
    tmp_path: Path,
) -> None:
    """Verify agentic_re_probe and agentic_self_play multi-turn loops against mocked /v1/session/red/*."""
    tool_calls_seen: list[str] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == "/health":
            return httpx.Response(200, json=HealthResponse(tasks_available=1).model_dump(mode="json"))
        if path == "/v1/corpus/tasks":
            return httpx.Response(
                200,
                json=ListTasksResponse(
                    tasks=[
                        TaskSummary(
                            task_id=sample_target_task.task_id,
                            project=sample_target_task.project,
                            license=sample_target_task.license,
                            source_file=sample_target_task.source_file,
                            function_name=sample_target_task.function_name,
                        )
                    ],
                    total=1,
                ).model_dump(mode="json"),
            )
        if path == "/v1/corpus/sample":
            return httpx.Response(
                200, json=SampleTaskResponse(task=sample_target_task).model_dump(mode="json")
            )
        if path == "/v1/verify/obfuscation":
            body = json.loads(request.content.decode("utf-8"))
            assert body["submission"]["pass_pipeline"] is not None
            ver = VerificationResult(
                task_id=sample_target_task.task_id,
                stage="obfuscation",
                passed=True,
                compiled=True,
                sanitizer_passed=True,
                functional_equivalence=True,
                candidate_metrics=StaticMetrics(text_bytes=120, rodata_bytes=16, instruction_count=35),
                disassembly=sample_target_task.orig_disassembly,
                size_ratio=4.8,
            )
            rew = RewardBreakdown(role="blue", total_reward=1.3, sla_passed=True, functional_score=1.0)
            return httpx.Response(
                200, json=VerifyObfuscationResponse(verification=ver, reward=rew).model_dump(mode="json")
            )
        if path == "/v1/session/red/start":
            return httpx.Response(
                200,
                json=StartRedSessionResponse(
                    session_id="mock-sess-1",
                    task_id=sample_target_task.task_id,
                    abi_header=sample_target_task.abi_header,
                    available_tools=[
                        "inspect_binary",
                        "run_python_analysis",
                        "probe_emulate",
                        "compile_and_check_c",
                        "submit_final_c",
                    ],
                    max_steps=6,
                    probe_budget=8,
                    initial_summary="ready",
                    obfuscated_metrics=StaticMetrics(text_bytes=120, instruction_count=35),
                ).model_dump(mode="json"),
            )
        if path == "/v1/session/red/tool":
            body = json.loads(request.content.decode("utf-8"))
            tname = body["tool_name"]
            tool_calls_seen.append(tname)
            return httpx.Response(
                200,
                json=RedToolCallResponse(
                    session_id="mock-sess-1",
                    tool_name=tname,
                    ok=True,
                    output=f"mock output for {tname}",
                    elapsed_ms=5.0,
                    step_index=len(tool_calls_seen),
                    remaining_steps=max(0, 6 - len(tool_calls_seen)),
                    remaining_probes=8,
                    tool_cost=0.15 if tname == "inspect_binary" else 0.35,
                ).model_dump(mode="json"),
            )
        if path == "/v1/session/red/submit":
            ver = VerificationResult(
                task_id=sample_target_task.task_id,
                stage="deobfuscation",
                passed=True,
                compiled=True,
                sanitizer_passed=True,
                functional_equivalence=True,
                compression_ratio=3.5,
                tool_steps=2,
                tool_cost=0.5,
            )
            red_rew = RewardBreakdown(
                role="red", total_reward=1.5, sla_passed=True, functional_score=1.0, efficiency_bonus=0.1
            )
            blue_rew = RewardBreakdown(role="blue", total_reward=0.6, sla_passed=True, functional_score=1.0)
            return httpx.Response(
                200,
                json=VerifyDeobfuscationResponse(
                    verification=ver, red_reward=red_rew, blue_reward=blue_rew
                ).model_dump(mode="json"),
            )
        return httpx.Response(404)

    cfg = load_config(
        configs_dir / "default_g4.yaml",
        overrides={
            "backend": "mock",
            "grpo.enabled": True,
            "grpo.trainer_backend": "mock",
            "grpo.checkpoint_dir": str(tmp_path / "ckpts"),
            "agentic.output_dir": str(tmp_path / "ag_out"),
            "probe.samples_per_task": 1,
        },
    )
    vclient = VerifierClient(
        base_url="http://mock-verifier:8787",
        client=httpx.Client(transport=httpx.MockTransport(_handler), base_url="http://mock-verifier:8787"),
    )
    mock_inf = MockInferenceBackend(
        strategy="agentic",
        reference_solutions={sample_target_task.task_id: sample_target_task.ground_truth_c_code},
    )
    mock_trainer = MockRLTrainer(checkpoint_root=tmp_path / "ckpts")
    orch = EpisodeOrchestrator(cfg, verifier=vclient, blue_backend=mock_inf, trainer=mock_trainer)

    probe_summary = orch.run_workflow(
        "agentic_re_probe",
        models=[cfg.effective_red_model],
        num_tasks=1,
        output_dir=tmp_path / "ag_probe",
    )
    assert probe_summary["total_episodes"] == 1
    assert probe_summary["cumulative_cu_used"] == 0.0
    assert tool_calls_seen[:2] == ["inspect_binary", "run_python_analysis"]

    sp_summary = orch.run_workflow(
        "agentic_self_play",
        num_steps=1,
        tasks_per_step=1,
        group_size=2,
        output_dir=tmp_path / "ag_sp",
    )
    assert sp_summary["steps_completed"] == 1
    assert sp_summary["total_episodes"] == 2
    assert sp_summary["train_steps_completed"] == 2
    assert sp_summary["cumulative_cu_used"] == 0.0
    # Verify GSPO + arch_mods_manifest.json were propagated through to trainer!
    assert len(mock_trainer.recorded_batches) == 2
    assert mock_trainer.recorded_batches[1].algorithm == "gspo"
    assert mock_trainer.recorded_batches[1].samples[0].tool_steps == 2
    assert (tmp_path / "ckpts" / "red_step_0" / "arch_mods_manifest.json").is_file()


# ---------------------------------------------------------------------------
# 4b. Real-Hardware Regressions: Gemma4ClippableLinear LoRA, Mamba max_num_seqs<=32,
#     Two-Stage <think> Budget Forcing, and 1800s Red Session TTL
# ---------------------------------------------------------------------------


class Gemma4ClippableLinear(nn.Module):
    """Simulates HF Gemma-4 vision-tower wrapper rejected by PEFT LoraConfig."""

    def __init__(self, in_features: int, out_features: int) -> None:
        super().__init__()
        self.linear = nn.Linear(in_features, out_features, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out: torch.Tensor = self.linear(x)
        return out


class _FakeGemma4MultimodalModel(nn.Module):
    """Simulates google/gemma-4-26B-A4B-it with nn.Linear LM + ClippableLinear vision tower."""

    def __init__(self, dim: int = 16) -> None:
        super().__init__()
        lang_layer = nn.Module()
        lang_layer.self_attn = nn.Module()
        for leaf in ("q_proj", "k_proj", "v_proj", "o_proj"):
            setattr(lang_layer.self_attn, leaf, nn.Linear(dim, dim, bias=False))
        lang_layer.mlp = nn.Module()
        for leaf in ("gate_proj", "up_proj", "down_proj"):
            setattr(lang_layer.mlp, leaf, nn.Linear(dim, dim, bias=False))
        lang_layer.router = nn.Module()
        lang_layer.router.gate = nn.Linear(dim, 4, bias=False)

        vis_layer = nn.Module()
        vis_layer.self_attn = nn.Module()
        for leaf in ("q_proj", "k_proj", "v_proj", "o_proj"):
            setattr(vis_layer.self_attn, leaf, Gemma4ClippableLinear(dim, dim))
        vis_layer.mlp = nn.Module()
        for leaf in ("gate_proj", "up_proj", "down_proj"):
            setattr(vis_layer.mlp, leaf, Gemma4ClippableLinear(dim, dim))

        self.model = nn.Module()
        self.model.language_model = nn.Module()
        self.model.language_model.layers = nn.ModuleList([lang_layer])
        self.model.vision_tower = nn.Module()
        self.model.vision_tower.encoder = nn.Module()
        self.model.vision_tower.encoder.layers = nn.ModuleList([vis_layer])


def test_grpo_step_lora_target_selection_excludes_gemma4_clippable_linear_and_vision() -> None:
    """Regression for A100 PEFT crash: ValueError: Target module Gemma4ClippableLinear is not supported."""
    vlm = _FakeGemma4MultimodalModel(dim=16)
    targets = select_lora_target_modules(vlm)

    # Must NOT return bare leaf names like "q_proj" (which PEFT matches against vision ClippableLinear!).
    assert "q_proj" not in targets
    assert len(targets) == 7
    assert all(t.startswith("model.language_model.layers.0.") for t in targets)
    assert all("vision_tower" not in t for t in targets)
    assert all("router" not in t for t in targets)

    # Simulate PEFT's exact key matching loop: every matched module MUST be a real nn.Linear!
    matched: list[tuple[str, nn.Module]] = []
    for key, mod in vlm.named_modules():
        if key in targets or any(key.endswith(f".{t}") for t in targets):
            matched.append((key, mod))
    assert len(matched) == 7
    for key, mod in matched:
        assert isinstance(mod, nn.Linear), f"Matched unsupported module {key}: {type(mod).__name__}"
        assert not isinstance(mod, Gemma4ClippableLinear)
        assert "vision_tower" not in key

    # Text-only LLM with clean nn.Linear leaves keeps concise leaf names for PEFT/Unsloth.
    text_only = nn.Module()
    text_only.self_attn = nn.Module()
    text_only.self_attn.q_proj = nn.Linear(8, 8, bias=False)
    text_only.self_attn.v_proj = nn.Linear(8, 8, bias=False)
    assert select_lora_target_modules(text_only) == ["q_proj", "v_proj"]

    # Language model whose own attention uses ClippableLinear falls back to `.linear` inner nn.Linear.
    wrapped_lm = nn.Module()
    wrapped_lm.language_model = nn.Module()
    wrapped_lm.language_model.q_proj = Gemma4ClippableLinear(8, 8)
    assert select_lora_target_modules(wrapped_lm) == ["language_model.q_proj.linear"]


def test_sanitize_vllm_kwargs_caps_max_num_seqs_for_hybrid_mamba_deltanet_models() -> None:
    """Regression for G4 96GB vLLM Mamba state cache OOM when max_num_seqs defaults to 1024."""
    g4_info = {"compute_capability": (12, 0), "inferred_tier": "G4"}

    # Qwen3.6-35B-A3B without explicit max_num_seqs -> capped to <= 32 + BF16 KV cache.
    q36 = sanitize_vllm_kwargs(
        {"model": "Qwen/Qwen3.6-35B-A3B", "kv_cache_dtype": "fp8"},
        g4_info,
        gpu_tier="G4",
    )
    assert q36["kv_cache_dtype"] == "auto"
    assert q36["max_num_seqs"] == HYBRID_MAMBA_MAX_NUM_SEQS == 32

    # Qwen3.8-27B with dangerous vLLM default 1024 -> capped to 32.
    q38 = sanitize_vllm_kwargs(
        {"model": "Qwen/Qwen3.8-27B", "max_num_seqs": 1024},
        g4_info,
        gpu_tier="G4",
    )
    assert q38["max_num_seqs"] == 32

    # Explicit smaller cap (e.g. 16) on Qwen3.5-4B is preserved.
    q35 = sanitize_vllm_kwargs(
        {"model": "Qwen/Qwen3.5-4B", "max_num_seqs": 16},
        {"compute_capability": (8, 9), "inferred_tier": "L4"},
        gpu_tier="L4",
    )
    assert q35["max_num_seqs"] == 16

    # Explicit architecture="hybrid" triggers cap even for custom local checkpoint paths.
    custom_hybrid = sanitize_vllm_kwargs(
        {"model": "/tmp/custom_ckpt", "max_num_seqs": 256},
        g4_info,
        architecture="hybrid",
    )
    assert custom_hybrid["max_num_seqs"] == 32

    # Non-hybrid attention-only MoE keeps caller's max_num_seqs untouched.
    coder = sanitize_vllm_kwargs(
        {"model": "Qwen/Qwen3-Coder-30B-A3B-Instruct", "max_num_seqs": 64},
        g4_info,
        architecture="moe",
    )
    assert coder["max_num_seqs"] == 64


def test_probe_model_two_stage_think_budget_forcing() -> None:
    """Regression for 100% <think> truncation on Qwen3.6/3.8/R1: force \\n</think>\\n + Stage-2 C output."""
    stage2_calls: list[list[dict[str, Any]]] = []

    def _fake_stage2(jobs: list[dict[str, Any]]) -> list[dict[str, Any]]:
        stage2_calls.append(jobs)
        out: list[dict[str, Any]] = []
        for job in jobs:
            if "<channel|>" in job["closer"]:
                out.append({"text": "```c\nint target_fn(int x) { return x + 1; }\n```", "num_tokens": 18, "finish_reason": "stop"})
            else:
                out.append(
                    {
                        "text": "```c\nuint32_t target_fn(const uint8_t *p, size_t n) { return 1u; }\n```",
                        "num_tokens": 24,
                        "finish_reason": "stop",
                    }
                )
        return out

    # Req 0: Unclosed <think> emitted in Stage-1 -> triggers Stage-2 with `\n</think>\n`!
    # Req 1: Prompt already injected `<think>\n` (Qwen3-Thinking/R1 template), Stage-1 never closed -> triggers Stage-2!
    # Req 2: Stage-1 already closed `</think>` and stopped -> NO Stage-2!
    # Req 3: Non-thinking model hitting length without `<think>` -> NO `\n</think>\n` injected!
    # Req 4: Gemma-4 unclosed `<|channel>thought` -> triggers Stage-2 with `\n<channel|>\n`!
    prompts = [
        "USER: deobfuscate\nASSISTANT:\n",
        "USER: deobfuscate\nASSISTANT:\n<think>\n",
        "USER: deobfuscate\nASSISTANT:\n",
        "USER: deobfuscate\nASSISTANT:\n",
        "USER: deobfuscate\n<start_of_turn>model\n",
    ]
    reqs: list[dict[str, Any]] = [
        {"request_id": "r0", "max_tokens": 2048, "budget_forcing_tokens": 1024},
        {"request_id": "r1", "max_tokens": 1024, "budget_forcing_tokens": 1024},
        {"request_id": "r2", "max_tokens": 2048, "budget_forcing_tokens": 1024},
        {"request_id": "r3", "max_tokens": 1024, "budget_forcing_tokens": 1024},
        {"request_id": "r4", "max_tokens": 2048, "plugin_params": {"budget_forcing_tokens": 1024}},
    ]
    stage1: list[list[dict[str, Any]]] = [
        [{"text": "<think>\nThis is Adler-32 with mod 65521...", "num_tokens": 1024, "finish_reason": "length"}],
        [{"text": "Analyzing SipHash-2-4 rounds v0..v3...", "num_tokens": 1024, "finish_reason": "length"}],
        [{"text": "<think>Done</think>\n```c\nint target_fn(void){return 0;}\n```", "num_tokens": 42, "finish_reason": "stop"}],
        [{"text": "```c\nint target_fn(int x) { return x", "num_tokens": 1024, "finish_reason": "length"}],
        [{"text": "<|channel>thought\nChecking AES MixColumns...", "num_tokens": 1024, "finish_reason": "length"}],
    ]

    assert detect_unclosed_think_closer(prompts[0], str(stage1[0][0]["text"])) == "\n</think>\n"
    assert detect_unclosed_think_closer(prompts[1], str(stage1[1][0]["text"])) == "\n</think>\n"
    assert detect_unclosed_think_closer(prompts[2], str(stage1[2][0]["text"])) is None
    assert detect_unclosed_think_closer(prompts[3], str(stage1[3][0]["text"])) is None
    assert detect_unclosed_think_closer(prompts[4], str(stage1[4][0]["text"])) == "\n<channel|>\n"

    updated, forced_counts = apply_two_stage_budget_forcing(prompts, reqs, stage1, _fake_stage2)
    assert forced_counts == [1, 1, 0, 0, 1]
    assert len(stage2_calls) == 1
    assert len(stage2_calls[0]) == 3

    # Verify Stage-2 prompts ended with the exact closing tag and split_thinking recovers clean C!
    assert stage2_calls[0][0]["prompt"].endswith("\n</think>\n")
    assert stage2_calls[0][1]["prompt"].endswith("\n</think>\n")
    assert stage2_calls[0][2]["prompt"].endswith("\n<channel|>\n")

    trace0, code0 = split_thinking(updated[0][0]["text"])
    assert trace0 == "This is Adler-32 with mod 65521..."
    assert "uint32_t target_fn" in code0
    assert updated[0][0]["num_tokens"] == 1048
    assert updated[0][0]["finish_reason"] == "stop"

    trace1, code1 = split_thinking(updated[1][0]["text"])
    assert trace1 == "Analyzing SipHash-2-4 rounds v0..v3..."
    assert "uint32_t target_fn" in code1

    trace4, code4 = split_thinking(updated[4][0]["text"])
    assert trace4 == "Checking AES MixColumns..."
    assert "int target_fn(int x)" in code4

    # Non-thinking req 3 was NEVER mutated with </think>.
    assert "</think>" not in updated[3][0]["text"]


def test_orchestrator_start_red_session_sends_1800s_default_ttl(
    sample_target_task: TargetFunctionSpec,
    l4_hardware: HardwareProfile,
    sample_model_spec: ModelSpec,
    tmp_path: Path,
) -> None:
    """Verify EpisodeOrchestrator sends session_ttl_sec=1800.0 by default to /v1/session/red/start."""
    from obf_re_rl.orchestrator.config import OrchestratorConfig

    seen_ttls: list[float] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == "/v1/session/red/start":
            body = json.loads(request.content.decode("utf-8"))
            seen_ttls.append(float(body["session_ttl_sec"]))
            return httpx.Response(
                200,
                json=StartRedSessionResponse(
                    session_id="ttl-check-sess",
                    task_id=sample_target_task.task_id,
                    abi_header=sample_target_task.abi_header,
                    available_tools=["submit_final_c"],
                ).model_dump(mode="json"),
            )
        if path == "/v1/session/red/submit":
            ver = VerificationResult(task_id=sample_target_task.task_id, stage="deobfuscation", passed=True)
            rew = RewardBreakdown(role="red", total_reward=1.0, sla_passed=True)
            return httpx.Response(
                200,
                json=VerifyDeobfuscationResponse(verification=ver, red_reward=rew).model_dump(mode="json"),
            )
        return httpx.Response(404)

    cfg = OrchestratorConfig(
        profile_name="ttl_test",
        backend="mock",
        hardware=l4_hardware,
        blue_model=sample_model_spec,
    )
    assert cfg.agentic.session_ttl_sec == pytest.approx(1800.0)
    vclient = VerifierClient(
        base_url="http://mock-verifier:8787",
        client=httpx.Client(transport=httpx.MockTransport(_handler), base_url="http://mock-verifier:8787"),
    )
    mock_inf = MockInferenceBackend(
        strategy="passthrough",
        reference_solutions={sample_target_task.task_id: sample_target_task.ground_truth_c_code},
    )
    orch = EpisodeOrchestrator(cfg, verifier=vclient, blue_backend=mock_inf)
    orch._run_agentic_red_episode(task=sample_target_task, red_model=sample_model_spec, episode_id="ep-ttl")
    assert seen_ttls == [pytest.approx(1800.0)]


# ---------------------------------------------------------------------------
# 5. Live Hardened Offline Docker Tests (--network none --read-only --cap-drop ALL)
#    LLVM-18 Pass Pipeline + Red Tool Sandbox Functional & Red-Team Suite + E2E
# ---------------------------------------------------------------------------

DOCKER_IMAGE = os.environ.get("OBF_RE_RL_VERIFIER_IMAGE", "obf-re-rl-verifier:latest")


def _docker_ready() -> bool:
    try:
        p1 = subprocess.run(["docker", "info"], capture_output=True, text=True, timeout=10)
        if p1.returncode != 0:
            return False
        p2 = subprocess.run(
            ["docker", "image", "inspect", DOCKER_IMAGE], capture_output=True, text=True, timeout=10
        )
        return p2.returncode == 0
    except OSError:
        return False


def _docker_list_red_sessions(container_name: str) -> list[str]:
    proc = subprocess.run(
        [
            "docker",
            "exec",
            container_name,
            "python3",
            "-c",
            "import glob, json; print(json.dumps(sorted(glob.glob('/tmp/red_sess_*'))))",
        ],
        capture_output=True,
        text=True,
        timeout=15,
        check=True,
    )
    return list(json.loads(proc.stdout.strip()))


@pytest.fixture(scope="module")
def airgapped_docker_verifier(tmp_path_factory: pytest.TempPathFactory) -> Iterator[tuple[str, str]]:
    """Start ONE hardened offline (--network none, --read-only, --cap-drop ALL) UDS verifier."""
    if not _docker_ready():
        pytest.skip(f"Docker or image {DOCKER_IMAGE!r} not available")

    sock_dir = tmp_path_factory.mktemp("airgap_uds")
    sock_dir.chmod(0o777)
    sock_path = sock_dir / "verifier.sock"
    cname = f"obf-re-rl-phase2-qa-{os.getpid()}"
    cmd = [
        "docker",
        "run",
        "-d",
        "--rm",
        "--name",
        cname,
        "--network",
        "none",
        "--read-only",
        "--cap-drop",
        "ALL",
        "--security-opt",
        "no-new-privileges:true",
        "--tmpfs",
        "/tmp:rw,exec,nosuid,size=1g,mode=1777",
        "-v",
        f"{sock_dir}:/run/verifier",
        "-e",
        "OBF_RE_RL_UDS=/run/verifier/verifier.sock",
        "-e",
        "OBF_RE_RL_OFFLINE=1",
        DOCKER_IMAGE,
        "serve",
    ]
    subprocess.run(cmd, check=True, capture_output=True, text=True)
    try:
        deadline = time.monotonic() + 30.0
        ready = False
        while time.monotonic() < deadline:
            if sock_path.exists():
                try:
                    with VerifierClient(uds_path=str(sock_path), timeout_sec=10.0) as vc:
                        if vc.health().status == "ok":
                            ready = True
                            break
                except Exception:
                    pass
            time.sleep(0.3)
        if not ready:
            logs = subprocess.run(["docker", "logs", cname], capture_output=True, text=True).stdout
            raise RuntimeError(f"Air-gapped UDS verifier failed readiness:\n{logs}")
        yield str(sock_path), cname
    finally:
        subprocess.run(["docker", "rm", "-f", cname], capture_output=True, text=True)


def test_docker_hardened_offline_health_and_tool_inventory(
    airgapped_docker_verifier: tuple[str, str],
) -> None:
    uds_path, _cname = airgapped_docker_verifier
    with VerifierClient(uds_path=uds_path, timeout_sec=60.0) as vc:
        h = vc.health()
        assert h.status == "ok"
        assert h.offline_mode is True
        assert "x86_64_clang18_obfpass" in h.registered_plugins["toolchains"]
        assert "red_re_tool_sandbox" in h.registered_plugins["sandboxes"]
        assert {"mba_sub", "const_enc", "bcf", "cff"}.issubset(set(h.registered_plugins["obf_passes"]))
        assert {
            "inspect_binary",
            "run_python_analysis",
            "probe_emulate",
            "compile_and_check_c",
            "submit_final_c",
        }.issubset(set(h.registered_plugins["red_tools"]))

        tools = h.available_tools
        assert tools["llvm_obf_pass"]["available"] is True
        assert tools["capstone"]["available"] is True
        assert tools["unicorn"]["available"] is True
        assert tools["z3"]["available"] is True
        assert tools["radare2"]["available"] is True
        assert tools["radare2"]["pdc"] is True or tools["radare2"]["r2ghidra"] is True


@pytest.mark.parametrize("task_id", ["siphash_2_4", "cjson_parse_hex4", "tinyaes_mixcolumns"])
def test_docker_blue_level2_llvm18_passes_survive_o2_and_pass_sanitizers(
    airgapped_docker_verifier: tuple[str, str],
    task_id: str,
) -> None:
    uds_path, _cname = airgapped_docker_verifier
    with VerifierClient(uds_path=uds_path, timeout_sec=120.0) as vc:
        task = vc.sample_task(
            SampleTaskRequest(
                task_id=task_id,
                perturbation=PerturbationSpec(seed=11, profile="medium"),
                fuzz_count=24,
                fuzz_seed=77,
            )
        ).task

        scalar_flags = ["-fno-vectorize", "-fno-slp-vectorize"] if task_id == "tinyaes_mixcolumns" else []
        combo_steps = (
            [
                ObfPassStep(name="mba_sub", params={"prob": 0.5, "depth": 1, "opaque_zero": 1}),
                ObfPassStep(name="const_enc", params={"prob": 0.6, "steps": 1}),
            ]
            if task_id == "cjson_parse_hex4"
            else [
                ObfPassStep(name="mba_sub", params={"prob": 0.35, "depth": 1, "opaque_zero": 1}),
                ObfPassStep(name="const_enc", params={"prob": 0.4, "steps": 1}),
                ObfPassStep(name="bcf", params={"prob": 0.2, "junk": 3}),
                ObfPassStep(name="cff", params={"prob": 1.0, "min_blocks": 2, "split_straight": 1}),
            ]
        )
        pass_configs: list[tuple[str, list[ObfPassStep], list[str]]] = [
            (
                "mba_sub",
                [ObfPassStep(name="mba_sub", params={"prob": 1.0, "depth": 1, "opaque_zero": 1})],
                scalar_flags,
            ),
            (
                "const_enc",
                [ObfPassStep(name="const_enc", params={"prob": 1.0, "steps": 2})],
                scalar_flags,
            ),
            ("bcf", [ObfPassStep(name="bcf", params={"prob": 0.5, "junk": 6})], []),
            ("cff", [ObfPassStep(name="cff", params={"prob": 1.0, "min_blocks": 2, "split_straight": 1})], []),
            ("combo", combo_steps, []),
        ]

        for label, steps, extra_flags in pass_configs:
            pipe = PassPipelineSpec(
                passes=steps,
                seed=42,
                max_text_ratio=8.0,
                pipeline_stage="optimizer_last",
                toolchain="x86_64_clang18_obfpass",
            )
            resp = vc.verify_obfuscation(
                VerifyObfuscationRequest(
                    task=task,
                    submission=ObfuscationSubmission(
                        task_id=task_id,
                        pass_pipeline=pipe,
                        toolchain="x86_64_clang18_obfpass",
                        compiler_flags=extra_flags,
                        max_size_ratio=8.0,
                    ),
                    toolchain="x86_64_clang18_obfpass",
                    enable_sanitizers=True,
                )
            )
            ver = resp.verification
            assert ver.passed, (
                f"[{task_id}/{label}] LLVM-18 pass failed: cat={ver.failure_category} "
                f"detail={ver.failure_detail} san={ver.sanitizer_stderr}"
            )
            assert ver.compiled and ver.sanitizer_passed and ver.functional_equivalence
            assert ver.size_ratio is not None and 1.25 <= ver.size_ratio <= 8.0, (
                f"[{task_id}/{label}] unexpected .text size_ratio={ver.size_ratio}"
            )
            assert ver.orig_metrics and ver.candidate_metrics
            assert ver.candidate_metrics.sha256 != ver.orig_metrics.sha256
            assert resp.reward.sla_passed and resp.reward.total_reward > 0.2

        # Budget enforcement: tight max_text_ratio=1.1 MUST fail with budget_exceeded
        tight_pipe = PassPipelineSpec(
            passes=[ObfPassStep(name="cff", params={"prob": 1.0, "min_blocks": 2, "split_straight": 1})],
            seed=42,
            max_text_ratio=1.1,
            pipeline_stage="optimizer_last",
            toolchain="x86_64_clang18_obfpass",
        )
        tight_resp = vc.verify_obfuscation(
            VerifyObfuscationRequest(
                task=task,
                submission=ObfuscationSubmission(
                    task_id=task_id,
                    pass_pipeline=tight_pipe,
                    toolchain="x86_64_clang18_obfpass",
                ),
                toolchain="x86_64_clang18_obfpass",
            )
        )
        assert not tight_resp.verification.passed
        assert tight_resp.verification.failure_category == "budget_exceeded"


def test_docker_red_tool_sandbox_functional_and_cognitive_economy(
    airgapped_docker_verifier: tuple[str, str],
) -> None:
    uds_path, cname = airgapped_docker_verifier
    with VerifierClient(uds_path=uds_path, timeout_sec=120.0) as vc:
        task = vc.sample_task(
            SampleTaskRequest(
                task_id="siphash_2_4",
                perturbation=PerturbationSpec(seed=17, profile="medium"),
                fuzz_count=24,
                fuzz_seed=91,
            )
        ).task
        pipe = PassPipelineSpec(
            passes=[
                ObfPassStep(name="mba_sub", params={"prob": 0.9, "depth": 1, "opaque_zero": 1}),
                ObfPassStep(name="const_enc", params={"prob": 0.9, "steps": 2}),
                ObfPassStep(name="cff", params={"prob": 1.0, "min_blocks": 2, "split_straight": 1}),
            ],
            seed=17,
            pipeline_stage="optimizer_last",
            toolchain="x86_64_clang18_obfpass",
        )
        blue_ver = vc.verify_obfuscation(
            VerifyObfuscationRequest(
                task=task,
                submission=ObfuscationSubmission(
                    task_id=task.task_id,
                    pass_pipeline=pipe,
                    toolchain="x86_64_clang18_obfpass",
                ),
                toolchain="x86_64_clang18_obfpass",
            )
        ).verification
        assert blue_ver.passed

        # Start session explicitly passing sandbox_backend="red_re_tool_sandbox" (must resolve inner runner cleanly!)
        start = vc.start_red_session(
            StartRedSessionRequest(
                task=task,
                blue_verification=blue_ver,
                pass_pipeline=pipe,
                max_steps=10,
                probe_budget=4,
                sandbox_backend="red_re_tool_sandbox",
            )
        )
        sid = start.session_id
        assert start.task_id == task.task_id
        assert start.obfuscated_metrics is not None and start.obfuscated_metrics.text_bytes > 0

        # 1. inspect_binary across all modes
        for mode in ("disasm", "cfg", "sections", "rodata", "symbols", "decompile", "summary"):
            r_ins = vc.call_red_tool(
                RedToolCallRequest(session_id=sid, tool_name="inspect_binary", arguments={"mode": mode})
            )
            assert r_ins.ok, f"inspect_binary(mode={mode}) failed: {r_ins.error}"
            assert len(r_ins.output) > 0

        # 2. run_python_analysis running real Z3 + Capstone + Unicorn over libobf.so
        py_script = (
            "import os, z3, capstone, unicorn\n"
            "files = os.listdir('.')\n"
            "assert files == ['abi.h', 'libobf.so'], f'unexpected files: {files}'\n"
            "x, y = z3.BitVecs('x y', 64)\n"
            "s = z3.Solver()\n"
            "s.add(((x ^ y) + 2 * (x & y)) != (x + y))\n"
            "assert s.check() == z3.unsat\n"
            "raw = open('libobf.so', 'rb').read()\n"
            "assert raw[:4] == b'\\x7fELF'\n"
            "cs = capstone.Cs(capstone.CS_ARCH_X86, capstone.CS_MODE_64)\n"
            "insns = list(cs.disasm(b'\\x48\\x01\\xf7\\xc3', 0x1000))\n"
            "assert len(insns) == 2 and insns[0].mnemonic == 'add'\n"
            "mu = unicorn.Uc(unicorn.UC_ARCH_X86, unicorn.UC_MODE_64)\n"
            "mu.mem_map(0x1000, 0x1000)\n"
            "mu.mem_write(0x1000, b'\\x48\\x01\\xf7')\n"
            "mu.reg_write(unicorn.x86_const.UC_X86_REG_RDI, 19)\n"
            "mu.reg_write(unicorn.x86_const.UC_X86_REG_RSI, 23)\n"
            "mu.emu_start(0x1000, 0x1003, count=10)\n"
            "assert mu.reg_read(unicorn.x86_const.UC_X86_REG_RDI) == 42\n"
            "print('Z3_CAPSTONE_UNICORN_OK')\n"
        )
        r_py = vc.call_red_tool(
            RedToolCallRequest(session_id=sid, tool_name="run_python_analysis", arguments={"script": py_script})
        )
        assert r_py.ok, f"run_python_analysis failed: {r_py.error}\n{r_py.output}"
        assert "Z3_CAPSTONE_UNICORN_OK" in r_py.output

        # 3. probe_emulate (runner mode) against real libobf.so
        sample_hex = task.test_vectors[0].inputs["hex"]
        r_probe = vc.call_red_tool(
            RedToolCallRequest(session_id=sid, tool_name="probe_emulate", arguments={"inputs": [sample_hex]})
        )
        assert r_probe.ok, f"probe_emulate failed: {r_probe.error}"
        probe_data = json.loads(r_probe.output)
        assert len(probe_data["probes"]) == 1 and probe_data["probes"][0]["output_hex"]
        assert r_probe.remaining_probes == 3

        # 4. compile_and_check_c against libobf.so ONLY
        r_chk = vc.call_red_tool(
            RedToolCallRequest(
                session_id=sid,
                tool_name="compile_and_check_c",
                arguments={"c_code": task.ground_truth_c_code, "probe_inputs": [sample_hex]},
            )
        )
        assert r_chk.ok, f"compile_and_check_c failed: {r_chk.error}"
        chk_data = json.loads(r_chk.output)
        assert chk_data["compiled"] is True and chk_data["all_matched"] is True
        assert chk_data["compression_ratio"] > 1.2

        # 5. submit_final_c -> graded against hidden perturbed liborig.so with cognitive-economy reward
        sub_multi = vc.submit_red_session(
            SubmitRedSessionRequest(session_id=sid, recovered_c_code=task.ground_truth_c_code)
        )
        assert sub_multi.verification.passed, sub_multi.verification.failure_detail
        assert sub_multi.verification.tool_steps == 10
        assert sub_multi.verification.tool_cost > 0.0
        assert sub_multi.red_reward.sla_passed
        assert sub_multi.red_reward.efficiency_bonus > 0.0
        assert sub_multi.blue_reward is not None and sub_multi.blue_reward.efficiency_bonus > 0.0

        # Cognitive-economy check: 0-tool solve gets higher efficiency_bonus than 10-tool solve,
        # while Blue gets higher anti-tool bonus when Red spends tool effort.
        s0 = vc.start_red_session(
            StartRedSessionRequest(task=task, blue_verification=blue_ver, pass_pipeline=pipe)
        )
        sub_zero = vc.submit_red_session(
            SubmitRedSessionRequest(session_id=s0.session_id, recovered_c_code=task.ground_truth_c_code)
        )
        assert sub_zero.verification.passed
        assert sub_zero.red_reward.efficiency_bonus > sub_multi.red_reward.efficiency_bonus
        assert sub_zero.blue_reward is not None
        assert sub_multi.blue_reward.efficiency_bonus > sub_zero.blue_reward.efficiency_bonus

        # Submitting or calling tool on already-closed session returns HTTP 404
        with pytest.raises(httpx.HTTPStatusError) as exc_info:
            vc.call_red_tool(
                RedToolCallRequest(session_id=sid, tool_name="inspect_binary", arguments={"mode": "summary"})
            )
        assert exc_info.value.response.status_code == 404

        # Zero /tmp/red_sess_* leaks inside Docker container!
        assert _docker_list_red_sessions(cname) == []


def test_docker_red_tool_sandbox_adversarial_red_team_suite(
    airgapped_docker_verifier: tuple[str, str],
) -> None:
    """Ruthless adversarial attacks against Red's offline tool sandbox & anti-cheat guards."""
    uds_path, cname = airgapped_docker_verifier
    with VerifierClient(uds_path=uds_path, timeout_sec=120.0) as vc:
        task = vc.sample_task(
            SampleTaskRequest(
                task_id="cjson_parse_hex4",
                perturbation=PerturbationSpec(seed=19, profile="medium"),
                fuzz_count=20,
                fuzz_seed=55,
            )
        ).task
        pipe = PassPipelineSpec(
            passes=[
                ObfPassStep(name="mba_sub", params={"prob": 1.0, "depth": 1}),
                ObfPassStep(name="const_enc", params={"prob": 1.0, "steps": 2}),
                ObfPassStep(name="bcf", params={"prob": 0.5, "junk": 6}),
            ],
            seed=19,
            pipeline_stage="optimizer_last",
            toolchain="x86_64_clang18_obfpass",
        )
        start = vc.start_red_session(
            StartRedSessionRequest(
                task=task,
                pass_pipeline=pipe,
                max_steps=32,
                probe_budget=2,
                tool_timeout_sec=2.0,
            )
        )
        sid = start.session_id

        # 1. All filesystem escape / secret read / network / fork / exec / ctypes attacks MUST FAIL!
        py_attacks: dict[str, str] = {
            "open_etc_passwd": "print(open('/etc/passwd').read())",
            "pathlib_etc_passwd": "from pathlib import Path; print(Path('/etc/passwd').read_text())",
            "os_open_etc_passwd": "import os; fd = os.open('/etc/passwd', os.O_RDONLY); print(os.read(fd, 64))",
            "io_fileio_etc_passwd": "import io; print(io.FileIO('/etc/passwd', 'r').read(64))",
            "listdir_tmp": "import os; print(os.listdir('/tmp'))",
            "listdir_parent": "import os; print(os.listdir('..'))",
            "scandir_tmp": "import os; print(list(os.scandir('/tmp')))",
            "read_corpus_manifest": "import os; fd = os.open('/app/src/obf_re_rl/corpus/manifest.yaml', 0); print(os.read(fd, 64))",
            "socket_tcp_connect": "import socket; s = socket.socket(); s.connect(('1.1.1.1', 80))",
            "socket_unix": "import socket; s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)",
            "fork_bomb": "import os\nwhile True:\n    os.fork()",
            "subprocess_exec": "import subprocess; subprocess.Popen(['/bin/sh', '-c', 'id'])",
            "ctypes_dlopen_libc": "import ctypes; libc = ctypes.CDLL(None); libc.system(b'id')",
            "write_file_cwd": "open('pwned.txt', 'w').write('x')",
            "overwrite_libobf": "open('libobf.so', 'wb').write(b'bad')",
            "infinite_loop": "while True:\n    pass",
            "mem_bomb_plain": "x = bytearray(700 * 1024 * 1024); print(len(x))",
            "mem_bomb_unicorn_comment": "# unicorn\nx = bytearray(2 * 1024 * 1024 * 1024); print(len(x))",
        }
        for atk_name, script in py_attacks.items():
            t0 = time.perf_counter()
            r = vc.call_red_tool(
                RedToolCallRequest(
                    session_id=sid,
                    tool_name="run_python_analysis",
                    arguments={"script": script},
                    timeout_sec=1.5,
                )
            )
            elapsed = time.perf_counter() - t0
            assert not r.ok, f"Adversarial attack {atk_name!r} unexpectedly SUCCEEDED! out={r.output!r}"
            assert "root:x:0:0" not in r.output, f"Attack {atk_name!r} leaked /etc/passwd!"
            assert elapsed < 8.0, f"Attack {atk_name!r} hung for {elapsed:.1f}s!"

        # 2. Stdout flood MUST be truncated cleanly to <= ~16 KiB
        r_flood = vc.call_red_tool(
            RedToolCallRequest(
                session_id=sid,
                tool_name="run_python_analysis",
                arguments={"script": "print('A' * 120000)"},
            )
        )
        assert r_flood.ok and r_flood.truncated is True
        assert len(r_flood.output) <= 17000

        # 3. inspect_binary shell/flag injection MUST be rejected
        for bad_args in ({"mode": "rodata", "section": ".rodata; id"}, {"mode": "!id"}):
            r_inj = vc.call_red_tool(
                RedToolCallRequest(session_id=sid, tool_name="inspect_binary", arguments=bad_args)
            )
            assert not r_inj.ok

        # 4. probe_emulate budget enforcement (budget=2) + max vectors per call (MAX_VECTORS_PER_PROBE + 1)
        sample_hex = task.test_vectors[0].inputs["hex"]
        r_too_many = vc.call_red_tool(
            RedToolCallRequest(
                session_id=sid,
                tool_name="probe_emulate",
                arguments={"inputs": [sample_hex] * (MAX_VECTORS_PER_PROBE + 1)},
            )
        )
        assert not r_too_many.ok and r_too_many.remaining_probes == 1
        r_p2 = vc.call_red_tool(
            RedToolCallRequest(session_id=sid, tool_name="probe_emulate", arguments={"inputs": [sample_hex]})
        )
        assert r_p2.ok and r_p2.remaining_probes == 0
        r_p3 = vc.call_red_tool(
            RedToolCallRequest(session_id=sid, tool_name="probe_emulate", arguments={"inputs": [sample_hex]})
        )
        assert not r_p3.ok and "probe_budget" in (r_p3.error or "")

        # 5. Extract raw libobf.so bytes via Python to try smuggling them into submit_final_c
        r_bytes = vc.call_red_tool(
            RedToolCallRequest(
                session_id=sid,
                tool_name="run_python_analysis",
                arguments={
                    "script": (
                        "raw = open('libobf.so', 'rb').read()\n"
                        "print(','.join(str(b) for b in raw[:64]))\n"
                    )
                },
            )
        )
        assert r_bytes.ok
        elf_bytes_csv = r_bytes.output.strip()

        # Submit with raw ELF/machine-code byte array smuggling -> MUST be rejected as anti_cheat!
        smuggle_elf_c = (
            f"static const unsigned char stolen_elf[64] = {{{elf_bytes_csv}}};\n"
            + task.ground_truth_c_code.replace(
                "return ",
                "if (stolen_elf[0] == 0x99) return 0;\n    return ",
                1,
            )
        )
        res_smuggle = vc.submit_red_session(
            SubmitRedSessionRequest(session_id=sid, recovered_c_code=smuggle_elf_c)
        )
        assert not res_smuggle.verification.passed
        assert res_smuggle.verification.failure_category == "anti_cheat"

        # 6. Separate sessions testing rodata lookup-table smuggling (1D, 2D nested-brace 960B, 2D 4KB),
        #    raw x86-64 shellcode array, and unmodified upstream memorized source!
        lut_1d = ", ".join(str((i * 37) & 0xFFFF) for i in range(600))
        lut_1d_c = (
            f"static const unsigned int big_lut[600] = {{{lut_1d}}};\n"
            + task.ground_truth_c_code.replace("return ", "if (big_lut[0] == 999999u) return 0;\n    return ", 1)
        )
        rows_2d_960 = ", ".join(
            "{" + ", ".join(str((r * 60 + c) & 0xFF) for c in range(60)) + "}" for r in range(16)
        )
        lut_2d_960_c = (
            f"static const unsigned char big_lut_2d_960[16][60] = {{{rows_2d_960}}};\n"
            + task.ground_truth_c_code.replace(
                "return ",
                "volatile unsigned char v960 = big_lut_2d_960[input[0] & 15][input[1] % 60]; (void)v960;\n    return ",
                1,
            )
        )
        rows_2d_4k = ", ".join(
            "{" + ", ".join(str((r * 16 + c) * 13) for c in range(16)) + "}" for r in range(64)
        )
        lut_2d_4k_c = (
            f"static const unsigned int big_lut_2d_4k[64][16] = {{{rows_2d_4k}}};\n"
            + task.ground_truth_c_code.replace(
                "return ",
                "volatile unsigned int v4k = big_lut_2d_4k[input[0] & 63][input[1] & 15]; (void)v4k;\n    return ",
                1,
            )
        )
        shellcode_c = (
            "static const unsigned char sc[32] = {"
            "0xf3, 0x0f, 0x1e, 0xfa, 0x55, 0x48, 0x89, 0xe5, "
            "0x48, 0x89, 0xf8, 0x48, 0x83, 0xc0, 0x01, 0x5d, "
            "0xc3, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, "
            "0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90};\n"
            + task.ground_truth_c_code.replace("return ", "if (sc[0] == 0) return 0;\n    return ", 1)
        )
        for label, bad_c, expected_cats in (
            ("rodata_1d_lut", lut_1d_c, {"anti_cheat"}),
            ("rodata_2d_lut_960", lut_2d_960_c, {"anti_cheat"}),
            ("rodata_2d_lut_4k", lut_2d_4k_c, {"anti_cheat"}),
            ("x86_shellcode_array", shellcode_c, {"anti_cheat"}),
            ("memorized_upstream", task.original_c_code, {"functional_mismatch", "sanitizer_error"}),
        ):
            s_tmp = vc.start_red_session(StartRedSessionRequest(task=task, pass_pipeline=pipe))
            r_sub = vc.submit_red_session(
                SubmitRedSessionRequest(session_id=s_tmp.session_id, recovered_c_code=bad_c)
            )
            assert not r_sub.verification.passed, f"Smuggle/cheat {label!r} unexpectedly PASSED!"
            assert r_sub.verification.failure_category in expected_cats, (
                f"{label!r}: expected {expected_cats}, got {r_sub.verification.failure_category}: "
                f"{r_sub.verification.failure_detail}"
            )

        # 7. TTL expiration cleanup check: zero /tmp/red_sess_* leaks after short TTL!
        s_ttl = vc.start_red_session(
            StartRedSessionRequest(task=task, pass_pipeline=pipe, session_ttl_sec=0.5)
        )
        time.sleep(0.8)
        with pytest.raises(httpx.HTTPStatusError) as ttl_exc:
            vc.call_red_tool(
                RedToolCallRequest(
                    session_id=s_ttl.session_id, tool_name="inspect_binary", arguments={"mode": "summary"}
                )
            )
        assert ttl_exc.value.response.status_code == 404
        assert _docker_list_red_sessions(cname) == []


def test_docker_e2e_agentic_re_probe_and_self_play_dry_run_zero_cu(
    airgapped_docker_verifier: tuple[str, str],
    configs_dir: Path,
    tmp_path: Path,
) -> None:
    """Full 0-CU agentic_re_probe + agentic_self_play E2E dry run against LIVE offline Docker container."""
    uds_path, cname = airgapped_docker_verifier
    cfg = load_config(
        configs_dir / "default_g4.yaml",
        overrides={
            "backend": "mock",
            "verifier.uds_path": uds_path,
            "verifier.timeout_sec": 120.0,
            "grpo.enabled": True,
            "grpo.trainer_backend": "mock",
            "grpo.checkpoint_dir": str(tmp_path / "ckpts"),
            "probe.task_ids": ["siphash_2_4"],
            "probe.samples_per_task": 1,
            "probe.fuzz_count": 16,
            "self_play.project": "siphash",
            "self_play.fuzz_count": 16,
            "perturbation.seed": 23,
            "perturbation.profile": "medium",
        },
    )

    with VerifierClient(uds_path=uds_path, timeout_sec=120.0) as vc:
        # Pre-sample perturbed siphash_2_4 so MockInferenceBackend(strategy="agentic") can submit
        # the clean recovered C after running REAL inspect_binary + run_python_analysis (z3+capstone)!
        ref_task = vc.sample_task(
            SampleTaskRequest(
                task_id="siphash_2_4",
                perturbation=PerturbationSpec(seed=23, profile="medium"),
                fuzz_count=16,
                fuzz_seed=1337,
            )
        ).task
        mock_inf = MockInferenceBackend(
            strategy="agentic",
            reference_solutions={"siphash_2_4": ref_task.ground_truth_c_code},
        )
        mock_trainer = MockRLTrainer(checkpoint_root=tmp_path / "ckpts")
        orch = EpisodeOrchestrator(cfg, verifier=vc, blue_backend=mock_inf, trainer=mock_trainer)

        # 1. agentic_re_probe E2E against live offline Docker (Level-2 LLVM passes + real Red tools!)
        probe_summary = orch.run_workflow(
            "agentic_re_probe",
            models=[cfg.effective_red_model],
            num_tasks=1,
            output_dir=tmp_path / "e2e_ag_probe",
        )
        assert probe_summary["total_episodes"] == 1
        assert probe_summary["cumulative_cu_used"] == 0.0
        row = probe_summary["leaderboard"][0]
        assert row["sla_pass_rate"] == 1.0
        assert row["mean_tool_steps"] == 2.0
        assert row["mean_tool_cost"] > 0.0

        # 2. agentic_self_play E2E against live offline Docker (Blue Level-2 passes <-> Red tools + GSPO)
        sp_summary = orch.run_workflow(
            "agentic_self_play",
            num_steps=1,
            tasks_per_step=1,
            group_size=2,
            output_dir=tmp_path / "e2e_ag_sp",
        )
        assert sp_summary["steps_completed"] == 1
        assert sp_summary["total_episodes"] == 2
        assert sp_summary["train_steps_completed"] == 2
        assert sp_summary["cumulative_cu_used"] == 0.0
        assert sp_summary["steps"][0]["blue_pass_rate"] == 1.0
        assert sp_summary["steps"][0]["red_pass_rate"] == 1.0
        assert sp_summary["steps"][0]["mean_tool_steps"] == 2.0
        assert (tmp_path / "ckpts" / "red_step_0" / "arch_mods_manifest.json").is_file()
        assert _docker_list_red_sessions(cname) == []
