#!/usr/bin/env python3
"""Standalone decoupled LoRA GRPO update script for Colab/remote GPUs.

Consumes a locally-scored ``RolloutBatch`` JSON file (where all compilation,
sandboxing, differential testing, and reward scoring already ran inside the
local Docker verifier) and runs a GPU-only LoRA GRPO policy gradient update
with KL anchoring against the frozen base policy (using ``disable_adapter()``
so no second copy of base weights is needed in VRAM).

Supports:
    - Unsloth (``FastLanguageModel``) when installed, with clean fallback to
      standard Hugging Face ``transformers`` + ``peft`` + ``bitsandbytes``.
    - T4 (FP16 + 4-bit QLoRA + GradScaler) and L4/A100 (native BF16 LoRA/QLoRA).
    - Checkpoint saving, optional ``.tar.gz`` packaging for ``colab download``,
      resuming from an existing LoRA adapter archive, and Hall-of-Fame snapshots.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import sys
import tarfile
import time
from collections import defaultdict
from pathlib import Path
from typing import Any


def _env_bool(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def compute_group_advantages(
    samples: list[dict[str, Any]],
    eps: float = 1e-6,
) -> list[float]:
    """Compute GRPO group-relative normalized advantages for each rollout sample.

    For each ``group_id`` (falling back to ``task_id``):
        A_i = (r_i - mean(r_g)) / (std(r_g) + eps)

    If a sample already carries a non-null ``advantage``, that value is preserved.
    If all rewards in a multi-sample group are equal (std <= eps), advantages in
    that group are 0.0. For singleton groups, advantages are centered around the
    global batch mean.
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
            else:
                advantages[i] = (r - mean_r) / (std_r + eps)

    return advantages


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Decoupled GPU LoRA GRPO update worker consuming locally-scored rollouts."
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
        default=float(os.environ.get("OBF_RE_RL_CLIP_EPS", "0.2")),
        help="PPO/GRPO ratio clipping epsilon.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        default=_env_bool("OBF_RE_RL_DRY_RUN", False),
        help="Compute group advantages and write mock checkpoint metadata without CUDA.",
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


def _load_trainable_model(
    model_cfg: dict[str, Any],
    batch: dict[str, Any],
    resume_adapter_dir: str | None,
    trainer_engine: str,
) -> tuple[Any, Any, Any, str, bool]:
    """Load base model + LoRA adapter cleanly for T4 (FP16/4bit) or L4/A100 (BF16)."""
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
    max_seq_len = int(model_cfg.get("max_model_len", 8192))
    quant = str(model_cfg.get("quantization", "none"))
    load_in_4bit = quant in {"nf4", "fp4"} or (cuda_ok and not supports_bf16)
    lora_rank = int(batch.get("lora_rank", 16))
    lora_alpha = int(batch.get("lora_alpha", 32))
    trust_remote = bool(model_cfg.get("trust_remote_code", False))

    use_unsloth = trainer_engine == "unsloth"
    if trainer_engine == "auto":
        try:
            import unsloth  # type: ignore[import-not-found]  # noqa: F401

            use_unsloth = cuda_ok
        except Exception:
            use_unsloth = False

    if use_unsloth:
        from unsloth import FastLanguageModel  # type: ignore[import-not-found]

        load_target = resume_adapter_dir or model_id
        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=load_target,
            max_seq_length=max_seq_len,
            dtype=torch_dtype,
            load_in_4bit=load_in_4bit,
            trust_remote_code=trust_remote,
        )
        if not resume_adapter_dir:
            model = FastLanguageModel.get_peft_model(
                model,
                r=lora_rank,
                lora_alpha=lora_alpha,
                lora_dropout=0.0,
                target_modules=[
                    "q_proj",
                    "k_proj",
                    "v_proj",
                    "o_proj",
                    "gate_proj",
                    "up_proj",
                    "down_proj",
                ],
                use_gradient_checkpointing="unsloth",
                random_state=42,
            )
        engine_used = "unsloth"
    else:
        from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training  # type: ignore[import-not-found]
        from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore[import-not-found]

        tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=trust_remote)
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
            base_model = AutoModelForCausalLM.from_pretrained(model_id, **load_kwargs)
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
            base_model = AutoModelForImageTextToText.from_pretrained(model_id, **load_kwargs)
        if load_in_4bit and cuda_ok:
            base_model = prepare_model_for_kbit_training(base_model)
        if resume_adapter_dir:
            model = PeftModel.from_pretrained(base_model, resume_adapter_dir, is_trainable=True)
        else:
            lora_cfg = LoraConfig(
                r=lora_rank,
                lora_alpha=lora_alpha,
                lora_dropout=0.0,
                bias="none",
                task_type="CAUSAL_LM",
                target_modules=[
                    "q_proj",
                    "k_proj",
                    "v_proj",
                    "o_proj",
                    "gate_proj",
                    "up_proj",
                    "down_proj",
                ],
            )
            model = get_peft_model(base_model, lora_cfg)
        engine_used = "peft"

    if tokenizer.pad_token is None and tokenizer.eos_token is not None:
        tokenizer.pad_token = tokenizer.eos_token

    return model, tokenizer, torch_dtype, engine_used, dtype_name == "float16"


def _completion_token_logprobs(
    model: Any,
    input_ids: Any,
    prompt_len: int,
) -> Any:
    """Compute per-token log-probabilities over the completion span."""
    import torch  # type: ignore[import-not-found]

    outputs = model(input_ids=input_ids)
    # logits[:, t, :] predicts token at t+1
    shift_logits = outputs.logits[:, :-1, :].float()
    shift_labels = input_ids[:, 1:]
    log_probs = torch.nn.functional.log_softmax(shift_logits, dim=-1)
    token_lp = log_probs.gather(dim=-1, index=shift_labels.unsqueeze(-1)).squeeze(-1)
    start_idx = max(prompt_len - 1, 0)
    return token_lp[:, start_idx:]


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

    advantages = compute_group_advantages(samples)
    mean_reward = sum(float(s["reward"]) for s in samples) / len(samples)

    model_cfg = dict(batch["model"])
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
    )
    model.train()

    lr = float(batch.get("learning_rate", 1e-5))
    kl_coef = float(batch.get("kl_coef", 0.04))
    max_seq_len = int(model_cfg.get("max_model_len", 8192))

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=0.01)
    scaler = torch.cuda.amp.GradScaler(enabled=use_fp16_scaler and torch.cuda.is_available())

    # Pre-tokenize and compute reference & old-policy logprobs once before updates.
    prepared: list[dict[str, Any]] = []
    device = next(model.parameters()).device
    for sample, adv in zip(samples, advantages, strict=True):
        prompt_str = _format_messages(tokenizer, sample.get("messages") or [])
        completion_str = str(sample.get("completion", ""))
        prompt_ids = tokenizer(prompt_str, add_special_tokens=False)["input_ids"]
        comp_ids = tokenizer(completion_str, add_special_tokens=False)["input_ids"]
        if not comp_ids:
            continue
        # Preserve completion tokens by truncating prompt prefix if needed.
        if len(prompt_ids) + len(comp_ids) > max_seq_len:
            keep_prompt = max(1, max_seq_len - len(comp_ids))
            prompt_ids = prompt_ids[-keep_prompt:]
            if len(prompt_ids) + len(comp_ids) > max_seq_len:
                comp_ids = comp_ids[: max_seq_len - len(prompt_ids)]
        if not comp_ids:
            continue

        full_ids = torch.tensor([prompt_ids + comp_ids], dtype=torch.long, device=device)
        prompt_len = len(prompt_ids)

        with torch.no_grad():
            old_lp = _completion_token_logprobs(model, full_ids, prompt_len).detach()
            if kl_coef > 0.0 and hasattr(model, "disable_adapter"):
                with model.disable_adapter():
                    ref_lp = _completion_token_logprobs(model, full_ids, prompt_len).detach()
            else:
                ref_lp = old_lp.clone()

        prepared.append(
            {
                "input_ids": full_ids,
                "prompt_len": prompt_len,
                "advantage": adv,
                "old_lp": old_lp,
                "ref_lp": ref_lp,
            }
        )

    if not prepared:
        raise ValueError("No valid tokenized rollout samples available for GRPO update.")

    total_loss = 0.0
    total_kl = 0.0
    total_updates = 0
    grad_accum = max(1, int(args.grad_accum_steps))
    clip_eps = float(args.clip_eps)

    optimizer.zero_grad(set_to_none=True)
    for _epoch in range(max(1, int(args.epochs))):
        for step_idx, item in enumerate(prepared):
            adv_val = float(item["advantage"])
            new_lp = _completion_token_logprobs(model, item["input_ids"], item["prompt_len"])
            old_lp = item["old_lp"]
            ref_lp = item["ref_lp"]

            log_ratio = torch.clamp(new_lp - old_lp, min=-10.0, max=10.0)
            ratio = torch.exp(log_ratio)
            clipped_ratio = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps)

            adv_t = torch.tensor(adv_val, dtype=torch.float32, device=device)
            pg_obj = torch.minimum(ratio * adv_t, clipped_ratio * adv_t)
            pg_loss = -pg_obj.mean()

            # Unbiased k3 KL estimator: exp(ref - pi) - (ref - pi) - 1 >= 0
            ref_diff = torch.clamp(ref_lp - new_lp, min=-10.0, max=10.0)
            kl_est = (torch.exp(ref_diff) - ref_diff - 1.0).mean()

            loss = (pg_loss + kl_coef * kl_est) / grad_accum
            scaler.scale(loss).backward()

            total_loss += float((pg_loss + kl_coef * kl_est).detach().item())
            total_kl += float(kl_est.detach().item())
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
        else None
    )
    wall_sec = round(time.perf_counter() - t0, 3)

    return {
        "batch_id": str(batch["batch_id"]),
        "step": int(batch["step"]),
        "role": str(batch["role"]),
        "trainer_backend": str(batch.get("trainer_backend", "colab_grpo")),
        "loss": round(total_loss / max(total_updates, 1), 6),
        "kl_divergence": round(total_kl / max(total_updates, 1), 6),
        "mean_reward": round(mean_reward, 6),
        "checkpoint_path": str(out_dir),
        "peak_vram_gb": peak_vram,
        "wall_time_sec": wall_sec,
        "estimated_cu_used": 0.0,
        "metrics": {
            "num_samples": float(len(prepared)),
            "advantage_std": float(
                math.sqrt(
                    sum((a - (sum(advantages) / len(advantages))) ** 2 for a in advantages)
                    / max(len(advantages), 1)
                )
            ),
            "engine_unsloth": 1.0 if engine_used == "unsloth" else 0.0,
        },
        "error": None,
    }


def run_dry(batch: dict[str, Any], args: argparse.Namespace, out_dir: Path) -> dict[str, Any]:
    samples = list(batch.get("samples") or [])
    advantages = compute_group_advantages(samples)
    mean_reward = (
        sum(float(s["reward"]) for s in samples) / len(samples) if samples else 0.0
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "adapter_config.json").write_text(
        json.dumps(
            {
                "dry_run": True,
                "base_model_name_or_path": batch["model"]["model_id"],
                "r": batch.get("lora_rank", 16),
                "lora_alpha": batch.get("lora_alpha", 32),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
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
        "loss": 0.0,
        "kl_divergence": 0.0,
        "mean_reward": round(mean_reward, 6),
        "checkpoint_path": str(out_dir),
        "peak_vram_gb": 0.0,
        "wall_time_sec": 0.01,
        "estimated_cu_used": 0.0,
        "metrics": {
            "num_samples": float(len(samples)),
            "mean_abs_advantage": round(
                sum(abs(a) for a in advantages) / max(len(advantages), 1), 6
            ),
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
