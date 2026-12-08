#!/usr/bin/env python3
"""Standalone single-GPU & multi-instance vLLM OpenAI-compatible server bootstrapper.

Runs ONLY OpenAI-compatible inference server(s) (``/v1/chat/completions``,
``/v1/completions``, ``/v1/models``) on a remote GPU runtime while compilation,
sandboxing, and reward verification stay strictly local.

Supports two high-spec Single-GPU Multi-Instance modes on 96GB G4 / 80GB A100 / H100:
    - **Mode 1 (Shared Engine Continuous Batching)**: 1 high-spec vLLM engine with
      64K–128K full open context, ``--enable-prefix-caching``, and ``max_num_seqs=32..128``
      serving 16–64 concurrent async RE agent instances simultaneously.
    - **Mode 2 (Multi-Engine Single-GPU Packing)**: ``--instances-per-gpu 2|3`` (or
      multiple ``--instance-model`` flags) launches isolated ``vllm serve`` processes
      on the SAME GPU with disjoint ports (``base_port + idx``) and cleanly split
      ``--gpu-memory-utilization`` (e.g., ``0.44 + 0.44`` for dual 8B–14B or Red+Blue
      packing, or weighted ``0.55 + 0.33`` for FP8 30B MoE + 8B on one 96GB G4).

Auto-adapts precision and flags for:
    - T4 (Turing sm_75, FP16/4-bit, no native BF16)
    - L4 (Ada sm_89, BF16/FP8, 24GB)
    - G4 (Blackwell RTX PRO 6000 sm_120, 96GB BF16/FP8; forces BF16 KV cache to avoid vllm#41651)
    - A100 / A100_80GB / H100 (Ampere/Hopper, BF16, 40/80GB)
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Sequence
from pathlib import Path
from typing import Any

HYBRID_MAMBA_MAX_NUM_SEQS: int = 32

_HYBRID_MAMBA_MODEL_TOKENS: tuple[str, ...] = (
    "qwen3.5",
    "qwen3_5",
    "qwen-3.5",
    "qwen3.6",
    "qwen3_6",
    "qwen-3.6",
    "qwen3.8",
    "qwen3_8",
    "qwen-3.8",
    "mamba",
    "deltanet",
    "jamba",
    "zamba",
    "bamba",
    "nemotron-h",
    "nemotron_h",
    "granite-4",
    "granite4",
    "spark-x2",
)

_VLM_LANGUAGE_ONLY_TOKENS: tuple[str, ...] = (
    "qwen3.5",
    "qwen3_5",
    "qwen-3.5",
    "qwen3.6",
    "qwen3_6",
    "qwen-3.6",
    "qwen3.8",
    "qwen3_8",
    "qwen-3.8",
)

_TINY_KV_LONG_CTX_TOKENS: tuple[str, ...] = (
    "qwen3-coder-30b",
    "qwen3_coder_30b",
    "autodecompiler-30b",
    "deepseek-r1-0528-qwen3-8b",
    "deepseek-r1-distill-qwen-7b",
    "qwen3-14b",
    "qwen3-4b",
    "qwen3.5-4b",
    "gpt-oss-20b",
    "gemma-4-26b",
    "glm-4.7-flash",
)


def _env_bool(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def is_hybrid_mamba_model(model_id: str) -> bool:
    """Return True for hybrid Mamba/GatedDeltaNet/SSM models (e.g. Qwen3.5/3.6/3.8)."""
    lower = model_id.lower()
    return any(tok in lower for tok in _HYBRID_MAMBA_MODEL_TOKENS)


def needs_language_model_only(model_id: str) -> bool:
    """Return True for VLM-wrapped text models where vision towers should be skipped."""
    lower = model_id.lower()
    return any(tok in lower for tok in _VLM_LANGUAGE_ONLY_TOKENS)


def detect_gpu_capabilities() -> tuple[bool, bool, str]:
    """Return ``(supports_bf16, is_sm120_g4, gpu_name)`` without crashing if torch is absent."""
    try:
        import torch  # type: ignore[import-not-found]

        if not torch.cuda.is_available():
            return False, False, "cpu"
        props = torch.cuda.get_device_properties(0)
        name = str(props.name)
        supports_bf16 = int(props.major) >= 8 and bool(torch.cuda.is_bf16_supported())
        is_sm120 = int(props.major) == 12 or "RTX PRO 6000" in name.upper()
        return supports_bf16, is_sm120, name
    except Exception:
        return False, False, "unknown"


def detect_gpu_vram_gb() -> float:
    """Return total VRAM in GiB for CUDA device 0, or 0.0 if unavailable."""
    try:
        import torch  # type: ignore[import-not-found]

        if not torch.cuda.is_available():
            return 0.0
        props = torch.cuda.get_device_properties(0)
        return round(props.total_memory / (1024**3), 2)
    except Exception:
        return 0.0


def detect_bf16_support() -> tuple[bool, str]:
    """Return ``(supports_bf16, gpu_name)`` without crashing if torch is absent."""
    bf16, _sm120, name = detect_gpu_capabilities()
    return bf16, name


def infer_reasoning_parser(model_id: str) -> str | None:
    lower = model_id.lower()
    if "deepseek-r1" in lower:
        return "deepseek_r1"
    if "qwen4" in lower:
        return "qwen4"
    if "qwen3" in lower and "coder" not in lower:
        return "qwen3"
    if "glm-4" in lower:
        return "glm45"
    if "nemotron" in lower:
        return "nano_v3"
    if "ministral" in lower or "magistral" in lower:
        return "mistral"
    return None


def infer_tool_call_parser(model_id: str) -> str | None:
    lower = model_id.lower()
    if (
        "qwen3-coder" in lower
        or "qwen3.5" in lower
        or "qwen3.6" in lower
        or "qwen3.8" in lower
        or "autodecompiler-30b" in lower
    ):
        return "qwen3_coder"
    if "qwen3" in lower:
        return "hermes"
    if "devstral" in lower or "ministral" in lower or "magistral" in lower:
        return "mistral"
    if "glm-4.7" in lower:
        return "glm47"
    return None


def recommend_context_and_concurrency(
    model_id: str,
    *,
    gpu_tier: str = "",
    vram_gb: float = 0.0,
    instances_per_gpu: int = 1,
) -> tuple[int, int]:
    """Recommend open ``(max_model_len, max_num_seqs)`` tailored to GPU VRAM & model KV footprint.

    Eliminates legacy 4K/8K chokeholds on high-spec GPUs (G4 96GB, A100-80GB, H100)
    while respecting hybrid Mamba/DeltaNet recurrent state cache limits.
    """
    tier = gpu_tier.strip().upper()
    n_inst = max(1, int(instances_per_gpu))
    lower = model_id.lower()
    is_hybrid = is_hybrid_mamba_model(model_id)
    is_tiny_kv = any(tok in lower for tok in _TINY_KV_LONG_CTX_TOKENS)

    # Infer effective VRAM tier when vram_gb is unset (e.g. dry-run / planning mode).
    effective_vram = float(vram_gb)
    if effective_vram <= 0.0:
        effective_vram = {
            "G4": 96.0,
            "H100": 80.0,
            "A100_80GB": 80.0,
            "A100": 40.0,
            "L4": 24.0,
            "T4": 16.0,
        }.get(tier, 80.0 if tier else 24.0)

    if tier == "T4" or effective_vram <= 18.0:
        max_len = 8192 if n_inst == 1 else 4096
        max_seqs = 8 if n_inst == 1 else 4
    elif tier == "L4" or effective_vram <= 28.0:
        if n_inst == 1:
            max_len = 32768 if is_tiny_kv else 24576
            max_seqs = 32 if is_hybrid else 32
        else:
            max_len = 16384
            max_seqs = 16
    elif tier == "A100" and effective_vram < 70.0:
        if n_inst == 1:
            max_len = 65536 if is_tiny_kv else 32768
            max_seqs = 32 if is_hybrid else 64
        else:
            max_len = 32768
            max_seqs = 24
    else:
        # High-spec 80GB–96GB tier: G4 96GB Blackwell, A100-80GB, H100-80GB
        if n_inst == 1:
            if is_tiny_kv:
                max_len = 131072
                max_seqs = 32 if is_hybrid else 64
            elif "qwen3.6-35b" in lower:
                # DeltaNet hybrid MoE: 64K–128K context with 64K default for generous concurrent KV headroom
                max_len = 65536
                max_seqs = 32
            else:
                max_len = 65536
                max_seqs = 32 if is_hybrid else 64
        elif n_inst == 2:
            max_len = 65536
            max_seqs = 32 if not is_hybrid else 24
        else:
            max_len = 32768
            max_seqs = 16

    if is_hybrid:
        max_seqs = min(max_seqs, HYBRID_MAMBA_MAX_NUM_SEQS)
    return max_len, max_seqs


def build_vllm_command(
    args: argparse.Namespace,
    supports_bf16: bool,
    *,
    is_sm120_g4: bool = False,
) -> list[str]:
    """Construct the exact ``python -m vllm.entrypoints.openai.api_server`` argv."""
    dtype = args.dtype
    if dtype == "auto":
        dtype = "bfloat16" if supports_bf16 else "half"
    elif dtype == "bfloat16" and not supports_bf16:
        print(
            "[serve_vllm] WARNING: GPU does not support native BF16; coercing dtype to 'half' (FP16).",
            file=sys.stderr,
        )
        dtype = "half"
    elif dtype == "float16":
        dtype = "half"

    gpu_tier = str(getattr(args, "gpu_tier", "") or "")
    rec_len, rec_seqs = recommend_context_and_concurrency(
        args.model_id,
        gpu_tier=gpu_tier or ("G4" if is_sm120_g4 else ""),
        instances_per_gpu=max(1, int(getattr(args, "instances_per_gpu", 1) or 1)),
    )
    max_model_len = int(args.max_model_len) if int(args.max_model_len) > 0 else rec_len
    max_num_seqs = int(args.max_num_seqs) if int(args.max_num_seqs) > 0 else rec_seqs
    if is_hybrid_mamba_model(args.model_id) and max_num_seqs > HYBRID_MAMBA_MAX_NUM_SEQS:
        print(
            f"[serve_vllm] WARNING: Capping max_num_seqs={max_num_seqs} -> "
            f"{HYBRID_MAMBA_MAX_NUM_SEQS} for hybrid Mamba/DeltaNet model {args.model_id!r}.",
            file=sys.stderr,
        )
        max_num_seqs = HYBRID_MAMBA_MAX_NUM_SEQS

    cmd: list[str] = [
        sys.executable,
        "-m",
        "vllm.entrypoints.openai.api_server",
        "--model",
        args.model_id,
        "--host",
        args.host,
        "--port",
        str(args.port),
        "--dtype",
        dtype,
        "--max-model-len",
        str(max_model_len),
        "--gpu-memory-utilization",
        str(round(float(args.gpu_memory_utilization), 4)),
        "--max-num-seqs",
        str(max_num_seqs),
    ]

    if args.api_key:
        cmd.extend(["--api-key", args.api_key])

    quant = args.quantization
    if quant in {"awq", "gptq", "fp8"}:
        cmd.extend(["--quantization", quant])
    elif quant in {"nf4", "fp4", "int8", "bitsandbytes"}:
        cmd.extend(["--quantization", "bitsandbytes", "--load-format", "bitsandbytes"])

    # Blackwell G4 (sm_120) guard: keep KV cache in BF16 (auto), never fp8 (vllm#41651).
    kv_cache_dtype = str(getattr(args, "kv_cache_dtype", "auto") or "auto")
    if (is_sm120_g4 or gpu_tier.upper() == "G4") and "fp8" in kv_cache_dtype.lower():
        print(
            "[serve_vllm] WARNING: Blocking fp8 KV cache on G4/sm_120 (vllm#41651); forcing 'auto' (BF16).",
            file=sys.stderr,
        )
        kv_cache_dtype = "auto"
    if kv_cache_dtype and kv_cache_dtype != "auto":
        cmd.extend(["--kv-cache-dtype", kv_cache_dtype])
    elif is_sm120_g4 or gpu_tier.upper() == "G4":
        cmd.extend(["--kv-cache-dtype", "auto"])

    if getattr(args, "enable_prefix_caching", True):
        cmd.append("--enable-prefix-caching")

    if getattr(args, "enable_sleep_mode", False):
        cmd.append("--enable-sleep-mode")

    if getattr(args, "language_model_only", False) or needs_language_model_only(args.model_id):
        cmd.append("--language-model-only")

    if args.trust_remote_code:
        cmd.append("--trust-remote-code")

    if args.enforce_eager:
        cmd.append("--enforce-eager")

    if args.lora_module:
        cmd.append("--enable-lora")
        cmd.extend(["--lora-modules", *args.lora_module])

    parser_name = args.reasoning_parser
    if parser_name == "auto":
        parser_name = infer_reasoning_parser(args.model_id)
    if parser_name:
        cmd.extend(["--enable-reasoning", "--reasoning-parser", parser_name])

    tool_parser = getattr(args, "tool_call_parser", "")
    if tool_parser == "auto":
        tool_parser = infer_tool_call_parser(args.model_id) or ""
    if tool_parser:
        cmd.extend(["--enable-auto-tool-choice", "--tool-call-parser", tool_parser])

    if args.extra_args:
        cmd.extend(args.extra_args)

    return cmd


def plan_single_gpu_instances(
    model_ids: Sequence[str],
    *,
    instances_per_gpu: int = 1,
    base_port: int = 8000,
    host: str = "127.0.0.1",
    total_gpu_memory_utilization: float = 0.90,
    per_instance_overhead: float = 0.02,
    gpu_tier: str = "G4",
    vram_gb: float = 0.0,
    supports_bf16: bool = True,
    is_sm120_g4: bool | None = None,
    dtype: str = "auto",
    quantizations: Sequence[str] | None = None,
    max_model_lens: Sequence[int] | None = None,
    max_num_seqs_list: Sequence[int] | None = None,
    memory_weights: Sequence[float] | None = None,
    api_key: str = "EMPTY",
    enable_prefix_caching: bool = True,
    enable_sleep_mode: bool = False,
    kv_cache_dtype: str = "auto",
    trust_remote_code: bool = False,
    enforce_eager: bool = False,
    reasoning_parser: str = "",
    tool_call_parser: str = "",
    log_dir: str = "/tmp",
    extra_args: Sequence[str] = (),
) -> list[dict[str, Any]]:
    """Plan 1..N isolated ``vllm serve`` instances packed onto a SINGLE high-spec GPU.

    Guarantees:
        - Disjoint TCP ports (``base_port + i`` for ``i in 0..N-1``).
        - Safe split of ``gpu_memory_utilization`` whose sum never exceeds
          ``total_gpu_memory_utilization`` (e.g. ``0.44 + 0.44 = 0.88`` for 2 equal
          instances on a 96GB G4, leaving ~12% VRAM headroom for CUDA contexts).
        - Open 64K–128K context windows on G4/A100-80GB/H100 + ``--enable-prefix-caching``.
        - Blackwell ``G4`` / ``sm_120`` BF16 KV cache guard (``kv_cache_dtype="auto"``).
    """
    if not model_ids:
        raise ValueError("plan_single_gpu_instances requires at least one model_id.")

    n_inst = max(1, int(instances_per_gpu), len(model_ids))
    if n_inst > 4:
        raise ValueError(f"instances_per_gpu={n_inst} exceeds safe single-GPU limit of 4.")

    expanded_models = [model_ids[i % len(model_ids)] for i in range(n_inst)]
    expanded_quants = [
        (quantizations[i] if quantizations and i < len(quantizations) else (quantizations[0] if quantizations else "none"))
        for i in range(n_inst)
    ]

    capped_total = min(0.95, max(0.20, float(total_gpu_memory_utilization)))
    if n_inst == 1:
        utils = [round(capped_total, 4)]
    else:
        usable = max(0.15 * n_inst, capped_total - float(per_instance_overhead) * (n_inst - 1))
        if memory_weights and len(memory_weights) == n_inst:
            raw_w = [max(0.05, float(w)) for w in memory_weights]
        else:
            raw_w = [1.0] * n_inst
        w_sum = sum(raw_w)
        utils = [round(usable * (w / w_sum), 4) for w in raw_w]
        # Guard against rounding ever exceeding total_gpu_memory_utilization
        if sum(utils) > capped_total:
            scale = capped_total / sum(utils)
            utils = [round(u * scale, 4) for u in utils]

    effective_sm120 = (
        bool(is_sm120_g4) if is_sm120_g4 is not None else gpu_tier.strip().upper() == "G4"
    )
    effective_bf16 = False if gpu_tier.strip().upper() == "T4" else bool(supports_bf16)

    plans: list[dict[str, Any]] = []
    for idx in range(n_inst):
        mid = expanded_models[idx]
        port = int(base_port) + idx
        rec_len, rec_seqs = recommend_context_and_concurrency(
            mid,
            gpu_tier=gpu_tier,
            vram_gb=vram_gb,
            instances_per_gpu=n_inst,
        )
        req_len = (
            int(max_model_lens[idx])
            if (max_model_lens and idx < len(max_model_lens) and int(max_model_lens[idx]) > 0)
            else rec_len
        )
        req_seqs = (
            int(max_num_seqs_list[idx])
            if (
                max_num_seqs_list
                and idx < len(max_num_seqs_list)
                and int(max_num_seqs_list[idx]) > 0
            )
            else rec_seqs
        )
        if is_hybrid_mamba_model(mid):
            req_seqs = min(req_seqs, HYBRID_MAMBA_MAX_NUM_SEQS)

        ns = argparse.Namespace(
            model_id=mid,
            host=host,
            port=port,
            dtype=dtype,
            quantization=expanded_quants[idx],
            kv_cache_dtype=kv_cache_dtype,
            gpu_tier=gpu_tier,
            max_model_len=req_len,
            gpu_memory_utilization=utils[idx],
            max_num_seqs=req_seqs,
            instances_per_gpu=n_inst,
            api_key=api_key,
            lora_module=[],
            reasoning_parser=reasoning_parser,
            tool_call_parser=tool_call_parser,
            enable_prefix_caching=enable_prefix_caching,
            enable_sleep_mode=enable_sleep_mode,
            language_model_only=needs_language_model_only(mid),
            trust_remote_code=trust_remote_code,
            enforce_eager=enforce_eager,
            extra_args=list(extra_args),
        )
        cmd = build_vllm_command(
            ns,
            supports_bf16=effective_bf16,
            is_sm120_g4=effective_sm120,
        )
        effective_kv = (
            cmd[cmd.index("--kv-cache-dtype") + 1]
            if "--kv-cache-dtype" in cmd
            else "auto"
        )
        log_file = str(Path(log_dir) / f"obf_re_rl_vllm_inst{idx}_{port}.log")
        plans.append(
            {
                "instance_index": idx,
                "model_id": mid,
                "host": host,
                "port": port,
                "endpoint": f"http://{host}:{port}/v1",
                "gpu_memory_utilization": utils[idx],
                "max_model_len": req_len,
                "max_num_seqs": req_seqs,
                "quantization": expanded_quants[idx],
                "kv_cache_dtype": effective_kv,
                "enable_prefix_caching": enable_prefix_caching,
                "log_file": log_file,
                "command": cmd,
            }
        )
    return plans


def wait_for_server(host: str, port: int, api_key: str, timeout_sec: float) -> bool:
    """Poll ``/v1/models`` until vLLM starts responding HTTP 200."""
    url = f"http://{host}:{port}/v1/models"
    deadline = time.monotonic() + timeout_sec
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    while time.monotonic() < deadline:
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=5.0) as resp:
                if resp.status == 200:
                    return True
        except (urllib.error.URLError, TimeoutError, OSError):
            pass
        time.sleep(2.0)
    return False


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Bootstrap one or more OpenAI-compatible vLLM servers on a single GPU."
    )
    parser.add_argument(
        "--model-id",
        default=os.environ.get("OBF_RE_RL_MODEL_ID", "Qwen/Qwen3-Coder-30B-A3B-Instruct"),
        help="Primary Hugging Face repo ID or local path to serve.",
    )
    parser.add_argument(
        "--instance-model",
        action="append",
        default=[],
        help="Repeatable model IDs for heterogeneous multi-instance packing on one GPU.",
    )
    parser.add_argument(
        "--instance-quantization",
        action="append",
        default=[],
        help="Optional per-instance quantization modes matching --instance-model.",
    )
    parser.add_argument(
        "--instances-per-gpu",
        type=int,
        default=int(os.environ.get("OBF_RE_RL_INSTANCES_PER_GPU", "1")),
        help="Number of isolated vLLM server processes to pack onto ONE high-spec GPU (1..4).",
    )
    parser.add_argument(
        "--memory-weights",
        default=os.environ.get("OBF_RE_RL_MEMORY_WEIGHTS", ""),
        help="Optional comma-separated VRAM weights for multi-instance packing (e.g. '0.6,0.4').",
    )
    parser.add_argument(
        "--host",
        default=os.environ.get("OBF_RE_RL_HOST", "127.0.0.1"),
        help="Bind host (keep 127.0.0.1 and query via local Colab exec RPC or SSH forwarding).",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=int(os.environ.get("OBF_RE_RL_PORT", "8000")),
        help="Base HTTP listen port (instance i listens on port + i).",
    )
    parser.add_argument(
        "--dtype",
        choices=["auto", "float16", "half", "bfloat16", "float32"],
        default=os.environ.get("OBF_RE_RL_DTYPE", "auto"),
        help="Model compute precision.",
    )
    parser.add_argument(
        "--quantization",
        choices=["none", "fp16", "bf16", "fp8", "int8", "nf4", "fp4", "mxfp4", "awq", "gptq", "bitsandbytes"],
        default=os.environ.get("OBF_RE_RL_QUANTIZATION", "none"),
        help="Quantization backend.",
    )
    parser.add_argument(
        "--kv-cache-dtype",
        default=os.environ.get("OBF_RE_RL_KV_CACHE_DTYPE", "auto"),
        help="KV cache dtype (forced to 'auto' BF16 on G4/sm_120 to avoid vllm#41651).",
    )
    parser.add_argument(
        "--gpu-tier",
        default=os.environ.get("OBF_RE_RL_GPU_TIER", ""),
        help="Optional GPU tier hint (T4/L4/G4/A100/A100_80GB/H100).",
    )
    parser.add_argument(
        "--max-model-len",
        type=int,
        default=int(os.environ.get("OBF_RE_RL_MAX_MODEL_LEN", "0")),
        help="Maximum sequence length (0 = auto open max context 64K-128K on high-spec GPUs).",
    )
    parser.add_argument(
        "--gpu-memory-utilization",
        type=float,
        default=float(os.environ.get("OBF_RE_RL_GPU_MEM_UTIL", "0.90")),
        help="Total GPU VRAM utilization fraction (split cleanly across --instances-per-gpu).",
    )
    parser.add_argument(
        "--max-num-seqs",
        type=int,
        default=int(os.environ.get("OBF_RE_RL_MAX_NUM_SEQS", "0")),
        help="Max concurrent sequences per instance (0 = auto 32..64 based on GPU & model).",
    )
    parser.add_argument(
        "--api-key",
        default=os.environ.get("OBF_RE_RL_API_KEY", "EMPTY"),
        help="Bearer API key for the OpenAI-compatible server.",
    )
    parser.add_argument(
        "--lora-module",
        action="append",
        default=[],
        help="Optional LoRA adapter in name=path form (repeatable).",
    )
    parser.add_argument(
        "--reasoning-parser",
        default=os.environ.get("OBF_RE_RL_REASONING_PARSER", ""),
        help="vLLM reasoning parser name (e.g. deepseek_r1, qwen3, auto, or empty).",
    )
    parser.add_argument(
        "--tool-call-parser",
        default=os.environ.get("OBF_RE_RL_TOOL_CALL_PARSER", ""),
        help="vLLM tool-call parser (e.g. qwen3_coder, hermes, mistral, glm47, auto).",
    )
    parser.add_argument(
        "--enable-prefix-caching",
        action=argparse.BooleanOptionalAction,
        default=_env_bool("OBF_RE_RL_PREFIX_CACHING", True),
        help="Enable vLLM automatic prefix caching for multi-turn agentic rollouts (default: enabled).",
    )
    parser.add_argument(
        "--enable-sleep-mode",
        action="store_true",
        default=_env_bool("OBF_RE_RL_SLEEP_MODE", False),
        help="Enable vLLM Sleep Mode (1s offload/wake for decoupled RL step weight sync).",
    )
    parser.add_argument(
        "--language-model-only",
        action="store_true",
        default=_env_bool("OBF_RE_RL_LANGUAGE_MODEL_ONLY", False),
        help="Skip vision tower weights for VLM-wrapped text models (Qwen3.5/3.6/3.8).",
    )
    parser.add_argument(
        "--trust-remote-code",
        action="store_true",
        default=_env_bool("OBF_RE_RL_TRUST_REMOTE_CODE", False),
    )
    parser.add_argument(
        "--enforce-eager",
        action="store_true",
        default=_env_bool("OBF_RE_RL_ENFORCE_EAGER", False),
        help="Disable CUDA graphs (saves VRAM on T4 16GB).",
    )
    parser.add_argument(
        "--daemon",
        action="store_true",
        default=_env_bool("OBF_RE_RL_DAEMON", False),
        help="Start server(s) in background, wait until healthy, and print PID/status.",
    )
    parser.add_argument(
        "--wait-ready-sec",
        type=float,
        default=float(os.environ.get("OBF_RE_RL_WAIT_READY_SEC", "360")),
        help="Seconds to wait for /v1/models readiness in --daemon mode.",
    )
    parser.add_argument(
        "--log-file",
        default=os.environ.get("OBF_RE_RL_LOG_FILE", "/tmp/obf_re_rl_vllm.log"),
        help="Server log path in single-instance --daemon mode.",
    )
    parser.add_argument(
        "--pid-manifest",
        default=os.environ.get("OBF_RE_RL_PID_MANIFEST", "/tmp/obf_re_rl_vllm_instances.json"),
        help="Manifest path recording spawned daemon PIDs and ports.",
    )
    parser.add_argument(
        "--print-command",
        "--dry-run",
        dest="dry_run",
        action="store_true",
        default=_env_bool("OBF_RE_RL_DRY_RUN", False),
        help="Print resolved vLLM launch command(s) as JSON and exit without starting.",
    )
    parser.add_argument(
        "--extra-args",
        nargs=argparse.REMAINDER,
        default=[],
        help="Additional pass-through arguments appended to vLLM.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    supports_bf16, is_sm120_g4, gpu_name = detect_gpu_capabilities()
    vram_gb = detect_gpu_vram_gb()
    gpu_tier = str(args.gpu_tier or ("G4" if is_sm120_g4 else ""))

    env_models = [
        m.strip() for m in os.environ.get("OBF_RE_RL_INSTANCE_MODELS", "").split(",") if m.strip()
    ]
    model_ids = list(args.instance_model) if args.instance_model else (env_models or [args.model_id])
    n_inst = max(1, int(args.instances_per_gpu), len(model_ids))
    weights: list[float] | None = None
    if args.memory_weights:
        weights = [float(x.strip()) for x in str(args.memory_weights).split(",") if x.strip()]

    env_quants = [
        q.strip()
        for q in os.environ.get("OBF_RE_RL_INSTANCE_QUANTIZATIONS", "").split(",")
        if q.strip()
    ]
    quants = (
        list(args.instance_quantization)
        if args.instance_quantization
        else (env_quants or [args.quantization])
    )
    if n_inst > 1 or len(model_ids) > 1:
        instances = plan_single_gpu_instances(
            model_ids,
            instances_per_gpu=n_inst,
            base_port=args.port,
            host=args.host,
            total_gpu_memory_utilization=args.gpu_memory_utilization,
            gpu_tier=gpu_tier or "G4",
            vram_gb=vram_gb,
            supports_bf16=supports_bf16 if gpu_name not in {"cpu", "unknown"} else (gpu_tier.upper() != "T4"),
            is_sm120_g4=is_sm120_g4 or gpu_tier.upper() == "G4",
            dtype=args.dtype,
            quantizations=quants,
            max_model_lens=[args.max_model_len] * n_inst if args.max_model_len > 0 else None,
            max_num_seqs_list=[args.max_num_seqs] * n_inst if args.max_num_seqs > 0 else None,
            memory_weights=weights,
            api_key=args.api_key,
            enable_prefix_caching=args.enable_prefix_caching,
            enable_sleep_mode=args.enable_sleep_mode,
            kv_cache_dtype=args.kv_cache_dtype,
            trust_remote_code=args.trust_remote_code,
            enforce_eager=args.enforce_eager,
            reasoning_parser=args.reasoning_parser,
            tool_call_parser=args.tool_call_parser,
            log_dir=str(Path(args.log_file).parent),
            extra_args=args.extra_args,
        )
        cmd = instances[0]["command"]
        endpoint = instances[0]["endpoint"]
    else:
        cmd = build_vllm_command(args, supports_bf16=supports_bf16, is_sm120_g4=is_sm120_g4)
        endpoint = f"http://{args.host}:{args.port}/v1"
        instances = [
            {
                "instance_index": 0,
                "model_id": args.model_id,
                "host": args.host,
                "port": args.port,
                "endpoint": endpoint,
                "gpu_memory_utilization": float(args.gpu_memory_utilization),
                "max_model_len": int(cmd[cmd.index("--max-model-len") + 1]),
                "max_num_seqs": int(cmd[cmd.index("--max-num-seqs") + 1]),
                "quantization": args.quantization,
                "kv_cache_dtype": (
                    cmd[cmd.index("--kv-cache-dtype") + 1] if "--kv-cache-dtype" in cmd else "auto"
                ),
                "enable_prefix_caching": "--enable-prefix-caching" in cmd,
                "log_file": args.log_file,
                "command": cmd,
            }
        ]

    payload: dict[str, Any] = {
        "gpu_name": gpu_name,
        "vram_gb": vram_gb,
        "supports_bf16": supports_bf16,
        "is_sm120_g4": is_sm120_g4,
        "instances_per_gpu": len(instances),
        "command": cmd,
        "endpoint": endpoint,
        "instances": instances,
    }

    if args.dry_run:
        print(json.dumps(payload, indent=2))
        return 0

    if args.daemon or len(instances) > 1:
        procs: list[tuple[dict[str, Any], subprocess.Popen[bytes]]] = []
        all_ready = True
        try:
            for inst in instances:
                print(
                    f"[serve_vllm] Launching instance {inst['instance_index']} on {gpu_name} "
                    f"(port={inst['port']}, mem_util={inst['gpu_memory_utilization']}): "
                    f"{' '.join(inst['command'])}",
                    file=sys.stderr,
                )
                with open(inst["log_file"], "wb") as log_fp:
                    proc = subprocess.Popen(
                        inst["command"],
                        stdout=log_fp,
                        stderr=subprocess.STDOUT,
                        start_new_session=True,
                    )
                inst["pid"] = proc.pid
                procs.append((inst, proc))

            for inst, _proc in procs:
                ready = wait_for_server(inst["host"], int(inst["port"]), args.api_key, args.wait_ready_sec)
                inst["ready"] = ready
                if not ready:
                    all_ready = False

            payload["pid"] = instances[0].get("pid")
            payload["ready"] = all_ready
            payload["log_file"] = instances[0]["log_file"]
            Path(args.pid_manifest).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
            print(json.dumps(payload, indent=2))
            if not all_ready:
                for _inst, proc in procs:
                    if proc.poll() is None:
                        proc.terminate()
                return 1
            return 0
        except Exception:
            for _inst, proc in procs:
                if proc.poll() is None:
                    proc.terminate()
            raise

    print(
        f"[serve_vllm] Launching vLLM on {gpu_name} (bf16={supports_bf16}, sm120={is_sm120_g4}): {' '.join(cmd)}",
        file=sys.stderr,
    )
    completed = subprocess.run(cmd, check=False)
    return int(completed.returncode)


if __name__ == "__main__":
    raise SystemExit(main())
