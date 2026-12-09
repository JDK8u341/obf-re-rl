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
import re
import shutil
import signal
import subprocess
import sys
import tarfile
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Mapping, Sequence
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
    if "nanbeige" in lower:
        return "qwen3"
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
        or "nanbeige" in lower
    ):
        return "qwen3_coder"
    if "qwen3" in lower:
        return "hermes"
    if "devstral" in lower or "ministral" in lower or "magistral" in lower:
        return "mistral"
    if "glm-4.7" in lower:
        return "glm47"
    return None


_SAFE_LORA_ALIAS_RE = re.compile(r"[^A-Za-z0-9_.-]+")


def _normalize_speculative_config(
    raw: str | Mapping[str, Any] | None,
) -> tuple[str | None, dict[str, Any] | None]:
    """Validate and canonicalize ``--speculative-config`` (e.g. ``qwen3_5_mtp``)."""
    if raw is None:
        return None, None
    if isinstance(raw, Mapping):
        if not raw:
            raise ValueError("speculative_config must be a non-empty JSON object.")
        parsed = dict(raw)
        return json.dumps(parsed, separators=(",", ":"), sort_keys=True), parsed
    if isinstance(raw, str):
        text = raw.strip()
        if not text:
            return None, None
        try:
            parsed_any = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid speculative_config JSON: {exc}") from exc
        if not isinstance(parsed_any, dict) or not parsed_any:
            raise ValueError("speculative_config must be a non-empty JSON object.")
        return json.dumps(parsed_any, separators=(",", ":"), sort_keys=True), parsed_any
    raise ValueError(
        f"speculative_config must be a JSON string or mapping, got {type(raw).__name__}."
    )


def _normalize_lora_module_entries(raw: Sequence[str] | str | None) -> list[str]:
    """Normalize ``name=path`` LoRA module specs, validating every entry."""
    if raw is None:
        return []
    tokens: list[str] = []
    if isinstance(raw, str):
        stripped = raw.strip()
        if not stripped:
            return []
        tokens.extend(stripped.split(","))
    else:
        for item in raw:
            if item is None:
                continue
            item_s = str(item).strip()
            if not item_s:
                continue
            tokens.extend(item_s.split(","))

    entries: list[str] = []
    for tok in tokens:
        entry = tok.strip()
        if not entry:
            continue
        if "=" not in entry:
            raise ValueError(
                f"Invalid LoRA module spec {entry!r}; expected 'name=path' format."
            )
        name, path = entry.split("=", 1)
        name = name.strip()
        path = path.strip()
        if not name or not path:
            raise ValueError(
                f"Invalid LoRA module spec {entry!r}; both name and path must be non-empty."
            )
        entries.append(f"{name}={path}")
    return entries


def _resolve_per_instance_lora(
    lora_modules: Sequence[Sequence[str] | str | None] | str | None,
    n_inst: int,
) -> list[list[str]]:
    """Expand single- or multi-instance ``lora_modules`` into exactly ``n_inst`` lists."""
    if lora_modules is None:
        return [[] for _ in range(n_inst)]

    if isinstance(lora_modules, str):
        text = lora_modules.strip()
        if not text:
            return [[] for _ in range(n_inst)]
        if text.startswith("["):
            parsed = json.loads(text)
            if not isinstance(parsed, list):
                raise ValueError("OBF_RE_RL_LORA_MODULES JSON must be a list.")
            return _resolve_per_instance_lora(parsed, n_inst)
        if ";" in text and n_inst > 1:
            parts = [p.strip() for p in text.split(";")]
            return [
                _normalize_lora_module_entries(parts[i]) if i < len(parts) else []
                for i in range(n_inst)
            ]
        shared = _normalize_lora_module_entries(text)
        return [list(shared) for _ in range(n_inst)]

    seq = list(lora_modules)
    if not seq:
        return [[] for _ in range(n_inst)]
    if n_inst == 1 and all(isinstance(x, str) for x in seq):
        return [_normalize_lora_module_entries([str(x) for x in seq])]

    out: list[list[str]] = []
    for idx in range(n_inst):
        if idx < len(seq):
            elem = seq[idx]
        elif len(seq) == 1:
            elem = seq[0]
        else:
            elem = None
        if elem is None:
            out.append([])
        elif isinstance(elem, str):
            out.append(_normalize_lora_module_entries(elem))
        else:
            out.append(_normalize_lora_module_entries(elem))
    return out


def _materialize_lora_modules(
    entries: Sequence[str],
    *,
    extract_root: str | Path = "/tmp/obf_re_rl_lora",
) -> list[str]:
    """Extract any ``.tar.gz``/``.tgz`` LoRA paths on disk into directories for live vLLM launch."""
    normalized = _normalize_lora_module_entries(entries)
    root_path = Path(extract_root)
    resolved: list[str] = []
    for entry in normalized:
        name, raw_path = entry.split("=", 1)
        src = Path(raw_path)
        if src.is_file() and raw_path.lower().endswith((".tar.gz", ".tgz")):
            safe_name = _SAFE_LORA_ALIAS_RE.sub("_", name).strip("_") or "adapter"
            dest_dir = root_path / safe_name
            if dest_dir.exists():
                shutil.rmtree(dest_dir)
            dest_dir.mkdir(parents=True, exist_ok=True)
            with tarfile.open(src, "r:gz") as tar:
                tar.extractall(path=dest_dir, filter="data")
            resolved.append(f"{name}={dest_dir}")
        else:
            resolved.append(entry)
    return resolved


def _materialize_command_lora_modules(
    cmd: Sequence[str],
    *,
    extract_root: str | Path = "/tmp/obf_re_rl_lora",
) -> list[str]:
    """Rewrite ``--lora-modules`` tarball entries in a live launch command to extracted dirs."""
    cmd_list = list(cmd)
    if "--lora-modules" not in cmd_list:
        return cmd_list
    flag_idx = cmd_list.index("--lora-modules")
    end_idx = flag_idx + 1
    while end_idx < len(cmd_list) and not cmd_list[end_idx].startswith("--"):
        end_idx += 1
    raw_entries = cmd_list[flag_idx + 1 : end_idx]
    if not raw_entries:
        return cmd_list
    materialized = _materialize_lora_modules(raw_entries, extract_root=extract_root)
    return [*cmd_list[: flag_idx + 1], *materialized, *cmd_list[end_idx:]]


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

    served_name = str(getattr(args, "served_model_name", "") or "").strip()
    if served_name:
        cmd.extend(["--served-model-name", served_name])

    lora_entries = _normalize_lora_module_entries(getattr(args, "lora_module", None))
    if lora_entries:
        cmd.append("--enable-lora")
        cmd.extend(["--lora-modules", *lora_entries])
        max_lora_rank = int(getattr(args, "max_lora_rank", 0) or 0)
        if max_lora_rank > 0:
            cmd.extend(["--max-lora-rank", str(max_lora_rank)])

    spec_json, _spec_dict = _normalize_speculative_config(
        getattr(args, "speculative_config", None)
    )
    if spec_json:
        cmd.extend(["--speculative-config", spec_json])

    if getattr(args, "enable_prompt_embeds", False):
        cmd.append("--enable-prompt-embeds")

    guided_backend = str(getattr(args, "guided_decoding_backend", "") or "").strip()
    if guided_backend:
        cmd.extend(["--guided-decoding-backend", guided_backend])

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
    lora_modules: Sequence[Sequence[str] | str | None] | str | None = None,
    served_model_names: Sequence[str | None] | None = None,
    speculative_configs: Sequence[str | Mapping[str, Any] | None] | None = None,
    enable_prompt_embeds: bool | Sequence[bool] = False,
    guided_decoding_backend: str = "",
    max_lora_rank: int = 0,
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
    inst_loras = _resolve_per_instance_lora(lora_modules, n_inst)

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

        inst_served_name: str | None = None
        if served_model_names:
            raw_sn = (
                served_model_names[idx]
                if idx < len(served_model_names)
                else (served_model_names[0] if len(served_model_names) == 1 else None)
            )
            if raw_sn and str(raw_sn).strip():
                inst_served_name = str(raw_sn).strip()

        raw_spec: str | Mapping[str, Any] | None = None
        if speculative_configs:
            raw_spec = (
                speculative_configs[idx]
                if idx < len(speculative_configs)
                else (speculative_configs[0] if len(speculative_configs) == 1 else None)
            )
        inst_spec_json, inst_spec_dict = _normalize_speculative_config(raw_spec)

        if isinstance(enable_prompt_embeds, Sequence) and not isinstance(
            enable_prompt_embeds, (str, bytes)
        ):
            inst_prompt_embeds = bool(
                enable_prompt_embeds[idx]
                if idx < len(enable_prompt_embeds)
                else (enable_prompt_embeds[0] if enable_prompt_embeds else False)
            )
        else:
            inst_prompt_embeds = bool(enable_prompt_embeds)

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
            lora_module=list(inst_loras[idx]),
            max_lora_rank=int(max_lora_rank),
            served_model_name=inst_served_name or "",
            speculative_config=inst_spec_json or "",
            enable_prompt_embeds=inst_prompt_embeds,
            guided_decoding_backend=guided_decoding_backend,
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
                "enable_sleep_mode": bool(enable_sleep_mode),
                "lora_modules": list(inst_loras[idx]),
                "served_model_name": inst_served_name,
                "speculative_config": inst_spec_dict,
                "enable_prompt_embeds": inst_prompt_embeds,
                "guided_decoding_backend": guided_decoding_backend or None,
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
        "--max-lora-rank",
        type=int,
        default=int(os.environ.get("OBF_RE_RL_MAX_LORA_RANK", "0")),
        help="Optional vLLM --max-lora-rank (0 = vLLM default).",
    )
    parser.add_argument(
        "--served-model-name",
        default=os.environ.get("OBF_RE_RL_SERVED_MODEL_NAME", ""),
        help="Optional --served-model-name exposed by the OpenAI-compatible vLLM server.",
    )
    parser.add_argument(
        "--speculative-config",
        default=os.environ.get("OBF_RE_RL_SPECULATIVE_CONFIG", ""),
        help='Optional validated JSON string for vLLM --speculative-config (e.g. {"method":"qwen3_5_mtp","num_speculative_tokens":3}).',
    )
    parser.add_argument(
        "--enable-prompt-embeds",
        action="store_true",
        default=_env_bool("OBF_RE_RL_ENABLE_PROMPT_EMBEDS", False),
        help="Pass --enable-prompt-embeds to vLLM.",
    )
    parser.add_argument(
        "--guided-decoding-backend",
        default=os.environ.get("OBF_RE_RL_GUIDED_DECODING_BACKEND", ""),
        help="Optional vLLM --guided-decoding-backend (e.g. xgrammar).",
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
        "--stop",
        action="store_true",
        default=_env_bool("OBF_RE_RL_STOP_VLLM", False),
        help="Stop managed vLLM daemon(s) from --pid-manifest and wait for GPU VRAM release.",
    )
    parser.add_argument(
        "--vram-threshold-mib",
        type=int,
        default=int(os.environ.get("OBF_RE_RL_VRAM_THRESHOLD_MIB", "500")),
        help="Maximum GPU memory.used (MiB) required to consider VRAM released in --stop mode.",
    )
    parser.add_argument(
        "--stop-timeout-sec",
        type=float,
        default=float(os.environ.get("OBF_RE_RL_STOP_TIMEOUT_SEC", "60")),
        help="Maximum seconds to wait for PID termination and GPU VRAM release in --stop mode.",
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


def query_gpu_memory_used_mib(
    *,
    runner: Callable[..., subprocess.CompletedProcess[str]] | None = None,
) -> list[int] | None:
    """Query ``nvidia-smi`` for per-GPU ``memory.used`` in MiB; return ``None`` on failure."""
    run_fn = runner if runner is not None else subprocess.run
    cmd = ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"]
    try:
        proc = run_fn(
            cmd,
            capture_output=True,
            text=True,
            timeout=10.0,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if int(getattr(proc, "returncode", 1)) != 0:
        return None
    values: list[int] = []
    for raw_line in str(getattr(proc, "stdout", "") or "").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        tok = line.split(",")[0].strip()
        if tok.lower().endswith("mib"):
            tok = tok[:-3].strip()
        try:
            values.append(int(round(float(tok))))
        except ValueError:
            return None
    return values if values else None


def _default_kill_pid(pid: int, sig: int) -> None:
    if not isinstance(pid, int) or isinstance(pid, bool) or pid <= 0:
        return
    try:
        pgid = os.getpgid(pid)
        if pgid > 0:
            os.killpg(pgid, sig)
            return
    except ProcessLookupError:
        return
    except OSError:
        pass
    try:
        os.kill(pid, sig)
    except ProcessLookupError:
        return


def _default_pid_alive(pid: int) -> bool:
    if not isinstance(pid, int) or isinstance(pid, bool) or pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False


def stop_vllm_instances(
    pid_manifest: str | Path,
    *,
    vram_threshold_mib: int = 500,
    timeout_sec: float = 60.0,
    sigterm_grace_sec: float = 15.0,
    poll_interval_sec: float = 0.5,
    runner: Callable[..., subprocess.CompletedProcess[str]] | None = None,
    kill_fn: Callable[[int, int], None] | None = None,
    pid_alive_fn: Callable[[int], bool] | None = None,
    sleep_fn: Callable[[float], None] | None = None,
    monotonic_fn: Callable[[], float] | None = None,
) -> dict[str, Any]:
    """Stop managed vLLM daemons from ``pid_manifest`` and verify VRAM release below threshold.

    Preserves ``/root/.cache/huggingface`` and Python virtual environments intact so the
    same persistent Colab GPU VM can immediately hand off to in-place ``grpo_step.py``.
    """
    manifest_path = Path(pid_manifest)
    do_kill = kill_fn if kill_fn is not None else _default_kill_pid
    is_alive = pid_alive_fn if pid_alive_fn is not None else _default_pid_alive
    do_sleep = sleep_fn if sleep_fn is not None else time.sleep
    now_fn = monotonic_fn if monotonic_fn is not None else time.monotonic

    start_ts = float(now_fn())
    deadline = start_ts + max(0.0, float(timeout_sec))
    threshold = int(vram_threshold_mib)
    poll_dt = max(0.01, float(poll_interval_sec))

    manifest_found = manifest_path.is_file()
    manifest_data: dict[str, Any] = {}
    target_pids: list[int] = []
    seen_pids: set[int] = set()

    def _add_pid(raw_pid: Any) -> None:
        if (
            isinstance(raw_pid, int)
            and not isinstance(raw_pid, bool)
            and raw_pid > 0
            and raw_pid not in seen_pids
        ):
            seen_pids.add(raw_pid)
            target_pids.append(raw_pid)

    if manifest_found:
        try:
            loaded = json.loads(manifest_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                manifest_data = loaded
                _add_pid(loaded.get("pid"))
                for inst in loaded.get("instances") or []:
                    if isinstance(inst, Mapping):
                        _add_pid(inst.get("pid"))
        except Exception:
            manifest_data = {}

    killed_pids: list[int] = []
    for pid in target_pids:
        try:
            do_kill(pid, int(signal.SIGTERM))
            killed_pids.append(pid)
        except ProcessLookupError:
            continue

    grace_deadline = min(deadline, start_ts + max(0.0, float(sigterm_grace_sec)))
    if target_pids:
        while any(is_alive(p) for p in target_pids):
            if float(now_fn()) >= grace_deadline:
                break
            do_sleep(poll_dt)

    sigkilled_pids: list[int] = []
    survivors = [p for p in target_pids if is_alive(p)]
    if survivors:
        for pid in survivors:
            try:
                do_kill(pid, int(signal.SIGKILL))
                sigkilled_pids.append(pid)
            except ProcessLookupError:
                continue
        kill_wait_deadline = min(deadline, float(now_fn()) + min(5.0, max(poll_dt * 2, 1.0)))
        while any(is_alive(p) for p in survivors):
            if float(now_fn()) >= kill_wait_deadline:
                break
            do_sleep(poll_dt)

    surviving_pids = [p for p in target_pids if is_alive(p)]

    last_vram_list: list[int] | None = None
    vram_released = False
    while True:
        last_vram_list = query_gpu_memory_used_mib(runner=runner)
        if last_vram_list is not None and max(last_vram_list, default=0) < threshold:
            vram_released = True
            break
        if float(now_fn()) >= deadline:
            break
        do_sleep(poll_dt)

    max_vram_mib: int | None = max(last_vram_list) if last_vram_list is not None else None
    stopped = bool(vram_released and not surviving_pids)
    elapsed_sec = max(0.0, float(now_fn()) - start_ts)

    if manifest_found:
        updated_manifest = dict(manifest_data)
        updated_manifest["stopped"] = stopped
        updated_manifest["vram_used_mib"] = max_vram_mib
        updated_manifest["vram_released"] = vram_released
        updated_manifest["hf_cache_preserved"] = True
        tmp_path = manifest_path.with_suffix(manifest_path.suffix + ".tmp")
        tmp_path.write_text(json.dumps(updated_manifest, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp_path, manifest_path)

    return {
        "stopped": stopped,
        "manifest_found": manifest_found,
        "pid_manifest": str(manifest_path),
        "target_pids": target_pids,
        "killed_pids": killed_pids,
        "sigkilled_pids": sigkilled_pids,
        "surviving_pids": surviving_pids,
        "vram_used_mib": max_vram_mib,
        "vram_per_gpu_mib": last_vram_list,
        "vram_threshold_mib": threshold,
        "vram_released": vram_released,
        "hf_cache_preserved": True,
        "elapsed_sec": round(elapsed_sec, 3),
    }


def _parse_json_or_csv_env(name: str) -> list[Any] | None:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return None
    if raw.startswith("["):
        parsed = json.loads(raw)
        if not isinstance(parsed, list):
            raise ValueError(f"{name} JSON must be a list.")
        return parsed
    return [part.strip() for part in raw.split(",") if part.strip()]


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.stop:
        report = stop_vllm_instances(
            args.pid_manifest,
            vram_threshold_mib=args.vram_threshold_mib,
            timeout_sec=args.stop_timeout_sec,
        )
        print(json.dumps(report, indent=2))
        return 0 if report["stopped"] else 1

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

    raw_lora_modules: Sequence[Sequence[str] | str | None] | str | None
    if args.lora_module:
        raw_lora_modules = list(args.lora_module)
    else:
        env_loras = os.environ.get("OBF_RE_RL_LORA_MODULES", "").strip()
        raw_lora_modules = env_loras if env_loras else None

    env_served = _parse_json_or_csv_env("OBF_RE_RL_INSTANCE_SERVED_MODEL_NAMES")
    served_names: list[str | None] | None = (
        [str(x) if x else None for x in env_served]
        if env_served is not None
        else ([args.served_model_name] if args.served_model_name else None)
    )

    env_specs = _parse_json_or_csv_env("OBF_RE_RL_INSTANCE_SPECULATIVE_CONFIGS")
    spec_configs: list[str | Mapping[str, Any] | None] | None = (
        list(env_specs)
        if env_specs is not None
        else ([args.speculative_config] if args.speculative_config else None)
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
            lora_modules=raw_lora_modules,
            served_model_names=served_names,
            speculative_configs=spec_configs,
            enable_prompt_embeds=args.enable_prompt_embeds,
            guided_decoding_backend=args.guided_decoding_backend,
            max_lora_rank=args.max_lora_rank,
        )
        cmd = instances[0]["command"]
        endpoint = instances[0]["endpoint"]
    else:
        args.model_id = model_ids[0]
        single_loras = _resolve_per_instance_lora(raw_lora_modules, 1)[0]
        args.lora_module = single_loras
        if not args.served_model_name and served_names and served_names[0]:
            args.served_model_name = str(served_names[0])
        if not args.speculative_config and spec_configs and spec_configs[0]:
            s_json, _ = _normalize_speculative_config(spec_configs[0])
            args.speculative_config = s_json or ""
        _spec_json, spec_dict = _normalize_speculative_config(args.speculative_config)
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
                "enable_sleep_mode": bool(args.enable_sleep_mode),
                "lora_modules": list(single_loras),
                "served_model_name": str(args.served_model_name).strip() or None,
                "speculative_config": spec_dict,
                "enable_prompt_embeds": bool(args.enable_prompt_embeds),
                "guided_decoding_backend": str(args.guided_decoding_backend).strip() or None,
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

    for inst in instances:
        inst["command"] = _materialize_command_lora_modules(inst["command"])
    cmd = instances[0]["command"]
    payload["command"] = cmd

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
                inst["pgid"] = proc.pid
                procs.append((inst, proc))

            for inst, _proc in procs:
                ready = wait_for_server(inst["host"], int(inst["port"]), args.api_key, args.wait_ready_sec)
                inst["ready"] = ready
                if not ready:
                    all_ready = False

            payload["pid"] = instances[0].get("pid")
            payload["pgid"] = instances[0].get("pgid")
            payload["ready"] = all_ready
            payload["log_file"] = instances[0]["log_file"]
            Path(args.pid_manifest).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
            print(json.dumps(payload, indent=2))
            if not all_ready:
                for _inst, proc in procs:
                    if proc.poll() is None:
                        _default_kill_pid(proc.pid, int(signal.SIGTERM))
                return 1
            return 0
        except Exception:
            for _inst, proc in procs:
                if proc.poll() is None:
                    _default_kill_pid(proc.pid, int(signal.SIGTERM))
            raise

    print(
        f"[serve_vllm] Launching vLLM on {gpu_name} (bf16={supports_bf16}, sm120={is_sm120_g4}): {' '.join(cmd)}",
        file=sys.stderr,
    )
    completed = subprocess.run(cmd, check=False)
    return int(completed.returncode)


if __name__ == "__main__":
    raise SystemExit(main())
