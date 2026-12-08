#!/usr/bin/env python3
"""Standalone vLLM OpenAI-compatible server bootstrapper for persistent Colab GPU sessions.

Runs ONLY the OpenAI-compatible inference server (``/v1/chat/completions``,
``/v1/completions``, ``/v1/models``) on a remote GPU runtime while compilation,
sandboxing, and reward verification stay strictly local.

Auto-adapts precision and flags for:
    - T4 (Turing sm_75, FP16/4-bit, no native BF16)
    - L4 (Ada sm_89, BF16/FP8)
    - G4 (Blackwell RTX PRO 6000 sm_120, 96GB BF16/FP8; forces BF16 KV cache to avoid vllm#41651)
    - A100 / H100 (Ampere/Hopper, BF16)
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
from typing import Any


def _env_bool(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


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
    if "qwen3-coder" in lower or "qwen3.5" in lower or "qwen3.6" in lower or "qwen3.8" in lower or "autodecompiler-30b" in lower:
        return "qwen3_coder"
    if "qwen3" in lower:
        return "hermes"
    if "devstral" in lower or "ministral" in lower or "magistral" in lower:
        return "mistral"
    if "glm-4.7" in lower:
        return "glm47"
    return None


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
        str(args.max_model_len),
        "--gpu-memory-utilization",
        str(args.gpu_memory_utilization),
        "--max-num-seqs",
        str(args.max_num_seqs),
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
    if (is_sm120_g4 or str(getattr(args, "gpu_tier", "")).upper() == "G4") and "fp8" in kv_cache_dtype.lower():
        print(
            "[serve_vllm] WARNING: Blocking fp8 KV cache on G4/sm_120 (vllm#41651); forcing 'auto' (BF16).",
            file=sys.stderr,
        )
        kv_cache_dtype = "auto"
    if kv_cache_dtype and kv_cache_dtype != "auto":
        cmd.extend(["--kv-cache-dtype", kv_cache_dtype])
    elif is_sm120_g4 or str(getattr(args, "gpu_tier", "")).upper() == "G4":
        cmd.extend(["--kv-cache-dtype", "auto"])

    if getattr(args, "enable_prefix_caching", False):
        cmd.append("--enable-prefix-caching")

    if getattr(args, "enable_sleep_mode", False):
        cmd.append("--enable-sleep-mode")

    if getattr(args, "language_model_only", False):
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
        description="Bootstrap an OpenAI-compatible vLLM server on Colab or a GPU node."
    )
    parser.add_argument(
        "--model-id",
        default=os.environ.get("OBF_RE_RL_MODEL_ID", "Qwen/Qwen2.5-Coder-7B-Instruct"),
        help="Hugging Face repo ID or local path to serve.",
    )
    parser.add_argument(
        "--host",
        default=os.environ.get("OBF_RE_RL_HOST", "127.0.0.1"),
        help="Bind host (keep 127.0.0.1 and forward via `colab ssh -L` for security).",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=int(os.environ.get("OBF_RE_RL_PORT", "8000")),
        help="HTTP listen port.",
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
        help="Optional GPU tier hint (T4/L4/G4/A100/H100).",
    )
    parser.add_argument(
        "--max-model-len",
        type=int,
        default=int(os.environ.get("OBF_RE_RL_MAX_MODEL_LEN", "8192")),
        help="Maximum sequence length.",
    )
    parser.add_argument(
        "--gpu-memory-utilization",
        type=float,
        default=float(os.environ.get("OBF_RE_RL_GPU_MEM_UTIL", "0.88")),
        help="GPU VRAM utilization fraction.",
    )
    parser.add_argument(
        "--max-num-seqs",
        type=int,
        default=int(os.environ.get("OBF_RE_RL_MAX_NUM_SEQS", "16")),
        help="Max concurrent sequences.",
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
        action="store_true",
        default=_env_bool("OBF_RE_RL_PREFIX_CACHING", False),
        help="Enable vLLM automatic prefix caching for multi-turn agentic rollouts.",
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
        help="Start server in background, wait until healthy, and print PID/status.",
    )
    parser.add_argument(
        "--wait-ready-sec",
        type=float,
        default=float(os.environ.get("OBF_RE_RL_WAIT_READY_SEC", "300")),
        help="Seconds to wait for /v1/models readiness in --daemon mode.",
    )
    parser.add_argument(
        "--log-file",
        default=os.environ.get("OBF_RE_RL_LOG_FILE", "/tmp/obf_re_rl_vllm.log"),
        help="Server log path in --daemon mode.",
    )
    parser.add_argument(
        "--print-command",
        "--dry-run",
        dest="dry_run",
        action="store_true",
        default=_env_bool("OBF_RE_RL_DRY_RUN", False),
        help="Print resolved vLLM launch command as JSON and exit without starting.",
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
    cmd = build_vllm_command(args, supports_bf16=supports_bf16, is_sm120_g4=is_sm120_g4)

    payload: dict[str, Any] = {
        "gpu_name": gpu_name,
        "supports_bf16": supports_bf16,
        "is_sm120_g4": is_sm120_g4,
        "command": cmd,
        "endpoint": f"http://{args.host}:{args.port}/v1",
    }

    if args.dry_run:
        print(json.dumps(payload, indent=2))
        return 0

    print(
        f"[serve_vllm] Launching vLLM on {gpu_name} (bf16={supports_bf16}, sm120={is_sm120_g4}): {' '.join(cmd)}",
        file=sys.stderr,
    )
    if args.daemon:
        with open(args.log_file, "wb") as log_fp:
            proc = subprocess.Popen(
                cmd,
                stdout=log_fp,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        ready = wait_for_server(args.host, args.port, args.api_key, args.wait_ready_sec)
        payload["pid"] = proc.pid
        payload["ready"] = ready
        payload["log_file"] = args.log_file
        print(json.dumps(payload, indent=2))
        return 0 if ready else 1

    completed = subprocess.run(cmd, check=False)
    return int(completed.returncode)


if __name__ == "__main__":
    raise SystemExit(main())
