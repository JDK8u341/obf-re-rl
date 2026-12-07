#!/usr/bin/env python3
"""Standalone vLLM OpenAI-compatible server bootstrapper for persistent Colab GPU sessions.

Runs ONLY the OpenAI-compatible inference server (``/v1/chat/completions``,
``/v1/completions``, ``/v1/models``) on a remote GPU runtime while compilation,
sandboxing, and reward verification stay strictly local.

Auto-adapts precision and flags for T4 (Turing, FP16/4-bit, no native BF16),
L4 (Ada, BF16), and A100/H100 (Ampere/Hopper, BF16).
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


def detect_bf16_support() -> tuple[bool, str]:
    """Return (supports_bf16, gpu_name) without crashing if torch is absent."""
    try:
        import torch  # type: ignore[import-not-found]

        if not torch.cuda.is_available():
            return False, "cpu"
        props = torch.cuda.get_device_properties(0)
        return (int(props.major) >= 8 and bool(torch.cuda.is_bf16_supported())), str(props.name)
    except Exception:
        return False, "unknown"


def infer_reasoning_parser(model_id: str) -> str | None:
    lower = model_id.lower()
    if "deepseek-r1" in lower:
        return "deepseek_r1"
    if "qwen3" in lower:
        return "qwen3"
    return None


def build_vllm_command(args: argparse.Namespace, supports_bf16: bool) -> list[str]:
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
    if quant in {"awq", "gptq"}:
        cmd.extend(["--quantization", quant])
    elif quant in {"nf4", "fp4", "int8", "bitsandbytes"}:
        cmd.extend(["--quantization", "bitsandbytes", "--load-format", "bitsandbytes"])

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
        choices=["none", "fp16", "bf16", "int8", "nf4", "fp4", "awq", "gptq", "bitsandbytes"],
        default=os.environ.get("OBF_RE_RL_QUANTIZATION", "none"),
        help="Quantization backend.",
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
    supports_bf16, gpu_name = detect_bf16_support()
    cmd = build_vllm_command(args, supports_bf16=supports_bf16)

    payload: dict[str, Any] = {
        "gpu_name": gpu_name,
        "supports_bf16": supports_bf16,
        "command": cmd,
        "endpoint": f"http://{args.host}:{args.port}/v1",
    }

    if args.dry_run:
        print(json.dumps(payload, indent=2))
        return 0

    print(
        f"[serve_vllm] Launching vLLM on {gpu_name} (bf16={supports_bf16}): {' '.join(cmd)}",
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
