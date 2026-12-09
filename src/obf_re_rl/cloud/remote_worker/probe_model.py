#!/usr/bin/env python3
"""Standalone remote GPU batch & persistent multi-turn inference worker for Colab/GPU nodes.

Executes ONLY model inference (no compilation, sandboxing, or verification) on a
JSONL file of ``InferenceRequest`` dicts and writes ``InferenceResponse`` JSONL
plus VRAM/throughput/latency telemetry.

Supports:
    - Managed batch mode: ``colab exec -s <session> -f probe_model.py --env OBF_RE_RL_INPUT_PATH=...``
    - Ephemeral one-shot mode: ``colab run --gpu <T4|L4|G4|A100> probe_model.py --input-b64 ... --stdout-jsonl``
    - Persistent interactive multi-turn modes (keeps model hot in VRAM across turns 1..T
      while local Docker executes <500ms RE tool calls):
        * ``--serve-jsonl`` (streaming JSONL RPC over stdin/stdout)
        * ``--serve-http-port <PORT>`` (lightweight local HTTP server: ``/health``, ``/generate``, ``/shutdown``)

Hardware & Model Safety (2026):
    - Detects Turing/T4 (cc < 8.0, no BF16), L4 (sm_89, BF16+FP8), A100 (sm_80, BF16),
      H100 (sm_90, BF16+FP8), and Colab Pro+ G4 RTX PRO 6000 Blackwell (sm_120, 96GB, BF16+FP8).
    - Enforces BF16 KV cache (``kv_cache_dtype="auto"``) on ``G4`` / ``sm_120`` to avoid
      vLLM ``sm_120`` FP8 KV-cache corruption (``vllm#41651``).
    - Automatically applies ``ignore_patterns`` for ``openai/gpt-oss-20b`` (``["original/*"]``),
      ``Devstral-Small-2`` (``["consolidated*.safetensors"]``), and ``AutoDecompiler/*``.
    - Supports ``Qwen3.8-27B``, ``Qwen3.6-35B-A3B``, ``Qwen3-Coder-30B-A3B``,
      ``AutoDecompiler-30B-e2e``, ``gemma-4-26B-A4B-it``, ``gpt-oss-20b``, and
      ``AutoModelForImageTextToText`` fallback for VLM-wrapped text models.
"""

from __future__ import annotations

import argparse
import base64
import gc
import gzip
import inspect
import json
import os
import queue
import re
import sys
import threading
import time
import urllib.error
import urllib.request
from collections import defaultdict
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

JSONL_BEGIN_MARKER = "<<<OBF_RE_RL_JSONL_BEGIN>>>"
JSONL_END_MARKER = "<<<OBF_RE_RL_JSONL_END>>>"

HYBRID_MAMBA_MAX_NUM_SEQS: int = 32
HIGH_SPEC_DEFAULT_MAX_NUM_SEQS: int = 64
DEFAULT_BUDGET_FORCING_ANSWER_TOKENS: int = 1024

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

_THINK_TAG_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL | re.IGNORECASE)
_GEMMA_THOUGHT_RE = re.compile(
    r"<\|channel>thought\s*\n?(.*?)<channel\|>",
    re.DOTALL | re.IGNORECASE,
)
_HARMONY_ANALYSIS_RE = re.compile(
    r"<\|channel\|>analysis<\|message\|>(.*?)(?:<\|end\|>|<\|return\|>)",
    re.DOTALL | re.IGNORECASE,
)
_HARMONY_FINAL_RE = re.compile(
    r"<\|channel\|>final<\|message\|>(.*?)(?:<\|end\|>|<\|return\|>|$)",
    re.DOTALL | re.IGNORECASE,
)

_DOWNLOAD_IGNORE_PATTERNS: tuple[tuple[str, list[str]], ...] = (
    ("gpt-oss", ["original/*"]),
    ("devstral-small-2", ["consolidated*.safetensors"]),
    ("ministral-3", ["consolidated*.safetensors"]),
    ("magistral", ["consolidated*.safetensors"]),
    ("autodecompiler", ["rng_state*", "zero_to_fp32.py", "optimizer*", "scheduler*"]),
)


def resolve_ignore_patterns(model_id: str) -> list[str]:
    """Return HF ``ignore_patterns`` to prevent duplicate/bloat checkpoint downloads."""
    lower = model_id.lower()
    patterns: list[str] = []
    for needle, pats in _DOWNLOAD_IGNORE_PATTERNS:
        if needle in lower:
            patterns.extend(pats)
    return list(dict.fromkeys(patterns))


def is_hybrid_mamba_model(model_id: str, architecture: str = "") -> bool:
    """Return True for hybrid Mamba/GatedDeltaNet/SSM models (e.g. Qwen3.5/3.6/3.8)."""
    if architecture.strip().lower() == "hybrid":
        return True
    lower = model_id.lower()
    return any(tok in lower for tok in _HYBRID_MAMBA_MODEL_TOKENS)


_LONG_CTX_128K_TOKENS: tuple[str, ...] = (
    "qwen3-coder-30b",
    "qwen3_coder_30b",
    "deepseek-r1-0528-qwen3-8b",
    "qwen3-14b",
    "qwen3-4b",
    "qwen3.5-4b",
    "gpt-oss-20b",
    "gemma-4-26b",
)


def resolve_default_max_model_len(
    gpu_info: dict[str, Any],
    *,
    gpu_tier: str = "",
    model_id: str = "",
) -> int:
    """Return an open, hardware-matched default ``max_model_len`` (64K-128K on 80-96GB GPUs)."""
    tier = (gpu_tier or str(gpu_info.get("inferred_tier", ""))).strip().upper()
    vram_gb = float(gpu_info.get("vram_gb") or 0.0)
    lower = model_id.lower()
    if tier in {"G4", "A100_80GB", "H100"} or vram_gb >= 70.0:
        if any(tok in lower for tok in _LONG_CTX_128K_TOKENS):
            return 131072
        return 65536
    if tier in {"L4", "A100"} or vram_gb >= 22.0:
        return 32768
    return 8192


def sanitize_vllm_kwargs(
    llm_kwargs: dict[str, Any],
    gpu_info: dict[str, Any],
    gpu_tier: str = "",
    *,
    model_id: str = "",
    architecture: str = "",
) -> dict[str, Any]:
    """Sanitize vLLM init kwargs for Blackwell ``G4`` (``sm_120``) and hybrid Mamba safety.

    1. On ``G4`` / ``sm_120``, forces BF16 KV cache (``kv_cache_dtype="auto"``) to
       prevent ``vllm#41651`` FP8 KV-cache corruption.
    2. For hybrid Mamba/GatedDeltaNet models (Qwen3.5/3.6/3.8, Mamba, DeltaNet, etc.),
       caps ``max_num_seqs <= 32`` so vLLM's default ``1024`` never overflows Mamba
       recurrent state cache blocks on ``G4`` 96GB or ``L4`` 24GB.
    """
    cleaned = dict(llm_kwargs)
    cc = tuple(gpu_info.get("compute_capability") or (0, 0))
    tier_upper = (gpu_tier or str(gpu_info.get("inferred_tier", ""))).upper()
    is_blackwell_g4 = tier_upper == "G4" or (len(cc) >= 1 and int(cc[0]) == 12)

    if is_blackwell_g4:
        kv_dtype = str(cleaned.get("kv_cache_dtype", "auto")).lower()
        if "fp8" in kv_dtype:
            print(
                "[probe_model] WARNING: Overriding kv_cache_dtype='fp8' -> 'auto' (BF16) "
                "on G4/sm_120 to avoid vLLM FP8 KV-cache corruption (vllm#41651).",
                file=sys.stderr,
            )
            cleaned["kv_cache_dtype"] = "auto"
        else:
            cleaned.setdefault("kv_cache_dtype", "auto")

    effective_model_id = str(model_id or cleaned.get("model", ""))
    if is_hybrid_mamba_model(effective_model_id, architecture=architecture):
        raw_seqs = cleaned.get("max_num_seqs")
        if raw_seqs is None:
            cleaned["max_num_seqs"] = HYBRID_MAMBA_MAX_NUM_SEQS
        else:
            req_seqs = int(raw_seqs)
            if req_seqs > HYBRID_MAMBA_MAX_NUM_SEQS:
                print(
                    f"[probe_model] WARNING: Capping max_num_seqs={req_seqs} -> "
                    f"{HYBRID_MAMBA_MAX_NUM_SEQS} for hybrid Mamba/DeltaNet model "
                    f"{effective_model_id!r} to prevent Mamba state cache OOM.",
                    file=sys.stderr,
                )
                cleaned["max_num_seqs"] = HYBRID_MAMBA_MAX_NUM_SEQS

    # Strip non-LLM.__init__ server-only CLI args that belong to vLLM's OpenAI API
    # server rather than offline LLM() (vLLM v0.34+ LLM.__init__(**kwargs) forwards
    # unknown keys straight into EngineArgs).
    for server_only_key in (
        "reasoning_parser",
        "tool_call_parser",
        "served_model_name",
        "guided_decoding_backend",
    ):
        cleaned.pop(server_only_key, None)

    if "speculative_config" in cleaned:
        raw_spec = cleaned["speculative_config"]
        if raw_spec is None or (isinstance(raw_spec, str) and not raw_spec.strip()):
            cleaned.pop("speculative_config", None)
        elif isinstance(raw_spec, str):
            try:
                parsed_spec = json.loads(raw_spec)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid speculative_config JSON: {exc}") from exc
            if not isinstance(parsed_spec, dict) or not parsed_spec:
                raise ValueError("speculative_config must be a non-empty JSON object.")
            cleaned["speculative_config"] = parsed_spec
        elif isinstance(raw_spec, dict):
            if not raw_spec:
                raise ValueError("speculative_config must be a non-empty JSON object.")
            cleaned["speculative_config"] = dict(raw_spec)
        else:
            raise ValueError(
                f"speculative_config must be a JSON string or dict, got {type(raw_spec).__name__}."
            )

    return cleaned


def split_thinking(text: str) -> tuple[str | None, str]:
    """Split optional ``<think>...</think>``, Gemma-4 thought, or Harmony analysis trace."""
    for pattern in (_THINK_TAG_RE, _GEMMA_THOUGHT_RE):
        match = pattern.search(text)
        if match:
            trace = match.group(1).strip()
            cleaned = (text[: match.start()] + text[match.end() :]).strip()
            return (trace or None), cleaned
    harm = _HARMONY_ANALYSIS_RE.search(text)
    if harm:
        trace = harm.group(1).strip()
        final = _HARMONY_FINAL_RE.search(text)
        if final:
            cleaned = final.group(1).strip()
        else:
            cleaned = (text[: harm.start()] + text[harm.end() :]).strip()
        return (trace or None), cleaned
    lower = text.lower()
    if "</think>" in lower and "<think>" not in lower:
        # Chat template already injected opening <think> in prompt.
        idx = lower.find("</think>")
        trace = text[:idx].strip()
        cleaned = text[idx + len("</think>") :].strip()
        return (trace or None), cleaned
    if "<channel|>" in lower and "<|channel>thought" not in lower:
        idx = lower.find("<channel|>")
        trace = text[:idx].strip()
        cleaned = text[idx + len("<channel|>") :].strip()
        return (trace or None), cleaned
    if "<think>" in lower and "</think>" not in lower:
        idx = lower.find("<think>")
        return text[idx + len("<think>") :].strip() or None, text[:idx].strip()
    if "<|channel>thought" in lower and "<channel|>" not in lower:
        idx = lower.find("<|channel>thought")
        return text[idx + len("<|channel>thought") :].strip() or None, text[:idx].strip()
    return None, text.strip()


def resolve_budget_forcing_config(
    req: dict[str, Any],
    model_cfg: dict[str, Any] | None = None,
    cli_budget_forcing_tokens: int = 0,
) -> tuple[int | None, int]:
    """Resolve ``(budget_forcing_tokens, stage2_answer_tokens)`` for two-stage ``<think>`` forcing."""
    raw_req_model = req.get("model")
    req_model: dict[str, Any] = raw_req_model if isinstance(raw_req_model, dict) else {}
    raw_req_plugin = req.get("plugin_params")
    req_plugin: dict[str, Any] = raw_req_plugin if isinstance(raw_req_plugin, dict) else {}
    raw_req_meta = req.get("metadata")
    req_meta: dict[str, Any] = raw_req_meta if isinstance(raw_req_meta, dict) else {}
    m_cfg: dict[str, Any] = model_cfg if isinstance(model_cfg, dict) else {}
    raw_m_plugin = m_cfg.get("plugin_params")
    m_plugin: dict[str, Any] = raw_m_plugin if isinstance(raw_m_plugin, dict) else {}

    raw_bf: Any = None
    for candidate in (
        req.get("budget_forcing_tokens"),
        req_plugin.get("budget_forcing_tokens"),
        req_model.get("budget_forcing_tokens"),
        m_cfg.get("budget_forcing_tokens"),
        cli_budget_forcing_tokens if cli_budget_forcing_tokens > 0 else None,
    ):
        if candidate is not None:
            raw_bf = candidate
            break

    if raw_bf is None:
        return None, 0
    bf_tokens = int(raw_bf)
    if bf_tokens <= 0:
        return None, 0

    max_tokens = int(req.get("max_tokens", 2048))
    stage1_cap = min(max_tokens, bf_tokens)

    raw_answer: Any = None
    for candidate in (
        req_plugin.get("budget_forcing_answer_tokens"),
        req_meta.get("budget_forcing_answer_tokens"),
        m_plugin.get("budget_forcing_answer_tokens"),
    ):
        if candidate is not None and int(candidate) > 0:
            raw_answer = int(candidate)
            break

    if raw_answer is not None:
        answer_tokens = int(raw_answer)
    elif max_tokens > stage1_cap:
        answer_tokens = max(256, max_tokens - stage1_cap)
    else:
        answer_tokens = min(DEFAULT_BUDGET_FORCING_ANSWER_TOKENS, max(256, max_tokens // 2))

    return bf_tokens, answer_tokens


def detect_unclosed_think_closer(prompt_text: str, generated_text: str) -> str | None:
    """Return closing delimiter (e.g. ``\\n</think>\\n``) if ``generated_text`` is inside unclosed thinking."""
    low_gen = generated_text.lower()
    low_prompt = prompt_text.lower()

    # Standard <think>...</think> (Qwen3/3.5/3.6/3.8, DeepSeek-R1, Seed-Coder, Phi-4)
    gen_open = low_gen.rfind("<think>")
    gen_close = low_gen.rfind("</think>")
    if gen_open != -1 and gen_open > gen_close:
        return "\n</think>\n"
    if gen_close == -1:
        p_open = low_prompt.rfind("<think>")
        p_close = low_prompt.rfind("</think>")
        if p_open != -1 and p_open > p_close:
            return "\n</think>\n"

    # Gemma-4 <|channel>thought ... <channel|>
    g_open = low_gen.rfind("<|channel>thought")
    g_close = low_gen.rfind("<channel|>")
    if g_open != -1 and g_open > g_close:
        return "\n<channel|>\n"
    if g_close == -1:
        pg_open = low_prompt.rfind("<|channel>thought")
        pg_close = low_prompt.rfind("<channel|>")
        if pg_open != -1 and pg_open > pg_close:
            return "\n<channel|>\n"

    return None


def apply_two_stage_budget_forcing(
    prompts: list[str],
    reqs: list[dict[str, Any]],
    stage1_results: list[list[dict[str, Any]]],
    stage2_runner: Callable[[list[dict[str, Any]]], list[dict[str, Any]]],
    *,
    default_model_cfg: dict[str, Any] | None = None,
    cli_budget_forcing_tokens: int = 0,
) -> tuple[list[list[dict[str, Any]]], list[int]]:
    """Run Stage-2 completion for candidates exhausting ``budget_forcing_tokens`` inside unclosed thinking.

    When Stage-1 hits ``budget_forcing_tokens`` without closing ``</think>`` (or
    ``<channel|>``), appends ``\\n</think>\\n`` (or ``\\n<channel|>\\n``) to the
    prefix and runs a focused Stage-2 completion to force structured C or
    ``<tool_call>`` output.
    """
    updated: list[list[dict[str, Any]]] = [
        [dict(cand) for cand in req_cands] for req_cands in stage1_results
    ]
    forced_counts: list[int] = [0] * len(reqs)
    stage2_jobs: list[dict[str, Any]] = []

    for req_idx, (prompt_text, req, req_cands) in enumerate(
        zip(prompts, reqs, updated, strict=True)
    ):
        bf_tokens, answer_tokens = resolve_budget_forcing_config(
            req,
            model_cfg=req.get("model") or default_model_cfg,
            cli_budget_forcing_tokens=cli_budget_forcing_tokens,
        )
        if bf_tokens is None or bf_tokens <= 0:
            continue

        max_tokens = int(req.get("max_tokens", 2048))
        stage1_cap = min(max_tokens, bf_tokens)

        for cand_idx, cand in enumerate(req_cands):
            finish_reason = str(cand.get("finish_reason", "stop"))
            num_tokens = int(cand.get("num_tokens", 0))
            exhausted = finish_reason == "length" or num_tokens >= stage1_cap
            if not exhausted:
                continue

            text = str(cand.get("text", ""))
            tag_source = str(cand.get("raw_text", text))
            closer = detect_unclosed_think_closer(prompt_text, tag_source)
            if closer is not None:
                stage2_jobs.append(
                    {
                        "req_idx": req_idx,
                        "cand_idx": cand_idx,
                        "req": req,
                        "prompt": prompt_text + text + closer,
                        "max_tokens": answer_tokens,
                        "closer": closer,
                    }
                )
            elif max_tokens > stage1_cap:
                # Thinking already closed (or non-thinking model) — continue cleanly for remaining max_tokens.
                stage2_jobs.append(
                    {
                        "req_idx": req_idx,
                        "cand_idx": cand_idx,
                        "req": req,
                        "prompt": prompt_text + text,
                        "max_tokens": max_tokens - stage1_cap,
                        "closer": "",
                    }
                )

    if not stage2_jobs:
        return updated, forced_counts

    stage2_outputs = stage2_runner(stage2_jobs)
    for job, s2_out in zip(stage2_jobs, stage2_outputs, strict=True):
        req_idx = int(job["req_idx"])
        cand_idx = int(job["cand_idx"])
        closer = str(job["closer"])
        cand = updated[req_idx][cand_idx]
        s2_text = str(s2_out.get("text", ""))
        cand["text"] = str(cand.get("text", "")) + closer + s2_text
        cand["num_tokens"] = int(cand.get("num_tokens", 0)) + int(s2_out.get("num_tokens", 0))
        cand["finish_reason"] = str(s2_out.get("finish_reason", "stop"))
        cand["budget_forced"] = bool(closer)
        if closer:
            forced_counts[req_idx] += 1

    return updated, forced_counts


def _env_bool(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Standalone remote GPU batch & multi-turn inference worker for obf-re-rl."
    )
    parser.add_argument(
        "--input",
        default=os.environ.get("OBF_RE_RL_INPUT_PATH", ""),
        help="Path to input InferenceRequest JSONL file.",
    )
    parser.add_argument(
        "--input-b64",
        default=os.environ.get("OBF_RE_RL_INPUT_B64", ""),
        help="Gzipped base64-encoded JSONL requests (for ephemeral colab run).",
    )
    parser.add_argument(
        "--output",
        default=os.environ.get("OBF_RE_RL_OUTPUT_PATH", ""),
        help="Path to output InferenceResponse JSONL file.",
    )
    parser.add_argument(
        "--telemetry-output",
        default=os.environ.get("OBF_RE_RL_TELEMETRY_PATH", ""),
        help="Optional path to write batch hardware/throughput telemetry JSON.",
    )
    parser.add_argument(
        "--stdout-jsonl",
        action="store_true",
        default=_env_bool("OBF_RE_RL_STDOUT_JSONL", False),
        help="Emit delimited JSONL responses on stdout (for colab run capture).",
    )
    parser.add_argument(
        "--serve-jsonl",
        action="store_true",
        default=_env_bool("OBF_RE_RL_SERVE_JSONL", False),
        help="Persistent interactive JSONL RPC mode over stdin/stdout (keeps model hot across turns).",
    )
    parser.add_argument(
        "--serve-http-port",
        type=int,
        default=int(os.environ.get("OBF_RE_RL_SERVE_HTTP_PORT", "0")),
        help="Persistent lightweight HTTP server port (0 = disabled).",
    )
    parser.add_argument(
        "--serve-host",
        default=os.environ.get("OBF_RE_RL_SERVE_HOST", "127.0.0.1"),
        help="Bind host for --serve-http-port.",
    )
    parser.add_argument(
        "--engine",
        choices=["auto", "vllm", "transformers"],
        default=os.environ.get("OBF_RE_RL_ENGINE", "auto"),
        help="Inference engine to use on the GPU.",
    )
    parser.add_argument(
        "--model-id",
        default=os.environ.get("OBF_RE_RL_MODEL_ID", ""),
        help="Optional model ID override (defaults to request.model.model_id).",
    )
    parser.add_argument(
        "--dtype",
        choices=["auto", "float16", "bfloat16", "float32"],
        default=os.environ.get("OBF_RE_RL_DTYPE", "auto"),
        help="Preferred weight/compute precision.",
    )
    parser.add_argument(
        "--quantization",
        choices=["none", "fp16", "bf16", "fp8", "int8", "nf4", "fp4", "mxfp4", "awq", "gptq"],
        default=os.environ.get("OBF_RE_RL_QUANTIZATION", "none"),
        help="Quantization mode (nf4/fp4/mxfp4/fp8/int8/awq/gptq/none).",
    )
    parser.add_argument(
        "--max-model-len",
        type=int,
        default=int(os.environ.get("OBF_RE_RL_MAX_MODEL_LEN", "0")),
        help="Optional max context length cap (0 = use request.model.max_model_len).",
    )
    parser.add_argument(
        "--gpu-memory-utilization",
        type=float,
        default=float(os.environ.get("OBF_RE_RL_GPU_MEM_UTIL", "0.90")),
        help="Fraction of GPU VRAM reserved by vLLM.",
    )
    parser.add_argument(
        "--max-num-seqs",
        type=int,
        default=int(os.environ.get("OBF_RE_RL_MAX_NUM_SEQS", "0")),
        help="Max concurrent sequences for vLLM (0 = auto 64 on high-spec GPUs, capped <=32 for hybrid Mamba).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=int(os.environ.get("OBF_RE_RL_BATCH_SIZE", "16")),
        help="Micro-batch size for transformers generation.",
    )
    parser.add_argument(
        "--gpu-tier",
        default=os.environ.get("OBF_RE_RL_GPU_TIER", ""),
        help="GPU tier label to tag in responses (e.g. T4, L4, G4, A100, A100_80GB, H100).",
    )
    parser.add_argument(
        "--budget-forcing-tokens",
        type=int,
        default=int(os.environ.get("OBF_RE_RL_BUDGET_FORCING_TOKENS", "0")),
        help="Optional two-stage <think> budget forcing cap in tokens (0 = disabled unless set in request/model).",
    )
    parser.add_argument(
        "--proxy-vllm-urls",
        default=os.environ.get("OBF_RE_RL_PROXY_VLLM_URLS", ""),
        help="Comma-separated local vLLM OpenAI-compatible /v1 URLs for zero-reload multiplexed Colab exec RPC.",
    )
    parser.add_argument(
        "--proxy-api-key",
        default=os.environ.get("OBF_RE_RL_PROXY_API_KEY", "EMPTY"),
        help="Bearer API key for --proxy-vllm-urls.",
    )
    parser.add_argument(
        "--coalesce-ms",
        type=float,
        default=float(os.environ.get("OBF_RE_RL_COALESCE_MS", "20.0")),
        help="Micro-batch coalescing window in ms for --serve-http-port continuous batching.",
    )
    parser.add_argument(
        "--max-coalesce-batch",
        type=int,
        default=int(os.environ.get("OBF_RE_RL_MAX_COALESCE_BATCH", "64")),
        help="Maximum concurrent requests coalesced into a single GPU batch in --serve-http-port.",
    )
    parser.add_argument(
        "--trust-remote-code",
        action="store_true",
        default=_env_bool("OBF_RE_RL_TRUST_REMOTE_CODE", False),
        help="Allow custom HF model/tokenizer code.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        default=_env_bool("OBF_RE_RL_DRY_RUN", False),
        help="Validate JSONL I/O and emit stub responses without importing CUDA/ML libs.",
    )
    return parser.parse_args(argv)


def load_requests(args: argparse.Namespace) -> list[dict[str, Any]]:
    raw_lines: list[str] = []
    if args.input_b64:
        decoded = gzip.decompress(base64.b64decode(args.input_b64.encode("ascii"))).decode("utf-8")
        raw_lines = [line for line in decoded.splitlines() if line.strip()]
    elif args.input:
        content = Path(args.input).read_text(encoding="utf-8")
        raw_lines = [line for line in content.splitlines() if line.strip()]
    else:
        raise ValueError("Either --input (OBF_RE_RL_INPUT_PATH) or --input-b64 must be provided.")
    return [json.loads(line) for line in raw_lines]


def detect_gpu_info() -> dict[str, Any]:
    """Detect GPU name, VRAM, compute capability, BF16, and FP8 support."""
    info: dict[str, Any] = {
        "cuda_available": False,
        "device_name": "cpu",
        "vram_gb": 0.0,
        "compute_capability": (0, 0),
        "supports_bf16": False,
        "supports_fp8": False,
        "inferred_tier": "LOCAL_CPU",
    }
    try:
        import torch  # type: ignore[import-not-found]
    except Exception:
        return info

    if not torch.cuda.is_available():
        return info

    props = torch.cuda.get_device_properties(0)
    cc = (int(props.major), int(props.minor))
    name = str(props.name)
    vram_gb = round(props.total_memory / (1024**3), 2)
    supports_bf16 = cc[0] >= 8 and bool(torch.cuda.is_bf16_supported())
    # Native FP8 Tensor Cores exist on Ada (sm_89), Hopper (sm_90), and Blackwell (sm_100/sm_120).
    supports_fp8 = (cc[0] == 8 and cc[1] >= 9) or cc[0] >= 9

    upper = name.upper()
    if "T4" in upper:
        tier = "T4"
    elif "L4" in upper:
        tier = "L4"
    elif "RTX PRO 6000" in upper or "BLACKWELL" in upper or cc[0] == 12:
        tier = "G4"
    elif "H100" in upper:
        tier = "H100"
    elif "A100" in upper:
        tier = "A100_80GB" if vram_gb >= 70.0 else "A100"
    else:
        tier = "LOCAL_GPU"

    info.update(
        {
            "cuda_available": True,
            "device_name": name,
            "vram_gb": vram_gb,
            "compute_capability": cc,
            "supports_bf16": supports_bf16,
            "supports_fp8": supports_fp8,
            "inferred_tier": tier,
        }
    )
    return info


def resolve_dtype(requested: str, supports_bf16: bool, cuda_available: bool) -> str:
    """Resolve safe compute dtype; strictly blocks bfloat16 on Turing/T4."""
    if not cuda_available:
        return "float32"
    if requested == "bfloat16":
        if not supports_bf16:
            print(
                "[probe_model] WARNING: GPU lacks native BF16 (e.g. Turing/T4); "
                "falling back to float16.",
                file=sys.stderr,
            )
            return "float16"
        return "bfloat16"
    if requested == "float16":
        return "float16"
    if requested == "float32":
        return "float32"
    return "bfloat16" if supports_bf16 else "float16"


def render_prompt(tokenizer: Any, req: dict[str, Any], model_cfg: dict[str, Any]) -> str:
    """Apply chat template with optional thinking-mode & tool kwargs safely."""
    messages = req.get("messages") or []
    prompt = req.get("prompt")
    if not messages:
        return str(prompt or "")

    if not hasattr(tokenizer, "apply_chat_template") or not getattr(tokenizer, "chat_template", None):
        if model_cfg.get("chat_template"):
            tokenizer.chat_template = model_cfg["chat_template"]
        else:
            lines = [f"{m.get('role', 'user').upper()}:\n{m.get('content', '')}" for m in messages]
            lines.append("ASSISTANT:\n")
            return "\n\n".join(lines)

    kwargs: dict[str, Any] = {
        "tokenize": False,
        "add_generation_prompt": True,
    }
    plugin_ct_kwargs = (req.get("plugin_params") or {}).get("chat_template_kwargs")
    if isinstance(plugin_ct_kwargs, dict):
        kwargs.update(plugin_ct_kwargs)
    else:
        thinking_mode = model_cfg.get("thinking_mode")
        thinking_budget = req.get("thinking_budget_tokens")
        if thinking_budget is None:
            thinking_budget = model_cfg.get("thinking_budget_tokens")

        if model_cfg.get("supports_thinking"):
            if thinking_mode == "none" or thinking_budget == 0:
                kwargs["enable_thinking"] = False
            elif thinking_mode in {"low", "medium", "high"}:
                kwargs["enable_thinking"] = True
                # Spark Jinja rejects 'medium'/'none'; coerce non-high to 'low' for Spark family.
                effort = (
                    ("high" if thinking_mode == "high" else "low")
                    if "spark" in str(model_cfg.get("model_id", "")).lower()
                    else thinking_mode
                )
                kwargs["reasoning_effort"] = effort
            else:
                kwargs["enable_thinking"] = True

    try:
        return str(tokenizer.apply_chat_template(messages, **kwargs))
    except Exception:
        # Tokenizer chat template may reject preserve_thinking / reasoning_effort / enable_thinking.
        for drop_key in ("preserve_thinking", "reasoning_effort", "enable_thinking"):
            kwargs.pop(drop_key, None)
            try:
                return str(tokenizer.apply_chat_template(messages, **kwargs))
            except Exception:
                continue
        return str(tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True))


def _choose_engine(requested_engine: str, quantization: str, model_id: str = "") -> str:
    if requested_engine == "transformers":
        return "transformers"
    if requested_engine == "vllm":
        return "vllm"
    # Auto mode: prefer transformers for 4-bit NF4/FP4 QLoRA (reliable on T4 16GB),
    # otherwise try vLLM first and fall back cleanly to transformers.
    if quantization in {"nf4", "fp4"} and "gpt-oss" not in model_id.lower():
        return "transformers"
    try:
        import vllm  # type: ignore[import-not-found]  # noqa: F401

        return "vllm"
    except Exception:
        return "transformers"


def _maybe_prefetch_with_ignore_patterns(model_id: str) -> str:
    """Download HF model skipping known duplicate/bloat files (e.g. gpt-oss original/*)."""
    ignore_pats = resolve_ignore_patterns(model_id)
    if not ignore_pats or Path(model_id).exists():
        return model_id
    try:
        from huggingface_hub import snapshot_download  # type: ignore[import-not-found]

        print(
            f"[probe_model] Pre-fetching {model_id} with ignore_patterns={ignore_pats}",
            file=sys.stderr,
        )
        return str(snapshot_download(repo_id=model_id, ignore_patterns=ignore_pats))
    except Exception as exc:
        print(
            f"[probe_model] WARNING: snapshot_download ignore_patterns prefetch failed ({exc}); "
            "falling back to direct repo ID.",
            file=sys.stderr,
        )
        return model_id


class LoadedModelSession:
    """Keeps one loaded model (vLLM or Transformers) resident in VRAM across turns."""

    def __init__(
        self,
        model_id: str,
        lora_path: str | None,
        model_cfg: dict[str, Any],
        args: argparse.Namespace,
        gpu_info: dict[str, Any],
    ) -> None:
        self.model_id = model_id
        self.lora_path = lora_path
        self.model_cfg = dict(model_cfg)
        self.args = args
        self.gpu_info = gpu_info
        self.quant = (
            args.quantization
            if args.quantization != "none"
            else str(model_cfg.get("quantization", "none"))
        )
        self.engine = _choose_engine(args.engine, self.quant, model_id=model_id)
        self.llm: Any = None
        self.model: Any = None
        self.tokenizer: Any = None
        self.lora_req: Any = None
        self.max_model_len: int = 8192
        self.local_model_ref = _maybe_prefetch_with_ignore_patterns(model_id)
        self._load()

    def _load(self) -> None:
        import torch  # type: ignore[import-not-found]

        dtype = resolve_dtype(
            self.args.dtype if self.args.dtype != "auto" else str(self.model_cfg.get("dtype", "auto")),
            supports_bf16=self.gpu_info["supports_bf16"],
            cuda_available=self.gpu_info["cuda_available"],
        )
        default_ctx = resolve_default_max_model_len(
            self.gpu_info,
            gpu_tier=self.args.gpu_tier,
            model_id=self.model_id,
        )
        max_len = (
            int(self.args.max_model_len)
            if int(self.args.max_model_len or 0) > 0
            else int(self.model_cfg.get("max_model_len") or default_ctx)
        )
        self.max_model_len = max_len
        trust_remote = bool(
            self.args.trust_remote_code or self.model_cfg.get("trust_remote_code", False)
        )

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

        t0 = time.perf_counter()
        if self.engine == "vllm":
            from vllm import LLM  # type: ignore[import-not-found]

            llm_kwargs: dict[str, Any] = {
                "model": self.local_model_ref,
                "dtype": dtype,
                "max_model_len": max_len,
                "gpu_memory_utilization": self.args.gpu_memory_utilization,
                "trust_remote_code": trust_remote,
                "enable_prefix_caching": True,
            }
            if int(getattr(self.args, "max_num_seqs", 0) or 0) > 0:
                llm_kwargs["max_num_seqs"] = int(self.args.max_num_seqs)
            elif (
                (self.args.gpu_tier or str(self.gpu_info.get("inferred_tier", ""))).upper()
                in {"G4", "A100_80GB", "H100"}
                or float(self.gpu_info.get("vram_gb") or 0.0) >= 70.0
            ):
                llm_kwargs["max_num_seqs"] = HIGH_SPEC_DEFAULT_MAX_NUM_SEQS

            if self.quant in {"awq", "gptq", "fp8", "mxfp4"}:
                if self.quant != "mxfp4":
                    llm_kwargs["quantization"] = self.quant
            elif self.quant in {"nf4", "fp4", "int8"}:
                llm_kwargs["quantization"] = "bitsandbytes"
                llm_kwargs["load_format"] = "bitsandbytes"
            if self.lora_path:
                llm_kwargs["enable_lora"] = True

            extra = self.model_cfg.get("extra_engine_args") or {}
            for k, v in extra.items():
                if k not in llm_kwargs or k in {"enable_prefix_caching", "max_num_seqs"}:
                    llm_kwargs[k] = v

            llm_kwargs = sanitize_vllm_kwargs(
                llm_kwargs,
                self.gpu_info,
                gpu_tier=self.args.gpu_tier,
                model_id=self.model_id,
                architecture=str(self.model_cfg.get("architecture", "")),
            )

            # Filter optional engine kwargs against installed vLLM signature so newer flags
            # like `language_model_only` degrade safely on older vLLM builds.
            sig = inspect.signature(LLM.__init__)
            if "kwargs" not in sig.parameters:
                valid_params = set(sig.parameters)
                llm_kwargs = {k: v for k, v in llm_kwargs.items() if k in valid_params}

            self.llm = LLM(**llm_kwargs)
            self.tokenizer = self.llm.get_tokenizer()
            if self.lora_path:
                from vllm.lora.request import LoRARequest  # type: ignore[import-not-found]

                lora_name = str(
                    self.model_cfg.get("lora_module_name")
                    or self.model_cfg.get("served_model_name")
                    or "obf_re_rl_adapter"
                )
                self.lora_req = LoRARequest(lora_name, 1, self.lora_path)
            print(
                f"[probe_model] vLLM loaded {self.model_id} in {time.perf_counter() - t0:.1f}s "
                f"(dtype={dtype}, max_model_len={max_len}, "
                f"kv_cache={llm_kwargs.get('kv_cache_dtype', 'auto')}, "
                f"max_num_seqs={llm_kwargs.get('max_num_seqs', 'default')}, "
                f"prefix_caching={llm_kwargs.get('enable_prefix_caching', False)})",
                file=sys.stderr,
            )
            return

        # Transformers path (with AutoModelForImageTextToText fallback for VLM text models).
        from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore[import-not-found]

        torch_dtype = {
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
            "float32": torch.float32,
        }[dtype]
        model_kwargs: dict[str, Any] = {
            "trust_remote_code": trust_remote,
            "device_map": "auto" if self.gpu_info["cuda_available"] else None,
        }
        if self.quant in {"nf4", "fp4", "int8"} and self.gpu_info["cuda_available"]:
            from transformers import BitsAndBytesConfig  # type: ignore[import-not-found]

            if self.quant == "int8":
                model_kwargs["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
            else:
                model_kwargs["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type=self.quant,
                    bnb_4bit_use_double_quant=True,
                    bnb_4bit_compute_dtype=torch_dtype,
                )
        else:
            model_kwargs["torch_dtype"] = torch_dtype

        self.tokenizer = AutoTokenizer.from_pretrained(
            self.local_model_ref, trust_remote_code=trust_remote
        )
        if self.tokenizer.pad_token is None and self.tokenizer.eos_token is not None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "left"

        try:
            self.model = AutoModelForCausalLM.from_pretrained(self.local_model_ref, **model_kwargs)
        except ValueError as exc:
            try:
                from transformers import AutoModelForImageTextToText  # type: ignore[import-not-found]
            except ImportError:
                raise exc from None
            print(
                f"[probe_model] AutoModelForCausalLM failed ({exc}); "
                "retrying with AutoModelForImageTextToText.",
                file=sys.stderr,
            )
            self.model = AutoModelForImageTextToText.from_pretrained(
                self.local_model_ref, **model_kwargs
            )
        if self.lora_path:
            from peft import PeftModel  # type: ignore[import-not-found]

            self.model = PeftModel.from_pretrained(self.model, self.lora_path)
        self.model.eval()
        print(
            f"[probe_model] transformers loaded {self.model_id} in {time.perf_counter() - t0:.1f}s "
            f"(dtype={dtype}, max_model_len={max_len}, quant={self.quant})",
            file=sys.stderr,
        )

    def _fit_max_tokens(self, prompt_text: str, requested_max: int) -> int:
        """Clamp ``requested_max`` safely inside ``self.max_model_len`` without truncating unnecessarily."""
        if self.max_model_len <= 0 or self.tokenizer is None:
            return max(1, requested_max)
        try:
            prompt_toks = len(self.tokenizer.encode(prompt_text, add_special_tokens=False))
        except Exception:
            prompt_toks = max(1, len(prompt_text) // 4)
        available = max(64, self.max_model_len - prompt_toks - 16)
        return max(1, min(requested_max, available))

    def generate_batch(self, group_reqs: list[dict[str, Any]]) -> list[dict[str, Any]]:
        import torch  # type: ignore[import-not-found]

        gpu_tier = self.args.gpu_tier or self.gpu_info["inferred_tier"]
        cli_bf = int(getattr(self.args, "budget_forcing_tokens", 0) or 0)

        if self.engine == "vllm":
            from vllm import SamplingParams  # type: ignore[import-not-found]

            prompts = [render_prompt(self.tokenizer, req, req.get("model") or self.model_cfg) for req in group_reqs]
            bf_configs = [
                resolve_budget_forcing_config(
                    req,
                    model_cfg=req.get("model") or self.model_cfg,
                    cli_budget_forcing_tokens=cli_bf,
                )
                for req in group_reqs
            ]
            sp_sig = inspect.signature(SamplingParams)
            sp_params = set(sp_sig.parameters)
            sampling_params = []
            for prompt_text, req, (bf_tokens, _ans_tokens) in zip(
                prompts, group_reqs, bf_configs, strict=True
            ):
                req_max = int(req.get("max_tokens", 16384))
                fitted_req_max = self._fit_max_tokens(prompt_text, req_max)
                stage1_max = (
                    min(fitted_req_max, bf_tokens)
                    if (bf_tokens is not None and bf_tokens > 0)
                    else fitted_req_max
                )
                sp_kwargs: dict[str, Any] = {
                    "temperature": float(req.get("temperature", 0.7)),
                    "top_p": float(req.get("top_p", 0.95)),
                    "max_tokens": stage1_max,
                    "n": int(req.get("n", 1)),
                    "seed": req.get("seed"),
                    "stop": req.get("stop") or None,
                }
                plugin_params = req.get("plugin_params") or {}
                if isinstance(plugin_params, dict):
                    raw_lp = plugin_params.get("logprobs")
                    raw_top_lp = plugin_params.get("top_logprobs")
                    if (raw_lp or raw_top_lp is not None) and "logprobs" in sp_params:
                        if raw_top_lp is not None:
                            sp_kwargs["logprobs"] = max(1, int(raw_top_lp))
                        elif raw_lp is True:
                            sp_kwargs["logprobs"] = 1
                        elif isinstance(raw_lp, int) and raw_lp > 0:
                            sp_kwargs["logprobs"] = int(raw_lp)
                    if "structured_outputs" in plugin_params and "structured_outputs" in sp_params:
                        sp_kwargs["structured_outputs"] = plugin_params["structured_outputs"]
                    elif "guided_json" in plugin_params:
                        if "structured_outputs" in sp_params:
                            sp_kwargs["structured_outputs"] = {"json": plugin_params["guided_json"]}
                        elif "guided_decoding" in sp_params:
                            sp_kwargs["guided_decoding"] = {"json": plugin_params["guided_json"]}
                sampling_params.append(SamplingParams(**sp_kwargs))
            t0 = time.perf_counter()
            gen_kwargs: dict[str, Any] = {}
            if self.lora_req is not None:
                gen_kwargs["lora_request"] = self.lora_req
            outputs = self.llm.generate(prompts, sampling_params, **gen_kwargs)

            def _serialize_cand_logprobs(raw_lps: Any) -> list[dict[str, Any]] | None:
                if not raw_lps:
                    return None
                serialized: list[dict[str, Any]] = []
                for pos in raw_lps:
                    if isinstance(pos, dict):
                        entry: dict[str, Any] = {}
                        for tid, lp_obj in pos.items():
                            lp_val = getattr(lp_obj, "logprob", lp_obj)
                            entry[str(tid)] = float(lp_val)
                        serialized.append(entry)
                return serialized or None

            stage1_results: list[list[dict[str, Any]]] = [
                [
                    {
                        "text": cand.text,
                        "num_tokens": len(cand.token_ids),
                        "finish_reason": str(cand.finish_reason or "stop"),
                        "logprobs": _serialize_cand_logprobs(getattr(cand, "logprobs", None)),
                    }
                    for cand in out.outputs
                ]
                for out in outputs
            ]

            def _vllm_stage2_runner(jobs: list[dict[str, Any]]) -> list[dict[str, Any]]:
                s2_prompts = [str(job["prompt"]) for job in jobs]
                s2_params = []
                for job in jobs:
                    job_req = job["req"]
                    base_seed = job_req.get("seed")
                    s2_seed = (
                        int(base_seed) + 10007 + int(job["cand_idx"])
                        if base_seed is not None
                        else None
                    )
                    s2_params.append(
                        SamplingParams(
                            temperature=float(job_req.get("temperature", 0.7)),
                            top_p=float(job_req.get("top_p", 0.95)),
                            max_tokens=int(job["max_tokens"]),
                            n=1,
                            seed=s2_seed,
                            stop=job_req.get("stop") or None,
                        )
                    )
                s2_outs = self.llm.generate(s2_prompts, s2_params, **gen_kwargs)
                return [
                    {
                        "text": o.outputs[0].text if o.outputs else "",
                        "num_tokens": len(o.outputs[0].token_ids) if o.outputs else 0,
                        "finish_reason": str(o.outputs[0].finish_reason or "stop") if o.outputs else "stop",
                    }
                    for o in s2_outs
                ]

            final_results, forced_counts = apply_two_stage_budget_forcing(
                prompts,
                group_reqs,
                stage1_results,
                _vllm_stage2_runner,
                default_model_cfg=self.model_cfg,
                cli_budget_forcing_tokens=cli_bf,
            )
            total_ms = (time.perf_counter() - t0) * 1000.0

            peak_vram = (
                round(torch.cuda.max_memory_allocated() / (1024**3), 3)
                if torch.cuda.is_available()
                else None
            )
            total_comp_tokens = sum(
                sum(int(cand["num_tokens"]) for cand in req_cands) for req_cands in final_results
            )
            batch_tps = (total_comp_tokens / (total_ms / 1000.0)) if total_ms > 0 else 0.0
            per_req_ms = total_ms / max(len(group_reqs), 1)

            responses: list[dict[str, Any]] = []
            for req, out, req_cands, (bf_tokens, _ans_tokens), forced_cnt in zip(
                group_reqs, outputs, final_results, bf_configs, forced_counts, strict=True
            ):
                completions: list[str] = []
                traces: list[str | None] = []
                reasons: list[str] = []
                cand_lps: list[Any] = []
                comp_toks = 0
                for cand in req_cands:
                    trace, cleaned = split_thinking(str(cand["text"]))
                    completions.append(cleaned)
                    traces.append(trace)
                    reasons.append(str(cand.get("finish_reason") or "stop"))
                    cand_lps.append(cand.get("logprobs"))
                    comp_toks += int(cand["num_tokens"])
                prompt_toks = len(out.prompt_token_ids) if out.prompt_token_ids else 0
                resp_meta: dict[str, Any] = {}
                if bf_tokens is not None and bf_tokens > 0:
                    resp_meta["budget_forcing_tokens"] = bf_tokens
                    resp_meta["budget_forced_candidates"] = forced_cnt
                if any(lp is not None for lp in cand_lps):
                    resp_meta["logprobs"] = cand_lps
                responses.append(
                    {
                        "request_id": req["request_id"],
                        "task_id": req.get("task_id", ""),
                        "model_id": self.model_id,
                        "completions": completions,
                        "reasoning_traces": traces,
                        "finish_reasons": reasons,
                        "prompt_tokens": prompt_toks,
                        "completion_tokens": comp_toks,
                        "latency_ms": round(per_req_ms, 2),
                        "tokens_per_sec": round(batch_tps, 2),
                        "peak_vram_gb": peak_vram,
                        "backend": "colab",
                        "gpu_tier": gpu_tier,
                        "estimated_cu_used": 0.0,
                        "error": None,
                        "metadata": resp_meta,
                    }
                )
            return responses

        # Transformers generation path
        max_len = self.args.max_model_len or int(self.model_cfg.get("max_model_len", 8192))
        gen_sig = inspect.signature(self.model.generate)
        responses = []
        for req in group_reqs:
            prompt_text = render_prompt(self.tokenizer, req, req.get("model") or self.model_cfg)
            encoded = self.tokenizer(
                prompt_text,
                return_tensors="pt",
                truncation=True,
                max_length=max_len,
            )
            if self.gpu_info["cuda_available"]:
                encoded = {k: v.to(self.model.device) for k, v in encoded.items()}
            prompt_len = int(encoded["input_ids"].shape[-1])

            temp = float(req.get("temperature", 0.7))
            n_samples = int(req.get("n", 1))
            max_new = int(req.get("max_tokens", 2048))
            bf_tokens, _ans_tokens = resolve_budget_forcing_config(
                req,
                model_cfg=req.get("model") or self.model_cfg,
                cli_budget_forcing_tokens=cli_bf,
            )
            stage1_max = min(max_new, bf_tokens) if (bf_tokens is not None and bf_tokens > 0) else max_new
            seed = req.get("seed")
            if seed is not None:
                torch.manual_seed(int(seed))
                if torch.cuda.is_available():
                    torch.cuda.manual_seed_all(int(seed))

            do_sample = temp > 0.0
            gen_kwargs = {
                "max_new_tokens": stage1_max,
                "do_sample": do_sample,
                "num_return_sequences": n_samples,
                "pad_token_id": self.tokenizer.pad_token_id,
                "eos_token_id": self.tokenizer.eos_token_id,
            }
            if do_sample:
                gen_kwargs["temperature"] = temp
                gen_kwargs["top_p"] = float(req.get("top_p", 0.95))
            if "stop_strings" in gen_sig.parameters and req.get("stop"):
                gen_kwargs["stop_strings"] = list(req["stop"])
                gen_kwargs["tokenizer"] = self.tokenizer

            t0 = time.perf_counter()
            with torch.no_grad():
                output_ids = self.model.generate(**encoded, **gen_kwargs)

            req_stage1_cands: list[dict[str, Any]] = []
            for row in output_ids:
                new_tokens = row[prompt_len:]
                n_toks = int(new_tokens.shape[0])
                raw_decoded = self.tokenizer.decode(new_tokens, skip_special_tokens=False)
                decoded = self.tokenizer.decode(new_tokens, skip_special_tokens=True)
                for stop_str in req.get("stop") or []:
                    if stop_str and stop_str in decoded:
                        decoded = decoded.split(stop_str, 1)[0]
                req_stage1_cands.append(
                    {
                        "text": decoded,
                        "raw_text": raw_decoded,
                        "num_tokens": n_toks,
                        "finish_reason": "length" if n_toks >= stage1_max else "stop",
                    }
                )

            def _tf_stage2_runner(
                jobs: list[dict[str, Any]],
                *,
                _base_gen_kwargs: dict[str, Any] = gen_kwargs,
            ) -> list[dict[str, Any]]:
                out_list: list[dict[str, Any]] = []
                for job in jobs:
                    job_req = job["req"]
                    s2_enc = self.tokenizer(
                        str(job["prompt"]),
                        return_tensors="pt",
                        truncation=True,
                        max_length=max_len,
                    )
                    if self.gpu_info["cuda_available"]:
                        s2_enc = {k: v.to(self.model.device) for k, v in s2_enc.items()}
                    s2_plen = int(s2_enc["input_ids"].shape[-1])
                    s2_max = int(job["max_tokens"])
                    s2_kw = dict(_base_gen_kwargs)
                    s2_kw["max_new_tokens"] = s2_max
                    s2_kw["num_return_sequences"] = 1
                    with torch.no_grad():
                        s2_ids = self.model.generate(**s2_enc, **s2_kw)
                    s2_new = s2_ids[0][s2_plen:]
                    s2_ntoks = int(s2_new.shape[0])
                    s2_dec = self.tokenizer.decode(s2_new, skip_special_tokens=True)
                    for stop_str in job_req.get("stop") or []:
                        if stop_str and stop_str in s2_dec:
                            s2_dec = s2_dec.split(stop_str, 1)[0]
                    out_list.append(
                        {
                            "text": s2_dec,
                            "num_tokens": s2_ntoks,
                            "finish_reason": "length" if s2_ntoks >= s2_max else "stop",
                        }
                    )
                return out_list

            final_req_list, forced_list = apply_two_stage_budget_forcing(
                [prompt_text],
                [req],
                [req_stage1_cands],
                _tf_stage2_runner,
                default_model_cfg=self.model_cfg,
                cli_budget_forcing_tokens=cli_bf,
            )
            elapsed_ms = (time.perf_counter() - t0) * 1000.0

            completions = []
            traces = []
            reasons = []
            comp_tokens = 0
            for cand in final_req_list[0]:
                comp_tokens += int(cand["num_tokens"])
                trace, cleaned = split_thinking(str(cand["text"]))
                completions.append(cleaned)
                traces.append(trace)
                reasons.append(str(cand.get("finish_reason") or "stop"))

            peak_vram = (
                round(torch.cuda.max_memory_allocated() / (1024**3), 3)
                if torch.cuda.is_available()
                else None
            )
            tps = (comp_tokens / (elapsed_ms / 1000.0)) if elapsed_ms > 0 else 0.0
            resp_meta = {}
            if bf_tokens is not None and bf_tokens > 0:
                resp_meta["budget_forcing_tokens"] = bf_tokens
                resp_meta["budget_forced_candidates"] = forced_list[0]
            responses.append(
                {
                    "request_id": req["request_id"],
                    "task_id": req.get("task_id", ""),
                    "model_id": self.model_id,
                    "completions": completions,
                    "reasoning_traces": traces,
                    "finish_reasons": reasons,
                    "prompt_tokens": prompt_len,
                    "completion_tokens": comp_tokens,
                    "latency_ms": round(elapsed_ms, 2),
                    "tokens_per_sec": round(tps, 2),
                    "peak_vram_gb": peak_vram,
                    "backend": "colab",
                    "gpu_tier": gpu_tier,
                    "estimated_cu_used": 0.0,
                    "error": None,
                    "metadata": resp_meta,
                }
            )
        return responses

    def close(self) -> None:
        self.llm = None
        self.model = None
        self.tokenizer = None
        gc.collect()
        try:
            import torch  # type: ignore[import-not-found]

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass


def run_vllm_group(
    model_id: str,
    lora_path: str | None,
    group_reqs: list[dict[str, Any]],
    args: argparse.Namespace,
    gpu_info: dict[str, Any],
) -> list[dict[str, Any]]:
    forced_args = argparse.Namespace(**vars(args))
    forced_args.engine = "vllm"
    session = LoadedModelSession(
        model_id, lora_path, group_reqs[0].get("model") or {}, forced_args, gpu_info
    )
    try:
        return session.generate_batch(group_reqs)
    finally:
        session.close()


def run_transformers_group(
    model_id: str,
    lora_path: str | None,
    group_reqs: list[dict[str, Any]],
    args: argparse.Namespace,
    gpu_info: dict[str, Any],
) -> list[dict[str, Any]]:
    forced_args = argparse.Namespace(**vars(args))
    forced_args.engine = "transformers"
    session = LoadedModelSession(
        model_id, lora_path, group_reqs[0].get("model") or {}, forced_args, gpu_info
    )
    try:
        return session.generate_batch(group_reqs)
    finally:
        session.close()


def run_dry(requests: list[dict[str, Any]], args: argparse.Namespace) -> list[dict[str, Any]]:
    responses: list[dict[str, Any]] = []
    for req in requests:
        model_id = args.model_id or str((req.get("model") or {}).get("model_id", "dry-run-model"))
        n = int(req.get("n", 1))
        responses.append(
            {
                "request_id": req["request_id"],
                "task_id": req.get("task_id", ""),
                "model_id": model_id,
                "completions": ["```c\n/* dry-run completion */\n```"] * n,
                "reasoning_traces": [None] * n,
                "finish_reasons": ["stop"] * n,
                "prompt_tokens": 16,
                "completion_tokens": 8 * n,
                "latency_ms": 1.0,
                "tokens_per_sec": 1000.0,
                "peak_vram_gb": 0.0,
                "backend": "colab",
                "gpu_tier": args.gpu_tier or "LOCAL_CPU",
                "estimated_cu_used": 0.0,
                "error": None,
            }
        )
    return responses


def _handle_persistent_requests(
    requests: list[dict[str, Any]],
    args: argparse.Namespace,
    gpu_info: dict[str, Any],
    cache: dict[tuple[str, str | None], LoadedModelSession],
) -> list[dict[str, Any]]:
    if args.dry_run:
        return run_dry(requests, args)

    grouped: dict[tuple[str, str | None], list[tuple[int, dict[str, Any]]]] = defaultdict(list)
    for idx, req in enumerate(requests):
        mcfg = req.get("model") or {}
        mid = args.model_id or str(mcfg.get("model_id", ""))
        lora = mcfg.get("lora_adapter_path")
        grouped[(mid, lora)].append((idx, req))

    results_by_idx: dict[int, dict[str, Any]] = {}
    for key, indexed_reqs in grouped.items():
        if key not in cache:
            # Evict previous resident model before loading a different checkpoint.
            for old_key in list(cache.keys()):
                cache.pop(old_key).close()
            cache[key] = LoadedModelSession(
                key[0],
                key[1],
                indexed_reqs[0][1].get("model") or {},
                args,
                gpu_info,
            )
        reqs_only = [r for _, r in indexed_reqs]
        group_resps = cache[key].generate_batch(reqs_only)
        for (orig_idx, _), resp in zip(indexed_reqs, group_resps, strict=True):
            results_by_idx[orig_idx] = resp

    return [results_by_idx[i] for i in range(len(requests))]


def serve_interactive_jsonl(args: argparse.Namespace) -> int:
    """Persistent line-by-line JSONL RPC server over stdin/stdout for multi-turn episodes."""
    gpu_info = {"cuda_available": False, "inferred_tier": args.gpu_tier or "LOCAL_CPU"} if args.dry_run else detect_gpu_info()
    cache: dict[tuple[str, str | None], LoadedModelSession] = {}
    try:
        for raw_line in sys.stdin:
            line = raw_line.strip()
            if not line:
                continue
            payload = json.loads(line)
            if isinstance(payload, dict) and payload.get("cmd") == "shutdown":
                print(json.dumps({"status": "shutdown"}), flush=True)
                break
            if isinstance(payload, dict) and payload.get("cmd") == "health":
                print(json.dumps({"status": "ok", "gpu_info": gpu_info}), flush=True)
                continue
            if isinstance(payload, list):
                resps = _handle_persistent_requests(payload, args, gpu_info, cache)
                print(json.dumps({"responses": resps}, ensure_ascii=False), flush=True)
            elif isinstance(payload, dict) and "requests" in payload:
                resps = _handle_persistent_requests(list(payload["requests"]), args, gpu_info, cache)
                print(json.dumps({"responses": resps}, ensure_ascii=False), flush=True)
            else:
                resps = _handle_persistent_requests([payload], args, gpu_info, cache)
                print(json.dumps(resps[0], ensure_ascii=False), flush=True)
    finally:
        for sess in cache.values():
            sess.close()
    return 0


class MicroBatchCoalescer:
    """Coalesces concurrent HTTP ``/generate`` requests into continuous GPU batches.

    When multiple async RE agent instances fire turn requests concurrently, instead of
    serializing 1-by-1 behind a lock, requests arriving within ``coalesce_window_ms``
    (up to ``max_batch_size``) are executed together in a single GPU ``generate_batch``
    call while returning each caller its exact ordered slice.
    """

    def __init__(
        self,
        batch_fn: Callable[[list[dict[str, Any]]], list[dict[str, Any]]],
        *,
        coalesce_window_ms: float = 20.0,
        max_batch_size: int = 64,
    ) -> None:
        self._batch_fn = batch_fn
        self._window_sec = max(0.0, float(coalesce_window_ms) / 1000.0)
        self._max_batch = max(1, int(max_batch_size))
        self._queue: queue.Queue[
            tuple[list[dict[str, Any]], threading.Event, list[Any]] | None
        ] = queue.Queue()
        self._stopped = False
        self._worker = threading.Thread(target=self._run_loop, daemon=True)
        self._worker.start()

    def submit(self, reqs: list[dict[str, Any]]) -> list[dict[str, Any]]:
        if not reqs:
            return []
        ev = threading.Event()
        box: list[Any] = []
        self._queue.put((reqs, ev, box))
        ev.wait()
        if len(box) == 2 and box[0] == "error":
            raise box[1]
        return list(box[0])

    def close(self) -> None:
        if not self._stopped:
            self._stopped = True
            self._queue.put(None)
            self._worker.join(timeout=5.0)

    def _run_loop(self) -> None:
        while True:
            first = self._queue.get()
            if first is None:
                return
            items = [first]
            total_reqs = len(first[0])
            deadline = time.monotonic() + self._window_sec
            while total_reqs < self._max_batch:
                remaining = deadline - time.monotonic()
                if remaining <= 0.0:
                    break
                try:
                    nxt = self._queue.get(timeout=remaining)
                except queue.Empty:
                    break
                if nxt is None:
                    self._dispatch(items)
                    return
                items.append(nxt)
                total_reqs += len(nxt[0])
            self._dispatch(items)

    def _dispatch(
        self,
        items: list[tuple[list[dict[str, Any]], threading.Event, list[Any]]],
    ) -> None:
        merged: list[dict[str, Any]] = []
        slices: list[tuple[int, int]] = []
        for reqs, _ev, _box in items:
            start = len(merged)
            merged.extend(reqs)
            slices.append((start, len(merged)))
        try:
            resps = self._batch_fn(merged)
            for (_reqs, ev, box), (s, e) in zip(items, slices, strict=True):
                box.append(resps[s:e])
                ev.set()
        except Exception as exc:
            for _reqs, ev, box in items:
                box.extend(["error", exc])
                ev.set()


def _format_openai_tool_calls_xml(tool_calls: list[Any]) -> str:
    """Serialize native OpenAI ``message.tool_calls`` into ``<tool_call>`` blocks."""
    blocks: list[str] = []
    for tc in tool_calls:
        if not isinstance(tc, dict):
            continue
        fn = tc.get("function") if isinstance(tc.get("function"), dict) else tc
        name = str(fn.get("name") or "").strip()
        if not name:
            continue
        raw_args = fn.get("arguments", {})
        if isinstance(raw_args, str):
            try:
                parsed_args: Any = json.loads(raw_args)
            except json.JSONDecodeError:
                parsed_args = raw_args
        else:
            parsed_args = raw_args
        blocks.append(
            "<tool_call>"
            + json.dumps({"name": name, "arguments": parsed_args}, ensure_ascii=False)
            + "</tool_call>"
        )
    return "\n".join(blocks)


def _discover_vllm_url_models(
    urls: list[str],
    api_key: str,
    *,
    urlopen_fn: Callable[..., Any] | None = None,
) -> dict[str, list[str]]:
    """Query ``/models`` on local vLLM instances so multi-model requests route cleanly."""
    open_url = urlopen_fn if urlopen_fn is not None else urllib.request.urlopen
    model_to_urls: dict[str, list[str]] = defaultdict(list)
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    for base in urls:
        norm = base.rstrip("/")
        if not norm.endswith("/v1"):
            norm = f"{norm}/v1"
        try:
            req = urllib.request.Request(f"{norm}/models", headers=headers)
            with open_url(req, timeout=5.0) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            for item in data.get("data", []):
                mid = str(item.get("id", ""))
                if mid:
                    model_to_urls[mid].append(norm)
        except Exception:
            continue
    return model_to_urls


def run_proxy_vllm_batch(
    requests: list[dict[str, Any]],
    proxy_urls: list[str],
    *,
    api_key: str = "EMPTY",
    gpu_tier: str = "",
    timeout_sec: float = 600.0,
    urlopen_fn: Callable[..., Any] | None = None,
) -> list[dict[str, Any]]:
    """Dispatch a concurrent batch of ``InferenceRequest`` dicts to local hot vLLM server(s).

    Enables zero-reload, zero-public-port continuous batching inside a persistent Colab
    session running 1..N ``serve_vllm.py --daemon`` instances on ``127.0.0.1:8000..``.
    Routes heterogeneous models and LoRA module aliases to their matching port and
    round-robins identical replicas.
    """
    open_url = urlopen_fn if urlopen_fn is not None else urllib.request.urlopen
    norm_urls = [
        (u.rstrip("/") if u.rstrip("/").endswith("/v1") else f"{u.rstrip('/')}/v1")
        for u in proxy_urls
        if u.strip()
    ]
    if not norm_urls:
        raise ValueError("run_proxy_vllm_batch requires at least one vLLM endpoint URL.")

    model_map = _discover_vllm_url_models(norm_urls, api_key, urlopen_fn=open_url)
    rr_counters: dict[str, int] = defaultdict(int)
    rr_lock = threading.Lock()

    def _pick_url(target_model: str, fallback_model: str = "") -> str:
        candidates = (
            model_map.get(target_model)
            or (model_map.get(fallback_model) if fallback_model else None)
            or norm_urls
        )
        rr_key = target_model or fallback_model
        with rr_lock:
            idx = rr_counters[rr_key] % len(candidates)
            rr_counters[rr_key] += 1
        return candidates[idx]

    def _call_one(req: dict[str, Any]) -> dict[str, Any]:
        mcfg = req.get("model") or {}
        mid = str(mcfg.get("model_id", ""))
        served_name = str(
            mcfg.get("lora_module_name") or mcfg.get("served_model_name") or mid
        )
        base = _pick_url(served_name, fallback_model=mid)
        use_chat = bool(req.get("messages"))
        endpoint = f"{base}/chat/completions" if use_chat else f"{base}/completions"
        payload: dict[str, Any] = {
            "model": served_name,
            "temperature": float(req.get("temperature", 0.7)),
            "top_p": float(req.get("top_p", 0.95)),
            "max_tokens": int(req.get("max_tokens", 16384)),
            "n": int(req.get("n", 1)),
        }
        if use_chat:
            payload["messages"] = list(req["messages"])
        else:
            payload["prompt"] = str(req.get("prompt") or "")
        if req.get("seed") is not None:
            payload["seed"] = int(req["seed"])
        if req.get("stop"):
            payload["stop"] = list(req["stop"])
        plugin_params = req.get("plugin_params") or {}
        if isinstance(plugin_params, dict):
            payload.update(plugin_params)
        if use_chat:
            if "top_logprobs" in payload and "logprobs" not in payload:
                payload["logprobs"] = True
            if isinstance(payload.get("logprobs"), int) and not isinstance(
                payload.get("logprobs"), bool
            ):
                top_n = int(payload["logprobs"])
                payload["logprobs"] = top_n > 0
                if top_n > 0:
                    payload.setdefault("top_logprobs", top_n)

        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key or 'EMPTY'}",
        }
        req_timeout = float((req.get("metadata") or {}).get("timeout_sec") or timeout_sec)
        http_req = urllib.request.Request(
            endpoint,
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        t0 = time.perf_counter()
        with open_url(http_req, timeout=max(1.0, req_timeout)) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        completions: list[str] = []
        traces: list[str | None] = []
        reasons: list[str] = []
        choice_logprobs: list[Any] = []
        choice_tool_calls: list[Any] = []
        for choice in data.get("choices") or []:
            reasons.append(str(choice.get("finish_reason") or "stop"))
            choice_logprobs.append(choice.get("logprobs"))
            if isinstance(choice.get("message"), dict):
                msg = choice["message"]
                raw_content = str(msg.get("content") or "")
                native_reasoning = msg.get("reasoning_content") or msg.get("reasoning")
                parsed_trace, cleaned = split_thinking(raw_content)
                raw_tcs = msg.get("tool_calls")
                if isinstance(raw_tcs, list) and raw_tcs:
                    choice_tool_calls.append(raw_tcs)
                    if not cleaned.strip():
                        cleaned = _format_openai_tool_calls_xml(raw_tcs)
                else:
                    choice_tool_calls.append(None)
                traces.append(str(native_reasoning).strip() if native_reasoning else parsed_trace)
                completions.append(cleaned)
            else:
                choice_tool_calls.append(None)
                parsed_trace, cleaned = split_thinking(str(choice.get("text") or ""))
                traces.append(parsed_trace)
                completions.append(cleaned)

        usage = data.get("usage") or {}
        prompt_toks = int(usage.get("prompt_tokens") or 0)
        comp_toks = int(usage.get("completion_tokens") or 0)
        tps = (comp_toks / (elapsed_ms / 1000.0)) if elapsed_ms > 0 else 0.0
        resp_meta: dict[str, Any] = {
            "proxy_endpoint": base,
            "requested_model": served_name,
            "base_model_id": mid,
        }
        if any(lp is not None for lp in choice_logprobs):
            resp_meta["logprobs"] = choice_logprobs
        if any(tc is not None for tc in choice_tool_calls):
            resp_meta["tool_calls"] = choice_tool_calls
        return {
            "request_id": req["request_id"],
            "task_id": req.get("task_id", ""),
            "model_id": str(data.get("model") or served_name),
            "completions": completions,
            "reasoning_traces": traces,
            "finish_reasons": reasons,
            "prompt_tokens": prompt_toks,
            "completion_tokens": comp_toks,
            "latency_ms": round(elapsed_ms, 2),
            "tokens_per_sec": round(tps, 2),
            "peak_vram_gb": None,
            "backend": "colab",
            "gpu_tier": gpu_tier or "G4",
            "estimated_cu_used": 0.0,
            "error": None,
            "metadata": resp_meta,
        }

    max_workers = max(1, min(64, len(requests)))
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        return list(pool.map(_call_one, requests))


def serve_persistent_http(args: argparse.Namespace) -> int:
    """Persistent continuous-batching HTTP server keeping model resident across turns."""
    gpu_info = (
        {"cuda_available": False, "inferred_tier": args.gpu_tier or "LOCAL_CPU"}
        if args.dry_run
        else detect_gpu_info()
    )
    cache: dict[tuple[str, str | None], LoadedModelSession] = {}
    coalescer = MicroBatchCoalescer(
        lambda batch_reqs: _handle_persistent_requests(batch_reqs, args, gpu_info, cache),
        coalesce_window_ms=float(getattr(args, "coalesce_ms", 20.0)),
        max_batch_size=int(getattr(args, "max_coalesce_batch", 64)),
    )
    server_ref: list[ThreadingHTTPServer] = []

    class _Handler(BaseHTTPRequestHandler):
        def _send_json(self, code: int, obj: Any) -> None:
            body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *log_args: Any) -> None:  # noqa: A002
            return None

        def do_GET(self) -> None:  # noqa: N802
            if self.path == "/health":
                self._send_json(
                    200,
                    {
                        "status": "ok",
                        "gpu_info": gpu_info,
                        "loaded_models": [k[0] for k in cache],
                    },
                )
                return
            self._send_json(404, {"error": "not found"})

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length).decode("utf-8") if length > 0 else "{}"
            payload = json.loads(raw) if raw.strip() else {}

            if self.path == "/shutdown":
                self._send_json(200, {"status": "shutting_down"})
                if server_ref:
                    threading.Thread(target=server_ref[0].shutdown, daemon=True).start()
                return

            if self.path == "/generate":
                reqs = (
                    list(payload["requests"])
                    if isinstance(payload, dict) and "requests" in payload
                    else (payload if isinstance(payload, list) else [payload])
                )
                resps = coalescer.submit(reqs)
                self._send_json(200, {"responses": resps})
                return

            self._send_json(404, {"error": "not found"})

    server = ThreadingHTTPServer((args.serve_host, int(args.serve_http_port)), _Handler)
    server_ref.append(server)
    print(
        json.dumps(
            {
                "status": "listening",
                "host": args.serve_host,
                "port": server.server_port,
                "gpu_info": gpu_info,
            }
        ),
        flush=True,
    )
    try:
        server.serve_forever()
    finally:
        coalescer.close()
        server.server_close()
        for sess in cache.values():
            sess.close()
    return 0


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.serve_jsonl:
        return serve_interactive_jsonl(args)
    if args.serve_http_port and args.serve_http_port > 0:
        return serve_persistent_http(args)

    requests = load_requests(args)
    t_total_start = time.perf_counter()

    if args.dry_run:
        gpu_info = {
            "cuda_available": False,
            "device_name": "dry-run",
            "vram_gb": 0.0,
            "compute_capability": [0, 0],
            "supports_bf16": False,
            "supports_fp8": False,
            "inferred_tier": args.gpu_tier or "LOCAL_CPU",
        }
        ordered_responses = run_dry(requests, args)
    elif getattr(args, "proxy_vllm_urls", ""):
        gpu_info = detect_gpu_info()
        urls = [u.strip() for u in str(args.proxy_vllm_urls).split(",") if u.strip()]
        ordered_responses = run_proxy_vllm_batch(
            requests,
            urls,
            api_key=str(getattr(args, "proxy_api_key", "EMPTY") or "EMPTY"),
            gpu_tier=args.gpu_tier or str(gpu_info.get("inferred_tier", "G4")),
        )
    else:
        gpu_info = detect_gpu_info()
        print(f"[probe_model] GPU info: {json.dumps(gpu_info)}", file=sys.stderr)

        # Group requests by (model_id, lora_adapter_path) while preserving original order.
        grouped: dict[tuple[str, str | None], list[tuple[int, dict[str, Any]]]] = defaultdict(list)
        for idx, req in enumerate(requests):
            mcfg = req.get("model") or {}
            mid = args.model_id or str(mcfg.get("model_id", ""))
            if not mid:
                raise ValueError(f"Request {req.get('request_id')} missing model.model_id")
            lora = mcfg.get("lora_adapter_path")
            grouped[(mid, lora)].append((idx, req))

        results_by_idx: dict[int, dict[str, Any]] = {}
        for (mid, lora), indexed_reqs in grouped.items():
            reqs_only = [r for _, r in indexed_reqs]
            mcfg = reqs_only[0].get("model") or {}
            quant = args.quantization if args.quantization != "none" else str(mcfg.get("quantization", "none"))
            engine = _choose_engine(args.engine, quant, model_id=mid)
            print(
                f"[probe_model] Running {len(reqs_only)} requests for {mid} via engine={engine}",
                file=sys.stderr,
            )
            if engine == "vllm":
                group_resps = run_vllm_group(mid, lora, reqs_only, args, gpu_info)
            else:
                group_resps = run_transformers_group(mid, lora, reqs_only, args, gpu_info)
            for (orig_idx, _), resp in zip(indexed_reqs, group_resps, strict=True):
                results_by_idx[orig_idx] = resp

        ordered_responses = [results_by_idx[i] for i in range(len(requests))]

    total_wall_sec = round(time.perf_counter() - t_total_start, 3)
    jsonl_text = "\n".join(json.dumps(r, ensure_ascii=False) for r in ordered_responses) + (
        "\n" if ordered_responses else ""
    )

    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(jsonl_text, encoding="utf-8")

    if args.stdout_jsonl or not args.output:
        print(JSONL_BEGIN_MARKER)
        print(jsonl_text, end="")
        print(JSONL_END_MARKER)

    total_comp_tokens = sum(int(r.get("completion_tokens", 0)) for r in ordered_responses)
    peak_vrams = [r["peak_vram_gb"] for r in ordered_responses if r.get("peak_vram_gb") is not None]
    telemetry = {
        "num_requests": len(ordered_responses),
        "total_completion_tokens": total_comp_tokens,
        "wall_time_sec": total_wall_sec,
        "aggregate_tokens_per_sec": round(total_comp_tokens / total_wall_sec, 2)
        if total_wall_sec > 0
        else 0.0,
        "peak_vram_gb": max(peak_vrams) if peak_vrams else None,
        "gpu_info": gpu_info,
    }
    if args.telemetry_output:
        tpath = Path(args.telemetry_output)
        tpath.parent.mkdir(parents=True, exist_ok=True)
        tpath.write_text(json.dumps(telemetry, indent=2) + "\n", encoding="utf-8")
    print(f"[probe_model] Telemetry: {json.dumps(telemetry)}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
