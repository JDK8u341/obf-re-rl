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
import re
import sys
import threading
import time
from collections import defaultdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

JSONL_BEGIN_MARKER = "<<<OBF_RE_RL_JSONL_BEGIN>>>"
JSONL_END_MARKER = "<<<OBF_RE_RL_JSONL_END>>>"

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


def sanitize_vllm_kwargs(
    llm_kwargs: dict[str, Any],
    gpu_info: dict[str, Any],
    gpu_tier: str = "",
) -> dict[str, Any]:
    """Sanitize vLLM init kwargs for Blackwell ``G4`` (``sm_120``) and model safety.

    On ``G4`` / ``sm_120``, forces BF16 KV cache (``kv_cache_dtype="auto"``) to
    prevent ``vllm#41651`` FP8 KV-cache corruption.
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

    # Strip non-LLM.__init__ server-only CLI args (e.g. reasoning_parser/tool_call_parser)
    # that belong to vLLM's OpenAI API server rather than offline LLM().
    for server_only_key in ("reasoning_parser", "tool_call_parser"):
        cleaned.pop(server_only_key, None)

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
    if "<think>" in text and "</think>" not in text:
        parts = text.split("<think>", 1)
        return parts[1].strip() or None, parts[0].strip()
    if "<|channel>thought" in text and "<channel|>" not in text:
        parts = text.split("<|channel>thought", 1)
        return parts[1].strip() or None, parts[0].strip()
    return None, text.strip()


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
        default=float(os.environ.get("OBF_RE_RL_GPU_MEM_UTIL", "0.88")),
        help="Fraction of GPU VRAM reserved by vLLM.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=int(os.environ.get("OBF_RE_RL_BATCH_SIZE", "4")),
        help="Micro-batch size for transformers generation.",
    )
    parser.add_argument(
        "--gpu-tier",
        default=os.environ.get("OBF_RE_RL_GPU_TIER", ""),
        help="GPU tier label to tag in responses (e.g. T4, L4, G4, A100).",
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
        self.local_model_ref = _maybe_prefetch_with_ignore_patterns(model_id)
        self._load()

    def _load(self) -> None:
        import torch  # type: ignore[import-not-found]

        dtype = resolve_dtype(
            self.args.dtype if self.args.dtype != "auto" else str(self.model_cfg.get("dtype", "auto")),
            supports_bf16=self.gpu_info["supports_bf16"],
            cuda_available=self.gpu_info["cuda_available"],
        )
        max_len = self.args.max_model_len or int(self.model_cfg.get("max_model_len", 8192))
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
            }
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
                if k not in llm_kwargs:
                    llm_kwargs[k] = v

            llm_kwargs = sanitize_vllm_kwargs(
                llm_kwargs,
                self.gpu_info,
                gpu_tier=self.args.gpu_tier,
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

                self.lora_req = LoRARequest("obf_re_rl_adapter", 1, self.lora_path)
            print(
                f"[probe_model] vLLM loaded {self.model_id} in {time.perf_counter() - t0:.1f}s "
                f"(dtype={dtype}, kv_cache={llm_kwargs.get('kv_cache_dtype', 'auto')})",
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
            f"(dtype={dtype}, quant={self.quant})",
            file=sys.stderr,
        )

    def generate_batch(self, group_reqs: list[dict[str, Any]]) -> list[dict[str, Any]]:
        import torch  # type: ignore[import-not-found]

        gpu_tier = self.args.gpu_tier or self.gpu_info["inferred_tier"]

        if self.engine == "vllm":
            from vllm import SamplingParams  # type: ignore[import-not-found]

            prompts = [render_prompt(self.tokenizer, req, req.get("model") or self.model_cfg) for req in group_reqs]
            sampling_params = [
                SamplingParams(
                    temperature=float(req.get("temperature", 0.7)),
                    top_p=float(req.get("top_p", 0.95)),
                    max_tokens=int(req.get("max_tokens", 2048)),
                    n=int(req.get("n", 1)),
                    seed=req.get("seed"),
                    stop=req.get("stop") or None,
                )
                for req in group_reqs
            ]
            t0 = time.perf_counter()
            gen_kwargs: dict[str, Any] = {}
            if self.lora_req is not None:
                gen_kwargs["lora_request"] = self.lora_req
            outputs = self.llm.generate(prompts, sampling_params, **gen_kwargs)
            total_ms = (time.perf_counter() - t0) * 1000.0

            peak_vram = (
                round(torch.cuda.max_memory_allocated() / (1024**3), 3)
                if torch.cuda.is_available()
                else None
            )
            total_comp_tokens = sum(
                sum(len(cand.token_ids) for cand in out.outputs) for out in outputs
            )
            batch_tps = (total_comp_tokens / (total_ms / 1000.0)) if total_ms > 0 else 0.0
            per_req_ms = total_ms / max(len(group_reqs), 1)

            responses: list[dict[str, Any]] = []
            for req, out in zip(group_reqs, outputs, strict=True):
                completions: list[str] = []
                traces: list[str | None] = []
                reasons: list[str] = []
                comp_toks = 0
                for cand in out.outputs:
                    trace, cleaned = split_thinking(cand.text)
                    completions.append(cleaned)
                    traces.append(trace)
                    reasons.append(str(cand.finish_reason or "stop"))
                    comp_toks += len(cand.token_ids)
                prompt_toks = len(out.prompt_token_ids) if out.prompt_token_ids else 0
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
            seed = req.get("seed")
            if seed is not None:
                torch.manual_seed(int(seed))
                if torch.cuda.is_available():
                    torch.cuda.manual_seed_all(int(seed))

            do_sample = temp > 0.0
            gen_kwargs = {
                "max_new_tokens": max_new,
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
            elapsed_ms = (time.perf_counter() - t0) * 1000.0

            completions = []
            traces = []
            reasons = []
            comp_tokens = 0
            for row in output_ids:
                new_tokens = row[prompt_len:]
                comp_tokens += int(new_tokens.shape[0])
                decoded = self.tokenizer.decode(new_tokens, skip_special_tokens=True)
                for stop_str in req.get("stop") or []:
                    if stop_str and stop_str in decoded:
                        decoded = decoded.split(stop_str, 1)[0]
                trace, cleaned = split_thinking(decoded)
                completions.append(cleaned)
                traces.append(trace)
                reasons.append("length" if int(new_tokens.shape[0]) >= max_new else "stop")

            peak_vram = (
                round(torch.cuda.max_memory_allocated() / (1024**3), 3)
                if torch.cuda.is_available()
                else None
            )
            tps = (comp_tokens / (elapsed_ms / 1000.0)) if elapsed_ms > 0 else 0.0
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


def serve_persistent_http(args: argparse.Namespace) -> int:
    """Lightweight persistent HTTP inference server keeping model resident across turns."""
    gpu_info = {"cuda_available": False, "inferred_tier": args.gpu_tier or "LOCAL_CPU"} if args.dry_run else detect_gpu_info()
    cache: dict[tuple[str, str | None], LoadedModelSession] = {}
    lock = threading.Lock()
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
                reqs = list(payload["requests"]) if isinstance(payload, dict) and "requests" in payload else (
                    payload if isinstance(payload, list) else [payload]
                )
                with lock:
                    resps = _handle_persistent_requests(reqs, args, gpu_info, cache)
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
