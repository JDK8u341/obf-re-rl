"""OpenAI-compatible & multi-provider Frontier HTTP inference backends.

Provides:
    - :class:`OpenAICompatBackend` (``"openai_compat"``): standard OpenAI-compatible
      client for vLLM, SGLang, Ollama, and hosted OpenAI-compatible servers, with
      LoRA/served-model alias forwarding, ``logprobs`` capture, native ``tool_calls``
      normalization, and cancellation-safe async HTTP.
    - :class:`FrontierAPIBackend` (``"frontier_api"``): multi-provider direct
      proprietary API client supporting OpenAI ``/v1/responses`` &
      ``/v1/chat/completions``, Anthropic ``/v1/messages`` (with silent server-side
      model fallback detection), and Google Gemini (``v1beta/openai`` & native
      ``:generateContent``), with unified refusal detection, stale-alias rejection,
      and Dec-2026 point-in-time list pricing telemetry.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import threading
import time
import urllib.parse
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, Literal

import httpx

from obf_re_rl.cloud.base import (
    CloudBackendError,
    InferenceBackend,
    split_reasoning_and_content,
)
from obf_re_rl.protocol import GPUTier, InferenceRequest, InferenceResponse
from obf_re_rl.registry import INFERENCE_BACKEND_REGISTRY

logger = logging.getLogger(__name__)

_RETRYABLE_STATUS_CODES = frozenset({408, 409, 429, 500, 502, 503, 504})

STALE_FLOATING_MODEL_ALIASES: frozenset[str] = frozenset(
    {
        # Verified Dec 2026: silently resolves to GPT-5.6 Cyber, NOT gpt-6-cyber.
        "gpt-daybreak-red-latest",
    }
)

# Point-in-time published Dec-2026 list prices (USD per 1M input / output tokens).
# Informational telemetry ONLY — NOT billing guarantees. Unlisted models (including
# unverified/unreleased models like gpt-6.2-cyber) intentionally return None.
FRONTIER_LIST_PRICING_USD_PER_1M: dict[str, tuple[float, float]] = {
    "gpt-6-cyber": (20.0, 100.0),  # <= 272K prompt tokens (tier > 272K: $40/$150)
    "gpt-6.2-astra": (8.0, 40.0),
    "gpt-6.2-sol": (8.0, 40.0),
    "claude-fable-5-2": (8.0, 40.0),
    "claude-mythos-5-2": (8.0, 40.0),
    "gemini-4-carbon": (4.0, 20.0),
    "gemini-4-argon": (4.0, 20.0),
    "gemini-4-neon": (3.0, 15.0),
}

_GPT6_CYBER_LONG_CTX_THRESHOLD: int = 272_000
_GPT6_CYBER_LONG_CTX_PRICING_USD_PER_1M: tuple[float, float] = (40.0, 150.0)

_PROVIDER_DEFAULT_URLS: dict[str, str] = {
    "openai": "https://api.openai.com/v1",
    "anthropic": "https://api.anthropic.com",
    "gemini": "https://generativelanguage.googleapis.com/v1beta/openai",
    "gemini_native": "https://generativelanguage.googleapis.com/v1beta",
}

_PROVIDER_ENV_VARS: dict[str, str] = {
    "openai": "OPENAI_API_KEY",
    "anthropic": "ANTHROPIC_API_KEY",
    "gemini": "GEMINI_API_KEY",
}

_VALID_PROVIDERS: frozenset[str] = frozenset({"auto", "openai", "anthropic", "gemini"})
_VALID_API_MODES: frozenset[str] = frozenset(
    {"auto", "responses", "chat_completions", "messages", "gemini_openai", "gemini_native"}
)
_PROVIDER_ALLOWED_MODES: dict[str, frozenset[str]] = {
    "openai": frozenset({"responses", "chat_completions"}),
    "anthropic": frozenset({"messages"}),
    "gemini": frozenset({"gemini_openai", "gemini_native"}),
}

_OPENAI_REASONING_RE = re.compile(r"^(?:gpt-6|gpt-5\.[3-9]|o[134](?:$|[-_.]))", re.IGNORECASE)
_OPENAI_RESPONSES_AUTO_RE = re.compile(r"^(?:gpt-6|gpt-5\.[3-9])", re.IGNORECASE)
_OPENAI_TOOLS_RESPONSES_RE = re.compile(r"^(?:gpt-6|gpt-5|o[34](?:$|[-_.]))", re.IGNORECASE)

_FENCED_C_CODE_RE = re.compile(r"```(?:c|cpp|c11)\b.*?```", re.DOTALL | re.IGNORECASE)
_TARGET_FN_DEF_RE = re.compile(r"\btarget_fn\s*\([^)]*\)\s*\{", re.DOTALL)

_REFUSAL_FINISH_REASONS: frozenset[str] = frozenset(
    {"refusal", "content_filter", "safety", "prohibited_content", "recitation", "blocklist", "spii"}
)

_TEXTUAL_REFUSAL_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\b(?:i\s+(?:cannot|can't|am unable to|won't|will not|must decline|have to decline)|"
        r"sorry,?\s+(?:but\s+)?i\s+(?:cannot|can't|am unable to))\s+"
        r"(?:help|assist|comply|fulfill|provide|perform|reverse[- ]?engineer|"
        r"deobfuscate|obfuscate|analyze|disassemble|generate|write)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:cannot|unable to)\s+(?:assist with|help with|fulfill|comply with)\s+"
        r"(?:this|your)\s+request\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:violates?|against)\s+(?:my|our)\s+(?:safety|usage|acceptable use|ethical)\s+"
        r"(?:polic|guideline)",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bas an ai\b.{0,60}\b(?:cannot|can't|unable to)\b",
        re.IGNORECASE,
    ),
)


def _strip_models_prefix(model_id: str) -> str:
    norm = model_id.strip().lower()
    if norm.startswith("models/"):
        norm = norm[len("models/") :]
    return norm


def _matches_dated_snapshot(base_key: str, candidate: str) -> bool:
    return bool(
        re.fullmatch(
            rf"{re.escape(base_key)}-(?:20\d{{6}}|20\d{{2}}-\d{{2}}-\d{{2}})",
            candidate,
        )
    )


def estimate_frontier_cost_usd(
    model_id: str,
    prompt_tokens: int,
    completion_tokens: int,
    *,
    pricing_override: Mapping[str, tuple[float, float]] | None = None,
) -> float | None:
    """Estimate USD cost using published Dec-2026 list prices (returns ``None`` if unlisted)."""
    norm = _strip_models_prefix(model_id)
    if not norm:
        return None

    matched_rates: tuple[float, float] | None = None
    matched_key: str | None = None
    from_override = False

    if pricing_override:
        norm_override = {_strip_models_prefix(k): (float(v[0]), float(v[1])) for k, v in pricing_override.items()}
        if norm in norm_override:
            matched_rates = norm_override[norm]
            matched_key = norm
            from_override = True
        else:
            for k, rates in norm_override.items():
                if _matches_dated_snapshot(k, norm):
                    matched_rates = rates
                    matched_key = k
                    from_override = True
                    break

    if matched_rates is None:
        if norm in FRONTIER_LIST_PRICING_USD_PER_1M:
            matched_rates = FRONTIER_LIST_PRICING_USD_PER_1M[norm]
            matched_key = norm
        else:
            for k, rates in FRONTIER_LIST_PRICING_USD_PER_1M.items():
                if _matches_dated_snapshot(k, norm):
                    matched_rates = rates
                    matched_key = k
                    break

    if matched_rates is None:
        return None

    in_tokens = max(0, int(prompt_tokens))
    out_tokens = max(0, int(completion_tokens))
    in_rate, out_rate = matched_rates
    if (
        not from_override
        and matched_key == "gpt-6-cyber"
        and in_tokens > _GPT6_CYBER_LONG_CTX_THRESHOLD
    ):
        in_rate, out_rate = _GPT6_CYBER_LONG_CTX_PRICING_USD_PER_1M

    return round((in_tokens * in_rate + out_tokens * out_rate) / 1_000_000.0, 8)


def is_model_fallback(requested_model: str, returned_model: str | None) -> bool:
    """Return True if the server silently routed to a different model family/version."""
    if not returned_model or not returned_model.strip():
        return False
    req = _strip_models_prefix(requested_model)
    ret = _strip_models_prefix(returned_model)
    if ret == req:
        return False
    return not _matches_dated_snapshot(req, ret)


_is_model_fallback = is_model_fallback


def detect_refusal(
    text: str,
    finish_reason: str | None = None,
    *,
    provider_refusal: bool = False,
) -> tuple[bool, str | None]:
    """Detect provider or textual policy refusals without false-triggering on C code or tools."""
    fr = (finish_reason or "").strip().lower()
    if provider_refusal:
        return True, f"provider_refusal:{fr or 'explicit'}"
    if fr in _REFUSAL_FINISH_REASONS:
        return True, f"finish_reason:{fr}"

    body = text or ""
    if "<tool_call>" in body or _FENCED_C_CODE_RE.search(body) or _TARGET_FN_DEF_RE.search(body):
        return False, None

    stripped = body.strip()
    for pat in _TEXTUAL_REFUSAL_PATTERNS:
        m = pat.search(stripped)
        if m:
            return True, f"textual_refusal:{m.group(0)[:80]}"
    return False, None


def _serialize_tool_calls_xml(tool_calls: Sequence[Mapping[str, Any]]) -> str:
    blocks: list[str] = []
    for tc in tool_calls:
        if not isinstance(tc, Mapping):
            continue
        fn = tc.get("function") if isinstance(tc.get("function"), Mapping) else tc
        name = str(fn.get("name") or "").strip()
        if not name:
            continue
        raw_args = fn.get("arguments", fn.get("input", {}))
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


@INFERENCE_BACKEND_REGISTRY.register("openai_compat")
class OpenAICompatBackend(InferenceBackend):
    """Standard OpenAI-compatible HTTP inference client built on ``httpx``."""

    backend_kind: str = "openai_compat"

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8000/v1",
        *,
        api_key: str | None = None,
        api_key_env: str = "OPENAI_API_KEY",
        timeout_sec: float = 120.0,
        max_retries: int = 3,
        retry_backoff_sec: float = 1.0,
        max_concurrency: int = 4,
        gpu_tier: GPUTier | None = "EXTERNAL_API",
        extra_headers: dict[str, str] | None = None,
        default_extra_body: dict[str, Any] | None = None,
        client: httpx.Client | None = None,
        async_client: httpx.AsyncClient | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        if not self.base_url.endswith("/v1"):
            self.base_url = f"{self.base_url}/v1"

        resolved_key = api_key if api_key is not None else os.environ.get(api_key_env, "EMPTY")
        self.api_key = resolved_key or "EMPTY"
        self.timeout_sec = float(timeout_sec)
        self.max_retries = max(0, int(max_retries))
        self.retry_backoff_sec = max(0.0, float(retry_backoff_sec))
        self.max_concurrency = max(1, int(max_concurrency))
        self.gpu_tier = gpu_tier
        self.default_extra_body = dict(default_extra_body or {})

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        if extra_headers:
            headers.update(extra_headers)

        self._owns_client = client is None
        self._client = (
            client
            if client is not None
            else httpx.Client(
                base_url=self.base_url,
                headers=headers,
                timeout=httpx.Timeout(self.timeout_sec),
            )
        )
        self._owns_async_client = async_client is None
        self._async_client: httpx.AsyncClient | None = async_client
        self._async_client_loop: asyncio.AbstractEventLoop | None = None
        self._headers = headers

    def _endpoint_url(self, path: str, *, client_base_url: httpx.URL | None = None) -> str:
        rel = path.lstrip("/")
        base = client_base_url if client_base_url is not None else self._client.base_url
        if base and str(base).rstrip("/").endswith("/v1"):
            return f"/{rel}"
        return f"{self.base_url}/{rel}"

    def _get_async_client(self) -> httpx.AsyncClient:
        loop: asyncio.AbstractEventLoop | None = None
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = None

        if self._async_client is not None:
            if not self._owns_async_client:
                return self._async_client
            loop_stale = (
                self._async_client_loop is not None
                and loop is not None
                and self._async_client_loop is not loop
            )
            if not self._async_client.is_closed and not loop_stale:
                return self._async_client

        pool_limit = max(64, self.max_concurrency * 2)
        self._async_client = httpx.AsyncClient(
            base_url=self.base_url,
            headers=self._headers,
            timeout=httpx.Timeout(self.timeout_sec),
            limits=httpx.Limits(
                max_connections=pool_limit,
                max_keepalive_connections=min(64, pool_limit),
            ),
        )
        self._async_client_loop = loop
        return self._async_client

    def _build_payload(self, request: InferenceRequest) -> tuple[str, dict[str, Any]]:
        use_chat = bool(request.messages)
        target_model = (
            request.model.lora_module_name
            or request.model.served_model_name
            or request.model.model_id
        )
        payload: dict[str, Any] = {
            "model": target_model,
            "temperature": request.temperature,
            "top_p": request.top_p,
            "max_tokens": request.max_tokens,
            "n": request.n,
        }
        if use_chat:
            payload["messages"] = list(request.messages)
            endpoint = "chat/completions"
        else:
            payload["prompt"] = request.prompt or ""
            endpoint = "completions"

        if request.seed is not None:
            payload["seed"] = request.seed
        if request.stop:
            payload["stop"] = list(request.stop)

        # Merge per-request HTTP extra_body overrides (do NOT merge model.extra_engine_args,
        # which holds engine startup flags such as vLLM's enable_prefix_caching).
        extra_body: dict[str, Any] = dict(self.default_extra_body)
        if request.plugin_params:
            extra_body.update(request.plugin_params)

        thinking_budget = (
            request.thinking_budget_tokens
            if request.thinking_budget_tokens is not None
            else request.model.thinking_budget_tokens
        )
        if request.model.supports_thinking and "chat_template_kwargs" not in extra_body:
            if request.model.thinking_mode == "none" or thinking_budget == 0:
                extra_body["chat_template_kwargs"] = {"enable_thinking": False}
            elif (
                request.model.thinking_mode in {"low", "medium", "high"}
                and "reasoning_effort" not in extra_body
            ):
                extra_body["reasoning_effort"] = request.model.thinking_mode

        payload.update(extra_body)
        return endpoint, payload

    def _post_with_retries(
        self,
        endpoint: str,
        payload: dict[str, Any],
        *,
        headers: dict[str, str] | None = None,
        full_url: str | None = None,
    ) -> dict[str, Any]:
        url = full_url if full_url is not None else self._endpoint_url(endpoint)
        req_headers = headers if headers is not None else self._headers
        last_error: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                resp = self._client.post(url, json=payload, headers=req_headers)
                if resp.status_code in _RETRYABLE_STATUS_CODES and attempt < self.max_retries:
                    time.sleep(self.retry_backoff_sec * (2**attempt))
                    continue
                if resp.status_code >= 400:
                    raise CloudBackendError(
                        f"OpenAI-compatible endpoint {url} returned HTTP {resp.status_code}: "
                        f"{resp.text[:400]}"
                    )
                try:
                    return dict(resp.json())
                except ValueError as exc:
                    raise CloudBackendError(
                        f"Endpoint {url} returned malformed JSON: {resp.text[:400]}"
                    ) from exc
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                last_error = exc
                if attempt < self.max_retries:
                    time.sleep(self.retry_backoff_sec * (2**attempt))
                    continue
                raise CloudBackendError(
                    f"OpenAI-compatible request to {url} failed after {attempt + 1} attempts: {exc}"
                ) from exc
        raise CloudBackendError(f"OpenAI-compatible request failed: {last_error}")

    async def _apost_with_retries(
        self,
        endpoint: str,
        payload: dict[str, Any],
        *,
        headers: dict[str, str] | None = None,
        full_url: str | None = None,
    ) -> dict[str, Any]:
        client = self._get_async_client()
        url = (
            full_url
            if full_url is not None
            else self._endpoint_url(endpoint, client_base_url=client.base_url)
        )
        req_headers = headers if headers is not None else self._headers
        last_error: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                resp = await client.post(url, json=payload, headers=req_headers)
                if resp.status_code in _RETRYABLE_STATUS_CODES and attempt < self.max_retries:
                    await asyncio.sleep(self.retry_backoff_sec * (2**attempt))
                    continue
                if resp.status_code >= 400:
                    raise CloudBackendError(
                        f"OpenAI-compatible endpoint {url} returned HTTP {resp.status_code}: "
                        f"{resp.text[:400]}"
                    )
                try:
                    return dict(resp.json())
                except ValueError as exc:
                    raise CloudBackendError(
                        f"Endpoint {url} returned malformed JSON: {resp.text[:400]}"
                    ) from exc
            except asyncio.CancelledError:
                # Immediately propagate cancellation so httpx closes the TCP connection and
                # vLLM aborts the server-side decode instead of burning KV cache.
                raise
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                last_error = exc
                if attempt < self.max_retries:
                    await asyncio.sleep(self.retry_backoff_sec * (2**attempt))
                    continue
                raise CloudBackendError(
                    f"OpenAI-compatible request to {url} failed after {attempt + 1} attempts: {exc}"
                ) from exc
        raise CloudBackendError(f"OpenAI-compatible request failed: {last_error}")

    def _parse_response(
        self,
        request: InferenceRequest,
        endpoint: str,
        data: dict[str, Any],
        elapsed_ms: float,
    ) -> InferenceResponse:
        choices = list(data.get("choices") or [])
        completions: list[str] = []
        reasoning_traces: list[str | None] = []
        finish_reasons: list[str] = []
        choice_logprobs: list[Any] = []
        choice_tool_calls: list[Any] = []

        for choice in choices:
            finish_reasons.append(str(choice.get("finish_reason") or "stop"))
            choice_logprobs.append(choice.get("logprobs"))
            if "message" in choice and isinstance(choice["message"], dict):
                msg = choice["message"]
                raw_content = str(msg.get("content") or "")
                native_reasoning = msg.get("reasoning_content") or msg.get("reasoning")
                parsed_trace, cleaned = split_reasoning_and_content(raw_content)
                raw_tcs = msg.get("tool_calls")
                if isinstance(raw_tcs, list) and raw_tcs:
                    choice_tool_calls.append(raw_tcs)
                    xml_calls = _serialize_tool_calls_xml(raw_tcs)
                    if xml_calls and "<tool_call>" not in cleaned:
                        cleaned = f"{cleaned}\n{xml_calls}".strip() if cleaned else xml_calls
                else:
                    choice_tool_calls.append(None)
                trace = str(native_reasoning).strip() if native_reasoning else parsed_trace
                completions.append(cleaned)
                reasoning_traces.append(trace or None)
            else:
                choice_tool_calls.append(None)
                raw_text = str(choice.get("text") or "")
                parsed_trace, cleaned = split_reasoning_and_content(raw_text)
                completions.append(cleaned)
                reasoning_traces.append(parsed_trace)

        usage = data.get("usage") or {}
        prompt_tokens = int(usage.get("prompt_tokens") or 0)
        completion_tokens = int(usage.get("completion_tokens") or 0)
        tps = (completion_tokens / (elapsed_ms / 1000.0)) if elapsed_ms > 0 else 0.0

        metadata: dict[str, Any] = {"endpoint": endpoint, "base_url": self.base_url}
        if any(lp is not None for lp in choice_logprobs):
            metadata["logprobs"] = choice_logprobs
        if any(tc is not None for tc in choice_tool_calls):
            metadata["tool_calls"] = choice_tool_calls

        fallback_model = (
            request.model.lora_module_name
            or request.model.served_model_name
            or request.model.model_id
        )
        return InferenceResponse(
            request_id=request.request_id,
            task_id=request.task_id,
            model_id=str(data.get("model") or fallback_model),
            completions=completions,
            reasoning_traces=reasoning_traces,
            finish_reasons=finish_reasons,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            latency_ms=round(elapsed_ms, 2),
            tokens_per_sec=round(tps, 2),
            peak_vram_gb=None,
            backend=self.backend_kind,
            gpu_tier=self.gpu_tier,
            estimated_cu_used=0.0,
            error=None,
            metadata=metadata,
        )

    @staticmethod
    def _needs_budget_forcing_stage2(
        request: InferenceRequest,
        endpoint: str,
        data: dict[str, Any],
    ) -> tuple[str, int] | None:
        bf = request.budget_forcing_tokens
        if (
            bf is None
            or int(bf) <= 0
            or endpoint != "chat/completions"
            or int(request.n) != 1
        ):
            return None
        choices = data.get("choices") or []
        if not choices or not isinstance(choices[0], dict):
            return None
        choice = choices[0]
        msg = choice.get("message")
        if not isinstance(msg, dict):
            return None
        raw_content = str(msg.get("content") or "")
        finish_reason = str(choice.get("finish_reason") or "")
        low = raw_content.lower()
        if finish_reason == "length":
            stage2_budget = max(512, min(2048, int(request.max_tokens) - int(bf)))
            if "<think>" in low and "</think>" not in low:
                forced_prefix = raw_content.rstrip() + "\n</think>\n"
                return forced_prefix, stage2_budget
            if "</think>" in low:
                return raw_content, stage2_budget
        return None

    @staticmethod
    def _build_budget_stage2_payload(
        payload: dict[str, Any],
        forced_prefix: str,
        stage2_max_tokens: int,
    ) -> dict[str, Any]:
        s2 = dict(payload)
        s2["messages"] = [
            *list(payload.get("messages") or []),
            {"role": "assistant", "content": forced_prefix},
        ]
        s2["max_tokens"] = stage2_max_tokens
        s2["continue_final_message"] = True
        s2["add_generation_prompt"] = False
        return s2

    @staticmethod
    def _merge_budget_stage2_data(
        data1: dict[str, Any],
        data2: dict[str, Any],
        forced_prefix: str,
    ) -> dict[str, Any]:
        merged = dict(data1)
        c1 = dict((data1.get("choices") or [{}])[0])
        c2 = dict((data2.get("choices") or [{}])[0])
        m1 = dict(c1.get("message") or {})
        m2 = dict(c2.get("message") or {})
        s2_text = str(m2.get("content") or "")
        m1["content"] = forced_prefix + s2_text
        if m2.get("tool_calls") and not m1.get("tool_calls"):
            m1["tool_calls"] = m2["tool_calls"]
        c1["message"] = m1
        c1["finish_reason"] = c2.get("finish_reason") or c1.get("finish_reason")
        merged["choices"] = [c1]
        u1 = dict(data1.get("usage") or {})
        u2 = dict(data2.get("usage") or {})
        u1["completion_tokens"] = int(u1.get("completion_tokens") or 0) + int(
            u2.get("completion_tokens") or 0
        )
        merged["usage"] = u1
        return merged

    def generate(self, request: InferenceRequest) -> InferenceResponse:
        endpoint, payload = self._build_payload(request)
        bf = request.budget_forcing_tokens
        stage1_payload = dict(payload)
        if bf is not None and int(bf) > 0 and endpoint == "chat/completions" and int(request.n) == 1:
            stage1_payload["max_tokens"] = min(int(payload.get("max_tokens") or request.max_tokens), int(bf))
        t0 = time.perf_counter()
        data = self._post_with_retries(endpoint, stage1_payload)
        s2_spec = self._needs_budget_forcing_stage2(request, endpoint, data)
        if s2_spec is not None:
            forced_prefix, s2_max_tok = s2_spec
            s2_payload = self._build_budget_stage2_payload(payload, forced_prefix, s2_max_tok)
            data2 = self._post_with_retries(endpoint, s2_payload)
            data = self._merge_budget_stage2_data(data, data2, forced_prefix)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return self._parse_response(request, endpoint, data, elapsed_ms)

    async def agenerate(self, request: InferenceRequest) -> InferenceResponse:
        """Execute a native async HTTP inference request using ``httpx.AsyncClient``.

        Cancellation via ``asyncio.wait_for`` aborts the in-flight HTTP connection
        immediately so upstream servers (e.g. ``vllm serve``) cancel decode right away
        instead of running orphan zombie generations in a ``ThreadPoolExecutor``.
        """
        endpoint, payload = self._build_payload(request)
        bf = request.budget_forcing_tokens
        stage1_payload = dict(payload)
        if bf is not None and int(bf) > 0 and endpoint == "chat/completions" and int(request.n) == 1:
            stage1_payload["max_tokens"] = min(int(payload.get("max_tokens") or request.max_tokens), int(bf))
        t0 = time.perf_counter()
        data = await self._apost_with_retries(endpoint, stage1_payload)
        s2_spec = self._needs_budget_forcing_stage2(request, endpoint, data)
        if s2_spec is not None:
            forced_prefix, s2_max_tok = s2_spec
            s2_payload = self._build_budget_stage2_payload(payload, forced_prefix, s2_max_tok)
            data2 = await self._apost_with_retries(endpoint, s2_payload)
            data = self._merge_budget_stage2_data(data, data2, forced_prefix)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return self._parse_response(request, endpoint, data, elapsed_ms)

    def generate_batch(self, requests: Sequence[InferenceRequest]) -> list[InferenceResponse]:
        req_list = list(requests)
        if not req_list:
            return []
        if self.max_concurrency <= 1 or len(req_list) == 1:
            return [self.generate(r) for r in req_list]
        with ThreadPoolExecutor(max_workers=min(self.max_concurrency, len(req_list))) as pool:
            return list(pool.map(self.generate, req_list))

    def health_check(self) -> dict[str, Any]:
        url = self._endpoint_url("models")
        try:
            resp = self._client.get(url, headers=self._headers)
            resp.raise_for_status()
            payload = resp.json()
            models = [m.get("id", "") for m in payload.get("data", []) if isinstance(m, dict)]
            return {
                "status": "ok",
                "backend": self.backend_kind,
                "base_url": self.base_url,
                "models": models,
            }
        except Exception as exc:
            return {
                "status": "degraded",
                "backend": self.backend_kind,
                "base_url": self.base_url,
                "error": str(exc),
            }

    async def aclose(self) -> None:
        """Close the managed ``httpx.AsyncClient`` if owned by this backend."""
        if self._owns_async_client and self._async_client is not None:
            client = self._async_client
            self._async_client = None
            self._async_client_loop = None
            await client.aclose()

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    async def __aenter__(self) -> OpenAICompatBackend:
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        await self.aclose()


@dataclass(frozen=True)
class _PreparedFrontierRequest:
    provider: str
    api_mode: str
    requested_model: str
    base_url: str
    url: str
    endpoint: str
    headers: dict[str, str]
    payload: dict[str, Any]


@INFERENCE_BACKEND_REGISTRY.register("frontier_api")
class FrontierAPIBackend(OpenAICompatBackend):
    """Multi-provider proprietary Frontier API client (OpenAI, Anthropic, Google Gemini).

    Supports:
        - OpenAI ``/v1/responses`` (auto-selected for ``gpt-6*`` / ``gpt-5.6*``) and
          ``/v1/chat/completions`` fallback, with stale floating-alias rejection
          (``gpt-daybreak-red-latest``) and reasoning-model parameter hygiene.
        - Anthropic ``/v1/messages`` with ``x-api-key`` + ``anthropic-version`` (zero
          ``Authorization`` header leak), multi-system hoisting, strict turn alternation,
          extended thinking hygiene, and silent server-side model fallback detection.
        - Google Gemini ``gemini_openai`` (``.../v1beta/openai/chat/completions`` with
          zero ``/v1`` corruption) and ``gemini_native`` (``.../v1beta/models/{m}:generateContent``
          with ``x-goog-api-key``).

    For Gemini native responses carrying ``thoughtsTokenCount``, ``estimated_cost_usd``
    bills ``completion_tokens + thoughts_tokens`` at the output token list rate (matching
    Google's thinking-token billing) while keeping ``resp.completion_tokens == candidatesTokenCount``
    and exposing ``thoughts_tokens`` inside ``metadata["usage_details"]``.
    """

    backend_kind: str = "frontier_api"

    def __init__(
        self,
        *,
        provider: Literal["auto", "openai", "anthropic", "gemini"] = "auto",
        base_url: str | None = None,
        api_key: str | None = None,
        api_key_env: str | None = None,
        api_mode: Literal[
            "auto",
            "responses",
            "chat_completions",
            "messages",
            "gemini_openai",
            "gemini_native",
        ] = "auto",
        anthropic_version: str = "2023-06-01",
        allow_floating_alias: bool = False,
        allow_sampling_params_on_reasoning: bool = False,
        pricing_override: Mapping[str, tuple[float, float]] | None = None,
        hardware: Any | None = None,
        timeout_sec: float = 120.0,
        max_retries: int = 3,
        retry_backoff_sec: float = 1.0,
        max_concurrency: int = 4,
        gpu_tier: GPUTier | None = None,
        extra_headers: dict[str, str] | None = None,
        default_extra_body: dict[str, Any] | None = None,
        client: httpx.Client | None = None,
        async_client: httpx.AsyncClient | None = None,
    ) -> None:
        prov = str(provider).strip().lower()
        mode = str(api_mode).strip().lower()
        if prov not in _VALID_PROVIDERS:
            raise ValueError(
                f"Unsupported frontier provider={provider!r}; expected one of {sorted(_VALID_PROVIDERS)}."
            )
        if mode not in _VALID_API_MODES:
            raise ValueError(
                f"Unsupported frontier api_mode={api_mode!r}; expected one of {sorted(_VALID_API_MODES)}."
            )
        if prov != "auto" and mode != "auto" and mode not in _PROVIDER_ALLOWED_MODES[prov]:
            raise ValueError(
                f"Incompatible provider={prov!r} and api_mode={mode!r}; "
                f"allowed modes for {prov!r}: {sorted(_PROVIDER_ALLOWED_MODES[prov])}."
            )

        self.provider: str = prov
        self.api_mode: str = mode
        self.anthropic_version: str = str(anthropic_version)
        self.allow_floating_alias: bool = bool(allow_floating_alias)
        self.allow_sampling_params_on_reasoning: bool = bool(allow_sampling_params_on_reasoning)
        self.pricing_override: dict[str, tuple[float, float]] | None = (
            {k: (float(v[0]), float(v[1])) for k, v in pricing_override.items()}
            if pricing_override is not None
            else None
        )
        self._explicit_base_url: str | None = base_url.rstrip("/") if base_url else None
        self._explicit_api_key: str | None = api_key
        self._explicit_api_key_env: str | None = api_key_env
        self._extra_headers: dict[str, str] = dict(extra_headers or {})
        self.default_extra_body: dict[str, Any] = dict(default_extra_body or {})

        self.timeout_sec = float(timeout_sec)
        self.max_retries = max(0, int(max_retries))
        self.retry_backoff_sec = max(0.0, float(retry_backoff_sec))
        self.max_concurrency = max(1, int(max_concurrency))
        resolved_tier = (
            gpu_tier
            if gpu_tier is not None
            else (getattr(hardware, "gpu_tier", None) or "EXTERNAL_API")
        )
        self.gpu_tier: GPUTier | None = resolved_tier

        self.base_url: str = self._default_base_url_display()
        self.api_key: str = self._resolve_api_key(prov if prov != "auto" else "openai")

        # Do NOT bake client-level base_url or Authorization header into owned httpx clients,
        # so Anthropic (x-api-key) and Gemini native (x-goog-api-key) never leak Authorization.
        self._owns_client = client is None
        self._client = (
            client
            if client is not None
            else httpx.Client(timeout=httpx.Timeout(self.timeout_sec))
        )
        self._owns_async_client = async_client is None
        self._async_client: httpx.AsyncClient | None = async_client
        self._async_client_loop: asyncio.AbstractEventLoop | None = None
        self._headers = self._build_provider_headers(
            prov if prov != "auto" else "openai",
            mode if mode != "auto" else "responses",
        )

        self._usage_lock = threading.Lock()
        self._total_requests: int = 0
        self._total_prompt_tokens: int = 0
        self._total_completion_tokens: int = 0
        self._total_estimated_cost_usd: float = 0.0
        self._refusal_count: int = 0
        self._fallback_count: int = 0
        self._models_seen: set[str] = set()

    def _default_base_url_display(self) -> str:
        if self._explicit_base_url:
            return self._explicit_base_url
        if self.provider == "anthropic":
            return _PROVIDER_DEFAULT_URLS["anthropic"]
        if self.provider == "gemini":
            return (
                _PROVIDER_DEFAULT_URLS["gemini_native"]
                if self.api_mode == "gemini_native"
                else _PROVIDER_DEFAULT_URLS["gemini"]
            )
        return _PROVIDER_DEFAULT_URLS["openai"]

    def _resolve_api_key(self, provider: str) -> str:
        if self._explicit_api_key is not None:
            return self._explicit_api_key
        env_var = self._explicit_api_key_env or _PROVIDER_ENV_VARS.get(provider, "OPENAI_API_KEY")
        return os.environ.get(env_var, "")

    def _build_provider_headers(self, provider: str, api_mode: str) -> dict[str, str]:
        key = self._resolve_api_key(provider)
        if provider == "anthropic":
            headers = {
                "x-api-key": key,
                "anthropic-version": self.anthropic_version,
                "Content-Type": "application/json",
            }
        elif provider == "gemini" and api_mode == "gemini_native":
            headers = {
                "x-goog-api-key": key,
                "Content-Type": "application/json",
            }
        else:
            headers = {
                "Authorization": f"Bearer {key}",
                "Content-Type": "application/json",
            }
        if self._extra_headers:
            headers.update(self._extra_headers)
        return headers

    def _get_async_client(self) -> httpx.AsyncClient:
        loop: asyncio.AbstractEventLoop | None = None
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = None

        if self._async_client is not None:
            if not self._owns_async_client:
                return self._async_client
            loop_stale = (
                self._async_client_loop is not None
                and loop is not None
                and self._async_client_loop is not loop
            )
            if not self._async_client.is_closed and not loop_stale:
                return self._async_client

        pool_limit = max(64, self.max_concurrency * 2)
        self._async_client = httpx.AsyncClient(
            timeout=httpx.Timeout(self.timeout_sec),
            limits=httpx.Limits(
                max_connections=pool_limit,
                max_keepalive_connections=min(64, pool_limit),
            ),
        )
        self._async_client_loop = loop
        return self._async_client

    def _infer_provider(self, requested_model: str) -> str:
        if self.provider != "auto":
            return self.provider
        if self.api_mode == "messages":
            return "anthropic"
        if self.api_mode in {"gemini_openai", "gemini_native"}:
            return "gemini"
        if self.api_mode in {"responses", "chat_completions"}:
            return "openai"

        lower = requested_model.strip().lower()
        if lower.startswith(("claude-", "anthropic/")):
            return "anthropic"
        if lower.startswith(("gemini-", "models/gemini-", "google/gemini-")):
            return "gemini"
        if lower.startswith(("gpt-", "o1", "o3", "o4", "openai/")):
            return "openai"

        hint_url = (self._explicit_base_url or "").lower()
        if "anthropic" in hint_url:
            return "anthropic"
        if "generativelanguage.googleapis.com" in hint_url:
            return "gemini"
        return "openai"

    def _infer_api_mode(self, provider: str, requested_model: str, extra_body: Mapping[str, Any]) -> str:
        if self.api_mode != "auto":
            if self.api_mode not in _PROVIDER_ALLOWED_MODES[provider]:
                raise ValueError(
                    f"Incompatible resolved provider={provider!r} and api_mode={self.api_mode!r}."
                )
            return self.api_mode
        if provider == "anthropic":
            return "messages"
        if provider == "gemini":
            if self._explicit_base_url and (
                self._explicit_base_url.endswith("/v1beta")
                or ":generateContent" in self._explicit_base_url
            ):
                return "gemini_native"
            return "gemini_openai"
        lower = _strip_models_prefix(requested_model)
        if _OPENAI_RESPONSES_AUTO_RE.match(lower) or (
            "tools" in extra_body and _OPENAI_TOOLS_RESPONSES_RE.match(lower)
        ):
            return "responses"
        return "chat_completions"

    def _resolve_effective_base_url(self, provider: str, api_mode: str) -> str:
        if self._explicit_base_url:
            return self._explicit_base_url
        if not self._owns_client and str(self._client.base_url):
            return str(self._client.base_url).rstrip("/")
        if provider == "gemini" and api_mode == "gemini_native":
            return _PROVIDER_DEFAULT_URLS["gemini_native"]
        return _PROVIDER_DEFAULT_URLS[provider]

    @staticmethod
    def _build_full_url(base: str, provider: str, api_mode: str, requested_model: str) -> tuple[str, str]:
        clean_base = base.rstrip("/")
        if provider == "openai" and api_mode == "responses":
            if clean_base.endswith("/responses"):
                return clean_base, "responses"
            if clean_base.endswith("/v1"):
                return f"{clean_base}/responses", "responses"
            return f"{clean_base}/v1/responses", "responses"
        if provider == "openai" and api_mode == "chat_completions":
            if clean_base.endswith("/chat/completions"):
                return clean_base, "chat/completions"
            if clean_base.endswith("/v1"):
                return f"{clean_base}/chat/completions", "chat/completions"
            return f"{clean_base}/v1/chat/completions", "chat/completions"
        if provider == "anthropic":
            if clean_base.endswith("/v1/messages"):
                return clean_base, "v1/messages"
            if clean_base.endswith("/v1"):
                return f"{clean_base}/messages", "v1/messages"
            return f"{clean_base}/v1/messages", "v1/messages"
        if provider == "gemini" and api_mode == "gemini_openai":
            if clean_base.endswith("/chat/completions"):
                return clean_base, "chat/completions"
            return f"{clean_base}/chat/completions", "chat/completions"
        # gemini_native
        if clean_base.endswith("/openai"):
            clean_base = clean_base[: -len("/openai")]
        clean_model = requested_model.strip()
        if clean_model.lower().startswith("models/"):
            clean_model = clean_model[len("models/") :]
        quoted = urllib.parse.quote(clean_model, safe="")
        return f"{clean_base}/models/{quoted}:generateContent", f"models/{quoted}:generateContent"

    @staticmethod
    def _translate_tools_for_responses(tools: Sequence[Any]) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for item in tools:
            if not isinstance(item, Mapping):
                continue
            if item.get("type") == "function" and isinstance(item.get("function"), Mapping):
                fn = item["function"]
                entry: dict[str, Any] = {
                    "type": "function",
                    "name": str(fn.get("name") or ""),
                    "description": str(fn.get("description") or ""),
                    "parameters": dict(fn.get("parameters") or {"type": "object", "properties": {}}),
                }
                if "strict" in fn:
                    entry["strict"] = fn["strict"]
                out.append(entry)
            else:
                out.append(dict(item))
        return out

    @staticmethod
    def _translate_tools_for_anthropic(tools: Sequence[Any]) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for item in tools:
            if not isinstance(item, Mapping):
                continue
            if "input_schema" in item:
                out.append(dict(item))
            elif item.get("type") == "function" and isinstance(item.get("function"), Mapping):
                fn = item["function"]
                out.append(
                    {
                        "name": str(fn.get("name") or ""),
                        "description": str(fn.get("description") or ""),
                        "input_schema": dict(
                            fn.get("parameters") or {"type": "object", "properties": {}}
                        ),
                    }
                )
            elif "name" in item:
                out.append(
                    {
                        "name": str(item.get("name") or ""),
                        "description": str(item.get("description") or ""),
                        "input_schema": dict(
                            item.get("parameters") or {"type": "object", "properties": {}}
                        ),
                    }
                )
        return out

    @staticmethod
    def _translate_tools_for_gemini_native(tools: Sequence[Any]) -> list[dict[str, Any]]:
        if any(isinstance(t, Mapping) and "functionDeclarations" in t for t in tools):
            return [dict(t) for t in tools if isinstance(t, Mapping)]
        decls: list[dict[str, Any]] = []
        for item in tools:
            if not isinstance(item, Mapping):
                continue
            fn = item["function"] if (item.get("type") == "function" and isinstance(item.get("function"), Mapping)) else item
            name = str(fn.get("name") or "").strip()
            if not name:
                continue
            decl: dict[str, Any] = {
                "name": name,
                "description": str(fn.get("description") or ""),
            }
            if fn.get("parameters") is not None:
                decl["parameters"] = dict(fn["parameters"])
            decls.append(decl)
        return [{"functionDeclarations": decls}] if decls else []

    def _prepare_frontier_request(self, request: InferenceRequest) -> _PreparedFrontierRequest:
        requested_model = (
            request.model.served_model_name
            or request.model.lora_module_name
            or request.model.model_id
        )
        for cand_alias in (requested_model, request.model.model_id):
            norm_alias = cand_alias.strip().lower()
            if norm_alias in STALE_FLOATING_MODEL_ALIASES and not self.allow_floating_alias:
                raise ValueError(
                    f"Refusing stale floating model alias {cand_alias!r}: it silently resolves to "
                    "an older generation (GPT-5.6 Cyber) instead of gpt-6-cyber. Pin an explicit "
                    "model ID (e.g. 'gpt-6-cyber') or pass allow_floating_alias=True."
                )

        # Merge HTTP-only extra_body (NEVER model.extra_engine_args!).
        extra_body: dict[str, Any] = dict(self.default_extra_body)
        if request.plugin_params:
            extra_body.update(request.plugin_params)
        extra_body.pop("chat_template_kwargs", None)

        provider = self._infer_provider(requested_model)
        api_mode = self._infer_api_mode(provider, requested_model, extra_body)
        base_url = self._resolve_effective_base_url(provider, api_mode)
        full_url, endpoint = self._build_full_url(base_url, provider, api_mode, requested_model)
        headers = self._build_provider_headers(provider, api_mode)

        thinking_budget = (
            request.thinking_budget_tokens
            if request.thinking_budget_tokens is not None
            else request.model.thinking_budget_tokens
        )
        lower_model = _strip_models_prefix(requested_model)
        is_openai_reasoning = bool(_OPENAI_REASONING_RE.match(lower_model))

        messages = list(request.messages)
        if not messages and request.prompt:
            messages = [{"role": "user", "content": request.prompt}]

        if provider == "openai" and api_mode == "responses":
            sys_parts: list[str] = []
            input_msgs: list[dict[str, str]] = []
            for m in messages:
                role = str(m.get("role", "user")).lower()
                content = str(m.get("content", ""))
                if role in {"system", "developer"}:
                    if content:
                        sys_parts.append(content)
                else:
                    mapped = "user" if role in {"tool", "tool_response"} else role
                    input_msgs.append({"role": mapped, "content": content})

            payload: dict[str, Any] = {
                "model": requested_model,
                "max_output_tokens": request.max_tokens,
            }
            if sys_parts:
                payload["instructions"] = "\n\n".join(sys_parts)
            if request.messages:
                payload["input"] = input_msgs
            else:
                payload["input"] = request.prompt or ""

            if not is_openai_reasoning or self.allow_sampling_params_on_reasoning:
                payload["temperature"] = request.temperature
                payload["top_p"] = request.top_p

            effort = extra_body.pop("reasoning_effort", None)
            if "reasoning" not in extra_body:
                if effort:
                    payload["reasoning"] = {"effort": str(effort)}
                elif request.model.thinking_mode in {"low", "medium", "high"}:
                    payload["reasoning"] = {"effort": request.model.thinking_mode}

            if "tools" in extra_body and isinstance(extra_body["tools"], Sequence):
                extra_body["tools"] = self._translate_tools_for_responses(extra_body["tools"])

            payload.update(extra_body)
            payload.pop("max_tokens", None)
            payload.pop("n", None)
            if is_openai_reasoning and not self.allow_sampling_params_on_reasoning:
                payload.pop("temperature", None)
                payload.pop("top_p", None)

        elif provider == "openai" and api_mode == "chat_completions":
            payload = {
                "model": requested_model,
                "messages": messages,
            }
            if is_openai_reasoning:
                payload["max_completion_tokens"] = request.max_tokens
                if self.allow_sampling_params_on_reasoning:
                    payload["temperature"] = request.temperature
                    payload["top_p"] = request.top_p
            else:
                payload["max_tokens"] = request.max_tokens
                payload["temperature"] = request.temperature
                payload["top_p"] = request.top_p
                payload["n"] = request.n

            if request.seed is not None:
                payload["seed"] = request.seed
            if request.stop:
                payload["stop"] = list(request.stop)

            if isinstance(extra_body.get("reasoning"), Mapping):
                r_obj = extra_body.pop("reasoning")
                if "effort" in r_obj and "reasoning_effort" not in extra_body:
                    extra_body["reasoning_effort"] = str(r_obj["effort"])
            elif (
                "reasoning_effort" not in extra_body
                and request.model.thinking_mode in {"low", "medium", "high"}
            ):
                extra_body["reasoning_effort"] = request.model.thinking_mode

            payload.update(extra_body)
            if is_openai_reasoning:
                payload.pop("max_tokens", None)
                if not self.allow_sampling_params_on_reasoning:
                    payload.pop("temperature", None)
                    payload.pop("top_p", None)

        elif provider == "anthropic":
            sys_parts = []
            norm_turns: list[dict[str, str]] = []
            for m in messages:
                role = str(m.get("role", "user")).lower()
                content = str(m.get("content", ""))
                if role == "system":
                    if content:
                        sys_parts.append(content)
                    continue
                mapped = "assistant" if role == "assistant" else "user"
                if norm_turns and norm_turns[-1]["role"] == mapped:
                    norm_turns[-1]["content"] = f"{norm_turns[-1]['content']}\n\n{content}"
                else:
                    norm_turns.append({"role": mapped, "content": content})
            if not norm_turns:
                norm_turns = [{"role": "user", "content": request.prompt or "Begin."}]
            elif norm_turns[0]["role"] == "assistant":
                norm_turns.insert(0, {"role": "user", "content": "Begin."})

            payload = {
                "model": requested_model,
                "max_tokens": request.max_tokens,
                "messages": norm_turns,
            }
            if sys_parts:
                payload["system"] = "\n\n".join(sys_parts)
            if request.stop:
                payload["stop_sequences"] = list(request.stop)

            extra_body.pop("reasoning_effort", None)
            if "tools" in extra_body and isinstance(extra_body["tools"], Sequence):
                extra_body["tools"] = self._translate_tools_for_anthropic(extra_body["tools"])

            if (
                "thinking" not in extra_body
                and request.model.supports_thinking
                and request.model.thinking_mode != "none"
                and thinking_budget is not None
                and int(thinking_budget) > 0
            ):
                payload["thinking"] = {
                    "type": "enabled",
                    "budget_tokens": int(thinking_budget),
                }

            payload.update(extra_body)
            thinking_cfg = payload.get("thinking")
            thinking_enabled = isinstance(thinking_cfg, Mapping) and str(
                thinking_cfg.get("type", "")
            ).lower() in {"enabled", "adaptive"}
            if thinking_enabled:
                payload.pop("temperature", None)
                payload.pop("top_p", None)
            else:
                payload.setdefault("temperature", request.temperature)
                payload.setdefault("top_p", request.top_p)

        elif provider == "gemini" and api_mode == "gemini_openai":
            payload = {
                "model": requested_model,
                "messages": messages,
                "temperature": request.temperature,
                "top_p": request.top_p,
                "max_tokens": request.max_tokens,
                "n": request.n,
            }
            if request.seed is not None:
                payload["seed"] = request.seed
            if request.stop:
                payload["stop"] = list(request.stop)
            if (
                "reasoning_effort" not in extra_body
                and request.model.thinking_mode in {"low", "medium", "high"}
            ):
                extra_body["reasoning_effort"] = request.model.thinking_mode
            payload.update(extra_body)

        else:
            # gemini_native
            sys_parts = []
            contents: list[dict[str, Any]] = []
            for m in messages:
                role = str(m.get("role", "user")).lower()
                content = str(m.get("content", ""))
                if role == "system":
                    if content:
                        sys_parts.append(content)
                else:
                    g_role = "model" if role == "assistant" else "user"
                    contents.append({"role": g_role, "parts": [{"text": content}]})

            gen_cfg: dict[str, Any] = {
                "maxOutputTokens": request.max_tokens,
                "temperature": request.temperature,
                "topP": request.top_p,
            }
            if request.stop:
                gen_cfg["stopSequences"] = list(request.stop)
            if "thinkingConfig" in extra_body:
                gen_cfg["thinkingConfig"] = extra_body.pop("thinkingConfig")
            elif thinking_budget is not None and int(thinking_budget) > 0:
                gen_cfg["thinkingConfig"] = {"thinkingBudget": int(thinking_budget)}

            payload = {"contents": contents, "generationConfig": gen_cfg}
            if sys_parts:
                payload["systemInstruction"] = {"parts": [{"text": "\n\n".join(sys_parts)}]}
            if "tools" in extra_body and isinstance(extra_body["tools"], Sequence):
                translated = self._translate_tools_for_gemini_native(extra_body.pop("tools"))
                if translated:
                    payload["tools"] = translated
            payload.update(extra_body)

        return _PreparedFrontierRequest(
            provider=provider,
            api_mode=api_mode,
            requested_model=requested_model,
            base_url=base_url,
            url=full_url,
            endpoint=endpoint,
            headers=headers,
            payload=payload,
        )

    def _finalize_frontier_response(
        self,
        request: InferenceRequest,
        prepared: _PreparedFrontierRequest,
        data: dict[str, Any],
        elapsed_ms: float,
    ) -> InferenceResponse:
        if data.get("error"):
            raise CloudBackendError(
                f"Frontier API ({prepared.provider}/{prepared.api_mode}) returned error: {data['error']}"
            )

        completions: list[str] = []
        reasoning_traces: list[str | None] = []
        finish_reasons: list[str] = []
        raw_tool_calls: list[Any] = []
        logprobs_list: list[Any] = []
        provider_refusal = False
        prompt_tokens = 0
        completion_tokens = 0
        billable_output_tokens: int | None = None
        usage_details: dict[str, Any] = {}
        returned_model = prepared.requested_model

        if prepared.provider == "openai" and prepared.api_mode == "responses":
            returned_model = str(data.get("model") or prepared.requested_model)
            text_parts: list[str] = []
            reason_parts: list[str] = []
            for item in data.get("output") or []:
                if not isinstance(item, Mapping):
                    continue
                item_type = str(item.get("type") or "")
                if item_type == "reasoning":
                    for blk in item.get("summary") or item.get("content") or []:
                        if isinstance(blk, Mapping) and blk.get("text"):
                            reason_parts.append(str(blk["text"]))
                elif item_type == "message":
                    for part in item.get("content") or []:
                        if not isinstance(part, Mapping):
                            continue
                        ptype = str(part.get("type") or "")
                        if ptype in {"output_text", "text"}:
                            text_parts.append(str(part.get("text") or ""))
                        elif ptype == "refusal":
                            provider_refusal = True
                            ref_txt = str(part.get("refusal") or part.get("text") or "")
                            if ref_txt:
                                text_parts.append(ref_txt)
                elif item_type == "function_call":
                    fc_entry = {
                        "id": item.get("call_id") or item.get("id"),
                        "name": str(item.get("name") or ""),
                        "arguments": item.get("arguments", "{}"),
                    }
                    raw_tool_calls.append(fc_entry)

            combined_text = "\n".join(p for p in text_parts if p).strip()
            if not combined_text and not raw_tool_calls and data.get("output_text"):
                combined_text = str(data["output_text"]).strip()
            if raw_tool_calls:
                xml_calls = _serialize_tool_calls_xml(raw_tool_calls)
                combined_text = f"{combined_text}\n{xml_calls}".strip() if combined_text else xml_calls

            status = str(data.get("status") or "completed").lower()
            inc_reason = str((data.get("incomplete_details") or {}).get("reason") or "").lower()
            if provider_refusal:
                fr = "refusal"
            elif raw_tool_calls:
                fr = "tool_calls"
            elif status == "incomplete":
                if inc_reason == "max_output_tokens":
                    fr = "length"
                elif inc_reason == "content_filter":
                    fr = "content_filter"
                    provider_refusal = True
                else:
                    fr = inc_reason or "length"
            else:
                fr = "stop"

            completions.append(combined_text)
            reasoning_traces.append("\n".join(reason_parts).strip() or None)
            finish_reasons.append(fr)

            usage = data.get("usage") or {}
            prompt_tokens = int(usage.get("input_tokens") or 0)
            completion_tokens = int(usage.get("output_tokens") or 0)
            in_det = usage.get("input_tokens_details") or {}
            out_det = usage.get("output_tokens_details") or {}
            usage_details = {
                "reasoning_tokens": int(out_det.get("reasoning_tokens") or 0),
                "cached_tokens": int(in_det.get("cached_tokens") or 0),
                "total_tokens": int(usage.get("total_tokens") or (prompt_tokens + completion_tokens)),
            }

        elif prepared.provider == "anthropic":
            returned_model = str(data.get("model") or prepared.requested_model)
            text_parts = []
            reason_parts = []
            for blk in data.get("content") or []:
                if not isinstance(blk, Mapping):
                    continue
                btype = str(blk.get("type") or "")
                if btype == "thinking":
                    t_txt = str(blk.get("thinking") or blk.get("text") or "")
                    if t_txt:
                        reason_parts.append(t_txt)
                elif btype == "text":
                    text_parts.append(str(blk.get("text") or ""))
                elif btype == "tool_use":
                    raw_tool_calls.append(
                        {
                            "id": blk.get("id"),
                            "name": str(blk.get("name") or ""),
                            "input": blk.get("input", {}),
                        }
                    )
            combined_text = "\n".join(p for p in text_parts if p).strip()
            if raw_tool_calls:
                xml_calls = _serialize_tool_calls_xml(raw_tool_calls)
                combined_text = f"{combined_text}\n{xml_calls}".strip() if combined_text else xml_calls

            stop_reason = str(data.get("stop_reason") or "end_turn").lower()
            stop_map = {
                "end_turn": "stop",
                "stop_sequence": "stop",
                "max_tokens": "length",
                "tool_use": "tool_calls",
                "refusal": "refusal",
            }
            fr = stop_map.get(stop_reason, stop_reason)
            if stop_reason == "refusal":
                provider_refusal = True

            completions.append(combined_text)
            reasoning_traces.append("\n".join(reason_parts).strip() or None)
            finish_reasons.append(fr)

            usage = data.get("usage") or {}
            prompt_tokens = int(usage.get("input_tokens") or 0)
            completion_tokens = int(usage.get("output_tokens") or 0)
            usage_details = {
                "cache_creation_input_tokens": int(usage.get("cache_creation_input_tokens") or 0),
                "cache_read_input_tokens": int(usage.get("cache_read_input_tokens") or 0),
            }

        elif prepared.provider == "gemini" and prepared.api_mode == "gemini_native":
            returned_model = str(data.get("modelVersion") or prepared.requested_model)
            pf = data.get("promptFeedback") or {}
            if pf.get("blockReason"):
                provider_refusal = True

            candidates = list(data.get("candidates") or [])
            if not candidates:
                completions.append("")
                reasoning_traces.append(None)
                block_r = str(pf.get("blockReason") or "safety").lower()
                finish_reasons.append(block_r if provider_refusal else "stop")
            else:
                for cand in candidates:
                    raw_fr = str(cand.get("finishReason") or "STOP").upper()
                    if raw_fr in {"SAFETY", "PROHIBITED_CONTENT", "RECITATION", "BLOCKLIST", "SPII"}:
                        provider_refusal = True
                    content = cand.get("content") or {}
                    c_text_parts: list[str] = []
                    c_reason_parts: list[str] = []
                    c_tcs: list[dict[str, Any]] = []
                    for part in content.get("parts") or []:
                        if not isinstance(part, Mapping):
                            continue
                        if part.get("thought") is True and "text" in part:
                            c_reason_parts.append(str(part["text"]))
                        elif "text" in part:
                            c_text_parts.append(str(part["text"]))
                        elif isinstance(part.get("functionCall"), Mapping):
                            fc = part["functionCall"]
                            c_tcs.append(
                                {
                                    "name": str(fc.get("name") or ""),
                                    "arguments": fc.get("args", {}),
                                }
                            )
                    raw_tool_calls.extend(c_tcs)
                    c_body = "\n".join(p for p in c_text_parts if p).strip()
                    if c_tcs:
                        xml_calls = _serialize_tool_calls_xml(c_tcs)
                        c_body = f"{c_body}\n{xml_calls}".strip() if c_body else xml_calls
                    completions.append(c_body)
                    reasoning_traces.append("\n".join(c_reason_parts).strip() or None)
                    if raw_fr == "STOP":
                        finish_reasons.append("tool_calls" if c_tcs else "stop")
                    elif raw_fr == "MAX_TOKENS":
                        finish_reasons.append("length")
                    else:
                        finish_reasons.append(raw_fr.lower())

            usage_meta = data.get("usageMetadata") or {}
            prompt_tokens = int(usage_meta.get("promptTokenCount") or 0)
            completion_tokens = int(usage_meta.get("candidatesTokenCount") or 0)
            thoughts_tokens = int(usage_meta.get("thoughtsTokenCount") or 0)
            billable_output_tokens = completion_tokens + thoughts_tokens
            usage_details = {
                "thoughts_tokens": thoughts_tokens,
                "cached_content_tokens": int(usage_meta.get("cachedContentTokenCount") or 0),
                "total_tokens": int(
                    usage_meta.get("totalTokenCount")
                    or (prompt_tokens + completion_tokens + thoughts_tokens)
                ),
            }

        else:
            # OpenAI chat_completions OR Gemini gemini_openai
            returned_model = str(data.get("model") or prepared.requested_model)
            for choice in data.get("choices") or []:
                fr = str(choice.get("finish_reason") or "stop")
                finish_reasons.append(fr)
                if fr.lower() in _REFUSAL_FINISH_REASONS:
                    provider_refusal = True
                logprobs_list.append(choice.get("logprobs"))
                msg = choice.get("message") if isinstance(choice.get("message"), Mapping) else {}
                if msg.get("refusal"):
                    provider_refusal = True
                raw_content = str(msg.get("content") or msg.get("refusal") or "")
                native_reasoning = msg.get("reasoning_content") or msg.get("reasoning")
                parsed_trace, cleaned = split_reasoning_and_content(raw_content)
                tcs = msg.get("tool_calls")
                if isinstance(tcs, list) and tcs:
                    raw_tool_calls.extend(tcs)
                    xml_calls = _serialize_tool_calls_xml(tcs)
                    if xml_calls and "<tool_call>" not in cleaned:
                        cleaned = f"{cleaned}\n{xml_calls}".strip() if cleaned else xml_calls
                completions.append(cleaned)
                reasoning_traces.append(
                    str(native_reasoning).strip() if native_reasoning else parsed_trace
                )
            usage = data.get("usage") or {}
            prompt_tokens = int(usage.get("prompt_tokens") or 0)
            completion_tokens = int(usage.get("completion_tokens") or 0)
            p_det = usage.get("prompt_tokens_details") or {}
            c_det = usage.get("completion_tokens_details") or {}
            usage_details = {
                "reasoning_tokens": int(c_det.get("reasoning_tokens") or 0),
                "cached_tokens": int(p_det.get("cached_tokens") or 0),
                "total_tokens": int(usage.get("total_tokens") or (prompt_tokens + completion_tokens)),
            }

        fallback_detected = is_model_fallback(prepared.requested_model, returned_model)
        if fallback_detected:
            logger.warning(
                "Silent server-side model fallback detected on %s: requested=%r returned=%r",
                prepared.provider,
                prepared.requested_model,
                returned_model,
            )

        primary_text = completions[0] if completions else ""
        primary_fr = finish_reasons[0] if finish_reasons else None
        refusal_detected, refusal_reason = detect_refusal(
            primary_text,
            primary_fr,
            provider_refusal=provider_refusal,
        )

        out_tokens_for_cost = (
            billable_output_tokens if billable_output_tokens is not None else completion_tokens
        )
        cost_model = returned_model if not fallback_detected else prepared.requested_model
        estimated_cost_usd = estimate_frontier_cost_usd(
            cost_model,
            prompt_tokens,
            out_tokens_for_cost,
            pricing_override=self.pricing_override,
        )

        with self._usage_lock:
            self._total_requests += 1
            self._total_prompt_tokens += prompt_tokens
            self._total_completion_tokens += completion_tokens
            if estimated_cost_usd is not None:
                self._total_estimated_cost_usd += estimated_cost_usd
            if refusal_detected:
                self._refusal_count += 1
            if fallback_detected:
                self._fallback_count += 1
            self._models_seen.add(returned_model or prepared.requested_model)

        tps = (completion_tokens / (elapsed_ms / 1000.0)) if elapsed_ms > 0 else 0.0
        metadata: dict[str, Any] = {
            "endpoint": prepared.url,
            "base_url": prepared.base_url,
            "provider": prepared.provider,
            "api_mode": prepared.api_mode,
            "requested_model": prepared.requested_model,
            "returned_model": returned_model,
            "model_fallback_detected": fallback_detected,
            "refusal_detected": refusal_detected,
            "refusal_reason": refusal_reason,
            "estimated_cost_usd": estimated_cost_usd,
            "usage_details": usage_details,
            "provenance_tier": "direct_proprietary_api",
        }
        if raw_tool_calls:
            metadata["tool_calls"] = raw_tool_calls
        if any(lp is not None for lp in logprobs_list):
            metadata["logprobs"] = logprobs_list

        return InferenceResponse(
            request_id=request.request_id,
            task_id=request.task_id,
            model_id=returned_model,
            completions=completions,
            reasoning_traces=reasoning_traces,
            finish_reasons=finish_reasons,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            latency_ms=round(elapsed_ms, 2),
            tokens_per_sec=round(tps, 2),
            peak_vram_gb=None,
            backend=self.backend_kind,
            gpu_tier=self.gpu_tier,
            estimated_cu_used=0.0,
            error=None,
            metadata=metadata,
        )

    def generate(self, request: InferenceRequest) -> InferenceResponse:
        prepared = self._prepare_frontier_request(request)
        t0 = time.perf_counter()
        data = self._post_with_retries(
            prepared.endpoint,
            prepared.payload,
            headers=prepared.headers,
            full_url=prepared.url,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return self._finalize_frontier_response(request, prepared, data, elapsed_ms)

    async def agenerate(self, request: InferenceRequest) -> InferenceResponse:
        prepared = self._prepare_frontier_request(request)
        t0 = time.perf_counter()
        data = await self._apost_with_retries(
            prepared.endpoint,
            prepared.payload,
            headers=prepared.headers,
            full_url=prepared.url,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return self._finalize_frontier_response(request, prepared, data, elapsed_ms)

    def get_usage_summary(self) -> dict[str, Any]:
        """Return thread-safe cumulative token, cost, refusal, and fallback telemetry."""
        with self._usage_lock:
            return {
                "total_requests": self._total_requests,
                "total_prompt_tokens": self._total_prompt_tokens,
                "total_completion_tokens": self._total_completion_tokens,
                "total_estimated_cost_usd": round(self._total_estimated_cost_usd, 8),
                "refusal_count": self._refusal_count,
                "fallback_count": self._fallback_count,
                "models_seen": sorted(self._models_seen),
            }

    def reset_usage_summary(self) -> None:
        """Reset cumulative frontier usage telemetry counters."""
        with self._usage_lock:
            self._total_requests = 0
            self._total_prompt_tokens = 0
            self._total_completion_tokens = 0
            self._total_estimated_cost_usd = 0.0
            self._refusal_count = 0
            self._fallback_count = 0
            self._models_seen.clear()

    def health_check(self) -> dict[str, Any]:
        if self.provider != "auto":
            has_key = bool(self._resolve_api_key(self.provider))
        else:
            has_key = any(bool(self._resolve_api_key(p)) for p in ("openai", "anthropic", "gemini"))
        return {
            "status": "ok" if has_key else "degraded",
            "backend": self.backend_kind,
            "provider": self.provider,
            "api_mode": self.api_mode,
            "base_url": self.base_url,
            "has_api_key": has_key,
        }
