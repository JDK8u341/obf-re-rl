"""OpenAI-compatible HTTP inference backend (vLLM, SGLang, Ollama, hosted APIs).

Works with any server implementing ``/v1/chat/completions`` and/or
``/v1/completions``, including a vLLM instance bootstrapped on a persistent
Colab session via ``remote_worker/serve_vllm.py`` and forwarded over SSH.
"""

from __future__ import annotations

import asyncio
import os
import time
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import httpx

from obf_re_rl.cloud.base import (
    CloudBackendError,
    InferenceBackend,
    split_reasoning_and_content,
)
from obf_re_rl.protocol import GPUTier, InferenceRequest, InferenceResponse
from obf_re_rl.registry import INFERENCE_BACKEND_REGISTRY

_RETRYABLE_STATUS_CODES = frozenset({408, 409, 429, 500, 502, 503, 504})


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
        payload: dict[str, Any] = {
            "model": request.model.model_id,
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

    def _post_with_retries(self, endpoint: str, payload: dict[str, Any]) -> dict[str, Any]:
        url = self._endpoint_url(endpoint)
        last_error: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                resp = self._client.post(url, json=payload, headers=self._headers)
                if resp.status_code in _RETRYABLE_STATUS_CODES and attempt < self.max_retries:
                    time.sleep(self.retry_backoff_sec * (2**attempt))
                    continue
                if resp.status_code >= 400:
                    raise CloudBackendError(
                        f"OpenAI-compatible endpoint {url} returned HTTP {resp.status_code}: "
                        f"{resp.text[:400]}"
                    )
                return dict(resp.json())
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                last_error = exc
                if attempt < self.max_retries:
                    time.sleep(self.retry_backoff_sec * (2**attempt))
                    continue
                raise CloudBackendError(
                    f"OpenAI-compatible request to {url} failed after {attempt + 1} attempts: {exc}"
                ) from exc
        raise CloudBackendError(f"OpenAI-compatible request failed: {last_error}")

    async def _apost_with_retries(self, endpoint: str, payload: dict[str, Any]) -> dict[str, Any]:
        client = self._get_async_client()
        url = self._endpoint_url(endpoint, client_base_url=client.base_url)
        last_error: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                resp = await client.post(url, json=payload, headers=self._headers)
                if resp.status_code in _RETRYABLE_STATUS_CODES and attempt < self.max_retries:
                    await asyncio.sleep(self.retry_backoff_sec * (2**attempt))
                    continue
                if resp.status_code >= 400:
                    raise CloudBackendError(
                        f"OpenAI-compatible endpoint {url} returned HTTP {resp.status_code}: "
                        f"{resp.text[:400]}"
                    )
                return dict(resp.json())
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

        for choice in choices:
            finish_reasons.append(str(choice.get("finish_reason") or "stop"))
            if "message" in choice and isinstance(choice["message"], dict):
                msg = choice["message"]
                raw_content = str(msg.get("content") or "")
                native_reasoning = msg.get("reasoning_content") or msg.get("reasoning")
                parsed_trace, cleaned = split_reasoning_and_content(raw_content)
                trace = str(native_reasoning).strip() if native_reasoning else parsed_trace
                completions.append(cleaned)
                reasoning_traces.append(trace or None)
            else:
                raw_text = str(choice.get("text") or "")
                parsed_trace, cleaned = split_reasoning_and_content(raw_text)
                completions.append(cleaned)
                reasoning_traces.append(parsed_trace)

        usage = data.get("usage") or {}
        prompt_tokens = int(usage.get("prompt_tokens") or 0)
        completion_tokens = int(usage.get("completion_tokens") or 0)
        tps = (completion_tokens / (elapsed_ms / 1000.0)) if elapsed_ms > 0 else 0.0

        return InferenceResponse(
            request_id=request.request_id,
            task_id=request.task_id,
            model_id=str(data.get("model") or request.model.model_id),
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
            metadata={"endpoint": endpoint, "base_url": self.base_url},
        )

    def generate(self, request: InferenceRequest) -> InferenceResponse:
        endpoint, payload = self._build_payload(request)
        t0 = time.perf_counter()
        data = self._post_with_retries(endpoint, payload)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return self._parse_response(request, endpoint, data, elapsed_ms)

    async def agenerate(self, request: InferenceRequest) -> InferenceResponse:
        """Execute a native async HTTP inference request using ``httpx.AsyncClient``.

        Cancellation via ``asyncio.wait_for`` aborts the in-flight HTTP connection
        immediately so upstream servers (e.g. ``vllm serve``) cancel decode right away
        instead of running orphan zombie generations in a ``ThreadPoolExecutor``.
        """
        endpoint, payload = self._build_payload(request)
        t0 = time.perf_counter()
        data = await self._apost_with_retries(endpoint, payload)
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
