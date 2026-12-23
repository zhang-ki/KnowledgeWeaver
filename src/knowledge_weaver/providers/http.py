from __future__ import annotations

import asyncio
import importlib.util
from typing import Any, Protocol

import httpx

from knowledge_weaver.core.errors import ProviderUnavailable

_H2_AVAILABLE = importlib.util.find_spec("h2") is not None
_DEFAULT_POOL_LIMITS = httpx.Limits(
    max_connections=32,
    max_keepalive_connections=16,
    keepalive_expiry=60.0,
)

_TOOL_REJECTION_CUES = (
    "tool",
    "function",
    "not support",
    "unsupported",
    "unrecognized",
    "unknown field",
    "extra_forbidden",
    "not implemented",
)


_CONTEXT_LENGTH_CUES = (
    "exceeds the available context size",
    "context_length_exceeded",
    "maximum context length",
    "context window",
    "too many tokens",
)


def _is_context_length_exceeded(status: int, raw_text: str) -> bool:
    if status != 400:
        return False
    snippet = raw_text[:600].casefold()
    return any(cue in snippet for cue in _CONTEXT_LENGTH_CUES)


def _is_tool_calling_rejection(status: int, raw_text: str) -> bool:
    if status not in {400, 404, 422, 501}:
        return False
    if status == 501:
        return True
    snippet = raw_text[:600].casefold()
    return any(cue in snippet for cue in _TOOL_REJECTION_CUES)


class JsonTransport(Protocol):
    async def post_json(
        self,
        endpoint_url: str,
        payload: dict[str, Any],
        headers: dict[str, str],
        *,
        timeout_seconds: float,
        local_only: bool = False,
    ) -> dict[str, Any]: ...


class HttpxJsonTransport:
    def __init__(
        self,
        client: httpx.AsyncClient | None = None,
        *,
        persistent: bool = False,
        limits: httpx.Limits | None = None,
    ) -> None:
        self._client = client
        self._persistent = persistent and client is None
        self._limits = limits or _DEFAULT_POOL_LIMITS
        self._owned_client: httpx.AsyncClient | None = None
        self._owned_loop: asyncio.AbstractEventLoop | None = None

    def _acquire_persistent_client(self) -> httpx.AsyncClient:
        loop = asyncio.get_running_loop()
        if (
            self._owned_client is not None
            and not self._owned_client.is_closed
            and self._owned_loop is loop
        ):
            return self._owned_client
        self._owned_client = httpx.AsyncClient(
            trust_env=False,
            follow_redirects=False,
            limits=self._limits,
            http2=_H2_AVAILABLE,
        )
        self._owned_loop = loop
        return self._owned_client

    async def aclose(self) -> None:
        client = self._owned_client
        self._owned_client = None
        self._owned_loop = None
        if client is not None and not client.is_closed:
            await client.aclose()

    async def post_json(
        self,
        endpoint_url: str,
        payload: dict[str, Any],
        headers: dict[str, str],
        *,
        timeout_seconds: float,
        local_only: bool = False,
    ) -> dict[str, Any]:
        del local_only
        ephemeral_client = self._client is None and not self._persistent
        if self._client is not None:
            client = self._client
        elif self._persistent:
            client = self._acquire_persistent_client()
        else:
            client = httpx.AsyncClient(
                trust_env=False,
                follow_redirects=False,
                timeout=timeout_seconds,
            )
        try:
            response = await client.post(
                endpoint_url,
                json=payload,
                headers=headers,
                timeout=timeout_seconds,
                follow_redirects=False,
            )
        except asyncio.CancelledError:
            raise
        except httpx.TimeoutException:
            raise ProviderUnavailable(
                "provider request timed out",
                category="timeout",
                retryable=True,
            ) from None
        except (
            httpx.InvalidURL,
            httpx.UnsupportedProtocol,
            httpx.LocalProtocolError,
            TypeError,
            ValueError,
        ):
            raise ProviderUnavailable(
                "provider request was invalid",
                category="request_invalid",
                retryable=False,
            ) from None
        except (httpx.NetworkError, httpx.RemoteProtocolError):
            raise ProviderUnavailable(
                "provider connection failed",
                category="network_error",
                retryable=True,
            ) from None
        finally:
            if ephemeral_client:
                await client.aclose()

        status = response.status_code
        if status >= 400:
            raw_err = response.text or ""
            if _is_context_length_exceeded(status, raw_err):
                raise ProviderUnavailable(
                    "provider request exceeded model context window",
                    category="context_length_exceeded",
                    retryable=False,
                    http_status=status,
                )
            if "tools" in payload and _is_tool_calling_rejection(status, raw_err):
                model_name = str(payload.get("model") or "unknown")
                raise ProviderUnavailable(
                    f"Configured model '{model_name}' does not support native Chat Completions "
                    f"function calling (HTTP {status}).",
                    category="tool_calling_unsupported",
                    retryable=False,
                    http_status=status,
                )
            retryable = status in {408, 425, 429} or 500 <= status <= 599
            if status == 429:
                category = "rate_limited"
            elif status in {408, 425} or 500 <= status <= 599:
                category = "transient_http"
            elif status in {401, 403}:
                category = "authentication_failed"
            else:
                category = "request_rejected"
            raise ProviderUnavailable(
                "provider rejected the request",
                category=category,
                retryable=retryable,
                http_status=status,
            )
        try:
            body = response.json()
        except (ValueError, UnicodeDecodeError):
            raise ProviderUnavailable(
                "provider response was not valid JSON",
                category="response_invalid",
                retryable=False,
            ) from None
        if not isinstance(body, dict):
            raise ProviderUnavailable(
                "provider response must be a JSON object",
                category="response_invalid",
                retryable=False,
            )
        return body
