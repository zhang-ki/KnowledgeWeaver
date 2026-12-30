"""Loopback-only local Qwen3-Reranker-0.6B GGUF client (llama-server --reranking)."""

from __future__ import annotations

import asyncio
import math
from collections.abc import Awaitable, Callable, Mapping
from datetime import UTC, datetime
from decimal import Decimal
from typing import Any, Protocol

from pydantic import Field, SecretStr, field_validator

from knowledge_weaver.core.budget import BudgetLedger, BudgetReservation
from knowledge_weaver.core.errors import DeadlineExceeded, ProviderUnavailable
from knowledge_weaver.models import ModelTokenUsage, QueryContext, RetrievalHit

from ._common import auth_headers, estimate_tokens, parse_token_usage
from ._retry import post_with_retries
from .http import HttpxJsonTransport, JsonTransport
from .profiles import _endpoint_with_path, _Profile, _required, _validate_endpoint


class LocalChunkTextResolver(Protocol):
    async def resolve_texts(
        self, chunk_ids: list[str], context: QueryContext
    ) -> Mapping[str, str]: ...


class LocalLlamaRerankProfile(_Profile):
    """Loopback-only llama-server /v1/rerank profile (zero cloud cost, no remote approval)."""

    profile_id: str = "qwen3-local-reranker-v1"
    endpoint_url: str
    model: str = "kw-local-reranker"
    local_api_key: SecretStr | None = None
    max_candidates: int = Field(default=24, ge=2, le=40)
    max_doc_chars: int = Field(default=1200, ge=128, le=4000)
    max_attempts: int = Field(default=1, ge=1, le=3)
    retry_backoff_seconds: float = Field(default=0.0, ge=0.0, le=5.0)
    timeout_seconds: float = Field(default=12.0, gt=0.0, le=60.0)
    graceful_fallback: bool = True
    count_as_llm_call: bool = False

    @field_validator("endpoint_url")
    @classmethod
    def endpoint_is_loopback(cls, value: str) -> str:
        return _validate_endpoint(value, loopback_only=True)

    @field_validator("model")
    @classmethod
    def model_is_present(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("model must be configured")
        return value.strip()

    @classmethod
    def from_environment(
        cls, values: Mapping[str, str] | None = None
    ) -> LocalLlamaRerankProfile | None:
        import os

        env = os.environ if values is None else values
        enabled = env.get("KW_RERANK_ENABLED", "true").strip().lower()
        if enabled in {"0", "false", "no", "off"}:
            return None
        base = env.get("KW_RERANK_BASE_URL", "").strip()
        if not base:
            return None
        model = env.get("KW_RERANK_MODEL", "kw-local-reranker").strip() or "kw-local-reranker"
        _required({"KW_RERANK_BASE_URL": base, "KW_RERANK_MODEL": model}, "KW_RERANK_BASE_URL")
        key = env.get("KW_LOCAL_RERANK_API_KEY", "").strip()
        try:
            max_cand = int(env.get("KW_RERANK_MAX_CANDIDATES", "24").strip())
        except ValueError:
            max_cand = 24
        try:
            max_chars = int(env.get("KW_RERANK_MAX_DOC_CHARS", "1200").strip())
        except ValueError:
            max_chars = 1200
        return cls(
            endpoint_url=_endpoint_with_path(base, "rerank"),
            model=model,
            local_api_key=SecretStr(key) if key else None,
            max_candidates=max(2, min(40, max_cand)),
            max_doc_chars=max(128, min(4000, max_chars)),
        )


class LocalLlamaReranker:
    """Rerank top RRF/dense/bm25 candidates via local Qwen3-Reranker-0.6B with safe fallback."""

    def __init__(
        self,
        profile: LocalLlamaRerankProfile,
        budget: BudgetLedger,
        text_resolver: LocalChunkTextResolver,
        *,
        transport: JsonTransport | None = None,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        self.profile = profile
        self.budget = budget
        self.text_resolver = text_resolver
        self.transport = transport or HttpxJsonTransport()
        self.sleep = sleep

    async def rerank(
        self, query: str, hits: list[RetrievalHit], context: QueryContext, limit: int
    ) -> list[RetrievalHit]:
        cleaned_query = query.strip()
        if not cleaned_query or limit < 1:
            raise ValueError("query must be non-empty and limit positive")
        if not hits:
            return []
        if len(hits) == 1:
            return [hits[0].model_copy(update={"rank": 1})]

        pool_size = min(len(hits), max(limit, self.profile.max_candidates), 40)
        head = hits[:pool_size]
        tail = hits[pool_size:]

        try:
            chunk_ids = [hit.chunk_id for hit in head]
            texts = await self.text_resolver.resolve_texts(chunk_ids, context)
            if any(cid not in texts for cid in chunk_ids):
                if self.profile.graceful_fallback:
                    return [
                        hit.model_copy(update={"rank": idx})
                        for idx, hit in enumerate(hits[:limit], start=1)
                    ]
                raise ProviderUnavailable(
                    "local rerank input referenced a missing chunk",
                    category="missing_reference",
                    retryable=False,
                )
            # Reserve long passages for leading candidates. Bound GPU prefill
            # for the tail while respecting a smaller operator-configured cap.
            documents = [
                texts[cid][: min(self.profile.max_doc_chars, 960 if i < 4 else 520)]
                for i, cid in enumerate(chunk_ids)
            ]
            headers = (
                auth_headers(self.profile.local_api_key)
                if self.profile.local_api_key is not None
                else {"Content-Type": "application/json"}
            )
            payload = {
                "model": self.profile.model,
                "query": cleaned_query,
                "documents": documents,
                "top_n": len(head),
            }
            input_estimate = estimate_tokens(cleaned_query) + sum(
                estimate_tokens(doc) for doc in documents
            )
            effective_deadline = min(
                context.deadline_utc.astimezone(UTC),
                self.budget.budget.deadline_utc.astimezone(UTC),
            )
            remaining = (effective_deadline - datetime.now(UTC)).total_seconds()
            if remaining <= 0:
                raise DeadlineExceeded()
            eff_timeout = min(self.profile.timeout_seconds, max(0.2, remaining))

            reservation: BudgetReservation | None = None
            body: dict[str, Any]
            if self.profile.count_as_llm_call:
                async def reserve() -> BudgetReservation:
                    return await self.budget.reserve_model_call(
                        input_tokens_estimate=input_estimate,
                        estimated_currency=Decimal(0),
                    )

                body, reservation = await post_with_retries(
                    self.transport,
                    self.profile.endpoint_url,
                    payload,
                    headers,
                    timeout_seconds=eff_timeout,
                    max_attempts=self.profile.max_attempts,
                    backoff_seconds=self.profile.retry_backoff_seconds,
                    reserve=reserve,
                    local_only=True,
                    sleep=self.sleep,
                )
            else:
                body = await self.transport.post_json(
                    self.profile.endpoint_url,
                    payload,
                    headers,
                    timeout_seconds=eff_timeout,
                    local_only=True,
                )
            try:
                raw_results = body.get("results")
                if not isinstance(raw_results, list) or not raw_results:
                    raise ProviderUnavailable(
                        "local rerank response results were invalid",
                        category="response_invalid",
                        retryable=False,
                    )
                parsed: list[tuple[int, float]] = []
                seen: set[int] = set()
                for item in raw_results:
                    if not isinstance(item, dict):
                        continue
                    idx = item.get("index")
                    score = item.get("relevance_score")
                    if score is None:
                        score = item.get("score")
                    if (
                        isinstance(idx, int)
                        and not isinstance(idx, bool)
                        and 0 <= idx < len(head)
                        and idx not in seen
                        and isinstance(score, (int, float))
                        and not isinstance(score, bool)
                        and math.isfinite(float(score))
                    ):
                        seen.add(idx)
                        parsed.append((idx, float(score)))
                if not parsed:
                    raise ProviderUnavailable(
                        "local rerank response had no valid items",
                        category="response_invalid",
                        retryable=False,
                    )
                for missing_idx in range(len(head)):
                    if missing_idx not in seen:
                        parsed.append((missing_idx, -1.0))
                parsed.sort(key=lambda row: (-row[1], row[0]))
                usage = (
                    parse_token_usage(body.get("usage"))
                    if body.get("usage") is not None
                    else ModelTokenUsage()
                )
            except BaseException:
                if reservation is not None and not reservation.settled:
                    await reservation.finish(None)
                raise
            if reservation is not None and not reservation.settled:
                await reservation.finish(usage)

            reranked_head = [
                head[idx].model_copy(update={"rerank_score": score}) for idx, score in parsed
            ]
            combined = [*reranked_head, *tail][:limit]
            if limit >= 8 and len(head) > limit and all(h.channel == "hybrid" for h in head):
                # Preserve a small consensus core, without changing the first
                # half of the reranker's output or inventing model scores.
                core = {h.chunk_id for h in head[: limit // 2]}
                for h in reranked_head[limit:]:
                    if h.chunk_id in core:
                        for pos in range(limit - 1, limit // 2 - 1, -1):
                            if combined[pos].chunk_id not in core:
                                combined[pos] = h
                                break
            return [
                hit.model_copy(update={"rank": rank})
                for rank, hit in enumerate(combined, start=1)
            ]
        except Exception:
            if not self.profile.graceful_fallback:
                raise
            return [
                hit.model_copy(update={"rank": idx})
                for idx, hit in enumerate(hits[:limit], start=1)
            ]
