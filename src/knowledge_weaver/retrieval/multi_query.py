"""Multi-query expansion, RRF fusion, and 4-way channel fusion helpers (P0-3 / P2-6)."""

from __future__ import annotations

import asyncio
import re
from collections.abc import Mapping, Sequence

from knowledge_weaver.core.errors import ErrorCode, KnowledgeWeaverError
from knowledge_weaver.models import (
    Chunk,
    CountKind,
    Path,
    QueryContext,
    RetrievalHit,
    RetrievalQuery,
    RetrievalResult,
    Usage,
)
from knowledge_weaver.ports import KnowledgeStore, Retriever
from knowledge_weaver.retrieval.hybrid import channel_depth

_RRF_K = 60
_FATAL_CHANNEL_CODES = frozenset(
    {
        ErrorCode.INVALID_INPUT,
        ErrorCode.MISSING_REFERENCE,
        ErrorCode.NO_READY_GENERATION,
        ErrorCode.GENERATION_CONFLICT,
        ErrorCode.SCHEMA_INVALID,
    }
)

# Compact bilingual technical domain glossary bridging common Chinese queries to English specs/code.
_ZH_EN_TECH_GLOSSARY: tuple[tuple[str, str], ...] = (
    ("冷却水", "cooling water coolant"),
    ("冷却剂", "coolant cooling loop"),
    ("泄压阀", "pressure relief valve"),
    ("安全阀", "safety relief valve"),
    ("背压", "backpressure watermark"),
    ("水位", "watermark threshold"),
    ("熔断", "circuit breaker half-open"),
    ("幂等", "idempotency key tombstone"),
    ("令牌桶", "token bucket rate limit"),
    ("限流", "rate limit throttle quota"),
    ("心跳", "heartbeat timeout healthcheck"),
    ("超时", "timeout deadline ttl"),
    ("重试", "retry backoff"),
    ("死信", "dead letter dlq"),
    ("梯度缩放", "gradient scaling scale_gradient"),
    ("快速卷积", "fast convolution winograd"),
    ("反向传播", "backward backprop gradient"),
    ("前向传播", "forward pass"),
    ("连接池", "connection pool max_overflow"),
    ("检查点", "checkpoint wal fsync"),
    ("审计口令", "audit token passcode"),
    ("无线电频道", "emergency radio channel vhf"),
    ("码头代号", "authorized dock code port"),
    ("吹扫", "purge valve nitrogen"),
    ("密封", "seal leak ppm"),
    ("联锁", "interlock trip shutdown"),
    ("阈值", "threshold limit setpoint"),
    ("温度", "temperature celsius setpoint"),
    ("压力", "pressure kpa bar"),
)

_CONVERSATIONAL_FILLER_RE = re.compile(
    r"^(?:请问|帮我查一下|帮忙查一下|能告诉我|我想知道|请查询|查找一下|麻烦问下|请问一下)\s*"
    r"|(?:是多少|是什么|有哪些|是怎么规定的|是怎么实现的|在哪里|吗|呢)[?？。!！\s]*$",
    re.IGNORECASE,
)


def format_contextual_chunk_text(relative_path: str, chunk: Chunk) -> str:
    """Prepend file path, section heading breadcrumb, and symbol qualname for indexing/reranking."""
    header_parts: list[str] = []
    clean_path = relative_path.strip()
    if clean_path:
        header_parts.append(clean_path)
    if chunk.heading_path:
        breadcrumb = " > ".join(h.strip() for h in chunk.heading_path if h.strip())
        if breadcrumb and not chunk.text.lstrip("# ").startswith(chunk.heading_path[-1].strip()):
            header_parts.append(breadcrumb)
    if chunk.qualname and chunk.qualname != "<module>":
        header_parts.append(chunk.qualname)
    if not header_parts:
        return chunk.text
    return f"[{' | '.join(header_parts)}]\n{chunk.text}"


class StoreContextualChunkTextResolver:
    """Resolve candidate chunk texts enriched with file/section breadcrumbs for local Reranker."""

    def __init__(
        self,
        store: KnowledgeStore,
        *,
        path_lookup: CallablePathLookup | None = None,
    ) -> None:
        self._store = store
        self._path_lookup = path_lookup

    async def resolve_texts(
        self, chunk_ids: list[str], context: QueryContext
    ) -> Mapping[str, str]:
        chunks = await self._store.get_chunks(chunk_ids, context)
        path_by_chunk: dict[str, str] = {}
        for chunk in chunks:
            if chunk.spans:
                path = getattr(chunk.spans[0].locator, "path", None)
                if isinstance(path, str) and path:
                    path_by_chunk[chunk.id] = path
        missing = [cid for cid in chunk_ids if cid not in path_by_chunk]
        for ev in await self._store.get_chunk_evidence(missing, context) if missing else []:
            loc_path = getattr(ev.locator, "path", None)
            if isinstance(loc_path, str) and loc_path and ev.chunk_id not in path_by_chunk:
                path_by_chunk[ev.chunk_id] = loc_path
        resolved: dict[str, str] = {}
        for chunk in chunks:
            rel_path = path_by_chunk.get(chunk.id, "")
            if not rel_path and self._path_lookup is not None:
                rel_path = self._path_lookup(chunk.document_id) or ""
            resolved[chunk.id] = format_contextual_chunk_text(rel_path, chunk)
        return resolved


class CallablePathLookup:
    def __call__(self, document_id: str) -> str | None:  # pragma: no cover - protocol typing
        del document_id
        return None


def expand_search_queries(
    primary_query: str,
    *,
    rewritten_query: str | None = None,
    intent_queries: Sequence[str] = (),
    entities: Sequence[str] = (),
    max_queries: int = 3,
) -> list[str]:
    """Build up to ``max_queries`` diverse, non-redundant sub-queries (original + rewrite + bilingual)."""
    base = primary_query.strip()
    if not base:
        return []
    ordered: list[str] = []
    seen_norm: set[str] = set()

    def _push(candidate: str | None) -> None:
        if not candidate:
            return
        cleaned = " ".join(candidate.strip().split())
        if len(cleaned) < 2:
            return
        key = cleaned.casefold()
        if key not in seen_norm and len(ordered) < max_queries:
            seen_norm.add(key)
            ordered.append(cleaned)

    _push(base)
    if rewritten_query and rewritten_query.strip():
        _push(rewritten_query)
    for iq in intent_queries:
        _push(iq)

    if len(ordered) < max_queries:
        has_cjk = any("\u4e00" <= ch <= "\u9fff" for ch in base)
        if has_cjk:
            en_terms: list[str] = []
            combined_src = f"{base} {rewritten_query or ''}"
            for zh, en in _ZH_EN_TECH_GLOSSARY:
                if zh in combined_src:
                    en_terms.append(en)
            ascii_tokens = [
                tok
                for tok in re.findall(r"[A-Za-z_][A-Za-z0-9_.:/-]{1,}", combined_src)
                if tok.casefold() not in {"md", "pdf", "py", "txt", "docx", "html", "zip"}
            ]
            entity_tokens = [e.strip() for e in entities if e and e.strip()]
            if not en_terms:
                # A qualified call can stand alone; abbreviations and arbitrary
                # digits stripped out of prose usually just repeat lexical hits.
                calls = re.findall(r"[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)+(?=\()", base, re.ASCII)
                if len(calls) == 1:
                    _push(calls[0])
            if en_terms:
                bilingual = " ".join(dict.fromkeys([*entity_tokens, *ascii_tokens, *en_terms]))
                _push(bilingual)

    if len(ordered) < max_queries and len(base) >= 60:
        identifiers = [m.group(1) or m.group() for m in re.finditer(
            r"[A-Za-z_]\w*(?:\.\w+)+|[A-Za-z_]\w*(?=\()|[`'](\w+)[`']", base
        )]
        # Qualified names already provide context. Avoid boosting generic
        # subparts or treating a version number as a symbol.
        if not has_cjk and len(identifiers) == 1 and "." not in identifiers[0]:
            _push(identifiers[0])
    if len(ordered) < max_queries:
        core = _CONVERSATIONAL_FILLER_RE.sub("", rewritten_query or base).strip()
        if entities:
            ent_joined = " ".join(e.strip() for e in entities if e.strip() and e.strip() not in core)
            if ent_joined:
                core = f"{ent_joined} {core}".strip()
        _push(core)

    return ordered


def fuse_retrieval_results_rrf(
    results: Sequence[RetrievalResult],
    *,
    context: QueryContext,
    top_k: int,
    weights: Sequence[float] | None = None,
    channel_label: str = "hybrid",
    rrf_k: int = _RRF_K,
) -> RetrievalResult:
    """Fuse multiple RetrievalResults (multi-query or multi-channel) with weighted RRF."""
    if not results:
        return RetrievalResult(
            context=context,
            hits=[],
            usage=Usage(count_kind=CountKind.exact),
        )
    if any(r.context != context for r in results):
        raise KnowledgeWeaverError(
            ErrorCode.GENERATION_CONFLICT, "Incompatible fusion inputs", request_id=context.request_id
        )
    if len(results) == 1:
        only = results[0]
        trimmed = [
            hit.model_copy(update={"rank": idx})
            for idx, hit in enumerate(only.hits[:top_k], start=1)
        ]
        return only.model_copy(update={"hits": trimmed})

    eff_weights = list(weights) if weights is not None else [1.0] * len(results)
    origins: dict[str, list[dict[str, object]]] = {}
    scores: dict[str, float] = {}
    evidence_by_chunk: dict[str, list[str]] = {}
    path_ids_by_chunk: dict[str, list[str]] = {}
    best_hit_by_chunk: dict[str, tuple[int, RetrievalHit]] = {}
    paths_by_id: dict[str, Path] = {}
    warnings: list[str] = []
    partial = False

    total_elapsed = 0
    total_tools = 0
    total_llms = 0
    total_in = 0
    total_out = 0
    any_est = False
    any_unavail = False

    for index, (res, weight) in enumerate(zip(results, eff_weights, strict=True)):
        if weight <= 0:
            continue
        partial = partial or res.partial
        for w in res.warnings:
            if w not in warnings:
                warnings.append(w)
        for p in res.paths:
            paths_by_id.setdefault(p.id, p)
        u = res.usage
        total_elapsed = max(total_elapsed, u.elapsed_ms)
        total_tools += u.tool_calls
        total_llms += u.llm_calls
        total_in += u.input_tokens
        total_out += u.output_tokens
        any_est = any_est or u.count_kind is CountKind.estimated
        any_unavail = any_unavail or u.count_kind is CountKind.unavailable

        seen_in_res: set[str] = set()
        ordered_hits = sorted(res.hits, key=lambda h: (h.rank, h.chunk_id))
        for pos, hit in enumerate(ordered_hits, start=1):
            if hit.chunk_id in seen_in_res:
                continue
            seen_in_res.add(hit.chunk_id)
            scores[hit.chunk_id] = scores.get(hit.chunk_id, 0.0) + weight / (rrf_k + pos)
            origins.setdefault(hit.chunk_id, []).append({
                "input": index, "channel": hit.channel, "rank": pos,
                "weight": weight, "rrf_score": weight / (rrf_k + pos),
                "sources": hit.contributions,
            })
            ev_list = evidence_by_chunk.setdefault(hit.chunk_id, [])
            for eid in hit.evidence_ids:
                if eid not in ev_list:
                    ev_list.append(eid)
            pid_list = path_ids_by_chunk.setdefault(hit.chunk_id, [])
            for pid in hit.path_ids:
                if pid not in pid_list:
                    pid_list.append(pid)
            prev = best_hit_by_chunk.get(hit.chunk_id)
            if prev is None or pos < prev[0]:
                best_hit_by_chunk[hit.chunk_id] = (pos, hit)

    ranked_chunks = sorted(scores, key=lambda cid: (-scores[cid], cid))[:top_k]
    fused_hits = [
        RetrievalHit(
            chunk_id=cid,
            evidence_ids=evidence_by_chunk[cid],
            score=scores[cid],
            contributions=origins[cid],
            rerank_score=best_hit_by_chunk[cid][1].rerank_score,
            channel=channel_label,
            rank=rank,
            path_ids=path_ids_by_chunk[cid],
        )
        for rank, cid in enumerate(ranked_chunks, start=1)
    ]
    kind = (
        CountKind.unavailable
        if any_unavail
        else CountKind.estimated
        if any_est
        else CountKind.exact
    )
    return RetrievalResult(
        context=context,
        hits=fused_hits,
        paths=[paths_by_id[k] for k in sorted(paths_by_id)],
        partial=partial,
        warnings=warnings,
        usage=Usage(
            elapsed_ms=total_elapsed,
            tool_calls=max(1, total_tools),
            llm_calls=total_llms,
            input_tokens=total_in,
            output_tokens=total_out,
            count_kind=kind,
        ),
    )


class FourWayBackedRetriever:
    """Augment single-channel ``bm25`` or ``dense`` with weighted 4-way RRF recall in production.

    Gives the requested primary channel higher RRF weight (1.35x) so tool semantics remain distinct,
    while rescuing lexical misses via dense/entity/symbol and semantic misses via bm25/symbol/entity.
    """

    def __init__(
        self,
        primary_name: str,
        channels: Mapping[str, Retriever],
        *,
        primary_weight: float = 1.35,
        secondary_weight: float = 0.85,
        per_channel_min_k: int = 18,
    ) -> None:
        self._primary_name = primary_name
        self.channels = dict(channels)
        self._channels = self.channels
        self._primary_weight = primary_weight
        self._secondary_weight = secondary_weight
        self._per_channel_min_k = per_channel_min_k

    @property
    def index(self) -> object | None:
        """Expose the primary channel's underlying index for budget/scoping audits."""
        return getattr(self._channels.get(self._primary_name), "index", None)

    async def retrieve(self, query: RetrievalQuery) -> RetrievalResult:
        names = [n for n in ("bm25", "dense", "symbol", "entity") if n in self._channels]
        per_k = min(40, max(query.top_k * 2, self._per_channel_min_k))
        deep_k = channel_depth(query.text, per_k)
        outcomes = await asyncio.gather(
            *(
                self._channels[n].retrieve(query.model_copy(
                    update={"top_k": deep_k if n in {"bm25", "dense"} else per_k}
                ))
                for n in names
            ),
            return_exceptions=True,
        )
        valid_results: list[RetrievalResult] = []
        weights: list[float] = []
        warnings: list[str] = []
        partial = False
        for name, outcome in zip(names, outcomes, strict=True):
            if isinstance(outcome, asyncio.CancelledError):
                raise outcome
            if isinstance(outcome, KnowledgeWeaverError) and outcome.code in _FATAL_CHANNEL_CODES:
                raise outcome
            if isinstance(outcome, RetrievalResult):
                valid_results.append(outcome)
                weights.append(
                    self._primary_weight if name == self._primary_name else self._secondary_weight
                )
            elif isinstance(outcome, BaseException):
                partial = True
                warnings.append(f"{name}:CHANNEL_FAILED:{type(outcome).__name__}")
        if not valid_results:
            return await self._channels[self._primary_name].retrieve(query)
        fused = fuse_retrieval_results_rrf(
            valid_results,
            context=query.context,
            top_k=query.top_k,
            weights=weights,
            channel_label=self._primary_name,
        )
        if warnings:
            merged_warnings = list(dict.fromkeys([*fused.warnings, *warnings]))
            return fused.model_copy(update={"partial": True, "warnings": merged_warnings})
        return fused.model_copy(update={"partial": fused.partial or partial})
