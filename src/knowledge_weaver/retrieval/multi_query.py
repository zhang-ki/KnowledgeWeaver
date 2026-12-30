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
    ("事件循环", "event loop policy factory"),
    ("授权码", "authorization code grant"),
    ("访问令牌", "access token"),
    ("资源所有者", "resource owner"),
    ("传输层", "transport layer mapping tcp quic"),
    ("多路复用", "stream multiplexing"),
    ("队头阻塞", "head-of-line blocking"),
    ("头部压缩", "header compression hpack qpack"),
    ("有效期", "lifetime expiration expires_in"),
    ("基类", "base class inherit"),
    ("单调用", "single callable asgi"),
    ("双调用", "double callable is_double_callable"),
    ("密码", "password memorized secret"),
    ("组合规则", "composition rules"),
    ("定期", "periodic expiration"),
    ("重新认证", "reauthentication timeout"),
    ("不活动", "inactivity timeout"),
    ("生物识别", "biometric authentication"),
    ("错误匹配率", "false match rate fmr"),
    ("呈现攻击", "presentation attack detection pad"),
    ("恢复码", "recovery code"),
    ("认证器", "authenticator"),
    ("授权官", "authorizing official"),
    ("指定代表", "designated representative"),
    ("职责分离", "separation of duties conflict of interest"),
    ("公共控制", "common control provider"),
    ("多数派", "majority quorum"),
    ("领导者", "leader election completeness"),
    ("跟随者", "follower crash timeout"),
    ("候选人", "candidate requestvote"),
    ("快照", "snapshot log compaction"),
    ("配置变更", "configuration change joint consensus"),
    ("序列化", "serializer model_dump"),
    ("校验器", "validator model_validate"),
)

_COMPARATIVE_PAIR_PATTERNS: tuple[re.Pattern[str], ...] = (
    # Explicit "from A to B" / "between A and B" / "A versus B"
    re.compile(r"\b(HTTP/2)\b.+\b(HTTP/3)\b", re.IGNORECASE),
    re.compile(r"\b(RFC\s*\d+)\b.+\b(RFC\s*\d+)\b", re.IGNORECASE),
    re.compile(
        r"\b((?:NIST\s+)?SP\s*800-\d+[A-Za-z0-9-]*)\b.+\b((?:NIST\s+)?SP\s*800-\d+[A-Za-z0-9-]*)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(Revision\s*\d+|Rev\.?\s*\d+)\b.+\b(Revision\s*\d+|Rev\.?\s*\d+)\b",
        re.IGNORECASE,
    ),
    re.compile(r"(第\s*\d+\s*版).+(第\s*\d+\s*版)"),
)

_CROSS_ENTITY_CLAUSE_ZH_RE = re.compile(
    r"^(?:根据|对照|结合|跨)\s*([^，,。；;]{3,40})[，,]\s*(.+?)[，,]\s*([A-Za-z][A-Za-z0-9_.\s-]{1,30}(?:又|还|则|分别).+)$"
)
_CROSS_ENTITY_CLAUSE_EN_RE = re.compile(
    r"^(.{18,160}?),\s+and\s+(what|how|which|where|when|why)\s+(.{15,160})$",
    re.IGNORECASE,
)


def _decompose_compound_query(base: str) -> list[str]:
    """Decompose genuine comparative / cross-version / two-clause multi-hop queries into 2 focused branches."""
    # 1. Explicit dual-spec / dual-version comparisons (e.g. HTTP/2 vs HTTP/3, RFC 7540 -> RFC 9114, Rev 3 -> Rev 4)
    for pat in _COMPARATIVE_PAIR_PATTERNS:
        m = pat.search(base)
        if m:
            a, b = m.group(1).strip(), m.group(2).strip()
            if a.casefold() != b.casefold():
                # Strip the opposite target from each branch so branch A focuses on A and branch B on B
                # Substitute by span: dropping "Rev 1" must never corrupt "Rev 10".
                if re.match(r"(?:Rev|第)", a, flags=re.IGNORECASE):
                    topic = base[:m.start(1)] + base[m.end(1):m.start(2)] + base[m.end(2):]
                    return [" ".join(topic.split())]
                branch_a = base[:m.start(2)] + base[m.end(2):]
                branch_b = base[:m.start(1)] + base[m.end(1):]
                branch_a = " ".join(branch_a.split())
                branch_b = " ".join(branch_b.split())
                return [f"{a} {branch_a}".strip(), f"{b} {branch_b}".strip()]

    # 2. Multiple distinct code method identifiers in one comparative/multi-hop question (e.g. model_dump & model_dump_json)
    code_syms = list(
        dict.fromkeys(
            tok
            for tok in re.findall(r"\b[a-z][a-z0-9]*(?:_[a-z0-9]+)+\b", base)
            if len(tok) >= 6
        )
    )
    if len(code_syms) >= 2 and len(base) >= 40:
        # Repeating every token except a single symbol essentially triples
        # the same dense request. The original still carries all qualifiers.
        return [" ".join(code_syms[:5])]

    # 3. Two-clause cross-source questions (e.g. "根据 PEP 3156，...，Uvicorn 又...")
    m_zh = _CROSS_ENTITY_CLAUSE_ZH_RE.match(base)
    if m_zh:
        return [f"{m_zh.group(1)} {m_zh.group(2)}".strip(), m_zh.group(3).strip()]

    m_en = _CROSS_ENTITY_CLAUSE_EN_RE.match(base)
    if m_en:
        clause1 = m_en.group(1).strip()
        clause2 = f"{m_en.group(2)} {m_en.group(3)}".strip()
        # Only split when clause 2 introduces its own capitalized/code subject (not a pronoun continuation)
        if re.search(r"\b[A-Z][a-zA-Z0-9_-]{2,}\b|\b[a-z]+_[a-z]+\b", clause2):
            return [clause1, clause2]

    return []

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

    has_cjk = any("\u4e00" <= ch <= "\u9fff" for ch in base)
    if len(ordered) < max_queries and has_cjk:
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

    if len(ordered) == 1 or max_queries > 3:
        for branch in _decompose_compound_query(base):
            _push(branch)

    if len(ordered) == 1 and len(ordered) < max_queries and len(base) >= 60:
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
        if entities or len(base) - len(core) >= 4:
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

    ranked_chunks = sorted(scores, key=lambda cid: (-scores[cid], cid))
    if len(results) >= 2 and top_k >= 6 and len(ranked_chunks) > top_k:
        # Preserve top candidates from every sub-query / channel branch so one dominant
        # source or verbose branch cannot crowd out branch-2 evidence before reranking.
        selected = list(ranked_chunks[:top_k])
        selected_set = set(selected)
        per_input_quota = min(3, max(2, top_k // (len(results) + 1)))
        rescued: list[str] = []
        rescued_set: set[str] = set()
        for res, weight in zip(results, eff_weights, strict=True):
            if weight <= 0:
                continue
            ordered_hits = sorted(res.hits, key=lambda h: (h.rank, h.chunk_id))
            for hit in ordered_hits[:per_input_quota]:
                cid = hit.chunk_id
                if cid not in selected_set and cid not in rescued_set and cid in scores:
                    rescued.append(cid)
                    rescued_set.add(cid)
        if rescued:
            max_rescued = min(len(rescued), max(2, top_k // 2))
            rescued = rescued[:max_rescued]
            protected = {
                hit.chunk_id for res in results for hit in res.hits if hit.rank <= per_input_quota
            }
            slots = [i for i, cid in enumerate(selected) if cid not in protected]
            for slot, cid in zip(reversed(slots), rescued, strict=False):
                selected[slot] = cid
        ranked_chunks = selected
    else:
        ranked_chunks = ranked_chunks[:top_k]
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
