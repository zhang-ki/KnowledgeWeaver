"""Regression & unit tests for P0-P2 recall optimizations (4-way recall, reranker, parent expansion, multi-query)."""

from __future__ import annotations

import json
from collections.abc import Mapping
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from typing import Any

import pytest

from knowledge_weaver.agent import AgentServiceImpl
from knowledge_weaver.agent.evidence import EvidenceLedger
from knowledge_weaver.core.budget import BudgetLedger
from knowledge_weaver.core.errors import ErrorCode, KnowledgeWeaverError
from knowledge_weaver.core.ids import deterministic_id, sha256_text
from knowledge_weaver.indexing.dense import _document_identities
from knowledge_weaver.ingestion.chunker import B08_RETRIEVAL_CHUNK_CONFIG, StructuralChunker
from knowledge_weaver.models import (
    AnswerStatus,
    Block,
    BlockKind,
    Budget,
    Chunk,
    ChunkSpan,
    CitationCheck,
    Document,
    Evidence,
    InvestigationRequest,
    Language,
    LLMRequest,
    LLMResult,
    MarkdownLocator,
    ModelTokenUsage,
    PolicyKind,
    Query,
    QueryContext,
    RetrievalHit,
    RetrievalQuery,
    RetrievalResult,
    SubQuestion,
    Usage,
)
from knowledge_weaver.providers.local_reranker import LocalLlamaReranker, LocalLlamaRerankProfile
from knowledge_weaver.providers.profiles import LocalQwenProfile
from knowledge_weaver.providers.tool_calling import ToolCall, ToolChatRequest, ToolChatResult
from knowledge_weaver.retrieval.hybrid import HybridRetriever
from knowledge_weaver.retrieval.multi_query import (
    FourWayBackedRetriever,
    StoreContextualChunkTextResolver,
    expand_search_queries,
    format_contextual_chunk_text,
    fuse_retrieval_results_rrf,
)


def _ctx() -> QueryContext:
    now = datetime.now(UTC)
    return QueryContext(
        corpus_id=deterministic_id("recall_corpus", "c1"),
        generation_id=deterministic_id("recall_gen", "g1"),
        request_id=deterministic_id("recall_req", now.isoformat()),
        deadline_utc=now + timedelta(seconds=60),
    )


def _budget(ctx: QueryContext) -> Budget:
    return Budget(
        max_steps=10,
        max_tool_calls=12,
        max_llm_calls=12,
        max_total_tokens=64_000,
        deadline_utc=ctx.deadline_utc,
        max_graph_edges=200,
    )


def _query(ctx: QueryContext, text: str) -> Query:
    qid = deterministic_id("recall_q", {"text": text, "req": ctx.request_id})
    return Query(
        id=qid,
        text=text,
        context=ctx,
        subquestions=[SubQuestion(id=deterministic_id("recall_f", qid), text=text)],
    )


def _chunk_and_ev(
    text: str,
    *,
    path: str = "docs/spec.md",
    heading_path: list[str] | None = None,
    qualname: str | None = None,
    line: int = 1,
) -> tuple[Chunk, Evidence]:
    cid = deterministic_id("recall_chunk", {"text": text, "path": path, "line": line})
    did = deterministic_id("recall_doc", path)
    locator = MarkdownLocator(path=path, line_start=line, line_end=line)
    chunk = Chunk(
        id=cid,
        document_id=did,
        is_leaf=True,
        text=text,
        text_hash=sha256_text(text),
        spans=[
            ChunkSpan(
                chunk_start=0,
                chunk_end=len(text),
                document_start=0,
                document_end=len(text),
                locator=locator,
            )
        ],
        heading_path=heading_path or [],
        qualname=qualname,
        structure_type="paragraph",
        chunker_fingerprint="recall-test-v1",
    )
    ev = Evidence(
        id=deterministic_id("recall_ev", {"chunk": cid, "quote": text}),
        chunk_id=cid,
        start=0,
        end=len(text),
        quote=text,
        locator=locator,
        provenance_id=deterministic_id("recall_prov", cid),
    )
    return chunk, ev


class _FakeStore:
    def __init__(
        self,
        chunks: Mapping[str, Chunk],
        evidences: Mapping[str, Evidence],
        neighbors: Mapping[str, list[tuple[Chunk, Evidence]]] | None = None,
    ) -> None:
        self._chunks = dict(chunks)
        self._evidences = dict(evidences)
        self._neighbors = dict(neighbors or {})
        self.expand_calls: list[list[str]] = []

    async def get_evidence(self, ids: list[str], context: QueryContext) -> list[Evidence]:
        del context
        return [self._evidences[eid] for eid in ids if eid in self._evidences]

    async def get_chunks(self, ids: list[str], context: QueryContext) -> list[Chunk]:
        del context
        return [self._chunks[cid] for cid in ids if cid in self._chunks]

    async def get_chunk_evidence(self, ids: list[str], context: QueryContext) -> list[Evidence]:
        del context
        wanted = set(ids)
        return [ev for ev in self._evidences.values() if ev.chunk_id in wanted]

    async def validate_citations(
        self, evidence_ids: list[str], context: QueryContext
    ) -> CitationCheck:
        del context
        valid = [eid for eid in evidence_ids if eid in self._evidences]
        return CitationCheck(valid_ids=valid, invalid=[])

    async def expand_context_evidence(
        self,
        anchor_chunk_ids: list[str],
        context: QueryContext,
        *,
        max_anchors: int = 3,
        neighbor_window: int = 1,
        max_neighbors_per_anchor: int = 2,
    ) -> dict[str, list[tuple[Chunk, Evidence]]]:
        del context, neighbor_window, max_neighbors_per_anchor
        self.expand_calls.append(list(anchor_chunk_ids))
        return {
            cid: self._neighbors[cid]
            for cid in anchor_chunk_ids[:max_anchors]
            if cid in self._neighbors
        }


class _StaticRetriever:
    def __init__(
        self,
        hits: list[RetrievalHit] | None = None,
        *,
        by_query: Mapping[str, list[RetrievalHit]] | None = None,
        error: Exception | None = None,
        index: object | None = None,
    ) -> None:
        self._hits = list(hits or [])
        self._by_query = dict(by_query or {})
        self._error = error
        self.index = index
        self.seen_queries: list[str] = []

    async def retrieve(self, query: RetrievalQuery) -> RetrievalResult:
        self.seen_queries.append(query.text)
        if self._error is not None:
            raise self._error
        chosen = list(self._hits)
        for needle, matched in self._by_query.items():
            if needle.casefold() in query.text.casefold():
                chosen = list(matched)
                break
        return RetrievalResult(
            context=query.context,
            hits=chosen[: query.top_k],
            usage=Usage(tool_calls=1),
        )


class _ScriptedToolProvider:
    def __init__(
        self,
        tool_calls: list[tuple[str, dict[str, Any]]],
        *,
        answer_text: str,
        cite_evidence_id: str | None = None,
    ) -> None:
        self._tool_calls = list(tool_calls)
        self._answer_text = answer_text
        self._cite_evidence_id = cite_evidence_id
        self.tool_requests: list[ToolChatRequest] = []

    async def generate(self, request: LLMRequest) -> LLMResult:
        del request
        return LLMResult(text="{}", usage=ModelTokenUsage(input_tokens=10, output_tokens=5))

    async def generate_tool_turn(self, request: ToolChatRequest) -> ToolChatResult:
        self.tool_requests.append(request)
        idx = len(self.tool_requests) - 1
        if idx < len(self._tool_calls):
            name, args = self._tool_calls[idx]
            tc = ToolCall(
                id=f"tc-{idx}",
                name=name,
                arguments_raw=json.dumps(args, ensure_ascii=False),
                arguments=args,
            )
            return ToolChatResult(
                tool_calls=[tc],
                content=None,
                parsed_json=None,
                assistant_message={
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": tc.id,
                            "type": "function",
                            "function": {"name": tc.name, "arguments": tc.arguments_raw},
                        }
                    ],
                },
                finish_reason="tool_calls",
                usage=ModelTokenUsage(input_tokens=50, output_tokens=20),
                provider_request_id=f"req-{idx}",
                model="scripted-test",
                revision="v1",
            )
        tool_msgs = [m for m in request.messages if m.get("role") == "tool"]
        ev_id = self._cite_evidence_id
        if ev_id is None and tool_msgs:
            payload = json.loads(str(tool_msgs[-1]["content"]))
            if payload.get("passages"):
                ev_id = payload["passages"][0]["evidence_id"]
        parsed = {
            "status": "answered" if ev_id else "insufficient",
            "claims": [{"text": self._answer_text, "evidence_ids": [ev_id]}] if ev_id else [],
            "unanswered": [] if ev_id else ["missing"],
        }
        text = json.dumps(parsed, ensure_ascii=False)
        return ToolChatResult(
            tool_calls=[],
            content=text,
            parsed_json=parsed,
            assistant_message={"role": "assistant", "content": text},
            finish_reason="stop",
            usage=ModelTokenUsage(input_tokens=80, output_tokens=30),
            provider_request_id=f"req-{idx}",
            model="scripted-test",
            revision="v1",
        )


def _retriever_map(
    *,
    bm25: Any | None = None,
    dense: Any | None = None,
    symbol: Any | None = None,
    entity: Any | None = None,
    graph: Any | None = None,
    include_hybrid: bool = True,
) -> dict[str, Any]:
    bm25_r = bm25 or _StaticRetriever([])
    dense_r = dense or _StaticRetriever([])
    sym_r = symbol or _StaticRetriever([])
    ent_r = entity or _StaticRetriever([])
    graph_r = graph or _StaticRetriever([])
    mapping: dict[str, Any] = {
        "bm25": bm25_r,
        "dense": dense_r,
        "symbol": sym_r,
        "entity": ent_r,
        "graph": graph_r,
    }
    if include_hybrid:
        mapping["hybrid"] = HybridRetriever(
            {"bm25": bm25_r, "dense": dense_r, "symbol": sym_r, "entity": ent_r}
        )
    return mapping


# --- P0-1: Local Qwen3 Embedding instruction prefix + legacy index compatibility ---


def test_qwen3_document_identities_preserve_legacy_no_prefix_compatibility() -> None:
    profile = LocalQwenProfile.from_environment(
        {
            "KW_EMBEDDING_BASE_URL": "http://127.0.0.1:18638/v1",
            "KW_EMBEDDING_MODEL": "kw-acceptance-embedding",
        }
    )
    legacy = profile.model_copy(update={"query_prefix": ""})
    current_ids = _document_identities(profile, "rev-1", 1024, True)
    legacy_ids = _document_identities(legacy, "rev-1", 1024, True)
    assert legacy_ids[0] in current_ids


# --- P0-2: Sentence-aware sliding window chunking + section parents + contextual headers ---


def test_b08_chunker_splits_with_sentence_overlap_and_section_parents() -> None:
    sentences = [f"Sentence {i}: cooling water threshold is {40 + i} kPa." for i in range(45)]
    body = " ".join(sentences)
    doc_text = f"# Safety Manual\n\n## Cooling Loop\n\n{body}\n"
    did = deterministic_id("chunk_test_doc", "manual.md")
    sid = deterministic_id("chunk_test_src", "manual")
    doc = Document(
        id=did,
        source_id=sid,
        relative_path="docs/manual.md",
        raw_hash=sha256_text(doc_text),
        parser_fingerprint="md-test-v1",
        normalized_text=doc_text,
        blocks=[
            Block(
                id=deterministic_id("blk", "h1"),
                kind=BlockKind.heading,
                start=0,
                end=len("# Safety Manual"),
                text="# Safety Manual",
                heading_path=["Safety Manual"],
                locator=MarkdownLocator(path="docs/manual.md", line_start=1, line_end=1),
            ),
            Block(
                id=deterministic_id("blk", "h2"),
                kind=BlockKind.heading,
                start=doc_text.index("## Cooling Loop"),
                end=doc_text.index("## Cooling Loop") + len("## Cooling Loop"),
                text="## Cooling Loop",
                heading_path=["Safety Manual", "Cooling Loop"],
                locator=MarkdownLocator(path="docs/manual.md", line_start=3, line_end=3),
            ),
            Block(
                id=deterministic_id("blk", "p1"),
                kind=BlockKind.paragraph,
                start=doc_text.index(body),
                end=doc_text.index(body) + len(body),
                text=body,
                heading_path=["Safety Manual", "Cooling Loop"],
                locator=MarkdownLocator(path="docs/manual.md", line_start=5, line_end=5),
            ),
        ],
    )
    chunker = StructuralChunker(sentence_aware=True, section_parents=True)
    chunks = chunker.split(doc, B08_RETRIEVAL_CHUNK_CONFIG)
    leaves = [c for c in chunks if c.is_leaf]
    parents = [c for c in chunks if not c.is_leaf]
    assert len(leaves) >= 3
    assert all(len(c.text) <= B08_RETRIEVAL_CHUNK_CONFIG.max_chars for c in leaves)
    assert any(c.parent_id is not None for c in leaves)
    assert len(parents) >= 1
    # Verify non-empty overlap between consecutive paragraph leaves
    para_leaves = [c for c in leaves if "Sentence " in c.text]
    assert len(para_leaves) >= 2
    assert any(
        para_leaves[i].text[-40:] in para_leaves[i + 1].text
        or para_leaves[i + 1].text[:40] in para_leaves[i].text
        for i in range(len(para_leaves) - 1)
    )
    headered = format_contextual_chunk_text("docs/manual.md", para_leaves[0])
    assert headered.startswith("[docs/manual.md | Safety Manual > Cooling Loop]\n")


# --- P0-3: FourWayBackedRetriever weighting, fallback & index delegation ---


@pytest.mark.asyncio
async def test_four_way_backed_retriever_rescues_misses_and_exposes_primary_index() -> None:
    ctx = _ctx()
    c_lex, e_lex = _chunk_and_ev("exact lexical match", line=1)
    c_sem, e_sem = _chunk_and_ev("semantic cross-lingual match", line=2)
    fake_index = SimpleNamespace(tag="scoped-dense")
    bm25 = _StaticRetriever(
        [RetrievalHit(chunk_id=c_lex.id, evidence_ids=[e_lex.id], score=2.0, channel="bm25", rank=1)]
    )
    dense = _StaticRetriever(
        [
            RetrievalHit(
                chunk_id=c_sem.id, evidence_ids=[e_sem.id], score=0.92, channel="dense", rank=1
            )
        ],
        index=fake_index,
    )
    broken_entity = _StaticRetriever(error=RuntimeError("entity unavailable"))
    symbol = _StaticRetriever([])
    channels = {"bm25": bm25, "dense": dense, "symbol": symbol, "entity": broken_entity}

    bm25_wrapped = FourWayBackedRetriever("bm25", channels)
    res_bm25 = await bm25_wrapped.retrieve(RetrievalQuery(text="test", context=ctx, top_k=5))
    assert [h.chunk_id for h in res_bm25.hits] == [c_lex.id, c_sem.id]
    assert res_bm25.partial is True
    assert any("entity:CHANNEL_FAILED:RuntimeError" in w for w in res_bm25.warnings)

    dense_wrapped = FourWayBackedRetriever("dense", channels)
    assert dense_wrapped.index is fake_index
    res_dense = await dense_wrapped.retrieve(RetrievalQuery(text="test", context=ctx, top_k=5))
    assert [h.chunk_id for h in res_dense.hits] == [c_sem.id, c_lex.id]


@pytest.mark.asyncio
async def test_four_way_backed_retriever_propagates_fatal_generation_conflict() -> None:
    ctx = _ctx()
    fatal = KnowledgeWeaverError(ErrorCode.GENERATION_CONFLICT, "stale generation")
    wrapped = FourWayBackedRetriever(
        "bm25",
        {
            "bm25": _StaticRetriever([]),
            "dense": _StaticRetriever(error=fatal),
        },
    )
    with pytest.raises(KnowledgeWeaverError) as err:
        await wrapped.retrieve(RetrievalQuery(text="test", context=ctx, top_k=5))
    assert err.value.code is ErrorCode.GENERATION_CONFLICT


# --- P1-4: LocalLlamaReranker + AgentServiceImpl reranking & safe fallback ---


def test_local_rerank_profile_from_environment_enforces_loopback_and_toggle() -> None:
    assert LocalLlamaRerankProfile.from_environment({}) is None
    assert (
        LocalLlamaRerankProfile.from_environment(
            {
                "KW_RERANK_ENABLED": "false",
                "KW_RERANK_BASE_URL": "http://127.0.0.1:18639/v1",
            }
        )
        is None
    )
    prof = LocalLlamaRerankProfile.from_environment(
        {
            "KW_RERANK_BASE_URL": "http://127.0.0.1:18639/v1",
            "KW_RERANK_MODEL": "kw-local-reranker",
            "KW_RERANK_MAX_CANDIDATES": "12",
        }
    )
    assert prof is not None
    assert prof.endpoint_url == "http://127.0.0.1:18639/v1/rerank"
    assert prof.max_candidates == 12
    with pytest.raises(ValueError, match="loopback"):
        LocalLlamaRerankProfile.from_environment(
            {"KW_RERANK_BASE_URL": "https://api.example.com/v1"}
        )


@pytest.mark.asyncio
async def test_local_llama_reranker_reorders_by_score_and_degrades_on_error() -> None:
    ctx = _ctx()
    c1, e1 = _chunk_and_ev("Distractor passage about menus.", heading_path=["UI"], line=1)
    c2, e2 = _chunk_and_ev("Cooling water limit is 42 kPa.", heading_path=["Safety"], line=2)
    store = _FakeStore({c1.id: c1, c2.id: c2}, {e1.id: e1, e2.id: e2})
    hits = [
        RetrievalHit(chunk_id=c1.id, evidence_ids=[e1.id], score=0.9, channel="dense", rank=1),
        RetrievalHit(chunk_id=c2.id, evidence_ids=[e2.id], score=0.7, channel="dense", rank=2),
    ]
    profile = LocalLlamaRerankProfile(
        endpoint_url="http://127.0.0.1:18639/v1/rerank", model="kw-local-reranker"
    )
    ledger = BudgetLedger(_budget(ctx))
    seen_payloads: list[dict[str, Any]] = []

    class _FakeTransport:
        async def post_json(
            self,
            endpoint_url: str,
            payload: dict[str, Any],
            headers: Mapping[str, str],
            *,
            timeout_seconds: float,
            local_only: bool,
        ) -> dict[str, Any]:
            del headers, timeout_seconds
            assert endpoint_url == "http://127.0.0.1:18639/v1/rerank"
            assert local_only is True
            seen_payloads.append(payload)
            return {
                "results": [
                    {"index": 1, "relevance_score": 0.96},
                    {"index": 0, "relevance_score": 0.08},
                ]
            }

    reranker = LocalLlamaReranker(
        profile,
        ledger,
        StoreContextualChunkTextResolver(store),  # type: ignore[arg-type]
        transport=_FakeTransport(),  # type: ignore[arg-type]
    )
    ranked = await reranker.rerank("冷却水压力上限是多少", hits, ctx, limit=2)
    assert [h.chunk_id for h in ranked] == [c2.id, c1.id]
    assert ranked[0].rerank_score == pytest.approx(0.96)
    assert "[docs/spec.md | Safety]" in seen_payloads[0]["documents"][1]

    class _BrokenTransport:
        async def post_json(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
            del args, kwargs
            raise ConnectionError("reranker offline")

    fallback_reranker = LocalLlamaReranker(
        profile,
        ledger,
        StoreContextualChunkTextResolver(store),  # type: ignore[arg-type]
        transport=_BrokenTransport(),  # type: ignore[arg-type]
    )
    fallback = await fallback_reranker.rerank("冷却水压力上限是多少", hits, ctx, limit=2)
    assert [h.chunk_id for h in fallback] == [c1.id, c2.id]


@pytest.mark.asyncio
async def test_agent_service_applies_reranker_and_rejects_forged_reranker_output() -> None:
    ctx = _ctx()
    c1, e1 = _chunk_and_ev("First distractor paragraph", line=1)
    c2, e2 = _chunk_and_ev("Target answer: valve code RV-88", line=2)
    hits = [
        RetrievalHit(chunk_id=c1.id, evidence_ids=[e1.id], score=0.9, channel="dense", rank=1),
        RetrievalHit(chunk_id=c2.id, evidence_ids=[e2.id], score=0.6, channel="dense", rank=2),
    ]
    store = _FakeStore({c1.id: c1, c2.id: c2}, {e1.id: e1, e2.id: e2})

    class _PromotingReranker:
        async def rerank(
            self,
            query: str,
            in_hits: list[RetrievalHit],
            context: QueryContext,
            limit: int,
        ) -> list[RetrievalHit]:
            del query, context
            return [
                in_hits[1].model_copy(update={"rank": 1, "rerank_score": 0.99}),
                in_hits[0].model_copy(update={"rank": 2, "rerank_score": 0.12}),
            ][:limit]

    provider = _ScriptedToolProvider(
        [("dense", {"query": "valve code", "top_k": 2})],
        answer_text="Valve code is RV-88.",
    )
    svc = AgentServiceImpl(
        store,  # type: ignore[arg-type]
        _retriever_map(dense=_StaticRetriever(hits)),
        provider,
        reranker=_PromotingReranker(),
        enable_intent_recognition=False,
    )
    answer = await svc.investigate(
        InvestigationRequest(
            query=_query(ctx, "What is the valve code?"),
            context=ctx,
            budget=_budget(ctx),
            policy=PolicyKind.llm,
            language=Language.en,
        )
    )
    assert answer.status is AnswerStatus.answered
    # Scripted provider cites the top-ranked passage; reranker promoted c2/e2 to rank 1
    assert answer.claims[0].evidence_ids == [e2.id]

    class _HostileReranker:
        async def rerank(
            self,
            query: str,
            in_hits: list[RetrievalHit],
            context: QueryContext,
            limit: int,
        ) -> list[RetrievalHit]:
            del query, context, limit
            return [in_hits[0].model_copy(update={"evidence_ids": ["forged-ev-id"]})]

    provider2 = _ScriptedToolProvider(
        [("dense", {"query": "valve code", "top_k": 2})],
        answer_text="Fallback answer.",
    )
    svc2 = AgentServiceImpl(
        store,  # type: ignore[arg-type]
        _retriever_map(dense=_StaticRetriever(hits)),
        provider2,
        reranker=_HostileReranker(),
        enable_intent_recognition=False,
    )
    answer2 = await svc2.investigate(
        InvestigationRequest(
            query=_query(ctx, "What is the valve code?"),
            context=ctx,
            budget=_budget(ctx),
            policy=PolicyKind.llm,
            language=Language.en,
        )
    )
    assert answer2.status is AnswerStatus.answered
    assert answer2.claims[0].evidence_ids == [e1.id]


# --- P1-5: Parent / same-section neighbor expansion in AgentServiceImpl ---


@pytest.mark.asyncio
async def test_agent_service_attaches_section_context_and_accepts_neighbor_citations() -> None:
    ctx = _ctx()
    anchor_c, anchor_e = _chunk_and_ev(
        "Section 4: Emergency Shutdown Procedure overview.",
        heading_path=["Safety", "Shutdown"],
        line=10,
    )
    nb_c, nb_e = _chunk_and_ev(
        "Trigger setpoint is 850 kPa with 3 second purge delay.",
        heading_path=["Safety", "Shutdown"],
        line=11,
    )
    store = _FakeStore(
        {anchor_c.id: anchor_c, nb_c.id: nb_c},
        {anchor_e.id: anchor_e, nb_e.id: nb_e},
        neighbors={anchor_c.id: [(nb_c, nb_e)]},
    )
    hit = RetrievalHit(
        chunk_id=anchor_c.id,
        evidence_ids=[anchor_e.id],
        score=0.95,
        channel="dense",
        rank=1,
    )
    provider = _ScriptedToolProvider(
        [("dense", {"query": "Emergency Shutdown setpoint"})],
        answer_text="The trigger setpoint is 850 kPa.",
        cite_evidence_id=nb_e.id,
    )
    svc = AgentServiceImpl(
        store,  # type: ignore[arg-type]
        _retriever_map(dense=_StaticRetriever([hit])),
        provider,
        enable_intent_recognition=False,
    )
    answer = await svc.investigate(
        InvestigationRequest(
            query=_query(ctx, "What is the emergency shutdown setpoint?"),
            context=ctx,
            budget=_budget(ctx),
            policy=PolicyKind.llm,
            language=Language.en,
        )
    )
    assert answer.status is AnswerStatus.answered
    assert answer.claims[0].evidence_ids == [nb_e.id]
    assert store.expand_calls == [[anchor_c.id]]
    trace = next(t["retrieval"] for t in svc.get_trace(answer.investigation_id) if "retrieval" in t)
    assert trace["successful_inputs"] == [0]
    assert trace["hits"][0]["neighbors"] == [nb_e.id]
    assert trace["hits"][0]["evidence_ids"] == [anchor_e.id]
    assert trace["generation_id"] == ctx.generation_id
    tool_msg = next(m for m in provider.tool_requests[1].messages if m.get("role") == "tool")
    payload = json.loads(str(tool_msg["content"]))
    assert payload["passages"][0]["section_context"][0]["evidence_id"] == nb_e.id


def test_evidence_ledger_register_supplemental_rejects_mismatched_quote() -> None:
    ledger = EvidenceLedger()
    chunk, ev = _chunk_and_ev("Verified chunk text.", line=1)
    bad_ev = ev.model_copy(update={"quote": "Tampered quote text."})
    with pytest.raises(KnowledgeWeaverError) as err:
        ledger.register_supplemental(chunk, bad_ev)
    assert err.value.code is ErrorCode.SCHEMA_INVALID


# --- P2-6: Multi-query expansion + parallel RRF fusion in AgentServiceImpl ---


def test_expand_search_queries_adds_bilingual_terms_and_deduplicates() -> None:
    queries = expand_search_queries("请问冷却水泄压阀的压力阈值是多少？", max_queries=3)
    assert len(queries) == 3
    assert queries[0] == "请问冷却水泄压阀的压力阈值是多少？"
    assert "cooling water" in queries[1] and "pressure relief valve" in queries[1]
    assert queries[2] == "冷却水泄压阀的压力阈值"

    simple = expand_search_queries("release_slot", max_queries=3)
    assert simple == ["release_slot"]
    query = "RFC 1234 defines ABC and XYZ"
    assert expand_search_queries(query) == [query]


@pytest.mark.asyncio
async def test_agent_service_fuses_multi_query_results_in_single_tool_call() -> None:
    ctx = _ctx()
    c_en, e_en = _chunk_and_ev(
        "The pressure relief valve setpoint is 620 kPa on cooling loop B.", line=5
    )
    hit_en = RetrievalHit(
        chunk_id=c_en.id, evidence_ids=[e_en.id], score=1.8, channel="bm25", rank=1
    )
    # Only the expanded bilingual English query hits the English spec chunk!
    bm25 = _StaticRetriever(by_query={"pressure relief valve": [hit_en]})
    store = _FakeStore({c_en.id: c_en}, {e_en.id: e_en})
    provider = _ScriptedToolProvider(
        [("bm25", {"query": "冷却水泄压阀阈值是多少"})],
        answer_text="冷却回路 B 的泄压阀设定值为 620 kPa。",
    )
    svc = AgentServiceImpl(
        store,  # type: ignore[arg-type]
        _retriever_map(bm25=bm25),
        provider,
        enable_intent_recognition=False,
    )
    answer = await svc.investigate(
        InvestigationRequest(
            query=_query(ctx, "冷却水泄压阀阈值是多少"),
            context=ctx,
            budget=_budget(ctx),
            policy=PolicyKind.llm,
            language=Language.zh,
        )
    )
    assert answer.status is AnswerStatus.answered
    assert answer.claims[0].evidence_ids == [e_en.id]
    trace = next(t["retrieval"] for t in svc.get_trace(answer.investigation_id) if "retrieval" in t)
    assert trace["generation_id"] == ctx.generation_id
    hit = trace["hits"][0]
    assert e_en.id in hit["evidence_ids"]
    index = hit["contributions"][0]["input"]
    assert "pressure relief valve" in trace["queries"][trace["successful_inputs"][index]]
    assert len(bm25.seen_queries) >= 2
    assert any("pressure relief valve" in q for q in bm25.seen_queries)
    assert answer.usage.tool_calls == 1


def test_fuse_retrieval_results_rrf_boosts_consensus_hits() -> None:
    ctx = _ctx()
    ca = deterministic_id("rrf_c", "a")
    cb = deterministic_id("rrf_c", "b")
    cc = deterministic_id("rrf_c", "c")
    ea = deterministic_id("rrf_e", "a")
    eb = deterministic_id("rrf_e", "b")
    ec = deterministic_id("rrf_e", "c")
    r1 = RetrievalResult(
        context=ctx,
        hits=[
            RetrievalHit(chunk_id=ca, evidence_ids=[ea], score=1.0, channel="bm25", rank=1),
            RetrievalHit(chunk_id=cb, evidence_ids=[eb], score=0.8, channel="bm25", rank=2),
        ],
        usage=Usage(tool_calls=1),
    )
    r2 = RetrievalResult(
        context=ctx,
        hits=[
            RetrievalHit(chunk_id=cb, evidence_ids=[eb], score=0.9, channel="dense", rank=1),
            RetrievalHit(chunk_id=cc, evidence_ids=[ec], score=0.7, channel="dense", rank=2),
        ],
        usage=Usage(tool_calls=1),
    )
    fused = fuse_retrieval_results_rrf([r1, r2], context=ctx, top_k=3)
    assert [h.chunk_id for h in fused.hits] == [cb, ca, cc]
    assert [c["rank"] for c in fused.hits[0].contributions] == [2, 1]
    other = ctx.model_copy(update={"source_ids": []})
    with pytest.raises(KnowledgeWeaverError):
        fuse_retrieval_results_rrf([r1], context=other, top_k=3)


def test_repo_readme_and_html_evidence_boundaries() -> None:
    from knowledge_weaver.extraction.extractor import _is_python_source
    from knowledge_weaver.ingestion.parser import _html_specs
    from knowledge_weaver.ingestion.paths import is_supported_path
    from knowledge_weaver.models import SourceKind

    repo = SourceKind.python_repo
    assert is_supported_path(repo, "docs/ReadMe")
    assert not is_supported_path(repo, "docs/README.exe")
    assert not _is_python_source("repo", "README", {"repo": repo})
    specs = _html_specs(
        "<dl><dt>rollover</dt><dd>Wait 30 days</dd></dl>\n"
        "<table><tr><td>A</td><td hidden>secret</td><td>51</td></tr>"
        "<tr><td>B</td><td>12</td></tr></table>", "sample.html"
    )
    assert [spec.text for spec in specs] == ["rollover", "Wait 30 days", "A 51 B 12"]


def test_identifier_expansion_preserves_query_and_limits() -> None:
    query = "请解释 Pool.acquire() 的超时行为"
    assert expand_search_queries(query, max_queries=1) == [query]
    assert "Cache.get" in expand_search_queries("如何使用 Cache.get()？")[1]



def test_definition_context_retains_visible_term_and_exact_lines() -> None:
    from knowledge_weaver.ingestion.parser import _html_specs

    specs = _html_specs(
        "<h2>Pool</h2>\n<dl><dt>take()</dt>\n<dd>One item</dd></dl>\n<p>Other</p>",
        "library.html",
    )
    assert specs[2].text == "One item"
    assert specs[2].heading_path == ("Pool", "take()")
    assert specs[2].locator.line_start == 3
    assert specs[3].heading_path == ("Pool",)


def test_depth_is_bounded_and_does_not_shrink_explicit_requests() -> None:
    from knowledge_weaver.retrieval.hybrid import channel_depth

    assert channel_depth("foo", 14) == 14
    assert channel_depth("how does approval lead to token issuance?", 14) == 50
    assert channel_depth("how does approval lead to token issuance?", 80) == 80
    assert channel_depth("如何从一个设备建立会话然后再刷新已有会话", 14) == 50


def test_bridge_project_only_scoped_cited_ranks_and_no_body() -> None:
    from knowledge_weaver.api.bridge_events import build_completed_event

    hit = {"rank": 2, "neighbors": ["ev", "unrelated"], "text": "private",
           "contributions": [{"channel": "dense", "rank": 24}]}
    trace = [{"tool_call": {"name": "hybrid"},
              "retrieval": {"generation_id": "g", "hits": [hit]}}]
    answer = {"claims": [{"text": "ok", "evidence_ids": ["ev"]}],
              "context": {"generation_id": "g", "source_ids": ["s"]}}
    for source, gen in [("s", "g"), ("s", "old"), ("other", "g")]:
        result = build_completed_event(
            task_id="task", trace_id="trace", command_message_id="cmd",
            investigation={"answer": answer, "trace": trace},
            evidences={"ev": {"evidence_id": "ev", "generation_id": gen, "source_id": source}},
            source_metadata_by_id={"s": {}, "other": {}},
        )["resultDraft"]
        row = result["toolTraces"][0]
        assert "private" not in str(row) and "unrelated" not in str(row)
        if source == "s" and gen == "g":
            item, = row["retrievalCandidates"]
            assert item["referenceId"] == result["references"][0]["id"]
            assert item["neighbor"] and item["channels"] == {"dense": 24}
        else:
            assert "retrievalCandidates" not in row


def test_plain_text_rfc_section_heading_anchors_preserve_lines() -> None:
    from knowledge_weaver.ingestion.parser import _plain_text_specs

    sample_rfc = (
        "Table of Contents\n"
        "   1.3.1. Authorization Code ........................................ 8\n\n"
        "1. Introduction\n\n"
        "1.3. Authorization Grant\n\n"
        "1.3.1. Authorization Code\n\n"
        "   Because the resource owner only authenticates with the\n"
        "   authorization server, credentials are never shared.\n\n"
        "Hardt                       Standards Track                     [Page 8]\n"
        "\x0c\n"
        "RFC 6749                        OAuth 2.0                   October 2012\n\n"
        "4.1. Authorization Code Grant\n\n"
        "   Step C redirects the user-agent back to the client.\n"
    )
    specs = _plain_text_specs(sample_rfc, "rfc6749.txt")
    # Body paragraph under 1.3.1 must carry hierarchical section heading_path & exact line numbers
    body = next(s for s, _off in specs if "credentials are never shared" in s.text)
    assert body.heading_path == (
        "1. Introduction",
        "1.3. Authorization Grant",
        "1.3.1. Authorization Code",
    )
    assert body.locator.line_start == 10
    assert body.locator.line_end == 11
    # Section 4.1 pops 1.x stack cleanly
    step_c = next(s for s, _off in specs if "Step C redirects" in s.text)
    assert step_c.heading_path == ("4.1. Authorization Code Grant",)
    # Page footer / header lines are excluded from blocks
    assert all("[Page 8]" not in s.text for s, _off in specs)


def test_preserve_channel_elites_prevents_tail_crowding_out() -> None:
    from knowledge_weaver.retrieval.hybrid import _preserve_channel_elites
    from knowledge_weaver.retrieval.rrf import reciprocal_rank_fusion

    d1_id = deterministic_id("elite_c", "dense_1")
    b1_id = deterministic_id("elite_c", "bm25_1")
    dense_elite = RetrievalHit(
        chunk_id=d1_id,
        evidence_ids=[deterministic_id("elite_e", "dense_1")],
        score=0.95,
        channel="dense",
        rank=1,
    )
    bm25_elite = RetrievalHit(
        chunk_id=b1_id,
        evidence_ids=[deterministic_id("elite_e", "bm25_1")],
        score=15.0,
        channel="bm25",
        rank=1,
    )
    noise_ids = [deterministic_id("elite_c", f"noise_{i}") for i in range(15)]
    bm25_hits = [bm25_elite] + [
        RetrievalHit(
            chunk_id=noise_ids[i],
            evidence_ids=[deterministic_id("elite_e", f"noise_{i}")],
            score=1.0,
            channel="bm25",
            rank=i + 10,
        )
        for i in range(15)
    ]
    dense_hits = [dense_elite] + [
        RetrievalHit(
            chunk_id=noise_ids[i],
            evidence_ids=[deterministic_id("elite_e", f"noise_{i}")],
            score=0.5,
            channel="dense",
            rank=i + 10,
        )
        for i in range(15)
    ]
    ch_hits = {"bm25": bm25_hits, "dense": dense_hits}
    fused = reciprocal_rank_fusion(ch_hits)
    # Without elite preservation, flat RRF pushes dense_1 and bm25_1 below top 10!
    assert d1_id not in [h.chunk_id for h in fused[:10]]
    assert b1_id not in [h.chunk_id for h in fused[:10]]
    # With elite preservation, both #1 elites are guaranteed inside top 10!
    preserved = _preserve_channel_elites(fused, ch_hits, limit=10)
    preserved_ids = [h.chunk_id for h in preserved]
    assert len(preserved_ids) == 10
    assert d1_id in preserved_ids and b1_id in preserved_ids


def test_compound_query_decomposition_splits_comparative_and_cross_source() -> None:
    comp = expand_search_queries(
        "How does the GOAWAY stream boundary indicate possible processing in HTTP/2 versus HTTP/3?",
        max_queries=3,
    )
    assert len(comp) == 3
    assert "HTTP/2" in comp[1] and "HTTP/3" not in comp[1]
    assert "HTTP/3" in comp[2] and "HTTP/2" not in comp[2]

    zh_comp = expand_search_queries(
        "根据 PEP 3156，谁负责控制事件循环实现的选择，Uvicorn 又在其配置中接入了哪些命名的事件循环工厂？",
        max_queries=4,
    )
    assert len(zh_comp) >= 3
    assert any("event loop" in q for q in zh_comp)
    assert any("Uvicorn" in q for q in zh_comp[1:])



def test_spec_grouping_preserves_coordinates_and_separates_sections() -> None:
    from knowledge_weaver.ingestion.parser import _html_specs, _plain_text_specs

    sample = "1. First\n\nAlpha rule\n\nException here\n\n2. Second\n\nOther\n"
    specs = _plain_text_specs(sample, "sample.txt")
    body, offset = next((b, off) for b, off in specs if "Alpha" in b.text)
    assert (body.locator.line_start, body.locator.line_end) == (3, 5)
    assert sample[offset:offset + len(body.text)] == body.text
    assert "Exception" in body.text and "Other" not in body.text
    html = "<h2>Rules</h2>\n<p>" + "Rule " * 15 + "</p>\n<p>Exception.</p>\n<h2>Next</h2>\n<p>Other</p>"
    blocks = _html_specs(html, "rules.html")
    assert blocks[1].text.endswith("Exception.")
    assert blocks[1].locator.line_end == 3 and blocks[-1].heading_path == ("Next",)


def test_query_does_not_fan_out_for_punctuation_only() -> None:
    assert expand_search_queries("如何查看当前配置？") == ["如何查看当前配置？"]


@pytest.mark.asyncio
async def test_rerank_keeps_hybrid_core_without_changing_top_or_fabricating_scores() -> None:
    ctx = _ctx()
    pairs = [_chunk_and_ev(f"Rule {i}." * 100, heading_path=["Rules"], line=i + 1) for i in range(14)]
    store = _FakeStore({c.id: c for c, _ in pairs}, {e.id: e for _, e in pairs})
    hits = [
        RetrievalHit(chunk_id=c.id, evidence_ids=[e.id], score=0.9, channel="hybrid", rank=i + 1)
        for i, (c, e) in enumerate(pairs)
    ]

    class Reverse:
        async def post_json(self, _url, payload, *_args, **_kwargs):
            assert len(payload["documents"][-1]) <= 520
            return {"results": [{"index": i, "relevance_score": i / 14} for i in reversed(range(14))]}

    reranker = LocalLlamaReranker(
        LocalLlamaRerankProfile(endpoint_url="http://127.0.0.1:18639/v1/rerank", graceful_fallback=False),
        BudgetLedger(_budget(ctx)),
        StoreContextualChunkTextResolver(store),
        transport=Reverse(),
    )
    ranked = await reranker.rerank("rules", hits, ctx, limit=10)
    assert ranked[0].chunk_id == hits[-1].chunk_id
    assert len({h.chunk_id for h in ranked}) == 10
    scores = {h.chunk_id: h.rerank_score for h in ranked}
    for i in range(5):
        assert scores[hits[i].chunk_id] == pytest.approx(i / 14)
