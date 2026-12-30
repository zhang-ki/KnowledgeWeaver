"""Regression tests for fixes derived from live browser walkthrough feedback:
1. LocalQwenEmbeddingProvider(count_as_llm_call=False) does not consume chat max_llm_calls.
2. AgentServiceImpl reserves the final LLM call for grounded synthesis when evidence is gathered.
3. PostgresWorkspaceReader resolves single-file display_name fallback when KW stages document.pdf.
4. MQ bridge _execute_delivery publishes RESOURCE_SYNC_FAILED for rejected FILE uploads before DLQ nack.
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator, Mapping
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from typing import Any
from uuid import uuid4

import pytest

from knowledge_weaver.agent import AgentServiceImpl
from knowledge_weaver.api.mq_bridge import (
    CONTRACT_VERSION,
    ResourceSyncError,
    _execute_delivery,
)
from knowledge_weaver.core.budget import BudgetLedger
from knowledge_weaver.core.ids import deterministic_id, sha256_text
from knowledge_weaver.models import (
    AnswerStatus,
    Budget,
    Chunk,
    ChunkSpan,
    Evidence,
    InvestigationRequest,
    LLMRequest,
    LLMResult,
    MarkdownLocator,
    ModelTokenUsage,
    PdfLocator,
    PolicyKind,
    Query,
    QueryContext,
    RetrievalHit,
    RetrievalQuery,
    RetrievalResult,
    SubQuestion,
    Usage,
)
from knowledge_weaver.providers.embedding import LocalQwenEmbeddingProvider
from knowledge_weaver.providers.profiles import LocalQwenProfile
from knowledge_weaver.providers.tool_calling import ToolCall, ToolChatRequest, ToolChatResult
from knowledge_weaver.tools.workspace_reader import PostgresWorkspaceReader


def _ctx() -> QueryContext:
    now = datetime.now(UTC)
    return QueryContext(
        corpus_id=deterministic_id("fb_corpus", "c1"),
        generation_id=deterministic_id("fb_gen", "g1"),
        request_id=deterministic_id("fb_req", now.isoformat()),
        deadline_utc=now + timedelta(seconds=60),
    )


def _chunk_and_ev(text: str, *, path: str = "functions.py", line: int = 10) -> tuple[Chunk, Evidence]:
    cid = deterministic_id("fb_chunk", {"text": text, "path": path, "line": line})
    did = deterministic_id("fb_doc", path)
    locator = MarkdownLocator(path=path, line_start=line, line_end=line + 2)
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
        heading_path=[],
        qualname="Softmax.forward",
        structure_type="code",
        chunker_fingerprint="fb-test-v1",
    )
    ev = Evidence(
        id=deterministic_id("fb_ev", {"cid": cid, "line": line}),
        chunk_id=cid,
        start=0,
        end=len(text),
        quote=text,
        locator=locator,
        provenance_id=deterministic_id("fb_prov", cid),
    )
    return chunk, ev


class _FakeTransport:
    async def post_json(
        self,
        url: str,
        payload: Mapping[str, Any],
        headers: Mapping[str, str],
        *,
        timeout_seconds: float,
        local_only: bool = False,
    ) -> dict[str, Any]:
        assert local_only is True
        inputs = payload.get("input") or []
        return {
            "model": payload.get("model", "Qwen3-Embedding-0.6B"),
            "data": [
                {"index": idx, "embedding": [0.25, 0.75, 0.0, 0.0]} for idx in range(len(inputs))
            ],
        }


@pytest.mark.asyncio
async def test_local_embedding_provider_can_skip_chat_llm_call_budget() -> None:
    ctx = _ctx()
    budget = Budget(
        max_steps=6,
        max_tool_calls=6,
        max_llm_calls=2,
        max_total_tokens=16_000,
        deadline_utc=ctx.deadline_utc,
        max_graph_edges=100,
    )
    ledger = BudgetLedger(budget)

    profile = LocalQwenProfile(
        endpoint_url="http://127.0.0.1:18638/v1/embeddings",
        model="Qwen3-Embedding-0.6B",
        dimensions=4,
        count_as_llm_call=False,
    )
    provider = LocalQwenEmbeddingProvider(profile, ledger, transport=_FakeTransport())

    batch = await provider.embed(["softmax forward", "softmax backward"], mode="query")
    assert len(batch.vectors) == 2
    assert (await ledger.snapshot()).llm_calls == 0

    # Default count_as_llm_call=True still increments llm_calls for B00 compatibility
    default_profile = LocalQwenProfile(
        endpoint_url="http://127.0.0.1:18638/v1/embeddings",
        model="Qwen3-Embedding-0.6B",
        dimensions=4,
    )
    default_provider = LocalQwenEmbeddingProvider(
        default_profile, ledger, transport=_FakeTransport()
    )
    await default_provider.embed(["softmax"], mode="query")
    assert (await ledger.snapshot()).llm_calls == 1


@pytest.mark.asyncio
async def test_agent_reserves_final_llm_call_for_synthesis_instead_of_returning_insufficient() -> None:
    from knowledge_weaver.models import CitationCheck, Language

    ctx = _ctx()
    chunk, ev = _chunk_and_ev("def forward(self, x): return exp(x) / sum(exp(x))")

    class _FakeStore:
        async def get_evidence(self, ids: list[str], context: QueryContext) -> list[Evidence]:
            del context
            return [ev for eid in ids if eid == ev.id]

        async def get_chunks(self, ids: list[str], context: QueryContext) -> list[Chunk]:
            del context
            return [chunk for cid in ids if cid == chunk.id]

        async def get_chunk_evidence(self, ids: list[str], context: QueryContext) -> list[Evidence]:
            del context
            return [ev] if chunk.id in ids else []

        async def validate_citations(
            self, evidence_ids: list[str], context: QueryContext
        ) -> CitationCheck:
            del context
            valid = [eid for eid in evidence_ids if eid == ev.id]
            return CitationCheck(valid_ids=valid, invalid=[])

    class _FakeRetriever:
        async def retrieve(self, query: RetrievalQuery) -> RetrievalResult:
            return RetrievalResult(
                context=query.context,
                hits=[
                    RetrievalHit(
                        chunk_id=chunk.id,
                        evidence_ids=[ev.id],
                        score=0.95,
                        channel="dense",
                        rank=1,
                    )
                ],
                usage=Usage(tool_calls=1),
            )

    class _LoopingToolLLM:
        def __init__(self) -> None:
            self.seen_tool_choices: list[str] = []

        async def generate(self, request: LLMRequest) -> LLMResult:
            del request
            return LLMResult(
                text="{}",
                usage=Usage(
                    llm_calls=1,
                    token_usage=ModelTokenUsage(input_tokens=10, output_tokens=5),
                ),
            )

        async def generate_tool_turn(self, request: ToolChatRequest) -> ToolChatResult:
            self.seen_tool_choices.append(request.tool_choice)
            if request.tool_choice == "none":
                parsed = {
                    "status": "answered",
                    "claims": [
                        {
                            "text": "Softmax.forward computes exp(x) / sum(exp(x)).",
                            "evidence_ids": [ev.id],
                        }
                    ],
                    "unanswered": [],
                }
                content = json.dumps(parsed)
                return ToolChatResult(
                    tool_calls=[],
                    content=content,
                    parsed_json=parsed,
                    assistant_message={"role": "assistant", "content": content},
                    finish_reason="stop",
                    usage=ModelTokenUsage(input_tokens=40, output_tokens=20),
                    provider_request_id="req-final",
                    model="fake-tool-llm",
                    revision="v1",
                )
            # Always keep trying to call dense unless forced to synthesize with tool_choice="none".
            call_id = f"call_{len(self.seen_tool_choices)}"
            args = {"query": f"Softmax forward pass {len(self.seen_tool_choices)}"}
            raw_args = json.dumps(args)
            return ToolChatResult(
                tool_calls=[
                    ToolCall(
                        id=call_id,
                        name="dense",
                        arguments_raw=raw_args,
                        arguments=args,
                    )
                ],
                content=None,
                parsed_json=None,
                assistant_message={
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": call_id,
                            "type": "function",
                            "function": {"name": "dense", "arguments": raw_args},
                        }
                    ],
                },
                finish_reason="tool_calls",
                usage=ModelTokenUsage(input_tokens=30, output_tokens=10),
                provider_request_id=f"req-{call_id}",
                model="fake-tool-llm",
                revision="v1",
            )

    llm = _LoopingToolLLM()
    retriever = _FakeRetriever()
    service = AgentServiceImpl(
        _FakeStore(),  # type: ignore[arg-type]
        {
            "bm25": retriever,
            "dense": retriever,
            "symbol": retriever,
            "entity": retriever,
            "graph": retriever,
        },
        llm,
        enable_intent_recognition=False,
    )
    budget = Budget(
        max_steps=6,
        max_tool_calls=8,
        max_llm_calls=3,  # Tight budget: 2 tool turns + MUST reserve 3rd call for final synthesis!
        max_total_tokens=32_000,
        deadline_utc=ctx.deadline_utc,
        max_graph_edges=100,
    )
    qid = deterministic_id("fb_q", "softmax")
    req = InvestigationRequest(
        query=Query(
            id=qid,
            text="请整理 Softmax 学习指南",
            context=ctx,
            subquestions=[
                SubQuestion(id=deterministic_id("fb_sub", qid), text="请整理 Softmax 学习指南")
            ],
        ),
        context=ctx,
        policy=PolicyKind.llm,
        budget=budget,
        language=Language.zh,
    )

    answer = await service.investigate(req)
    assert answer.status == AnswerStatus.answered
    assert len(answer.claims) == 1
    assert ev.id in answer.claims[0].evidence_ids
    assert "none" in llm.seen_tool_choices


@pytest.mark.asyncio
async def test_workspace_reader_falls_back_to_source_display_name_for_staged_pdf() -> None:
    ctx = _ctx()
    src_id = deterministic_id("fb_src", "pdf")
    doc_id = deterministic_id("fb_doc_pdf", "document.pdf")
    locator = PdfLocator(page=1, block=0)
    chunk = Chunk(
        id=deterministic_id("fb_pdf_chunk", "p1"),
        document_id=doc_id,
        is_leaf=True,
        text="第一章 计算机网络概述",
        text_hash=sha256_text("第一章 计算机网络概述"),
        spans=[
            ChunkSpan(
                chunk_start=0,
                chunk_end=11,
                document_start=0,
                document_end=11,
                locator=locator,
            )
        ],
        heading_path=["第一章 计算机网络概述"],
        structure_type="paragraph",
        chunker_fingerprint="pdf-v1",
    )
    ev = Evidence(
        id=deterministic_id("fb_pdf_ev", "p1"),
        chunk_id=chunk.id,
        start=0,
        end=len("第一章 计算机网络概述"),
        quote="第一章 计算机网络概述",
        locator=locator,
        provenance_id=deterministic_id("fb_pdf_prov", chunk.id),
    )

    doc_row = SimpleNamespace(
        id=doc_id,
        source_id=src_id,
        relative_path="document.pdf",
        raw_hash="a" * 64,
        parser_fingerprint="pdf-parser-v1",
        normalized_text="第一章 计算机网络概述",
        blocks=[],
        warnings=[],
    )
    src_row = SimpleNamespace(
        id=src_id,
        corpus_id=ctx.corpus_id,
        display_name="计网笔记.pdf",
        kind="pdf",
        deleted_at=None,
    )
    chunk_row = SimpleNamespace(
        id=chunk.id,
        document_id=doc_id,
        payload=chunk.model_dump(mode="json"),
    )
    ev_row = SimpleNamespace(
        id=ev.id,
        chunk_id=chunk.id,
        payload=ev.model_dump(mode="json"),
    )

    class _FakeScalarResult:
        def __init__(self, items: list[Any]) -> None:
            self._items = items

        def all(self) -> list[Any]:
            return list(self._items)

    class _FakeSession:
        def __init__(self) -> None:
            self._call = 0

        async def scalars(self, _stmt: Any) -> _FakeScalarResult:
            self._call += 1
            if self._call == 1:
                return _FakeScalarResult([doc_row])
            if self._call == 2:
                return _FakeScalarResult([src_row])
            if self._call == 3:
                return _FakeScalarResult([chunk_row])
            if self._call == 4:
                return _FakeScalarResult([ev_row])
            return _FakeScalarResult([])

        async def execute(self, _stmt: Any) -> _FakeScalarResult:
            return _FakeScalarResult([])

    class _FakeDatabase:
        @asynccontextmanager
        async def session(self) -> AsyncIterator[_FakeSession]:
            yield _FakeSession()

    reader = PostgresWorkspaceReader(_FakeDatabase())  # type: ignore[arg-type]
    bundles = await reader.load_documents(ctx, source_id=src_id, path="计网笔记.pdf")
    assert len(bundles) == 1
    assert bundles[0].document.relative_path == "document.pdf"
    assert bundles[0].source_name == "计网笔记.pdf"
    assert len(bundles[0].chunks) == 1
    assert len(bundles[0].evidences) == 1


def test_mq_bridge_emits_resource_sync_failed_for_rejected_file_upload_on_403() -> None:
    space_id = str(uuid4())
    resource_id = str(uuid4())
    version_id = str(uuid4())
    kb_id = str(uuid4())
    msg_id = str(uuid4())
    trace_id = f"tr-{uuid4().hex[:8]}"

    envelope = {
        "contractVersion": CONTRACT_VERSION,
        "messageId": msg_id,
        "taskId": resource_id,
        "traceId": trace_id,
        "logicalType": "RESOURCE_UPLOADED",
        "spaceId": space_id,
        "opaquePayloadJson": json.dumps(
            {
                "resourceId": resource_id,
                "resourceVersionId": version_id,
                "knowledgeBaseId": kb_id,
                "displayName": "Skydive-version-test-v1.md",
                "fileName": "Skydive-version-test-v1.md",
                "mediaType": "text/markdown",
                "sizeBytes": 39,
                "checksumSha256": "b" * 64,
                "contentFetchPath": f"/api/v1/internal/spaces/{space_id}/resources/{resource_id}/versions/{version_id}/content",
            }
        ),
    }
    body = json.dumps(envelope).encode("utf-8")

    class _FailingBridge:
        def __init__(self) -> None:
            self.source_map = SimpleNamespace(
                source_ids_for_resource=lambda *, corpus_id, resource_id: []
            )

        def process_command(self, *_args: Any, **_kwargs: Any) -> None:
            raise ResourceSyncError(
                f"Failed to fetch resource {resource_id} from internal endpoint: HTTPStatusError(403)"
            )

    published: list[tuple[str, dict[str, Any]]] = []
    nacked: list[tuple[int, bool]] = []

    class _FakeChannel:
        is_open = True

        def basic_publish(
            self,
            *,
            exchange: str,
            routing_key: str,
            body: bytes,
            properties: Any,
            mandatory: bool = False,
        ) -> None:
            del exchange, properties, mandatory
            published.append((routing_key, json.loads(body.decode("utf-8"))))

        def basic_ack(self, delivery_tag: int) -> None:
            raise AssertionError("Should not ack rejected sync command")

        def basic_nack(self, delivery_tag: int, *, requeue: bool) -> None:
            nacked.append((delivery_tag, requeue))

    class _FakeConnection:
        is_closed = False
        is_open = True

        def add_callback_threadsafe(self, cb: Any) -> None:
            cb()

    _execute_delivery(
        bridge=_FailingBridge(),  # type: ignore[arg-type]
        connection=_FakeConnection(),
        channel=_FakeChannel(),
        delivery_tag=42,
        body=body,
        exchange="knowsphere.agent.exchange",
        publish_properties_factory=lambda _ev: None,
    )

    assert nacked == [(42, False)]
    assert len(published) == 1
    rk, event = published[0]
    assert rk == "kw.event.resource.synced"
    assert event["kind"] == "RESOURCE_SYNC_FAILED"
    assert event["resourceId"] == resource_id
    assert event["errorCode"] == "SYNC_AUTH_FAILED"
    assert "内部同步鉴权失败" in event["errorMessage"]
