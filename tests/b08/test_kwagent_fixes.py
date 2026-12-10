"""Targeted regressions for kwagent/provider/index fixes exposed on DashScope DeepSeek Flash."""

from __future__ import annotations

import asyncio
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
from uuid import uuid4

import httpx
import pytest
from pydantic import SecretStr

from knowledge_weaver.agent import AgentServiceImpl, StructuredEvidenceVerifier
from knowledge_weaver.core.budget import BudgetLedger
from knowledge_weaver.core.config import RemoteUseApproval, RuntimeSettings
from knowledge_weaver.core.errors import ErrorCode, ProviderUnavailable
from knowledge_weaver.core.ids import deterministic_id, sha256_text
from knowledge_weaver.indexing.symbol import EntityIndex, SymbolIndex
from knowledge_weaver.models import (
    AnswerStatus,
    Budget,
    Chunk,
    ChunkSpan,
    CitationCheck,
    CountKind,
    Evidence,
    IndexChannel,
    IndexQuery,
    InvestigationRequest,
    Language,
    LLMRequest,
    LLMResult,
    ModelTokenUsage,
    PolicyKind,
    Query,
    QueryContext,
    RetrievalHit,
    RetrievalQuery,
    RetrievalResult,
    SubQuestion,
    Usage,
    VerifyRequest,
)
from knowledge_weaver.providers import CloudGenerationProvider, OpenAIChatProfile
from knowledge_weaver.providers._common import StructuredResponseInvalid
from knowledge_weaver.providers.http import HttpxJsonTransport

_APPROVAL = RemoteUseApproval(
    external_data_approved=True,
    budget_approved=True,
    calls_explicitly_enabled=True,
)
_ONLINE = RuntimeSettings(allow_remote=True, model_offline=False)


def _run_pure_async(coroutine: Any) -> Any:
    try:
        coroutine.send(None)
    except StopIteration as completed:
        return completed.value
    raise AssertionError("local operation unexpectedly awaited I/O")


def _ledger() -> BudgetLedger:
    return BudgetLedger(
        Budget(
            deadline_utc=datetime.now(UTC) + timedelta(minutes=5),
            max_llm_calls=6,
            max_total_tokens=4000,
        )
    )


def _llm_request() -> LLMRequest:
    return LLMRequest(
        system_instruction="Return a JSON object.",
        untrusted_context="synthetic input",
        response_schema={
            "type": "object",
            "properties": {"ok": {"type": "boolean"}},
            "required": ["ok"],
            "additionalProperties": False,
        },
        max_output_tokens=64,
        timeout_seconds=2,
    )


@pytest.mark.asyncio
async def test_dashscope_disables_thinking_by_default_and_injects_json_schema() -> None:
    captured_payloads: list[dict[str, Any]] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        captured_payloads.append(json.loads(request.content))
        return httpx.Response(
            200,
            json={
                "id": "req-1",
                "model": "deepseek-v4.1-flash",
                "choices": [{"message": {"content": '{"ok": true}'}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 20, "completion_tokens": 5, "total_tokens": 25},
            },
        )

    profile = OpenAIChatProfile.from_environment(
        {
            "KW_LLM_BASE_URL": "https://dashscope.aliyuncs.com/compatible-mode/v1",
            "KW_LLM_MODEL": "deepseek-v4.1-flash",
            "KW_LLM_API_KEY": "fixture-secret",
        }
    )
    assert profile.disable_thinking is None

    override_false = OpenAIChatProfile.from_environment(
        {
            "KW_LLM_BASE_URL": "https://dashscope.aliyuncs.com/compatible-mode/v1",
            "KW_LLM_MODEL": "deepseek-v4.1-flash",
            "KW_LLM_API_KEY": "fixture-secret",
            "KW_LLM_DISABLE_THINKING": "false",
        }
    )
    assert override_false.disable_thinking is False

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    try:
        provider = CloudGenerationProvider(
            profile,
            _APPROVAL,
            _ledger(),
            settings=_ONLINE,
            transport=HttpxJsonTransport(client),
        )
        result = await provider.generate(_llm_request())
        assert result.parsed_json == {"ok": True}
        assert captured_payloads[0]["enable_thinking"] is False
        assert "Required JSON Schema" in captured_payloads[0]["messages"][0]["content"]

        provider_unmodified = CloudGenerationProvider(
            override_false,
            _APPROVAL,
            _ledger(),
            settings=_ONLINE,
            transport=HttpxJsonTransport(client),
        )
        await provider_unmodified.generate(_llm_request())
        assert "enable_thinking" not in captured_payloads[1]
    finally:
        await client.aclose()


@pytest.mark.asyncio
async def test_reasoning_exhausted_raises_structured_diagnostic() -> None:
    async def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "id": "req-2",
                "model": "deepseek-v4.1-flash",
                "choices": [
                    {
                        "message": {"content": "", "reasoning_content": "step by step..."},
                        "finish_reason": "length",
                    }
                ],
                "usage": {"prompt_tokens": 20, "completion_tokens": 64, "total_tokens": 84},
            },
        )

    profile = OpenAIChatProfile(
        endpoint_url="https://provider.example/v1/chat/completions",
        model="deepseek-v4.1-flash",
        api_key=SecretStr("fixture-secret"),
        disable_thinking=False,
        max_attempts=1,
    )
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    try:
        provider = CloudGenerationProvider(
            profile,
            _APPROVAL,
            _ledger(),
            settings=_ONLINE,
            transport=HttpxJsonTransport(client),
        )
        with pytest.raises(StructuredResponseInvalid) as raised:
            await provider.generate(_llm_request())
        assert raised.value.response_diagnostic["reasoning_exhausted"] is True
    finally:
        await client.aclose()


def test_symbol_and_entity_index_match_qualified_suffix_and_nl_queries() -> None:
    with TemporaryDirectory(prefix="kwb08-sym-", dir=Path.cwd()) as directory:
        root = Path(directory)
        corpus, generation = str(uuid4()), str(uuid4())
        source_py, source_other = str(uuid4()), str(uuid4())
        chunk_validate, chunk_badge, chunk_other = str(uuid4()), str(uuid4()), str(uuid4())
        ctx_py = QueryContext(
            corpus_id=corpus,
            generation_id=generation,
            request_id=str(uuid4()),
            deadline_utc=datetime.now(UTC),
            source_ids=[source_py],
        )

        symbol = SymbolIndex(root)
        symbol.build(
            corpus,
            generation,
            [
                {
                    "chunk_id": chunk_validate,
                    "source_id": source_py,
                    "name": "py_mod.pipeline.validate_prefix",
                },
                {
                    "chunk_id": chunk_badge,
                    "source_id": source_py,
                    "name": "py_mod.pipeline.issue_badge",
                },
                {
                    "chunk_id": chunk_other,
                    "source_id": source_other,
                    "name": "other.validate_prefix",
                },
            ],
        )
        exact_suffix = _run_pure_async(
            symbol.search(
                IndexQuery(
                    channel=IndexChannel.symbol, context=ctx_py, text="validate_prefix", top_k=5
                )
            )
        )
        assert [item.chunk_id for item in exact_suffix] == [chunk_validate]

        nl_hits = _run_pure_async(
            symbol.search(
                IndexQuery(
                    channel=IndexChannel.symbol,
                    context=ctx_py,
                    text="What does validate_prefix check and what does issue_badge return?",
                    top_k=5,
                )
            )
        )
        assert {item.chunk_id for item in nl_hits} == {chunk_validate, chunk_badge}

        entity = EntityIndex(root)
        entity.build(
            corpus,
            generation,
            [
                {
                    "chunk_id": chunk_validate,
                    "source_id": source_py,
                    "entity_id": str(uuid4()),
                    "canonical_name": "py_mod.pipeline.validate_prefix",
                    "namespace": "py_mod",
                    "identity_key": "validate_prefix",
                    "aliases": [],
                }
            ],
        )
        entity_hits = _run_pure_async(
            entity.search(
                IndexQuery(
                    channel=IndexChannel.entity,
                    context=ctx_py,
                    text="What does validate_prefix check?",
                    top_k=5,
                )
            )
        )
        assert [item.chunk_id for item in entity_hits] == [chunk_validate]


@pytest.mark.asyncio
async def test_agent_rejects_non_tool_provider_and_records_channel_fault_in_tool_trace() -> None:
    from knowledge_weaver.providers.tool_calling import (
        ToolCall,
        ToolChatRequest,
        ToolChatResult,
    )

    now = datetime.now(UTC)
    context = QueryContext(
        corpus_id=deterministic_id("b08_corpus", "1"),
        generation_id=deterministic_id("b08_gen", "1"),
        request_id=deterministic_id("b08_req", "1"),
        deadline_utc=now + timedelta(seconds=30),
    )
    text = "The validate_prefix function checks prefix kw_."
    chunk_id = deterministic_id("b08_chunk", text)
    doc_id = deterministic_id("b08_doc", text)
    prov_id = deterministic_id("b08_prov", text)
    locator = {"kind": "markdown", "path": "policy.md", "line_start": 1, "line_end": 1}
    chunk = Chunk(
        id=chunk_id,
        document_id=doc_id,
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
        structure_type="paragraph",
        chunker_fingerprint="b08-fixture-v1",
    )
    evidence = Evidence(
        id=deterministic_id("b08_ev", text),
        chunk_id=chunk_id,
        start=0,
        end=len(text),
        quote=text,
        locator=locator,
        provenance_id=prov_id,
    )

    class _Store:
        async def get_chunks(self, ids: list[str], _context: QueryContext) -> list[Chunk]:
            return [chunk] if chunk_id in ids else []

        async def get_evidence(self, ids: list[str], _context: QueryContext) -> list[Evidence]:
            return [evidence] if evidence.id in ids else []

        async def get_chunk_evidence(
            self, ids: list[str], _context: QueryContext
        ) -> list[Evidence]:
            return [evidence] if chunk_id in ids else []

        async def validate_citations(self, ids: list[str], _context: QueryContext) -> CitationCheck:
            return CitationCheck(valid_ids=[i for i in ids if i == evidence.id], invalid=[])

    class _Retriever:
        def __init__(self, channel: str, *, fail: bool = False) -> None:
            self.channel = channel
            self.fail = fail

        async def retrieve(self, query: RetrievalQuery) -> RetrievalResult:
            if self.fail:
                raise ProviderUnavailable(
                    "dense channel offline", category="network_error", retryable=True
                )
            return RetrievalResult(
                context=query.context,
                hits=[
                    RetrievalHit(
                        chunk_id=chunk_id,
                        evidence_ids=[evidence.id],
                        score=1.0,
                        channel=self.channel,
                        rank=1,
                    )
                ],
                usage=Usage(tool_calls=1, count_kind=CountKind.exact),
            )

    class _NonToolProvider:
        async def generate(self, _request: LLMRequest) -> LLMResult:
            return LLMResult(
                parsed_json={"status": "insufficient", "claims": [], "unanswered": ["q"]},
                usage=ModelTokenUsage(input_tokens=10, output_tokens=5, count_kind=CountKind.exact),
                model="fixture",
                revision="1",
            )

    query_id = deterministic_id("b08_q", "1")
    request = InvestigationRequest(
        query=Query(
            id=query_id,
            text="What does validate_prefix check?",
            context=context,
            subquestions=[
                SubQuestion(
                    id=deterministic_id("b08_sq", "1"), text="What does validate_prefix check?"
                )
            ],
        ),
        context=context,
        budget=Budget(
            max_steps=2,
            max_tool_calls=4,
            max_llm_calls=4,
            max_total_tokens=4000,
            deadline_utc=context.deadline_utc,
            max_graph_edges=50,
        ),
        policy=PolicyKind.llm,
        language=Language.en,
    )

    non_tool_service = AgentServiceImpl(
        _Store(),
        {name: _Retriever(name) for name in ("bm25", "dense", "symbol", "entity", "graph")},
        _NonToolProvider(),
    )
    with pytest.raises(ProviderUnavailable) as exc_info:
        await non_tool_service.investigate(request)
    assert exc_info.value.category == "tool_calling_unsupported"

    class _RecoveringToolProvider:
        def __init__(self) -> None:
            self.turn = 0

        async def generate(self, _request: LLMRequest) -> LLMResult:
            raise AssertionError("generate should not be used for native tool turns")

        async def generate_tool_turn(self, req: ToolChatRequest) -> ToolChatResult:
            self.turn += 1
            if self.turn == 1:
                tc = ToolCall(
                    id="call_dense_1",
                    name="dense",
                    arguments_raw='{"query":"validate_prefix"}',
                    arguments={"query": "validate_prefix"},
                )
                return ToolChatResult(
                    tool_calls=[tc],
                    content="",
                    parsed_json=None,
                    assistant_message={
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": tc.id,
                                "type": "function",
                                "function": {"name": tc.name, "arguments": tc.arguments_raw},
                            }
                        ],
                    },
                    finish_reason="tool_calls",
                    usage=ModelTokenUsage(
                        input_tokens=12, output_tokens=6, count_kind=CountKind.exact
                    ),
                    provider_request_id="r1",
                    model="fixture",
                    revision="1",
                )
            if self.turn == 2:
                assert req.messages[-1]["role"] == "tool"
                assert req.messages[-1]["tool_call_id"] == "call_dense_1"
                tc = ToolCall(
                    id="call_bm25_2",
                    name="bm25",
                    arguments_raw='{"query":"validate_prefix"}',
                    arguments={"query": "validate_prefix"},
                )
                return ToolChatResult(
                    tool_calls=[tc],
                    content="",
                    parsed_json=None,
                    assistant_message={
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": tc.id,
                                "type": "function",
                                "function": {"name": tc.name, "arguments": tc.arguments_raw},
                            }
                        ],
                    },
                    finish_reason="tool_calls",
                    usage=ModelTokenUsage(
                        input_tokens=16, output_tokens=6, count_kind=CountKind.exact
                    ),
                    provider_request_id="r2",
                    model="fixture",
                    revision="1",
                )
            final = {
                "status": "answered",
                "claims": [
                    {
                        "text": "validate_prefix checks prefix kw_.",
                        "evidence_ids": [evidence.id],
                        "relation_ids": [],
                    }
                ],
                "unanswered": [],
            }
            return ToolChatResult(
                tool_calls=[],
                content=json.dumps(final),
                parsed_json=final,
                assistant_message={"role": "assistant", "content": json.dumps(final)},
                finish_reason="stop",
                usage=ModelTokenUsage(
                    input_tokens=20, output_tokens=12, count_kind=CountKind.exact
                ),
                provider_request_id="r3",
                model="fixture",
                revision="1",
            )

    trace_entries: list[dict[str, Any]] = []
    retrievers = {
        name: _Retriever(name, fail=(name == "dense"))
        for name in ("bm25", "dense", "symbol", "entity", "graph")
    }
    service = AgentServiceImpl(
        _Store(),
        retrievers,
        _RecoveringToolProvider(),
        trace_callback=lambda _inv_id, entry: trace_entries.append(entry),
    )
    answer = await service.investigate(request)
    assert answer.status is AnswerStatus.answered
    obs_errors = [
        entry["observation"]["error"]
        for entry in trace_entries
        if isinstance(entry.get("observation"), dict)
        and entry["observation"].get("error") is not None
    ]
    assert obs_errors == [ErrorCode.PROVIDER_UNAVAILABLE.value]


def test_structured_verifier_budget_and_reason_enum() -> None:
    captured: list[LLMRequest] = []

    async def _fake_generate(request: LLMRequest) -> LLMResult:
        captured.append(request)
        return LLMResult(
            parsed_json={"rows": []},
            usage=ModelTokenUsage(input_tokens=5, output_tokens=2, count_kind=CountKind.exact),
            model="fixture",
            revision="1",
        )

    async def _run() -> None:
        now = datetime.now(UTC)
        context = QueryContext(
            corpus_id=deterministic_id("b08_vc", "1"),
            generation_id=deterministic_id("b08_vg", "1"),
            request_id=deterministic_id("b08_vr", "1"),
            deadline_utc=now + timedelta(seconds=30),
        )
        ev = Evidence(
            id=deterministic_id("b08_vev", "1"),
            chunk_id=deterministic_id("b08_vch", "1"),
            start=0,
            end=5,
            quote="hello",
            locator={"kind": "markdown", "path": "a.md", "line_start": 1, "line_end": 1},
            provenance_id=deterministic_id("b08_vpr", "1"),
        )
        query = Query(
            id=deterministic_id("b08_vq", "1"),
            text="hello?",
            context=context,
            subquestions=[SubQuestion(id=deterministic_id("b08_vsq", "1"), text="hello?")],
        )
        verifier = StructuredEvidenceVerifier(_fake_generate)
        await verifier.evaluate(
            VerifyRequest(query=query, facets=query.subquestions, evidence=[ev], paths=[])
        )

    asyncio.run(_run())
    assert len(captured) == 1
    assert captured[0].max_output_tokens >= 1024
    reason_prop = captured[0].response_schema["properties"]["rows"]["items"]["properties"][
        "reason_code"
    ]
    assert reason_prop["enum"] == ["supports", "partial", "unsupported", "contradicts", "unrelated"]


def test_evidence_for_display_picks_primary_span_per_hit_before_stubs() -> None:
    from knowledge_weaver.agent.evidence import EvidenceEntry, EvidenceLedger
    from knowledge_weaver.core.ids import sha256_text
    from knowledge_weaver.models import Chunk, ChunkSpan, Evidence, PythonLocator, RetrievalHit

    ledger = EvidenceLedger()
    prov_id = deterministic_id("b08_disp_prov", "1")
    doc_id = deterministic_id("b08_disp_doc", "1")

    # Hit 1 has 12 tiny AST symbol spans and 1 full-chunk span.
    chunk1_id = deterministic_id("b08_disp_ch", "1")
    chunk1_text = "class Conv2d(Function):\n    def forward(self, x, W, b):\n        return x"
    loc1 = PythonLocator(path="functions.py", line_start=1, line_end=3)
    chunk1 = Chunk(
        id=chunk1_id,
        document_id=doc_id,
        is_leaf=True,
        text=chunk1_text,
        text_hash=sha256_text(chunk1_text),
        spans=[
            ChunkSpan(
                chunk_start=0,
                chunk_end=len(chunk1_text),
                document_start=0,
                document_end=len(chunk1_text),
                locator=loc1,
            )
        ],
        structure_type="code",
        chunker_fingerprint="b08-fixture-v1",
    )
    hit1_ev_ids: list[str] = []
    for idx in range(12):
        ev_id = deterministic_id("b08_disp_stub", str(idx))
        ev = Evidence(
            id=ev_id,
            chunk_id=chunk1_id,
            start=0,
            end=5,
            quote="class",
            locator=PythonLocator(path="functions.py", line_start=1, line_end=1),
            provenance_id=prov_id,
        )
        ledger.entries[ev_id] = EvidenceEntry(evidence=ev, chunk=chunk1, duplicate_key=chunk1_id)
        hit1_ev_ids.append(ev_id)
    full1_id = deterministic_id("b08_disp_full", "1")
    full1 = Evidence(
        id=full1_id,
        chunk_id=chunk1_id,
        start=0,
        end=len(chunk1_text),
        quote=chunk1_text,
        locator=loc1,
        provenance_id=prov_id,
    )
    ledger.entries[full1_id] = EvidenceEntry(evidence=full1, chunk=chunk1, duplicate_key=chunk1_id)
    hit1_ev_ids.append(full1_id)
    ledger.hits[chunk1_id] = RetrievalHit(
        chunk_id=chunk1_id,
        channel="bm25",
        score=1.0,
        rank=1,
        evidence_ids=sorted(hit1_ev_ids),
    )

    # Hit 2 has a full-chunk span.
    chunk2_id = deterministic_id("b08_disp_ch", "2")
    chunk2_text = "def backward(self, gy):\n    return gy"
    loc2 = PythonLocator(path="functions.py", line_start=10, line_end=11)
    chunk2 = Chunk(
        id=chunk2_id,
        document_id=doc_id,
        is_leaf=True,
        text=chunk2_text,
        text_hash=sha256_text(chunk2_text),
        spans=[
            ChunkSpan(
                chunk_start=0,
                chunk_end=len(chunk2_text),
                document_start=0,
                document_end=len(chunk2_text),
                locator=loc2,
            )
        ],
        structure_type="code",
        chunker_fingerprint="b08-fixture-v1",
    )
    full2_id = deterministic_id("b08_disp_full", "2")
    full2 = Evidence(
        id=full2_id,
        chunk_id=chunk2_id,
        start=0,
        end=len(chunk2_text),
        quote=chunk2_text,
        locator=loc2,
        provenance_id=prov_id,
    )
    ledger.entries[full2_id] = EvidenceEntry(evidence=full2, chunk=chunk2, duplicate_key=chunk2_id)
    ledger.hits[chunk2_id] = RetrievalHit(
        chunk_id=chunk2_id,
        channel="bm25",
        score=0.9,
        rank=2,
        evidence_ids=[full2_id],
    )

    displayed = ledger.evidence_for_display(limit=10)
    assert [entry.evidence.id for entry in displayed[:2]] == [full1_id, full2_id]


def test_contextual_query_guard_blocks_noise_and_resolves_summary_vs_recent() -> None:
    from knowledge_weaver.api.runtime import (
        _fallback_contextual_query,
        _is_meaningless_noise_query,
    )

    assert _is_meaningless_noise_query("111") is True
    assert _is_meaningless_noise_query("???") is True
    assert _is_meaningless_noise_query("讲解Conv2d") is False

    summary = "第一轮讨论 BGP 热土豆路由选择离本地区域网关开销最小的出口路由器。"
    history = [
        {"role": "user", "content": "Winograd 路径满足什么条件才触发？"},
        {"role": "assistant", "content": "满足 WINOGRAD_MIN_INPUT_SHAPE 等条件时触发。"},
        {"role": "user", "content": "笔记中 OSPF 使用哪一类路由算法？"},
        {"role": "assistant", "content": "OSPF 使用链路状态路由算法。"},
    ]

    # 1. Noise query must NEVER inherit prior topic (TC-21)
    assert (
        _fallback_contextual_query(
            "111", conversation_summary=summary, conversation_history=history
        )
        == "111"
    )
    # 2. Standalone query naming its own topic must NEVER be polluted by OSPF
    standalone = "这份笔记中，DHCP 会向主机提供哪些网络配置参数？"
    assert (
        _fallback_contextual_query(
            standalone, conversation_summary=summary, conversation_history=history
        )
        == standalone
    )
    # 3. Early-turn recall must resolve from conversation_summary instead of recent OSPF (TC-22)
    recall = _fallback_contextual_query(
        "回到第一轮讨论的方法。如果有多个出口，它优先比较什么内部代价？",
        conversation_summary=summary,
        conversation_history=history,
    )
    assert "热土豆路由" in recall
    assert "OSPF" not in recall
    # 4. Pronoun follow-up resolves from recent turn (TC-20)
    followup = _fallback_contextual_query(
        "它的反向传播具体是怎么算的？",
        conversation_summary=None,
        conversation_history=[{"role": "user", "content": "讲解Conv2d"}],
    )
    assert "Conv2d" in followup


def test_final_answer_includes_step2_dense_evidence_beyond_first_10_bm25_hits() -> None:
    """Step 2 dense hits ranked after 10 Step 1 BM25 hits must reach synthesis when verified."""
    from knowledge_weaver.agent.service import AgentServiceImpl
    from knowledge_weaver.core.ids import sha256_text
    from knowledge_weaver.models import (
        AnswerStatus,
        Budget,
        Chunk,
        ChunkSpan,
        CitationCheck,
        Evidence,
        InvestigationRequest,
        PolicyKind,
        PythonLocator,
        RetrievalHit,
        RetrievalResult,
        Usage,
    )

    now = datetime.now(UTC)
    context = QueryContext(
        corpus_id=deterministic_id("b08_s2_corp", "1"),
        generation_id=deterministic_id("b08_s2_gen", "1"),
        request_id=deterministic_id("b08_s2_req", "1"),
        deadline_utc=now + timedelta(seconds=60),
    )
    doc_id = deterministic_id("b08_s2_doc", "1")
    prov_id = deterministic_id("b08_s2_prov", "1")

    chunks_map: dict[str, Chunk] = {}
    ev_map: dict[str, Evidence] = {}
    bm25_hits: list[RetrievalHit] = []
    # 10 BM25 chunks (unrelated forward helpers, support=0)
    for idx in range(10):
        cid = deterministic_id("b08_s2_bm25_ch", str(idx))
        eid = deterministic_id("b08_s2_bm25_ev", str(idx))
        text = f"def conv2d_forward_helper_{idx}(x, W): return x"
        loc = PythonLocator(path="functions.py", line_start=idx + 1, line_end=idx + 1)
        chunks_map[cid] = Chunk(
            id=cid,
            document_id=doc_id,
            is_leaf=True,
            text=text,
            text_hash=sha256_text(text),
            spans=[
                ChunkSpan(
                    chunk_start=0,
                    chunk_end=len(text),
                    document_start=0,
                    document_end=len(text),
                    locator=loc,
                )
            ],
            structure_type="code",
            chunker_fingerprint="b08-fixture-v1",
        )
        ev_map[eid] = Evidence(
            id=eid,
            chunk_id=cid,
            start=0,
            end=len(text),
            quote=text,
            locator=loc,
            provenance_id=prov_id,
        )
        bm25_hits.append(
            RetrievalHit(
                chunk_id=cid,
                channel="bm25",
                score=1.0 - idx * 0.01,
                rank=idx + 1,
                evidence_ids=[eid],
            )
        )

    # Step 2 dense hit #11: actual Conv2d.backward implementation!
    dense_cid = deterministic_id("b08_s2_dense_ch", "backward")
    dense_eid = deterministic_id("b08_s2_dense_ev", "backward")
    dense_text = (
        "def backward(self, gys): return conv2d_backward_input_array(gys, W), "
        "conv2d_backward_weight(gys, x)"
    )
    dense_loc = PythonLocator(path="functions.py", line_start=1255, line_end=1294)
    chunks_map[dense_cid] = Chunk(
        id=dense_cid,
        document_id=doc_id,
        is_leaf=True,
        text=dense_text,
        text_hash=sha256_text(dense_text),
        spans=[
            ChunkSpan(
                chunk_start=0,
                chunk_end=len(dense_text),
                document_start=0,
                document_end=len(dense_text),
                locator=dense_loc,
            )
        ],
        structure_type="code",
        chunker_fingerprint="b08-fixture-v1",
    )
    ev_map[dense_eid] = Evidence(
        id=dense_eid,
        chunk_id=dense_cid,
        start=0,
        end=len(dense_text),
        quote=dense_text,
        locator=dense_loc,
        provenance_id=prov_id,
    )
    dense_hits = [
        RetrievalHit(
            chunk_id=dense_cid, channel="dense", score=0.95, rank=1, evidence_ids=[dense_eid]
        )
    ]

    class _FakeStore:
        async def get_evidence(self, ids: list[str], ctx: QueryContext) -> list[Evidence]:
            del ctx
            return [ev_map[i] for i in ids if i in ev_map]

        async def get_chunks(self, ids: list[str], ctx: QueryContext) -> list[Chunk]:
            del ctx
            return [chunks_map[i] for i in ids if i in chunks_map]

        async def validate_citations(self, ids: list[str], ctx: QueryContext) -> CitationCheck:
            del ctx
            return CitationCheck(valid_ids=[i for i in ids if i in ev_map], invalid=[])

    class _FakeRetriever:
        def __init__(self, hits: list[RetrievalHit]) -> None:
            self._hits = hits

        async def retrieve(self, q: Any) -> RetrievalResult:
            return RetrievalResult(
                context=q.context,
                hits=self._hits,
                paths=[],
                warnings=[],
                partial=False,
                usage=Usage(tool_calls=1, count_kind=CountKind.exact),
            )

    offered_in_tool_messages: list[str] = []

    class _FakeToolGenerator:
        def __init__(self) -> None:
            self.turn = 0

        async def generate(self, req: LLMRequest) -> LLMResult:
            del req
            raise AssertionError("legacy generate must not be called")

        async def generate_tool_turn(self, req: Any) -> Any:
            from knowledge_weaver.providers.tool_calling import ToolCall, ToolChatResult

            self.turn += 1
            for msg in req.messages:
                if msg.get("role") == "tool":
                    body = json.loads(msg["content"])
                    offered_in_tool_messages.extend(
                        p["evidence_id"] for p in body.get("passages", [])
                    )
            if self.turn == 1:
                tc = ToolCall(
                    id="tc-bm25",
                    name="bm25",
                    arguments_raw='{"query":"Conv2d backward","top_k":10}',
                    arguments={"query": "Conv2d backward", "top_k": 10},
                )
                return ToolChatResult(
                    tool_calls=[tc],
                    content="",
                    parsed_json=None,
                    assistant_message={
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": tc.id,
                                "type": "function",
                                "function": {"name": tc.name, "arguments": tc.arguments_raw},
                            }
                        ],
                    },
                    finish_reason="tool_calls",
                    usage=ModelTokenUsage(
                        input_tokens=40, output_tokens=12, count_kind=CountKind.exact
                    ),
                    provider_request_id="t1",
                    model="fixture",
                    revision="1",
                )
            if self.turn == 2:
                tc = ToolCall(
                    id="tc-dense",
                    name="dense",
                    arguments_raw='{"query":"Conv2d.backward input weight gradient","top_k":5}',
                    arguments={"query": "Conv2d.backward input weight gradient", "top_k": 5},
                )
                return ToolChatResult(
                    tool_calls=[tc],
                    content="",
                    parsed_json=None,
                    assistant_message={
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": tc.id,
                                "type": "function",
                                "function": {"name": tc.name, "arguments": tc.arguments_raw},
                            }
                        ],
                    },
                    finish_reason="tool_calls",
                    usage=ModelTokenUsage(
                        input_tokens=60, output_tokens=12, count_kind=CountKind.exact
                    ),
                    provider_request_id="t2",
                    model="fixture",
                    revision="1",
                )
            final = {
                "status": "answered",
                "claims": [
                    {
                        "text": (
                            "Conv2d.backward computes input and weight gradients via "
                            "conv2d_backward_input_array and conv2d_backward_weight."
                        ),
                        "evidence_ids": [dense_eid],
                        "relation_ids": [],
                    }
                ],
                "unanswered": [],
            }
            return ToolChatResult(
                tool_calls=[],
                content=json.dumps(final),
                parsed_json=final,
                assistant_message={"role": "assistant", "content": json.dumps(final)},
                finish_reason="stop",
                usage=ModelTokenUsage(
                    input_tokens=100, output_tokens=40, count_kind=CountKind.exact
                ),
                provider_request_id="t3",
                model="fixture",
                revision="1",
            )

    service = AgentServiceImpl(
        _FakeStore(),  # type: ignore[arg-type]
        lambda _budget: {
            "bm25": _FakeRetriever(bm25_hits),
            "dense": _FakeRetriever(dense_hits),
            "symbol": _FakeRetriever([]),
            "entity": _FakeRetriever([]),
            "graph": _FakeRetriever([]),
        },  # type: ignore[arg-type]
        lambda _budget: _FakeToolGenerator(),  # type: ignore[arg-type]
    )
    query = Query(
        id=deterministic_id("b08_s2_q", "1"),
        text="它的反向传播具体是怎么算的？",
        context=context,
        subquestions=[
            SubQuestion(
                id=deterministic_id("b08_s2_sq", "1"),
                text="Conv2d backward 反向传播具体是如何计算的",
            )
        ],
    )
    req = InvestigationRequest(
        query=query,
        context=context,
        budget=Budget(
            deadline_utc=context.deadline_utc,
            max_steps=4,
            max_tool_calls=12,
            max_llm_calls=8,
            max_total_tokens=20_000,
        ),
        policy=PolicyKind.llm,
        features={
            "enable_expansion": False,
            "enable_reranker": False,
            "enable_sufficiency_stop": True,
            "enable_dynamic_stop": True,
        },
    )
    answer = asyncio.run(service.investigate(req))
    assert dense_eid in offered_in_tool_messages
    assert answer.status is AnswerStatus.answered
    assert len(answer.claims) == 1
    assert answer.claims[0].evidence_ids == [dense_eid]


def test_symbol_index_ranks_class_lifecycle_and_qualified_method_above_siblings(
    tmp_path: Any,
) -> None:
    from knowledge_weaver.indexing.symbol import SymbolIndex
    from knowledge_weaver.models import IndexChannel, IndexQuery

    now = datetime.now(UTC)
    corpus_id = deterministic_id("b08_sym_corp", "1")
    gen_id = deterministic_id("b08_sym_gen", "1")
    src_id = deterministic_id("b08_sym_src", "1")
    ctx = QueryContext(
        corpus_id=corpus_id,
        generation_id=gen_id,
        request_id=deterministic_id("b08_sym_req", "1"),
        deadline_utc=now + timedelta(seconds=30),
    )

    ch_init = deterministic_id("b08_sym_ch", "init")
    ch_fwd = deterministic_id("b08_sym_ch", "forward")
    ch_bwd = deterministic_id("b08_sym_ch", "backward")
    ch_win_bwd = deterministic_id("b08_sym_ch", "win_bwd")
    ch_deconv_bwd = deterministic_id("b08_sym_ch", "deconv_bwd")
    ch_fused_bwd = deterministic_id("b08_sym_ch", "fused_bwd")

    index = SymbolIndex(tmp_path)
    index.build(
        corpus_id,
        gen_id,
        [
            {"source_id": src_id, "chunk_id": ch_init, "name": "functions.Conv2d"},
            {"source_id": src_id, "chunk_id": ch_init, "name": "functions.Conv2d.__init__"},
            {"source_id": src_id, "chunk_id": ch_fwd, "name": "functions.Conv2d.forward"},
            {"source_id": src_id, "chunk_id": ch_bwd, "name": "functions.Conv2d.backward"},
            {
                "source_id": src_id,
                "chunk_id": ch_win_bwd,
                "name": "functions.Conv2d.winograd_conv2d_backward",
            },
            {"source_id": src_id, "chunk_id": ch_deconv_bwd, "name": "functions.Deconv2d.backward"},
            {
                "source_id": src_id,
                "chunk_id": ch_fused_bwd,
                "name": "functions.FusedConvReLU.backward",
            },
        ],
    )

    # 1. Overview query retrieves Conv2d.__init__, Conv2d.forward, and Conv2d.backward
    overview = asyncio.run(
        index.search(
            IndexQuery(context=ctx, text="讲解Conv2d", channel=IndexChannel.symbol, top_k=6)
        )
    )
    overview_ids = [item.chunk_id for item in overview]
    assert {ch_init, ch_fwd, ch_bwd} <= set(overview_ids)
    assert ch_deconv_bwd not in overview_ids
    assert ch_fused_bwd not in overview_ids

    # 2. Qualified dotted follow-up ranks Conv2d.backward #1 and excludes unrelated backward methods
    bwd_dotted = asyncio.run(
        index.search(
            IndexQuery(
                context=ctx,
                text="Conv2d.backward 反向传播具体是如何计算的",
                channel=IndexChannel.symbol,
                top_k=6,
            )
        )
    )
    assert bwd_dotted[0].chunk_id == ch_bwd
    assert bwd_dotted[0].raw_score >= 2.8
    assert all(
        item.chunk_id not in {ch_deconv_bwd, ch_fused_bwd} or item.raw_score < 1.0
        for item in bwd_dotted
    )

    # 3. Space-separated follow-up also ranks Conv2d.backward #1 above sibling operators
    bwd_spaced = asyncio.run(
        index.search(
            IndexQuery(
                context=ctx,
                text="Conv2d backward 反向传播具体是如何计算的",
                channel=IndexChannel.symbol,
                top_k=6,
            )
        )
    )
    assert bwd_spaced[0].chunk_id == ch_bwd
    assert bwd_spaced[1].chunk_id == ch_win_bwd
