"""Comprehensive unit tests for model-native Function Calling in KnowledgeWeaver."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from typing import Any

import httpx
import pytest
from pydantic import SecretStr

import knowledge_weaver.agent as agent_pkg
import knowledge_weaver.agent.policies as policies_mod
from knowledge_weaver.agent import AgentServiceImpl
from knowledge_weaver.api.mq_bridge import KnowledgeWeaverMqBridge
from knowledge_weaver.core.config import RemoteUseApproval, RuntimeSettings
from knowledge_weaver.core.errors import ErrorCode, KnowledgeWeaverError, ProviderUnavailable
from knowledge_weaver.core.ids import deterministic_id, sha256_text
from knowledge_weaver.models import (
    AnswerStatus,
    Budget,
    Chunk,
    ChunkSpan,
    CitationCheck,
    CountKind,
    Evidence,
    InvestigationRequest,
    Language,
    ModelTokenUsage,
    PolicyKind,
    PythonLocator,
    Query,
    QueryContext,
    RetrievalHit,
    RetrievalQuery,
    RetrievalResult,
    SubQuestion,
    Usage,
)
from knowledge_weaver.providers import (
    CloudGenerationProvider,
    FakeGenerationProvider,
    OpenAIChatProfile,
    ToolCall,
    ToolChatRequest,
    ToolChatResult,
)
from knowledge_weaver.providers.http import HttpxJsonTransport
from knowledge_weaver.ui.app import KwApiClient

_APPROVAL = RemoteUseApproval(
    external_data_approved=True,
    budget_approved=True,
    calls_explicitly_enabled=True,
)
_ONLINE = RuntimeSettings(allow_remote=True, model_offline=False)


def _make_fixture(*, source_ids: list[str] | None = None) -> tuple[QueryContext, Chunk, Evidence, Chunk, Evidence]:
    now = datetime.now(UTC)
    context = QueryContext(
        corpus_id=deterministic_id("nfc_corpus", "1"),
        generation_id=deterministic_id("nfc_gen", "1"),
        request_id=deterministic_id("nfc_req", "1"),
        deadline_utc=now + timedelta(seconds=60),
        source_ids=source_ids,
    )
    doc_id = deterministic_id("nfc_doc", "1")
    prov_id = deterministic_id("nfc_prov", "1")

    t1 = "class Conv2d(Function):\n    def __init__(self, stride=1, pad=0):\n        self.stride = stride"
    loc1 = PythonLocator(path="functions.py", line_start=10, line_end=12, qualname="Conv2d.__init__")
    c1_id = deterministic_id("nfc_chunk", "1")
    c1 = Chunk(
        id=c1_id,
        document_id=doc_id,
        is_leaf=True,
        text=t1,
        text_hash=sha256_text(t1),
        spans=[ChunkSpan(chunk_start=0, chunk_end=len(t1), document_start=0, document_end=len(t1), locator=loc1)],
        structure_type="code",
        chunker_fingerprint="nfc-v1",
    )
    e1 = Evidence(
        id=deterministic_id("nfc_ev", "1"),
        chunk_id=c1_id,
        start=0,
        end=len(t1),
        quote=t1,
        locator=loc1,
        provenance_id=prov_id,
    )

    t2 = "def backward(self, gys):\n    return conv2d_backward_input(gys), conv2d_backward_weight(gys)"
    loc2 = PythonLocator(path="functions.py", line_start=40, line_end=41, qualname="Conv2d.backward")
    c2_id = deterministic_id("nfc_chunk", "2")
    c2 = Chunk(
        id=c2_id,
        document_id=doc_id,
        is_leaf=True,
        text=t2,
        text_hash=sha256_text(t2),
        spans=[ChunkSpan(chunk_start=0, chunk_end=len(t2), document_start=0, document_end=len(t2), locator=loc2)],
        structure_type="code",
        chunker_fingerprint="nfc-v1",
    )
    e2 = Evidence(
        id=deterministic_id("nfc_ev", "2"),
        chunk_id=c2_id,
        start=0,
        end=len(t2),
        quote=t2,
        locator=loc2,
        provenance_id=prov_id,
    )
    return context, c1, e1, c2, e2


class _Store:
    def __init__(self, chunks: dict[str, Chunk], evidences: dict[str, Evidence], *, valid_ids: set[str] | None = None) -> None:
        self.chunks = chunks
        self.evidences = evidences
        self.valid_ids = valid_ids if valid_ids is not None else set(evidences)
        self.validated_contexts: list[QueryContext] = []

    async def get_chunks(self, ids: list[str], _ctx: QueryContext) -> list[Chunk]:
        return [self.chunks[i] for i in ids if i in self.chunks]

    async def get_evidence(self, ids: list[str], _ctx: QueryContext) -> list[Evidence]:
        return [self.evidences[i] for i in ids if i in self.evidences]

    async def get_chunk_evidence(self, ids: list[str], _ctx: QueryContext) -> list[Evidence]:
        return [ev for ev in self.evidences.values() if ev.chunk_id in ids]

    async def validate_citations(self, ids: list[str], ctx: QueryContext) -> CitationCheck:
        self.validated_contexts.append(ctx)
        valid = [i for i in ids if i in self.valid_ids]
        invalid = [{"id": i, "reason": "unverified"} for i in ids if i not in self.valid_ids]
        return CitationCheck(valid_ids=valid, invalid=invalid)


class _SpyRetriever:
    def __init__(self, channel: str, hits: list[RetrievalHit]) -> None:
        self.channel = channel
        self.hits = hits
        self.queries: list[RetrievalQuery] = []

    async def retrieve(self, query: RetrievalQuery) -> RetrievalResult:
        self.queries.append(query)
        return RetrievalResult(
            context=query.context,
            hits=self.hits,
            paths=[],
            warnings=[],
            partial=False,
            usage=Usage(tool_calls=1, count_kind=CountKind.exact),
        )


def test_legacy_fixed_rule_and_action_id_router_are_deleted() -> None:
    for removed in ("FixedPolicy", "FixedAgentPolicy", "RulePolicy", "LLMRoutingPolicy", "_LLM_ROUTER_SCHEMA"):
        assert not hasattr(agent_pkg, removed)
        assert not hasattr(policies_mod, removed)


@pytest.mark.asyncio
@pytest.mark.parametrize("legacy_policy", [PolicyKind.fixed, PolicyKind.rule, PolicyKind.segr])
async def test_agent_service_rejects_legacy_policy_kinds(legacy_policy: PolicyKind) -> None:
    context, c1, e1, _, _ = _make_fixture()
    store = _Store({c1.id: c1}, {e1.id: e1})
    retrievers = {name: _SpyRetriever(name, []) for name in ("bm25", "dense", "symbol", "entity", "graph")}
    service = AgentServiceImpl(store, retrievers, FakeGenerationProvider())
    req = InvestigationRequest(
        query=Query(
            id=deterministic_id("nfc_q", "legacy"),
            text="Explain Conv2d",
            context=context,
            subquestions=[SubQuestion(id=deterministic_id("nfc_sq", "legacy"), text="Explain Conv2d")],
        ),
        context=context,
        budget=Budget(deadline_utc=context.deadline_utc),
        policy=legacy_policy,
    )
    with pytest.raises(KnowledgeWeaverError) as exc_info:
        await service.investigate(req)
    assert exc_info.value.code is ErrorCode.INVALID_INPUT


@pytest.mark.asyncio
async def test_end_to_end_wire_protocol_tools_parallel_tool_calls_role_tool_and_kb_scope() -> None:
    authorized_src = deterministic_id("nfc_src", "authorized")
    context, c1, e1, c2, e2 = _make_fixture(source_ids=[authorized_src])
    store = _Store({c1.id: c1, c2.id: c2}, {e1.id: e1, e2.id: e2})
    retrievers = {
        "bm25": _SpyRetriever("bm25", []),
        "dense": _SpyRetriever("dense", [RetrievalHit(chunk_id=c2.id, evidence_ids=[e2.id], score=0.92, channel="dense", rank=1)]),
        "symbol": _SpyRetriever("symbol", [RetrievalHit(chunk_id=c1.id, evidence_ids=[e1.id], score=1.8, channel="symbol", rank=1)]),
        "entity": _SpyRetriever("entity", []),
        "graph": _SpyRetriever("graph", []),
    }

    wire_payloads: list[dict[str, Any]] = []

    async def handler(http_req: httpx.Request) -> httpx.Response:
        body = json.loads(http_req.content.decode("utf-8"))
        wire_payloads.append(body)
        if len(wire_payloads) == 1:
            assert "tools" in body
            assert body["tool_choice"] == "required"
            tool_names = {item["function"]["name"] for item in body["tools"]}
            assert tool_names == {"bm25", "dense", "symbol", "entity", "graph"}
            return httpx.Response(
                200,
                json={
                    "id": "chatcmpl-turn1",
                    "model": "deepseek-v4.1-flash",
                    "choices": [
                        {
                            "index": 0,
                            "finish_reason": "tool_calls",
                            "message": {
                                "role": "assistant",
                                "content": "",
                                "tool_calls": [
                                    {
                                        "id": "call_sym_01",
                                        "type": "function",
                                        "function": {
                                            "name": "symbol",
                                            "arguments": json.dumps({"query": "Conv2d.__init__", "symbol": "Conv2d.__init__", "top_k": 5}),
                                        },
                                    },
                                    {
                                        "id": "call_dense_02",
                                        "type": "function",
                                        "function": {
                                            "name": "dense",
                                            "arguments": json.dumps({"query": "Conv2d backward gradient calculation", "top_k": 5}),
                                        },
                                    },
                                ],
                            },
                        }
                    ],
                    "usage": {"prompt_tokens": 120, "completion_tokens": 35, "total_tokens": 155},
                },
            )
        assert body["tool_choice"] == "auto"
        tool_msgs = [m for m in body["messages"] if m.get("role") == "tool"]
        assert [m["tool_call_id"] for m in tool_msgs] == ["call_sym_01", "call_dense_02"]
        sym_content = json.loads(tool_msgs[0]["content"])
        dense_content = json.loads(tool_msgs[1]["content"])
        assert sym_content["passages"][0]["evidence_id"] == e1.id
        assert dense_content["passages"][0]["evidence_id"] == e2.id

        final_answer = {
            "status": "answered",
            "claims": [
                {
                    "text": "Conv2d initializes stride in __init__ and computes input/weight gradients in backward.",
                    "evidence_ids": [e1.id, e2.id],
                    "relation_ids": [],
                }
            ],
            "unanswered": [],
        }
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-turn2",
                "model": "deepseek-v4.1-flash",
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": json.dumps(final_answer)},
                    }
                ],
                "usage": {"prompt_tokens": 260, "completion_tokens": 45, "total_tokens": 305},
            },
        )

    profile = OpenAIChatProfile(
        endpoint_url="https://provider.example/v1/chat/completions",
        model="deepseek-v4.1-flash",
        api_key=SecretStr("fixture-secret"),
        disable_thinking=True,
        max_attempts=1,
    )
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    try:
        service = AgentServiceImpl(
            store,  # type: ignore[arg-type]
            lambda _ledger: retrievers,  # type: ignore[arg-type]
            lambda ledger: CloudGenerationProvider(
                profile,
                _APPROVAL,
                ledger,
                settings=_ONLINE,
                transport=HttpxJsonTransport(client),
            ),
        )
        req = InvestigationRequest(
            query=Query(
                id=deterministic_id("nfc_q", "wire"),
                text="Explain Conv2d initialization and backward pass.",
                context=context,
                subquestions=[SubQuestion(id=deterministic_id("nfc_sq", "wire"), text="Explain Conv2d initialization and backward pass.")],
            ),
            context=context,
            budget=Budget(deadline_utc=context.deadline_utc, max_steps=6, max_tool_calls=8, max_llm_calls=8, max_total_tokens=20_000),
            policy=PolicyKind.llm,
            language=Language.en,
        )
        answer = await service.investigate(req)
    finally:
        await client.aclose()

    assert answer.status is AnswerStatus.answered
    assert answer.claims[0].evidence_ids == [e1.id, e2.id]
    assert answer.usage.tool_calls == 2
    assert answer.usage.llm_calls == 2
    assert retrievers["symbol"].queries[0].context.source_ids == [authorized_src]
    assert retrievers["symbol"].queries[0].symbol == "Conv2d.__init__"
    assert retrievers["dense"].queries[0].context.source_ids == [authorized_src]
    assert store.validated_contexts[0].source_ids == [authorized_src]
    trace = service.get_trace(answer.investigation_id)
    assert trace[0]["tool_result_returned"]["tool_call_id"] == "call_sym_01"
    assert trace[1]["tool_result_returned"]["tool_call_id"] == "call_dense_02"
    assert set(trace[-1]["validated_citation_ids"]) == {e1.id, e2.id}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("bad_name", "bad_args"),
    [
        ("shell_exec", {"query": "ls"}),
        ("bm25", {"query": "Conv2d", "source_ids": ["injected-unauthorized-source"]}),
        ("bm25", {"query": "Conv2d", "corpus_id": "injected-corpus"}),
        ("bm25", {"query": "Conv2d", "top_k": 99}),
        ("bm25", {"query": "   "}),
    ],
)
async def test_invalid_tool_name_or_injected_scope_arguments_fail_closed_before_execution(
    bad_name: str,
    bad_args: dict[str, Any],
) -> None:
    context, c1, e1, _, _ = _make_fixture()
    store = _Store({c1.id: c1}, {e1.id: e1})
    retrievers = {name: _SpyRetriever(name, []) for name in ("bm25", "dense", "symbol", "entity", "graph")}

    class _BadToolModel:
        async def generate(self, _req: Any) -> Any:
            raise AssertionError

        async def generate_tool_turn(self, _req: ToolChatRequest) -> ToolChatResult:
            raw = json.dumps(bad_args)
            tc = ToolCall(id="call_bad", name=bad_name, arguments_raw=raw, arguments=bad_args)
            return ToolChatResult(
                tool_calls=[tc],
                content="",
                parsed_json=None,
                assistant_message={"role": "assistant", "content": "", "tool_calls": [{"id": "call_bad", "type": "function", "function": {"name": bad_name, "arguments": raw}}]},
                finish_reason="tool_calls",
                usage=ModelTokenUsage(input_tokens=10, output_tokens=5, count_kind=CountKind.exact),
                provider_request_id="bad-1",
                model="fixture",
                revision="1",
            )

    service = AgentServiceImpl(store, retrievers, _BadToolModel())  # type: ignore[arg-type]
    req = InvestigationRequest(
        query=Query(
            id=deterministic_id("nfc_q", "bad"),
            text="Explain Conv2d",
            context=context,
            subquestions=[SubQuestion(id=deterministic_id("nfc_sq", "bad"), text="Explain Conv2d")],
        ),
        context=context,
        budget=Budget(deadline_utc=context.deadline_utc),
        policy=PolicyKind.llm,
    )
    with pytest.raises(KnowledgeWeaverError) as exc_info:
        await service.investigate(req)
    assert exc_info.value.code is ErrorCode.SCHEMA_INVALID
    assert all(len(r.queries) == 0 for r in retrievers.values())


@pytest.mark.asyncio
async def test_parallel_tool_calls_respect_max_tool_calls_cap_and_synthesize() -> None:
    context, c1, e1, c2, e2 = _make_fixture()
    store = _Store({c1.id: c1, c2.id: c2}, {e1.id: e1, e2.id: e2})
    retrievers = {
        "bm25": _SpyRetriever("bm25", [RetrievalHit(chunk_id=c1.id, evidence_ids=[e1.id], score=1.0, channel="bm25", rank=1)]),
        "dense": _SpyRetriever("dense", [RetrievalHit(chunk_id=c2.id, evidence_ids=[e2.id], score=1.0, channel="dense", rank=1)]),
        "symbol": _SpyRetriever("symbol", []),
        "entity": _SpyRetriever("entity", []),
        "graph": _SpyRetriever("graph", []),
    }
    captured_requests: list[ToolChatRequest] = []

    class _OvercallingModel:
        async def generate(self, _req: Any) -> Any:
            raise AssertionError

        async def generate_tool_turn(self, req: ToolChatRequest) -> ToolChatResult:
            captured_requests.append(req)
            if len(captured_requests) == 1:
                calls = [
                    ToolCall(id="call_1", name="bm25", arguments_raw='{"query":"Conv2d"}', arguments={"query": "Conv2d"}),
                    ToolCall(id="call_2", name="dense", arguments_raw='{"query":"Conv2d backward"}', arguments={"query": "Conv2d backward"}),
                ]
                return ToolChatResult(
                    tool_calls=calls,
                    content="",
                    parsed_json=None,
                    assistant_message={
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {"id": c.id, "type": "function", "function": {"name": c.name, "arguments": c.arguments_raw}}
                            for c in calls
                        ],
                    },
                    finish_reason="tool_calls",
                    usage=ModelTokenUsage(input_tokens=20, output_tokens=10, count_kind=CountKind.exact),
                    provider_request_id="cap-1",
                    model="fixture",
                    revision="1",
                )
            assert req.tool_choice == "none"
            tool_msgs = [m for m in req.messages if m.get("role") == "tool"]
            assert [m["tool_call_id"] for m in tool_msgs] == ["call_1", "call_2"]
            assert "BUDGET_EXHAUSTED" in tool_msgs[1]["content"]
            final = {
                "status": "answered",
                "claims": [{"text": "Conv2d sets stride.", "evidence_ids": [e1.id], "relation_ids": []}],
                "unanswered": [],
            }
            return ToolChatResult(
                tool_calls=[],
                content=json.dumps(final),
                parsed_json=final,
                assistant_message={"role": "assistant", "content": json.dumps(final)},
                finish_reason="stop",
                usage=ModelTokenUsage(input_tokens=30, output_tokens=15, count_kind=CountKind.exact),
                provider_request_id="cap-2",
                model="fixture",
                revision="1",
            )

    service = AgentServiceImpl(store, retrievers, _OvercallingModel())  # type: ignore[arg-type]
    req = InvestigationRequest(
        query=Query(
            id=deterministic_id("nfc_q", "cap"),
            text="Explain Conv2d",
            context=context,
            subquestions=[SubQuestion(id=deterministic_id("nfc_sq", "cap"), text="Explain Conv2d")],
        ),
        context=context,
        budget=Budget(deadline_utc=context.deadline_utc, max_steps=4, max_tool_calls=1, max_llm_calls=4, max_total_tokens=10_000),
        policy=PolicyKind.llm,
    )
    answer = await service.investigate(req)
    assert answer.status is AnswerStatus.answered
    assert answer.usage.tool_calls == 1
    assert len(retrievers["bm25"].queries) == 1
    assert len(retrievers["dense"].queries) == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("failure_mode", ["http_400_tools_rejected", "ignored_required_tool_choice"])
async def test_unsupported_tool_calling_model_raises_explicit_error_and_surfaces_in_mq_bridge(
    failure_mode: str,
) -> None:
    context, c1, e1, _, _ = _make_fixture()
    store = _Store({c1.id: c1}, {e1.id: e1})
    retrievers = {name: _SpyRetriever(name, []) for name in ("bm25", "dense", "symbol", "entity", "graph")}

    async def handler(_http_req: httpx.Request) -> httpx.Response:
        if failure_mode == "http_400_tools_rejected":
            return httpx.Response(
                400,
                json={"error": {"message": "This model does not support tools / function calling."}},
            )
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-ignored",
                "model": "legacy-chat-model",
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": '{"status":"insufficient","claims":[],"unanswered":[]}'},
                    }
                ],
                "usage": {"prompt_tokens": 20, "completion_tokens": 10, "total_tokens": 30},
            },
        )

    profile = OpenAIChatProfile(
        endpoint_url="https://provider.example/v1/chat/completions",
        model="legacy-chat-model",
        api_key=SecretStr("fixture-secret"),
        max_attempts=1,
    )
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    try:
        service = AgentServiceImpl(
            store,  # type: ignore[arg-type]
            lambda _ledger: retrievers,  # type: ignore[arg-type]
            lambda ledger: CloudGenerationProvider(
                profile,
                _APPROVAL,
                ledger,
                settings=_ONLINE,
                transport=HttpxJsonTransport(client),
            ),
        )
        req = InvestigationRequest(
            query=Query(
                id=deterministic_id("nfc_q", failure_mode),
                text="Explain Conv2d",
                context=context,
                subquestions=[SubQuestion(id=deterministic_id("nfc_sq", failure_mode), text="Explain Conv2d")],
            ),
            context=context,
            budget=Budget(deadline_utc=context.deadline_utc),
            policy=PolicyKind.llm,
        )
        with pytest.raises(ProviderUnavailable) as exc_info:
            await service.investigate(req)
        err = exc_info.value
        assert err.category == "tool_calling_unsupported"
        assert err.retryable is False
        assert "function calling" in err.envelope.message.lower()
    finally:
        await client.aclose()

    # Verify MQ bridge propagates structured PROVIDER_UNAVAILABLE error cleanly to KnowSphere.
    err_dict = err.to_dict()

    def api_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/investigations" and request.method == "POST":
            body = json.loads(request.content.decode())
            assert "policy" not in body
            return httpx.Response(202, json={"run_id": "run-fail-1", "state": "running"})
        if request.url.path == "/v1/investigations/run-fail-1":
            return httpx.Response(200, json={"run_id": "run-fail-1", "state": "failed", "error": err_dict})
        raise AssertionError(f"Unexpected request: {request.url}")

    api = KwApiClient(client=httpx.Client(base_url="http://127.0.0.1:8000", transport=httpx.MockTransport(api_handler)))
    bridge = KnowledgeWeaverMqBridge(api)
    events = bridge.process_command(
        json.dumps(
            {
                "schemaVersion": "ks-platform-msg-v1",
                "contractStatus": "CONFIRMED_BOTH",
                "messageId": "outbox:msg-unsupported",
                "taskId": "99999999-9999-4999-8999-999999999999",
                "spaceId": "ee3b0d60-e5f7-49c8-95f9-228a98437753",
                "logicalType": "TASK_DISPATCHED",
                "traceId": "trace-unsupported",
                "opaquePayloadJson": json.dumps({"query": "Explain Conv2d", "sourceIds": ["src-1"]}),
            }
        )
    )
    assert events[-1][0] == "kw.event.task.failed"
    assert events[-1][1]["errorCode"] == "PROVIDER_UNAVAILABLE"
    assert "function calling" in events[-1][1]["errorMessage"].lower()


@pytest.mark.asyncio
async def test_fenced_json_final_answer_parses_cleanly_on_auto_turn() -> None:
    from knowledge_weaver.providers.tool_calling import parse_openai_tool_chat_response

    body = {
        "id": "chatcmpl-fenced",
        "model": "deepseek-v4.1-flash",
        "choices": [
            {
                "index": 0,
                "finish_reason": "stop",
                "message": {
                    "role": "assistant",
                    "content": (
                        "Here is the grounded summary:\n```json\n"
                        '{"status":"answered","claims":[{"text":"Conv2d uses stride.",'
                        '"evidence_ids":["ev-1"],"relation_ids":[]}],"unanswered":[]}\n```'
                    ),
                },
            }
        ],
        "usage": {"prompt_tokens": 20, "completion_tokens": 15, "total_tokens": 35},
    }
    schema = {
        "type": "object",
        "properties": {
            "status": {"type": "string"},
            "claims": {"type": "array"},
            "unanswered": {"type": "array"},
        },
        "required": ["status", "claims", "unanswered"],
        "additionalProperties": False,
    }
    res = parse_openai_tool_chat_response(
        body,
        model="deepseek-v4.1-flash",
        tool_choice="auto",
        response_schema=schema,
    )
    assert res.tool_calls == []
    assert res.parsed_json is not None
    assert res.parsed_json["status"] == "answered"


@pytest.mark.asyncio
async def test_fenced_json_with_inner_backticks_and_reasoning_exhaustion() -> None:
    from knowledge_weaver.providers._common import StructuredResponseInvalid
    from knowledge_weaver.providers.tool_calling import parse_openai_tool_chat_response

    schema = {
        "type": "object",
        "properties": {
            "status": {"type": "string"},
            "claims": {"type": "array"},
            "unanswered": {"type": "array"},
        },
        "required": ["status", "claims", "unanswered"],
        "additionalProperties": False,
    }
    claim_with_fence = 'Use ```python\\nConv2d(...)\\n``` for 2D convolution.'
    fenced_body = {
        "id": "chatcmpl-inner-fence",
        "model": "deepseek-v4.1-flash",
        "choices": [
            {
                "index": 0,
                "finish_reason": "stop",
                "message": {
                    "role": "assistant",
                    "content": (
                        "```json\n"
                        f'{{"status":"answered","claims":[{{"text":"{claim_with_fence}",'
                        '"evidence_ids":["ev-1"],"relation_ids":[]}],"unanswered":[]}\n```'
                    ),
                },
            }
        ],
        "usage": {"prompt_tokens": 20, "completion_tokens": 15, "total_tokens": 35},
    }
    res = parse_openai_tool_chat_response(
        fenced_body,
        model="deepseek-v4.1-flash",
        tool_choice="auto",
        response_schema=schema,
    )
    assert res.parsed_json is not None
    assert "```python" in res.parsed_json["claims"][0]["text"]

    exhausted_body = {
        "id": "chatcmpl-exhausted",
        "model": "qwen3.5",
        "choices": [
            {
                "index": 0,
                "finish_reason": "length",
                "message": {
                    "role": "assistant",
                    "content": "",
                    "reasoning_content": "thinking forever...",
                },
            }
        ],
        "usage": {"prompt_tokens": 20, "completion_tokens": 1024, "total_tokens": 1044},
    }
    with pytest.raises(StructuredResponseInvalid) as exc_info:
        parse_openai_tool_chat_response(
            exhausted_body,
            model="qwen3.5",
            tool_choice="auto",
            response_schema=schema,
        )
    assert exc_info.value.response_diagnostic.get("reasoning_exhausted") is True


@pytest.mark.asyncio
async def test_unconfigured_runtime_generation_provider_reports_configuration_missing() -> None:
    from knowledge_weaver.api.runtime import _UnavailableGenerationProvider

    context, c1, e1, _, _ = _make_fixture()
    store = _Store({c1.id: c1}, {e1.id: e1})
    retrievers = {name: _SpyRetriever(name, []) for name in ("bm25", "dense", "symbol", "entity", "graph")}
    service = AgentServiceImpl(store, retrievers, _UnavailableGenerationProvider())  # type: ignore[arg-type]
    req = InvestigationRequest(
        query=Query(
            id=deterministic_id("nfc_q", "unconfigured"),
            text="Explain Conv2d",
            context=context,
            subquestions=[SubQuestion(id=deterministic_id("nfc_sq", "unconfigured"), text="Explain Conv2d")],
        ),
        context=context,
        budget=Budget(deadline_utc=context.deadline_utc),
        policy=PolicyKind.llm,
    )
    with pytest.raises(ProviderUnavailable) as exc_info:
        await service.investigate(req)
    assert exc_info.value.envelope.details.get("category") == "configuration_missing"


