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


def _make_fixture(
    *, source_ids: list[str] | None = None
) -> tuple[QueryContext, Chunk, Evidence, Chunk, Evidence]:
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

    t1 = (
        "class Conv2d(Function):\n"
        "    def __init__(self, stride=1, pad=0):\n"
        "        self.stride = stride"
    )
    loc1 = PythonLocator(
        path="functions.py", line_start=10, line_end=12, qualname="Conv2d.__init__"
    )
    c1_id = deterministic_id("nfc_chunk", "1")
    c1 = Chunk(
        id=c1_id,
        document_id=doc_id,
        is_leaf=True,
        text=t1,
        text_hash=sha256_text(t1),
        spans=[
            ChunkSpan(
                chunk_start=0,
                chunk_end=len(t1),
                document_start=0,
                document_end=len(t1),
                locator=loc1,
            )
        ],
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

    t2 = (
        "def backward(self, gys):\n"
        "    return conv2d_backward_input(gys), conv2d_backward_weight(gys)"
    )
    loc2 = PythonLocator(
        path="functions.py", line_start=40, line_end=41, qualname="Conv2d.backward"
    )
    c2_id = deterministic_id("nfc_chunk", "2")
    c2 = Chunk(
        id=c2_id,
        document_id=doc_id,
        is_leaf=True,
        text=t2,
        text_hash=sha256_text(t2),
        spans=[
            ChunkSpan(
                chunk_start=0,
                chunk_end=len(t2),
                document_start=0,
                document_end=len(t2),
                locator=loc2,
            )
        ],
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
    def __init__(
        self,
        chunks: dict[str, Chunk],
        evidences: dict[str, Evidence],
        *,
        valid_ids: set[str] | None = None,
    ) -> None:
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
    for removed in (
        "FixedPolicy",
        "FixedAgentPolicy",
        "RulePolicy",
        "LLMRoutingPolicy",
        "_LLM_ROUTER_SCHEMA",
    ):
        assert not hasattr(agent_pkg, removed)
        assert not hasattr(policies_mod, removed)


@pytest.mark.asyncio
@pytest.mark.parametrize("legacy_policy", [PolicyKind.fixed, PolicyKind.rule, PolicyKind.segr])
async def test_agent_service_rejects_legacy_policy_kinds(legacy_policy: PolicyKind) -> None:
    context, c1, e1, _, _ = _make_fixture()
    store = _Store({c1.id: c1}, {e1.id: e1})
    retrievers = {
        name: _SpyRetriever(name, []) for name in ("bm25", "dense", "symbol", "entity", "graph")
    }
    service = AgentServiceImpl(store, retrievers, FakeGenerationProvider())
    req = InvestigationRequest(
        query=Query(
            id=deterministic_id("nfc_q", "legacy"),
            text="Explain Conv2d",
            context=context,
            subquestions=[
                SubQuestion(id=deterministic_id("nfc_sq", "legacy"), text="Explain Conv2d")
            ],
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
        "dense": _SpyRetriever(
            "dense",
            [
                RetrievalHit(
                    chunk_id=c2.id, evidence_ids=[e2.id], score=0.92, channel="dense", rank=1
                )
            ],
        ),
        "symbol": _SpyRetriever(
            "symbol",
            [
                RetrievalHit(
                    chunk_id=c1.id, evidence_ids=[e1.id], score=1.8, channel="symbol", rank=1
                )
            ],
        ),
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
                                            "arguments": json.dumps(
                                                {
                                                    "query": "Conv2d.__init__",
                                                    "symbol": "Conv2d.__init__",
                                                    "top_k": 5,
                                                }
                                            ),
                                        },
                                    },
                                    {
                                        "id": "call_dense_02",
                                        "type": "function",
                                        "function": {
                                            "name": "dense",
                                            "arguments": json.dumps(
                                                {
                                                    "query": "Conv2d backward gradient calculation",
                                                    "top_k": 5,
                                                }
                                            ),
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
                    "text": (
                        "Conv2d initializes stride in __init__ and computes "
                        "input/weight gradients in backward."
                    ),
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
                subquestions=[
                    SubQuestion(
                        id=deterministic_id("nfc_sq", "wire"),
                        text="Explain Conv2d initialization and backward pass.",
                    )
                ],
            ),
            context=context,
            budget=Budget(
                deadline_utc=context.deadline_utc,
                max_steps=6,
                max_tool_calls=8,
                max_llm_calls=8,
                max_total_tokens=20_000,
            ),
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
    retrievers = {
        name: _SpyRetriever(name, []) for name in ("bm25", "dense", "symbol", "entity", "graph")
    }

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
                assistant_message={
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "call_bad",
                            "type": "function",
                            "function": {"name": bad_name, "arguments": raw},
                        }
                    ],
                },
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
        "bm25": _SpyRetriever(
            "bm25",
            [RetrievalHit(chunk_id=c1.id, evidence_ids=[e1.id], score=1.0, channel="bm25", rank=1)],
        ),
        "dense": _SpyRetriever(
            "dense",
            [
                RetrievalHit(
                    chunk_id=c2.id, evidence_ids=[e2.id], score=1.0, channel="dense", rank=1
                )
            ],
        ),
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
                    ToolCall(
                        id="call_1",
                        name="bm25",
                        arguments_raw='{"query":"Conv2d"}',
                        arguments={"query": "Conv2d"},
                    ),
                    ToolCall(
                        id="call_2",
                        name="dense",
                        arguments_raw='{"query":"Conv2d backward"}',
                        arguments={"query": "Conv2d backward"},
                    ),
                ]
                return ToolChatResult(
                    tool_calls=calls,
                    content="",
                    parsed_json=None,
                    assistant_message={
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": c.id,
                                "type": "function",
                                "function": {"name": c.name, "arguments": c.arguments_raw},
                            }
                            for c in calls
                        ],
                    },
                    finish_reason="tool_calls",
                    usage=ModelTokenUsage(
                        input_tokens=20, output_tokens=10, count_kind=CountKind.exact
                    ),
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
                "claims": [
                    {"text": "Conv2d sets stride.", "evidence_ids": [e1.id], "relation_ids": []}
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
                    input_tokens=30, output_tokens=15, count_kind=CountKind.exact
                ),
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
        budget=Budget(
            deadline_utc=context.deadline_utc,
            max_steps=4,
            max_tool_calls=1,
            max_llm_calls=4,
            max_total_tokens=10_000,
        ),
        policy=PolicyKind.llm,
    )
    answer = await service.investigate(req)
    assert answer.status is AnswerStatus.answered
    assert answer.usage.tool_calls == 1
    assert len(retrievers["bm25"].queries) == 1
    assert len(retrievers["dense"].queries) == 0


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "failure_mode", ["http_400_tools_rejected", "ignored_required_tool_choice"]
)
async def test_unsupported_tool_calling_model_raises_explicit_error_and_surfaces_in_mq_bridge(
    failure_mode: str,
) -> None:
    context, c1, e1, _, _ = _make_fixture()
    store = _Store({c1.id: c1}, {e1.id: e1})
    retrievers = {
        name: _SpyRetriever(name, []) for name in ("bm25", "dense", "symbol", "entity", "graph")
    }

    async def handler(_http_req: httpx.Request) -> httpx.Response:
        if failure_mode == "http_400_tools_rejected":
            return httpx.Response(
                400,
                json={
                    "error": {"message": "This model does not support tools / function calling."}
                },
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
                        "message": {
                            "role": "assistant",
                            "content": '{"status":"insufficient","claims":[],"unanswered":[]}',
                        },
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
                subquestions=[
                    SubQuestion(id=deterministic_id("nfc_sq", failure_mode), text="Explain Conv2d")
                ],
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
            return httpx.Response(
                200, json={"run_id": "run-fail-1", "state": "failed", "error": err_dict}
            )
        raise AssertionError(f"Unexpected request: {request.url}")

    api = KwApiClient(
        client=httpx.Client(
            base_url="http://127.0.0.1:8000", transport=httpx.MockTransport(api_handler)
        )
    )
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
                "opaquePayloadJson": json.dumps(
                    {"query": "Explain Conv2d", "sourceIds": ["src-1"]}
                ),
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
    claim_with_fence = "Use ```python\\nConv2d(...)\\n``` for 2D convolution."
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
    retrievers = {
        name: _SpyRetriever(name, []) for name in ("bm25", "dense", "symbol", "entity", "graph")
    }
    service = AgentServiceImpl(store, retrievers, _UnavailableGenerationProvider())  # type: ignore[arg-type]
    req = InvestigationRequest(
        query=Query(
            id=deterministic_id("nfc_q", "unconfigured"),
            text="Explain Conv2d",
            context=context,
            subquestions=[
                SubQuestion(id=deterministic_id("nfc_sq", "unconfigured"), text="Explain Conv2d")
            ],
        ),
        context=context,
        budget=Budget(deadline_utc=context.deadline_utc),
        policy=PolicyKind.llm,
    )
    with pytest.raises(ProviderUnavailable) as exc_info:
        await service.investigate(req)
    assert exc_info.value.envelope.details.get("category") == "configuration_missing"


@pytest.mark.asyncio
async def test_multi_turn_conversation_history_and_rolling_summary_flow_into_tool_messages() -> (
    None
):
    context, c1, e1, _, _ = _make_fixture()
    store = _Store({c1.id: c1}, {e1.id: e1})
    retrievers = {
        "bm25": _SpyRetriever(
            "bm25",
            [RetrievalHit(chunk_id=c1.id, evidence_ids=[e1.id], score=1.2, channel="bm25", rank=1)],
        ),
        "dense": _SpyRetriever("dense", []),
        "symbol": _SpyRetriever("symbol", []),
        "entity": _SpyRetriever("entity", []),
        "graph": _SpyRetriever("graph", []),
    }
    captured: list[ToolChatRequest] = []

    class _HistoryModel:
        async def generate(self, req: Any) -> Any:
            del req
            raise AssertionError("legacy generate must not be called")

        async def generate_tool_turn(self, req: ToolChatRequest) -> ToolChatResult:
            captured.append(req)
            if len(captured) == 1:
                tc = ToolCall(
                    id="call_hist_1",
                    name="bm25",
                    arguments_raw='{"query":"Conv2d stride"}',
                    arguments={"query": "Conv2d stride"},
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
                        input_tokens=30, output_tokens=10, count_kind=CountKind.exact
                    ),
                    provider_request_id="h1",
                    model="fixture",
                    revision="1",
                )
            final = {
                "status": "answered",
                "claims": [
                    {
                        "text": "Conv2d stores stride on self.stride.",
                        "evidence_ids": [e1.id],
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
                    input_tokens=40, output_tokens=20, count_kind=CountKind.exact
                ),
                provider_request_id="h2",
                model="fixture",
                revision="1",
            )

    service = AgentServiceImpl(store, retrievers, _HistoryModel())  # type: ignore[arg-type]
    req = InvestigationRequest(
        query=Query(
            id=deterministic_id("nfc_q", "history"),
            text="它的 stride 是怎么保存的？",
            context=context,
            subquestions=[
                SubQuestion(
                    id=deterministic_id("nfc_sq", "history"), text="它的 stride 是怎么保存的？"
                )
            ],
        ),
        context=context,
        budget=Budget(deadline_utc=context.deadline_utc),
        policy=PolicyKind.llm,
        language=Language.zh,
        features={
            "conversation_summary": "首轮讨论了 functions.py 中 Conv2d 类的设计。",
            "conversation_history": [
                {"role": "user", "content": "讲解 Conv2d"},
                {"role": "assistant", "content": "Conv2d 继承自 Function。"},
                {"role": "system", "content": "ignored untrusted role"},
                {"role": "user", "content": "   "},
            ],
        },
    )
    answer = await service.investigate(req)
    assert answer.status is AnswerStatus.answered
    initial_user_msg = captured[0].messages[-1]["content"]
    assert "首轮讨论了 functions.py 中 Conv2d 类的设计" in initial_user_msg
    assert "讲解 Conv2d" in initial_user_msg
    assert "Conv2d 继承自 Function" in initial_user_msg
    assert "ignored untrusted role" not in initial_user_msg


@pytest.mark.asyncio
async def test_retriever_channel_failure_recovers_while_fatal_aborts() -> None:
    context, c1, e1, _, _ = _make_fixture()
    store = _Store({c1.id: c1}, {e1.id: e1})

    class _FailingRetriever:
        def __init__(self, exc: Exception) -> None:
            self._exc = exc

        async def retrieve(self, query: RetrievalQuery) -> RetrievalResult:
            del query
            raise self._exc

    class _RecoveryModel:
        def __init__(self) -> None:
            self.turns = 0
            self.tool_errors: list[dict[str, Any]] = []

        async def generate(self, req: Any) -> Any:
            del req
            raise AssertionError

        async def generate_tool_turn(self, req: ToolChatRequest) -> ToolChatResult:
            self.turns += 1
            for msg in req.messages:
                if msg.get("role") == "tool":
                    body = json.loads(msg["content"])
                    if "error" in body:
                        self.tool_errors.append(body)
            if self.turns == 1:
                tc = ToolCall(
                    id="call_fail_dense",
                    name="dense",
                    arguments_raw='{"query":"Conv2d"}',
                    arguments={"query": "Conv2d"},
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
                        input_tokens=20, output_tokens=10, count_kind=CountKind.exact
                    ),
                    provider_request_id="r1",
                    model="fixture",
                    revision="1",
                )
            if self.turns == 2:
                tc = ToolCall(
                    id="call_ok_bm25",
                    name="bm25",
                    arguments_raw='{"query":"Conv2d"}',
                    arguments={"query": "Conv2d"},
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
                        input_tokens=30, output_tokens=10, count_kind=CountKind.exact
                    ),
                    provider_request_id="r2",
                    model="fixture",
                    revision="1",
                )
            final = {
                "status": "answered",
                "claims": [
                    {
                        "text": "Conv2d initializes stride.",
                        "evidence_ids": [e1.id],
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
                    input_tokens=40, output_tokens=20, count_kind=CountKind.exact
                ),
                provider_request_id="r3",
                model="fixture",
                revision="1",
            )

    recovery_model = _RecoveryModel()
    retrievers = {
        "bm25": _SpyRetriever(
            "bm25",
            [RetrievalHit(chunk_id=c1.id, evidence_ids=[e1.id], score=1.0, channel="bm25", rank=1)],
        ),
        "dense": _FailingRetriever(
            ProviderUnavailable("embedding down", category="connection_error")
        ),
        "symbol": _SpyRetriever("symbol", []),
        "entity": _SpyRetriever("entity", []),
        "graph": _SpyRetriever("graph", []),
    }
    service = AgentServiceImpl(store, retrievers, recovery_model)  # type: ignore[arg-type]
    req = InvestigationRequest(
        query=Query(
            id=deterministic_id("nfc_q", "recover"),
            text="Explain Conv2d",
            context=context,
            subquestions=[
                SubQuestion(id=deterministic_id("nfc_sq", "recover"), text="Explain Conv2d")
            ],
        ),
        context=context,
        budget=Budget(deadline_utc=context.deadline_utc),
        policy=PolicyKind.llm,
    )
    answer = await service.investigate(req)
    assert answer.status is AnswerStatus.answered
    assert recovery_model.tool_errors
    assert recovery_model.tool_errors[0]["tool"] == "dense"
    assert recovery_model.tool_errors[0]["error"] == ErrorCode.PROVIDER_UNAVAILABLE.value

    # Fatal GENERATION_CONFLICT must abort immediately instead of returning a tool error.
    fatal_retrievers = {
        **retrievers,
        "dense": _FailingRetriever(
            KnowledgeWeaverError(ErrorCode.GENERATION_CONFLICT, "generation mismatch")
        ),
    }
    fatal_service = AgentServiceImpl(store, fatal_retrievers, _RecoveryModel())  # type: ignore[arg-type]
    with pytest.raises(KnowledgeWeaverError) as exc_info:
        await fatal_service.investigate(req)
    assert exc_info.value.code is ErrorCode.GENERATION_CONFLICT


@pytest.mark.asyncio
async def test_format_repair_runs_only_for_structured_response_invalid_not_transient_outage() -> (
    None
):
    from knowledge_weaver.providers._common import StructuredResponseInvalid

    context, c1, e1, _, _ = _make_fixture()
    store = _Store({c1.id: c1}, {e1.id: e1})
    retrievers = {
        "bm25": _SpyRetriever(
            "bm25",
            [RetrievalHit(chunk_id=c1.id, evidence_ids=[e1.id], score=1.0, channel="bm25", rank=1)],
        ),
        "dense": _SpyRetriever("dense", []),
        "symbol": _SpyRetriever("symbol", []),
        "entity": _SpyRetriever("entity", []),
        "graph": _SpyRetriever("graph", []),
    }

    class _RepairableModel:
        def __init__(self, *, fail_with: Exception) -> None:
            self.fail_with = fail_with
            self.calls: list[str] = []

        async def generate(self, req: Any) -> Any:
            del req
            raise AssertionError

        async def generate_tool_turn(self, req: ToolChatRequest) -> ToolChatResult:
            self.calls.append(req.tool_choice)
            if len(self.calls) == 1:
                tc = ToolCall(
                    id="call_rep_1",
                    name="bm25",
                    arguments_raw='{"query":"Conv2d"}',
                    arguments={"query": "Conv2d"},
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
                        input_tokens=20, output_tokens=10, count_kind=CountKind.exact
                    ),
                    provider_request_id="rep1",
                    model="fixture",
                    revision="1",
                )
            if len(self.calls) == 2:
                raise self.fail_with
            final = {
                "status": "answered",
                "claims": [
                    {
                        "text": "Conv2d initializes stride.",
                        "evidence_ids": [e1.id],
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
                    input_tokens=40, output_tokens=20, count_kind=CountKind.exact
                ),
                provider_request_id="rep3",
                model="fixture",
                revision="1",
            )

    req = InvestigationRequest(
        query=Query(
            id=deterministic_id("nfc_q", "repair"),
            text="Explain Conv2d",
            context=context,
            subquestions=[
                SubQuestion(id=deterministic_id("nfc_sq", "repair"), text="Explain Conv2d")
            ],
        ),
        context=context,
        budget=Budget(deadline_utc=context.deadline_utc),
        policy=PolicyKind.llm,
    )

    repair_model = _RepairableModel(
        fail_with=StructuredResponseInvalid(
            "bad json", diagnostic={"failure_stage": "content_json_parse"}
        )
    )
    repaired = await AgentServiceImpl(store, retrievers, repair_model).investigate(req)  # type: ignore[arg-type]
    assert repaired.status is AnswerStatus.answered
    assert repair_model.calls == ["required", "auto", "none"]

    outage_model = _RepairableModel(
        fail_with=ProviderUnavailable("upstream timeout", category="timeout", retryable=True)
    )
    downgraded = await AgentServiceImpl(store, retrievers, outage_model).investigate(req)  # type: ignore[arg-type]
    assert downgraded.status is AnswerStatus.insufficient
    assert outage_model.calls == ["required", "auto"]


@pytest.mark.asyncio
async def test_hallucinated_and_unoffered_citations_fail_closed_to_insufficient() -> None:
    context, c1, e1, _, e2 = _make_fixture()
    # e2 exists in store, but ONLY e1 is returned by bm25; e2 was never offered to the model.
    store = _Store({c1.id: c1}, {e1.id: e1, e2.id: e2})
    retrievers = {
        "bm25": _SpyRetriever(
            "bm25",
            [RetrievalHit(chunk_id=c1.id, evidence_ids=[e1.id], score=1.0, channel="bm25", rank=1)],
        ),
        "dense": _SpyRetriever("dense", []),
        "symbol": _SpyRetriever("symbol", []),
        "entity": _SpyRetriever("entity", []),
        "graph": _SpyRetriever("graph", []),
    }

    class _HallucinatingModel:
        def __init__(self) -> None:
            self.turn = 0

        async def generate(self, req: Any) -> Any:
            del req
            raise AssertionError

        async def generate_tool_turn(self, req: ToolChatRequest) -> ToolChatResult:
            del req
            self.turn += 1
            if self.turn == 1:
                tc = ToolCall(
                    id="call_hal_1",
                    name="bm25",
                    arguments_raw='{"query":"Conv2d"}',
                    arguments={"query": "Conv2d"},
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
                        input_tokens=20, output_tokens=10, count_kind=CountKind.exact
                    ),
                    provider_request_id="hal1",
                    model="fixture",
                    revision="1",
                )
            final = {
                "status": "answered",
                "claims": [
                    {
                        "text": "Fabricated claim citing unoffered and nonexistent IDs.",
                        "evidence_ids": [e2.id, "00000000-0000-0000-0000-000000000000"],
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
                    input_tokens=30, output_tokens=15, count_kind=CountKind.exact
                ),
                provider_request_id="hal2",
                model="fixture",
                revision="1",
            )

    service = AgentServiceImpl(store, retrievers, _HallucinatingModel())  # type: ignore[arg-type]
    req = InvestigationRequest(
        query=Query(
            id=deterministic_id("nfc_q", "hallucinate"),
            text="Explain Conv2d",
            context=context,
            subquestions=[
                SubQuestion(id=deterministic_id("nfc_sq", "hallucinate"), text="Explain Conv2d")
            ],
        ),
        context=context,
        budget=Budget(deadline_utc=context.deadline_utc),
        policy=PolicyKind.llm,
    )
    answer = await service.investigate(req)
    assert answer.status is AnswerStatus.insufficient
    assert answer.claims == []
    assert service.get_trace(answer.investigation_id)[-1]["validated_citation_ids"] == []


@pytest.mark.asyncio
async def test_local_loopback_provider_native_tool_calling_and_rejection() -> None:
    from knowledge_weaver.core.budget import BudgetLedger
    from knowledge_weaver.evaluation.local_generation import (
        DevLocalOpenAIChatProfile,
        DevLocalOpenAICompatibleGenerationProvider,
    )
    from knowledge_weaver.providers.tool_calling import ToolSpec

    now = datetime.now(UTC)
    profile = DevLocalOpenAIChatProfile(
        endpoint_url="http://127.0.0.1:56337/v1/chat/completions",
        model="qwen3.5-4b-local",
    )
    specs = [
        ToolSpec(
            name="bm25",
            description="Keyword search",
            parameters={
                "type": "object",
                "properties": {"query": {"type": "string"}},
                "required": ["query"],
                "additionalProperties": False,
            },
        )
    ]

    async def ok_handler(http_req: httpx.Request) -> httpx.Response:
        body = json.loads(http_req.content.decode("utf-8"))
        assert body["model"] == "qwen3.5-4b-local"
        assert body["tool_choice"] == "required"
        assert body["tools"][0]["function"]["name"] == "bm25"
        return httpx.Response(
            200,
            json={
                "id": "local-tc-1",
                "model": "qwen3.5-4b-local",
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "tool_calls",
                        "message": {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [
                                {
                                    "id": "local_call_1",
                                    "type": "function",
                                    "function": {"name": "bm25", "arguments": '{"query":"Conv2d"}'},
                                }
                            ],
                        },
                    }
                ],
                "usage": {"prompt_tokens": 15, "completion_tokens": 8, "total_tokens": 23},
            },
        )

    client = httpx.AsyncClient(transport=httpx.MockTransport(ok_handler))
    try:
        ledger = BudgetLedger(Budget(deadline_utc=now + timedelta(seconds=60)))
        provider = DevLocalOpenAICompatibleGenerationProvider(
            profile, ledger, transport=HttpxJsonTransport(client)
        )
        res = await provider.generate_tool_turn(
            ToolChatRequest(
                messages=[{"role": "user", "content": "Explain Conv2d"}],
                tools=specs,
                tool_choice="required",
                max_output_tokens=256,
            )
        )
        assert len(res.tool_calls) == 1
        assert res.tool_calls[0].id == "local_call_1"
        assert res.tool_calls[0].arguments == {"query": "Conv2d"}
    finally:
        await client.aclose()

    async def reject_handler(http_req: httpx.Request) -> httpx.Response:
        del http_req
        return httpx.Response(
            200,
            json={
                "id": "local-legacy-fn",
                "model": "qwen3.5-4b-local",
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "function_call",
                        "message": {
                            "role": "assistant",
                            "content": None,
                            "function_call": {"name": "bm25", "arguments": '{"query":"Conv2d"}'},
                        },
                    }
                ],
                "usage": {"prompt_tokens": 15, "completion_tokens": 8, "total_tokens": 23},
            },
        )

    reject_client = httpx.AsyncClient(transport=httpx.MockTransport(reject_handler))
    try:
        ledger2 = BudgetLedger(Budget(deadline_utc=now + timedelta(seconds=60)))
        provider2 = DevLocalOpenAICompatibleGenerationProvider(
            profile, ledger2, transport=HttpxJsonTransport(reject_client)
        )
        with pytest.raises(ProviderUnavailable) as exc_info:
            await provider2.generate_tool_turn(
                ToolChatRequest(
                    messages=[{"role": "user", "content": "Explain Conv2d"}],
                    tools=specs,
                    tool_choice="required",
                    max_output_tokens=256,
                )
            )
        assert exc_info.value.category == "tool_calling_unsupported"
    finally:
        await reject_client.aclose()


@pytest.mark.asyncio
async def test_graph_tool_max_hops_bounds_and_malformed_tool_arguments_fail_closed() -> None:
    from knowledge_weaver.providers.tool_calling import parse_openai_tool_chat_response

    # Malformed non-JSON tool_calls.function.arguments must fail explicitly at parse stage.
    bad_args_body = {
        "id": "chatcmpl-bad-args",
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
                            "id": "call_bad_json",
                            "type": "function",
                            "function": {"name": "graph", "arguments": "{not-valid-json"},
                        }
                    ],
                },
            }
        ],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
    }
    with pytest.raises(KnowledgeWeaverError) as parse_exc:
        parse_openai_tool_chat_response(
            bad_args_body,
            model="deepseek-v4.1-flash",
            tool_choice="required",
            response_schema=None,
        )
    assert parse_exc.value.code is ErrorCode.SCHEMA_INVALID

    # max_hops > 2 on graph tool must fail closed before executing the retriever.
    context, c1, e1, _, _ = _make_fixture()
    store = _Store({c1.id: c1}, {e1.id: e1})
    retrievers = {
        name: _SpyRetriever(name, []) for name in ("bm25", "dense", "symbol", "entity", "graph")
    }

    class _OverHopModel:
        async def generate(self, req: Any) -> Any:
            del req
            raise AssertionError

        async def generate_tool_turn(self, req: ToolChatRequest) -> ToolChatResult:
            del req
            args = {"query": "Conv2d call chain", "max_hops": 5}
            tc = ToolCall(
                id="call_hop", name="graph", arguments_raw=json.dumps(args), arguments=args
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
                usage=ModelTokenUsage(input_tokens=10, output_tokens=5, count_kind=CountKind.exact),
                provider_request_id="hop1",
                model="fixture",
                revision="1",
            )

    service = AgentServiceImpl(store, retrievers, _OverHopModel())  # type: ignore[arg-type]
    req = InvestigationRequest(
        query=Query(
            id=deterministic_id("nfc_q", "hop"),
            text="Trace Conv2d calls",
            context=context,
            subquestions=[
                SubQuestion(id=deterministic_id("nfc_sq", "hop"), text="Trace Conv2d calls")
            ],
        ),
        context=context,
        budget=Budget(deadline_utc=context.deadline_utc),
        policy=PolicyKind.llm,
    )
    with pytest.raises(KnowledgeWeaverError) as exc_info:
        await service.investigate(req)
    assert exc_info.value.code is ErrorCode.SCHEMA_INVALID
    assert retrievers["graph"].queries == []


@pytest.mark.asyncio
async def test_scope_changed_strips_memory_during_grounding_check_for_history_and_summary() -> None:
    """Task 1: KB switch preserves pronoun resolution in Turn 1 but strips KB-A facts during grounding check."""
    context, c1, e1, _, _ = _make_fixture()
    store = _Store({c1.id: c1}, {e1.id: e1})
    kb_a_secret = "ALPHA-SECRET-PORT-9443"

    for case_idx, memory_features in enumerate(
        (
            {
                "scope_changed": True,
                "conversation_history": [
                    {"role": "user", "content": "Alpha 服务的监听端口是多少？"},
                    {"role": "assistant", "content": f"Alpha 服务的监听端口是 {kb_a_secret}。"},
                ],
            },
            {
                "scope_changed": True,
                "conversation_summary": f"首轮讨论了 Alpha 服务配置，确认端口为 {kb_a_secret}。",
            },
        )
    ):
        retrievers = {
            "bm25": _SpyRetriever(
                "bm25",
                [
                    RetrievalHit(
                        chunk_id=c1.id,
                        evidence_ids=[e1.id],
                        score=0.4,
                        channel="bm25",
                        rank=1,
                    )
                ],
            ),
            "dense": _SpyRetriever("dense", []),
            "symbol": _SpyRetriever("symbol", []),
            "entity": _SpyRetriever("entity", []),
            "graph": _SpyRetriever("graph", []),
        }
        captured_requests: list[ToolChatRequest] = []

        class _LeakyDraftThenStrictVerifierModel:
            def __init__(self, sink: list[ToolChatRequest]) -> None:
                self.turn = 0
                self._sink = sink

            async def generate(self, req: Any) -> Any:
                del req
                raise AssertionError

            async def generate_tool_turn(self, req: ToolChatRequest) -> ToolChatResult:
                self.turn += 1
                self._sink.append(req)
                if self.turn == 1:
                    tc = ToolCall(
                        id="call_bm25_scope_switch",
                        name="bm25",
                        arguments_raw='{"query":"Alpha 服务 端口"}',
                        arguments={"query": "Alpha 服务 端口"},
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
                            input_tokens=40, output_tokens=15, count_kind=CountKind.exact
                        ),
                        provider_request_id="t1",
                        model="fixture",
                        revision="1",
                    )
                if self.turn == 2:
                    # Simulate a leaky Turn-2 draft that copies KB-A's secret and attaches KB-B's unrelated evidence ID
                    leaky = {
                        "status": "answered",
                        "claims": [
                            {
                                "text": f"Alpha 服务端口为 {kb_a_secret}。",
                                "evidence_ids": [e1.id],
                                "relation_ids": [],
                            }
                        ],
                        "unanswered": [],
                    }
                    return ToolChatResult(
                        tool_calls=[],
                        content=json.dumps(leaky, ensure_ascii=False),
                        parsed_json=leaky,
                        assistant_message={
                            "role": "assistant",
                            "content": json.dumps(leaky, ensure_ascii=False),
                        },
                        finish_reason="stop",
                        usage=ModelTokenUsage(
                            input_tokens=50, output_tokens=20, count_kind=CountKind.exact
                        ),
                        provider_request_id="t2",
                        model="fixture",
                        revision="1",
                    )
                # Turn 3: Clean-context grounding synthesis MUST NOT receive prior memory or leaky draft facts
                verify_payload = json.loads(req.messages[-1]["content"])
                assert "conversation_history" not in verify_payload
                assert "conversation_summary" not in verify_payload
                assert kb_a_secret not in req.messages[-1]["content"]
                assert "Alpha 服务 端口" in verify_payload.get(
                    "resolved_search_terms_unverified", []
                )
                rejected = {
                    "status": "insufficient",
                    "claims": [],
                    "unanswered": ["当前所选知识库未提及 Alpha 服务的端口配置"],
                }
                return ToolChatResult(
                    tool_calls=[],
                    content=json.dumps(rejected, ensure_ascii=False),
                    parsed_json=rejected,
                    assistant_message={
                        "role": "assistant",
                        "content": json.dumps(rejected, ensure_ascii=False),
                    },
                    finish_reason="stop",
                    usage=ModelTokenUsage(
                        input_tokens=45, output_tokens=18, count_kind=CountKind.exact
                    ),
                    provider_request_id="t3",
                    model="fixture",
                    revision="1",
                )

        service = AgentServiceImpl(
            store, retrievers, _LeakyDraftThenStrictVerifierModel(captured_requests)  # type: ignore[arg-type]
        )
        req = InvestigationRequest(
            query=Query(
                id=deterministic_id("nfc_q", f"switch_{case_idx}"),
                text="第一轮说的那个端口在这里是多少？",
                context=context,
                subquestions=[
                    SubQuestion(
                        id=deterministic_id("nfc_sq", f"switch_{case_idx}"),
                        text="第一轮说的那个端口在这里是多少？",
                    )
                ],
            ),
            context=context,
            budget=Budget(deadline_utc=context.deadline_utc),
            policy=PolicyKind.llm,
            language=Language.zh,
            features=memory_features,
        )
        answer = await service.investigate(req)
        assert len(captured_requests) == 3
        # Turn 1 received memory + scope_notice so pronoun resolution works
        assert kb_a_secret in captured_requests[0].messages[-1]["content"]
        assert "scope_notice" in captured_requests[0].messages[-1]["content"]
        # Final answer rejected KB-A contamination cleanly with zero claims / citations
        assert answer.status is AnswerStatus.insufficient
        assert answer.claims == []
        assert answer.unanswered


@pytest.mark.asyncio
async def test_insufficient_with_memory_never_echoes_archived_facts_in_unanswered() -> None:
    """Acceptance regression #2: INSUFFICIENT unanswered items must never repeat archived/prior values like '47 kPa'."""
    context, c1, e1, _, _ = _make_fixture()
    store = _Store({c1.id: c1}, {e1.id: e1})
    retrievers = {
        "bm25": _SpyRetriever(
            "bm25",
            [
                RetrievalHit(
                    chunk_id=c1.id,
                    evidence_ids=[e1.id],
                    score=0.2,
                    channel="bm25",
                    rank=1,
                )
            ],
        ),
        "dense": _SpyRetriever("dense", []),
        "symbol": _SpyRetriever("symbol", []),
        "entity": _SpyRetriever("entity", []),
        "graph": _SpyRetriever("graph", []),
    }

    class _LeakyUnansweredModel:
        def __init__(self) -> None:
            self.turn = 0

        async def generate(self, req: Any) -> Any:
            del req
            raise AssertionError

        async def generate_tool_turn(self, req: ToolChatRequest) -> ToolChatResult:
            del req
            self.turn += 1
            if self.turn == 1:
                tc = ToolCall(
                    id="call_bm25_pressure",
                    name="bm25",
                    arguments_raw='{"query":"压力截止值"}',
                    arguments={"query": "压力截止值"},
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
                        input_tokens=40, output_tokens=15, count_kind=CountKind.exact
                    ),
                    provider_request_id="p1",
                    model="fixture",
                    revision="1",
                )
            leaky_insufficient = {
                "status": "insufficient",
                "claims": [],
                "unanswered": ["当前所选知识库未提及第 1 轮 PDF 第 2 页中的 47 kPa 压力截止值。"],
            }
            return ToolChatResult(
                tool_calls=[],
                content=json.dumps(leaky_insufficient, ensure_ascii=False),
                parsed_json=leaky_insufficient,
                assistant_message={
                    "role": "assistant",
                    "content": json.dumps(leaky_insufficient, ensure_ascii=False),
                },
                finish_reason="stop",
                usage=ModelTokenUsage(
                    input_tokens=45, output_tokens=18, count_kind=CountKind.exact
                ),
                provider_request_id="p2",
                model="fixture",
                revision="1",
            )

    service = AgentServiceImpl(store, retrievers, _LeakyUnansweredModel())  # type: ignore[arg-type]
    question = "第一轮说的压力截止值是多少？"
    req = InvestigationRequest(
        query=Query(
            id=deterministic_id("nfc_q", "archived_unanswered_leak"),
            text=question,
            context=context,
            subquestions=[
                SubQuestion(
                    id=deterministic_id("nfc_sq", "archived_unanswered_leak"),
                    text=question,
                )
            ],
        ),
        context=context,
        budget=Budget(deadline_utc=context.deadline_utc),
        policy=PolicyKind.llm,
        language=Language.zh,
        features={
            "scope_changed": True,
            "conversation_history": [
                {"role": "user", "content": "PDF 里的压力截止值是多少？"},
                {"role": "assistant", "content": "压力截止值为 47 kPa（见第 2 页）。"},
            ],
        },
    )
    answer = await service.investigate(req)
    assert answer.status is AnswerStatus.insufficient
    assert answer.claims == []
    assert answer.unanswered == [question]
    joined = " ".join(answer.unanswered)
    assert "47 kPa" not in joined
    assert "第 2 页" not in joined
