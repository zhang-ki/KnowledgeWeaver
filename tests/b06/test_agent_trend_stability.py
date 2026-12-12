"""Regression tests for 3-revision trend analysis stability and grounded synthesis recovery."""

from __future__ import annotations

import json
from collections.abc import Mapping
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest

from knowledge_weaver.agent.evidence import EvidenceEntry, EvidenceLedger
from knowledge_weaver.agent.evidence_selection import (
    _build_verified_evidence_catalog,
    _extract_evidence_ids_from_json,
)
from knowledge_weaver.agent.service import AgentServiceImpl
from knowledge_weaver.agent.synthesis_messages import _shrink_tool_message_content
from knowledge_weaver.agent.tool_messages import _format_extended_tool_message_content
from knowledge_weaver.core.errors import ProviderUnavailable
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
    StopReason,
    StructureType,
    SubQuestion,
    Usage,
)
from knowledge_weaver.providers._common import StructuredResponseInvalid
from knowledge_weaver.providers.tool_calling import (
    ToolCall,
    ToolChatRequest,
    ToolChatResult,
    ToolSpec,
)
from knowledge_weaver.tools.registry import (
    ExtendedToolRegistry,
    ToolExecutionContext,
    ToolExecutionResult,
)


def _tool_call_result(calls: list[ToolCall], *, req_id: str) -> ToolChatResult:
    return ToolChatResult(
        tool_calls=calls,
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
                for tc in calls
            ],
        },
        finish_reason="tool_calls",
        usage=ModelTokenUsage(input_tokens=120, output_tokens=40, count_kind=CountKind.exact),
        provider_request_id=req_id,
        model="deepseek-v4.1-flash",
        revision="deepseek-v4.1-flash",
    )


def _answer_result(payload: dict[str, Any], *, req_id: str) -> ToolChatResult:
    raw = json.dumps(payload, ensure_ascii=False)
    return ToolChatResult(
        tool_calls=[],
        content=raw,
        parsed_json=payload,
        assistant_message={"role": "assistant", "content": raw},
        finish_reason="stop",
        usage=ModelTokenUsage(input_tokens=200, output_tokens=90, count_kind=CountKind.exact),
        provider_request_id=req_id,
        model="deepseek-v4.1-flash",
        revision="deepseek-v4.1-flash",
    )


def _make_evidence(
    tag: str, *, path: str, qualname: str, line: int, quote: str
) -> tuple[Chunk, Evidence]:
    doc_id = deterministic_id("trend_doc", f"{tag}:{path}")
    chunk_id = deterministic_id("trend_chunk", tag)
    prov_id = deterministic_id("trend_prov", tag)
    loc = PythonLocator(path=path, line_start=line, line_end=line + 3, qualname=qualname)
    chunk = Chunk(
        id=chunk_id,
        document_id=doc_id,
        is_leaf=True,
        text=quote,
        text_hash=sha256_text(quote),
        spans=[
            ChunkSpan(
                chunk_start=0,
                chunk_end=len(quote),
                document_start=0,
                document_end=len(quote),
                locator=loc,
            )
        ],
        structure_type=StructureType.code,
        chunker_fingerprint="trend-v1",
    )
    ev = Evidence(
        id=deterministic_id("trend_ev", tag),
        chunk_id=chunk_id,
        start=0,
        end=len(quote),
        quote=quote,
        locator=loc,
        provenance_id=prov_id,
    )
    return chunk, ev


class _TrendFixture:
    """Three-revision pricing/audit repo fixture mimicking Round 7 CHECK [4C]."""

    def __init__(self) -> None:
        now = datetime.now(UTC)
        self.context = QueryContext(
            corpus_id=deterministic_id("trend_corpus", "1"),
            generation_id=deterministic_id("trend_gen", "3"),
            request_id=deterministic_id("trend_req", "1"),
            deadline_utc=now + timedelta(minutes=2),
        )
        self.source_id = deterministic_id("trend_src", "repo")
        self.rev1_id = deterministic_id("trend_rev", "v1")
        self.rev2_id = deterministic_id("trend_rev", "v2")
        self.rev3_id = deterministic_id("trend_rev", "v3")

        self.c_v1_pricing, self.ev_v1_pricing = _make_evidence(
            "v1_pricing",
            path="src/pricing.py",
            qualname="calculate_total",
            line=1,
            quote="def calculate_total(price: float, qty: int) -> float: return price * qty * 1.05",
        )
        self.c_v2_pricing, self.ev_v2_pricing = _make_evidence(
            "v2_pricing",
            path="src/pricing.py",
            qualname="calculate_total",
            line=1,
            quote=(
                "def calculate_total(price: float, qty: int, vip: bool = False) -> float: "
                "return apply_tiered_discount(price * qty, vip) * 1.08"
            ),
        )
        self.c_v3_pricing, self.ev_v3_pricing = _make_evidence(
            "v3_pricing",
            path="src/pricing.py",
            qualname="calculate_total",
            line=1,
            quote=(
                "def calculate_total(price: float, qty: int, vip: bool = False, "
                "currency: str = 'USD') -> float: return apply_tiered_discount(price * qty, vip)"
            ),
        )
        self.c_v3_audit, self.ev_v3_audit = _make_evidence(
            "v3_audit",
            path="src/audit.py",
            qualname="audit_order",
            line=1,
            quote=(
                "def audit_order(price: float, qty: int) -> float: "
                "return calculate_total(price, qty)"
            ),
        )
        self.current_chunks = {
            self.c_v3_pricing.id: self.c_v3_pricing,
            self.c_v3_audit.id: self.c_v3_audit,
        }
        self.current_evidences = {
            self.ev_v3_pricing.id: self.ev_v3_pricing,
            self.ev_v3_audit.id: self.ev_v3_audit,
        }

    def store(self) -> Any:
        chunks = self.current_chunks
        evidences = self.current_evidences

        class _Store:
            async def get_chunks(self, ids: list[str], _ctx: QueryContext) -> list[Chunk]:
                return [chunks[i] for i in ids if i in chunks]

            async def get_evidence(self, ids: list[str], _ctx: QueryContext) -> list[Evidence]:
                return [evidences[i] for i in ids if i in evidences]

            async def get_chunk_evidence(
                self, ids: list[str], _ctx: QueryContext
            ) -> list[Evidence]:
                return [ev for ev in evidences.values() if ev.chunk_id in ids]

            async def validate_citations(
                self, ids: list[str], _ctx: QueryContext
            ) -> CitationCheck:
                valid = [i for i in ids if i in evidences]
                invalid = [
                    {"id": i, "reason": "not_in_current_gen"} for i in ids if i not in evidences
                ]
                return CitationCheck(valid_ids=valid, invalid=invalid)

        return _Store()

    def retrievers(self, *, bm25_hits: list[RetrievalHit] | None = None) -> dict[str, Any]:
        class _Retriever:
            def __init__(self, hits: list[RetrievalHit]) -> None:
                self._hits = hits

            async def retrieve(self, q: RetrievalQuery) -> RetrievalResult:
                return RetrievalResult(
                    context=q.context,
                    hits=self._hits,
                    paths=[],
                    usage=Usage(tool_calls=1, count_kind=CountKind.exact),
                )

        return {
            "bm25": _Retriever(bm25_hits or []),
            "dense": _Retriever([]),
            "symbol": _Retriever([]),
            "entity": _Retriever([]),
            "graph": _Retriever([]),
        }

    def extended_registry(self) -> ExtendedToolRegistry:
        fx = self

        class _ListSources:
            estimated_tokens = 128
            estimated_ms = 200
            spec = ToolSpec(
                name="list_sources",
                description="List sources.",
                parameters={"type": "object", "properties": {}, "additionalProperties": False},
            )

            async def execute(
                self, arguments: Mapping[str, Any], context: ToolExecutionContext
            ) -> ToolExecutionResult:
                del arguments, context
                return ToolExecutionResult(
                    payload={
                        "total_count": 1,
                        "sources": [
                            {
                                "source_id": fx.source_id,
                                "display_name": "order-pricing-repo",
                                "kind": "python_repo",
                            }
                        ],
                    },
                    hit_count=1,
                )

        class _ListRevisions:
            estimated_tokens = 128
            estimated_ms = 200
            spec = ToolSpec(
                name="list_source_revisions",
                description="List source revisions.",
                parameters={
                    "type": "object",
                    "properties": {"source_id": {"type": "string"}},
                    "required": ["source_id"],
                    "additionalProperties": False,
                },
            )

            async def execute(
                self, arguments: Mapping[str, Any], context: ToolExecutionContext
            ) -> ToolExecutionResult:
                del arguments, context
                return ToolExecutionResult(
                    payload={
                        "source_id": fx.source_id,
                        "total_revisions": 3,
                        "revisions": [
                            {
                                "revision_id": fx.rev3_id,
                                "commit_sha": "3333333333",
                                "is_current": True,
                            },
                            {
                                "revision_id": fx.rev2_id,
                                "commit_sha": "2222222222",
                                "is_current": False,
                            },
                            {
                                "revision_id": fx.rev1_id,
                                "commit_sha": "1111111111",
                                "is_current": False,
                            },
                        ],
                    },
                    hit_count=3,
                )

        class _DiffVersions:
            estimated_tokens = 512
            estimated_ms = 500
            spec = ToolSpec(
                name="diff_versions",
                description="Diff two revisions.",
                parameters={
                    "type": "object",
                    "properties": {
                        "source_id": {"type": "string"},
                        "from_revision_id": {"type": "string"},
                        "to_revision_id": {"type": "string"},
                        "detail_level": {"type": "string"},
                    },
                    "required": ["source_id"],
                    "additionalProperties": False,
                },
            )

            async def execute(
                self, arguments: Mapping[str, Any], context: ToolExecutionContext
            ) -> ToolExecutionResult:
                del context
                from_rev = str(arguments.get("from_revision_id") or "")
                to_rev = str(arguments.get("to_revision_id") or "")
                if from_rev == fx.rev1_id and to_rev == fx.rev2_id:
                    return ToolExecutionResult(
                        payload={
                            "source_id": fx.source_id,
                            "from_revision_id": fx.rev1_id,
                            "to_revision_id": fx.rev2_id,
                            "from_commit_sha": "1111111111",
                            "to_commit_sha": "2222222222",
                            "files_modified": 1,
                            "file_diffs": [
                                {
                                    "path": "src/pricing.py",
                                    "change_type": "modified",
                                    "lines_added": 5,
                                    "lines_removed": 2,
                                    "from_document_id": deterministic_id("doc", "v1"),
                                    "to_document_id": deterministic_id("doc", "v2"),
                                    "from_evidence_ids": [fx.ev_v1_pricing.id],
                                    "to_evidence_ids": [fx.ev_v2_pricing.id],
                                }
                            ],
                            "code_changes": [
                                {
                                    "path": "src/pricing.py",
                                    "symbol_kind": "function",
                                    "symbol_name": "calculate_total",
                                    "change_type": "modified",
                                    "detail": "Added vip parameter and tiered discount",
                                    "old_signature": (
                                        "calculate_total(price: float, qty: int) -> float"
                                    ),
                                    "new_signature": (
                                        "calculate_total(price: float, qty: int, vip: bool = False)"
                                    ),
                                    "from_evidence_id": fx.ev_v1_pricing.id,
                                    "to_evidence_id": fx.ev_v2_pricing.id,
                                }
                            ],
                            "call_changes": [],
                            "semantic_summary": {
                                "narrative": "v1->v2 added vip parameter and tiered discount."
                            },
                            "evidence_ids": [fx.ev_v1_pricing.id, fx.ev_v2_pricing.id],
                        },
                        evidence_ids=[fx.ev_v1_pricing.id, fx.ev_v2_pricing.id],
                        evidence_records=[fx.ev_v1_pricing, fx.ev_v2_pricing],
                        historical_evidence_ids={fx.ev_v1_pricing.id, fx.ev_v2_pricing.id},
                        hit_count=1,
                    )
                return ToolExecutionResult(
                    payload={
                        "source_id": fx.source_id,
                        "from_revision_id": fx.rev2_id,
                        "to_revision_id": fx.rev3_id,
                        "from_commit_sha": "2222222222",
                        "to_commit_sha": "3333333333",
                        "files_added": 1,
                        "files_modified": 1,
                        "file_diffs": [
                            {
                                "path": "src/pricing.py",
                                "change_type": "modified",
                                "lines_added": 4,
                                "lines_removed": 2,
                                "from_document_id": deterministic_id("doc", "v2"),
                                "to_document_id": deterministic_id("doc", "v3"),
                                "from_evidence_ids": [fx.ev_v2_pricing.id],
                                "to_evidence_ids": [fx.ev_v3_pricing.id],
                            },
                            {
                                "path": "src/audit.py",
                                "change_type": "added",
                                "lines_added": 6,
                                "lines_removed": 0,
                                "to_document_id": deterministic_id("doc", "v3_audit"),
                                "to_evidence_ids": [fx.ev_v3_audit.id],
                            },
                        ],
                        "code_changes": [
                            {
                                "path": "src/pricing.py",
                                "symbol_kind": "function",
                                "symbol_name": "calculate_total",
                                "change_type": "modified",
                                "detail": "Added currency parameter",
                                "old_signature": (
                                    "calculate_total(price: float, qty: int, vip: bool = False)"
                                ),
                                "new_signature": (
                                    "calculate_total(price: float, qty: int, vip: bool = False, "
                                    "currency: str = 'USD')"
                                ),
                                "from_evidence_id": fx.ev_v2_pricing.id,
                                "to_evidence_id": fx.ev_v3_pricing.id,
                            },
                            {
                                "path": "src/audit.py",
                                "symbol_kind": "function",
                                "symbol_name": "audit_order",
                                "change_type": "added",
                                "detail": "Added audit_order caller",
                                "new_signature": "audit_order(price: float, qty: int) -> float",
                                "to_evidence_id": fx.ev_v3_audit.id,
                            },
                        ],
                        "call_changes": [
                            {
                                "path": "src/audit.py",
                                "caller": "audit_order",
                                "callee": "calculate_total",
                                "change_type": "added",
                                "to_evidence_id": fx.ev_v3_audit.id,
                            }
                        ],
                        "semantic_summary": {
                            "narrative": "v2->v3 added currency support and src/audit.py."
                        },
                        "evidence_ids": [
                            fx.ev_v2_pricing.id,
                            fx.ev_v3_pricing.id,
                            fx.ev_v3_audit.id,
                        ],
                    },
                    evidence_ids=[fx.ev_v2_pricing.id, fx.ev_v3_pricing.id, fx.ev_v3_audit.id],
                    evidence_records=[fx.ev_v2_pricing, fx.ev_v3_pricing, fx.ev_v3_audit],
                    historical_evidence_ids={fx.ev_v2_pricing.id},
                    hit_count=2,
                    path_count=1,
                )

        registry = ExtendedToolRegistry()
        registry.register(_ListSources())
        registry.register(_ListRevisions())
        registry.register(_DiffVersions())
        return registry

    def request(self, query_text: str) -> InvestigationRequest:
        return InvestigationRequest(
            query=Query(
                id=deterministic_id("trend_q", query_text),
                text=query_text,
                context=self.context,
                subquestions=[
                    SubQuestion(id=deterministic_id("trend_sq", query_text), text=query_text)
                ],
            ),
            context=self.context,
            budget=Budget(
                deadline_utc=self.context.deadline_utc,
                max_steps=6,
                max_tool_calls=12,
                max_llm_calls=12,
                max_total_tokens=48_000,
            ),
            policy=PolicyKind.llm,
            language=Language.zh,
        )

    def tool_turn_response(self, turn: int) -> ToolChatResult | None:
        if turn == 1:
            return _tool_call_result(
                [ToolCall(id="call_src", name="list_sources", arguments_raw="{}", arguments={})],
                req_id="t1",
            )
        if turn == 2:
            args = {"source_id": self.source_id}
            return _tool_call_result(
                [
                    ToolCall(
                        id="call_revs",
                        name="list_source_revisions",
                        arguments_raw=json.dumps(args),
                        arguments=args,
                    )
                ],
                req_id="t2",
            )
        if turn == 3:
            args_12 = {
                "source_id": self.source_id,
                "from_revision_id": self.rev1_id,
                "to_revision_id": self.rev2_id,
                "detail_level": "standard",
            }
            args_23 = {
                "source_id": self.source_id,
                "from_revision_id": self.rev2_id,
                "to_revision_id": self.rev3_id,
                "detail_level": "standard",
            }
            return _tool_call_result(
                [
                    ToolCall(
                        id="call_diff_12",
                        name="diff_versions",
                        arguments_raw=json.dumps(args_12),
                        arguments=args_12,
                    ),
                    ToolCall(
                        id="call_diff_23",
                        name="diff_versions",
                        arguments_raw=json.dumps(args_23),
                        arguments=args_23,
                    ),
                ],
                req_id="t3",
            )
        return None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "attempt1_error",
    [
        pytest.param(
            StructuredResponseInvalid(
                "missing required keys",
                diagnostic={
                    "failure_stage": "json_schema_validation",
                    "missing_required_keys": ["relation_ids"],
                },
            ),
            id="synth_attempt1_schema_error",
        ),
        pytest.param(
            ProviderUnavailable(
                "provider rejected role=tool without tools parameter",
                category="request_invalid",
                retryable=False,
            ),
            id="synth_attempt1_tool_role_rejected",
        ),
    ],
)
async def test_3rev_trend_recovers_from_turn4_and_synth_attempt1_failures_via_flattened_attempt2(
    attempt1_error: Exception,
) -> None:
    fx = _TrendFixture()

    class _DoubleFailureThenRecoverModel:
        def __init__(self) -> None:
            self.requests: list[ToolChatRequest] = []

        async def generate(self, req: Any) -> Any:
            del req
            raise AssertionError

        async def generate_tool_turn(self, req: ToolChatRequest) -> ToolChatResult:
            self.requests.append(req)
            turn = len(self.requests)
            planned = fx.tool_turn_response(turn)
            if planned is not None:
                return planned
            if turn == 4:
                # Reproduces Round 7 failure: Turn 4 emits truncated/malformed non-JSON output.
                raise StructuredResponseInvalid(
                    "provider final response content was not valid JSON",
                    diagnostic={
                        "failure_stage": "content_json_parse",
                        "finish_reason": "length",
                        "content_truncated": True,
                    },
                )
            if turn == 5:
                # Attempt 1 keeps role="tool" messages and appends verified_evidence_catalog.
                assert req.tool_choice == "none"
                assert any(m.get("role") == "tool" for m in req.messages)
                assert "verified_evidence_catalog" in str(req.messages[-1]["content"])
                assert req.max_output_tokens >= 2048
                raise attempt1_error

            # Attempt 2 uses flattened [system, user] without role="tool" messages.
            assert req.tool_choice == "none"
            assert [m.get("role") for m in req.messages] == ["system", "user"]
            user_obj = json.loads(str(req.messages[1]["content"]))
            catalog_ids = {item["evidence_id"] for item in user_obj["verified_evidence_catalog"]}
            assert {
                fx.ev_v1_pricing.id,
                fx.ev_v2_pricing.id,
                fx.ev_v3_pricing.id,
                fx.ev_v3_audit.id,
            }.issubset(catalog_ids)
            return _answer_result(
                {
                    "status": "answered",
                    "claims": [
                        {
                            "text": "v1→v2 为 calculate_total 新增 vip 参数并切换至分层折扣。",
                            "evidence_ids": [fx.ev_v1_pricing.id, fx.ev_v2_pricing.id],
                            "relation_ids": [],
                        },
                        {
                            "text": (
                                "v2→v3 扩展 currency 参数并新增 src/audit.py 调用 calculate_total。"
                            ),
                            "evidence_ids": [
                                fx.ev_v2_pricing.id,
                                fx.ev_v3_pricing.id,
                                fx.ev_v3_audit.id,
                            ],
                            "relation_ids": [],
                        },
                    ],
                    "unanswered": [],
                },
                req_id="t6-recover",
            )

    model = _DoubleFailureThenRecoverModel()
    service = AgentServiceImpl(
        fx.store(),
        fx.retrievers(),
        model,  # type: ignore[arg-type]
        extended_tools=fx.extended_registry(),
    )
    answer = await service.investigate(
        fx.request(
            "请查看本仓库最近三个修订版本，逐阶段对比 v1→v2 与 v2→v3 的文件和代码变更情况，"
            "总结演进趋势并附可核验证据引用。"
        )
    )

    assert answer.status is AnswerStatus.answered
    assert len(answer.claims) == 2
    cited = {eid for claim in answer.claims for eid in claim.evidence_ids}
    assert cited == {
        fx.ev_v1_pricing.id,
        fx.ev_v2_pricing.id,
        fx.ev_v3_pricing.id,
        fx.ev_v3_audit.id,
    }
    trace = service.get_trace(answer.investigation_id)
    assert trace[-1]["stop_reason"] == StopReason.sufficient_evidence.value
    assert set(trace[-1]["validated_citation_ids"]) == cited
    assert any(
        isinstance(entry.get("observation"), dict)
        and entry["observation"].get("error") == "StructuredResponseInvalid"
        for entry in trace
    )


@pytest.mark.asyncio
async def test_3rev_trend_citation_repair_recovers_invalid_revision_ids_and_fails_closed_otherwise(
) -> None:
    fx = _TrendFixture()

    class _BadCitationModel:
        def __init__(self, *, fix_on_repair: bool) -> None:
            self.fix_on_repair = fix_on_repair
            self.requests: list[ToolChatRequest] = []

        async def generate(self, req: Any) -> Any:
            del req
            raise AssertionError

        async def generate_tool_turn(self, req: ToolChatRequest) -> ToolChatResult:
            self.requests.append(req)
            turn = len(self.requests)
            planned = fx.tool_turn_response(turn)
            if planned is not None:
                return planned
            if turn == 4 or not self.fix_on_repair:
                # Model mistakenly cites revision_id UUIDs instead of evidence_id UUIDs.
                return _answer_result(
                    {
                        "status": "answered",
                        "claims": [
                            {
                                "text": "v1→v2 修改了 src/pricing.py。",
                                "evidence_ids": [fx.rev1_id, fx.rev2_id],
                                "relation_ids": [],
                            }
                        ],
                        "unanswered": [],
                    },
                    req_id=f"t{turn}-bad-cite",
                )
            assert req.tool_choice == "none"
            assert "verified_evidence_catalog" in str(req.messages[-1]["content"])
            return _answer_result(
                {
                    "status": "answered",
                    "claims": [
                        {
                            "text": "v1→v2 修改了 src/pricing.py，v2→v3 新增 src/audit.py。",
                            "evidence_ids": [fx.ev_v1_pricing.id, fx.ev_v3_audit.id],
                            "relation_ids": [],
                        }
                    ],
                    "unanswered": [],
                },
                req_id="t5-fixed-cite",
            )

    recoverable = _BadCitationModel(fix_on_repair=True)
    service_ok = AgentServiceImpl(
        fx.store(),
        fx.retrievers(),
        recoverable,  # type: ignore[arg-type]
        extended_tools=fx.extended_registry(),
    )
    ans_ok = await service_ok.investigate(fx.request("总结最近三个版本的演进趋势并附证据引用。"))
    assert ans_ok.status is AnswerStatus.answered
    assert {eid for c in ans_ok.claims for eid in c.evidence_ids} == {
        fx.ev_v1_pricing.id,
        fx.ev_v3_audit.id,
    }
    assert len(recoverable.requests) == 5

    # If the model still cites invalid IDs on repair, it MUST remain strictly insufficient.
    persistent_bad = _BadCitationModel(fix_on_repair=False)
    service_fail_closed = AgentServiceImpl(
        fx.store(),
        fx.retrievers(),
        persistent_bad,  # type: ignore[arg-type]
        extended_tools=fx.extended_registry(),
    )
    ans_fail = await service_fail_closed.investigate(
        fx.request("总结最近三个版本的演进趋势并附证据引用。")
    )
    assert ans_fail.status is AnswerStatus.insufficient
    assert ans_fail.claims == []
    assert (
        service_fail_closed.get_trace(ans_fail.investigation_id)[-1]["validated_citation_ids"]
        == []
    )


@pytest.mark.asyncio
async def test_3rev_trend_diff_recheck_recovers_spurious_insufficient_and_preserves_genuine_gaps(
) -> None:
    fx = _TrendFixture()

    class _PrematureInsufficientModel:
        def __init__(self, *, genuinely_unanswerable: bool) -> None:
            self.genuinely_unanswerable = genuinely_unanswerable
            self.requests: list[ToolChatRequest] = []

        async def generate(self, req: Any) -> Any:
            del req
            raise AssertionError

        async def generate_tool_turn(self, req: ToolChatRequest) -> ToolChatResult:
            self.requests.append(req)
            turn = len(self.requests)
            planned = fx.tool_turn_response(turn)
            if planned is not None:
                return planned
            if turn == 4 or self.genuinely_unanswerable:
                return _answer_result(
                    {
                        "status": "insufficient",
                        "claims": [],
                        "unanswered": ["Requested detail not confirmed."],
                    },
                    req_id=f"t{turn}-insuff",
                )
            assert req.tool_choice == "none"
            assert "verified_evidence_catalog" in str(req.messages[-1]["content"])
            return _answer_result(
                {
                    "status": "answered",
                    "claims": [
                        {
                            "text": "v1→v2→v3 持续扩展了 calculate_total 并引入审计模块。",
                            "evidence_ids": [fx.ev_v1_pricing.id, fx.ev_v3_pricing.id],
                            "relation_ids": [],
                        }
                    ],
                    "unanswered": [],
                },
                req_id="t5-rechecked",
            )

    # 1. Spurious insufficient after rich dual diff_versions recovers via diff_recheck.
    spurious_model = _PrematureInsufficientModel(genuinely_unanswerable=False)
    ans_recovered = await AgentServiceImpl(
        fx.store(),
        fx.retrievers(),
        spurious_model,  # type: ignore[arg-type]
        extended_tools=fx.extended_registry(),
    ).investigate(fx.request("请总结最近三个修订版本的演进趋势并引用证据。"))
    assert ans_recovered.status is AnswerStatus.answered
    assert {eid for c in ans_recovered.claims for eid in c.evidence_ids} == {
        fx.ev_v1_pricing.id,
        fx.ev_v3_pricing.id,
    }
    assert len(spurious_model.requests) == 5

    # 2. Genuinely unanswerable question after diff_versions STILL returns insufficient.
    genuine_diff_model = _PrematureInsufficientModel(genuinely_unanswerable=True)
    ans_genuine = await AgentServiceImpl(
        fx.store(),
        fx.retrievers(),
        genuine_diff_model,  # type: ignore[arg-type]
        extended_tools=fx.extended_registry(),
    ).investigate(fx.request("v2 修订版本中配置的 PostgreSQL 管理员密码是什么？"))
    assert ans_genuine.status is AnswerStatus.insufficient
    assert ans_genuine.claims == []

    # 3. Non-diff bm25 insufficient does NOT trigger extra diff_recheck turn.
    class _Bm25InsufficientModel:
        def __init__(self) -> None:
            self.calls = 0

        async def generate(self, req: Any) -> Any:
            del req
            raise AssertionError

        async def generate_tool_turn(self, req: ToolChatRequest) -> ToolChatResult:
            del req
            self.calls += 1
            if self.calls == 1:
                args = {"query": "postgres password", "top_k": 5}
                return _tool_call_result(
                    [
                        ToolCall(
                            id="call_bm25",
                            name="bm25",
                            arguments_raw=json.dumps(args),
                            arguments=args,
                        )
                    ],
                    req_id="bm25-1",
                )
            return _answer_result(
                {"status": "insufficient", "claims": [], "unanswered": ["Not in corpus."]},
                req_id="bm25-2",
            )

    bm25_model = _Bm25InsufficientModel()
    bm25_hits = [
        RetrievalHit(
            chunk_id=fx.c_v3_pricing.id,
            evidence_ids=[fx.ev_v3_pricing.id],
            score=1.0,
            channel="bm25",
            rank=1,
        )
    ]
    ans_bm25 = await AgentServiceImpl(
        fx.store(),
        fx.retrievers(bm25_hits=bm25_hits),
        bm25_model,  # type: ignore[arg-type]
    ).investigate(fx.request("What PostgreSQL password is used?"))
    assert ans_bm25.status is AnswerStatus.insufficient
    assert bm25_model.calls == 2


def test_diff_compaction_strips_doc_ids_preserves_real_fields_and_balances_catalog() -> None:
    fx = _TrendFixture()
    raw_payload: dict[str, Any] = {
        "source_id": fx.source_id,
        "from_revision_id": fx.rev1_id,
        "to_revision_id": fx.rev2_id,
        "from_commit_sha": "1111111111",
        "to_commit_sha": "2222222222",
        "files_modified": 1,
        "file_diffs": [
            {
                "path": "src/pricing.py",
                "change_type": "modified",
                "lines_added": 5,
                "lines_removed": 2,
                "from_document_id": "doc-uuid-internal-1",
                "to_document_id": "doc-uuid-internal-2",
                "from_evidence_ids": [fx.ev_v1_pricing.id],
                "to_evidence_ids": [fx.ev_v2_pricing.id],
            }
        ],
        "code_changes": [
            {
                "path": "src/pricing.py",
                "symbol_kind": "function",
                "symbol_name": "calculate_total",
                "change_type": "modified",
                "detail": "Added vip",
                "old_signature": "calculate_total(price, qty)",
                "new_signature": "calculate_total(price, qty, vip=False)",
                "from_evidence_id": fx.ev_v1_pricing.id,
                "to_evidence_id": fx.ev_v2_pricing.id,
            }
        ],
        "call_changes": [
            {
                "path": "src/audit.py",
                "caller": "audit_order",
                "callee": "calculate_total",
                "change_type": "added",
                "to_evidence_id": fx.ev_v3_audit.id,
            }
        ],
        "text_hunks": [
            {
                "path": "src/pricing.py",
                "lines": [f"+line {i} " + ("z" * 120) for i in range(40)],
            }
        ],
        "impact_analysis": {
            "source_id": fx.source_id,
            "from_revision_id": fx.rev1_id,
            "to_revision_id": fx.rev2_id,
            "changed_symbols": ["calculate_total"],
            "affected_modules": ["src.pricing", "src.audit"],
            "summary": "Affects pricing callers.",
            "evidence_ids": [fx.ev_v3_audit.id],
        },
        "evidence_ids": [fx.ev_v1_pricing.id, fx.ev_v2_pricing.id],
    }

    formatted = json.loads(_format_extended_tool_message_content("diff_versions", raw_payload))
    assert "from_document_id" not in formatted["file_diffs"][0]
    assert "to_document_id" not in formatted["file_diffs"][0]
    assert "source_id" not in formatted["impact_analysis"]
    assert "from_revision_id" not in formatted["impact_analysis"]

    shrunk = json.loads(
        _shrink_tool_message_content(json.dumps(raw_payload, ensure_ascii=False), target_chars=900)
    )
    assert shrunk["file_diffs"][0]["path"] == "src/pricing.py"
    assert shrunk["code_changes"][0]["symbol_name"] == "calculate_total"
    assert shrunk["code_changes"][0]["old_signature"] == "calculate_total(price, qty)"
    assert shrunk["code_changes"][0]["new_signature"] == "calculate_total(price, qty, vip=False)"
    assert shrunk["call_changes"][0]["to_evidence_id"] == fx.ev_v3_audit.id

    extracted_ids: list[str] = []
    _extract_evidence_ids_from_json(
        {"file_diffs": raw_payload["file_diffs"]}, extracted_ids, set()
    )
    assert extracted_ids == [fx.ev_v1_pricing.id, fx.ev_v2_pricing.id]

    ledger = EvidenceLedger()
    for ev in (fx.ev_v1_pricing, fx.ev_v2_pricing, fx.ev_v3_pricing, fx.ev_v3_audit):
        ledger.entries[ev.id] = EvidenceEntry(evidence=ev, chunk=None, duplicate_key=ev.id)
    catalog = _build_verified_evidence_catalog(
        ledger,
        {fx.ev_v1_pricing.id, fx.ev_v2_pricing.id, fx.ev_v3_pricing.id, fx.ev_v3_audit.id},
        verified_historical_ids={fx.ev_v1_pricing.id, fx.ev_v2_pricing.id},
        max_entries=4,
    )
    assert len(catalog) == 4
    scopes = {item["scope"] for item in catalog}
    paths = {item["path"] for item in catalog}
    assert scopes == {"historical", "current"}
    assert paths == {"src/pricing.py", "src/audit.py"}
