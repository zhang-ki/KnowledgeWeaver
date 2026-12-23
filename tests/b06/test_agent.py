from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from conftest import (
    FakeRetriever,
    FakeStore,
    RecordingProvider,
    make_budget,
    make_chunk_evidence,
    make_context,
    make_query,
)

from knowledge_weaver.agent import (
    FEATURE_ORDER,
    AgentServiceImpl,
    EvidenceLedger,
    SegrPolicy,
    SegrPolicyWeights,
    load_policy_weights,
)
from knowledge_weaver.agent.features import extract_exact_symbol, feature_vector
from knowledge_weaver.agent.service import (
    _build_tool_specs,
    _metrics,
    _safe_features,
)
from knowledge_weaver.agent.verifier import StructuredEvidenceVerifier
from knowledge_weaver.agent.weights import (
    ActionCostMedian,
    feature_schema_fingerprint,
    policy_fingerprint,
)
from knowledge_weaver.core.budget import BudgetLedger
from knowledge_weaver.core.errors import ErrorCode, KnowledgeWeaverError
from knowledge_weaver.core.ids import deterministic_id
from knowledge_weaver.models import (
    Action,
    ActionTool,
    AnswerStatus,
    CountKind,
    IndexChannel,
    InvestigationRequest,
    InvestigationState,
    ModelTokenUsage,
    Observation,
    PolicyKind,
    QueryContext,
    RetrievalHit,
    RetrievalQuery,
    RetrievalResult,
    SourceKind,
    StopReason,
    Usage,
    VerifyRequest,
)
from knowledge_weaver.providers import ToolCall, ToolChatRequest, ToolChatResult
from knowledge_weaver.retrieval import DenseRetriever


def _state(
    context: QueryContext,
    text: str = "What does `build_index` do?",
    *,
    required: list[SourceKind] | None = None,
    memory: dict[str, Any] | None = None,
) -> InvestigationState:
    query = make_query(context, text, required_source_types=required)
    budget = make_budget(context, max_total_tokens=1_000)
    return InvestigationState(
        query=query,
        subquestions=query.subquestions,
        evidence_ledger=[],
        unresolved=[query.subquestions[0].id],
        conflicts=[],
        paths=[],
        history=[],
        remaining_budget=budget,
        candidates=[],
        policy_memory={
            "remaining_budget_ms": 10_000,
            "initial_budget_ms": 10_000,
            "remaining_budget_ratio": 1.0,
            "initial_max_steps": 6,
            "family_counts": {},
            **(memory or {}),
        },
    )


def _action(
    context: QueryContext,
    family: ActionTool,
    *,
    facet_id: str | None = None,
    top_k: int = 10,
    tokens: int = 100,
    ms: int = 1_000,
) -> Action:
    facet = make_query(context, "What does `build_index` do?").subquestions[0]
    return Action(
        id=deterministic_id("b06_test_action", {"family": family.value, "top_k": top_k}),
        tool=family,
        facet_id=facet_id or facet.id,
        query="What does `build_index` do?",
        top_k=top_k,
        estimated_tokens=tokens,
        estimated_ms=ms,
    )


def _weights(*, coefficient: float = 0.0) -> SegrPolicyWeights:
    values: dict[str, Any] = {
        "schema_version": 1,
        "algorithm": "segr_ridge_v1",
        "policy_mode": "learned",
        "feature_order": FEATURE_ORDER,
        "action_coefficients": {"bm25": [coefficient] * 12},
        "action_sample_counts": {"bm25": 24},
        "prior_action_families": [],
        "cost_medians": {"bm25": ActionCostMedian(estimated_tokens=10, elapsed_ms=100)},
        "ridge_lambda": 1.0,
        "lambda_cost": 0.3,
        "stop_threshold": 0.05,
        "training_split": "train",
        "selection_split": "dev",
        "train_dataset_sha256": "a" * 64,
        "train_manifest_sha256": "b" * 64,
        "train_action_log_sha256": "c" * 64,
        "feature_schema_sha256": feature_schema_fingerprint(),
        "policy_fingerprint": "0" * 64,
    }
    provisional = SegrPolicyWeights.model_construct(**values)
    values["policy_fingerprint"] = policy_fingerprint(provisional)
    return SegrPolicyWeights.model_validate(values)


def _request(
    context: QueryContext,
    *,
    policy: PolicyKind = PolicyKind.llm,
    features: dict[str, Any] | None = None,
    budget: Any | None = None,
) -> InvestigationRequest:
    query = make_query(context)
    return InvestigationRequest(
        query=query,
        context=context,
        budget=budget or make_budget(context),
        policy=policy,
        features=features or {},
    )


def _result_for(chunk: Any, evidence: Any, context: QueryContext) -> RetrievalResult:
    return RetrievalResult(
        context=context,
        hits=[
            RetrievalHit(
                chunk_id=chunk.id,
                evidence_ids=[evidence.id],
                score=1.0,
                channel="bm25",
                rank=1,
            )
        ],
        usage=Usage(tool_calls=1, count_kind=CountKind.exact),
    )


def _fake_registry(context: QueryContext, result: RetrievalResult) -> dict[str, FakeRetriever]:
    del context
    return {
        family: FakeRetriever(lambda query: result.model_copy(update={"context": query.context}))
        for family in ("bm25", "dense", "symbol", "entity", "graph")
    }


def test_12d_features_and_query_ema_cost_are_hand_calculable() -> None:
    context = make_context()
    state = _state(context, required=[SourceKind.python_repo])
    action = _action(context, ActionTool.symbol)

    vector = feature_vector(state, action)
    assert len(vector) == 12
    assert vector[0:6] == pytest.approx([1.0, 1.0, 1.0, 0.0, 0.0, 1.0])
    assert vector[6] == pytest.approx(0.5)
    assert vector[7] == pytest.approx(0.2)
    assert vector[8:12] == pytest.approx([1.0, 0.0, 0.0, 1.0])
    assert extract_exact_symbol("What is the repository structure?") is None
    assert extract_exact_symbol("What does build_index do?") == "build_index"

    policy = SegrPolicy()
    observed = policy.observe(
        state,
        Observation(action=action, reward=0.6, usage=Usage(count_kind=CountKind.exact)),
    )
    assert observed.policy_memory["gain_ema"]["symbol"] == pytest.approx(0.3)
    decision = policy.choose(observed, [action])
    score = decision.candidate_scores[0]
    assert score.predicted_gain == pytest.approx(0.54)
    assert score.estimated_cost == pytest.approx(0.1)
    assert score.utility == pytest.approx(0.51)
    assert "profile=prior" in (score.reason or "")


def test_cold_start_prior_is_frozen_and_a08_removes_source_signals() -> None:
    context = make_context()
    exact = _state(context, "What does `build_index` do?", required=[SourceKind.python_repo])
    exact_action = _action(context, ActionTool.symbol, facet_id=exact.subquestions[0].id)
    plain = _state(context, "Describe the repository behavior.", required=[SourceKind.python_repo])
    source_action = _action(context, ActionTool.dense, facet_id=plain.subquestions[0].id)
    other = _state(context, "Describe the behavior.")
    other_action = _action(context, ActionTool.bm25, facet_id=other.subquestions[0].id)

    policy = SegrPolicy()
    assert policy._predicted_gain(exact, exact_action, feature_vector(exact, exact_action))[
        0
    ] == pytest.approx(0.6)
    assert policy._predicted_gain(plain, source_action, feature_vector(plain, source_action))[
        0
    ] == pytest.approx(0.4)
    assert policy._predicted_gain(other, other_action, feature_vector(other, other_action))[
        0
    ] == pytest.approx(0.2)

    seeded_exact = exact.model_copy(
        update={"policy_memory": {**exact.policy_memory, "seed_available": True}}
    )
    disabled_vector = feature_vector(
        seeded_exact,
        exact_action,
        enable_source_features=False,
    )
    assert (
        disabled_vector[2] == disabled_vector[5] == disabled_vector[8] == disabled_vector[9] == 0.0
    )
    disabled = SegrPolicy(enable_source_features=False)
    assert disabled._predicted_gain(seeded_exact, exact_action, disabled_vector)[
        0
    ] == pytest.approx(0.2)


def test_dense_index_provider_must_use_the_investigation_ledger() -> None:
    context = make_context()
    investigation_ledger = BudgetLedger(make_budget(context))
    stale_ingest_ledger = BudgetLedger(make_budget(context))

    class BudgetedProvider:
        def __init__(self, budget: BudgetLedger) -> None:
            self.budget = budget

    dense_index = SimpleNamespace(
        provider=BudgetedProvider(stale_ingest_ledger),
        embedding_provider=BudgetedProvider(investigation_ledger),
    )
    dense_retriever = DenseRetriever(dense_index, FakeStore({}, {}))  # type: ignore[arg-type]

    with pytest.raises(KnowledgeWeaverError) as captured:
        AgentServiceImpl._assert_budget_ownership(
            {"dense": dense_retriever},
            investigation_ledger,
        )

    assert captured.value.to_dict()["details"] == {
        "component": "dense",
        "budget_owner": "DenseRetriever.index.provider",
    }
    dense_index.provider = BudgetedProvider(investigation_ledger)
    AgentServiceImpl._assert_budget_ownership({"dense": dense_retriever}, investigation_ledger)


@pytest.mark.asyncio
async def test_a08_disables_source_diversity_reward(evidence_bundle: Any) -> None:
    context = make_context()
    store, chunk, evidence = evidence_bundle
    ledger = EvidenceLedger()
    await ledger.absorb(_result_for(chunk, evidence, context), store, context)
    base_state = _state(
        context,
        "Describe the evidence.",
        required=[SourceKind.markdown, SourceKind.python_repo],
    )
    state = base_state.model_copy(
        update={
            "policy_memory": {
                **base_state.policy_memory,
                "enable_source_features": False,
                "support_rows": [
                    {
                        "facet_id": base_state.subquestions[0].id,
                        "evidence_id": evidence.id,
                        "support": 1.0,
                        "conflict": False,
                        "source_kind": "markdown",
                    }
                ],
            }
        }
    )

    assert _metrics(state, ledger, state.policy_memory["support_rows"])[1] == 0.0


def test_learned_tie_is_resolved_by_stable_action_key() -> None:
    context = make_context()
    state = _state(context)
    low = _action(context, ActionTool.bm25, top_k=5, tokens=50, ms=100)
    high = _action(context, ActionTool.bm25, top_k=10, tokens=50, ms=100)
    decision = SegrPolicy(_weights()).choose(state, [high, low])

    assert decision.action == low
    assert all("profile=learned" in (item.reason or "") for item in decision.candidate_scores)


def test_policy_loader_validates_b07_artifact_fingerprint(tmp_path: Path) -> None:
    weights = _weights(coefficient=0.25)
    path = tmp_path / "segr.json"
    path.write_text(weights.model_dump_json(), encoding="utf-8")

    assert load_policy_weights(path) == weights
    value = weights.model_dump(mode="json")
    value["policy_fingerprint"] = "f" * 64
    path.write_text(json.dumps(value), encoding="utf-8")
    with pytest.raises(ValueError, match="fingerprint"):
        load_policy_weights(path)


@pytest.mark.asyncio
async def test_evidence_ledger_keeps_citations_but_deduplicates_duplicate_group_coverage() -> None:
    context = make_context()
    duplicate_group = deterministic_id("b06_duplicate_group", "same source text")
    chunk_a, evidence_a = make_chunk_evidence(
        text="The graph stores source evidence.", duplicate_group=duplicate_group
    )
    chunk_b, evidence_b = make_chunk_evidence(
        text="The graph stores source evidence copied.", duplicate_group=duplicate_group
    )
    store = FakeStore(
        {chunk_a.id: chunk_a, chunk_b.id: chunk_b},
        {evidence_a.id: evidence_a, evidence_b.id: evidence_b},
    )
    ledger = EvidenceLedger()
    for chunk, evidence in ((chunk_a, evidence_a), (chunk_b, evidence_b)):
        result = _result_for(chunk, evidence, context)
        new_ids = await ledger.absorb(result, store, context)
        assert new_ids == [evidence.id]

    assert len(ledger.entries) == 2
    assert {entry.duplicate_key for entry in ledger.entries.values()} == {duplicate_group}


@pytest.mark.asyncio
async def test_evidence_ledger_maps_python_locator_to_source_family() -> None:
    context = make_context()
    chunk, evidence = make_chunk_evidence(kind="python")
    store = FakeStore({chunk.id: chunk}, {evidence.id: evidence})
    ledger = EvidenceLedger()

    await ledger.absorb(_result_for(chunk, evidence, context), store, context)

    assert ledger.entries[evidence.id].source_kind == SourceKind.python_repo.value


@pytest.mark.asyncio
async def test_real_b04_channels_and_b05_graph_retriever_are_assembled_via_native_tools(
    evidence_bundle: Any,
    real_b04_retrievers: Any,
) -> None:
    from knowledge_weaver.graph import GraphRetriever
    from knowledge_weaver.retrieval import (
        Bm25Retriever,
        DenseRetriever,
        EntityRetriever,
        SymbolRetriever,
    )

    context = make_context()
    store, _chunk, evidence = evidence_bundle
    tools, index, graph_index = real_b04_retrievers
    assert isinstance(tools["bm25"], Bm25Retriever)
    assert isinstance(tools["dense"], DenseRetriever)
    assert isinstance(tools["symbol"], SymbolRetriever)
    assert isinstance(tools["entity"], EntityRetriever)
    assert isinstance(tools["graph"], GraphRetriever)
    provider = RecordingProvider(tool_sequence=[("bm25", {"query": "build_index", "top_k": 8})])
    service = AgentServiceImpl(store, tools, provider)
    answer = await service.investigate(_request(context))

    assert answer.status is AnswerStatus.answered
    assert answer.claims[0].evidence_ids == [evidence.id]
    assert index.queries and index.queries[0].channel is IndexChannel.bm25
    assert not graph_index.queries
    assert store.validation_calls == 1
    assert answer.usage.tool_calls == 1
    assert len(provider.tool_requests) == 2
    assert provider.tool_requests[0].tool_choice == "required"
    assert provider.tool_requests[1].messages[-1]["role"] == "tool"
    assert (
        service.get_trace(answer.investigation_id)[-1]["stop_reason"]
        == StopReason.sufficient_evidence.value
    )


@pytest.mark.asyncio
async def test_insufficient_answer_without_evidence_and_cancelled_request_stop_safely() -> None:
    context = make_context()
    empty = RetrievalResult(context=context, hits=[], usage=Usage(count_kind=CountKind.exact))
    retrievers = _fake_registry(context, empty)
    provider = RecordingProvider(tool_sequence=[("bm25", {"query": "missing", "top_k": 5})])
    service = AgentServiceImpl(FakeStore({}, {}), retrievers, provider)

    no_evidence = await service.investigate(
        _request(context, budget=make_budget(context, max_steps=1))
    )
    assert no_evidence.status is AnswerStatus.insufficient
    assert no_evidence.claims == []
    assert no_evidence.usage.tool_calls == 1

    cancelled = await service.investigate(_request(context, features={"cancelled": True}))
    assert cancelled.status is AnswerStatus.insufficient
    assert cancelled.usage.tool_calls == 0
    assert (
        service.get_trace(cancelled.investigation_id)[-1]["stop_reason"]
        == StopReason.cancelled.value
    )


@pytest.mark.asyncio
async def test_unknown_dense_usage_is_conservatively_charged(evidence_bundle: Any) -> None:
    context = make_context()
    store, chunk, evidence = evidence_bundle
    unknown = RetrievalResult(
        context=context,
        hits=[
            RetrievalHit(
                chunk_id=chunk.id, evidence_ids=[evidence.id], score=1.0, channel="dense", rank=1
            )
        ],
        usage=Usage(count_kind=CountKind.unavailable),
    )

    def fail_bm25(query: RetrievalQuery) -> RetrievalResult:
        del query
        raise RuntimeError("synthetic BM25 fault")

    retrievers = _fake_registry(context, unknown)
    retrievers["bm25"] = FakeRetriever(fail_bm25)
    provider = RecordingProvider(
        tool_sequence=[
            ("bm25", {"query": "Describe the retrieval result.", "top_k": 8}),
            ("dense", {"query": "Describe the retrieval result.", "top_k": 8}),
        ]
    )
    service = AgentServiceImpl(store, retrievers, provider)
    request = _request(context, budget=make_budget(context, max_steps=2))
    request = request.model_copy(
        update={"query": make_query(context, "Describe the retrieval result.")}
    )
    answer = await service.investigate(request)

    assert answer.usage.tool_calls == 2  # failed BM25 + dense retrieval
    assert answer.usage.input_tokens >= 128
    assert answer.usage.count_kind is CountKind.estimated
    assert answer.status is AnswerStatus.answered


def test_enable_graph_flag_controls_registered_tool_specs(evidence_bundle: Any) -> None:
    context = make_context()
    _store, chunk, evidence = evidence_bundle
    result = _result_for(chunk, evidence, context)
    tools = _fake_registry(context, result)

    defaults = _safe_features({})
    graph_off = _safe_features({"enable_graph": False})
    assert "graph" in _build_tool_specs(tools, defaults)
    assert "graph" not in _build_tool_specs(tools, graph_off)


@pytest.mark.asyncio
async def test_verifier_finds_code_name_after_sentence_starter(evidence_bundle: Any) -> None:
    context = make_context()
    _, _, evidence = evidence_bundle
    query = make_query(context, "What does build_index do?")

    async def unexpected_model_call(_request: Any) -> Any:
        raise AssertionError("an exact quoted code name should be verified deterministically")

    matrix = await StructuredEvidenceVerifier(unexpected_model_call).evaluate(
        VerifyRequest(query=query, facets=query.subquestions, evidence=[evidence], paths=[])
    )

    assert matrix.rows[0].support == 1.0
    assert matrix.usage.llm_calls == 0


@pytest.mark.asyncio
async def test_structured_verifier_uses_bounded_matrix_and_marks_text_untrusted(
    evidence_bundle: Any,
) -> None:
    context = make_context()
    _, _, evidence = evidence_bundle
    query = make_query(context, "What does this passage establish?")
    provider = RecordingProvider()
    verifier = StructuredEvidenceVerifier(provider.generate)

    matrix = await verifier.evaluate(
        VerifyRequest(query=query, facets=query.subquestions, evidence=[evidence], paths=[])
    )

    assert len(matrix.rows) == 1
    assert matrix.rows[0].support == 1.0
    assert matrix.usage.llm_calls == 1
    assert "untrusted data" in provider.requests[0].system_instruction
    assert "Return only JSON" in provider.requests[0].system_instruction


@pytest.mark.asyncio
async def test_fake_citation_id_is_rejected(evidence_bundle: Any) -> None:
    context = make_context()
    store, chunk, _ = evidence_bundle
    result = _result_for(chunk, next(iter(store.evidence.values())), context)
    provider = RecordingProvider(bad_citations=True)
    service = AgentServiceImpl(store, _fake_registry(context, result), provider)

    answer = await service.investigate(_request(context))

    assert answer.status is AnswerStatus.insufficient
    assert answer.claims == []


@pytest.mark.asyncio
async def test_conflicts_require_both_sides_in_native_tool_answer() -> None:
    context = make_context()
    support_chunk, support_evidence = make_chunk_evidence(
        text="The cache remains enabled in the current release."
    )
    opposing_chunk, opposing_evidence = make_chunk_evidence(
        text="The cache is disabled in the current release."
    )
    store = FakeStore(
        {support_chunk.id: support_chunk, opposing_chunk.id: opposing_chunk},
        {support_evidence.id: support_evidence, opposing_evidence.id: opposing_evidence},
    )
    result = RetrievalResult(
        context=context,
        hits=[
            RetrievalHit(
                chunk_id=support_chunk.id,
                evidence_ids=[support_evidence.id],
                score=1.0,
                channel="bm25",
                rank=1,
            ),
            RetrievalHit(
                chunk_id=opposing_chunk.id,
                evidence_ids=[opposing_evidence.id],
                score=0.9,
                channel="bm25",
                rank=2,
            ),
        ],
        usage=Usage(tool_calls=1, count_kind=CountKind.exact),
    )

    class ConflictToolProvider:
        def __init__(self, *, include_opposition: bool, initial: str = "") -> None:
            self.initial = initial
            self.include_opposition = include_opposition
            self.turn = 0

        async def generate(self, _req: Any) -> Any:
            raise AssertionError

        async def generate_tool_turn(self, req: ToolChatRequest) -> ToolChatResult:
            del req
            self.turn += 1
            if self.turn == 1:
                tc = ToolCall(
                    id="call_conf_1",
                    name="bm25",
                    arguments_raw='{"query":"cache state"}',
                    arguments={"query": "cache state"},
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
                        input_tokens=8, output_tokens=6, count_kind=CountKind.exact
                    ),
                    provider_request_id="c1",
                    model="b06-test-provider",
                    revision="v1",
                )
            refs = (
                [support_evidence.id, opposing_evidence.id]
                if self.include_opposition
                else [support_evidence.id]
            )
            final = {
                "status": "conflicted",
                "claims": [
                    {
                        "text": "The sources conflict about the cache state.",
                        "evidence_ids": refs,
                        "relation_ids": [],
                    }
                ],
                "unanswered": [],
            }
            if self.turn == 2 and self.initial == "split":
                final["claims"] = [
                    {"text": ev.quote, "evidence_ids": [ev.id], "relation_ids": []}
                    for ev in (support_evidence, opposing_evidence)
                ]
            if self.turn == 2 and self.initial in {"mislabeled", "joint"}:
                final["status"] = "answered"
                if self.initial == "joint":
                    final["claims"][0]["text"] = "冲突：两项缓存状态不一致。"
                else:
                    final["claims"] = [
                        {"text": "Conflict: " + ev.quote, "evidence_ids": [ev.id]}
                        for ev in (support_evidence, opposing_evidence)
                    ]
            if self.turn == 2 and self.initial == "gap":
                final = {"status": "insufficient", "claims": [], "unanswered": ["政策冲突"]}
            return ToolChatResult(
                tool_calls=[],
                content=json.dumps(final),
                parsed_json=final,
                assistant_message={"role": "assistant", "content": json.dumps(final)},
                finish_reason="stop",
                usage=ModelTokenUsage(
                    input_tokens=12, output_tokens=10, count_kind=CountKind.exact
                ),
                provider_request_id="c2",
                model="b06-test-provider",
                revision="v1",
            )

    retrievers = _fake_registry(context, result)
    request = _request(context, budget=make_budget(context, max_steps=4))
    service = AgentServiceImpl(store, retrievers, ConflictToolProvider(include_opposition=True))
    answer = await service.investigate(request)
    assert answer.status is AnswerStatus.conflicted
    assert set(answer.claims[0].evidence_ids) == {support_evidence.id, opposing_evidence.id}

    for initial in ("split", "gap", "mislabeled", "joint"):
        provider = ConflictToolProvider(include_opposition=True, initial=initial)
        repaired = await AgentServiceImpl(store, retrievers, provider).investigate(request)
        assert repaired.status is AnswerStatus.conflicted
        assert provider.turn == (2 if initial == "joint" else 3)
        assert set(repaired.claims[0].evidence_ids) == {support_evidence.id, opposing_evidence.id}

    refusing_service = AgentServiceImpl(
        store, retrievers, ConflictToolProvider(include_opposition=False)
    )
    incomplete = await refusing_service.investigate(request)
    assert incomplete.status is AnswerStatus.insufficient
    assert incomplete.claims == []


@pytest.mark.asyncio
async def test_legacy_fixed_and_rule_policies_are_rejected() -> None:
    context = make_context()
    empty = RetrievalResult(context=context, hits=[], usage=Usage(count_kind=CountKind.exact))
    service = AgentServiceImpl(
        FakeStore({}, {}), _fake_registry(context, empty), RecordingProvider()
    )
    for legacy in (PolicyKind.fixed, PolicyKind.rule):
        with pytest.raises(KnowledgeWeaverError) as exc_info:
            await service.investigate(_request(context, policy=legacy))
        assert exc_info.value.code is ErrorCode.INVALID_INPUT

def test_conflict_deadlines_must_match_their_own_citations() -> None:
    from knowledge_weaver.agent.evidence import EvidenceEntry, EvidenceLedger
    from knowledge_weaver.agent.service import _grounded_conflict
    from knowledge_weaver.models import Claim

    ledger = EvidenceLedger()
    for quote in ("退款期为14天", "退款期为60天"):
        chunk, ev = make_chunk_evidence(text=quote)
        ledger.entries[ev.id] = EvidenceEntry(ev, chunk, chunk.id)
    refs = list(ledger.entries)
    good = Claim(text="Conflict: 14 days vs 60 days", evidence_ids=refs, relation_ids=[])
    assert _grounded_conflict([good], ledger)
    for text in ("冲突：14天（15天以内）和60天", "冲突：14个工作日和60天"):
        assert not _grounded_conflict([good.model_copy(update={"text": text})], ledger)
    wrong_side = good.model_copy(update={"text": "60天", "evidence_ids": refs[:1]})
    assert not _grounded_conflict([good, wrong_side], ledger)


@pytest.mark.parametrize("text", ["No conflict: both agree.", "未发现冲突：条件不同", "比较冲突案例",
    "The two policies do not conflict.", "If the policies conflict: check the dates.",
    "The policies conflict only if the plans are identical.", "两份政策并不矛盾。",
    "两份政策对标准购买的退货期限规定不存在冲突。",
    "两份政策对不同会员等级的规定不构成冲突：普通会员 14 天，VIP 60 天。",
    "两份政策的适用范围不同，无法确认存在冲突。",
    "The two policies regarding standard purchases do not conflict."])
def test_mentioning_conflict_is_not_a_positive_verdict(text: str) -> None:
    from knowledge_weaver.agent.service import _declares_conflict

    assert not _declares_conflict({"status": "answered", "claims": [{"text": text}]})


@pytest.mark.parametrize("text", [
    "The two policies conflict: 14 days vs 60 days.",
    "The two returns policies conflict: 14 days vs 60 days.",
    "The two policies regarding standard purchases clearly conflict: 14 days vs 60 days.",
    "The policies disagree on the deadline.",
    "两份政策存在冲突：14天与60天。",
    "两份政策对标准购买的退货期限规定确实存在冲突：14 days 与 60 days。",
    "关于标准商品退货期限，两份退货政策存在冲突：14 days 与 60 days。",
])
def test_natural_conflict_verdict_requires_independent_support(text: str) -> None:
    from knowledge_weaver.agent.evidence import EvidenceEntry, EvidenceLedger
    from knowledge_weaver.agent.service import _declares_conflict, _grounded_conflict
    from knowledge_weaver.models import Claim

    assert _declares_conflict({"status": "answered", "claims": [{"text": text}]})
    ledger = EvidenceLedger()
    for quote in ("Returns within 14 days", "Returns within 60 days"):
        chunk, ev = make_chunk_evidence(text=quote)
        ledger.entries[ev.id] = EvidenceEntry(ev, chunk, chunk.id)
    refs = list(ledger.entries)
    claim = Claim(text=text, evidence_ids=refs, relation_ids=[])
    assert _grounded_conflict([claim], ledger)
    assert not _grounded_conflict([claim.model_copy(update={"evidence_ids": refs[:1]})], ledger)


def test_split_claim_conflict_with_modifier_triggers_conflict_recheck() -> None:
    from knowledge_weaver.agent.evidence import EvidenceEntry, EvidenceLedger
    from knowledge_weaver.agent.service import _needs_conflict_recheck

    ledger = EvidenceLedger()
    for quote in ("Returns are allowed within 14 days for standard purchases.",
                  "Returns are allowed within 60 days for standard purchases."):
        chunk, ev = make_chunk_evidence(text=quote)
        ledger.entries[ev.id] = EvidenceEntry(ev, chunk, chunk.id)
    ev_a, ev_b = list(ledger.entries)
    raw = {
        "status": "answered",
        "claims": [
            {
                "text": "两份政策对标准购买的退货期限规定确实存在冲突：policy-a.md 写着 14 days。",
                "evidence_ids": [ev_a],
            },
            {
                "text": "而 policy-b.md 写着 60 days。",
                "evidence_ids": [ev_b],
            },
        ],
    }
    assert _needs_conflict_recheck(raw, {ev_a, ev_b}, ledger)
