"""Verify legacy fixed/rule routing execution is removed while profile preflight stays intact."""

from __future__ import annotations

import pytest
from conftest import FakeStore, RecordingProvider, make_budget, make_context, make_query

from knowledge_weaver.agent import AgentServiceImpl, agent_behavior_profile
from knowledge_weaver.core.errors import ErrorCode, KnowledgeWeaverError
from knowledge_weaver.models import AgentExecutionProfile, InvestigationRequest, Language


class _IdleRetriever:
    def __init__(self) -> None:
        self.queries = []

    async def retrieve(self, query):
        self.queries.append(query)
        raise AssertionError("legacy fixed/rule execution must not invoke retrievers")


@pytest.mark.asyncio
@pytest.mark.parametrize("route_id", ["agent.fixed", "agent.rule"])
async def test_legacy_fixed_and_rule_routes_are_rejected_before_retriever_or_provider_calls(
    route_id: str,
) -> None:
    context = make_context()
    behavior = agent_behavior_profile(route_id)
    retrievers = {name: _IdleRetriever() for name in ("bm25", "dense", "symbol", "entity", "graph")}
    provider = RecordingProvider()
    service = AgentServiceImpl(
        FakeStore({}, {}),
        retrievers,
        provider,
        generation_config_sha256="c" * 64,
    )
    request = InvestigationRequest(
        query=make_query(context, "Explain route_probe."),
        context=context,
        budget=make_budget(context),
        policy=behavior.policy,
        language=Language.en,
        features=behavior.request_features(),
    )
    profile = AgentExecutionProfile(
        suite_id=f"system/{behavior.system_id}/standard/seed-17",
        system_id=behavior.system_id,
        route_id=route_id,
        config_sha256=behavior.config_sha256,
        execution_config_sha256="f" * 64,
        generation_config_sha256="c" * 64,
        generation_id=context.generation_id,
        generation_sha256="e" * 64,
    )

    with pytest.raises(KnowledgeWeaverError) as exc_info:
        await service.investigate_with_trace(request, profile)

    assert exc_info.value.code is ErrorCode.INVALID_INPUT
    assert all(not r.queries for r in retrievers.values())
    assert provider.tool_requests == []
