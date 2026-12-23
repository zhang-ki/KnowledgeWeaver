"""The recommendation score must never substitute for the executed tool trace."""

import pytest

from knowledge_weaver.agent.intent.tool_evaluation import (
    ToolExecution,
    score_execution,
    summarize_execution,
)

_GROUPS = (("diff_versions",), ("graph", "trace_call_graph"))


def test_partial_match_and_duplicate_do_not_cover_missing_step() -> None:
    score = score_execution([ToolExecution("diff_versions")] * 2, _GROUPS)
    assert score.missing_groups == (_GROUPS[1],)
    assert not score.complete
    assert score.coverage == 0.5
    assert score.f1 == pytest.approx(2 / 3)


def test_alternatives_optional_calls_and_unexpected_extras() -> None:
    calls = [ToolExecution(n) for n in ("list_sources", "graph", "diff_versions")]
    ok = score_execution(calls, _GROUPS, optional=("list_sources",))
    assert ok.complete and ok.precision == 1.0
    extra = score_execution(calls, _GROUPS)
    assert extra.unexpected_calls == ("list_sources",)
    assert not extra.complete and extra.precision == pytest.approx(2 / 3)
    assert summarize_execution([extra, ok])["complete_rate"] == 0.5


def test_failed_tool_and_valid_empty_retrieval_are_different() -> None:
    failure = score_execution([ToolExecution("bm25", "timeout")], (("bm25",),))
    assert failure.failed_calls == ("bm25",)
    assert not failure.complete and failure.coverage == 0
    assert score_execution([ToolExecution("bm25", hits=0)], (("bm25",),)).complete


def test_silence_is_scored_only_for_explicit_no_call_cases() -> None:
    assert score_execution([], ()).complete
    assert not score_execution([ToolExecution("list_sources")], ()).complete
    assert not score_execution([], _GROUPS).complete
    with pytest.raises(ValueError):
        score_execution([], (("graph",), ("graph", "symbol")))
    with pytest.raises(ValueError):
        summarize_execution([])
