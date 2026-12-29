"""Offline guards for the real-cloud protocol. No network calls."""
import importlib
from pathlib import Path

import pytest


def test_cloud_pairs_are_balanced_and_complete(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts"))
    paired = importlib.import_module("eval_on_demand_ab")
    verify = importlib.import_module("verify_on_demand_ab").verify
    cases = paired.dataset()
    assert len(cases) == len({c.query for c in cases}) == len({c.id for c in cases}) >= 100
    rounds = list(paired.schedule())
    assert len(rounds) == 3
    orders = {}
    for i, batch in enumerate(rounds):
        assert len(batch) == len(cases)
        assert {case.id for _, case, _ in batch} == {c.id for c in cases}
        for trial, case, order in batch:
            assert trial == i and order in ("AB", "BA")
            assert orders.get(case.id) != order
            orders[case.id] = order
    with pytest.raises(ValueError, match="size/model"):
        verify([])
    incomplete = [{"model": "unit", "trial": 0, "id": cases[0].id, "order": "BA", "arm": "B"}]
    with pytest.raises(ValueError, match="order"):
        verify(incomplete * (len(cases) * 6))


def test_symbol_definition_keeps_both_calls_in_cloud_fixture(monkeypatch: pytest.MonkeyPatch) -> None:
    from knowledge_weaver.agent.tool_messages import (
        _build_tool_specs,
        _validate_and_normalize_tool_call,
    )
    from knowledge_weaver.providers.tool_calling import ToolCall

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts"))
    store = importlib.import_module("eval_intent_ab")._BenchmarkStore("kb-alpha")
    registry = _build_tool_specs({"symbol": None}, {})
    for args, expected in [({"query": "Conv2d.backward", "top_k": 5}, False),
                           ({"query": "Conv2d.backward"}, True)]:
        validated = _validate_and_normalize_tool_call(ToolCall("fn", "symbol", "{}", args), registry)
        hits = store.search_chunks(validated["query"], channel="symbol", top_k=validated["top_k"])
        text = " ".join(store.chunks[hit.chunk_id].text for hit in hits)
        assert ("scale_gradient" in text) is expected
        if expected:
            assert "winograd_conv2d" in text
