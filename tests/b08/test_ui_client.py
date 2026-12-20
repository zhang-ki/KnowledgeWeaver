"""Tests for KnowledgeWeaver B08 Streamlit UI API client and graph helpers."""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest

from knowledge_weaver.ui.app import (
    ApiError,
    KwApiClient,
    build_call_graph_dot,
    build_graph_dot,
    build_read_context_kwargs,
    sanitize_dataframe_rows,
    summarize_investigation_trace,
)


def test_kw_api_client_roundtrip_and_error_handling() -> None:
    seen: list[tuple[str, str, dict[str, Any] | None]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode()) if request.content else None
        seen.append((request.method, request.url.path, body))
        if request.url.path == "/healthz":
            return httpx.Response(200, json={"status": "ok"})
        if request.url.path == "/readyz":
            return httpx.Response(
                200, json={"status": "ready", "services": {"postgres": "healthy"}}
            )
        if request.url.path == "/v1/sources" and request.method == "GET":
            return httpx.Response(
                200, json=[{"id": "s1", "display_name": "Repo", "source_kind": "python_repo"}]
            )
        if request.url.path == "/v1/investigations" and request.method == "POST":
            assert body is not None
            assert "policy" not in body
            assert body["max_steps"] == 4
            return httpx.Response(202, json={"id": "run-1", "state": "queued"})
        if request.url.path == "/v1/graphs":
            return httpx.Response(
                200, json={"channel": "graph", "generation_id": "g1", "result": {"paths": []}}
            )
        if request.url.path == "/v1/bad":
            return httpx.Response(
                400,
                json={
                    "error": {
                        "code": "VALIDATION_ERROR",
                        "message": "Invalid input",
                        "request_id": "req-1",
                    }
                },
            )
        return httpx.Response(
            404, json={"error": {"code": "MISSING_REFERENCE", "message": "Not found"}}
        )

    transport = httpx.MockTransport(handler)
    http_client = httpx.Client(base_url="http://127.0.0.1:8000", transport=transport)
    client = KwApiClient(client=http_client)

    assert client.healthz()["status"] == "ok"
    assert client.readyz()["status"] == "ready"
    assert client.list_sources()[0]["id"] == "s1"
    inv = client.submit_investigation(query="test", max_steps=4, idempotency_key="k1")
    assert inv["id"] == "run-1"
    assert client.get_graph(query="q", source_ids=["s1"])["channel"] == "graph"

    with pytest.raises(ApiError) as exc_info:
        client._request("GET", "/v1/bad")
    assert exc_info.value.code == "VALIDATION_ERROR"
    assert exc_info.value.request_id == "req-1"


def test_build_graph_dot() -> None:
    assert build_graph_dot([]) is None
    dot = build_graph_dot(
        [
            {
                "edges": [
                    {
                        "source_name": "PyJWT.decode_complete",
                        "predicate": "calls",
                        "target_name": "PyJWS.decode_complete",
                    }
                ]
            }
        ]
    )
    assert dot is not None
    assert '"PyJWT.decode_complete" -> "PyJWS.decode_complete" [label="calls"];' in dot


def test_kw_api_client_multi_source_ids_and_new_evolution_helpers() -> None:
    captured: list[tuple[str, str, list[tuple[str, str]], dict[str, Any] | None]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode()) if request.content else None
        captured.append(
            (request.method, request.url.path, list(request.url.params.multi_items()), body)
        )
        return httpx.Response(200, json={"ok": True})

    client = KwApiClient(
        client=httpx.Client(
            base_url="http://127.0.0.1:8000", transport=httpx.MockTransport(handler)
        )
    )
    client.get_graph(query="q", source_ids=["s1", "s2"])
    assert ("source_ids", "s1") in captured[-1][2]
    assert ("source_ids", "s2") in captured[-1][2]

    client.get_evidence(
        evidence_id="ev-1", generation_id="g1", corpus_id="c1", allow_historical=True
    )
    assert ("allow_historical", "true") in captured[-1][2]

    client.read_context(
        mode="range", source_id="s1", path="app.py", revision_id="rev-1", line_start=1, line_end=10
    )
    assert captured[-1][3] is not None and captured[-1][3]["revision_id"] == "rev-1"

    client.refresh_source(source_id="s1", corpus_id="c1", retry_failed=True)
    assert captured[-1][3] is not None and captured[-1][3]["corpus_id"] == "c1"
    assert captured[-1][3]["retry_failed"] is True


def test_build_call_graph_dot_and_trace_summary() -> None:
    assert build_call_graph_dot({"callers": [], "callees": []}) is None
    dot = build_call_graph_dot(
        {
            "callers": [{"caller": "handle_request", "callee": "verify_token"}],
            "callees": [{"caller": "verify_token", "callee": "record_audit"}],
        }
    )
    assert dot is not None
    assert '"handle_request" -> "verify_token" [label="calls"];' in dot
    assert '"verify_token" -> "record_audit" [label="calls"];' in dot

    rows = summarize_investigation_trace(
        [
            {
                "step": 1,
                "turn": 1,
                "tool_call": {"id": "c1", "name": "list_sources", "arguments": {}},
                "tool_result_returned": {"hit_count": 2, "offered_evidence_ids": []},
                "observation": {"new_evidence_count": 0, "usage": {"elapsed_ms": 12}},
            },
            {
                "step": 2,
                "turn": 2,
                "tool_call": {
                    "id": "c2",
                    "name": "diff_versions",
                    "arguments": {"source_id": "s1"},
                },
                "tool_result_returned": {"hit_count": 4, "offered_evidence_ids": ["e1", "e2"]},
                "observation": {"new_evidence_count": 2, "usage": {"elapsed_ms": 35}},
            },
            {"step": 2, "turn": 3, "selected_action": None},
        ]
    )
    assert len(rows) == 2
    assert rows[0]["tool"] == "list_sources"
    assert rows[1]["tool"] == "diff_versions"
    assert rows[1]["evidence_ids"] == 2
    assert rows[1]["elapsed_ms"] == 35


def test_trace_summary_and_dataframe_sanitization_are_pyarrow_safe() -> None:
    import pandas as pd
    import pyarrow as pa

    # Non-list trace inputs must never raise TypeError
    assert summarize_investigation_trace(None) == []
    assert summarize_investigation_trace({"unexpected": True}) == []
    assert summarize_investigation_trace("not-a-list") == []

    mixed_trace: list[Any] = [
        "non-dict-noise",
        42,
        None,
        {
            "step": "1",
            "turn": True,
            "tool_call": {
                "id": "c1",
                "name": "diff_versions",
                "arguments": {"source_id": "s1", "detail_level": "full"},
            },
            "tool_result_returned": {
                "hit_count": "5",
                "offered_evidence_ids": ("e1", "e2"),
                "error": {"code": "PARTIAL", "message": "truncated"},
            },
            "observation": {"new_evidence_count": None, "usage": {"elapsed_ms": 48.7}},
            "stop_reason": None,
        },
        {
            "step": None,
            "turn": 2,
            "selected_action": {"channel": "hybrid", "arguments": ["bad-shape"]},
            "tool_result_returned": "unexpected-string",
            "observation": None,
            "error_code": 500,
            "stop_reason": "budget_exhausted",
        },
    ]
    rows = summarize_investigation_trace(mixed_trace)
    assert len(rows) == 2
    assert rows[0]["step"] == 1
    assert rows[0]["turn"] == 0  # bool rejected for int column
    assert rows[0]["tool"] == "diff_versions"
    assert rows[0]["hits"] == 5
    assert rows[0]["evidence_ids"] == 2
    assert rows[0]["elapsed_ms"] == 48
    assert rows[0]["error"] == "PARTIAL: truncated"
    assert rows[1]["step"] == 2
    assert rows[1]["tool"] == "hybrid"
    assert rows[1]["error"] == "500"
    assert rows[1]["stop_reason"] == "budget_exhausted"

    # Verify Streamlit's Pandas -> PyArrow serialization succeeds cleanly!
    trace_table = pa.Table.from_pandas(pd.DataFrame(rows))
    assert trace_table.num_rows == 2

    # Also verify sanitize_dataframe_rows prevents ArrowTypeError on nested/mixed diff tables
    diff_rows = sanitize_dataframe_rows(
        [
            {
                "path": "app/auth.py",
                "previous_path": None,
                "lines_added": 10,
                "is_current": True,
                "from_evidence_ids": ["ev1", "ev2"],
                "meta": {"nested": 1},
            },
            {
                "path": "app/compat.py",
                "previous_path": "app/legacy.py",
                "lines_added": 2,
                "is_current": False,
                "from_evidence_ids": [],
                "meta": None,
            },
        ]
    )
    diff_table = pa.Table.from_pandas(pd.DataFrame(diff_rows))
    assert diff_table.num_rows == 2
    assert diff_rows[0]["from_evidence_ids"] == "ev1, ev2"
    assert diff_rows[0]["previous_path"] == ""


def test_context_reader_supports_pdf_page_ranges_and_line_ranges() -> None:
    from pathlib import Path

    captured: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(json.loads(request.content.decode()))
        return httpx.Response(200, json={"mode": "range", "passages": []})

    client = KwApiClient(
        client=httpx.Client(
            base_url="http://127.0.0.1:8000",
            transport=httpx.MockTransport(handler),
        )
    )

    pdf_kwargs = build_read_context_kwargs(
        mode="range",
        source_id="src-pdf",
        path="manual.pdf",
        line_start=0,
        line_end=0,
        page_start=4,
        page_end=6,
        window=2,
        max_chars=6000,
    )
    client.read_context(**pdf_kwargs)
    assert captured[-1]["page_start"] == 4
    assert captured[-1]["page_end"] == 6
    assert "line_start" not in captured[-1]
    assert "line_end" not in captured[-1]

    code_kwargs = build_read_context_kwargs(
        mode="range",
        source_id="src-py",
        path="app/auth.py",
        line_start=10,
        line_end=35,
        page_start=0,
        page_end=0,
    )
    client.read_context(**code_kwargs)
    assert captured[-1]["line_start"] == 10
    assert captured[-1]["line_end"] == 35
    assert "page_start" not in captured[-1]
    assert "page_end" not in captured[-1]

    # Verify Streamlit UI renders explicit PDF page inputs wired to read_context
    ui_source = (
        Path(__file__).resolve().parents[2] / "src" / "knowledge_weaver" / "ui" / "app.py"
    ).read_text(encoding="utf-8")
    assert "Page Start (PDF)" in ui_source
    assert "Page End (PDF)" in ui_source
    assert "build_read_context_kwargs(" in ui_source


def test_ui_client_revision_filters_and_historical_grep_call_graph() -> None:
    from pathlib import Path

    seen_requests: list[tuple[str, str, dict[str, Any]]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST":
            payload: dict[str, Any] = json.loads(request.content.decode())
        else:
            payload = dict(request.url.params)
        seen_requests.append((request.method, request.url.path, payload))
        return httpx.Response(200, json={"ok": True, "revisions": []})

    client = KwApiClient(
        client=httpx.Client(
            base_url="http://127.0.0.1:8000",
            transport=httpx.MockTransport(handler),
        )
    )
    client.list_revisions(
        source_id="src-1",
        branch="main",
        since="2026-12-01",
        until="2026-12-09",
        offset=10,
        limit=25,
    )
    assert seen_requests[-1] == (
        "GET",
        "/v1/sources/src-1/revisions",
        {
            "limit": "25",
            "offset": "10",
            "branch": "main",
            "since": "2026-12-01",
            "until": "2026-12-09",
        },
    )

    client.grep_text(pattern="WINOGRAD", source_id="src-1", revision_id="rev-old")
    assert seen_requests[-1][1] == "/v1/grep"
    assert seen_requests[-1][2]["revision_id"] == "rev-old"

    client.trace_call_graph(symbol="run_job", source_id="src-1", revision_id="rev-old")
    assert seen_requests[-1][1] == "/v1/call-graph"
    assert seen_requests[-1][2]["revision_id"] == "rev-old"

    ui_source = (
        Path(__file__).resolve().parents[2] / "src" / "knowledge_weaver" / "ui" / "app.py"
    ).read_text(encoding="utf-8")
    assert 'key="grep_rev"' in ui_source
    assert 'key="cg_rev"' in ui_source
    assert 'key="ver_since"' in ui_source
    assert 'key="ver_until"' in ui_source
    assert 'key="ver_offset"' in ui_source


def test_switching_inspection_scope_clears_previous_source_and_results() -> None:
    from knowledge_weaver.ui.app import _reset_inspection_scope

    state: dict[str, Any] = {"unrelated": "kept"}
    _reset_inspection_scope(state, "local", None)
    state.update(last_ctx="private", last_diff_result={}, ver_src="old", grep_rev="r1")
    _reset_inspection_scope(state, "local", None)
    assert state["last_ctx"] == "private"
    _reset_inspection_scope(state, "local", "team")
    assert state == {"unrelated": "kept", "inspection_scope": ("local", "team")}
    state["last_outline"] = "team"
    _reset_inspection_scope(state, "local", None)
    assert "last_outline" not in state
