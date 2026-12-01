"""Unit tests for KnowledgeWeaver RabbitMQ kw-external-v1 bridge."""

from __future__ import annotations

import json
from typing import Any
from uuid import NAMESPACE_URL, UUID, uuid5

import httpx

from knowledge_weaver.api.config import _corpus_id
from knowledge_weaver.api.mq_bridge import (
    CONTRACT_VERSION,
    KnowledgeWeaverMqBridge,
    ResourceSyncConfigurationError,
    ResourceSyncError,
    corpus_id_for_space,
    parse_command_envelope,
)
from knowledge_weaver.ui.app import KwApiClient


def test_space_id_maps_to_isolated_corpus_id() -> None:
    space_uuid = "02F86E70-2D2E-4142-9389-3C1AC0B9BD86"
    mapped_uuid = corpus_id_for_space(space_uuid)
    assert mapped_uuid == "02f86e70-2d2e-4142-9389-3c1ac0b9bd86"
    assert _corpus_id(mapped_uuid) == mapped_uuid

    mapped_non_uuid = corpus_id_for_space("space-123")
    assert mapped_non_uuid == str(uuid5(NAMESPACE_URL, "knowsphere:space:space-123"))
    assert str(UUID(mapped_non_uuid)) == mapped_non_uuid
    assert _corpus_id(mapped_non_uuid) == mapped_non_uuid


def test_mq_bridge_translates_command_to_running_and_completed_events() -> None:
    expected_corpus_id = corpus_id_for_space("sp-1")

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/investigations" and request.method == "POST":
            body = json.loads(request.content.decode())
            assert body["corpus_id"] == expected_corpus_id
            assert body["idempotency_key"] == "mq:outbox:msg-1"
            return httpx.Response(202, json={"run_id": "run-1", "state": "queued"})
        if request.url.path == "/v1/investigations/run-1":
            return httpx.Response(
                200,
                json={
                    "run_id": "run-1",
                    "state": "succeeded",
                    "answer": {
                        "id": "ans-1",
                        "investigation_id": "inv-1",
                        "context": {"generation_id": "gen-1"},
                        "status": "answered",
                        "claims": [
                            {
                                "text": "PyJWT verifies token signatures.",
                                "evidence_ids": ["ev-1"],
                                "relation_ids": [],
                            }
                        ],
                        "unanswered": [],
                    },
                },
            )
        if request.url.path == "/v1/evidence/ev-1":
            assert request.url.params.get("corpus_id") == expected_corpus_id
            return httpx.Response(
                200,
                json={
                    "evidence_id": "ev-1",
                    "generation_id": "gen-1",
                    "source_name": "PyJWT Docs",
                    "relative_path": "jwt/api_jwt.py",
                    "locator": {"path": "jwt/api_jwt.py", "line_start": 42, "line_end": 50},
                    "quote": "def decode(...):",
                },
            )
        raise AssertionError(f"Unexpected request: {request.method} {request.url}")

    api = KwApiClient(client=httpx.Client(base_url="http://127.0.0.1:8000", transport=httpx.MockTransport(handler)))
    bridge = KnowledgeWeaverMqBridge(api)

    envelope = json.dumps(
        {
            "schemaVersion": "ks-platform-msg-v1",
            "contractStatus": "CONFIRMED_BOTH",
            "messageId": "outbox:msg-1",
            "taskId": "11111111-1111-1111-1111-111111111111",
            "spaceId": "sp-1",
            "logicalType": "TASK_DISPATCHED",
            "traceId": "trace-1",
            "opaquePayloadJson": json.dumps({"query": "How does PyJWT verify signatures?", "sourceIds": ["src-pyjwt"]}),
        }
    )

    parsed = parse_command_envelope(envelope)
    assert parsed["corpus_id"] == expected_corpus_id

    events: list[tuple[str, dict[str, Any]]] = bridge.process_command(envelope)
    assert len(events) == 2
    assert events[0][0] == "kw.event.task.running"
    assert events[0][1]["kind"] == "RUNNING"

    key, completed = events[1]
    assert key == "kw.event.task.completed"
    assert completed["kind"] == "COMPLETED"
    draft = completed["resultDraft"]
    assert draft["executionMode"] == "KNOWLEDGEWEAVER"
    assert draft["resultType"] == "ANSWER_SUMMARY"
    assert draft["statusDetail"] == "ANSWERED"
    assert draft["agentContractVersion"] == CONTRACT_VERSION
    assert draft["references"][0]["referenceType"] == "EVIDENCE_SUMMARY"
    assert draft["references"][0]["locatorHint"] == "jwt/api_jwt.py#L42-L50"
    assert draft["references"][0]["opaqueRef"] == "kw:evidence:gen-1:ev-1"


def test_mq_bridge_emits_running_before_polling_completes() -> None:
    observed_order: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/investigations" and request.method == "POST":
            observed_order.append("post")
            return httpx.Response(202, json={"run_id": "run-2", "state": "queued"})
        if request.url.path == "/v1/investigations/run-2":
            observed_order.append("poll")
            return httpx.Response(
                200,
                json={
                    "run_id": "run-2",
                    "state": "succeeded",
                    "answer": {
                        "id": "ans-2",
                        "investigation_id": "inv-2",
                        "context": {"generation_id": "gen-2"},
                        "status": "insufficient",
                        "claims": [],
                        "unanswered": ["q"],
                    },
                },
            )
        raise AssertionError(f"Unexpected request: {request.method} {request.url}")

    api = KwApiClient(client=httpx.Client(base_url="http://127.0.0.1:8000", transport=httpx.MockTransport(handler)))
    bridge = KnowledgeWeaverMqBridge(api)
    envelope = json.dumps(
        {
            "schemaVersion": "ks-platform-msg-v1",
            "contractStatus": "CONFIRMED_BOTH",
            "messageId": "outbox:msg-2",
            "taskId": "22222222-2222-2222-2222-222222222222",
            "spaceId": "sp-2",
            "logicalType": "TASK_DISPATCHED",
            "traceId": "trace-2",
            "opaquePayloadJson": json.dumps({"query": "Check status", "sourceIds": ["src-status"]}),
        }
    )

    bridge.process_command(envelope, on_event=lambda rk, _evt: observed_order.append(rk))
    assert observed_order == ["post", "kw.event.task.running", "poll", "kw.event.task.completed"]


def test_mq_bridge_syncs_uploaded_resource_to_space_corpus(tmp_path: Any, monkeypatch: Any) -> None:
    import hashlib

    space_uuid = "ee3b0d60-e5f7-49c8-95f9-228a98437753"
    doc_bytes = b"# Joint Acceptance\nVerification code: KS-KW-SYNC-20261130\n"
    doc_sha = hashlib.sha256(doc_bytes).hexdigest()
    recorded_calls: list[tuple[str, str, dict[str, Any]]] = []

    def kw_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/sources" and request.method == "POST":
            body = json.loads(request.content.decode())
            recorded_calls.append(("POST", "/v1/sources", body))
            assert body["corpus_id"] == space_uuid
            assert body["kind"] == "markdown"
            return httpx.Response(
                201,
                json={
                    "id": "src-sync-1",
                    "corpus_id": space_uuid,
                    "kind": "markdown",
                    "display_name": body["display_name"],
                    "indexed": False,
                },
            )
        if request.url.path == "/v1/ingestions" and request.method == "POST":
            body = json.loads(request.content.decode())
            recorded_calls.append(("POST", "/v1/ingestions", body))
            assert body["source_id"] == "src-sync-1"
            return httpx.Response(202, json={"job_id": "job-sync-1", "operation": "ingestion", "state": "running"})
        if request.url.path == "/v1/jobs/job-sync-1" and request.method == "GET":
            return httpx.Response(200, json={"job_id": "job-sync-1", "operation": "ingestion", "state": "succeeded"})
        raise AssertionError(f"Unexpected KW request: {request.method} {request.url}")

    def fake_get(url: str, *, headers: dict[str, str], timeout: float) -> httpx.Response:
        assert url == f"http://127.0.0.1:8080/api/v1/internal/spaces/{space_uuid}/resources/res-1/versions/ver-1/content"
        assert headers["X-KS-Internal-Token"] == "test-sync-secret"
        return httpx.Response(200, content=doc_bytes, request=httpx.Request("GET", url))

    monkeypatch.setattr(httpx, "get", fake_get)

    api = KwApiClient(client=httpx.Client(base_url="http://127.0.0.1:8000", transport=httpx.MockTransport(kw_handler)))
    bridge = KnowledgeWeaverMqBridge(
        api,
        ks_internal_api_url="http://127.0.0.1:8080",
        ks_internal_sync_token="test-sync-secret",
        sync_staging_root=tmp_path,
    )
    envelope = json.dumps(
        {
            "schemaVersion": "ks-platform-msg-v1",
            "contractStatus": "CONFIRMED_BOTH",
            "messageId": "outbox:sync-1",
            "taskId": "res-1",
            "spaceId": space_uuid,
            "logicalType": "RESOURCE_UPLOADED",
            "traceId": "trace-sync-1",
            "payloadRef": f"/api/v1/internal/spaces/{space_uuid}/resources/res-1/versions/ver-1/content",
            "opaquePayloadJson": json.dumps(
                {
                    "resourceId": "res-1",
                    "versionId": "ver-1",
                    "displayName": "Acceptance Note",
                    "fileName": "acceptance.md",
                    "checksumSha256": doc_sha,
                }
            ),
        }
    )

    events = bridge.process_command(envelope)
    assert events == []
    assert [c[1] for c in recorded_calls] == ["/v1/sources", "/v1/ingestions"]
    staged_file = tmp_path / space_uuid / "res-1" / "ver-1" / "acceptance.md"
    assert staged_file.read_bytes() == doc_bytes


def test_mq_bridge_enforces_kb_filtering_backfills_citations_and_blocks_empty_kb(
    tmp_path: Any,
    monkeypatch: Any,
) -> None:
    import hashlib

    space_uuid = "ee3b0d60-e5f7-49c8-95f9-228a98437753"
    kb_a = "11111111-1111-4111-8111-111111111111"
    kb_b = "22222222-2222-4222-8222-222222222222"
    kb_empty = "33333333-3333-4333-8333-333333333333"
    res_a = "aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa"
    ver_a = "bbbbbbbb-bbbb-4bbb-8bbb-bbbbbbbbbbbb"
    res_b = "cccccccc-cccc-4ccc-8ccc-cccccccccccc"
    ver_b = "dddddddd-dddd-4ddd-8ddd-dddddddddddd"

    doc_a = b"# Alpha Policy\nLimit is 4500 CNY.\n"
    doc_b = b"# Beta Guide\nTimeout is 18s.\n"
    investigate_requests: list[dict[str, Any]] = []

    def kw_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/sources" and request.method == "POST":
            body = json.loads(request.content.decode())
            src_id = "src-kb-a" if "Alpha" in body["display_name"] else "src-kb-b"
            return httpx.Response(
                201,
                json={"id": src_id, "corpus_id": space_uuid, "kind": "markdown", "display_name": body["display_name"], "indexed": False},
            )
        if request.url.path == "/v1/ingestions" and request.method == "POST":
            body = json.loads(request.content.decode())
            return httpx.Response(202, json={"job_id": f"job-{body['source_id']}", "operation": "ingestion", "state": "running"})
        if request.url.path.startswith("/v1/jobs/job-"):
            return httpx.Response(200, json={"job_id": request.url.path.split("/")[-1], "operation": "ingestion", "state": "succeeded"})
        if request.url.path == "/v1/investigations" and request.method == "POST":
            body = json.loads(request.content.decode())
            investigate_requests.append(body)
            return httpx.Response(202, json={"run_id": "run-kb-a", "state": "queued"})
        if request.url.path == "/v1/investigations/run-kb-a":
            return httpx.Response(
                200,
                json={
                    "run_id": "run-kb-a",
                    "state": "succeeded",
                    "answer": {
                        "id": "ans-kb-a",
                        "investigation_id": "inv-kb-a",
                        "context": {"generation_id": "gen-kb-a"},
                        "status": "answered",
                        "claims": [{"text": "Limit is 4500 CNY.", "evidence_ids": ["ev-kb-a"], "relation_ids": []}],
                        "unanswered": [],
                    },
                },
            )
        if request.url.path == "/v1/evidence/ev-kb-a":
            return httpx.Response(
                200,
                json={
                    "evidence_id": "ev-kb-a",
                    "generation_id": "gen-kb-a",
                    "source_id": "src-kb-a",
                    "source_name": "Alpha Policy",
                    "relative_path": "alpha.md",
                    "locator": {"path": "alpha.md", "line_start": 2, "line_end": 2},
                    "quote": "Limit is 4500 CNY.",
                },
            )
        raise AssertionError(f"Unexpected KW request: {request.method} {request.url}")

    def fake_get(url: str, *, headers: dict[str, str], timeout: float) -> httpx.Response:
        content = doc_a if res_a in url else doc_b
        return httpx.Response(200, content=content, request=httpx.Request("GET", url))

    monkeypatch.setattr(httpx, "get", fake_get)

    api = KwApiClient(client=httpx.Client(base_url="http://127.0.0.1:8000", transport=httpx.MockTransport(kw_handler)))
    bridge = KnowledgeWeaverMqBridge(
        api,
        ks_internal_api_url="http://127.0.0.1:8080",
        ks_internal_sync_token="sync-token-1",
        sync_staging_root=tmp_path,
    )

    for kb_id, res_id, ver_id, name, fname, data in [
        (kb_a, res_a, ver_a, "Alpha Policy", "alpha.md", doc_a),
        (kb_b, res_b, ver_b, "Beta Guide", "beta.md", doc_b),
    ]:
        bridge.process_command(
            json.dumps(
                {
                    "schemaVersion": "ks-platform-msg-v1",
                    "contractStatus": "CONFIRMED_BOTH",
                    "messageId": f"outbox:sync:{res_id}",
                    "taskId": res_id,
                    "spaceId": space_uuid,
                    "logicalType": "RESOURCE_UPLOADED",
                    "traceId": f"trace:{res_id}",
                    "payloadRef": f"/api/v1/internal/spaces/{space_uuid}/resources/{res_id}/versions/{ver_id}/content",
                    "opaquePayloadJson": json.dumps(
                        {
                            "knowledgeBaseId": kb_id,
                            "resourceId": res_id,
                            "versionId": ver_id,
                            "displayName": name,
                            "fileName": fname,
                            "checksumSha256": hashlib.sha256(data).hexdigest(),
                        }
                    ),
                }
            )
        )

    # Simulate restart by creating a new bridge reading the same persisted ks_source_map.json
    restarted_bridge = KnowledgeWeaverMqBridge(
        api,
        ks_internal_api_url="http://127.0.0.1:8080",
        ks_internal_sync_token="sync-token-1",
        sync_staging_root=tmp_path,
    )

    # 1. Query targeting KB-A only passes source_ids=["src-kb-a"] and backfills citation metadata
    events_a = restarted_bridge.process_command(
        json.dumps(
            {
                "schemaVersion": "ks-platform-msg-v1",
                "contractStatus": "CONFIRMED_BOTH",
                "messageId": "outbox:task-kb-a",
                "taskId": "44444444-4444-4444-8444-444444444444",
                "spaceId": space_uuid,
                "logicalType": "PLATFORM_TASK_SUBMITTED",
                "traceId": "trace-a",
                "opaquePayloadJson": json.dumps(
                    {
                        "question": "What is the reimbursement limit?",
                        "knowledgeBaseIdsJson": json.dumps([kb_a]),
                    }
                ),
            }
        )
    )
    assert len(investigate_requests) == 1
    assert investigate_requests[0]["source_ids"] == ["src-kb-a"]
    ref = events_a[1][1]["resultDraft"]["references"][0]
    assert ref["knowledgeBaseId"] == kb_a
    assert ref["resourceId"] == res_a
    assert ref["resourceVersionId"] == ver_a

    # 2. Query targeting KB-Empty does NOT call /v1/investigations and returns INSUFFICIENT
    events_empty = restarted_bridge.process_command(
        json.dumps(
            {
                "schemaVersion": "ks-platform-msg-v1",
                "contractStatus": "CONFIRMED_BOTH",
                "messageId": "outbox:task-kb-empty",
                "taskId": "55555555-5555-4555-8555-555555555555",
                "spaceId": space_uuid,
                "logicalType": "PLATFORM_TASK_SUBMITTED",
                "traceId": "trace-empty",
                "opaquePayloadJson": json.dumps(
                    {
                        "question": "What is the reimbursement limit?",
                        "knowledgeBaseIdsJson": json.dumps([kb_empty]),
                    }
                ),
            }
        )
    )
    assert len(investigate_requests) == 1  # No full-space fallback call!
    assert events_empty[1][1]["resultDraft"]["statusDetail"] == "INSUFFICIENT"
    assert events_empty[1][1]["resultDraft"]["references"] == []


def test_mq_bridge_fails_loud_when_sync_token_missing_or_ingestion_fails(tmp_path: Any, monkeypatch: Any) -> None:
    import pytest

    space_uuid = "ee3b0d60-e5f7-49c8-95f9-228a98437753"
    api = KwApiClient(
        client=httpx.Client(
            base_url="http://127.0.0.1:8000",
            transport=httpx.MockTransport(
                lambda req: httpx.Response(201, json={"id": "src-fail"})
                if req.url.path == "/v1/sources"
                else httpx.Response(202, json={"job_id": "job-fail", "operation": "ingestion", "state": "running"})
                if req.url.path == "/v1/ingestions"
                else httpx.Response(200, json={"job_id": "job-fail", "operation": "ingestion", "state": "failed"})
            ),
        )
    )
    envelope = json.dumps(
        {
            "schemaVersion": "ks-platform-msg-v1",
            "contractStatus": "CONFIRMED_BOTH",
            "messageId": "outbox:sync-missing-token",
            "taskId": "res-fail",
            "spaceId": space_uuid,
            "logicalType": "RESOURCE_UPLOADED",
            "payloadRef": f"/api/v1/internal/spaces/{space_uuid}/resources/res-fail/versions/ver-fail/content",
            "opaquePayloadJson": json.dumps({"resourceId": "res-fail", "versionId": "ver-fail", "fileName": "a.md"}),
        }
    )

    bridge_no_token = KnowledgeWeaverMqBridge(api, ks_internal_api_url="http://127.0.0.1:8080", ks_internal_sync_token="", sync_staging_root=tmp_path)
    with pytest.raises(ResourceSyncConfigurationError):
        bridge_no_token.process_command(envelope)

    monkeypatch.setattr(
        httpx,
        "get",
        lambda url, *, headers, timeout: httpx.Response(200, content=b"# Test\n", request=httpx.Request("GET", url)),
    )
    bridge_with_token = KnowledgeWeaverMqBridge(api, ks_internal_api_url="http://127.0.0.1:8080", ks_internal_sync_token="tok", sync_staging_root=tmp_path)
    with pytest.raises(ResourceSyncError):
        bridge_with_token.process_command(envelope)


def test_mq_bridge_fails_closed_on_malformed_empty_or_missing_kb_scope(tmp_path: Any) -> None:
    import pytest

    space_uuid = "ee3b0d60-e5f7-49c8-95f9-228a98437753"

    def fail_if_called(request: httpx.Request) -> httpx.Response:
        raise AssertionError(f"KW API must NOT be called on invalid KB scope: {request.method} {request.url}")

    api = KwApiClient(client=httpx.Client(base_url="http://127.0.0.1:8000", transport=httpx.MockTransport(fail_if_called)))
    bridge = KnowledgeWeaverMqBridge(api, sync_staging_root=tmp_path)

    invalid_cases = [
        # Malformed JSON string
        ("PLATFORM_TASK_SUBMITTED", {"question": "q", "knowledgeBaseIdsJson": "{not-valid-json"}),
        # Empty array JSON string
        ("PLATFORM_TASK_SUBMITTED", {"question": "q", "knowledgeBaseIdsJson": "[]"}),
        # Non-array JSON string
        ("PLATFORM_TASK_SUBMITTED", {"question": "q", "knowledgeBaseIdsJson": '{"kb":"1"}'}),
        # Blank JSON string
        ("PLATFORM_TASK_SUBMITTED", {"question": "q", "knowledgeBaseIdsJson": "   "}),
        # Missing KB scope on PLATFORM_TASK_SUBMITTED
        ("PLATFORM_TASK_SUBMITTED", {"question": "q"}),
        # Missing KB scope on TASK_DISPATCHED
        ("TASK_DISPATCHED", {"question": "q"}),
        # Non-UUID string element in knowledgeBaseIdsJson on PLATFORM_TASK_SUBMITTED
        ("PLATFORM_TASK_SUBMITTED", {"question": "q", "knowledgeBaseIdsJson": '["not-a-valid-uuid"]'}),
        # Non-UUID string element in knowledgeBaseIds on TASK_DISPATCHED
        ("TASK_DISPATCHED", {"question": "q", "knowledgeBaseIds": ["not-a-valid-uuid"]}),
        # Empty list in knowledgeBaseIds on TASK_DISPATCHED
        ("TASK_DISPATCHED", {"question": "q", "knowledgeBaseIds": []}),
        # Malformed JSON on TASK_DISPATCHED
        ("TASK_DISPATCHED", {"question": "q", "knowledgeBaseIdsJson": "[bad"}),
    ]

    for idx, (logical_type, opaque) in enumerate(invalid_cases):
        envelope = json.dumps(
            {
                "schemaVersion": "ks-platform-msg-v1",
                "contractStatus": "CONFIRMED_BOTH",
                "messageId": f"outbox:invalid-kb-{idx}",
                "taskId": f"99999999-9999-4999-8999-99999999990{idx}",
                "spaceId": space_uuid,
                "logicalType": logical_type,
                "traceId": f"trace-invalid-{idx}",
                "opaquePayloadJson": json.dumps(opaque),
            }
        )
        with pytest.raises(ValueError):
            bridge.process_command(envelope)
