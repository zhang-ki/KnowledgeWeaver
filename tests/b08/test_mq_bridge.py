"""Unit tests for KnowledgeWeaver RabbitMQ kw-external-v1 bridge."""

from __future__ import annotations

import json
from typing import Any
from uuid import NAMESPACE_URL, UUID, uuid5

import httpx
import pytest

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


@pytest.mark.parametrize(
    ("file_name", "source_kind", "staged_name", "legacy_name"),
    [
        ("acceptance.md", "markdown", "acceptance.md", None),
        ("\u9879\u76ee\u8d44\u6599.pdf", "pdf", "document.pdf", "pdf"),
        # No legacy copy here: a 120-char legacy name exceeds Windows MAX_PATH under pytest's tmp dir.
        ("a" * 146 + ".pdf", "pdf", "a" * 92 + ".pdf", None),
    ],
)
def test_mq_bridge_syncs_uploaded_resource_to_space_corpus(
    tmp_path: Any,
    monkeypatch: Any,
    file_name: str,
    source_kind: str,
    staged_name: str,
    legacy_name: str | None,
) -> None:
    import hashlib

    space_uuid = "ee3b0d60-e5f7-49c8-95f9-228a98437753"
    doc_bytes = b"# Joint Acceptance\nVerification code: KS-KW-SYNC-20261130\n"
    doc_sha = hashlib.sha256(doc_bytes).hexdigest()
    stage_dir = tmp_path / space_uuid / "res-1" / "ver-1"
    if legacy_name:
        stage_dir.mkdir(parents=True)
        (stage_dir / legacy_name).write_bytes(doc_bytes)
    recorded_calls: list[tuple[str, str, dict[str, Any]]] = []

    def kw_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/sources" and request.method == "POST":
            body = json.loads(request.content.decode())
            recorded_calls.append(("POST", "/v1/sources", body))
            assert body["corpus_id"] == space_uuid
            assert body["kind"] == source_kind
            return httpx.Response(
                201,
                json={
                    "id": "src-sync-1",
                    "corpus_id": space_uuid,
                    "kind": source_kind,
                    "display_name": body["display_name"],
                    "indexed": False,
                },
            )
        if request.url.path == "/v1/ingestions" and request.method == "POST":
            body = json.loads(request.content.decode())
            recorded_calls.append(("POST", "/v1/ingestions", body))
            assert body["source_id"] == "src-sync-1"
            assert body.get("retry_failed") is True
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
                    "fileName": file_name,
                    "checksumSha256": doc_sha,
                }
            ),
        }
    )

    events = bridge.process_command(envelope)
    assert events == []
    assert [c[1] for c in recorded_calls] == ["/v1/sources", "/v1/ingestions"]
    assert [file.name for file in stage_dir.iterdir()] == [staged_name]
    assert (stage_dir / staged_name).read_bytes() == doc_bytes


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


def test_mq_bridge_forwards_multi_turn_conversation_history(tmp_path: Any) -> None:
    space_uuid = "ee3b0d60-e5f7-49c8-95f9-228a98437753"
    kb_id = "19cf0017-0df6-47a6-ad31-4769a691cf03"
    captured_inv_body: dict[str, Any] = {}

    def kw_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/investigations" and request.method == "POST":
            captured_inv_body.update(json.loads(request.content.decode()))
            return httpx.Response(202, json={"run_id": "run-mt-1", "state": "running"})
        if request.url.path == "/v1/investigations/run-mt-1" and request.method == "GET":
            return httpx.Response(
                200,
                json={
                    "run_id": "run-mt-1",
                    "state": "succeeded",
                    "answer": {
                        "status": "answered",
                        "claims": [{"text": "TCP 使用三次握手建立连接。", "evidence_ids": [], "relation_ids": []}],
                        "unanswered": [],
                    },
                },
            )
        raise AssertionError(f"Unexpected KW request: {request.method} {request.url}")

    api = KwApiClient(client=httpx.Client(base_url="http://127.0.0.1:8000", transport=httpx.MockTransport(kw_handler)))
    bridge = KnowledgeWeaverMqBridge(api, sync_staging_root=tmp_path)
    bridge.source_map.record(
        "src-pdf-1",
        corpus_id=space_uuid,
        knowledge_base_id=kb_id,
        resource_id="res-1",
        version_id="ver-1",
        display_name="计网笔记.pdf",
    )

    envelope = json.dumps(
        {
            "schemaVersion": "ks-platform-msg-v1",
            "contractStatus": "CONFIRMED_BOTH",
            "messageId": "outbox:mt-2",
            "taskId": "88888888-8888-4888-8888-888888888802",
            "spaceId": space_uuid,
            "logicalType": "PLATFORM_TASK_SUBMITTED",
            "traceId": "trace-mt-2",
            "opaquePayloadJson": json.dumps(
                {
                    "question": "把刚才提到的TCP连接建立展开讲讲",
                    "knowledgeBaseIdsJson": json.dumps([kb_id]),
                    "conversationHistory": [
                        {"role": "user", "content": "计网笔记讲了哪些核心内容？"},
                        {"role": "assistant", "content": "主要涵盖运输层 TCP/UDP、拥塞控制与子网划分。"},
                    ],
                }
            ),
        }
    )

    events = bridge.process_command(envelope)
    assert [rk for rk, _ in events] == ["kw.event.task.running", "kw.event.task.completed"]
    assert captured_inv_body["conversation_history"] == [
        {"role": "user", "content": "计网笔记讲了哪些核心内容？"},
        {"role": "assistant", "content": "主要涵盖运输层 TCP/UDP、拥塞控制与子网划分。"},
    ]


def test_mq_bridge_forwards_rolling_summary_and_emits_compressed_summary(tmp_path: Any) -> None:
    space_uuid = "66666666-6666-4666-8666-666666666602"
    kb_id = "77777777-7777-4777-8777-777777777702"
    captured_inv_body: dict[str, object] = {}

    def kw_handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST" and request.url.path == "/v1/investigations":
            captured_inv_body.update(json.loads(request.content.decode("utf-8")))
            return httpx.Response(202, json={"run_id": "run-sum-1", "state": "running"})
        if request.method == "GET" and request.url.path == "/v1/investigations/run-sum-1":
            return httpx.Response(
                200,
                json={
                    "run_id": "run-sum-1",
                    "state": "succeeded",
                    "status": "answered",
                    "conversation_summary": "已讨论 Conv2d 的前向传播（GEMM/Winograd/FFT）与反向传播机制。",
                    "answer": {
                        "status": "answered",
                        "claims": [{"text": "Winograd 路径适用于特定大尺寸输入。", "evidence_ids": [], "relation_ids": []}],
                        "unanswered": [],
                    },
                },
            )
        raise AssertionError(f"Unexpected KW request: {request.method} {request.url}")

    api = KwApiClient(client=httpx.Client(base_url="http://127.0.0.1:8000", transport=httpx.MockTransport(kw_handler)))
    bridge = KnowledgeWeaverMqBridge(api, sync_staging_root=tmp_path)
    bridge.source_map.record(
        "src-py-1",
        corpus_id=space_uuid,
        knowledge_base_id=kb_id,
        resource_id="res-py-1",
        version_id="ver-py-1",
        display_name="functions.py",
    )

    envelope = json.dumps(
        {
            "schemaVersion": "ks-platform-msg-v1",
            "contractStatus": "CONFIRMED_BOTH",
            "messageId": "outbox:sum-1",
            "taskId": "88888888-8888-4888-8888-888888888803",
            "spaceId": space_uuid,
            "logicalType": "PLATFORM_TASK_SUBMITTED",
            "traceId": "trace-sum-1",
            "opaquePayloadJson": json.dumps(
                {
                    "question": "Winograd 触发条件是什么？",
                    "knowledgeBaseIdsJson": json.dumps([kb_id]),
                    "conversationSummary": "- 问: 讲解Conv2d | 答: 包含前向与反向传播。",
                    "previousConversationSummary": "",
                    "turnsToCompress": [
                        {"role": "user", "content": "讲解Conv2d"},
                        {"role": "assistant", "content": "包含前向与反向传播。"},
                    ],
                    "summaryCoveredUntil": "2026-12-04T09:02:00Z",
                    "summaryCoveredTurns": 2,
                    "conversationHistory": [
                        {"role": "user", "content": "它的反向传播呢？"},
                        {"role": "assistant", "content": "通过 backward 计算输入和权重梯度。"},
                    ],
                }
            ),
        }
    )

    events = bridge.process_command(envelope)
    assert [rk for rk, _ in events] == ["kw.event.task.running", "kw.event.task.completed"]
    assert captured_inv_body["conversation_summary"] == "- 问: 讲解Conv2d | 答: 包含前向与反向传播。"
    assert len(captured_inv_body["turns_to_compress"]) == 2  # type: ignore[arg-type]
    completed_payload = events[1][1]
    assert completed_payload["conversationSummary"] == "已讨论 Conv2d 的前向传播（GEMM/Winograd/FFT）与反向传播机制。"
    assert completed_payload["summaryCoveredUntil"] == "2026-12-04T09:02:00Z"
    assert completed_payload["summaryCoveredTurns"] == 2


def test_mq_bridge_skips_404_deleted_resource_but_rejects_500(monkeypatch: pytest.MonkeyPatch, tmp_path: Any) -> None:
    space_uuid = "66666666-6666-4666-8666-666666666603"
    api = KwApiClient(
        client=httpx.Client(
            base_url="http://127.0.0.1:8000",
            transport=httpx.MockTransport(lambda req: (_ for _ in ()).throw(AssertionError(f"Unexpected {req.url}"))),
        )
    )
    bridge = KnowledgeWeaverMqBridge(
        api,
        ks_internal_api_url="http://127.0.0.1:8080",
        ks_internal_sync_token="sync-tok",
        sync_staging_root=tmp_path,
    )
    envelope = json.dumps(
        {
            "schemaVersion": "ks-platform-msg-v1",
            "contractStatus": "CONFIRMED_BOTH",
            "messageId": "outbox:sync-deleted-1",
            "taskId": "res-del-1",
            "spaceId": space_uuid,
            "logicalType": "RESOURCE_UPLOADED",
            "payloadRef": f"/api/v1/internal/spaces/{space_uuid}/resources/res-del-1/versions/ver-1/content",
            "opaquePayloadJson": json.dumps(
                {"resourceId": "res-del-1", "versionId": "ver-1", "fileName": "deleted.md"}
            ),
        }
    )

    # 404 (soft-deleted resource) skips cleanly without raising ResourceSyncError -> DLQ
    monkeypatch.setattr(
        httpx,
        "get",
        lambda url, *, headers, timeout: httpx.Response(404, request=httpx.Request("GET", url)),
    )
    assert bridge.process_command(envelope) == []

    # 500 still raises ResourceSyncError (fail-closed)
    monkeypatch.setattr(
        httpx,
        "get",
        lambda url, *, headers, timeout: httpx.Response(500, request=httpx.Request("GET", url)),
    )
    with pytest.raises(ResourceSyncError):
        bridge.process_command(envelope)


def test_dispatch_command_in_worker_offloads_io_and_uses_threadsafe_callbacks() -> None:
    import threading

    from knowledge_weaver.api.mq_bridge import _dispatch_command_in_worker

    main_tid = threading.get_ident()
    worker_tids: list[int] = []
    published: list[tuple[str, dict[str, Any]]] = []
    acked: list[int] = []
    nacked: list[int] = []
    scheduled_callbacks: list[Any] = []
    release_worker = threading.Event()

    class _FakeBridge:
        def process_command(self, raw_body: bytes, *, on_event: Any) -> list[Any]:
            worker_tids.append(threading.get_ident())
            release_worker.wait(timeout=5.0)
            on_event("kw.event.task.running", {"messageId": "evt-1"})
            if raw_body == b"fail":
                raise ResourceSyncError("boom")
            return []

    class _FakeConnection:
        is_closed = False

        def add_callback_threadsafe(self, fn: Any) -> None:
            scheduled_callbacks.append(fn)
            # Simulate pika I/O loop executing callbacks promptly
            fn()

    class _FakeChannel:
        is_open = True

        def basic_publish(self, *, exchange: str, routing_key: str, body: bytes, properties: Any, mandatory: bool) -> None:
            del exchange, properties, mandatory
            published.append((routing_key, json.loads(body.decode("utf-8"))))

        def basic_ack(self, *, delivery_tag: int) -> None:
            acked.append(delivery_tag)

        def basic_nack(self, *, delivery_tag: int, requeue: bool) -> None:
            assert requeue is False
            nacked.append(delivery_tag)

    conn = _FakeConnection()
    ch = _FakeChannel()
    t1 = _dispatch_command_in_worker(
        bridge=_FakeBridge(),  # type: ignore[arg-type]
        connection=conn,
        channel=ch,
        delivery_tag=42,
        body=b"ok",
        exchange="ex",
        publish_properties_factory=lambda evt: evt,
    )
    # _dispatch_command_in_worker returns immediately before work finishes (I/O thread stays free for heartbeats)
    assert t1.is_alive()
    release_worker.set()
    t1.join(timeout=5.0)
    assert not t1.is_alive()
    assert worker_tids == [t1.ident] and worker_tids[0] != main_tid
    assert published == [("kw.event.task.running", {"messageId": "evt-1"})]
    assert acked == [42]
    assert len(scheduled_callbacks) == 2

    t2 = _dispatch_command_in_worker(
        bridge=_FakeBridge(),  # type: ignore[arg-type]
        connection=conn,
        channel=ch,
        delivery_tag=43,
        body=b"fail",
        exchange="ex",
        publish_properties_factory=lambda evt: evt,
    )
    t2.join(timeout=5.0)
    assert nacked == [43]


def test_mq_bridge_deletes_kw_sources_and_excludes_from_future_queries(tmp_path: Any) -> None:
    space_uuid = "66666666-6666-4666-8666-666666666604"
    kb_id = "77777777-7777-4777-8777-777777777704"
    res_id = "88888888-8888-4888-8888-888888888804"
    deleted_sources: list[str] = []

    def kw_handler(request: httpx.Request) -> httpx.Response:
        if request.method == "DELETE" and request.url.path == "/v1/sources/src-v1":
            deleted_sources.append("src-v1")
            return httpx.Response(202, json={"job_id": "del-job-1", "operation": "delete", "state": "running"})
        if request.method == "DELETE" and request.url.path == "/v1/sources/src-v2":
            # Simulate already deleted in KW -> 404 must be handled idempotently
            deleted_sources.append("src-v2-404")
            return httpx.Response(404, json={"code": "MISSING_REFERENCE", "message": "already deleted"})
        if request.method == "GET" and request.url.path == "/v1/jobs/del-job-1":
            return httpx.Response(200, json={"job_id": "del-job-1", "operation": "delete", "state": "succeeded"})
        raise AssertionError(f"Unexpected KW request: {request.method} {request.url}")

    api = KwApiClient(client=httpx.Client(base_url="http://127.0.0.1:8000", transport=httpx.MockTransport(kw_handler)))
    bridge = KnowledgeWeaverMqBridge(api, sync_staging_root=tmp_path)
    bridge.source_map.record(
        "src-v1",
        corpus_id=space_uuid,
        knowledge_base_id=kb_id,
        resource_id=res_id,
        version_id="11111111-1111-4111-8111-111111111101",
        display_name="secret.md",
    )
    bridge.source_map.record(
        "src-v2",
        corpus_id=space_uuid,
        knowledge_base_id=kb_id,
        resource_id=res_id,
        version_id="11111111-1111-4111-8111-111111111102",
        display_name="secret.md",
    )
    stage_dir = tmp_path / space_uuid / res_id / "v1"
    stage_dir.mkdir(parents=True)
    (stage_dir / "secret.md").write_text("confidential", encoding="utf-8")

    delete_env = json.dumps(
        {
            "schemaVersion": "ks-platform-msg-v1",
            "contractStatus": "CONFIRMED_BOTH",
            "messageId": "outbox:res-del-sync",
            "taskId": res_id,
            "spaceId": space_uuid,
            "logicalType": "RESOURCE_DELETED",
            "traceId": "trace-del-1",
            "payloadRef": "",
            "opaquePayloadJson": json.dumps({"resourceId": res_id, "knowledgeBaseId": kb_id}),
        }
    )
    assert bridge.process_command(delete_env) == []
    assert deleted_sources == ["src-v1", "src-v2-404"]
    assert bridge.source_map.source_ids_for_kbs(corpus_id=space_uuid, knowledge_base_ids=[kb_id]) == []
    assert not (tmp_path / space_uuid / res_id).exists()

    # Subsequent query against that KB must NOT hit /v1/investigations and returns INSUFFICIENT
    query_env = json.dumps(
        {
            "schemaVersion": "ks-platform-msg-v1",
            "contractStatus": "CONFIRMED_BOTH",
            "messageId": "outbox:q-after-del",
            "taskId": "99999999-9999-4999-8999-999999999904",
            "spaceId": space_uuid,
            "logicalType": "PLATFORM_TASK_SUBMITTED",
            "traceId": "trace-q-del",
            "opaquePayloadJson": json.dumps({"question": "What was in secret.md?", "knowledgeBaseIdsJson": json.dumps([kb_id])}),
        }
    )
    events = bridge.process_command(query_env)
    assert [rk for rk, _ in events] == ["kw.event.task.running", "kw.event.task.completed"]
    assert events[1][1]["resultDraft"]["statusDetail"] == "INSUFFICIENT"
