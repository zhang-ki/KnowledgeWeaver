"""Unit tests for KnowledgeWeaver RabbitMQ kw-external-v1 bridge."""

from __future__ import annotations

import json
import os
from datetime import UTC, datetime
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
from knowledge_weaver.ingestion.manifest import ManifestBuilder
from knowledge_weaver.models import Source, SourceKind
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

    api = KwApiClient(
        client=httpx.Client(
            base_url="http://127.0.0.1:8000", transport=httpx.MockTransport(handler)
        )
    )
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
            "opaquePayloadJson": json.dumps(
                {"query": "How does PyJWT verify signatures?", "sourceIds": ["src-pyjwt"]}
            ),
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

    api = KwApiClient(
        client=httpx.Client(
            base_url="http://127.0.0.1:8000", transport=httpx.MockTransport(handler)
        )
    )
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
        # Skip legacy copy: 120-char legacy name exceeds Windows MAX_PATH under tmp_path.
        ("a" * 146 + ".pdf", "pdf", "a" * 92 + ".pdf", None),
        ("package.zip", "python_repo", "", None),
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
    plain_text = doc_bytes
    is_zip = file_name.endswith(".zip")
    if is_zip:
        import io
        import zipfile

        with io.BytesIO() as buffer:
            with zipfile.ZipFile(buffer, "w") as archive:
                archive.writestr("docs/README.md", plain_text)
                archive.writestr("src/example.py", "def size(values):\n    return len(values)\n")
            doc_bytes = buffer.getvalue()
    doc_sha = hashlib.sha256(doc_bytes).hexdigest()
    stage_dir = tmp_path / space_uuid / "res-1" / ("zip" if is_zip else source_kind)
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
            return httpx.Response(
                202, json={"job_id": "job-sync-1", "operation": "ingestion", "state": "running"}
            )
        if request.url.path == "/v1/jobs/job-sync-1" and request.method == "GET":
            return httpx.Response(
                200, json={"job_id": "job-sync-1", "operation": "ingestion", "state": "succeeded"}
            )
        raise AssertionError(f"Unexpected KW request: {request.method} {request.url}")

    def serve_content(_transport: Any, request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        headers = request.headers
        assert (
            url
            == f"http://127.0.0.1:8080/api/v1/internal/spaces/{space_uuid}/resources/res-1/versions/ver-1/content"
        )
        assert headers["X-KS-Internal-Token"] == "test-sync-secret"
        return httpx.Response(200, content=doc_bytes, request=request)

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", serve_content)

    api = KwApiClient(
        client=httpx.Client(
            base_url="http://127.0.0.1:8000", transport=httpx.MockTransport(kw_handler)
        )
    )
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
            "payloadRef": (
                f"/api/v1/internal/spaces/{space_uuid}/resources/res-1/versions/ver-1/content"
            ),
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
    assert [e[1]["kind"] for e in events] == ["RESOURCE_SYNCING", "RESOURCE_SYNCED"]
    rk, evt = events[-1]
    assert rk == "kw.event.resource.synced"
    assert evt["kind"] == "RESOURCE_SYNCED"
    assert evt["taskId"] is None
    assert evt["resourceId"] == "res-1"
    assert evt["spaceId"] == space_uuid
    assert evt["kwSourceId"] == "src-sync-1"
    assert evt["commitSha"] is None
    assert evt["revisionId"] is None
    assert [c[1] for c in recorded_calls] == ["/v1/sources", "/v1/ingestions"]
    if is_zip:
        assert (stage_dir / "docs" / "README.md").read_bytes() == plain_text
        assert (stage_dir / "src" / "example.py").is_file()
        manifest = ManifestBuilder().build(
            Source(
                id=str(uuid5(NAMESPACE_URL, "test-zip-source")),
                corpus_id=space_uuid,
                kind=SourceKind.python_repo,
                logical_uri=stage_dir.as_uri(),
                display_name=file_name,
                created_at=datetime.now(UTC),
            ),
            stage_dir,
        )
        assert not manifest.rejected_files
        assert manifest.source_version is not None
        assert [entry.relative_path for entry in manifest.source_version.files] == [
            "docs/README.md",
            "src/example.py",
        ]
        # A valid archive that has no supported documents must leave the previous staging intact.
        with io.BytesIO() as buffer:
            with zipfile.ZipFile(buffer, "w") as archive:
                archive.writestr("metadata.json", "{}")
            doc_bytes = buffer.getvalue()
        next_command = json.loads(envelope)
        next_command["messageId"] = "outbox:sync-2"
        payload = json.loads(next_command["opaquePayloadJson"])
        payload["checksumSha256"] = hashlib.sha256(doc_bytes).hexdigest()
        next_command["opaquePayloadJson"] = json.dumps(payload)
        failed = bridge.process_command(json.dumps(next_command))
        assert [event["kind"] for _, event in failed] == ["RESOURCE_SYNC_FAILED"]
        assert failed[0][1]["errorCode"] == "ZIP_INDEXING_FAILED"
        assert (stage_dir / "docs" / "README.md").read_bytes() == plain_text
    else:
        if os.name == "nt" and staged_name.endswith(".pdf"):
            # Sibling temporary directory has an eight-character leaf.
            parent_units = len(str(stage_dir.parent).encode("utf-16-le")) // 2
            stem_capacity = 259 - parent_units - len("/12345678/.pdf")
            staged_name = staged_name[:-4][:stem_capacity] + ".pdf"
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
                json={
                    "id": src_id,
                    "corpus_id": space_uuid,
                    "kind": "markdown",
                    "display_name": body["display_name"],
                    "indexed": False,
                },
            )
        if request.url.path == "/v1/ingestions" and request.method == "POST":
            body = json.loads(request.content.decode())
            return httpx.Response(
                202,
                json={
                    "job_id": f"job-{body['source_id']}",
                    "operation": "ingestion",
                    "state": "running",
                },
            )
        if request.url.path.startswith("/v1/jobs/job-"):
            return httpx.Response(
                200,
                json={
                    "job_id": request.url.path.split("/")[-1],
                    "operation": "ingestion",
                    "state": "succeeded",
                },
            )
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
                        "claims": [
                            {
                                "text": "Limit is 4500 CNY.",
                                "evidence_ids": ["ev-kb-a"],
                                "relation_ids": [],
                            }
                        ],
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

    def serve_content(_transport: Any, request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        content = doc_a if res_a in url else doc_b
        return httpx.Response(200, content=content, request=request)

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", serve_content)

    api = KwApiClient(
        client=httpx.Client(
            base_url="http://127.0.0.1:8000", transport=httpx.MockTransport(kw_handler)
        )
    )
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
                    "payloadRef": (
                        f"/api/v1/internal/spaces/{space_uuid}/resources/{res_id}"
                        f"/versions/{ver_id}/content"
                    ),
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


def test_mq_bridge_fails_loud_when_sync_token_missing_or_ingestion_fails(
    tmp_path: Any, monkeypatch: Any
) -> None:
    import pytest

    space_uuid = "ee3b0d60-e5f7-49c8-95f9-228a98437753"
    api = KwApiClient(
        client=httpx.Client(
            base_url="http://127.0.0.1:8000",
            transport=httpx.MockTransport(
                lambda req: (
                    httpx.Response(201, json={"id": "src-fail"})
                    if req.url.path == "/v1/sources"
                    else httpx.Response(
                        202,
                        json={"job_id": "job-fail", "operation": "ingestion", "state": "running"},
                    )
                    if req.url.path == "/v1/ingestions"
                    else httpx.Response(
                        200,
                        json={"job_id": "job-fail", "operation": "ingestion", "state": "failed"},
                    )
                )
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
            "payloadRef": (
                f"/api/v1/internal/spaces/{space_uuid}/resources/res-fail"
                "/versions/ver-fail/content"
            ),
            "opaquePayloadJson": json.dumps(
                {"resourceId": "res-fail", "versionId": "ver-fail", "fileName": "a.md"}
            ),
        }
    )

    bridge_no_token = KnowledgeWeaverMqBridge(
        api,
        ks_internal_api_url="http://127.0.0.1:8080",
        ks_internal_sync_token="",
        sync_staging_root=tmp_path,
    )
    with pytest.raises(ResourceSyncConfigurationError):
        bridge_no_token.process_command(envelope)

    monkeypatch.setattr(
        httpx.HTTPTransport,
        "handle_request",
        lambda _transport, request: httpx.Response(200, content=b"# Test\n", request=request),
    )
    bridge_with_token = KnowledgeWeaverMqBridge(
        api,
        ks_internal_api_url="http://127.0.0.1:8080",
        ks_internal_sync_token="tok",
        sync_staging_root=tmp_path,
    )
    with pytest.raises(ResourceSyncError):
        bridge_with_token.process_command(envelope)

    web_envelope = json.loads(envelope)
    web_envelope["opaquePayloadJson"] = json.dumps(
        {"resourceId": "res-fail", "versionId": "ver-fail", "fileName": "web-page.html",
         "resourceType": "WEB_PAGE"}
    )
    events = bridge_with_token.process_command(json.dumps(web_envelope))
    assert events[-1][1]["kind"] == "RESOURCE_SYNC_FAILED"
    assert events[-1][1]["errorCode"] == "INGESTION_FAILED"


def test_mq_bridge_fails_closed_on_malformed_empty_or_missing_kb_scope(tmp_path: Any) -> None:
    import pytest

    space_uuid = "ee3b0d60-e5f7-49c8-95f9-228a98437753"

    def fail_if_called(request: httpx.Request) -> httpx.Response:
        raise AssertionError(
            f"KW API must NOT be called on invalid KB scope: {request.method} {request.url}"
        )

    api = KwApiClient(
        client=httpx.Client(
            base_url="http://127.0.0.1:8000", transport=httpx.MockTransport(fail_if_called)
        )
    )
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
        (
            "PLATFORM_TASK_SUBMITTED",
            {"question": "q", "knowledgeBaseIdsJson": '["not-a-valid-uuid"]'},
        ),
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
                        "claims": [
                            {
                                "text": "TCP 使用三次握手建立连接。",
                                "evidence_ids": [],
                                "relation_ids": [],
                            }
                        ],
                        "unanswered": [],
                    },
                },
            )
        raise AssertionError(f"Unexpected KW request: {request.method} {request.url}")

    api = KwApiClient(
        client=httpx.Client(
            base_url="http://127.0.0.1:8000", transport=httpx.MockTransport(kw_handler)
        )
    )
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
                        {
                            "role": "assistant",
                            "content": "主要涵盖运输层 TCP/UDP、拥塞控制与子网划分。",
                        },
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
                    "conversation_summary": (
                        "已讨论 Conv2d 的前向传播（GEMM/Winograd/FFT）与反向传播机制。"
                    ),
                    "answer": {
                        "status": "answered",
                        "claims": [
                            {
                                "text": "Winograd 路径适用于特定大尺寸输入。",
                                "evidence_ids": [],
                                "relation_ids": [],
                            }
                        ],
                        "unanswered": [],
                    },
                },
            )
        raise AssertionError(f"Unexpected KW request: {request.method} {request.url}")

    api = KwApiClient(
        client=httpx.Client(
            base_url="http://127.0.0.1:8000", transport=httpx.MockTransport(kw_handler)
        )
    )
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
    assert (
        captured_inv_body["conversation_summary"] == "- 问: 讲解Conv2d | 答: 包含前向与反向传播。"
    )
    assert len(captured_inv_body["turns_to_compress"]) == 2  # type: ignore[arg-type]
    completed_payload = events[1][1]
    assert (
        completed_payload["conversationSummary"]
        == "已讨论 Conv2d 的前向传播（GEMM/Winograd/FFT）与反向传播机制。"
    )
    assert completed_payload["summaryCoveredUntil"] == "2026-12-04T09:02:00Z"
    assert completed_payload["summaryCoveredTurns"] == 2


def test_mq_bridge_skips_404_deleted_resource_but_rejects_500(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Any
) -> None:
    space_uuid = "66666666-6666-4666-8666-666666666603"
    api = KwApiClient(
        client=httpx.Client(
            base_url="http://127.0.0.1:8000",
            transport=httpx.MockTransport(
                lambda req: (_ for _ in ()).throw(AssertionError(f"Unexpected {req.url}"))
            ),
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
            "payloadRef": (
                f"/api/v1/internal/spaces/{space_uuid}/resources/res-del-1/versions/ver-1/content"
            ),
            "opaquePayloadJson": json.dumps(
                {"resourceId": "res-del-1", "versionId": "ver-1", "fileName": "deleted.md"}
            ),
        }
    )

    # 404 (soft-deleted resource) skips cleanly without raising ResourceSyncError -> DLQ
    monkeypatch.setattr(
        httpx.HTTPTransport,
        "handle_request",
        lambda _transport, request: httpx.Response(404, request=request),
    )
    assert bridge.process_command(envelope) == []

    # 500 still raises ResourceSyncError (fail-closed)
    monkeypatch.setattr(
        httpx.HTTPTransport,
        "handle_request",
        lambda _transport, request: httpx.Response(500, request=request),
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

        def basic_publish(
            self, *, exchange: str, routing_key: str, body: bytes, properties: Any, mandatory: bool
        ) -> None:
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
    # _dispatch_command_in_worker returns before work finishes (I/O thread stays free).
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
            return httpx.Response(
                202, json={"job_id": "del-job-1", "operation": "delete", "state": "running"}
            )
        if request.method == "DELETE" and request.url.path == "/v1/sources/src-v2":
            # Simulate already deleted in KW -> 404 must be handled idempotently
            deleted_sources.append("src-v2-404")
            return httpx.Response(
                404, json={"code": "MISSING_REFERENCE", "message": "already deleted"}
            )
        if request.method == "GET" and request.url.path == "/v1/jobs/del-job-1":
            return httpx.Response(
                200, json={"job_id": "del-job-1", "operation": "delete", "state": "succeeded"}
            )
        raise AssertionError(f"Unexpected KW request: {request.method} {request.url}")

    api = KwApiClient(
        client=httpx.Client(
            base_url="http://127.0.0.1:8000", transport=httpx.MockTransport(kw_handler)
        )
    )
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
    assert (
        bridge.source_map.source_ids_for_kbs(corpus_id=space_uuid, knowledge_base_ids=[kb_id]) == []
    )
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
            "opaquePayloadJson": json.dumps(
                {"question": "What was in secret.md?", "knowledgeBaseIdsJson": json.dumps([kb_id])}
            ),
        }
    )
    events = bridge.process_command(query_env)
    assert [rk for rk, _ in events] == ["kw.event.task.running", "kw.event.task.completed"]
    assert events[1][1]["resultDraft"]["statusDetail"] == "INSUFFICIENT"


def test_mq_bridge_13_tool_trace_dual_version_citations_and_catalog_only_answers(
    tmp_path: Any,
) -> None:
    space_uuid = "66666666-6666-4666-8666-666666666610"
    kb_id = "77777777-7777-4777-8777-777777777710"
    res_id = "88888888-8888-4888-8888-888888888810"
    kw_repo_id = "src-gh-demo"
    evidence_calls: list[tuple[str, dict[str, str]]] = []

    def kw_handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST" and request.url.path == "/v1/investigations":
            body = json.loads(request.content.decode())
            if "有哪些资料" in body["query"]:
                return httpx.Response(202, json={"run_id": "run-cat", "state": "running"})
            return httpx.Response(202, json={"run_id": "run-diff", "state": "running"})
        if request.method == "GET" and request.url.path == "/v1/investigations/run-diff":
            return httpx.Response(
                200,
                json={
                    "run_id": "run-diff",
                    "state": "succeeded",
                    "answer": {
                        "id": "ans-diff",
                        "investigation_id": "inv-diff",
                        "context": {"generation_id": "gen-v2"},
                        "status": "answered",
                        "claims": [
                            {
                                "text": "v2 新增 strict 参数并移除 legacy_check。",
                                "evidence_ids": ["ev-v2", "ev-v1-hist", "ev-missing"],
                                "relation_ids": [],
                            }
                        ],
                        "unanswered": [],
                    },
                    "trace": [
                        {
                            "step": 1,
                            "turn": 1,
                            "tool_call": {
                                "id": "tc1",
                                "name": "list_source_revisions",
                                "arguments": {"source_id": kw_repo_id},
                            },
                            "tool_result_returned": {"hit_count": 2, "offered_evidence_ids": []},
                            "observation": {"new_evidence_count": 0, "usage": {"elapsed_ms": 14}},
                            "stop_reason": None,
                        },
                        {
                            "step": 2,
                            "turn": 2,
                            "tool_call": {
                                "id": "tc2",
                                "name": "diff_versions",
                                "arguments": {"source_id": kw_repo_id, "detail_level": "full"},
                            },
                            "tool_result_returned": {
                                "hit_count": 4,
                                "offered_evidence_ids": ["ev-v2", "ev-v1-hist"],
                            },
                            "observation": {"new_evidence_count": 2, "usage": {"elapsed_ms": 48}},
                            "stop_reason": None,
                        },
                        {
                            "step": 3,
                            "turn": 2,
                            "tool_call": {
                                "id": "tc3",
                                "name": "trace_call_graph",
                                "arguments": {"symbol": "verify_token", "direction": "both"},
                            },
                            "tool_result_returned": {
                                "hit_count": 3,
                                "offered_evidence_ids": ["ev-v2"],
                            },
                            "observation": {"new_evidence_count": 0, "usage": {"elapsed_ms": 22}},
                            "stop_reason": "sufficient_evidence",
                        },
                        {"step": 3, "turn": 3, "selected_action": None},
                    ],
                },
            )
        if request.method == "GET" and request.url.path == "/v1/investigations/run-cat":
            return httpx.Response(
                200,
                json={
                    "run_id": "run-cat",
                    "state": "succeeded",
                    "answer": {
                        "id": "ans-cat",
                        "investigation_id": "inv-cat",
                        "context": {"generation_id": "gen-v2"},
                        "status": "answered",
                        "claims": [
                            {
                                "text": "当前知识库共有 1 个 GitHub 仓库来源：weaver-demo。",
                                "evidence_ids": [],
                                "relation_ids": [],
                            }
                        ],
                        "unanswered": [],
                    },
                    "trace": [
                        {
                            "step": 1,
                            "turn": 1,
                            "tool_call": {"id": "tc1", "name": "list_sources", "arguments": {}},
                            "tool_result_returned": {"hit_count": 1, "offered_evidence_ids": []},
                            "observation": {"new_evidence_count": 0, "usage": {"elapsed_ms": 9}},
                        }
                    ],
                },
            )
        if request.method == "GET" and request.url.path == "/v1/evidence/ev-v2":
            evidence_calls.append(("ev-v2", dict(request.url.params)))
            return httpx.Response(
                200,
                json={
                    "evidence_id": "ev-v2",
                    "generation_id": "gen-v2",
                    "source_id": kw_repo_id,
                    "source_name": "weaver-demo",
                    "relative_path": "app/auth.py",
                    "locator": {"path": "app/auth.py", "line_start": 10, "line_end": 18},
                    "quote": "def verify_token(token, strict=True):",
                    "is_historical": False,
                    "revision_id": "rev-v2",
                    "commit_sha": "2222222abcdef",
                },
            )
        if request.method == "GET" and request.url.path == "/v1/evidence/ev-v1-hist":
            evidence_calls.append(("ev-v1-hist", dict(request.url.params)))
            return httpx.Response(
                200,
                json={
                    "evidence_id": "ev-v1-hist",
                    "generation_id": "gen-v1",
                    "source_id": kw_repo_id,
                    "source_name": "weaver-demo",
                    "relative_path": "app/auth.py",
                    "locator": {"path": "app/auth.py", "line_start": 8, "line_end": 14},
                    "quote": "def verify_token(token): return legacy_check(token)",
                    "is_historical": True,
                    "revision_id": "rev-v1",
                    "commit_sha": "1111111abcdef",
                },
            )
        if request.method == "GET" and request.url.path == "/v1/evidence/ev-missing":
            evidence_calls.append(("ev-missing", dict(request.url.params)))
            return httpx.Response(404, json={"code": "MISSING_REFERENCE", "message": "not found"})
        raise AssertionError(f"Unexpected request: {request.method} {request.url}")

    api = KwApiClient(
        client=httpx.Client(
            base_url="http://127.0.0.1:8000", transport=httpx.MockTransport(kw_handler)
        )
    )
    bridge = KnowledgeWeaverMqBridge(api, sync_staging_root=tmp_path)

    # 1. Dual-version diff via kwSourceIds + sourceMetadataByKwId (no local source_map entry).
    diff_env = json.dumps(
        {
            "schemaVersion": "ks-platform-msg-v1",
            "contractStatus": "CONFIRMED_BOTH",
            "messageId": "outbox:diff-1",
            "taskId": "99999999-9999-4999-8999-999999999910",
            "spaceId": space_uuid,
            "logicalType": "PLATFORM_TASK_SUBMITTED",
            "traceId": "trace-diff-1",
            "opaquePayloadJson": json.dumps(
                {
                    "question": "分析最近两个版本的变化",
                    "knowledgeBaseIdsJson": json.dumps([kb_id]),
                    "kwSourceIds": [kw_repo_id],
                    "sourceMetadataByKwId": {
                        kw_repo_id: {
                            "knowledgeBaseId": kb_id,
                            "resourceId": res_id,
                            "displayName": "weaver-demo",
                        }
                    },
                }
            ),
        }
    )
    events = bridge.process_command(diff_env)
    assert [rk for rk, _ in events] == ["kw.event.task.running", "kw.event.task.completed"]
    assert all(params.get("allow_historical") == "true" for _, params in evidence_calls)

    draft = events[1][1]["resultDraft"]
    assert draft["statusDetail"] == "ANSWERED"
    assert [t["toolName"] for t in draft["toolTraces"]] == [
        "list_source_revisions",
        "diff_versions",
        "trace_call_graph",
    ]
    assert draft["toolTraces"][1]["hitCount"] == 4
    assert draft["toolTraces"][1]["offeredEvidenceIds"] == ["ev-v2", "ev-v1-hist"]
    assert draft["toolTraces"][2]["stopReason"] == "sufficient_evidence"

    refs = draft["references"]
    assert len(refs) == 3  # ev-missing degrades gracefully without dropping the answer
    assert refs[0]["isHistorical"] is False
    assert refs[0]["sourceRevisionId"] == "rev-v2"
    assert refs[0]["commitSha"] == "2222222abcdef"
    assert refs[0]["knowledgeBaseId"] == kb_id
    assert refs[0]["resourceId"] == res_id
    assert refs[0]["resourceVersionId"] is None  # Git repo has no KS ResourceVersionEntity

    assert refs[1]["isHistorical"] is True
    assert refs[1]["sourceRevisionId"] == "rev-v1"
    assert refs[1]["commitSha"] == "1111111abcdef"
    assert "@1111111" in refs[1]["locatorHint"]
    assert refs[1]["opaqueRef"] == "kw:evidence:gen-v1:ev-v1-hist"
    assert refs[1]["resourceVersionId"] is None

    # 2. Catalog-only answer with empty citations must succeed as ANSWERED (never dropped)
    cat_env = json.dumps(
        {
            "schemaVersion": "ks-platform-msg-v1",
            "contractStatus": "CONFIRMED_BOTH",
            "messageId": "outbox:cat-1",
            "taskId": "99999999-9999-4999-8999-999999999911",
            "spaceId": space_uuid,
            "logicalType": "PLATFORM_TASK_SUBMITTED",
            "traceId": "trace-cat-1",
            "opaquePayloadJson": json.dumps(
                {
                    "question": "当前知识库有哪些资料？",
                    "knowledgeBaseIdsJson": json.dumps([kb_id]),
                    "kwSourceIds": [kw_repo_id],
                }
            ),
        }
    )
    cat_events = bridge.process_command(cat_env)
    assert [rk for rk, _ in cat_events] == ["kw.event.task.running", "kw.event.task.completed"]
    cat_draft = cat_events[1][1]["resultDraft"]
    assert cat_draft["statusDetail"] == "ANSWERED"
    assert "weaver-demo" in cat_draft["summary"]
    assert cat_draft["references"] == []
    assert [t["toolName"] for t in cat_draft["toolTraces"]] == ["list_sources"]


def test_mq_bridge_git_repository_sync_refresh_and_delete(tmp_path: Any) -> None:
    space_uuid = "66666666-6666-4666-8666-666666666620"
    kb_id = "77777777-7777-4777-8777-777777777720"
    res_id = "88888888-8888-4888-8888-888888888820"
    kw_source_id = "aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaa20"
    calls: list[tuple[str, str, dict[str, Any] | None]] = []

    def kw_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode()) if request.content else None
        calls.append((request.method, request.url.path, body))
        if request.method == "POST" and request.url.path == "/v1/sources/github":
            assert body is not None and body["corpus_id"] == space_uuid
            return httpx.Response(
                201,
                json={
                    "source": {
                        "id": kw_source_id,
                        "display_name": "weaver-demo",
                        "origin_type": "github",
                    },
                    "sync": {"commit_sha": "aaa11112222", "changed": True},
                    "job": {"job_id": "job-gh-sync", "operation": "ingestion", "state": "running"},
                },
            )
        if request.method == "POST" and request.url.path == f"/v1/sources/{kw_source_id}/refresh":
            assert body is not None and body["corpus_id"] == space_uuid
            if body.get("ref_name") == "broken-branch":
                return httpx.Response(
                    503, json={"code": "PROVIDER_UNAVAILABLE", "message": "git fetch failed"}
                )
            return httpx.Response(
                202,
                json={
                    "source_id": kw_source_id,
                    "changed": True,
                    "commit_sha": "bbb22223333",
                    "job": {"job_id": "job-gh-ref", "operation": "ingestion", "state": "running"},
                },
            )
        if request.method == "GET" and request.url.path in {
            "/v1/jobs/job-gh-sync",
            "/v1/jobs/job-gh-ref",
            "/v1/jobs/job-gh-del",
        }:
            return httpx.Response(
                200, json={"job_id": request.url.path.split("/")[-1], "state": "succeeded"}
            )
        if request.method == "GET" and request.url.path == f"/v1/sources/{kw_source_id}/revisions":
            rev_id = "rev-2" if any(p.endswith("/refresh") for _, p, _ in calls) else "rev-1"
            return httpx.Response(
                200, json={"current_revision_id": rev_id, "revisions": [{"revision_id": rev_id}]}
            )
        if request.method == "DELETE" and request.url.path == f"/v1/sources/{kw_source_id}":
            return httpx.Response(
                202, json={"job_id": "job-gh-del", "operation": "delete", "state": "running"}
            )
        raise AssertionError(f"Unexpected KW request: {request.method} {request.url}")

    api = KwApiClient(
        client=httpx.Client(
            base_url="http://127.0.0.1:8000", transport=httpx.MockTransport(kw_handler)
        )
    )
    bridge = KnowledgeWeaverMqBridge(api, sync_staging_root=tmp_path)

    # 1. GIT_REPOSITORY_SYNC -> emits RESOURCE_SYNCED and records ks_source_map
    sync_env = json.dumps(
        {
            "schemaVersion": "ks-platform-msg-v1",
            "contractStatus": "CONFIRMED_BOTH",
            "messageId": "outbox:git-sync-1",
            "taskId": res_id,
            "spaceId": space_uuid,
            "logicalType": "GIT_REPOSITORY_SYNC",
            "traceId": "trace-git-1",
            "opaquePayloadJson": json.dumps(
                {
                    "resourceId": res_id,
                    "knowledgeBaseId": kb_id,
                    "spaceId": space_uuid,
                    "displayName": "weaver-demo",
                    "repoUrl": "https://github.com/octocat/weaver-demo",
                    "refKind": "branch",
                    "refName": "main",
                    "kind": "python_repo",
                    "isPrivate": False,
                }
            ),
        }
    )
    sync_events = bridge.process_command(sync_env)
    assert [e[1]["kind"] for e in sync_events] == ["RESOURCE_SYNCING", "RESOURCE_SYNCED"]
    rk, evt = sync_events[-1]
    assert rk == "kw.event.resource.synced"
    assert evt["kind"] == "RESOURCE_SYNCED"
    assert evt["taskId"] is None
    assert evt["resourceId"] == res_id
    assert evt["spaceId"] == space_uuid
    assert evt["kwSourceId"] == kw_source_id
    assert evt["commitSha"] == "aaa11112222"
    assert evt["revisionId"] == "rev-1"
    assert bridge.source_map.source_ids_for_kbs(
        corpus_id=space_uuid, knowledge_base_ids=[kb_id]
    ) == [kw_source_id]
    assert bridge.source_map.lookup(kw_source_id)["version_id"] is None  # type: ignore[index]

    # 2. GIT_REPOSITORY_REFRESH -> looks up kwSourceId, refreshes, emits RESOURCE_SYNCED
    ref_env = json.dumps(
        {
            "schemaVersion": "ks-platform-msg-v1",
            "contractStatus": "CONFIRMED_BOTH",
            "messageId": "outbox:git-ref-1",
            "taskId": res_id,
            "spaceId": space_uuid,
            "logicalType": "GIT_REPOSITORY_REFRESH",
            "traceId": "trace-git-2",
            "opaquePayloadJson": json.dumps(
                {"resourceId": res_id, "knowledgeBaseId": kb_id, "spaceId": space_uuid}
            ),
        }
    )
    ref_events = bridge.process_command(ref_env)
    assert [e[1]["kind"] for e in ref_events] == ["RESOURCE_SYNCING", "RESOURCE_SYNCED"]
    assert ref_events[-1][0] == "kw.event.resource.synced"
    assert ref_events[-1][1]["kind"] == "RESOURCE_SYNCED"
    assert ref_events[-1][1]["commitSha"] == "bbb22223333"
    assert ref_events[-1][1]["revisionId"] == "rev-2"

    # 3. Failed refresh emits RESOURCE_SYNC_FAILED with retryable=True on 503
    bad_ref_env = json.dumps(
        {
            "schemaVersion": "ks-platform-msg-v1",
            "contractStatus": "CONFIRMED_BOTH",
            "messageId": "outbox:git-ref-fail",
            "taskId": res_id,
            "spaceId": space_uuid,
            "logicalType": "GIT_REPOSITORY_REFRESH",
            "traceId": "trace-git-fail",
            "opaquePayloadJson": json.dumps({"resourceId": res_id, "refName": "broken-branch"}),
        }
    )
    fail_events = bridge.process_command(bad_ref_env)
    assert len(fail_events) == 1
    assert fail_events[0][1]["kind"] == "RESOURCE_SYNC_FAILED"
    assert fail_events[0][1]["errorCode"] == "PROVIDER_UNAVAILABLE"
    assert fail_events[0][1]["retryable"] is True

    # 4. Missing repoUrl on GIT_REPOSITORY_SYNC fails closed -> ValueError (DLQ)
    invalid_sync = json.dumps(
        {
            "schemaVersion": "ks-platform-msg-v1",
            "contractStatus": "CONFIRMED_BOTH",
            "messageId": "outbox:git-sync-bad",
            "taskId": res_id,
            "spaceId": space_uuid,
            "logicalType": "GIT_REPOSITORY_SYNC",
            "opaquePayloadJson": json.dumps({"resourceId": res_id}),
        }
    )
    with pytest.raises(ValueError, match="repoUrl"):
        bridge.process_command(invalid_sync)

    # 5. RESOURCE_DELETED with explicit kwSourceId deletes GitHub source and clears mapping
    del_env = json.dumps(
        {
            "schemaVersion": "ks-platform-msg-v1",
            "contractStatus": "CONFIRMED_BOTH",
            "messageId": "outbox:git-del-1",
            "taskId": res_id,
            "spaceId": space_uuid,
            "logicalType": "RESOURCE_DELETED",
            "opaquePayloadJson": json.dumps({"resourceId": res_id, "kwSourceId": kw_source_id}),
        }
    )
    assert bridge.process_command(del_env) == []
    assert (
        bridge.source_map.source_ids_for_kbs(corpus_id=space_uuid, knowledge_base_ids=[kb_id]) == []
    )


def test_build_completed_event_truncates_oversized_summary_for_ks_db_column() -> None:
    from knowledge_weaver.api.mq_bridge import build_completed_event

    evt = build_completed_event(
        task_id="11111111-1111-4111-8111-111111111199",
        trace_id="trace-big",
        command_message_id="outbox:big",
        investigation={
            "answer": {
                "status": "answered",
                "context": {"generation_id": "gen-big"},
                "claims": [{"text": "X" * 9500, "evidence_ids": []}],
                "unanswered": [],
            },
            "trace": [],
        },
        evidences={},
    )
    summary = evt["resultDraft"]["summary"]
    assert len(summary) == 8000
    assert summary.endswith("...")


def test_mq_bridge_config_reads_concurrency_env_vars(monkeypatch: pytest.MonkeyPatch) -> None:
    from knowledge_weaver.api.mq_bridge import MqBridgeConfig

    for key in (
        "KW_MQ_PREFETCH_COUNT",
        "KW_MQ_TASK_WORKERS",
        "KW_MQ_MUTATION_WORKERS",
        "KW_MQ_POLL_TIMEOUT_SECONDS",
        "KW_MQ_MUTATION_POLL_TIMEOUT_SECONDS",
    ):
        monkeypatch.delenv(key, raising=False)

    defaults = MqBridgeConfig.from_environment()
    assert defaults.prefetch_count == 8
    assert defaults.task_workers == 4
    assert defaults.mutation_workers == 4
    assert defaults.poll_timeout_seconds == 180
    assert defaults.mutation_poll_timeout_seconds == 900

    monkeypatch.setenv("KW_MQ_PREFETCH_COUNT", "12")
    monkeypatch.setenv("KW_MQ_TASK_WORKERS", "6")
    monkeypatch.setenv("KW_MQ_MUTATION_WORKERS", "3")
    monkeypatch.setenv("KW_MQ_POLL_TIMEOUT_SECONDS", "240")
    monkeypatch.setenv("KW_MQ_MUTATION_POLL_TIMEOUT_SECONDS", "1200")
    custom = MqBridgeConfig.from_environment()
    assert custom.prefetch_count == 12
    assert custom.task_workers == 6
    assert custom.mutation_workers == 3
    assert custom.poll_timeout_seconds == 240
    assert custom.mutation_poll_timeout_seconds == 1200


def test_command_dispatcher_runs_qa_concurrently_and_preserves_per_corpus_fifo() -> None:
    import threading

    from knowledge_weaver.api.mq_bridge import _CommandDispatcher

    space_a = "11111111-1111-4111-8111-111111111111"
    space_b = "22222222-2222-4222-8222-222222222222"
    upload_a_started = threading.Event()
    release_upload_a = threading.Event()
    delete_a_started = threading.Event()
    space_a_order: list[str] = []
    order_lock = threading.Lock()
    published: list[tuple[str, dict[str, Any]]] = []
    acked: list[int] = []
    nacked: list[tuple[int, bool]] = []
    callback_count = {"n": 0}
    io_lock = threading.Lock()

    class _FakeBridge:
        def process_command(self, raw_body: bytes, *, on_event: Any) -> list[Any]:
            env = json.loads(raw_body.decode("utf-8"))
            msg_id = env["messageId"]
            if msg_id == "upload-a":
                with order_lock:
                    space_a_order.append("upload-a-start")
                upload_a_started.set()
                assert release_upload_a.wait(timeout=5.0)
                with order_lock:
                    space_a_order.append("upload-a-end")
                on_event("kw.event.resource.synced", {"messageId": "evt-upload-a"})
                return []
            if msg_id == "delete-a":
                delete_a_started.set()
                with order_lock:
                    space_a_order.append("delete-a-start")
                    space_a_order.append("delete-a-end")
                return []
            if msg_id == "upload-b":
                on_event("kw.event.resource.synced", {"messageId": "evt-upload-b"})
                return []
            if msg_id == "qa-a":
                on_event("kw.event.task.running", {"messageId": "evt-qa-running"})
                on_event("kw.event.task.completed", {"messageId": "evt-qa-completed"})
                return []
            raise AssertionError(f"Unexpected messageId {msg_id}")

    class _FakeConnection:
        is_closed = False
        is_open = True

        def add_callback_threadsafe(self, fn: Any) -> None:
            with io_lock:
                callback_count["n"] += 1
                fn()

    class _FakeChannel:
        is_open = True

        def basic_publish(
            self, *, exchange: str, routing_key: str, body: bytes, properties: Any, mandatory: bool
        ) -> None:
            del exchange, properties, mandatory
            published.append((routing_key, json.loads(body.decode("utf-8"))))

        def basic_ack(self, *, delivery_tag: int) -> None:
            acked.append(delivery_tag)

        def basic_nack(self, *, delivery_tag: int, requeue: bool) -> None:
            nacked.append((delivery_tag, requeue))

    def _msg(msg_id: str, logical_type: str, space_id: str) -> bytes:
        return json.dumps(
            {
                "messageId": msg_id,
                "taskId": f"task-{msg_id}",
                "spaceId": space_id,
                "logicalType": logical_type,
                "opaquePayloadJson": "{}",
            }
        ).encode("utf-8")

    dispatcher = _CommandDispatcher(
        bridge=_FakeBridge(),  # type: ignore[arg-type]
        connection=_FakeConnection(),
        channel=_FakeChannel(),
        exchange="knowsphere.agent.exchange",
        publish_properties_factory=lambda evt: evt,
        task_workers=2,
        mutation_workers=2,
    )
    try:
        f_upload_a = dispatcher.dispatch(
            delivery_tag=1, body=_msg("upload-a", "RESOURCE_UPLOADED", space_a)
        )
        assert upload_a_started.wait(timeout=5.0)

        # Queue delete for the SAME space_a, upload for DIFFERENT space_b, and Q&A for space_a.
        f_delete_a = dispatcher.dispatch(
            delivery_tag=2, body=_msg("delete-a", "RESOURCE_DELETED", space_a)
        )
        f_upload_b = dispatcher.dispatch(
            delivery_tag=3, body=_msg("upload-b", "RESOURCE_UPLOADED", space_b)
        )
        f_qa_a = dispatcher.dispatch(
            delivery_tag=4, body=_msg("qa-a", "PLATFORM_TASK_SUBMITTED", space_a)
        )

        # Q&A and other-space upload MUST finish immediately while upload-a is still blocked.
        f_qa_a.result(timeout=5.0)
        f_upload_b.result(timeout=5.0)
        assert 4 in acked
        assert 3 in acked
        assert not delete_a_started.is_set()
        assert not f_upload_a.done()
        assert not f_delete_a.done()

        # Releasing upload-a allows delete-a to proceed strictly afterward (per-corpus FIFO).
        release_upload_a.set()
        f_upload_a.result(timeout=5.0)
        f_delete_a.result(timeout=5.0)
        assert space_a_order == ["upload-a-start", "upload-a-end", "delete-a-start", "delete-a-end"]
        assert sorted(acked) == [1, 2, 3, 4]
        assert nacked == []
        assert callback_count["n"] == 8  # 4 publishes + 4 acks (all via add_callback_threadsafe)
        assert [rk for rk, _ in published].count("kw.event.task.running") == 1
        assert [rk for rk, _ in published].count("kw.event.task.completed") == 1
    finally:
        dispatcher.shutdown(timeout=5.0)


def test_command_dispatcher_shutdown_abandons_queued_mutations_without_deadlock() -> None:
    import threading

    from knowledge_weaver.api.mq_bridge import _CommandDispatcher

    started = threading.Event()
    release = threading.Event()
    processed: list[str] = []
    acked: list[int] = []

    class FakeBridge:
        def process_command(self, raw_body: bytes, *, on_event: Any) -> list[Any]:
            del on_event
            message_id = json.loads(raw_body)["messageId"]
            processed.append(message_id)
            if message_id == "first":
                started.set()
                assert release.wait(timeout=5)
            return []

    class FakeConnection:
        is_closed = False
        is_open = True

        def add_callback_threadsafe(self, callback: Any) -> None:
            callback()

    class FakeChannel:
        is_open = True

        def basic_ack(self, *, delivery_tag: int) -> None:
            acked.append(delivery_tag)

    def body(message_id: str) -> bytes:
        return json.dumps(
            {
                "messageId": message_id,
                "taskId": message_id,
                "spaceId": "11111111-1111-4111-8111-111111111111",
                "logicalType": "RESOURCE_UPLOADED",
                "opaquePayloadJson": "{}",
            }
        ).encode()

    dispatcher = _CommandDispatcher(
        bridge=FakeBridge(),  # type: ignore[arg-type]
        connection=FakeConnection(),
        channel=FakeChannel(),
        exchange="test",
        publish_properties_factory=lambda event: event,
        mutation_workers=1,
    )
    first = dispatcher.dispatch(delivery_tag=1, body=body("first"))
    try:
        assert started.wait(timeout=2)
        queued = dispatcher.dispatch(delivery_tag=2, body=body("queued"))
        stopper = threading.Thread(target=dispatcher.shutdown, kwargs={"timeout": 3}, daemon=True)
        stopper.start()
        # Shutdown must settle work it will not run, even while the active worker holds its lane.
        queued.result(timeout=2)
    finally:
        release.set()
    first.result(timeout=2)
    stopper.join(timeout=2)
    assert not stopper.is_alive()
    assert processed == ["first"]
    assert acked == [1]


def test_poll_job_active_extension_and_still_running_requeue_avoids_spurious_dlq(
    tmp_path: Any,
) -> None:
    from knowledge_weaver.api.mq_bridge import _CommandDispatcher

    space_uuid = "66666666-6666-4666-8666-666666666699"
    res_id = "88888888-8888-4888-8888-888888888899"
    kw_source_id = "src-slow-del"

    # 1. Slow delete stays running past initial window, then succeeds during extension window.
    polls = {"count": 0}

    def slow_then_succeed(request: httpx.Request) -> httpx.Response:
        if request.method == "DELETE" and request.url.path == f"/v1/sources/{kw_source_id}":
            return httpx.Response(
                202, json={"job_id": "del-slow-1", "operation": "delete", "state": "running"}
            )
        if request.method == "GET" and request.url.path == "/v1/jobs/del-slow-1":
            polls["count"] += 1
            state = "running" if polls["count"] < 5 else "succeeded"
            return httpx.Response(
                200, json={"job_id": "del-slow-1", "operation": "delete", "state": state}
            )
        raise AssertionError(f"Unexpected request: {request.method} {request.url}")

    api_ext = KwApiClient(
        client=httpx.Client(
            base_url="http://127.0.0.1:8000", transport=httpx.MockTransport(slow_then_succeed)
        )
    )
    bridge_ext = KnowledgeWeaverMqBridge(
        api_ext,
        mutation_poll_timeout_seconds=0.015,
        job_poll_interval_seconds=0.008,
        job_poll_extension_seconds=0.3,
        max_running_extensions=2,
        sync_staging_root=tmp_path,
    )
    bridge_ext.source_map.record(
        kw_source_id,
        corpus_id=space_uuid,
        knowledge_base_id="77777777-7777-4777-8777-777777777799",
        resource_id=res_id,
        version_id="11111111-1111-4111-8111-111111111199",
        display_name="big.pdf",
    )
    delete_env = json.dumps(
        {
            "schemaVersion": "ks-platform-msg-v1",
            "contractStatus": "CONFIRMED_BOTH",
            "messageId": "outbox:slow-del-1",
            "taskId": res_id,
            "spaceId": space_uuid,
            "logicalType": "RESOURCE_DELETED",
            "opaquePayloadJson": json.dumps({"resourceId": res_id}),
        }
    ).encode("utf-8")
    assert bridge_ext.process_command(delete_env) == []
    assert polls["count"] >= 5
    assert bridge_ext.source_map.source_ids_for_resource(
        corpus_id=space_uuid, resource_id=res_id
    ) == []

    # 2. If still running past extended ceiling: requeue on first delivery, DLQ on redelivered.
    def always_running(request: httpx.Request) -> httpx.Response:
        if request.method == "DELETE" and request.url.path == f"/v1/sources/{kw_source_id}":
            return httpx.Response(
                202, json={"job_id": "del-stuck-1", "operation": "delete", "state": "running"}
            )
        if request.method == "GET" and request.url.path == "/v1/jobs/del-stuck-1":
            return httpx.Response(
                200, json={"job_id": "del-stuck-1", "operation": "delete", "state": "running"}
            )
        raise AssertionError(f"Unexpected request: {request.method} {request.url}")

    api_stuck = KwApiClient(
        client=httpx.Client(
            base_url="http://127.0.0.1:8000", transport=httpx.MockTransport(always_running)
        )
    )
    bridge_stuck = KnowledgeWeaverMqBridge(
        api_stuck,
        mutation_poll_timeout_seconds=0.01,
        job_poll_interval_seconds=0.005,
        job_poll_extension_seconds=0.01,
        max_running_extensions=1,
        sync_staging_root=tmp_path / "stuck",
    )
    bridge_stuck.source_map.record(
        kw_source_id,
        corpus_id=space_uuid,
        knowledge_base_id="77777777-7777-4777-8777-777777777799",
        resource_id=res_id,
        version_id="11111111-1111-4111-8111-111111111199",
        display_name="stuck.pdf",
    )
    nacks: list[tuple[int, bool]] = []

    class _FakeConn:
        is_closed = False
        is_open = True

        def add_callback_threadsafe(self, fn: Any) -> None:
            fn()

    class _FakeChan:
        is_open = True

        def basic_publish(self, **_kw: Any) -> None:
            return None

        def basic_ack(self, *, delivery_tag: int) -> None:
            raise AssertionError(f"Unexpected ack for {delivery_tag}")

        def basic_nack(self, *, delivery_tag: int, requeue: bool) -> None:
            nacks.append((delivery_tag, requeue))

    dispatcher = _CommandDispatcher(
        bridge=bridge_stuck,
        connection=_FakeConn(),
        channel=_FakeChan(),
        exchange="ex",
        publish_properties_factory=lambda evt: evt,
    )
    try:
        dispatcher.dispatch(delivery_tag=10, body=delete_env, redelivered=False).result(timeout=5.0)
        dispatcher.dispatch(delivery_tag=11, body=delete_env, redelivered=True).result(timeout=5.0)
        assert nacks == [(10, True), (11, False)]
    finally:
        dispatcher.shutdown(timeout=5.0)


def test_command_dispatcher_dual_channel_isolated_task_ack_under_8_mutations() -> None:
    import threading

    from knowledge_weaver.api.mq_bridge import _CommandDispatcher

    first_mut_started = threading.Event()
    release_mutations = threading.Event()
    task_acks: list[int] = []
    mutation_acks: list[int] = []
    processed_tasks: list[str] = []

    class _DualBridge:
        def process_command(self, raw_body: bytes, *, on_event: Any) -> list[Any]:
            del on_event
            env = json.loads(raw_body)
            if env["logicalType"] == "TASK_DISPATCHED":
                processed_tasks.append(env["messageId"])
                return []
            if env["messageId"] == "mut-1":
                first_mut_started.set()
                assert release_mutations.wait(timeout=5.0)
            return []

    class _FakeConn:
        is_closed = False
        is_open = True

        def add_callback_threadsafe(self, fn: Any) -> None:
            fn()

    class _RecChannel:
        is_open = True

        def __init__(self, bucket: list[int]) -> None:
            self._bucket = bucket

        def basic_ack(self, *, delivery_tag: int) -> None:
            self._bucket.append(delivery_tag)

    task_channel = _RecChannel(task_acks)
    mutation_channel = _RecChannel(mutation_acks)

    def _msg(msg_id: str, logical_type: str) -> bytes:
        return json.dumps(
            {
                "messageId": msg_id,
                "taskId": msg_id,
                "spaceId": "11111111-1111-4111-8111-111111111111",
                "logicalType": logical_type,
                "opaquePayloadJson": "{}",
            }
        ).encode()

    dispatcher = _CommandDispatcher(
        bridge=_DualBridge(),  # type: ignore[arg-type]
        connection=_FakeConn(),
        channel=task_channel,
        exchange="ex",
        publish_properties_factory=lambda evt: evt,
        task_workers=2,
        mutation_workers=2,
    )
    try:
        mut_futures = [
            dispatcher.dispatch(
                delivery_tag=100 + idx,
                body=_msg(f"mut-{idx}", "RESOURCE_UPLOADED"),
                channel=mutation_channel,
            )
            for idx in range(1, 9)
        ]
        assert first_mut_started.wait(timeout=2.0)

        # While all 8 mutation slots are occupied, task_channel executes and ACKs immediately.
        task_fut = dispatcher.dispatch(
            delivery_tag=1,
            body=_msg("task-urgent", "TASK_DISPATCHED"),
            channel=task_channel,
        )
        task_fut.result(timeout=2.0)
        assert processed_tasks == ["task-urgent"]
        assert task_acks == [1]
        assert mutation_acks == []

        release_mutations.set()
        for fut in mut_futures:
            fut.result(timeout=5.0)
        assert sorted(mutation_acks) == list(range(101, 109))
    finally:
        release_mutations.set()
        dispatcher.shutdown(timeout=5.0)


def test_mq_bridge_reuses_same_kw_source_across_file_versions(
    tmp_path: Any,
    monkeypatch: Any,
) -> None:
    import hashlib

    space_uuid = "ee3b0d60-e5f7-49c8-95f9-228a98437753"
    kb_uuid = "11111111-1111-4111-8111-111111111111"
    v1_bytes = b"# Policy v1\nRate: 5%\n"
    v2_bytes = b"# Policy v2\nRate: 10%\n"
    registered_by_path: dict[str, str] = {}
    ingested_sources: list[str] = []

    def kw_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/sources" and request.method == "POST":
            body = json.loads(request.content.decode())
            src_id = registered_by_path.setdefault(
                body["path"], f"src-stable-{len(registered_by_path) + 1}"
            )
            return httpx.Response(
                201,
                json={
                    "id": src_id,
                    "corpus_id": space_uuid,
                    "kind": body["kind"],
                    "display_name": body["display_name"],
                    "indexed": False,
                },
            )
        if request.url.path == "/v1/ingestions" and request.method == "POST":
            body = json.loads(request.content.decode())
            ingested_sources.append(body["source_id"])
            job_id = f"job-{len(ingested_sources)}"
            return httpx.Response(
                202, json={"job_id": job_id, "operation": "ingestion", "state": "running"}
            )
        if request.url.path.startswith("/v1/jobs/") and request.method == "GET":
            job_id = request.url.path.rsplit("/", 1)[-1]
            return httpx.Response(
                200, json={"job_id": job_id, "operation": "ingestion", "state": "succeeded"}
            )
        raise AssertionError(f"Unexpected KW request: {request.method} {request.url}")

    payloads_by_ver = {"ver-1": v1_bytes, "ver-2": v2_bytes}

    def serve_content(_transport: Any, request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        for ver_key, data in payloads_by_ver.items():
            if f"/versions/{ver_key}/" in url:
                return httpx.Response(200, content=data, request=request)
        return httpx.Response(404, request=request)

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", serve_content)
    api = KwApiClient(
        client=httpx.Client(
            base_url="http://127.0.0.1:8000", transport=httpx.MockTransport(kw_handler)
        )
    )
    bridge = KnowledgeWeaverMqBridge(
        api,
        ks_internal_api_url="http://127.0.0.1:8080",
        ks_internal_sync_token="test-sync-secret",
        sync_staging_root=tmp_path,
    )

    def _upload_env(msg_id: str, ver_id: str, file_name: str, data: bytes) -> str:
        return json.dumps(
            {
                "schemaVersion": "ks-platform-msg-v1",
                "contractStatus": "CONFIRMED_BOTH",
                "messageId": msg_id,
                "taskId": "res-multi",
                "spaceId": space_uuid,
                "logicalType": "RESOURCE_UPLOADED",
                "traceId": f"trace-{ver_id}",
                "payloadRef": (
                    f"/api/v1/internal/spaces/{space_uuid}/resources/res-multi"
                    f"/versions/{ver_id}/content"
                ),
                "opaquePayloadJson": json.dumps(
                    {
                        "resourceId": "res-multi",
                        "versionId": ver_id,
                        "knowledgeBaseId": kb_uuid,
                        "displayName": "Policy Doc",
                        "fileName": file_name,
                        "checksumSha256": hashlib.sha256(data).hexdigest(),
                    }
                ),
            }
        )

    evts1 = bridge.process_command(_upload_env("msg-v1", "ver-1", "policy-v1.md", v1_bytes))
    evts2 = bridge.process_command(_upload_env("msg-v2", "ver-2", "policy-v2.md", v2_bytes))
    assert evts1[0][1]["kwSourceId"] == "src-stable-1"
    assert evts2[0][1]["kwSourceId"] == "src-stable-1"
    assert len(registered_by_path) == 1
    assert ingested_sources == ["src-stable-1", "src-stable-1"]
    assert bridge.source_map.source_ids_for_resource(
        corpus_id=space_uuid, resource_id="res-multi"
    ) == ["src-stable-1"]
    stage_dir = tmp_path / space_uuid / "res-multi" / "markdown"
    assert [f.name for f in stage_dir.iterdir()] == ["policy-v2.md"]
    assert (stage_dir / "policy-v2.md").read_bytes() == v2_bytes


def test_mq_bridge_maps_historical_and_current_citations_to_exact_ks_version_ids(
    tmp_path: Any,
    monkeypatch: Any,
) -> None:
    import hashlib

    space_uuid = "ee3b0d60-e5f7-49c8-95f9-228a98437753"
    kb_uuid = "11111111-1111-4111-8111-111111111111"
    res_uuid = "22222222-2222-4222-8222-222222222222"
    ver1_uuid = "33333333-3333-4333-8333-333333333301"
    ver2_uuid = "33333333-3333-4333-8333-333333333302"
    v1_bytes = b"# Policy v1\nRate: 5%\n"
    v2_bytes = b"# Policy v2\nRate: 10%\n"
    job_revs = {"job-1": "rev-v1", "job-2": "rev-v2"}
    job_counter = 0

    def kw_handler(request: httpx.Request) -> httpx.Response:
        nonlocal job_counter
        if request.url.path == "/v1/sources" and request.method == "POST":
            body = json.loads(request.content.decode())
            return httpx.Response(
                201,
                json={
                    "id": "src-ver-hist",
                    "corpus_id": space_uuid,
                    "kind": body["kind"],
                    "display_name": body["display_name"],
                    "indexed": False,
                },
            )
        if request.url.path == "/v1/ingestions" and request.method == "POST":
            job_counter += 1
            return httpx.Response(
                202,
                json={"job_id": f"job-{job_counter}", "operation": "ingestion", "state": "running"},
            )
        if request.url.path.startswith("/v1/jobs/") and request.method == "GET":
            jid = request.url.path.rsplit("/", 1)[-1]
            return httpx.Response(
                200,
                json={
                    "job_id": jid,
                    "operation": "ingestion",
                    "state": "succeeded",
                    "result": {"revision_id": job_revs[jid]},
                },
            )
        if request.url.path == "/v1/investigations" and request.method == "POST":
            return httpx.Response(202, json={"run_id": "run-hist-ver", "state": "running"})
        if request.url.path == "/v1/investigations/run-hist-ver" and request.method == "GET":
            return httpx.Response(
                200,
                json={
                    "run_id": "run-hist-ver",
                    "state": "succeeded",
                    "status": "answered",
                    "answer": {
                        "status": "answered",
                        "context": {"generation_id": "gen-v2"},
                        "claims": [
                            {
                                "text": "Rate changed from 5% in v1 to 10% in v2.",
                                "evidence_ids": ["ev-v1", "ev-v2", "ev-unmapped-hist"],
                                "relation_ids": [],
                            }
                        ],
                        "unanswered": [],
                    },
                    "trace": [],
                },
            )
        if request.url.path == "/v1/evidence/ev-v1" and request.method == "GET":
            return httpx.Response(
                200,
                json={
                    "evidence_id": "ev-v1",
                    "generation_id": "gen-v1",
                    "source_id": "src-ver-hist",
                    "source_name": "Policy Doc",
                    "relative_path": "policy.md",
                    "locator": {"path": "policy.md", "line_start": 2, "line_end": 2},
                    "quote": "Rate: 5%",
                    "is_historical": True,
                    "revision_id": "rev-v1",
                },
            )
        if request.url.path == "/v1/evidence/ev-v2" and request.method == "GET":
            return httpx.Response(
                200,
                json={
                    "evidence_id": "ev-v2",
                    "generation_id": "gen-v2",
                    "source_id": "src-ver-hist",
                    "source_name": "Policy Doc",
                    "relative_path": "policy.md",
                    "locator": {"path": "policy.md", "line_start": 2, "line_end": 2},
                    "quote": "Rate: 10%",
                    "is_historical": False,
                    "revision_id": "rev-v2",
                },
            )
        if request.url.path == "/v1/evidence/ev-unmapped-hist" and request.method == "GET":
            return httpx.Response(
                200,
                json={
                    "evidence_id": "ev-unmapped-hist",
                    "generation_id": "gen-v0",
                    "source_id": "src-ver-hist",
                    "source_name": "Policy Doc",
                    "relative_path": "policy.md",
                    "locator": {"path": "policy.md", "line_start": 1, "line_end": 1},
                    "quote": "Legacy draft",
                    "is_historical": True,
                    "revision_id": "rev-v0-unmapped",
                },
            )
        raise AssertionError(f"Unexpected KW request: {request.method} {request.url}")

    payloads = {ver1_uuid: v1_bytes, ver2_uuid: v2_bytes}

    def serve_content(_transport: Any, request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        for vid, data in payloads.items():
            if f"/versions/{vid}/" in url:
                return httpx.Response(200, content=data, request=request)
        return httpx.Response(404, request=request)

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", serve_content)
    api = KwApiClient(
        client=httpx.Client(
            base_url="http://127.0.0.1:8000", transport=httpx.MockTransport(kw_handler)
        )
    )
    bridge = KnowledgeWeaverMqBridge(
        api,
        ks_internal_api_url="http://127.0.0.1:8080",
        ks_internal_sync_token="test-sync-secret",
        sync_staging_root=tmp_path,
    )

    def _upload(msg_id: str, ver_id: str, data: bytes) -> dict[str, Any]:
        evts = bridge.process_command(
            json.dumps(
                {
                    "messageId": msg_id,
                    "taskId": res_uuid,
                    "spaceId": space_uuid,
                    "logicalType": "RESOURCE_UPLOADED",
                    "traceId": f"trc-{msg_id}",
                    "payloadRef": (
                        f"/api/v1/internal/spaces/{space_uuid}/resources/{res_uuid}"
                        f"/versions/{ver_id}/content"
                    ),
                    "opaquePayloadJson": json.dumps(
                        {
                            "resourceId": res_uuid,
                            "versionId": ver_id,
                            "knowledgeBaseId": kb_uuid,
                            "displayName": "Policy Doc",
                            "fileName": "policy.md",
                            "checksumSha256": hashlib.sha256(data).hexdigest(),
                        }
                    ),
                }
            )
        )
        return evts[-1][1]

    evt_v1 = _upload("msg-h1", ver1_uuid, v1_bytes)
    evt_v2 = _upload("msg-h2", ver2_uuid, v2_bytes)
    assert evt_v1["revisionId"] == "rev-v1"
    assert evt_v2["revisionId"] == "rev-v2"

    stored = bridge.source_map.lookup("src-ver-hist")
    assert stored is not None
    assert stored["version_id"] == ver2_uuid
    assert stored["revision_version_map"] == {"rev-v1": ver1_uuid, "rev-v2": ver2_uuid}

    task_evts = bridge.process_command(
        json.dumps(
            {
                "messageId": "msg-q-hist",
                "taskId": "44444444-4444-4444-8444-444444444444",
                "spaceId": space_uuid,
                "logicalType": "PLATFORM_TASK_SUBMITTED",
                "traceId": "trc-q-hist",
                "opaquePayloadJson": json.dumps(
                    {
                        "question": "Compare v1 and v2 rates",
                        "knowledgeBaseIds": [kb_uuid],
                    }
                ),
            }
        )
    )
    refs = task_evts[1][1]["resultDraft"]["references"]
    assert len(refs) == 3
    by_rev = {r["sourceRevisionId"]: r for r in refs}
    assert by_rev["rev-v1"]["isHistorical"] is True
    assert by_rev["rev-v1"]["resourceVersionId"] == ver1_uuid
    assert by_rev["rev-v2"]["isHistorical"] is False
    assert by_rev["rev-v2"]["resourceVersionId"] == ver2_uuid
    assert by_rev["rev-v0-unmapped"]["isHistorical"] is True
    assert by_rev["rev-v0-unmapped"]["resourceVersionId"] is None


def test_mq_bridge_excludes_archived_resources_from_source_map_and_restores_cleanly(
    tmp_path: Any,
) -> None:
    """Unified archive semantics: activeResourceIds filters out archived sources without deleting them."""
    space_uuid = "11111111-1111-4111-8111-111111111191"
    kb_uuid = "22222222-2222-4222-8222-222222222291"
    res_active_uuid = "33333333-3333-4333-8333-333333333391"
    res_archived_uuid = "33333333-3333-4333-8333-333333333392"
    submitted_scopes: list[list[str] | None] = []

    class _RecordingApi:
        def submit_investigation(self, **kwargs: Any) -> dict[str, Any]:
            submitted_scopes.append(kwargs.get("source_ids"))
            return {"run_id": f"run-{len(submitted_scopes)}"}

        def get_investigation(self, run_id: str) -> dict[str, Any]:
            return {
                "run_id": run_id,
                "state": "succeeded",
                "answer": {
                    "status": "answered",
                    "summary": "Found active evidence.",
                    "claims": [],
                    "citations": [],
                    "unanswered_items": [],
                },
                "tool_traces": [],
            }

    bridge = KnowledgeWeaverMqBridge(_RecordingApi(), sync_staging_root=tmp_path)  # type: ignore[arg-type]
    bridge.source_map.record(
        "kw-src-active",
        corpus_id=space_uuid,
        knowledge_base_id=kb_uuid,
        resource_id=res_active_uuid,
        version_id="55555555-5555-4555-8555-555555555591",
        display_name="active.md",
    )
    bridge.source_map.record(
        "kw-src-archived",
        corpus_id=space_uuid,
        knowledge_base_id=kb_uuid,
        resource_id=res_archived_uuid,
        version_id="55555555-5555-4555-8555-555555555592",
        display_name="archived.md",
    )

    def _run_query(
        msg_id: str,
        *,
        active_resource_ids: list[str],
        kw_source_ids: list[str],
    ) -> list[tuple[str, dict[str, Any]]]:
        return bridge.process_command(
            json.dumps(
                {
                    "messageId": msg_id,
                    "taskId": "44444444-4444-4444-8444-444444444491",
                    "spaceId": space_uuid,
                    "logicalType": "PLATFORM_TASK_SUBMITTED",
                    "traceId": f"trc-{msg_id}",
                    "opaquePayloadJson": json.dumps(
                        {
                            "question": "What is the policy?",
                            "knowledgeBaseIdsJson": json.dumps([kb_uuid]),
                            "activeResourceIds": active_resource_ids,
                            "kwSourceIds": kw_source_ids,
                        }
                    ),
                }
            )
        )

    # 1. Before archive: both resources are active and searched.
    _run_query(
        "msg-before-archive",
        active_resource_ids=[res_active_uuid, res_archived_uuid],
        kw_source_ids=["kw-src-active", "kw-src-archived"],
    )
    assert submitted_scopes[-1] == ["kw-src-active", "kw-src-archived"]

    # 2. One archived: source_map still has kw-src-archived, but KW MUST NOT merge it back.
    _run_query(
        "msg-one-archived",
        active_resource_ids=[res_active_uuid],
        kw_source_ids=["kw-src-active"],
    )
    assert submitted_scopes[-1] == ["kw-src-active"]

    # Stale additional IDs cannot reintroduce an archived resource.
    _run_query(
        "msg-stale-extra",
        active_resource_ids=[res_active_uuid],
        kw_source_ids=["kw-src-active", "kw-src-archived", "unmapped"],
    )
    assert submitted_scopes[-1] == ["kw-src-active"]

    # 3. All archived in selected KB: empty allowlist short-circuits to INSUFFICIENT without calling KW API.
    evts_all_archived = _run_query(
        "msg-all-archived",
        active_resource_ids=[],
        kw_source_ids=[],
    )
    assert len(submitted_scopes) == 3
    assert evts_all_archived[1][1]["resultDraft"]["statusDetail"] == "INSUFFICIENT"
    assert evts_all_archived[1][1]["resultDraft"]["references"] == []

    # 4. Restored: kw-src-archived is immediately searchable again without re-uploading.
    _run_query(
        "msg-restored",
        active_resource_ids=[res_archived_uuid],
        kw_source_ids=["kw-src-archived"],
    )
    assert submitted_scopes[-1] == ["kw-src-archived"]
    # Confirm source_map preserved the archived resource metadata throughout.
    assert bridge.source_map.lookup("kw-src-archived") is not None


def test_mq_bridge_refuses_source_map_fallback_when_require_active_scope_missing(
    tmp_path: Any,
) -> None:
    """Task 2 defense-in-depth: if requireActiveResourceScope=true and activeResourceIds is absent, fail retryable without querying KW."""
    space_uuid = "11111111-1111-4111-8111-111111111192"
    kb_uuid = "22222222-2222-4222-8222-222222222292"
    submitted_calls: list[dict[str, Any]] = []

    class _GuardApi:
        def submit_investigation(self, **kwargs: Any) -> dict[str, Any]:
            submitted_calls.append(kwargs)
            return {"run_id": "run-guard"}

        def get_investigation(self, run_id: str) -> dict[str, Any]:
            return {
                "run_id": run_id,
                "state": "succeeded",
                "answer": {
                    "status": "answered",
                    "summary": "ok",
                    "claims": [],
                    "citations": [],
                    "unanswered_items": [],
                },
                "tool_traces": [],
            }

    bridge = KnowledgeWeaverMqBridge(_GuardApi(), sync_staging_root=tmp_path)  # type: ignore[arg-type]
    bridge.source_map.record(
        "kw-src-cached",
        corpus_id=space_uuid,
        knowledge_base_id=kb_uuid,
        resource_id="33333333-3333-4333-8333-333333333399",
        version_id="55555555-5555-4555-8555-555555555599",
        display_name="cached.md",
    )

    events = bridge.process_command(
        json.dumps(
            {
                "messageId": "msg-missing-scope",
                "taskId": "44444444-4444-4444-8444-444444444492",
                "spaceId": space_uuid,
                "logicalType": "PLATFORM_TASK_SUBMITTED",
                "traceId": "trc-missing-scope",
                "opaquePayloadJson": json.dumps(
                    {
                        "question": "Check policy",
                        "knowledgeBaseIdsJson": json.dumps([kb_uuid]),
                        "requireActiveResourceScope": True,
                    }
                ),
            }
        )
    )
    assert submitted_calls == []
    assert len(events) == 1
    assert events[0][0] == "kw.event.task.failed"
    assert events[0][1]["errorCode"] == "SCOPE_UNAVAILABLE"
    assert events[0][1]["retryable"] is True

    # Neither form of source hint overrides the required active resource boundary.
    for hints in ({"sourceIds": ["kw-src-cached"]}, {"kwSourceIds": ["kw-src-cached"]}):
        payload = {
            "question": "Check policy",
            "knowledgeBaseIds": [kb_uuid],
            "requireActiveResourceScope": True,
            **hints,
        }
        command = {
            "messageId": "msg-source-hints",
            "taskId": "44444444-4444-4444-8444-444444444492",
            "spaceId": space_uuid,
            "logicalType": "PLATFORM_TASK_SUBMITTED",
            "traceId": "trc-source-hints",
            "opaquePayloadJson": json.dumps(payload),
        }
        missing = bridge.process_command(json.dumps(command))
        assert submitted_calls == []
        assert missing[-1][1]["errorCode"] == "SCOPE_UNAVAILABLE"
        command["opaquePayloadJson"] = json.dumps({**payload, "activeResourceIds": []})
        empty = bridge.process_command(json.dumps(command))
        assert submitted_calls == []
        assert empty[-1][0] == "kw.event.task.completed"

    # HTTP ingestion can supply a valid source without a local mapping.
    resource_id = "33333333-3333-4333-8333-333333333399"
    command["opaquePayloadJson"] = json.dumps({
        "question": "Check policy",
        "knowledgeBaseIds": [kb_uuid],
        "requireActiveResourceScope": True,
        "activeResourceIds": [resource_id],
        "sourceIds": ["http", "wrong-kb", "unknown"],
        "sourceMetadataByKwId": {
            "http": {"knowledgeBaseId": kb_uuid, "resourceId": resource_id},
            "wrong-kb": {"knowledgeBaseId": space_uuid, "resourceId": resource_id},
        },
    })
    bridge.process_command(json.dumps(command))
    assert submitted_calls.pop()["source_ids"] == ["http"]

    # Forwarding scopeChanged=true passes scope_changed=True to KW API
    events_ok = bridge.process_command(
        json.dumps(
            {
                "messageId": "msg-scope-changed",
                "taskId": "44444444-4444-4444-8444-444444444493",
                "spaceId": space_uuid,
                "logicalType": "PLATFORM_TASK_SUBMITTED",
                "traceId": "trc-scope-changed",
                "opaquePayloadJson": json.dumps(
                    {
                        "question": "Follow up in KB B",
                        "knowledgeBaseIdsJson": json.dumps([kb_uuid]),
                        "requireActiveResourceScope": True,
                        "activeResourceIds": ["33333333-3333-4333-8333-333333333399"],
                        "kwSourceIds": ["kw-src-cached"],
                        "scopeChanged": True,
                    }
                ),
            }
        )
    )
    assert len(submitted_calls) == 1
    assert submitted_calls[0].get("scope_changed") is True
    assert events_ok[1][0] == "kw.event.task.completed"


def test_mq_bridge_emits_resource_sync_failed_on_web_page_sync_interruption_keeping_previous_mapping(
    tmp_path: Any,
    monkeypatch: Any,
) -> None:
    """Task 3: WEB_PAGE sync interruptions emit RESOURCE_SYNC_FAILED and keep v1 source_map intact."""
    import hashlib

    from knowledge_weaver.api.mq_bridge import _CommandDispatcher

    space_uuid = "11111111-1111-4111-8111-111111111195"
    kb_uuid = "22222222-2222-4222-8222-222222222295"
    res_uuid = "33333333-3333-4333-8333-333333333395"
    v1_bytes = b"<html><body><h1>V1</h1><p>Original</p></body></html>"
    v2_bytes = b"<html><body><h1>V2</h1><p>Updated</p></body></html>"

    mode = {"fetch": "ok", "kw": "ok"}

    def serve_content(_transport: Any, request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if mode["fetch"] == "503":
            return httpx.Response(503, request=request)
        data = v1_bytes if "/ver-1/" in url else v2_bytes
        return httpx.Response(200, content=data, request=request)

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", serve_content)

    def kw_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/sources" and request.method == "POST":
            return httpx.Response(
                201,
                json={
                    "id": "src-web-stable",
                    "corpus_id": space_uuid,
                    "kind": "html",
                    "display_name": "Web Doc",
                    "indexed": False,
                },
            )
        if request.url.path == "/v1/ingestions" and request.method == "POST":
            if mode["kw"] == "api_500":
                return httpx.Response(
                    500, json={"code": "INTERNAL_ERROR", "message": "KW ingestion worker unavailable"}
                )
            return httpx.Response(
                202, json={"job_id": "job-web", "operation": "ingestion", "state": "running"}
            )
        if request.url.path == "/v1/jobs/job-web" and request.method == "GET":
            state = "running" if mode["kw"] == "stuck" else "succeeded"
            return httpx.Response(
                200,
                json={
                    "job_id": "job-web",
                    "operation": "ingestion",
                    "state": state,
                    "result": {"revision_id": "rev-v1" if mode["kw"] == "ok_v1" else "rev-v2"},
                },
            )
        raise AssertionError(f"Unexpected KW request: {request.method} {request.url}")

    api = KwApiClient(
        client=httpx.Client(
            base_url="http://127.0.0.1:8000", transport=httpx.MockTransport(kw_handler)
        )
    )
    bridge = KnowledgeWeaverMqBridge(
        api,
        ks_internal_api_url="http://127.0.0.1:8080",
        ks_internal_sync_token="tok",
        sync_staging_root=tmp_path,
        mutation_poll_timeout_seconds=0.01,
        job_poll_interval_seconds=0.005,
        job_poll_extension_seconds=0.01,
        max_running_extensions=1,
    )

    def _web_cmd(msg_id: str, ver_id: str, data: bytes) -> bytes:
        return json.dumps(
            {
                "schemaVersion": "ks-platform-msg-v1",
                "contractStatus": "CONFIRMED_BOTH",
                "messageId": msg_id,
                "taskId": res_uuid,
                "spaceId": space_uuid,
                "logicalType": "RESOURCE_UPLOADED",
                "traceId": f"trc-{msg_id}",
                "payloadRef": f"/api/v1/internal/spaces/{space_uuid}/resources/{res_uuid}/versions/{ver_id}/content",
                "opaquePayloadJson": json.dumps(
                    {
                        "resourceId": res_uuid,
                        "versionId": ver_id,
                        "knowledgeBaseId": kb_uuid,
                        "displayName": "Web Doc",
                        "fileName": "web-page.html",
                        "resourceType": "WEB_PAGE",
                        "checksumSha256": hashlib.sha256(data).hexdigest(),
                    }
                ),
            }
        ).encode("utf-8")

    # 1. v1 succeeds -> source_map records ver-1
    mode["kw"] = "ok_v1"
    evts_v1 = bridge.process_command(_web_cmd("msg-w1", "ver-1", v1_bytes))
    assert evts_v1[-1][1]["kind"] == "RESOURCE_SYNCED"
    assert bridge.source_map.lookup("src-web-stable")["version_id"] == "ver-1"  # type: ignore[index]

    # 2. v2 interrupted during KS internal fetch -> emits RESOURCE_SYNC_FAILED, keeps ver-1 mapping
    mode["fetch"] = "503"
    evts_fetch_fail = bridge.process_command(_web_cmd("msg-w2-fetch", "ver-2", v2_bytes))
    assert evts_fetch_fail[0][1]["kind"] == "RESOURCE_SYNC_FAILED"
    assert evts_fetch_fail[0][1]["kwSourceId"] == "src-web-stable"
    assert evts_fetch_fail[0][1]["errorCode"] == "SYNC_FETCH_FAILED"
    assert bridge.source_map.lookup("src-web-stable")["version_id"] == "ver-1"  # type: ignore[index]

    # 3. v2 interrupted by KW API 500 -> emits RESOURCE_SYNC_FAILED, keeps ver-1 mapping
    mode["fetch"] = "ok"
    mode["kw"] = "api_500"
    evts_api_fail = bridge.process_command(_web_cmd("msg-w2-api", "ver-2", v2_bytes))
    assert evts_api_fail[0][1]["kind"] == "RESOURCE_SYNC_FAILED"
    assert evts_api_fail[0][1]["kwSourceId"] == "src-web-stable"
    assert evts_api_fail[0][1]["retryable"] is True
    assert bridge.source_map.lookup("src-web-stable")["version_id"] == "ver-1"  # type: ignore[index]

    # 4. v2 job stuck past poll budget on redelivery -> emits RESOURCE_SYNC_FAILED before nack->DLQ
    mode["kw"] = "stuck"
    published: list[tuple[str, dict[str, Any]]] = []
    nacks: list[tuple[int, bool]] = []

    class _FakeConn:
        is_closed = False
        is_open = True

        def add_callback_threadsafe(self, fn: Any) -> None:
            fn()

    class _FakeChan:
        is_open = True

        def basic_publish(self, *, routing_key: str, body: bytes, **_kw: Any) -> None:
            published.append((routing_key, json.loads(body.decode("utf-8"))))

        def basic_ack(self, *, delivery_tag: int) -> None:
            raise AssertionError(f"Unexpected ack {delivery_tag}")

        def basic_nack(self, *, delivery_tag: int, requeue: bool) -> None:
            nacks.append((delivery_tag, requeue))

    dispatcher = _CommandDispatcher(
        bridge=bridge,
        connection=_FakeConn(),
        channel=_FakeChan(),
        exchange="ex",
        publish_properties_factory=lambda evt: evt,
    )
    try:
        dispatcher.dispatch(
            delivery_tag=99, body=_web_cmd("msg-w2-stuck", "ver-2", v2_bytes), redelivered=True
        ).result(timeout=5.0)
        assert nacks == [(99, False)]
        assert published[-1][1]["kind"] == "RESOURCE_SYNC_FAILED"
        assert published[-1][1]["errorCode"] == "SYNC_INTERRUPTED"
        assert published[-1][1]["kwSourceId"] == "src-web-stable"
        assert bridge.source_map.lookup("src-web-stable")["version_id"] == "ver-1"  # type: ignore[index]
    finally:
        dispatcher.shutdown(timeout=5.0)

    # 5. Retry succeeds -> source_map updates to ver-2
    mode["kw"] = "ok_v2"
    evts_v2 = bridge.process_command(_web_cmd("msg-w2-ok", "ver-2", v2_bytes))
    assert evts_v2[-1][1]["kind"] == "RESOURCE_SYNCED"
    assert bridge.source_map.lookup("src-web-stable")["version_id"] == "ver-2"  # type: ignore[index]


def test_mq_bridge_emits_resource_syncing_only_once_kw_job_enters_running(
    tmp_path: Any,
) -> None:
    """Queued KW jobs do not emit RESOURCE_SYNCING until they transition to running."""
    space_id = "11111111-1111-4111-8111-111111111177"
    res_id = "22222222-2222-4222-8222-222222222277"
    poll_states = iter(["queued", "queued", "running", "succeeded"])
    observed_events: list[tuple[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST" and request.url.path == "/v1/sources/src-gh-1/refresh":
            return httpx.Response(
                202,
                json={
                    "source_id": "src-gh-1",
                    "changed": True,
                    "commit_sha": "abc1234",
                    "job": {"job_id": "job-q-1", "operation": "ingestion", "state": "queued"},
                },
            )
        if request.method == "GET" and request.url.path == "/v1/jobs/job-q-1":
            st = next(poll_states)
            return httpx.Response(200, json={"job_id": "job-q-1", "operation": "ingestion", "state": st})
        if request.method == "GET" and request.url.path == "/v1/sources/src-gh-1/revisions":
            return httpx.Response(200, json={"current_revision_id": "rev-q-1", "revisions": []})
        raise AssertionError(f"Unexpected request {request.method} {request.url}")

    api = KwApiClient(
        base_url="http://kw.test",
        client=httpx.Client(base_url="http://kw.test", transport=httpx.MockTransport(handler)),
    )
    bridge = KnowledgeWeaverMqBridge(
        api,
        job_poll_interval_seconds=0.001,
        source_map_path=tmp_path / "source_map.json",
    )
    cmd = json.dumps(
        {
            "schemaVersion": "ks-platform-msg-v1",
            "contractStatus": "CONFIRMED_BOTH",
            "messageId": "outbox:gh-q-1",
            "taskId": res_id,
            "traceId": "trace-q-1",
            "logicalType": "GIT_REPOSITORY_REFRESH",
            "spaceId": space_id,
            "opaquePayloadJson": json.dumps(
                {
                    "resourceId": res_id,
                    "kwSourceId": "src-gh-1",
                    "repoUrl": "https://github.com/example/repo",
                }
            ),
        }
    )

    events = bridge.process_command(
        cmd,
        on_event=lambda rk, evt: observed_events.append((rk, str(evt["kind"]))),
    )
    assert [kind for _, kind in observed_events] == ["RESOURCE_SYNCING", "RESOURCE_SYNCED"]
    assert [evt["kind"] for _, evt in events] == ["RESOURCE_SYNCING", "RESOURCE_SYNCED"]
    assert events[0][1]["messageId"] == "kw-evt:outbox:gh-q-1:resource_syncing"
    assert events[0][1]["kwSourceId"] == "src-gh-1"
    assert events[1][1]["commitSha"] == "abc1234"


def test_mq_bridge_graceful_shutdown_interrupts_job_poll_without_dlq_error_log(
    tmp_path: Any,
    capsys: Any,
) -> None:
    """Graceful shutdown wakes active _poll_job loops cleanly without false nack -> DLQ logs."""
    import threading
    import time

    from knowledge_weaver.api.mq_bridge import _CommandDispatcher

    space_id = "11111111-1111-4111-8111-111111111188"
    res_id = "22222222-2222-4222-8222-222222222288"
    poll_started = threading.Event()

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST" and request.url.path == "/v1/sources/src-shut-1/refresh":
            return httpx.Response(
                202,
                json={
                    "source_id": "src-shut-1",
                    "changed": True,
                    "commit_sha": "def5678",
                    "job": {"job_id": "job-shut-1", "operation": "ingestion", "state": "running"},
                },
            )
        if request.method == "GET" and request.url.path == "/v1/jobs/job-shut-1":
            poll_started.set()
            return httpx.Response(
                200,
                json={"job_id": "job-shut-1", "operation": "ingestion", "state": "running"},
            )
        raise AssertionError(f"Unexpected request {request.method} {request.url}")

    api = KwApiClient(
        base_url="http://kw.test",
        client=httpx.Client(base_url="http://kw.test", transport=httpx.MockTransport(handler)),
    )
    bridge = KnowledgeWeaverMqBridge(
        api,
        job_poll_interval_seconds=1.5,
        mutation_poll_timeout_seconds=60.0,
        source_map_path=tmp_path / "source_map.json",
    )

    acks: list[int] = []
    nacks: list[tuple[int, bool]] = []
    published: list[tuple[str, dict[str, Any]]] = []

    class _FakeChannel:
        is_open = True

        def basic_publish(
            self, *, exchange: str, routing_key: str, body: bytes, properties: Any, mandatory: bool
        ) -> None:
            del exchange, properties, mandatory
            published.append((routing_key, json.loads(body.decode("utf-8"))))

        def basic_ack(self, *, delivery_tag: int) -> None:
            acks.append(delivery_tag)

        def basic_nack(self, *, delivery_tag: int, requeue: bool = False) -> None:
            nacks.append((delivery_tag, requeue))

    class _FakeConnection:
        is_open = True
        is_closed = False

        def add_callback_threadsafe(self, cb: Any) -> None:
            cb()

        def process_data_events(self, *, time_limit: float = 0.0) -> None:
            time.sleep(min(0.02, time_limit))

    conn = _FakeConnection()
    ch = _FakeChannel()
    dispatcher = _CommandDispatcher(
        bridge=bridge,
        connection=conn,
        channel=ch,
        exchange="knowsphere.agent.exchange",
        publish_properties_factory=lambda evt: evt,
        task_workers=1,
        mutation_workers=1,
    )
    cmd = json.dumps(
        {
            "schemaVersion": "ks-platform-msg-v1",
            "contractStatus": "CONFIRMED_BOTH",
            "messageId": "outbox:gh-shut-1",
            "taskId": res_id,
            "traceId": "trace-shut-1",
            "logicalType": "GIT_REPOSITORY_REFRESH",
            "spaceId": space_id,
            "opaquePayloadJson": json.dumps(
                {
                    "resourceId": res_id,
                    "kwSourceId": "src-shut-1",
                    "repoUrl": "https://github.com/example/repo",
                }
            ),
        }
    ).encode("utf-8")

    fut = dispatcher.dispatch(delivery_tag=42, body=cmd)
    assert poll_started.wait(timeout=3.0), "job poll did not start"

    started_shutdown = time.monotonic()
    dispatcher.shutdown(timeout=2.0)
    elapsed = time.monotonic() - started_shutdown
    api.close()
    fut.result(timeout=2.0)

    captured = capsys.readouterr()
    assert elapsed < 1.0, f"shutdown should wake sleeping poll promptly, took {elapsed:.2f}s"
    assert acks == []
    assert nacks == []
    assert "graceful shutdown" in captured.err
    assert "nack -> DLQ" not in captured.err
    assert "client has been closed" not in captured.err


def test_stage_zip_upload_enforces_actual_streamed_bytes_against_forged_header(
    tmp_path: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """_stage_zip_upload enforces both forged compress_size bounds and actual streamed byte limits."""
    import io
    import struct
    import zipfile

    from knowledge_weaver.api.mq_bridge import _stage_zip_upload

    stage_dir = tmp_path / "zip_stage"
    stage_dir.mkdir(parents=True, exist_ok=True)
    sentinel = stage_dir / "keep.md"
    sentinel.write_text("# Original", encoding="utf-8")

    # Case 1: Real ZIP with a forged central-directory compress_size larger than the archive
    # payload itself cannot bypass the compression-ratio limit.
    forged_ratio_buf = io.BytesIO()
    with zipfile.ZipFile(forged_ratio_buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("notes.md", ("A" * 131_072).encode("utf-8"))
    forged_ratio_raw = bytearray(forged_ratio_buf.getvalue())
    cd_offset = forged_ratio_raw.index(b"PK\x01\x02")
    forged_ratio_raw[cd_offset + 20 : cd_offset + 24] = struct.pack("<I", 20_000)

    with pytest.raises(ValueError, match="exceeds the extraction limits"):
        _stage_zip_upload(
            bytes(forged_ratio_raw),
            stage_dir,
            max_uncompressed_bytes=1024 * 1024,
            max_compression_ratio=100,
        )
    assert sentinel.read_text(encoding="utf-8") == "# Original"
    assert not (stage_dir / "notes.md").exists()

    # Case 2: Even if header pre-checks pass (small declared file_size), streaming decompression
    # enforces actual byte totals and per-member ratio limits before writing or swapping stage_dir.
    tiny_buf = io.BytesIO()
    with zipfile.ZipFile(tiny_buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("notes.md", b"tiny")
    tiny_bytes = tiny_buf.getvalue()

    def _forged_stream(
        _self: zipfile.ZipFile,
        _name: Any,
        _mode: str = "r",
        _pwd: bytes | None = None,
        *,
        force_zip64: bool = False,
    ) -> io.BytesIO:
        _ = force_zip64
        return io.BytesIO(b"A" * 4096)

    with monkeypatch.context() as patcher:
        patcher.setattr(zipfile.ZipFile, "open", _forged_stream)
        with pytest.raises(ValueError, match="exceeds the extraction limits"):
            _stage_zip_upload(
                tiny_bytes,
                stage_dir,
                max_uncompressed_bytes=1024,
                max_compression_ratio=10_000,
            )
        with pytest.raises(ValueError, match="exceeds the extraction limits"):
            _stage_zip_upload(
                tiny_bytes,
                stage_dir,
                max_uncompressed_bytes=1024 * 1024,
                max_compression_ratio=10,
            )

    # Atomic staging guarantees original directory stays untouched on error.
    assert sentinel.read_text(encoding="utf-8") == "# Original"
    assert not (stage_dir / "notes.md").exists()

    # Valid archive within streamed limits replaces stage_dir cleanly.
    ok_buf = io.BytesIO()
    with zipfile.ZipFile(ok_buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("docs/readme.md", "# Hello\n\nBody text.\n")
    _stage_zip_upload(ok_buf.getvalue(), stage_dir, max_uncompressed_bytes=1024)
    assert not sentinel.exists()
    assert "Body text." in (stage_dir / "docs" / "readme.md").read_text(encoding="utf-8")


def test_mapping_snapshot_isolated_and_corrupt_store_preserved(tmp_path: Any, monkeypatch: Any) -> None:
    from pathlib import Path

    from knowledge_weaver.api.source_mapping import KsSourceMappingStore

    path = tmp_path / "mapping.json"
    store = KsSourceMappingStore(path)
    corpus = "11111111-1111-4111-8111-111111111111"
    store.record("src", corpus_id=corpus, knowledge_base_id="kb", resource_id="r",
                 version_id="v1", revision_id="rev")
    snapshot = store.lookup_many({"src", "unknown"})
    assert set(snapshot) == {"src"}
    snapshot["src"]["revision_version_map"]["rev"] = "changed"
    assert store.lookup_many({"src"})["src"]["revision_version_map"] == {"rev": "v1"}

    def fail_replace(*_args: Any) -> None:
        raise OSError("write failed")

    with monkeypatch.context() as patch:
        patch.setattr(Path, "replace", fail_replace)
        with pytest.raises(OSError, match="write failed"):
            store.remove_sources(["src"])
    assert KsSourceMappingStore(path).lookup("src") is not None
    path.write_text('{"sources": []}', encoding="utf-8")
    with pytest.raises(RuntimeError, match="Invalid KnowSphere"):
        store.remove_sources(["src"])
    assert path.read_text(encoding="utf-8") == '{"sources": []}'
    path.unlink()
    assert store.lookup("src") is None


def test_resource_fetch_bounds_stream_and_closes_response(monkeypatch: pytest.MonkeyPatch) -> None:
    from knowledge_weaver.api import upload_staging

    closed = []

    class Chunks(httpx.SyncByteStream):
        def __iter__(self) -> Any:
            yield b"x" * 65_536
            yield b"y" * 65_536
            pytest.fail("read past the transfer limit")

        def close(self) -> None:
            closed.append(True)

    monkeypatch.setattr(upload_staging, "MAX_INTERNAL_FETCH_BYTES", 65_536)
    monkeypatch.setattr(
        httpx.HTTPTransport,
        "handle_request",
        lambda _transport, request: httpx.Response(200, stream=Chunks(), request=request),
    )
    with pytest.raises(ValueError, match="maximum transfer size"):
        upload_staging.fetch_resource_content("http://127.0.0.1/content", "test")
    assert closed == [True]


def test_failed_single_file_swap_restores_previous_version(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    from pathlib import Path

    from knowledge_weaver.api.upload_staging import stage_single_file

    live = tmp_path / "markdown"
    live.mkdir()
    (live / "old.md").write_bytes(b"first version")
    replace = Path.replace

    def fail_install(path: Path, target: Path) -> Path:
        if target == live and path.suffix != ".old":
            raise OSError("install failed")
        return replace(path, target)

    monkeypatch.setattr(Path, "replace", fail_install)
    with pytest.raises(OSError, match="install failed"):
        stage_single_file(live, "new.md", b"second version")
    assert (live / "old.md").read_bytes() == b"first version"
    assert not (live / "new.md").exists()


@pytest.mark.parametrize("during_connect", [False, True])
def test_reconnect_gets_a_fresh_shutdown_signal(during_connect: bool) -> None:
    from unittest.mock import MagicMock, patch

    from knowledge_weaver.api import mq_bridge

    pika = pytest.importorskip("pika")
    failure = pika.exceptions.AMQPConnectionError("disconnected")
    first, second = MagicMock(), MagicMock()
    first.channel.return_value.start_consuming.side_effect = failure
    attempts = [failure if during_connect else first, second]
    bridges: list[KnowledgeWeaverMqBridge] = []

    def capture(*, bridge: KnowledgeWeaverMqBridge, **_kwargs: Any) -> MagicMock:
        assert not bridge.is_shutting_down
        if bridges:
            assert bridges[-1].is_shutting_down
        bridges.append(bridge)
        return MagicMock()

    with (
        patch.object(pika, "BlockingConnection", side_effect=attempts),
        patch.object(mq_bridge, "_CommandDispatcher", side_effect=capture),
        patch.object(mq_bridge.time, "sleep"),
    ):
        mq_bridge.run_mq_bridge(mq_bridge.MqBridgeConfig(amqp_url="amqp://localhost"))

    assert len(bridges) == (1 if during_connect else 2)
    assert all(bridge.is_shutting_down for bridge in bridges)
    second.channel.return_value.start_consuming.assert_called_once()


def test_task_scoped_source_metadata_not_overwritten_by_shared_git_source_map(tmp_path: Any) -> None:
    """When two KBs in one space import the same public Git repo (sharing one kw_source_id),
    last-writer-wins local source_map must never overwrite authoritative per-task metadata."""
    from knowledge_weaver.api.mq_bridge import KsSourceMappingStore

    space_id = "73e8ee83-1399-4eab-a66f-b1df7ed430e7"
    kb_selected = "7932a7df-3eff-44a7-bc46-490d695122bc"
    kb_other = "994533ce-2b6a-4575-b560-957fff19576a"
    res_selected = "68b85452-75dd-4b48-80ea-5a3d01612512"
    res_other = "f42e1e65-a9d6-455c-8baf-01a44df8905a"
    shared_kw_src = "29df826d-2ba8-5ce4-8955-be700c7adaa2"
    ev_id = "e73ea4af-d851-503f-a2ad-a7b4bd687828"
    gen_id = "749fa51e-4c94-4b52-8753-757e31fd60f4"

    map_path = tmp_path / "source_map.json"
    source_map = KsSourceMappingStore(map_path)
    # First imported into selected KB, then later imported into another KB (last-writer-wins)
    source_map.record(
        shared_kw_src,
        corpus_id=space_id,
        knowledge_base_id=kb_selected,
        resource_id=res_selected,
        version_id=None,
        display_name="octocat/Hello-World",
        file_name=None,
        origin_type="github",
    )
    source_map.record(
        shared_kw_src,
        corpus_id=space_id,
        knowledge_base_id=kb_other,
        resource_id=res_other,
        version_id=None,
        display_name="Hello-World",
        file_name=None,
        origin_type="github",
    )

    class _FakeApi:
        def submit_investigation(self, **_kwargs: Any) -> dict[str, Any]:
            return {"run_id": "inv-1", "job_id": "inv-1", "investigation_id": "inv-1"}

        def get_investigation(self, _inv_id: str, **_kwargs: Any) -> dict[str, Any]:
            return {
                "state": "succeeded",
                "answer": {
                    "status": "answered",
                    "context": {"generation_id": gen_id, "source_ids": [shared_kw_src]},
                    "claims": [{"text": "Hello World!", "evidence_ids": [ev_id]}],
                    "unanswered": [],
                },
                "trace": [],
            }

        def get_evidence(self, **_kwargs: Any) -> dict[str, Any]:
            return {
                "evidence_id": ev_id,
                "generation_id": gen_id,
                "source_id": shared_kw_src,
                "source_name": "octocat/Hello-World",
                "relative_path": "README",
                "locator": {"path": "README", "line_start": 1, "line_end": 1},
                "quote": "Hello World!",
                "is_historical": False,
            }

    bridge = KnowledgeWeaverMqBridge(
        api_client=_FakeApi(),  # type: ignore[arg-type]
        source_map_path=map_path,
    )
    events = bridge.process_command(
        json.dumps(
            {
                "messageId": "msg-shared-git-1",
                "taskId": "62e86dc3-1519-43fa-9c4a-9c0e5fc3c689",
                "spaceId": space_id,
                "logicalType": "PLATFORM_TASK_SUBMITTED",
                "traceId": "trace-shared-git-1",
                "opaquePayloadJson": json.dumps(
                    {
                        "question": "What does README say?",
                        "operation": "QNA",
                        "knowledgeBaseIds": [kb_selected],
                        "requireActiveResourceScope": True,
                        "activeResourceIds": [res_selected],
                        "kwSourceIds": [shared_kw_src],
                        "sourceMetadataByKwId": {
                            shared_kw_src: {
                                "knowledgeBaseId": kb_selected,
                                "resourceId": res_selected,
                                "displayName": "octocat/Hello-World",
                            }
                        },
                    }
                ),
            }
        )
    )
    completed = [body for key, body in events if key == "kw.event.task.completed"]
    assert len(completed) == 1
    refs = completed[0]["resultDraft"]["references"]
    assert len(refs) == 1
    assert refs[0]["knowledgeBaseId"] == kb_selected
    assert refs[0]["resourceId"] == res_selected
    assert refs[0]["displayLabel"] == "octocat/Hello-World"

