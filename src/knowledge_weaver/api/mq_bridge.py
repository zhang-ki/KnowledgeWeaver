"""RabbitMQ provider bridge implementing the kw-external-v1 contract with KnowSphere."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import sys
import threading
import time
from collections.abc import Callable
from contextlib import suppress
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import NAMESPACE_URL, UUID, uuid4, uuid5

import httpx

from knowledge_weaver.ui.app import ApiError, KwApiClient


class ResourceSyncConfigurationError(RuntimeError):
    """Raised when a RESOURCE_UPLOADED command arrives without required sync configuration."""


class ResourceSyncError(RuntimeError):
    """Raised when fetching, verifying, staging, or ingesting a synced resource fails."""

CONTRACT_VERSION = "kw-external-v1"
DEFAULT_EXCHANGE = "knowsphere.agent.exchange"
DEFAULT_COMMAND_QUEUE = "kw.commands"
DEFAULT_COMMAND_BINDING = "kw.command.#"
DEFAULT_EVENT_QUEUE = "knowsphere.agent.events"
DEFAULT_EVENT_BINDING = "kw.event.#"
DEFAULT_DLX = "knowsphere.agent.dlx"
DEFAULT_DLQ = "knowsphere.agent.dlq"


def corpus_id_for_space(space_id: str) -> str:
    """Map a KnowSphere spaceId 1:1 to a valid lowercase UUID KnowledgeWeaver corpus_id."""
    cleaned = space_id.strip()
    if not cleaned:
        raise ValueError("spaceId must be non-empty")
    try:
        return str(UUID(cleaned))
    except ValueError:
        return str(uuid5(NAMESPACE_URL, f"knowsphere:space:{cleaned}"))


def _utc_now_iso() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


def parse_command_envelope(raw_body: bytes | str) -> dict[str, Any]:
    """Parse and validate a KnowSphere PlatformMessageEnvelope JSON payload."""
    text = raw_body.decode("utf-8") if isinstance(raw_body, bytes) else raw_body
    envelope = json.loads(text)
    if not isinstance(envelope, dict):
        raise TypeError("Command envelope must be a JSON object")
    for required in ("messageId", "taskId", "spaceId"):
        if not envelope.get(required):
            raise ValueError(f"Command envelope missing required field: {required}")
    opaque_raw = envelope.get("opaquePayloadJson")
    opaque: dict[str, Any] = {}
    if isinstance(opaque_raw, str) and opaque_raw.strip():
        parsed = json.loads(opaque_raw)
        if isinstance(parsed, dict):
            opaque = parsed
    elif isinstance(opaque_raw, dict):
        opaque = opaque_raw
    return {
        "message_id": str(envelope["messageId"]),
        "task_id": str(envelope["taskId"]),
        "space_id": str(envelope["spaceId"]),
        "corpus_id": corpus_id_for_space(str(envelope["spaceId"])),
        "trace_id": str(envelope.get("traceId") or envelope["messageId"]),
        "logical_type": str(envelope.get("logicalType") or "TASK_DISPATCHED"),
        "payload_ref": str(envelope.get("payloadRef") or ""),
        "payload": opaque,
    }


def build_running_event(*, task_id: str, trace_id: str, command_message_id: str) -> dict[str, Any]:
    """Build a kw-external-v1 RUNNING InboundAgentMessage."""
    return {
        "messageId": f"kw-evt:{command_message_id}:running",
        "taskId": task_id,
        "kind": "RUNNING",
        "traceId": trace_id,
        "resultDraft": None,
        "errorCode": None,
        "errorMessage": None,
        "retryable": False,
        "occurredAt": _utc_now_iso(),
    }


def build_failed_event(
    *,
    task_id: str,
    trace_id: str,
    command_message_id: str,
    error_code: str,
    error_message: str,
    retryable: bool,
) -> dict[str, Any]:
    """Build a kw-external-v1 FAILED InboundAgentMessage."""
    return {
        "messageId": f"kw-evt:{command_message_id}:failed",
        "taskId": task_id,
        "kind": "FAILED",
        "traceId": trace_id,
        "resultDraft": None,
        "errorCode": error_code,
        "errorMessage": error_message[:500],
        "retryable": retryable,
        "occurredAt": _utc_now_iso(),
    }


def _status_detail(answer_status: str | None) -> str:
    normalized = (answer_status or "").lower()
    if normalized == "answered":
        return "ANSWERED"
    if normalized == "conflicted":
        return "CONFLICTED"
    return "INSUFFICIENT"


def _format_locator_hint(locator: dict[str, Any] | None, relative_path: str | None) -> str | None:
    if not locator and not relative_path:
        return None
    path = relative_path or (locator.get("path") if locator else None) or "source"
    if locator and "line_start" in locator and "line_end" in locator:
        return f"{path}#L{locator['line_start']}-L{locator['line_end']}"
    if locator and "page" in locator:
        return f"{path}#page={locator['page']}"
    return str(path)


def build_completed_event(
    *,
    task_id: str,
    trace_id: str,
    command_message_id: str,
    investigation: dict[str, Any],
    evidences: dict[str, dict[str, Any]],
    source_metadata_by_id: dict[str, dict[str, Any]] | None = None,
    summary_covered_until: str | None = None,
    summary_covered_turns: int | None = None,
) -> dict[str, Any]:
    """Build a kw-external-v1 COMPLETED InboundAgentMessage from FastAPI investigation + evidence."""
    answer = investigation.get("answer") or {}
    claims = answer.get("claims") or []
    summary_parts = [str(c.get("text", "")).strip() for c in claims if c.get("text")]
    summary = "\n".join(summary_parts) if summary_parts else "No grounded claims found for the query."

    references: list[dict[str, Any]] = []
    seen_ev_ids: set[str] = set()
    gen_id = (answer.get("context") or {}).get("generation_id") or ""
    meta_map = source_metadata_by_id or {}
    for claim in claims:
        for ev_id in claim.get("evidence_ids") or []:
            if ev_id in seen_ev_ids:
                continue
            seen_ev_ids.add(ev_id)
            ev = evidences.get(ev_id, {})
            kw_source_id = str(ev.get("source_id") or "").strip()
            meta = meta_map.get(kw_source_id) or {}
            references.append(
                {
                    "id": str(uuid5(NAMESPACE_URL, f"kw:ref:{task_id}:{ev_id}")),
                    "referenceType": "EVIDENCE_SUMMARY",
                    "knowledgeBaseId": meta.get("knowledge_base_id") or None,
                    "resourceId": meta.get("resource_id") or None,
                    "resourceVersionId": meta.get("version_id") or None,
                    "displayLabel": ev.get("source_name") or "KnowledgeWeaver Source",
                    "excerptSummary": (ev.get("quote") or "")[:400] or None,
                    "locatorHint": _format_locator_hint(ev.get("locator"), ev.get("relative_path")),
                    "opaqueRef": f"kw:evidence:{gen_id}:{ev_id}",
                    "authorizationRequired": True,
                }
            )

    return {
        "messageId": f"kw-evt:{command_message_id}:completed",
        "taskId": task_id,
        "kind": "COMPLETED",
        "traceId": trace_id,
        "resultDraft": {
            "id": str(uuid5(NAMESPACE_URL, f"kw:result:{task_id}:{command_message_id}")),
            "resultType": "ANSWER_SUMMARY",
            "title": "KnowledgeWeaver Investigation",
            "summary": summary,
            "statusDetail": _status_detail(answer.get("status")),
            "unansweredItems": list(answer.get("unanswered") or []),
            "references": references,
            "storageRef": None,
            "executionMode": "KNOWLEDGEWEAVER",
            "isMockResult": False,
            "agentContractVersion": CONTRACT_VERSION,
            "createdAt": _utc_now_iso(),
        },
        "errorCode": None,
        "errorMessage": None,
        "retryable": False,
        "occurredAt": _utc_now_iso(),
        **(
            {
                "conversationSummary": str(investigation["conversation_summary"]).strip()[:2000],
                **(
                    {"summaryCoveredUntil": summary_covered_until}
                    if summary_covered_until
                    else {}
                ),
                **(
                    {"summaryCoveredTurns": int(summary_covered_turns)}
                    if isinstance(summary_covered_turns, int) and summary_covered_turns > 0
                    else {}
                ),
            }
            if isinstance(investigation.get("conversation_summary"), str)
            and investigation["conversation_summary"].strip()
            else {}
        ),
    }


_SAFE_FILENAME_RE = re.compile(r"[^A-Za-z0-9._-]+")
_EXTENSION_TO_SOURCE_KIND: dict[str, str] = {
    ".pdf": "pdf",
    ".docx": "docx",
    ".py": "python_repo",
    ".md": "markdown",
    ".markdown": "markdown",
    ".txt": "markdown",
    ".html": "markdown",
}


def source_kind_for_filename(file_name: str) -> str | None:
    suffix = Path(file_name.strip()).suffix.lower()
    return _EXTENSION_TO_SOURCE_KIND.get(suffix)


def sanitize_staged_filename(file_name: str, fallback: str = "document.md") -> str:
    base = Path(file_name.strip()).name if file_name else ""
    cleaned = _SAFE_FILENAME_RE.sub("_", base).strip("._")
    if not cleaned:
        return fallback
    return cleaned[:120]


def staged_upload_filename(file_name: str) -> str:
    # Keep the suffix used by the ingestion manifest even when the stem is empty or long.
    path = Path(file_name.strip())
    suffix = path.suffix
    stem = sanitize_staged_filename(path.stem, "document")
    return stem[:96 - len(suffix)].rstrip("._") + suffix


def _normalize_optional_uuid(value: Any) -> str | None:
    if value is None:
        return None
    cleaned = str(value).strip()
    if not cleaned:
        return None
    try:
        return str(UUID(cleaned))
    except ValueError:
        return cleaned


def extract_knowledge_base_ids(
    payload: dict[str, Any],
    *,
    require_present: bool = True,
) -> list[str] | None:
    """Extract requested KnowSphere knowledgeBaseIds with fail-closed validation.

    Raises ValueError (routed to DLQ) if KB scope is missing (when required),
    malformed, non-list, empty, or contains non-UUID entries.
    """
    kb_keys = ("knowledgeBaseIds", "knowledge_base_ids", "knowledgeBaseIdsJson")
    present_keys = [key for key in kb_keys if key in payload]
    if not present_keys:
        if require_present:
            raise ValueError("Task payload missing required knowledgeBaseIds or sourceIds scope")
        return None

    raw: Any
    if "knowledgeBaseIds" in payload:
        raw = payload["knowledgeBaseIds"]
    elif "knowledge_base_ids" in payload:
        raw = payload["knowledge_base_ids"]
    else:
        raw_json = payload["knowledgeBaseIdsJson"]
        if not isinstance(raw_json, str) or not raw_json.strip():
            raise ValueError("knowledgeBaseIdsJson must be a non-empty JSON array string")
        try:
            raw = json.loads(raw_json)
        except json.JSONDecodeError as exc:
            raise ValueError("knowledgeBaseIdsJson is not valid JSON") from exc

    if not isinstance(raw, list) or not raw:
        raise ValueError("knowledgeBaseIds must be a non-empty array")

    result: list[str] = []
    seen: set[str] = set()
    for item in raw:
        if not isinstance(item, str) or not item.strip():
            raise ValueError("knowledgeBaseIds entries must be valid UUID strings")
        try:
            norm = str(UUID(item.strip()))
        except ValueError as exc:
            raise ValueError(f"knowledgeBaseIds entry is not a valid UUID: {item!r}") from exc
        if norm not in seen:
            seen.add(norm)
            result.append(norm)
    if not result:
        raise ValueError("knowledgeBaseIds must contain at least one valid UUID")
    return result


def extract_conversation_history(
    payload: dict[str, Any],
    *,
    keys: tuple[str, ...] = ("conversationHistory", "conversation_history"),
    max_items: int = 12,
) -> list[dict[str, str]] | None:
    """Extract optional prior multi-turn conversation messages from a task payload."""
    raw: Any = None
    for key in keys:
        raw = payload.get(key)
        if raw is not None:
            break
    if not isinstance(raw, list) or not raw:
        return None
    turns: list[dict[str, str]] = []
    for item in raw[-max_items:]:
        if not isinstance(item, dict):
            continue
        role = str(item.get("role") or "").strip().lower()
        content = str(item.get("content") or "").strip()
        if role in {"user", "assistant"} and content:
            turns.append({"role": role, "content": content[:1000]})
    return turns or None


def _extract_optional_text(payload: dict[str, Any], *keys: str, max_chars: int = 2500) -> str | None:
    for key in keys:
        value = payload.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()[:max_chars]
    return None


class KsSourceMappingStore:
    """Persistent mapping between KnowSphere (KB/resource/version) IDs and KW source IDs."""

    def __init__(self, path: str | Path | None = None) -> None:
        self.path = Path(path) if path is not None and str(path).strip() else None
        self._lock = threading.Lock()
        self._sources: dict[str, dict[str, Any]] = {}
        self._load_locked()

    def _load_locked(self) -> None:
        if self.path is None or not self.path.exists():
            return
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return
        sources = data.get("sources") if isinstance(data, dict) else None
        if isinstance(sources, dict):
            self._sources = {str(k): dict(v) for k, v in sources.items() if isinstance(v, dict)}

    def _save_locked(self) -> None:
        if self.path is None:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = self.path.with_suffix(self.path.suffix + ".tmp")
        tmp_path.write_text(
            json.dumps({"schema_version": 1, "sources": self._sources}, indent=2, sort_keys=True),
            encoding="utf-8",
        )
        os.replace(tmp_path, self.path)

    def record(
        self,
        kw_source_id: str,
        *,
        corpus_id: str,
        knowledge_base_id: str | None,
        resource_id: str | None,
        version_id: str | None,
        display_name: str | None = None,
        file_name: str | None = None,
    ) -> None:
        with self._lock:
            self._load_locked()
            self._sources[str(kw_source_id)] = {
                "corpus_id": str(UUID(corpus_id)),
                "knowledge_base_id": _normalize_optional_uuid(knowledge_base_id),
                "resource_id": _normalize_optional_uuid(resource_id),
                "version_id": _normalize_optional_uuid(version_id),
                "display_name": display_name,
                "file_name": file_name,
                "updated_at": _utc_now_iso(),
            }
            self._save_locked()

    def source_ids_for_kbs(self, *, corpus_id: str, knowledge_base_ids: list[str]) -> list[str]:
        target_corpus = str(UUID(corpus_id))
        target_kbs = {kb for kb in (_normalize_optional_uuid(item) for item in knowledge_base_ids) if kb}
        if not target_kbs:
            return []
        with self._lock:
            self._load_locked()
            matched = [
                src_id
                for src_id, entry in self._sources.items()
                if entry.get("corpus_id") == target_corpus and entry.get("knowledge_base_id") in target_kbs
            ]
        return sorted(matched)

    def lookup(self, kw_source_id: str | None) -> dict[str, Any] | None:
        if not kw_source_id:
            return None
        with self._lock:
            self._load_locked()
            entry = self._sources.get(str(kw_source_id))
            return dict(entry) if entry is not None else None

    def source_ids_for_resource(self, *, corpus_id: str, resource_id: str) -> list[str]:
        target_corpus = str(UUID(corpus_id))
        target_resource = _normalize_optional_uuid(resource_id)
        if not target_resource:
            return []
        with self._lock:
            self._load_locked()
            matched = [
                src_id
                for src_id, entry in self._sources.items()
                if entry.get("corpus_id") == target_corpus and entry.get("resource_id") == target_resource
            ]
        return sorted(matched)

    def remove_sources(self, kw_source_ids: list[str]) -> list[str]:
        if not kw_source_ids:
            return []
        removed: list[str] = []
        with self._lock:
            self._load_locked()
            for src_id in kw_source_ids:
                if str(src_id) in self._sources:
                    del self._sources[str(src_id)]
                    removed.append(str(src_id))
            if removed:
                self._save_locked()
        return removed


@dataclass(frozen=True)
class MqBridgeConfig:
    amqp_url: str
    api_url: str = "http://127.0.0.1:8000"
    exchange: str = DEFAULT_EXCHANGE
    command_queue: str = DEFAULT_COMMAND_QUEUE
    command_binding: str = DEFAULT_COMMAND_BINDING
    event_queue: str = DEFAULT_EVENT_QUEUE
    event_binding: str = DEFAULT_EVENT_BINDING
    dlx: str = DEFAULT_DLX
    dlq: str = DEFAULT_DLQ
    poll_timeout_seconds: int = 180
    ks_internal_api_url: str = ""
    ks_internal_sync_token: str = ""
    sync_staging_root: str = ""
    source_map_path: str = ""

    @classmethod
    def from_environment(cls) -> MqBridgeConfig:
        amqp_url = os.environ.get(
            "KW_RABBITMQ_URL",
            "amqp://knowsphere:knowsphere_local_dev@127.0.0.1:5672/%2F",
        )
        staging_root = os.environ.get("KW_SYNC_STAGING_ROOT", "").strip()
        default_map_path = str(Path(staging_root) / "ks_source_map.json") if staging_root else ""
        return cls(
            amqp_url=amqp_url,
            api_url=os.environ.get("KW_API_URL", "http://127.0.0.1:8000"),
            exchange=os.environ.get("KW_MQ_EXCHANGE", DEFAULT_EXCHANGE),
            command_queue=os.environ.get("KW_MQ_COMMAND_QUEUE", DEFAULT_COMMAND_QUEUE),
            event_queue=os.environ.get("KW_MQ_EVENT_QUEUE", DEFAULT_EVENT_QUEUE),
            ks_internal_api_url=os.environ.get("KW_KS_INTERNAL_API_URL", "http://127.0.0.1:8080").strip(),
            ks_internal_sync_token=os.environ.get("KW_KS_INTERNAL_SYNC_TOKEN", "").strip(),
            sync_staging_root=staging_root,
            source_map_path=os.environ.get("KW_KS_SOURCE_MAP_PATH", default_map_path).strip(),
        )


class KnowledgeWeaverMqBridge:
    """Bridges KnowSphere RabbitMQ commands to KnowledgeWeaver FastAPI /v1 endpoints."""

    def __init__(
        self,
        api_client: KwApiClient,
        *,
        poll_timeout_seconds: int = 180,
        ks_internal_api_url: str = "",
        ks_internal_sync_token: str = "",
        sync_staging_root: str | Path = "",
        source_map_path: str | Path = "",
    ) -> None:
        self.api = api_client
        self.poll_timeout_seconds = poll_timeout_seconds
        self.ks_internal_api_url = ks_internal_api_url.rstrip("/")
        self.ks_internal_sync_token = ks_internal_sync_token.strip()
        self.sync_staging_root = Path(sync_staging_root) if str(sync_staging_root).strip() else None
        resolved_map_path: Path | None = None
        if str(source_map_path).strip():
            resolved_map_path = Path(source_map_path)
        elif self.sync_staging_root is not None:
            resolved_map_path = self.sync_staging_root / "ks_source_map.json"
        self.source_map = KsSourceMappingStore(resolved_map_path)

    def _process_resource_upload(self, cmd: dict[str, Any]) -> None:
        payload = cmd["payload"]
        file_name = str(payload.get("fileName") or "").strip()
        source_kind = source_kind_for_filename(file_name)
        if source_kind is None:
            print(
                f"[mq-bridge] skipping unsupported uploaded file extension for resource={payload.get('resourceId')}: {file_name}",
                file=sys.stderr,
                flush=True,
            )
            return
        if not self.ks_internal_api_url or not self.ks_internal_sync_token or self.sync_staging_root is None:
            raise ResourceSyncConfigurationError(
                "Resource sync is not configured: KW_KS_INTERNAL_API_URL, KW_KS_INTERNAL_SYNC_TOKEN, "
                "and KW_SYNC_STAGING_ROOT must all be set."
            )
        payload_ref = str(cmd.get("payload_ref") or "").strip()
        if not payload_ref.startswith("/api/v1/internal/"):
            raise ValueError("Invalid internal resource payload_ref")
        expected_sha256 = str(payload.get("checksumSha256") or "").strip().lower()
        resource_id = str(payload.get("resourceId") or cmd["task_id"]).strip()
        version_id = str(payload.get("versionId") or cmd["message_id"]).strip()
        knowledge_base_id = str(payload.get("knowledgeBaseId") or "").strip() or None
        display_name = str(payload.get("displayName") or file_name).strip()[:120]

        fetch_url = f"{self.ks_internal_api_url}{payload_ref}"
        try:
            response = httpx.get(
                fetch_url,
                headers={"X-KS-Internal-Token": self.ks_internal_sync_token},
                timeout=30.0,
            )
            if response.status_code in {404, 410}:
                print(
                    f"[mq-bridge] skipping sync for deleted/missing resource={resource_id} "
                    f"version={version_id} (HTTP {response.status_code})",
                    file=sys.stderr,
                    flush=True,
                )
                return
            response.raise_for_status()
        except httpx.HTTPError as exc:
            raise ResourceSyncError(
                f"Failed to fetch resource {resource_id} from internal endpoint: {exc.__class__.__name__}"
            ) from exc
        content_bytes = response.content
        actual_sha256 = hashlib.sha256(content_bytes).hexdigest().lower()
        if expected_sha256 and actual_sha256 != expected_sha256:
            raise ResourceSyncError(f"Checksum mismatch for synced resource {resource_id}")

        root = self.sync_staging_root.resolve()
        safe_corpus = str(UUID(cmd["corpus_id"]))
        safe_res = sanitize_staged_filename(resource_id, "resource")
        safe_ver = sanitize_staged_filename(version_id, "version")
        stage_dir = (root / safe_corpus / safe_res / safe_ver).resolve()
        if root not in stage_dir.parents:
            raise ValueError("Staged path escaped KW_SYNC_STAGING_ROOT")
        stage_dir.mkdir(parents=True, exist_ok=True)
        staged_file = stage_dir / staged_upload_filename(file_name)
        legacy_file = stage_dir / sanitize_staged_filename(file_name, "document.md")
        if legacy_file != staged_file and legacy_file.is_file() and legacy_file.read_bytes() == content_bytes:
            # Move the old copy out of the manifest without deleting unrelated files.
            legacy_file.replace(staged_file)
        else:
            staged_file.write_bytes(content_bytes)

        registered = self.api.register_source(
            path=str(stage_dir),
            kind=source_kind,
            display_name=display_name,
            corpus_id=safe_corpus,
        )
        kw_source_id = str(registered["id"])
        job = self.api.submit_ingestion(
            source_id=kw_source_id,
            idempotency_key=f"ks-sync:{cmd['message_id']}",
            retry_failed=True,
        )
        job_id = str(job["job_id"])
        deadline = time.monotonic() + max(self.poll_timeout_seconds, 600)
        final_state: dict[str, Any] = {}
        while time.monotonic() < deadline:
            try:
                final_state = self.api.get_job(job_id)
            except ApiError as exc:
                if exc.status_code == 0 and time.monotonic() < deadline:
                    time.sleep(1.0)
                    continue
                raise
            if final_state.get("state") in {"succeeded", "failed"}:
                break
            time.sleep(0.5)
        if final_state.get("state") != "succeeded":
            raise ResourceSyncError(
                f"KW ingestion job {job_id} for resource {resource_id} did not succeed: {final_state.get('state')}"
            )
        self.source_map.record(
            kw_source_id,
            corpus_id=safe_corpus,
            knowledge_base_id=knowledge_base_id,
            resource_id=resource_id,
            version_id=version_id,
            display_name=display_name,
            file_name=file_name,
        )

    def _process_resource_delete(self, cmd: dict[str, Any]) -> None:
        payload = cmd["payload"]
        resource_id = str(payload.get("resourceId") or cmd["task_id"]).strip()
        if not resource_id:
            return
        safe_corpus = str(UUID(cmd["corpus_id"]))
        kw_source_ids = self.source_map.source_ids_for_resource(
            corpus_id=safe_corpus,
            resource_id=resource_id,
        )

        for kw_source_id in kw_source_ids:
            try:
                job = self.api.delete_source(
                    source_id=kw_source_id,
                    idempotency_key=f"ks-delete:{cmd['message_id']}:{kw_source_id}",
                    retry_failed=True,
                )
            except ApiError as exc:
                if exc.status_code == 404 or exc.code == "MISSING_REFERENCE":
                    self.source_map.remove_sources([kw_source_id])
                    continue
                raise ResourceSyncError(
                    f"Failed to submit KW source delete for {kw_source_id} (resource={resource_id}): {exc}"
                ) from exc
            job_id = str(job["job_id"])
            deadline = time.monotonic() + max(self.poll_timeout_seconds, 300)
            final_state: dict[str, Any] = {}
            while time.monotonic() < deadline:
                try:
                    final_state = self.api.get_job(job_id)
                except ApiError as exc:
                    if exc.status_code == 0 and time.monotonic() < deadline:
                        time.sleep(1.0)
                        continue
                    raise
                if final_state.get("state") in {"succeeded", "failed"}:
                    break
                time.sleep(0.5)
            if final_state.get("state") != "succeeded":
                raise ResourceSyncError(
                    f"KW delete job {job_id} for source {kw_source_id} did not succeed: {final_state.get('state')}"
                )
            self.source_map.remove_sources([kw_source_id])

        if self.sync_staging_root is not None:
            root = self.sync_staging_root.resolve()
            safe_res = sanitize_staged_filename(resource_id, "resource")
            res_stage_dir = (root / safe_corpus / safe_res).resolve()
            if root in res_stage_dir.parents and res_stage_dir.exists():
                with suppress(OSError):
                    shutil.rmtree(res_stage_dir)

    def process_command(
        self,
        raw_body: bytes | str,
        *,
        on_event: Callable[[str, dict[str, Any]], None] | None = None,
    ) -> list[tuple[str, dict[str, Any]]]:
        """Execute a single command envelope and return [(routing_key, event_dict), ...]."""
        cmd = parse_command_envelope(raw_body)
        if cmd["logical_type"] == "RESOURCE_UPLOADED":
            self._process_resource_upload(cmd)
            return []
        if cmd["logical_type"] == "RESOURCE_DELETED":
            self._process_resource_delete(cmd)
            return []
        events: list[tuple[str, dict[str, Any]]] = []

        def _emit(routing_key: str, evt: dict[str, Any]) -> None:
            events.append((routing_key, evt))
            if on_event is not None:
                on_event(routing_key, evt)

        running_event = build_running_event(
            task_id=cmd["task_id"],
            trace_id=cmd["trace_id"],
            command_message_id=cmd["message_id"],
        )

        payload = cmd["payload"]
        query = str(payload.get("query") or payload.get("question") or "").strip()
        if not query:
            _emit("kw.event.task.running", running_event)
            _emit(
                "kw.event.task.failed",
                build_failed_event(
                    task_id=cmd["task_id"],
                    trace_id=cmd["trace_id"],
                    command_message_id=cmd["message_id"],
                    error_code="INVALID_INPUT",
                    error_message="Command payload missing query/question text.",
                    retryable=False,
                ),
            )
            return events

        explicit_source_ids = payload.get("sourceIds") if "sourceIds" in payload else payload.get("source_ids")
        source_ids: list[str] | None = None
        if explicit_source_ids is not None:
            if not isinstance(explicit_source_ids, list) or not explicit_source_ids or not all(
                isinstance(s, str) and s.strip() for s in explicit_source_ids
            ):
                raise ValueError("sourceIds must be a non-empty list of strings when provided")
            source_ids = [s.strip() for s in explicit_source_ids]
        if source_ids is None:
            requested_kb_ids = extract_knowledge_base_ids(payload, require_present=True)
            if requested_kb_ids:
                mapped_source_ids = self.source_map.source_ids_for_kbs(
                    corpus_id=cmd["corpus_id"],
                    knowledge_base_ids=requested_kb_ids,
                )
                if not mapped_source_ids:
                    _emit("kw.event.task.running", running_event)
                    _emit(
                        "kw.event.task.completed",
                        {
                            "messageId": f"kw-evt:{cmd['message_id']}:completed",
                            "taskId": cmd["task_id"],
                            "kind": "COMPLETED",
                            "traceId": cmd["trace_id"],
                            "resultDraft": {
                                "id": str(uuid5(NAMESPACE_URL, f"kw:result:{cmd['task_id']}:{cmd['message_id']}")),
                                "resultType": "ANSWER_SUMMARY",
                                "title": "KnowledgeWeaver Investigation",
                                "summary": "No indexed sources are synced for the selected knowledge base(s).",
                                "statusDetail": "INSUFFICIENT",
                                "unansweredItems": [query],
                                "references": [],
                                "storageRef": None,
                                "executionMode": "KNOWLEDGEWEAVER",
                                "isMockResult": False,
                                "agentContractVersion": CONTRACT_VERSION,
                                "createdAt": _utc_now_iso(),
                            },
                            "errorCode": None,
                            "errorMessage": None,
                            "retryable": False,
                            "occurredAt": _utc_now_iso(),
                        },
                    )
                    return events
                source_ids = mapped_source_ids

        max_steps = int(payload.get("maxSteps") or payload.get("max_steps") or 6)
        conversation_history = extract_conversation_history(payload)
        conversation_summary = _extract_optional_text(
            payload, "conversationSummary", "conversation_summary", max_chars=2500
        )
        previous_conversation_summary = _extract_optional_text(
            payload, "previousConversationSummary", "previous_conversation_summary", max_chars=2500
        )
        turns_to_compress = extract_conversation_history(
            payload,
            keys=("turnsToCompress", "turns_to_compress"),
            max_items=24,
        )
        summary_covered_until = _extract_optional_text(
            payload, "summaryCoveredUntil", "summary_covered_until", max_chars=64
        )
        raw_covered_turns = payload.get("summaryCoveredTurns")
        if raw_covered_turns is None:
            raw_covered_turns = payload.get("summary_covered_turns")
        summary_covered_turns: int | None = None
        if isinstance(raw_covered_turns, int) and raw_covered_turns > 0:
            summary_covered_turns = raw_covered_turns
        investigation_body: dict[str, Any] = {
            "query": query,
            "corpus_id": cmd["corpus_id"],
            "source_ids": source_ids,
            "max_steps": max(1, min(6, max_steps)),
            "idempotency_key": f"mq:{cmd['message_id']}",
        }
        if conversation_history:
            investigation_body["conversation_history"] = conversation_history
        if conversation_summary:
            investigation_body["conversation_summary"] = conversation_summary
        if previous_conversation_summary:
            investigation_body["previous_conversation_summary"] = previous_conversation_summary
        if turns_to_compress:
            investigation_body["turns_to_compress"] = turns_to_compress

        try:
            submitted = self.api._request_dict(
                "POST",
                "/v1/investigations",
                json=investigation_body,
            )
            _emit("kw.event.task.running", running_event)
            run_id = str(submitted["run_id"])
            deadline = time.monotonic() + self.poll_timeout_seconds
            inv_state: dict[str, Any] = {}
            while time.monotonic() < deadline:
                try:
                    inv_state = self.api.get_investigation(run_id)
                except ApiError as exc:
                    if exc.status_code == 0 and time.monotonic() < deadline:
                        time.sleep(1.0)
                        continue
                    raise
                if inv_state.get("state") in {"succeeded", "failed"}:
                    break
                time.sleep(0.5)

            if inv_state.get("state") != "succeeded":
                raw_err = inv_state.get("error")
                if isinstance(raw_err, dict):
                    err_code = str(raw_err.get("code") or "INVESTIGATION_FAILED")
                    err_msg = str(raw_err.get("message") or "Investigation did not succeed.")
                    err_retryable = bool(raw_err.get("retryable", False))
                else:
                    err_code = "INVESTIGATION_FAILED"
                    err_msg = str(raw_err or "Investigation did not succeed.")
                    err_retryable = False
                _emit(
                    "kw.event.task.failed",
                    build_failed_event(
                        task_id=cmd["task_id"],
                        trace_id=cmd["trace_id"],
                        command_message_id=cmd["message_id"],
                        error_code=err_code,
                        error_message=err_msg,
                        retryable=err_retryable,
                    ),
                )
                return events

            answer = inv_state.get("answer") or {}
            gen_id = (answer.get("context") or {}).get("generation_id")
            evidences: dict[str, dict[str, Any]] = {}
            source_metadata_by_id: dict[str, dict[str, Any]] = {}
            if gen_id:
                for claim in answer.get("claims") or []:
                    for ev_id in claim.get("evidence_ids") or []:
                        if ev_id not in evidences:
                            try:
                                ev_data = self.api.get_evidence(
                                    evidence_id=ev_id,
                                    generation_id=gen_id,
                                    corpus_id=cmd["corpus_id"],
                                )
                                evidences[ev_id] = ev_data
                                kw_src_id = str(ev_data.get("source_id") or "").strip()
                                if kw_src_id and kw_src_id not in source_metadata_by_id:
                                    meta = self.source_map.lookup(kw_src_id)
                                    if meta is not None:
                                        source_metadata_by_id[kw_src_id] = meta
                            except ApiError:
                                pass

            _emit(
                "kw.event.task.completed",
                build_completed_event(
                    task_id=cmd["task_id"],
                    trace_id=cmd["trace_id"],
                    command_message_id=cmd["message_id"],
                    investigation=inv_state,
                    evidences=evidences,
                    source_metadata_by_id=source_metadata_by_id,
                    summary_covered_until=summary_covered_until,
                    summary_covered_turns=summary_covered_turns,
                ),
            )
            return events
        except ApiError as exc:
            if not events:
                _emit("kw.event.task.running", running_event)
            _emit(
                "kw.event.task.failed",
                build_failed_event(
                    task_id=cmd["task_id"],
                    trace_id=cmd["trace_id"],
                    command_message_id=cmd["message_id"],
                    error_code=exc.code,
                    error_message=exc.message,
                    retryable=exc.status_code >= 500 or exc.status_code == 0,
                ),
            )
            return events


_REJECTABLE_COMMAND_ERRORS = (
    ValueError,
    TypeError,
    json.JSONDecodeError,
    KeyError,
    ResourceSyncConfigurationError,
    ResourceSyncError,
    httpx.HTTPError,
    ApiError,
)


def _dispatch_command_in_worker(
    *,
    bridge: KnowledgeWeaverMqBridge,
    connection: Any,
    channel: Any,
    delivery_tag: int,
    body: bytes,
    exchange: str,
    publish_properties_factory: Callable[[dict[str, Any]], Any],
    on_worker_done: Callable[[], None] | None = None,
) -> threading.Thread:
    """Run process_command off the pika I/O thread so AMQP heartbeats stay alive during long jobs."""

    def _run_on_io_thread(fn: Callable[[], None], *, wait: bool = False, timeout: float = 30.0) -> None:
        if getattr(connection, "is_closed", False):
            return
        done = threading.Event()
        err: list[BaseException] = []

        def _wrapped() -> None:
            try:
                fn()
            except BaseException as exc:  # noqa: BLE001
                err.append(exc)
            finally:
                done.set()

        connection.add_callback_threadsafe(_wrapped)
        if wait:
            deadline = time.monotonic() + timeout
            while not done.wait(timeout=0.25):
                if getattr(connection, "is_closed", False):
                    raise RuntimeError("RabbitMQ connection closed while awaiting I/O callback.")
                if time.monotonic() >= deadline:
                    raise TimeoutError("Timed out waiting for RabbitMQ I/O thread callback.")
            if err:
                raise err[0]

    def _threadsafe_publish(routing_key: str, evt: dict[str, Any]) -> None:
        def _do_publish() -> None:
            if not getattr(channel, "is_open", True):
                raise RuntimeError("RabbitMQ channel closed before event publish.")
            channel.basic_publish(
                exchange=exchange,
                routing_key=routing_key,
                body=json.dumps(evt).encode("utf-8"),
                properties=publish_properties_factory(evt),
                mandatory=False,
            )

        _run_on_io_thread(_do_publish, wait=True)

    def _ack() -> None:
        def _do_ack() -> None:
            if getattr(channel, "is_open", True):
                channel.basic_ack(delivery_tag=delivery_tag)

        _run_on_io_thread(_do_ack, wait=False)

    def _nack() -> None:
        def _do_nack() -> None:
            if getattr(channel, "is_open", True):
                channel.basic_nack(delivery_tag=delivery_tag, requeue=False)

        _run_on_io_thread(_do_nack, wait=False)

    def _worker() -> None:
        try:
            bridge.process_command(body, on_event=_threadsafe_publish)
            _ack()
        except _REJECTABLE_COMMAND_ERRORS as exc:
            print(
                f"[mq-bridge] rejecting command (nack -> DLQ): {exc.__class__.__name__}: {exc}",
                file=sys.stderr,
                flush=True,
            )
            _nack()
        except Exception as exc:  # noqa: BLE001
            print(
                f"[mq-bridge] unexpected command worker error (nack -> DLQ): {exc.__class__.__name__}: {exc}",
                file=sys.stderr,
                flush=True,
            )
            _nack()
        finally:
            if on_worker_done is not None:
                on_worker_done()

    thread = threading.Thread(
        target=_worker,
        name=f"kw-mq-worker-{delivery_tag}",
        daemon=True,
    )
    thread.start()
    return thread


def run_mq_bridge(config: MqBridgeConfig) -> None:
    """Connect to RabbitMQ and consume KnowSphere commands until interrupted, with heartbeat-safe workers."""
    import pika
    from pika.exceptions import AMQPError

    if not config.ks_internal_sync_token or not config.sync_staging_root:
        print(
            "[mq-bridge] WARNING: KW_KS_INTERNAL_SYNC_TOKEN or KW_SYNC_STAGING_ROOT is not configured; "
            "RESOURCE_UPLOADED commands will be rejected (nack -> DLQ) instead of silently acknowledged.",
            file=sys.stderr,
            flush=True,
        )

    api_client = KwApiClient(base_url=config.api_url, timeout=30.0)
    bridge = KnowledgeWeaverMqBridge(
        api_client,
        poll_timeout_seconds=config.poll_timeout_seconds,
        ks_internal_api_url=config.ks_internal_api_url,
        ks_internal_sync_token=config.ks_internal_sync_token,
        sync_staging_root=config.sync_staging_root,
        source_map_path=config.source_map_path,
    )

    def _build_props(evt: dict[str, Any]) -> Any:
        return pika.BasicProperties(
            content_type="application/json",
            delivery_mode=2,
            message_id=evt["messageId"],
            correlation_id=str(uuid4()),
        )

    def _consume_once() -> None:
        connection: Any = None
        active_workers: set[threading.Thread] = set()
        workers_lock = threading.Lock()
        try:
            params = pika.URLParameters(config.amqp_url)
            if params.heartbeat is None:
                params.heartbeat = 60
            if params.blocked_connection_timeout is None:
                params.blocked_connection_timeout = 300
            connection = pika.BlockingConnection(params)
            channel = connection.channel()
            channel.confirm_delivery()

            channel.exchange_declare(exchange=config.dlx, exchange_type="topic", durable=True)
            channel.queue_declare(queue=config.dlq, durable=True)
            channel.queue_bind(queue=config.dlq, exchange=config.dlx, routing_key="#")

            channel.exchange_declare(exchange=config.exchange, exchange_type="topic", durable=True)
            channel.queue_declare(
                queue=config.command_queue,
                durable=True,
                arguments={"x-dead-letter-exchange": config.dlx},
            )
            channel.queue_bind(
                queue=config.command_queue,
                exchange=config.exchange,
                routing_key=config.command_binding,
            )

            channel.queue_declare(
                queue=config.event_queue,
                durable=True,
                arguments={"x-dead-letter-exchange": config.dlx},
            )
            channel.queue_bind(
                queue=config.event_queue,
                exchange=config.exchange,
                routing_key=config.event_binding,
            )

            def _on_message(ch: Any, method: Any, properties: Any, body: bytes) -> None:
                del properties
                holder: list[threading.Thread] = []

                def _cleanup() -> None:
                    if holder:
                        with workers_lock:
                            active_workers.discard(holder[0])

                worker = _dispatch_command_in_worker(
                    bridge=bridge,
                    connection=connection,
                    channel=ch,
                    delivery_tag=method.delivery_tag,
                    body=body,
                    exchange=config.exchange,
                    publish_properties_factory=_build_props,
                    on_worker_done=_cleanup,
                )
                holder.append(worker)
                with workers_lock:
                    active_workers.add(worker)

            channel.basic_qos(prefetch_count=1)
            channel.basic_consume(queue=config.command_queue, on_message_callback=_on_message)
            channel.start_consuming()
        finally:
            with workers_lock:
                workers_snapshot = list(active_workers)
            for worker in workers_snapshot:
                worker.join(timeout=5.0)
            if connection is not None and getattr(connection, "is_open", False):
                with suppress(Exception):
                    connection.close()

    backoff_seconds = 2.0
    try:
        while True:
            try:
                _consume_once()
                break
            except KeyboardInterrupt:
                break
            except (AMQPError, OSError) as exc:
                print(
                    f"[mq-bridge] RabbitMQ connection interrupted ({exc.__class__.__name__}: {exc}); "
                    f"reconnecting in {backoff_seconds:.0f}s...",
                    file=sys.stderr,
                    flush=True,
                )
                time.sleep(backoff_seconds)
                backoff_seconds = min(backoff_seconds * 2.0, 10.0)
    finally:
        api_client.close()
