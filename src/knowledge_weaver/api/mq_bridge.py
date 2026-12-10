"""RabbitMQ provider bridge implementing the kw-external-v1 contract with KnowSphere."""

from __future__ import annotations

import hashlib
import inspect
import io
import json
import os
import re
import shutil
import stat
import sys
import tempfile
import threading
import time
import zipfile
from collections import deque
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import suppress
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path, PureWindowsPath
from typing import Any
from urllib.parse import urlsplit
from uuid import NAMESPACE_URL, UUID, uuid4, uuid5

import httpx

from knowledge_weaver.ingestion.paths import (
    MAX_ARCHIVE_COMPRESSION_RATIO,
    MAX_ARCHIVE_MEMBERS,
    MAX_ARCHIVE_UNCOMPRESSED_BYTES,
    is_supported_path,
    normalize_relative_path,
)
from knowledge_weaver.models import SourceKind
from knowledge_weaver.ui.app import ApiError, KwApiClient


class ResourceSyncConfigurationError(RuntimeError):
    """Raised when a RESOURCE_UPLOADED command arrives without required sync configuration."""


class ResourceSyncError(RuntimeError):
    """Raised when fetching, verifying, staging, or ingesting a synced resource fails."""


class JobStillRunningError(ResourceSyncError):
    """Raised when a KW background job is still queued/running past the poll budget."""

    def __init__(self, message: str, *, job_id: str, state: str) -> None:
        super().__init__(message)
        self.job_id = job_id
        self.state = state


class BridgeShutdownError(RuntimeError):
    """Raised when an in-flight command or poll is interrupted by graceful bridge shutdown."""


CONTRACT_VERSION = "kw-external-v1"
DEFAULT_EXCHANGE = "knowsphere.agent.exchange"
DEFAULT_COMMAND_QUEUE = "kw.commands"
DEFAULT_COMMAND_BINDING = "kw.command.task.#"
DEFAULT_LEGACY_COMMAND_BINDING = "kw.command.#"
DEFAULT_MUTATION_QUEUE = "kw.commands.mutations"
DEFAULT_MUTATION_BINDING = "kw.command.resource.#"
DEFAULT_EVENT_QUEUE = "knowsphere.agent.events"
DEFAULT_EVENT_BINDING = "kw.event.#"
DEFAULT_DLX = "knowsphere.agent.dlx"
DEFAULT_DLQ = "knowsphere.agent.dlq"
DEFAULT_PREFETCH_COUNT = 8
DEFAULT_MUTATION_PREFETCH_COUNT = 8
DEFAULT_TASK_WORKERS = 4
DEFAULT_MUTATION_WORKERS = 4
DEFAULT_POLL_TIMEOUT_SECONDS = 180
DEFAULT_MUTATION_POLL_TIMEOUT_SECONDS = 900
DEFAULT_JOB_POLL_EXTENSION_SECONDS = 300.0
DEFAULT_MAX_RUNNING_EXTENSIONS = 2
_MUTATION_LOGICAL_TYPES = frozenset(
    {
        "RESOURCE_UPLOADED",
        "RESOURCE_DELETED",
        "GIT_REPOSITORY_SYNC",
        "GIT_REPOSITORY_REFRESH",
    }
)


def _env_int(name: str, default: int, *, minimum: int = 1) -> int:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        parsed = int(raw)
    except ValueError:
        return default
    return max(minimum, parsed)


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


def build_resource_syncing_event(
    *,
    command_message_id: str,
    trace_id: str,
    resource_id: str,
    space_id: str,
    kw_source_id: str | None = None,
) -> dict[str, Any]:
    """Build a kw-external-v1 RESOURCE_SYNCING InboundAgentMessage."""
    return {
        "messageId": f"kw-evt:{command_message_id}:resource_syncing",
        "taskId": None,
        "kind": "RESOURCE_SYNCING",
        "traceId": trace_id,
        "resourceId": resource_id,
        "spaceId": space_id,
        "kwSourceId": kw_source_id,
        "commitSha": None,
        "revisionId": None,
        "errorCode": None,
        "errorMessage": None,
        "retryable": False,
        "occurredAt": _utc_now_iso(),
    }


def build_resource_synced_event(
    *,
    command_message_id: str,
    trace_id: str,
    resource_id: str,
    space_id: str,
    kw_source_id: str,
    commit_sha: str | None = None,
    revision_id: str | None = None,
) -> dict[str, Any]:
    """Build a kw-external-v1 RESOURCE_SYNCED InboundAgentMessage."""
    return {
        "messageId": f"kw-evt:{command_message_id}:resource_synced",
        "taskId": None,
        "kind": "RESOURCE_SYNCED",
        "traceId": trace_id,
        "resourceId": resource_id,
        "spaceId": space_id,
        "kwSourceId": kw_source_id,
        "commitSha": commit_sha,
        "revisionId": revision_id,
        "errorCode": None,
        "errorMessage": None,
        "retryable": False,
        "occurredAt": _utc_now_iso(),
    }


def build_resource_sync_failed_event(
    *,
    command_message_id: str,
    trace_id: str,
    resource_id: str,
    space_id: str,
    kw_source_id: str | None = None,
    error_code: str,
    error_message: str,
    retryable: bool,
) -> dict[str, Any]:
    """Build a kw-external-v1 RESOURCE_SYNC_FAILED InboundAgentMessage."""
    return {
        "messageId": f"kw-evt:{command_message_id}:resource_sync_failed",
        "taskId": None,
        "kind": "RESOURCE_SYNC_FAILED",
        "traceId": trace_id,
        "resourceId": resource_id,
        "spaceId": space_id,
        "kwSourceId": kw_source_id,
        "commitSha": None,
        "revisionId": None,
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


def _format_locator_hint(
    locator: dict[str, Any] | None,
    relative_path: str | None,
    *,
    is_historical: bool = False,
    commit_sha: str | None = None,
    revision_id: str | None = None,
) -> str | None:
    if not locator and not relative_path:
        return None
    path = relative_path or (locator.get("path") if locator else None) or "source"
    if locator and "line_start" in locator and "line_end" in locator:
        hint = f"{path}#L{locator['line_start']}-L{locator['line_end']}"
    elif locator and "page" in locator:
        hint = f"{path}#page={locator['page']}"
    else:
        hint = str(path)
    if is_historical:
        if commit_sha and commit_sha.strip():
            hint = f"{hint} @{commit_sha.strip()[:7]}"
        elif revision_id and revision_id.strip():
            hint = f"{hint} (rev:{revision_id.strip()[:8]})"
    return hint[:250]


def extract_tool_traces(trace: Any) -> list[dict[str, Any]]:
    """Convert raw KW Investigation trace entries into compact kw-external-v1 toolTraces."""
    if not isinstance(trace, list):
        return []
    items: list[dict[str, Any]] = []
    for entry in trace:
        if not isinstance(entry, dict):
            continue
        tc = entry.get("tool_call")
        action = entry.get("selected_action")
        if not isinstance(tc, dict) and not isinstance(action, dict):
            continue
        tool_name = (
            str(tc.get("name") or "").strip()
            if isinstance(tc, dict)
            else str(action.get("tool") or "").strip()
            if isinstance(action, dict)
            else ""
        )
        if not tool_name:
            continue
        tc_args = tc.get("arguments") if isinstance(tc, dict) else None
        action_args = action.get("arguments") if isinstance(action, dict) else None
        raw_args: dict[str, Any] = (
            dict(tc_args)
            if isinstance(tc_args, dict)
            else dict(action_args)
            if isinstance(action_args, dict)
            else {}
        )
        raw_res = entry.get("tool_result_returned")
        res: dict[str, Any] = raw_res if isinstance(raw_res, dict) else {}
        raw_obs = entry.get("observation")
        obs: dict[str, Any] = raw_obs if isinstance(raw_obs, dict) else {}
        raw_usage = obs.get("usage")
        usage: dict[str, Any] = raw_usage if isinstance(raw_usage, dict) else {}
        raw_offered = res.get("offered_evidence_ids")
        offered_ids = (
            [str(eid) for eid in raw_offered[:50] if eid] if isinstance(raw_offered, list) else []
        )
        raw_step = entry.get("step")
        raw_turn = entry.get("turn")
        raw_hits = res.get("hit_count")
        raw_new = obs.get("new_evidence_count")
        raw_elapsed = usage.get("elapsed_ms")
        raw_err = entry.get("error_code") or res.get("error") or obs.get("error")
        raw_stop = entry.get("stop_reason")
        items.append(
            {
                "step": int(raw_step) if isinstance(raw_step, int) else len(items) + 1,
                "turn": int(raw_turn) if isinstance(raw_turn, int) else None,
                "toolName": tool_name,
                "arguments": raw_args,
                "hitCount": int(raw_hits) if isinstance(raw_hits, int) else 0,
                "offeredEvidenceIds": offered_ids,
                "newEvidenceCount": int(raw_new) if isinstance(raw_new, int) else 0,
                "elapsedMs": int(raw_elapsed) if isinstance(raw_elapsed, int) else None,
                "errorCode": str(raw_err) if raw_err else None,
                "stopReason": str(raw_stop) if raw_stop else None,
            }
        )
    return items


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
    """Build a kw-external-v1 COMPLETED InboundAgentMessage from investigation + evidence."""
    answer = investigation.get("answer") or {}
    claims = answer.get("claims") or []
    summary_parts = [str(c.get("text", "")).strip() for c in claims if c.get("text")]
    summary = (
        "\n".join(summary_parts) if summary_parts else "No grounded claims found for the query."
    )
    if len(summary) > 8000:
        summary = summary[:7997] + "..."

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
            is_historical = bool(ev.get("is_historical", False))
            source_revision_id = str(ev["revision_id"]).strip() if ev.get("revision_id") else None
            commit_sha = str(ev["commit_sha"]).strip() if ev.get("commit_sha") else None
            ev_gen_id = str(ev.get("generation_id") or gen_id or "")
            rev_ver_map = meta.get("revision_version_map")
            mapped_rev_version: str | None = None
            if (
                source_revision_id
                and isinstance(rev_ver_map, dict)
                and isinstance(rev_ver_map.get(source_revision_id), str)
                and rev_ver_map[source_revision_id].strip()
            ):
                mapped_rev_version = rev_ver_map[source_revision_id].strip()
            if mapped_rev_version is not None:
                resource_version_id: str | None = mapped_rev_version
            elif is_historical:
                # Never stamp the latest KS version_id onto an unmapped historical citation.
                resource_version_id = None
            else:
                resource_version_id = meta.get("version_id") or None
            display_label = str(
                ev.get("source_name") or meta.get("display_name") or "KnowledgeWeaver Source"
            )[:250]
            references.append(
                {
                    "id": str(uuid5(NAMESPACE_URL, f"kw:ref:{task_id}:{ev_id}")),
                    "referenceType": "EVIDENCE_SUMMARY",
                    "knowledgeBaseId": meta.get("knowledge_base_id") or None,
                    "resourceId": meta.get("resource_id") or None,
                    "resourceVersionId": resource_version_id,
                    "displayLabel": display_label,
                    "excerptSummary": (ev.get("quote") or "")[:400] or None,
                    "locatorHint": _format_locator_hint(
                        ev.get("locator"),
                        ev.get("relative_path"),
                        is_historical=is_historical,
                        commit_sha=commit_sha,
                        revision_id=source_revision_id,
                    ),
                    "opaqueRef": f"kw:evidence:{ev_gen_id}:{ev_id}"[:250],
                    "authorizationRequired": True,
                    "isHistorical": is_historical,
                    "sourceRevisionId": source_revision_id,
                    "commitSha": commit_sha,
                }
            )

    tool_traces = extract_tool_traces(investigation.get("trace"))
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
            "toolTraces": tool_traces,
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
                **({"summaryCoveredUntil": summary_covered_until} if summary_covered_until else {}),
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
    ".zip": "python_repo",
    ".md": "markdown",
    ".markdown": "markdown",
    ".txt": "markdown",
    ".html": "markdown",
}


def source_kind_for_filename(file_name: str) -> str | None:
    suffix = Path(file_name.strip()).suffix.lower()
    return _EXTENSION_TO_SOURCE_KIND.get(suffix)


_INTERNAL_PAYLOAD_REF_RE = re.compile(
    r"^/api/v1/internal/[A-Za-z0-9._-]+(?:/[A-Za-z0-9._-]+)*$"
)
MAX_INTERNAL_FETCH_BYTES = 100 * 1024 * 1024
_REAL_HTTPX_GET = httpx.get


def _validate_internal_payload_ref(base_url: str, payload_ref: str) -> str:
    """Validate an internal KS content path strictly, blocking path traversal and redirects."""
    if (
        not payload_ref
        or not payload_ref.startswith("/api/v1/internal/")
        or not _INTERNAL_PAYLOAD_REF_RE.fullmatch(payload_ref)
        or ".." in payload_ref.split("/")
    ):
        raise ValueError("Invalid internal resource payload_ref")
    base_parts = urlsplit(base_url)
    fetch_url = f"{base_url.rstrip('/')}{payload_ref}"
    fetch_parts = urlsplit(fetch_url)
    if (
        fetch_parts.scheme != base_parts.scheme
        or fetch_parts.netloc != base_parts.netloc
        or not fetch_parts.path.startswith("/api/v1/internal/")
        or fetch_parts.query
        or fetch_parts.fragment
    ):
        raise ValueError("Invalid internal resource payload_ref")
    return fetch_url


def _supports_kwarg(fn: Any, name: str) -> bool:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    return name in sig.parameters or any(
        p.kind is inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
    )


def sanitize_staged_filename(file_name: str, fallback: str = "document.md") -> str:
    base = Path(file_name.strip()).name if file_name else ""
    cleaned = _SAFE_FILENAME_RE.sub("_", base).strip("._")
    if not cleaned:
        return fallback
    stem_check = cleaned.split(".", 1)[0]
    if PureWindowsPath(cleaned).is_reserved() or PureWindowsPath(stem_check).is_reserved():
        cleaned = f"_{cleaned}"
    return cleaned[:120]


def staged_upload_filename(file_name: str) -> str:
    # Keep the suffix used by the ingestion manifest even when the stem is empty or long.
    path = Path(file_name.strip())
    suffix = path.suffix
    stem = sanitize_staged_filename(path.stem, "document")
    return stem[: 96 - len(suffix)].rstrip("._") + suffix


def _stage_zip_upload(
    content: bytes,
    stage_dir: Path,
    *,
    max_uncompressed_bytes: int = MAX_ARCHIVE_UNCOMPRESSED_BYTES,
    max_compression_ratio: int = MAX_ARCHIVE_COMPRESSION_RATIO,
) -> None:
    """Stage a bounded snapshot containing only indexable files with streamed size enforcement."""
    with tempfile.TemporaryDirectory(prefix=".archive-", dir=stage_dir.parent) as scratch:
        staged = Path(scratch) / "contents"
        staged.mkdir()
        declared_total_bytes = 0
        actual_total_bytes = 0
        extracted = 0
        with zipfile.ZipFile(io.BytesIO(content)) as archive:
            members = archive.infolist()
            if len(members) > MAX_ARCHIVE_MEMBERS:
                raise ValueError("ZIP archive contains too many entries")
            for member in members:
                relative = normalize_relative_path(member.filename.rstrip("/"))
                if any(
                    PureWindowsPath(part).is_reserved()
                    or part.endswith((" ", "."))
                    or any(char in '<>"|?*' or ord(char) < 32 for char in part)
                    for part in relative.split("/")
                ):
                    raise ValueError("ZIP archive contains an invalid file name")
                mode = stat.S_IFMT(member.external_attr >> 16)
                if mode not in {0, stat.S_IFREG, stat.S_IFDIR} or member.flag_bits & 1:
                    raise ValueError("ZIP archive contains a link, special file, or encrypted entry")
                effective_compress_size = max(1, min(member.compress_size, len(content)))
                member_ratio_cap = effective_compress_size * max_compression_ratio
                declared_total_bytes += member.file_size
                if (
                    declared_total_bytes > max_uncompressed_bytes
                    or member.file_size > member_ratio_cap
                ):
                    raise ValueError("ZIP archive exceeds the extraction limits")
                if member.is_dir() or mode == stat.S_IFDIR:
                    continue
                if not is_supported_path(SourceKind.python_repo, relative):
                    continue
                destination = staged / relative
                destination.parent.mkdir(parents=True, exist_ok=True)
                member_written = 0
                with archive.open(member) as source, destination.open("xb") as target:
                    while True:
                        chunk = source.read(65_536)
                        if not chunk:
                            break
                        member_written += len(chunk)
                        actual_total_bytes += len(chunk)
                        if (
                            actual_total_bytes > max_uncompressed_bytes
                            or member_written > member_ratio_cap
                        ):
                            raise ValueError("ZIP archive exceeds the extraction limits")
                        target.write(chunk)
                extracted += 1
        if not extracted:
            raise ValueError("ZIP archive has no supported Python or text files")

        previous = Path(scratch) / "previous"
        stage_dir.replace(previous)
        try:
            staged.replace(stage_dir)
        except OSError:
            previous.replace(stage_dir)
            raise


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


def _extract_optional_text(
    payload: dict[str, Any], *keys: str, max_chars: int = 2500
) -> str | None:
    for key in keys:
        value = payload.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()[:max_chars]
    return None


def _extract_optional_string_list(payload: dict[str, Any], *keys: str) -> list[str]:
    for key in keys:
        if key not in payload or payload[key] is None:
            continue
        raw = payload[key]
        if not isinstance(raw, list):
            raise TypeError(f"{key} must be a list of strings when provided")
        items: list[str] = []
        seen: set[str] = set()
        for entry in raw:
            if not isinstance(entry, str) or not entry.strip():
                raise ValueError(f"{key} entries must be non-empty strings")
            cleaned = entry.strip()
            if cleaned not in seen:
                seen.add(cleaned)
                items.append(cleaned)
        return items
    return []


def _extract_source_metadata_by_kw_id(payload: dict[str, Any]) -> dict[str, dict[str, Any]]:
    raw = (
        payload.get("sourceMetadataByKwId")
        if "sourceMetadataByKwId" in payload
        else payload.get("source_metadata_by_kw_id")
    )
    if not isinstance(raw, dict):
        return {}
    result: dict[str, dict[str, Any]] = {}
    for kw_id, meta in raw.items():
        if not isinstance(kw_id, str) or not kw_id.strip() or not isinstance(meta, dict):
            continue
        raw_rev_map = meta.get("revisionVersionMap")
        if raw_rev_map is None:
            raw_rev_map = meta.get("revision_version_map")
        rev_map: dict[str, str] = {}
        if isinstance(raw_rev_map, dict):
            for rk, rv in raw_rev_map.items():
                if isinstance(rk, str) and rk.strip() and isinstance(rv, str) and rv.strip():
                    norm_rv = _normalize_optional_uuid(rv)
                    if norm_rv:
                        rev_map[rk.strip()] = norm_rv
        result[kw_id.strip()] = {
            "knowledge_base_id": _normalize_optional_uuid(
                meta.get("knowledgeBaseId") or meta.get("knowledge_base_id")
            ),
            "resource_id": _normalize_optional_uuid(
                meta.get("resourceId") or meta.get("resource_id")
            ),
            "version_id": _normalize_optional_uuid(meta.get("versionId") or meta.get("version_id")),
            "display_name": (
                str(meta.get("displayName") or meta.get("display_name") or "").strip() or None
            ),
            **({"revision_version_map": rev_map} if rev_map else {}),
        }
    return result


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
        except (OSError, json.JSONDecodeError) as exc:
            raise RuntimeError(
                f"Failed to read KnowSphere source mapping file {self.path}: {exc}"
            ) from exc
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
        revision_id: str | None = None,
        display_name: str | None = None,
        file_name: str | None = None,
        origin_type: str | None = None,
        repo_url: str | None = None,
    ) -> None:
        with self._lock:
            self._load_locked()
            existing = self._sources.get(str(kw_source_id)) or {}
            rev_ver_map: dict[str, str] = {}
            raw_existing_map = existing.get("revision_version_map")
            if isinstance(raw_existing_map, dict):
                for rk, rv in raw_existing_map.items():
                    if isinstance(rk, str) and rk.strip() and isinstance(rv, str) and rv.strip():
                        rev_ver_map[rk.strip()] = rv.strip()
            norm_ver = _normalize_optional_uuid(version_id)
            norm_rev = (
                str(revision_id).strip()
                if revision_id and str(revision_id).strip()
                else None
            )
            if norm_rev and norm_ver:
                rev_ver_map[norm_rev] = norm_ver
            entry: dict[str, Any] = {
                "corpus_id": str(UUID(corpus_id)),
                "knowledge_base_id": _normalize_optional_uuid(knowledge_base_id),
                "resource_id": _normalize_optional_uuid(resource_id),
                "version_id": norm_ver,
                "display_name": display_name,
                "file_name": file_name,
                "updated_at": _utc_now_iso(),
            }
            if rev_ver_map:
                entry["revision_version_map"] = rev_ver_map
            if origin_type:
                entry["origin_type"] = origin_type
            if repo_url:
                entry["repo_url"] = repo_url
            self._sources[str(kw_source_id)] = entry
            self._save_locked()

    def source_ids_for_kbs(
        self,
        *,
        corpus_id: str,
        knowledge_base_ids: list[str],
        allowed_resource_ids: set[str] | None = None,
    ) -> list[str]:
        target_corpus = str(UUID(corpus_id))
        target_kbs = {
            kb for kb in (_normalize_optional_uuid(item) for item in knowledge_base_ids) if kb
        }
        if not target_kbs:
            return []
        normalized_allowed: set[str] | None = None
        if allowed_resource_ids is not None:
            normalized_allowed = {
                rid for rid in (_normalize_optional_uuid(item) for item in allowed_resource_ids) if rid
            }
        with self._lock:
            self._load_locked()
            matched = [
                src_id
                for src_id, entry in self._sources.items()
                if entry.get("corpus_id") == target_corpus
                and entry.get("knowledge_base_id") in target_kbs
                and (
                    normalized_allowed is None
                    or entry.get("resource_id") in normalized_allowed
                )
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
                if entry.get("corpus_id") == target_corpus
                and entry.get("resource_id") == target_resource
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
    mutation_queue: str = DEFAULT_MUTATION_QUEUE
    mutation_binding: str = DEFAULT_MUTATION_BINDING
    event_queue: str = DEFAULT_EVENT_QUEUE
    event_binding: str = DEFAULT_EVENT_BINDING
    dlx: str = DEFAULT_DLX
    dlq: str = DEFAULT_DLQ
    poll_timeout_seconds: int = DEFAULT_POLL_TIMEOUT_SECONDS
    ks_internal_api_url: str = ""
    ks_internal_sync_token: str = ""
    sync_staging_root: str = ""
    source_map_path: str = ""
    mutation_poll_timeout_seconds: int = DEFAULT_MUTATION_POLL_TIMEOUT_SECONDS
    prefetch_count: int = DEFAULT_PREFETCH_COUNT
    mutation_prefetch_count: int = DEFAULT_MUTATION_PREFETCH_COUNT
    task_workers: int = DEFAULT_TASK_WORKERS
    mutation_workers: int = DEFAULT_MUTATION_WORKERS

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
            command_binding=os.environ.get("KW_MQ_COMMAND_BINDING", DEFAULT_COMMAND_BINDING),
            mutation_queue=os.environ.get("KW_MQ_MUTATION_QUEUE", DEFAULT_MUTATION_QUEUE),
            mutation_binding=os.environ.get("KW_MQ_MUTATION_BINDING", DEFAULT_MUTATION_BINDING),
            event_queue=os.environ.get("KW_MQ_EVENT_QUEUE", DEFAULT_EVENT_QUEUE),
            poll_timeout_seconds=_env_int(
                "KW_MQ_POLL_TIMEOUT_SECONDS", DEFAULT_POLL_TIMEOUT_SECONDS, minimum=10
            ),
            ks_internal_api_url=os.environ.get(
                "KW_KS_INTERNAL_API_URL", "http://127.0.0.1:8080"
            ).strip(),
            ks_internal_sync_token=os.environ.get("KW_KS_INTERNAL_SYNC_TOKEN", "").strip(),
            sync_staging_root=staging_root,
            source_map_path=os.environ.get("KW_KS_SOURCE_MAP_PATH", default_map_path).strip(),
            mutation_poll_timeout_seconds=_env_int(
                "KW_MQ_MUTATION_POLL_TIMEOUT_SECONDS",
                DEFAULT_MUTATION_POLL_TIMEOUT_SECONDS,
                minimum=30,
            ),
            prefetch_count=_env_int("KW_MQ_PREFETCH_COUNT", DEFAULT_PREFETCH_COUNT, minimum=1),
            mutation_prefetch_count=_env_int(
                "KW_MQ_MUTATION_PREFETCH_COUNT",
                DEFAULT_MUTATION_PREFETCH_COUNT,
                minimum=1,
            ),
            task_workers=_env_int("KW_MQ_TASK_WORKERS", DEFAULT_TASK_WORKERS, minimum=1),
            mutation_workers=_env_int(
                "KW_MQ_MUTATION_WORKERS", DEFAULT_MUTATION_WORKERS, minimum=1
            ),
        )


class KnowledgeWeaverMqBridge:
    """Bridges KnowSphere RabbitMQ commands to KnowledgeWeaver FastAPI /v1 endpoints."""

    def __init__(
        self,
        api_client: KwApiClient,
        *,
        poll_timeout_seconds: int = DEFAULT_POLL_TIMEOUT_SECONDS,
        mutation_poll_timeout_seconds: float | None = None,
        job_poll_interval_seconds: float = 0.5,
        job_poll_extension_seconds: float = DEFAULT_JOB_POLL_EXTENSION_SECONDS,
        max_running_extensions: int = DEFAULT_MAX_RUNNING_EXTENSIONS,
        ks_internal_api_url: str = "",
        ks_internal_sync_token: str = "",
        sync_staging_root: str | Path = "",
        source_map_path: str | Path = "",
        stop_event: threading.Event | None = None,
    ) -> None:
        self.api = api_client
        self._stop_event = stop_event if stop_event is not None else threading.Event()
        self.poll_timeout_seconds = poll_timeout_seconds
        self.mutation_poll_timeout_seconds = (
            float(mutation_poll_timeout_seconds)
            if mutation_poll_timeout_seconds is not None
            else float(max(poll_timeout_seconds, DEFAULT_MUTATION_POLL_TIMEOUT_SECONDS))
        )
        self.job_poll_interval_seconds = max(0.005, float(job_poll_interval_seconds))
        self.job_poll_extension_seconds = max(0.0, float(job_poll_extension_seconds))
        self.max_running_extensions = max(0, int(max_running_extensions))
        self.ks_internal_api_url = ks_internal_api_url.rstrip("/")
        self.ks_internal_sync_token = ks_internal_sync_token.strip()
        self.sync_staging_root = Path(sync_staging_root) if str(sync_staging_root).strip() else None
        resolved_map_path: Path | None = None
        if str(source_map_path).strip():
            resolved_map_path = Path(source_map_path)
        elif self.sync_staging_root is not None:
            resolved_map_path = self.sync_staging_root / "ks_source_map.json"
        self.source_map = KsSourceMappingStore(resolved_map_path)

    @property
    def is_shutting_down(self) -> bool:
        return self._stop_event.is_set()

    def request_shutdown(self) -> None:
        self._stop_event.set()

    def _is_shutdown(self, stop_event: threading.Event | None) -> bool:
        return self._stop_event.is_set() or (stop_event is not None and stop_event.is_set())

    def _raise_if_shutdown(self, stop_event: threading.Event | None, context: str) -> None:
        if self._is_shutdown(stop_event):
            raise BridgeShutdownError(f"MQ bridge shutdown requested while {context}.")

    def _wait_or_shutdown(
        self,
        seconds: float,
        stop_event: threading.Event | None,
        context: str,
    ) -> None:
        self._raise_if_shutdown(stop_event, context)
        remaining = max(0.0, float(seconds))
        if remaining <= 0.0:
            return
        if stop_event is not None and stop_event is not self._stop_event:
            deadline = time.monotonic() + remaining
            while True:
                step = min(0.05, max(0.0, deadline - time.monotonic()))
                if step <= 0.0:
                    self._raise_if_shutdown(stop_event, context)
                    return
                if stop_event.wait(timeout=step) or self._stop_event.is_set():
                    raise BridgeShutdownError(f"MQ bridge shutdown requested while {context}.")
        elif self._stop_event.wait(timeout=remaining):
            raise BridgeShutdownError(f"MQ bridge shutdown requested while {context}.")

    def _process_resource_upload(
        self,
        cmd: dict[str, Any],
        *,
        emit: Callable[[str, dict[str, Any]], None],
        stop_event: threading.Event | None = None,
    ) -> None:
        payload = cmd["payload"]
        file_name = str(payload.get("fileName") or "").strip()
        source_kind = source_kind_for_filename(file_name)
        resource_id = str(payload.get("resourceId") or cmd["task_id"]).strip()
        if source_kind is None:
            emit(
                "kw.event.resource.synced",
                build_resource_sync_failed_event(
                    command_message_id=cmd["message_id"],
                    trace_id=cmd["trace_id"],
                    resource_id=resource_id,
                    space_id=cmd["space_id"],
                    kw_source_id=None,
                    error_code="UNSUPPORTED_FILE_FORMAT",
                    error_message="当前知识引擎无法索引此文件格式。",
                    retryable=False,
                ),
            )
            return
        is_zip_archive = Path(file_name).suffix.lower() == ".zip"
        if (
            not self.ks_internal_api_url
            or not self.ks_internal_sync_token
            or self.sync_staging_root is None
        ):
            raise ResourceSyncConfigurationError(
                "Resource sync is not configured: KW_KS_INTERNAL_API_URL, "
                "KW_KS_INTERNAL_SYNC_TOKEN, and KW_SYNC_STAGING_ROOT must all be set."
            )
        payload_ref = str(cmd.get("payload_ref") or "").strip()
        fetch_url = _validate_internal_payload_ref(self.ks_internal_api_url, payload_ref)
        expected_sha256 = str(payload.get("checksumSha256") or "").strip().lower()
        version_id = str(payload.get("versionId") or cmd["message_id"]).strip()
        knowledge_base_id = str(payload.get("knowledgeBaseId") or "").strip() or None
        display_name = str(payload.get("displayName") or file_name).strip()[:120]
        is_web_page = payload.get("resourceType") == "WEB_PAGE"
        safe_corpus = str(UUID(cmd["corpus_id"]))
        existing_kw_ids = self.source_map.source_ids_for_resource(
            corpus_id=safe_corpus,
            resource_id=resource_id,
        )
        known_kw_source_id: str | None = existing_kw_ids[0] if existing_kw_ids else None

        def _emit_sync_failed(
            *,
            kw_source_id: str | None,
            error_code: str,
            error_message: str,
            retryable: bool,
        ) -> None:
            emit(
                "kw.event.resource.synced",
                build_resource_sync_failed_event(
                    command_message_id=cmd["message_id"],
                    trace_id=cmd["trace_id"],
                    resource_id=resource_id,
                    space_id=cmd["space_id"],
                    kw_source_id=kw_source_id or known_kw_source_id,
                    error_code=error_code,
                    error_message=error_message,
                    retryable=retryable,
                ),
            )

        content_chunks = bytearray()
        try:
            if httpx.get is _REAL_HTTPX_GET:
                with (
                    httpx.Client(
                        timeout=30.0,
                        follow_redirects=False,
                        trust_env=False,
                    ) as fetch_client,
                    fetch_client.stream(
                        "GET",
                        fetch_url,
                        headers={"X-KS-Internal-Token": self.ks_internal_sync_token},
                    ) as response,
                ):
                    if response.status_code in {404, 410}:
                        print(
                            f"[mq-bridge] skipping sync for deleted/missing resource={resource_id} "
                            f"version={version_id} (HTTP {response.status_code})",
                            file=sys.stderr,
                            flush=True,
                        )
                        return
                    response.raise_for_status()
                    for chunk in response.iter_bytes(65_536):
                        if len(content_chunks) + len(chunk) > MAX_INTERNAL_FETCH_BYTES:
                            raise ValueError("Synced resource exceeds maximum transfer size")
                        content_chunks.extend(chunk)
                content_bytes = bytes(content_chunks)
            else:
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
                if len(response.content) > MAX_INTERNAL_FETCH_BYTES:
                    raise ValueError("Synced resource exceeds maximum transfer size")
                content_bytes = response.content
        except httpx.HTTPError as exc:
            if is_web_page or is_zip_archive:
                _emit_sync_failed(
                    kw_source_id=known_kw_source_id,
                    error_code="SYNC_FETCH_FAILED",
                    error_message=f"读取资料时连接中断（{exc.__class__.__name__}），请重试。",
                    retryable=True,
                )
                return
            raise ResourceSyncError(
                f"Failed to fetch resource {resource_id} from internal endpoint: "
                f"{exc.__class__.__name__}"
            ) from exc
        actual_sha256 = hashlib.sha256(content_bytes).hexdigest().lower()
        if expected_sha256 and actual_sha256 != expected_sha256:
            if is_web_page or is_zip_archive:
                _emit_sync_failed(
                    kw_source_id=known_kw_source_id,
                    error_code="SYNC_CHECKSUM_MISMATCH",
                    error_message="同步资料内容校验失败，请重新提交资料。",
                    retryable=True,
                )
                return
            raise ResourceSyncError(f"Checksum mismatch for synced resource {resource_id}")

        root = self.sync_staging_root.resolve()
        safe_res = sanitize_staged_filename(resource_id, "resource")
        safe_kind = "zip" if is_zip_archive else sanitize_staged_filename(source_kind, "source")
        # Keep a stable per-(corpus, resource, source_kind) directory so appending new versions
        # to the same KnowSphere resource updates the same KW Source and preserves sequential
        # SourceRevision history across versions.
        stage_dir = (root / safe_corpus / safe_res / safe_kind).resolve()
        if root not in stage_dir.parents:
            raise ValueError("Staged path escaped KW_SYNC_STAGING_ROOT")
        stage_dir.mkdir(parents=True, exist_ok=True)
        if is_zip_archive:
            try:
                _stage_zip_upload(content_bytes, stage_dir)
            except (OSError, ValueError, RuntimeError, zipfile.BadZipFile) as exc:
                _emit_sync_failed(
                    kw_source_id=known_kw_source_id,
                    error_code="ZIP_INDEXING_FAILED",
                    error_message=f"无法索引 ZIP 文件：{exc}",
                    retryable=False,
                )
                return
        else:
            staged_file = stage_dir / staged_upload_filename(file_name)
            legacy_file = stage_dir / sanitize_staged_filename(file_name, "document.md")
            if (
                legacy_file != staged_file
                and legacy_file.is_file()
                and legacy_file.read_bytes() == content_bytes
            ):
                # Move the old copy out of the manifest without deleting unrelated files.
                legacy_file.replace(staged_file)
            elif (
                not staged_file.is_file()
                or hashlib.sha256(staged_file.read_bytes()).hexdigest().lower() != actual_sha256
            ):
                staged_file.write_bytes(content_bytes)
            for existing_entry in list(stage_dir.iterdir()):
                if existing_entry == staged_file:
                    continue
                if existing_entry.is_dir():
                    shutil.rmtree(existing_entry)
                else:
                    existing_entry.unlink()

        kw_source_id: str | None = known_kw_source_id
        try:
            registered = self.api.register_source(
                path=str(stage_dir),
                kind=source_kind,
                display_name=display_name,
                corpus_id=safe_corpus,
            )
            kw_source_id = str(registered["id"])
            ingest_kwargs: dict[str, Any] = {
                "source_id": kw_source_id,
                "idempotency_key": f"ks-sync:{cmd['message_id']}",
                "retry_failed": True,
            }
            if _supports_kwarg(self.api.submit_ingestion, "corpus_id"):
                ingest_kwargs["corpus_id"] = safe_corpus
            job = self.api.submit_ingestion(**ingest_kwargs)
            job_id = str(job["job_id"])
            syncing_emitted = False

            def _notify_syncing() -> None:
                nonlocal syncing_emitted
                if syncing_emitted:
                    return
                syncing_emitted = True
                emit(
                    "kw.event.resource.synced",
                    build_resource_syncing_event(
                        command_message_id=cmd["message_id"],
                        trace_id=cmd["trace_id"],
                        resource_id=resource_id,
                        space_id=cmd["space_id"],
                        kw_source_id=kw_source_id,
                    ),
                )

            if str(job.get("state") or "") == "running":
                _notify_syncing()
            final_state = self._poll_job(
                job_id,
                corpus_id=safe_corpus,
                on_running=_notify_syncing,
                stop_event=stop_event,
            )
        except ApiError as exc:
            if is_web_page or is_zip_archive:
                _emit_sync_failed(
                    kw_source_id=kw_source_id,
                    error_code=exc.code or "SYNC_INTERRUPTED",
                    error_message=exc.message or "索引同步中途失败，请点击重新导入重试。",
                    retryable=exc.status_code >= 500 or exc.status_code == 0,
                )
                return
            raise
        final_job_state = str(final_state.get("state") or "")
        if final_job_state in {"queued", "running"}:
            raise JobStillRunningError(
                f"KW ingestion job {job_id} for resource {resource_id} "
                f"is still {final_job_state} after poll budget",
                job_id=job_id,
                state=final_job_state,
            )
        if final_job_state == "failed" and (is_web_page or is_zip_archive):
            result = final_state.get("result")
            error = result.get("error") if isinstance(result, dict) else None
            details = error if isinstance(error, dict) else {}
            _emit_sync_failed(
                kw_source_id=kw_source_id,
                error_code=str(details.get("code") or "INGESTION_FAILED"),
                error_message=str(details.get("message") or "无法建立资料索引，请检查正文后重试。"),
                retryable=bool(details.get("retryable")),
            )
            return
        if final_job_state != "succeeded":
            if is_web_page or is_zip_archive:
                _emit_sync_failed(
                    kw_source_id=kw_source_id,
                    error_code="SYNC_INTERRUPTED",
                    error_message=f"索引任务未完成（状态：{final_job_state or 'unknown'}），请点击重新导入重试。",
                    retryable=True,
                )
                return
            raise ResourceSyncError(
                f"KW ingestion job {job_id} for resource {resource_id} "
                f"did not succeed: {final_job_state or None}"
            )
        raw_result = final_state.get("result")
        kw_revision_id = (
            str(raw_result.get("revision_id") or "").strip() or None
            if isinstance(raw_result, dict)
            else None
        )
        superseded_ids = [
            old_id
            for old_id in self.source_map.source_ids_for_resource(
                corpus_id=safe_corpus,
                resource_id=resource_id,
            )
            if old_id != kw_source_id
        ]
        self.source_map.record(
            kw_source_id,
            corpus_id=safe_corpus,
            knowledge_base_id=knowledge_base_id,
            resource_id=resource_id,
            version_id=version_id,
            revision_id=kw_revision_id,
            display_name=display_name,
            file_name=file_name,
            origin_type="local",
        )
        if superseded_ids:
            self.source_map.remove_sources(superseded_ids)
            for old_id in superseded_ids:
                with suppress(ApiError):
                    sup_del_kwargs: dict[str, Any] = {
                        "source_id": old_id,
                        "idempotency_key": f"ks-supersede:{cmd['message_id']}:{old_id}",
                        "retry_failed": True,
                    }
                    if _supports_kwarg(self.api.delete_source, "corpus_id"):
                        sup_del_kwargs["corpus_id"] = safe_corpus
                    self.api.delete_source(**sup_del_kwargs)
        emit(
            "kw.event.resource.synced",
            build_resource_synced_event(
                command_message_id=cmd["message_id"],
                trace_id=cmd["trace_id"],
                resource_id=resource_id,
                space_id=cmd["space_id"],
                kw_source_id=kw_source_id,
                commit_sha=None,
                revision_id=kw_revision_id,
            ),
        )

    def _poll_job(
        self,
        job_id: str,
        *,
        corpus_id: str | None = None,
        min_timeout_seconds: float | None = None,
        allow_active_extensions: bool = True,
        on_running: Callable[[], None] | None = None,
        stop_event: threading.Event | None = None,
    ) -> dict[str, Any]:
        base_timeout = (
            max(self.mutation_poll_timeout_seconds, float(min_timeout_seconds))
            if min_timeout_seconds is not None
            else self.mutation_poll_timeout_seconds
        )
        started = time.monotonic()
        deadline = started + max(0.0, base_timeout)
        extensions_used = 0
        running_notified = False
        final_state: dict[str, Any] = {}
        while True:
            self._raise_if_shutdown(stop_event, f"polling job {job_id}")
            try:
                if corpus_id is not None and _supports_kwarg(self.api.get_job, "corpus_id"):
                    final_state = self.api.get_job(job_id, corpus_id=corpus_id)
                else:
                    final_state = self.api.get_job(job_id)
            except ApiError as exc:
                self._raise_if_shutdown(stop_event, f"polling job {job_id}")
                if exc.status_code == 0 and time.monotonic() < deadline:
                    self._wait_or_shutdown(
                        min(1.0, max(self.job_poll_interval_seconds, 0.05)),
                        stop_event,
                        f"retrying job poll {job_id}",
                    )
                    continue
                raise
            except RuntimeError as exc:
                if self._is_shutdown(stop_event):
                    raise BridgeShutdownError(
                        f"MQ bridge shutdown interrupted job poll {job_id}: {exc}"
                    ) from exc
                raise
            state = str(final_state.get("state") or "")
            if state == "running" and on_running is not None and not running_notified:
                running_notified = True
                on_running()
            if state in {"succeeded", "failed"}:
                break
            now = time.monotonic()
            if now >= deadline:
                if (
                    allow_active_extensions
                    and state in {"queued", "running"}
                    and extensions_used < self.max_running_extensions
                    and self.job_poll_extension_seconds > 0.0
                ):
                    extensions_used += 1
                    elapsed = int(now - started)
                    print(
                        f"[mq-bridge] job {job_id} still {state} after {elapsed}s; "
                        f"extending wait ({extensions_used}/{self.max_running_extensions})",
                        file=sys.stderr,
                        flush=True,
                    )
                    deadline = now + self.job_poll_extension_seconds
                else:
                    break
            self._wait_or_shutdown(
                self.job_poll_interval_seconds,
                stop_event,
                f"polling job {job_id}",
            )
        return final_state

    def _lookup_latest_revision_id(self, *, kw_source_id: str, corpus_id: str) -> str | None:
        try:
            rev_payload = self.api.list_revisions(
                source_id=kw_source_id,
                corpus_id=corpus_id,
                limit=1,
            )
        except ApiError:
            return None
        current = rev_payload.get("current_revision_id")
        if isinstance(current, str) and current.strip():
            return current.strip()
        revisions = rev_payload.get("revisions")
        if isinstance(revisions, list) and revisions and isinstance(revisions[0], dict):
            first_id = revisions[0].get("revision_id")
            if isinstance(first_id, str) and first_id.strip():
                return first_id.strip()
        return None

    def _process_git_repository_sync(
        self,
        cmd: dict[str, Any],
        *,
        emit: Callable[[str, dict[str, Any]], None],
        stop_event: threading.Event | None = None,
    ) -> None:
        payload = cmd["payload"]
        repo_url = str(payload.get("repoUrl") or payload.get("repo_url") or "").strip()
        if not repo_url:
            raise ValueError("GIT_REPOSITORY_SYNC payload missing required repoUrl")
        resource_id = str(payload.get("resourceId") or cmd["task_id"]).strip()
        knowledge_base_id = str(payload.get("knowledgeBaseId") or "").strip() or None
        display_name = str(payload.get("displayName") or "").strip()[:120] or None
        ref_kind_raw = str(payload.get("refKind") or payload.get("ref_kind") or "").strip() or None
        ref_name = str(payload.get("refName") or payload.get("ref_name") or "").strip() or None
        kind = str(payload.get("kind") or "python_repo").strip() or "python_repo"
        is_private = bool(payload.get("isPrivate", payload.get("is_private", False)))
        strict = bool(payload.get("strict", False))
        safe_corpus = str(UUID(cmd["corpus_id"]))

        kw_source_id: str | None = None
        try:
            res = self.api.register_github_source(
                repo_url=repo_url,
                ref_kind=ref_kind_raw,
                ref_name=ref_name,
                kind=kind,
                display_name=display_name,
                is_private=is_private,
                ingest_immediately=True,
                corpus_id=safe_corpus,
                idempotency_key=f"ks-git-sync:{cmd['message_id']}",
                strict=strict,
                retry_failed=True,
            )
            raw_source = res.get("source")
            source_obj: dict[str, Any] = raw_source if isinstance(raw_source, dict) else {}
            raw_sync = res.get("sync")
            sync_obj: dict[str, Any] = raw_sync if isinstance(raw_sync, dict) else {}
            kw_source_id = str(source_obj.get("id") or "").strip()
            if not kw_source_id:
                raise ResourceSyncError("KW /v1/sources/github response missing source.id")
            commit_sha = str(sync_obj.get("commit_sha") or "").strip() or None
            job = res.get("job")
            if isinstance(job, dict) and job.get("job_id"):
                git_job_id = str(job["job_id"])
                syncing_emitted = False

                def _notify_git_syncing() -> None:
                    nonlocal syncing_emitted
                    if syncing_emitted:
                        return
                    syncing_emitted = True
                    emit(
                        "kw.event.resource.synced",
                        build_resource_syncing_event(
                            command_message_id=cmd["message_id"],
                            trace_id=cmd["trace_id"],
                            resource_id=resource_id,
                            space_id=cmd["space_id"],
                            kw_source_id=kw_source_id,
                        ),
                    )

                if str(job.get("state") or "") == "running":
                    _notify_git_syncing()
                final_state = self._poll_job(
                    git_job_id,
                    corpus_id=safe_corpus,
                    on_running=_notify_git_syncing,
                    stop_event=stop_event,
                )
                final_job_state = str(final_state.get("state") or "")
                if final_job_state in {"queued", "running"}:
                    raise JobStillRunningError(
                        f"KW GitHub sync job {git_job_id} for resource {resource_id} "
                        f"is still {final_job_state} after poll budget",
                        job_id=git_job_id,
                        state=final_job_state,
                    )
                if final_job_state != "succeeded":
                    err_info = (
                        final_state.get("result", {}).get("error")
                        if isinstance(final_state.get("result"), dict)
                        else None
                    )
                    err_code = (
                        str(err_info.get("code") or "INGESTION_FAILED")
                        if isinstance(err_info, dict)
                        else "INGESTION_FAILED"
                    )
                    err_msg = (
                        str(
                            err_info.get("message")
                            or f"GitHub ingestion job ended in state={final_state.get('state')}"
                        )
                        if isinstance(err_info, dict)
                        else f"GitHub ingestion job ended in state={final_state.get('state')}"
                    )
                    retryable = (
                        bool(err_info.get("retryable", False))
                        if isinstance(err_info, dict)
                        else False
                    )
                    emit(
                        "kw.event.resource.synced",
                        build_resource_sync_failed_event(
                            command_message_id=cmd["message_id"],
                            trace_id=cmd["trace_id"],
                            resource_id=resource_id,
                            space_id=cmd["space_id"],
                            kw_source_id=kw_source_id,
                            error_code=err_code,
                            error_message=err_msg,
                            retryable=retryable,
                        ),
                    )
                    return

            self.source_map.record(
                kw_source_id,
                corpus_id=safe_corpus,
                knowledge_base_id=knowledge_base_id,
                resource_id=resource_id,
                version_id=None,
                display_name=display_name or str(source_obj.get("display_name") or ""),
                file_name=None,
                origin_type="github",
                repo_url=repo_url,
            )
            revision_id = self._lookup_latest_revision_id(
                kw_source_id=kw_source_id,
                corpus_id=safe_corpus,
            )
            emit(
                "kw.event.resource.synced",
                build_resource_synced_event(
                    command_message_id=cmd["message_id"],
                    trace_id=cmd["trace_id"],
                    resource_id=resource_id,
                    space_id=cmd["space_id"],
                    kw_source_id=kw_source_id,
                    commit_sha=commit_sha,
                    revision_id=revision_id,
                ),
            )
        except ApiError as exc:
            emit(
                "kw.event.resource.synced",
                build_resource_sync_failed_event(
                    command_message_id=cmd["message_id"],
                    trace_id=cmd["trace_id"],
                    resource_id=resource_id,
                    space_id=cmd["space_id"],
                    kw_source_id=kw_source_id,
                    error_code=exc.code,
                    error_message=exc.message,
                    retryable=exc.status_code >= 500 or exc.status_code == 0,
                ),
            )

    def _process_git_repository_refresh(
        self,
        cmd: dict[str, Any],
        *,
        emit: Callable[[str, dict[str, Any]], None],
        stop_event: threading.Event | None = None,
    ) -> None:
        payload = cmd["payload"]
        resource_id = str(payload.get("resourceId") or cmd["task_id"]).strip()
        knowledge_base_id = str(payload.get("knowledgeBaseId") or "").strip() or None
        display_name = str(payload.get("displayName") or "").strip()[:120] or None
        repo_url = str(payload.get("repoUrl") or payload.get("repo_url") or "").strip() or None
        ref_kind_raw = str(payload.get("refKind") or payload.get("ref_kind") or "").strip() or None
        ref_name = str(payload.get("refName") or payload.get("ref_name") or "").strip() or None
        strict = bool(payload.get("strict", False))
        retry_failed = bool(payload.get("retryFailed", payload.get("retry_failed", False)))
        safe_corpus = str(UUID(cmd["corpus_id"]))

        kw_source_id = (
            str(payload.get("kwSourceId") or payload.get("kw_source_id") or "").strip() or None
        )
        if kw_source_id is None:
            mapped = self.source_map.source_ids_for_resource(
                corpus_id=safe_corpus,
                resource_id=resource_id,
            )
            if mapped:
                kw_source_id = mapped[0]
        if kw_source_id is None:
            if repo_url:
                self._process_git_repository_sync(cmd, emit=emit, stop_event=stop_event)
                return
            emit(
                "kw.event.resource.synced",
                build_resource_sync_failed_event(
                    command_message_id=cmd["message_id"],
                    trace_id=cmd["trace_id"],
                    resource_id=resource_id,
                    space_id=cmd["space_id"],
                    kw_source_id=None,
                    error_code="MISSING_REFERENCE",
                    error_message="GitHub repository has not been synced to KnowledgeWeaver yet.",
                    retryable=False,
                ),
            )
            return

        try:
            ref_res = self.api.refresh_source(
                source_id=kw_source_id,
                corpus_id=safe_corpus,
                ref_kind=ref_kind_raw,
                ref_name=ref_name,
                idempotency_key=f"ks-git-refresh:{cmd['message_id']}",
                strict=strict,
                retry_failed=retry_failed,
            )
            commit_sha = str(ref_res.get("commit_sha") or "").strip() or None
            job = ref_res.get("job")
            if isinstance(job, dict) and job.get("job_id"):
                refresh_job_id = str(job["job_id"])
                syncing_emitted = False

                def _notify_refresh_syncing() -> None:
                    nonlocal syncing_emitted
                    if syncing_emitted:
                        return
                    syncing_emitted = True
                    emit(
                        "kw.event.resource.synced",
                        build_resource_syncing_event(
                            command_message_id=cmd["message_id"],
                            trace_id=cmd["trace_id"],
                            resource_id=resource_id,
                            space_id=cmd["space_id"],
                            kw_source_id=kw_source_id,
                        ),
                    )

                if str(job.get("state") or "") == "running":
                    _notify_refresh_syncing()
                final_state = self._poll_job(
                    refresh_job_id,
                    corpus_id=safe_corpus,
                    on_running=_notify_refresh_syncing,
                    stop_event=stop_event,
                )
                final_job_state = str(final_state.get("state") or "")
                if final_job_state in {"queued", "running"}:
                    raise JobStillRunningError(
                        f"KW GitHub refresh job {refresh_job_id} for resource {resource_id} "
                        f"is still {final_job_state} after poll budget",
                        job_id=refresh_job_id,
                        state=final_job_state,
                    )
                if final_job_state != "succeeded":
                    err_info = (
                        final_state.get("result", {}).get("error")
                        if isinstance(final_state.get("result"), dict)
                        else None
                    )
                    err_code = (
                        str(err_info.get("code") or "INGESTION_FAILED")
                        if isinstance(err_info, dict)
                        else "INGESTION_FAILED"
                    )
                    err_msg = (
                        str(
                            err_info.get("message")
                            or f"GitHub refresh job ended in state={final_state.get('state')}"
                        )
                        if isinstance(err_info, dict)
                        else f"GitHub refresh job ended in state={final_state.get('state')}"
                    )
                    retryable = (
                        bool(err_info.get("retryable", False))
                        if isinstance(err_info, dict)
                        else False
                    )
                    emit(
                        "kw.event.resource.synced",
                        build_resource_sync_failed_event(
                            command_message_id=cmd["message_id"],
                            trace_id=cmd["trace_id"],
                            resource_id=resource_id,
                            space_id=cmd["space_id"],
                            kw_source_id=kw_source_id,
                            error_code=err_code,
                            error_message=err_msg,
                            retryable=retryable,
                        ),
                    )
                    return

            existing_meta = self.source_map.lookup(kw_source_id) or {}
            self.source_map.record(
                kw_source_id,
                corpus_id=safe_corpus,
                knowledge_base_id=knowledge_base_id or existing_meta.get("knowledge_base_id"),
                resource_id=resource_id,
                version_id=None,
                display_name=display_name or existing_meta.get("display_name"),
                file_name=None,
                origin_type="github",
                repo_url=repo_url or existing_meta.get("repo_url"),
            )
            revision_id = self._lookup_latest_revision_id(
                kw_source_id=kw_source_id,
                corpus_id=safe_corpus,
            )
            emit(
                "kw.event.resource.synced",
                build_resource_synced_event(
                    command_message_id=cmd["message_id"],
                    trace_id=cmd["trace_id"],
                    resource_id=resource_id,
                    space_id=cmd["space_id"],
                    kw_source_id=kw_source_id,
                    commit_sha=commit_sha,
                    revision_id=revision_id,
                ),
            )
        except ApiError as exc:
            emit(
                "kw.event.resource.synced",
                build_resource_sync_failed_event(
                    command_message_id=cmd["message_id"],
                    trace_id=cmd["trace_id"],
                    resource_id=resource_id,
                    space_id=cmd["space_id"],
                    kw_source_id=kw_source_id,
                    error_code=exc.code,
                    error_message=exc.message,
                    retryable=exc.status_code >= 500 or exc.status_code == 0,
                ),
            )

    def _process_resource_delete(
        self,
        cmd: dict[str, Any],
        *,
        stop_event: threading.Event | None = None,
    ) -> None:
        payload = cmd["payload"]
        resource_id = str(payload.get("resourceId") or cmd["task_id"]).strip()
        if not resource_id:
            return
        safe_corpus = str(UUID(cmd["corpus_id"]))
        kw_source_ids = list(
            self.source_map.source_ids_for_resource(
                corpus_id=safe_corpus,
                resource_id=resource_id,
            )
        )
        explicit_kw_id = str(payload.get("kwSourceId") or payload.get("kw_source_id") or "").strip()
        if explicit_kw_id and explicit_kw_id not in kw_source_ids:
            kw_source_ids.append(explicit_kw_id)

        for kw_source_id in kw_source_ids:
            try:
                del_kwargs: dict[str, Any] = {
                    "source_id": kw_source_id,
                    "idempotency_key": f"ks-delete:{cmd['message_id']}:{kw_source_id}",
                    "retry_failed": True,
                }
                if _supports_kwarg(self.api.delete_source, "corpus_id"):
                    del_kwargs["corpus_id"] = safe_corpus
                job = self.api.delete_source(**del_kwargs)
            except ApiError as exc:
                if exc.status_code == 404 or exc.code == "MISSING_REFERENCE":
                    self.source_map.remove_sources([kw_source_id])
                    continue
                raise ResourceSyncError(
                    f"Failed to submit KW source delete for {kw_source_id} "
                    f"(resource={resource_id}): {exc}"
                ) from exc
            job_id = str(job["job_id"])
            final_state = self._poll_job(job_id, corpus_id=safe_corpus, stop_event=stop_event)
            final_job_state = str(final_state.get("state") or "")
            if final_job_state in {"queued", "running"}:
                raise JobStillRunningError(
                    f"KW delete job {job_id} for source {kw_source_id} "
                    f"is still {final_job_state} after poll budget",
                    job_id=job_id,
                    state=final_job_state,
                )
            if final_job_state != "succeeded":
                raise ResourceSyncError(
                    f"KW delete job {job_id} for source {kw_source_id} "
                    f"did not succeed: {final_job_state or None}"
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
        stop_event: threading.Event | None = None,
    ) -> list[tuple[str, dict[str, Any]]]:
        """Execute a single command envelope and return [(routing_key, event_dict), ...]."""
        self._raise_if_shutdown(stop_event, "starting command")
        cmd = parse_command_envelope(raw_body)
        events: list[tuple[str, dict[str, Any]]] = []

        def _emit(routing_key: str, evt: dict[str, Any]) -> None:
            events.append((routing_key, evt))
            if on_event is not None:
                on_event(routing_key, evt)

        if cmd["logical_type"] == "RESOURCE_UPLOADED":
            self._process_resource_upload(cmd, emit=_emit, stop_event=stop_event)
            return events
        if cmd["logical_type"] == "GIT_REPOSITORY_SYNC":
            self._process_git_repository_sync(cmd, emit=_emit, stop_event=stop_event)
            return events
        if cmd["logical_type"] == "GIT_REPOSITORY_REFRESH":
            self._process_git_repository_refresh(cmd, emit=_emit, stop_event=stop_event)
            return events
        if cmd["logical_type"] == "RESOURCE_DELETED":
            self._process_resource_delete(cmd, stop_event=stop_event)
            return events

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

        explicit_source_ids = (
            payload.get("sourceIds") if "sourceIds" in payload else payload.get("source_ids")
        )
        extra_kw_source_ids = _extract_optional_string_list(payload, "kwSourceIds", "kw_source_ids")
        payload_source_meta = _extract_source_metadata_by_kw_id(payload)
        source_ids: list[str] | None = None
        if explicit_source_ids is not None:
            if (
                not isinstance(explicit_source_ids, list)
                or not explicit_source_ids
                or not all(isinstance(s, str) and s.strip() for s in explicit_source_ids)
            ):
                raise ValueError("sourceIds must be a non-empty list of strings when provided")
            source_ids = sorted({*(s.strip() for s in explicit_source_ids), *extra_kw_source_ids})
        if source_ids is None:
            requested_kb_ids = extract_knowledge_base_ids(payload, require_present=True)
            if requested_kb_ids:
                has_active_resource_scope = (
                    payload.get("activeResourceIds") is not None
                    or payload.get("active_resource_ids") is not None
                )
                require_active_scope = bool(
                    payload.get("requireActiveResourceScope")
                    or payload.get("require_active_resource_scope")
                )
                if require_active_scope and not has_active_resource_scope:
                    _emit(
                        "kw.event.task.failed",
                        build_failed_event(
                            task_id=cmd["task_id"],
                            trace_id=cmd["trace_id"],
                            command_message_id=cmd["message_id"],
                            error_code="SCOPE_UNAVAILABLE",
                            error_message=(
                                "Active resource scope was not provided for this task; "
                                "refusing to fall back to cached source mappings."
                            ),
                            retryable=True,
                        ),
                    )
                    return events
                allowed_resource_ids: set[str] | None = None
                if has_active_resource_scope:
                    raw_active_resources = _extract_optional_string_list(
                        payload, "activeResourceIds", "active_resource_ids"
                    )
                    allowed_resource_ids = {
                        rid
                        for rid in (
                            _normalize_optional_uuid(item) for item in raw_active_resources
                        )
                        if rid
                    }
                mapped_source_ids = self.source_map.source_ids_for_kbs(
                    corpus_id=cmd["corpus_id"],
                    knowledge_base_ids=requested_kb_ids,
                    allowed_resource_ids=allowed_resource_ids,
                )
                combined_source_ids = sorted({*mapped_source_ids, *extra_kw_source_ids})
                if not combined_source_ids:
                    _emit("kw.event.task.running", running_event)
                    _emit(
                        "kw.event.task.completed",
                        {
                            "messageId": f"kw-evt:{cmd['message_id']}:completed",
                            "taskId": cmd["task_id"],
                            "kind": "COMPLETED",
                            "traceId": cmd["trace_id"],
                            "resultDraft": {
                                "id": str(
                                    uuid5(
                                        NAMESPACE_URL,
                                        f"kw:result:{cmd['task_id']}:{cmd['message_id']}",
                                    )
                                ),
                                "resultType": "ANSWER_SUMMARY",
                                "title": "KnowledgeWeaver Investigation",
                                "summary": (
                                    "No indexed sources are synced for the selected "
                                    "knowledge base(s)."
                                ),
                                "statusDetail": "INSUFFICIENT",
                                "unansweredItems": [query],
                                "references": [],
                                "toolTraces": [],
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
                source_ids = combined_source_ids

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

        scope_changed = bool(payload.get("scopeChanged") or payload.get("scope_changed"))
        submit_kwargs: dict[str, Any] = {
            "query": query,
            "corpus_id": cmd["corpus_id"],
            "source_ids": source_ids,
            "max_steps": max(1, min(6, max_steps)),
            "idempotency_key": f"mq:{cmd['message_id']}",
            "conversation_history": conversation_history,
            "conversation_summary": conversation_summary,
            "previous_conversation_summary": previous_conversation_summary,
            "turns_to_compress": turns_to_compress,
        }
        if scope_changed:
            submit_kwargs["scope_changed"] = True
        try:
            submitted = self.api.submit_investigation(**submit_kwargs)
            _emit("kw.event.task.running", running_event)
            run_id = str(submitted["run_id"])
            deadline = time.monotonic() + self.poll_timeout_seconds
            inv_state: dict[str, Any] = {}
            while time.monotonic() < deadline:
                self._raise_if_shutdown(stop_event, f"polling investigation {run_id}")
                try:
                    if _supports_kwarg(self.api.get_investigation, "corpus_id"):
                        inv_state = self.api.get_investigation(run_id, corpus_id=cmd["corpus_id"])
                    else:
                        inv_state = self.api.get_investigation(run_id)
                except ApiError as exc:
                    self._raise_if_shutdown(stop_event, f"polling investigation {run_id}")
                    if exc.status_code == 0 and time.monotonic() < deadline:
                        self._wait_or_shutdown(
                            1.0, stop_event, f"retrying investigation poll {run_id}"
                        )
                        continue
                    raise
                except RuntimeError as exc:
                    if self._is_shutdown(stop_event):
                        raise BridgeShutdownError(
                            f"MQ bridge shutdown interrupted investigation poll {run_id}: {exc}"
                        ) from exc
                    raise
                if inv_state.get("state") in {"succeeded", "failed"}:
                    break
                self._wait_or_shutdown(0.5, stop_event, f"polling investigation {run_id}")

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
            source_metadata_by_id: dict[str, dict[str, Any]] = dict(payload_source_meta)
            if gen_id:
                for claim in answer.get("claims") or []:
                    for ev_id in claim.get("evidence_ids") or []:
                        if ev_id not in evidences:
                            try:
                                ev_data = self.api.get_evidence(
                                    evidence_id=ev_id,
                                    generation_id=gen_id,
                                    corpus_id=cmd["corpus_id"],
                                    allow_historical=True,
                                )
                                evidences[ev_id] = ev_data
                                kw_src_id = str(ev_data.get("source_id") or "").strip()
                                if kw_src_id:
                                    meta = self.source_map.lookup(kw_src_id)
                                    if meta is not None:
                                        existing_meta = source_metadata_by_id.get(kw_src_id) or {}
                                        merged_meta = {**existing_meta, **meta}
                                        if not merged_meta.get("knowledge_base_id"):
                                            merged_meta["knowledge_base_id"] = existing_meta.get(
                                                "knowledge_base_id"
                                            )
                                        if not merged_meta.get("resource_id"):
                                            merged_meta["resource_id"] = existing_meta.get(
                                                "resource_id"
                                            )
                                        source_metadata_by_id[kw_src_id] = merged_meta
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


def _classify_command_lane(raw_body: bytes | str) -> tuple[str, str | None]:
    """Classify an AMQP command into ('task', None) or ('mutation', corpus_key)."""
    try:
        text = raw_body.decode("utf-8") if isinstance(raw_body, bytes) else raw_body
        parsed = json.loads(text)
    except (UnicodeDecodeError, json.JSONDecodeError):
        return ("task", None)
    if not isinstance(parsed, dict):
        return ("task", None)
    logical_type = str(parsed.get("logicalType") or "TASK_DISPATCHED").strip()
    if logical_type in _MUTATION_LOGICAL_TYPES:
        raw_space = str(parsed.get("spaceId") or "").strip()
        if raw_space:
            try:
                return ("mutation", corpus_id_for_space(raw_space))
            except ValueError:
                return ("mutation", "__default__")
        return ("mutation", "__default__")
    return ("task", None)


def _execute_delivery(
    *,
    bridge: KnowledgeWeaverMqBridge,
    connection: Any,
    channel: Any,
    delivery_tag: int,
    body: bytes,
    exchange: str,
    publish_properties_factory: Callable[[dict[str, Any]], Any],
    redelivered: bool = False,
    stop_event: threading.Event | None = None,
) -> None:
    """Process one AMQP delivery on a worker thread with thread-safe pika callbacks."""

    def _run_on_io_thread(
        fn: Callable[[], None], *, wait: bool = False, timeout: float = 30.0
    ) -> None:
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

    def _nack(*, requeue: bool = False) -> None:
        def _do_nack() -> None:
            if getattr(channel, "is_open", True):
                channel.basic_nack(delivery_tag=delivery_tag, requeue=requeue)

        _run_on_io_thread(_do_nack, wait=False)

    def _is_shutdown_active() -> bool:
        return (stop_event is not None and stop_event.is_set()) or bool(
            getattr(bridge, "is_shutting_down", False)
        )

    def _invoke_process_command() -> None:
        if stop_event is not None:
            if isinstance(bridge, KnowledgeWeaverMqBridge):
                bridge.process_command(body, on_event=_threadsafe_publish, stop_event=stop_event)
                return
            try:
                params = inspect.signature(bridge.process_command).parameters
            except (TypeError, ValueError):
                params = {}
            if "stop_event" in params or any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
            ):
                bridge.process_command(body, on_event=_threadsafe_publish, stop_event=stop_event)
                return
        bridge.process_command(body, on_event=_threadsafe_publish)

    try:
        _invoke_process_command()
        _ack()
    except BridgeShutdownError as exc:
        print(
            "[mq-bridge] delivery interrupted by graceful shutdown "
            f"(delivery_tag={delivery_tag}; left unacked for broker redelivery): {exc}",
            file=sys.stderr,
            flush=True,
        )
        return
    except JobStillRunningError as exc:
        if not redelivered:
            print(
                f"[mq-bridge] job {exc.job_id} still {exc.state}; requeuing idempotent "
                f"command instead of dead-lettering (delivery_tag={delivery_tag})",
                file=sys.stderr,
                flush=True,
            )
            _nack(requeue=True)
        else:
            print(
                f"[mq-bridge] redelivered command still waiting on job {exc.job_id} "
                f"({exc.state}); rejecting (nack -> DLQ): {exc}",
                file=sys.stderr,
                flush=True,
            )
            with suppress(Exception):
                cmd = parse_command_envelope(body)
                payload = cmd.get("payload") or {}
                logical_type = cmd.get("logical_type")
                file_name = str(payload.get("fileName") or "").strip().lower()
                should_notify_sync_failed = (
                    logical_type in {"GIT_REPOSITORY_SYNC", "GIT_REPOSITORY_REFRESH"}
                    or (
                        logical_type == "RESOURCE_UPLOADED"
                        and (payload.get("resourceType") == "WEB_PAGE" or file_name.endswith(".zip"))
                    )
                )
                if should_notify_sync_failed:
                    res_id = str(payload.get("resourceId") or cmd["task_id"]).strip()
                    known_ids = bridge.source_map.source_ids_for_resource(
                        corpus_id=str(UUID(cmd["corpus_id"])),
                        resource_id=res_id,
                    )
                    _threadsafe_publish(
                        "kw.event.resource.synced",
                        build_resource_sync_failed_event(
                            command_message_id=cmd["message_id"],
                            trace_id=cmd["trace_id"],
                            resource_id=res_id,
                            space_id=cmd["space_id"],
                            kw_source_id=known_ids[0] if known_ids else None,
                            error_code="SYNC_INTERRUPTED",
                            error_message="索引同步超时或中断，请点击重新导入重试。",
                            retryable=True,
                        ),
                    )
            _nack(requeue=False)
    except _REJECTABLE_COMMAND_ERRORS as exc:
        if _is_shutdown_active():
            print(
                "[mq-bridge] delivery stopped during graceful shutdown "
                f"(delivery_tag={delivery_tag}; left unacked for broker redelivery): "
                f"{exc.__class__.__name__}: {exc}",
                file=sys.stderr,
                flush=True,
            )
            return
        print(
            f"[mq-bridge] rejecting command (nack -> DLQ): {exc.__class__.__name__}: {exc}",
            file=sys.stderr,
            flush=True,
        )
        _nack(requeue=False)
    except Exception as exc:  # noqa: BLE001
        if _is_shutdown_active():
            print(
                "[mq-bridge] delivery stopped during graceful shutdown "
                f"(delivery_tag={delivery_tag}; left unacked for broker redelivery): "
                f"{exc.__class__.__name__}: {exc}",
                file=sys.stderr,
                flush=True,
            )
            return
        print(
            "[mq-bridge] unexpected command worker error (nack -> DLQ): "
            f"{exc.__class__.__name__}: {exc}",
            file=sys.stderr,
            flush=True,
        )
        _nack(requeue=False)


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
    redelivered: bool = False,
) -> threading.Thread:
    """Run process_command off the pika I/O thread so AMQP heartbeats stay alive."""

    def _worker() -> None:
        try:
            _execute_delivery(
                bridge=bridge,
                connection=connection,
                channel=channel,
                delivery_tag=delivery_tag,
                body=body,
                exchange=exchange,
                publish_properties_factory=publish_properties_factory,
                redelivered=redelivered,
            )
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


class _CommandDispatcher:
    """Multi-lane AMQP command dispatcher with dedicated Q&A and per-corpus FIFO mutation lanes."""

    def __init__(
        self,
        *,
        bridge: KnowledgeWeaverMqBridge,
        connection: Any,
        channel: Any,
        exchange: str,
        publish_properties_factory: Callable[[dict[str, Any]], Any],
        task_workers: int = DEFAULT_TASK_WORKERS,
        mutation_workers: int = DEFAULT_MUTATION_WORKERS,
    ) -> None:
        self._bridge = bridge
        self._connection = connection
        self._channel = channel
        self._exchange = exchange
        self._publish_properties_factory = publish_properties_factory
        self._task_executor = ThreadPoolExecutor(
            max_workers=max(1, task_workers),
            thread_name_prefix="kw-mq-task",
        )
        self._mutation_executor = ThreadPoolExecutor(
            max_workers=max(1, mutation_workers),
            thread_name_prefix="kw-mq-mut",
        )
        self._state_lock = threading.Lock()
        self._corpus_queues: dict[str, deque[tuple[Callable[[], None], Future[None]]]] = {}
        self._corpus_active: set[str] = set()
        self._inflight_futures: set[Future[None]] = set()
        self._closing = False
        self._stop_event = threading.Event()

    def _untrack_future(self, fut: Future[None]) -> None:
        with self._state_lock:
            self._inflight_futures.discard(fut)

    def _drain_corpus(self, corpus_key: str) -> None:
        try:
            while True:
                with self._state_lock:
                    queue = self._corpus_queues.get(corpus_key)
                    if not queue:
                        self._corpus_queues.pop(corpus_key, None)
                        self._corpus_active.discard(corpus_key)
                        return
                    work_fn, item_fut = queue.popleft()
                try:
                    work_fn()
                finally:
                    item_fut.set_result(None)
        except BaseException:
            with self._state_lock:
                self._corpus_active.discard(corpus_key)
            raise

    def dispatch(
        self,
        *,
        delivery_tag: int,
        body: bytes,
        redelivered: bool = False,
        channel: Any | None = None,
    ) -> Future[None]:
        """Dispatch one AMQP delivery to the task lane or per-corpus FIFO mutation lane."""
        delivery_channel = channel if channel is not None else self._channel

        def _work() -> None:
            _execute_delivery(
                bridge=self._bridge,
                connection=self._connection,
                channel=delivery_channel,
                delivery_tag=delivery_tag,
                body=body,
                exchange=self._exchange,
                publish_properties_factory=self._publish_properties_factory,
                redelivered=redelivered,
                stop_event=self._stop_event,
            )

        lane, corpus_key = _classify_command_lane(body)
        with self._state_lock:
            if self._closing:
                fut: Future[None] = Future()
                fut.set_result(None)
                return fut
            if lane == "task":
                fut = self._task_executor.submit(_work)
            else:
                key = corpus_key or "__default__"
                fut = Future()
                self._corpus_queues.setdefault(key, deque()).append((_work, fut))
                if key not in self._corpus_active:
                    self._corpus_active.add(key)
                    self._mutation_executor.submit(self._drain_corpus, key)
            self._inflight_futures.add(fut)

        # A Future already completed by a worker invokes this callback immediately.
        fut.add_done_callback(self._untrack_future)
        return fut

    def shutdown(self, *, timeout: float = 5.0) -> None:
        """Stop accepting new queued work, signal active polls to exit, drain workers, and pump pika I/O."""
        self._stop_event.set()
        with self._state_lock:
            self._closing = True
            dropped = [item_fut for queue in self._corpus_queues.values() for _, item_fut in queue]
            self._corpus_queues.clear()

        # Leave undispatched deliveries unacknowledged for RabbitMQ to redeliver.
        # Completing a Future runs its callbacks inline, including _untrack_future.
        for item_fut in dropped:
            item_fut.set_result(None)

        deadline = time.monotonic() + max(0.0, timeout)
        while time.monotonic() < deadline:
            with self._state_lock:
                pending = [f for f in self._inflight_futures if not f.done()]
            if not pending:
                break
            if (
                not getattr(self._connection, "is_closed", False)
                and getattr(self._connection, "is_open", False)
                and hasattr(self._connection, "process_data_events")
            ):
                with suppress(Exception):
                    self._connection.process_data_events(time_limit=0.1)
            else:
                time.sleep(0.05)

        self._task_executor.shutdown(wait=False, cancel_futures=True)
        self._mutation_executor.shutdown(wait=False, cancel_futures=True)


def run_mq_bridge(config: MqBridgeConfig) -> None:
    """Connect to RabbitMQ and consume KnowSphere commands with multi-lane concurrent workers."""
    import pika
    from pika.exceptions import AMQPError

    if not config.ks_internal_sync_token or not config.sync_staging_root:
        print(
            "[mq-bridge] WARNING: KW_KS_INTERNAL_SYNC_TOKEN or KW_SYNC_STAGING_ROOT is not "
            "configured; RESOURCE_UPLOADED commands will be rejected (nack -> DLQ) instead of "
            "silently acknowledged.",
            file=sys.stderr,
            flush=True,
        )

    api_client = KwApiClient(base_url=config.api_url, timeout=120.0)
    bridge = KnowledgeWeaverMqBridge(
        api_client,
        poll_timeout_seconds=config.poll_timeout_seconds,
        mutation_poll_timeout_seconds=config.mutation_poll_timeout_seconds,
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
        dispatcher: _CommandDispatcher | None = None
        try:
            params = pika.URLParameters(config.amqp_url)
            if params.heartbeat is None:
                params.heartbeat = 60
            if params.blocked_connection_timeout is None:
                params.blocked_connection_timeout = 300
            connection = pika.BlockingConnection(params)
            task_channel = connection.channel()
            task_channel.confirm_delivery()

            task_channel.exchange_declare(exchange=config.dlx, exchange_type="topic", durable=True)
            task_channel.queue_declare(queue=config.dlq, durable=True)
            task_channel.queue_bind(queue=config.dlq, exchange=config.dlx, routing_key="#")

            task_channel.exchange_declare(
                exchange=config.exchange, exchange_type="topic", durable=True
            )
            task_channel.queue_declare(
                queue=config.command_queue,
                durable=True,
                arguments={"x-dead-letter-exchange": config.dlx},
            )
            if config.command_binding != DEFAULT_LEGACY_COMMAND_BINDING:
                with suppress(AMQPError):
                    task_channel.queue_unbind(
                        queue=config.command_queue,
                        exchange=config.exchange,
                        routing_key=DEFAULT_LEGACY_COMMAND_BINDING,
                    )
            task_channel.queue_bind(
                queue=config.command_queue,
                exchange=config.exchange,
                routing_key=config.command_binding,
            )

            task_channel.queue_declare(
                queue=config.event_queue,
                durable=True,
                arguments={"x-dead-letter-exchange": config.dlx},
            )
            task_channel.queue_bind(
                queue=config.event_queue,
                exchange=config.exchange,
                routing_key=config.event_binding,
            )

            mutation_channel: Any | None = None
            separate_mutation_queue = bool(
                config.mutation_queue and config.mutation_queue != config.command_queue
            )
            if separate_mutation_queue:
                mutation_channel = connection.channel()
                mutation_channel.confirm_delivery()
                mutation_channel.queue_declare(
                    queue=config.mutation_queue,
                    durable=True,
                    arguments={"x-dead-letter-exchange": config.dlx},
                )
                mutation_channel.queue_bind(
                    queue=config.mutation_queue,
                    exchange=config.exchange,
                    routing_key=config.mutation_binding,
                )

            dispatcher = _CommandDispatcher(
                bridge=bridge,
                connection=connection,
                channel=task_channel,
                exchange=config.exchange,
                publish_properties_factory=_build_props,
                task_workers=config.task_workers,
                mutation_workers=config.mutation_workers,
            )

            def _on_message(ch: Any, method: Any, properties: Any, body: bytes) -> None:
                del properties
                assert dispatcher is not None
                dispatcher.dispatch(
                    delivery_tag=method.delivery_tag,
                    body=body,
                    redelivered=bool(getattr(method, "redelivered", False)),
                    channel=ch,
                )

            task_channel.basic_qos(prefetch_count=max(1, config.prefetch_count))
            task_channel.basic_consume(queue=config.command_queue, on_message_callback=_on_message)
            if mutation_channel is not None:
                mutation_channel.basic_qos(prefetch_count=max(1, config.mutation_prefetch_count))
                mutation_channel.basic_consume(
                    queue=config.mutation_queue, on_message_callback=_on_message
                )
            task_channel.start_consuming()
        finally:
            bridge.request_shutdown()
            if dispatcher is not None:
                dispatcher.shutdown(timeout=5.0)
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
                    "[mq-bridge] RabbitMQ connection interrupted "
                    f"({exc.__class__.__name__}: {exc}); "
                    f"reconnecting in {backoff_seconds:.0f}s...",
                    file=sys.stderr,
                    flush=True,
                )
                time.sleep(backoff_seconds)
                backoff_seconds = min(backoff_seconds * 2.0, 10.0)
    finally:
        api_client.close()
