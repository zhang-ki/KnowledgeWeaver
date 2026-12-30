"""Build kw-external-v1 event payloads independently of AMQP delivery."""

from __future__ import annotations

import math
from datetime import UTC, datetime
from typing import Any
from uuid import NAMESPACE_URL, uuid5

CONTRACT_VERSION = "kw-external-v1"


def _utc_now_iso() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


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


def _ranked_references(
    retrieval: Any, generation: str, reference_ids: dict[str, str]
) -> list[dict[str, Any]]:
    """Only project ranks for verified final citations. Never forward raw candidate text."""
    if not generation or not isinstance(retrieval, dict) or retrieval.get("generation_id") != generation:
        return []
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    hits = retrieval.get("hits")
    if not isinstance(hits, list):
        return []
    for hit in hits:
        if not isinstance(hit, dict) or type(hit.get("rank")) is not int or hit["rank"] < 1:
            continue
        channels: dict[str, int] = {}
        pending = hit.get("contributions")
        queue = list(pending[:24]) if isinstance(pending, list) else []
        for part in queue:
            if not isinstance(part, dict):
                continue
            children = part.get("sources")
            if isinstance(children, list) and len(queue) < 64:
                queue.extend(children[:64-len(queue)])
                continue
            name, pos = part.get("channel"), part.get("rank")
            if (isinstance(name, str) and name in {"bm25", "dense", "symbol", "entity"}
                    and type(pos) is int and 0 < pos <= 100):
                channels[name] = min(pos, channels.get(name, pos))
        score = hit.get("rerank_score")
        for key in ("evidence_ids", "neighbors"):
            ids = hit.get(key)
            if not isinstance(ids, list):
                continue
            for eid in ids:
                if not isinstance(eid, str) or eid in seen or eid not in reference_ids:
                    continue
                seen.add(eid)
                rows.append({
                    "referenceId": reference_ids[eid],
                    "rank": hit["rank"],
                    "neighbor": key == "neighbors",
                    "channels": channels,
                    "rerankScore": score if isinstance(score, float) and math.isfinite(score) else None,
                })
                if len(rows) == 10:
                    return rows
    return rows


def extract_tool_traces(
    trace: Any, *, generation: str = "", reference_ids: dict[str, str] | None = None
) -> list[dict[str, Any]]:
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
        ranked = _ranked_references(entry.get("retrieval"), generation, reference_ids or {})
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
                **({"retrievalCandidates": ranked} if ranked else {}),
            }
        )
    return items


def _clean_str_list(raw: Any, *, max_items: int, max_len: int) -> list[str]:
    if not isinstance(raw, list):
        return []
    cleaned: list[str] = []
    for item in raw:
        if isinstance(item, str) and item.strip():
            cleaned.append(item.strip()[:max_len])
            if len(cleaned) >= max_items:
                break
    return cleaned


def _optional_trimmed_str(raw: Any, *, max_len: int) -> str | None:
    if isinstance(raw, str) and raw.strip():
        return raw.strip()[:max_len]
    return None


def _optional_nonneg_int(raw: Any) -> int | None:
    if isinstance(raw, int) and not isinstance(raw, bool) and raw >= 0:
        return raw
    return None


def extract_intent_trace(trace: Any) -> dict[str, Any] | None:
    """Convert raw KW intent_recognition trace entry into compact kw-external-v1 intentTrace."""
    if not isinstance(trace, list):
        return None
    for entry in trace:
        if not isinstance(entry, dict):
            continue
        if entry.get("stage") != "intent_recognition":
            continue
        raw_intent = entry.get("intent")
        if not isinstance(raw_intent, dict):
            continue
        primary = _optional_trimmed_str(raw_intent.get("primary_intent"), max_len=64)
        if not primary:
            continue
        raw_budget = raw_intent.get("budget")
        budget_out: dict[str, int] | None = None
        if isinstance(raw_budget, dict):
            b: dict[str, int] = {}
            for src_key, dst_key in (
                ("max_steps", "maxSteps"),
                ("max_tool_calls", "maxToolCalls"),
                ("max_llm_calls", "maxLlmCalls"),
                ("max_total_tokens", "maxTotalTokens"),
            ):
                val = _optional_nonneg_int(raw_budget.get(src_key))
                if val is not None:
                    b[dst_key] = val
            if b:
                budget_out = b

        return {
            "primaryIntent": primary,
            "secondaryIntents": _clean_str_list(
                raw_intent.get("secondary_intents"), max_items=3, max_len=64
            ),
            "entities": _clean_str_list(raw_intent.get("entities"), max_items=12, max_len=120),
            "originalQuery": _optional_trimmed_str(raw_intent.get("original_query"), max_len=500),
            "rewrittenQuery": _optional_trimmed_str(raw_intent.get("rewritten_query"), max_len=500),
            "requiresContext": (
                bool(raw_intent["requires_context"])
                if isinstance(raw_intent.get("requires_context"), bool)
                else None
            ),
            "requiresRetrieval": (
                bool(raw_intent["requires_retrieval"])
                if isinstance(raw_intent.get("requires_retrieval"), bool)
                else None
            ),
            "complexity": _optional_trimmed_str(raw_intent.get("complexity"), max_len=32),
            "executionTier": _optional_trimmed_str(raw_intent.get("execution_tier"), max_len=32),
            "taskMode": _optional_trimmed_str(raw_intent.get("task_mode"), max_len=32),
            "bypassRetrieval": (
                bool(raw_intent["bypass_retrieval"])
                if isinstance(raw_intent.get("bypass_retrieval"), bool)
                else None
            ),
            "useConversationMemory": (
                bool(raw_intent["use_conversation_memory"])
                if isinstance(raw_intent.get("use_conversation_memory"), bool)
                else None
            ),
            "suggestedTools": _clean_str_list(
                raw_intent.get("suggested_tools"), max_items=6, max_len=64
            ),
            "actualTools": _clean_str_list(
                raw_intent.get("actual_tools"), max_items=13, max_len=64
            ),
            "fallbackTriggered": (
                bool(raw_intent["fallback_triggered"])
                if isinstance(raw_intent.get("fallback_triggered"), bool)
                else None
            ),
            "fallbackReason": _optional_trimmed_str(
                raw_intent.get("fallback_reason"), max_len=120
            ),
            "elapsedMs": _optional_nonneg_int(raw_intent.get("elapsed_ms")),
            "inputTokens": _optional_nonneg_int(raw_intent.get("input_tokens")),
            "outputTokens": _optional_nonneg_int(raw_intent.get("output_tokens")),
            "model": _optional_trimmed_str(raw_intent.get("model"), max_len=120),
            "budget": budget_out,
        }
    return None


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
    empty_summary: str = "No grounded claims found for the query.",
) -> dict[str, Any]:
    """Build a kw-external-v1 COMPLETED InboundAgentMessage from investigation + evidence."""
    answer = investigation.get("answer") or {}
    claims = answer.get("claims") or []
    summary_parts = [str(c.get("text", "")).strip() for c in claims if c.get("text")]
    summary = "\n".join(summary_parts) if summary_parts else empty_summary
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

    scope = (answer.get("context") or {}).get("source_ids")
    verified = {
        eid: str(uuid5(NAMESPACE_URL, f"kw:ref:{task_id}:{eid}"))
        for eid, evidence in evidences.items()
        if eid in seen_ev_ids and isinstance(scope, list)
        and evidence.get("source_id") in scope and evidence.get("source_id") in meta_map
        and evidence.get("generation_id") == gen_id
        and evidence.get("evidence_id") == eid
    }
    tool_traces = extract_tool_traces(
        investigation.get("trace"), generation=gen_id, reference_ids=verified
    )
    intent_trace = extract_intent_trace(investigation.get("trace"))
    result_draft: dict[str, Any] = {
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
    }
    if intent_trace is not None:
        result_draft["intentTrace"] = intent_trace
    return {
        "messageId": f"kw-evt:{command_message_id}:completed",
        "taskId": task_id,
        "kind": "COMPLETED",
        "traceId": trace_id,
        "resultDraft": result_draft,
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
