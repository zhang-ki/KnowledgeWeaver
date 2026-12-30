from __future__ import annotations

import copy
import json
from collections.abc import Mapping, Sequence
from typing import Any, TypeAlias

from jsonschema import Draft202012Validator
from jsonschema.exceptions import ValidationError

from knowledge_weaver.core.errors import ErrorCode, KnowledgeWeaverError
from knowledge_weaver.models import RetrievalResult
from knowledge_weaver.ports import Retriever
from knowledge_weaver.providers.tool_calling import ToolCall, ToolSpec
from knowledge_weaver.tools.registry import ExtendedToolRegistry

from .evidence import EvidenceEntry, EvidenceLedger
from .features import extract_exact_symbol

RetrieverMap: TypeAlias = Mapping[str, Retriever]


def _estimate_tokens(text: str) -> int:
    return max(1, (len(text.encode("utf-8")) + 3) // 4)


def _standard_search_schema(
    query_desc: str,
    default_top_k: int = 8,
    *,
    allow_multi_query: bool = False,
) -> dict[str, Any]:
    props: dict[str, Any] = {
        "query": {"type": "string", "minLength": 1, "description": query_desc},
        "top_k": {
            "type": "integer",
            "minimum": 1,
            "maximum": 20,
            "description": f"Max passages 1-20 (default {default_top_k}).",
        },
    }
    if allow_multi_query:
        props["queries"] = {
            "type": "array",
            "items": {"type": "string", "minLength": 1},
            "maxItems": 3,
            "description": "Optional extra sub-queries (e.g. English technical terms) fused via RRF.",
        }
    return {
        "type": "object",
        "properties": props,
        "required": ["query"],
        "additionalProperties": False,
    }


def _build_tool_specs(
    tools: RetrieverMap,
    flags: Mapping[str, Any],
    extended_tools: ExtendedToolRegistry | None = None,
) -> dict[str, ToolSpec]:
    specs: dict[str, ToolSpec] = {}
    multi_q = bool(flags.get("enable_multi_query"))
    if "bm25" in tools:
        specs["bm25"] = ToolSpec(
            name="bm25",
            description="Lexical BM25 keyword and identifier search over indexed passages.",
            parameters=_standard_search_schema(
                "Keywords, identifiers, or phrases.", allow_multi_query=multi_q
            ),
        )
    if "dense" in tools:
        specs["dense"] = ToolSpec(
            name="dense",
            description="Semantic vector search for conceptual explanations and summaries.",
            parameters=_standard_search_schema(
                "Semantic search query.", allow_multi_query=multi_q
            ),
        )
    if "symbol" in tools:
        specs["symbol"] = ToolSpec(
            name="symbol",
            description="Exact/qualified code symbol lookup (ClassName, Class.method, function).",
            parameters={
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "minLength": 1,
                        "description": "Symbol or Class.method query.",
                    },
                    "symbol": {
                        "type": "string",
                        "minLength": 1,
                        "description": "Optional exact symbol identifier.",
                    },
                    "top_k": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 20,
                        "description": "Max matches 1-20 (default 8).",
                    },
                },
                "required": ["query"],
                "additionalProperties": False,
            },
        )
    if "entity" in tools:
        specs["entity"] = ToolSpec(
            name="entity",
            description="Entity index search for named classes, functions, and concepts.",
            parameters=_standard_search_schema("Entity name or concept."),
        )
    if "graph" in tools and flags["enable_graph"]:
        specs["graph"] = ToolSpec(
            name="graph",
            description="Multi-hop knowledge-graph relation traversal (calls, imports, deps).",
            parameters={
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "minLength": 1,
                        "description": "Seed entity or relation query.",
                    },
                    "max_hops": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 2,
                        "description": "Max hops 1-2 (default 2).",
                    },
                    "top_k": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 20,
                        "description": "Max passages/paths 1-20 (default 8).",
                    },
                },
                "required": ["query"],
                "additionalProperties": False,
            },
        )
    if "hybrid" in tools:
        specs["hybrid"] = ToolSpec(
            name="hybrid",
            description="RRF fused search across bm25, dense, symbol, and entity.",
            parameters=_standard_search_schema(
                "Fused search query.", default_top_k=10, allow_multi_query=multi_q
            ),
        )
    if extended_tools is not None:
        specs.update(extended_tools.specs())
    return specs


def _validate_and_normalize_tool_call(
    tc: ToolCall,
    tool_specs: Mapping[str, ToolSpec],
    *,
    extended_tools: ExtendedToolRegistry | None = None,
    request_id: str | None = None,
) -> dict[str, Any]:
    if extended_tools is not None and tc.name in extended_tools:
        return extended_tools.validate_arguments(tc.name, tc.arguments, request_id=request_id)
    spec = tool_specs.get(tc.name)
    if spec is None:
        raise KnowledgeWeaverError(
            ErrorCode.SCHEMA_INVALID,
            f"model requested unregistered or disallowed tool '{tc.name}'",
            request_id=request_id,
            details={"tool": tc.name, "allowed_tools": sorted(tool_specs)},
        )
    try:
        Draft202012Validator(spec.parameters).validate(tc.arguments)
    except ValidationError as exc:
        raise KnowledgeWeaverError(
            ErrorCode.SCHEMA_INVALID,
            f"invalid arguments for tool '{tc.name}': {exc.message}",
            request_id=request_id,
            details={"tool": tc.name},
        ) from None

    query_text = str(tc.arguments["query"]).strip()
    if not query_text:
        raise KnowledgeWeaverError(
            ErrorCode.SCHEMA_INVALID,
            f"tool '{tc.name}' query argument must not be blank",
            request_id=request_id,
            details={"tool": tc.name},
        )
    default_top_k = 10 if tc.name == "hybrid" else 8
    top_k = int(tc.arguments.get("top_k", default_top_k))
    explicit_symbol = tc.arguments.get("symbol")
    if isinstance(explicit_symbol, str) and explicit_symbol.strip():
        symbol_val: str | None = explicit_symbol.strip()
    elif tc.name == "symbol":
        symbol_val = extract_exact_symbol(query_text)
    else:
        symbol_val = None
    max_hops = int(tc.arguments.get("max_hops", 2)) if tc.name == "graph" else None

    normalized: dict[str, Any] = {"query": query_text, "top_k": top_k}
    raw_queries = tc.arguments.get("queries")
    if isinstance(raw_queries, list):
        extra_q: list[str] = []
        seen_q = {query_text.casefold()}
        for item in raw_queries:
            if isinstance(item, str) and item.strip():
                cleaned_q = " ".join(item.strip().split())
                if cleaned_q.casefold() not in seen_q and len(extra_q) < 3:
                    seen_q.add(cleaned_q.casefold())
                    extra_q.append(cleaned_q)
        if extra_q:
            normalized["queries"] = extra_q
    if symbol_val is not None:
        normalized["symbol"] = symbol_val
    if max_hops is not None:
        normalized["max_hops"] = max_hops
    return normalized


def _format_tool_result_payload(
    *,
    tool_name: str,
    query_text: str,
    top_k: int,
    result: RetrievalResult,
    evidence_ledger: EvidenceLedger,
    expanded_context_by_chunk: Mapping[str, Sequence[EvidenceEntry]] | None = None,
) -> tuple[dict[str, Any], list[str]]:
    """Build a deduplicated `role: "tool"` JSON payload with primary passages and paths."""
    passages: list[dict[str, Any]] = []
    passage_chunk_ids: list[str] = []
    seen_chunks: set[str] = set()
    chosen_evidence_ids: list[str] = []
    chosen_set: set[str] = set()

    for hit in result.hits:
        if len(passages) >= min(top_k, 10):
            break
        if hit.chunk_id in seen_chunks:
            continue
        candidates = [
            evidence_ledger.entries[eid]
            for eid in hit.evidence_ids
            if eid in evidence_ledger.entries
        ]
        if not candidates:
            continue
        best = max(candidates, key=lambda entry: len(entry.evidence.quote))
        seen_chunks.add(hit.chunk_id)
        passage_chunk_ids.append(hit.chunk_id)
        eid = best.evidence.id
        if eid not in chosen_set:
            chosen_set.add(eid)
            chosen_evidence_ids.append(eid)
        passages.append(
            {
                "evidence_id": eid,
                "source_kind": best.source_kind,
                "locator": best.evidence.locator.model_dump(mode="json"),
                "quote": best.evidence.quote[:1600],
            }
        )

    if expanded_context_by_chunk:
        attached_total = 0
        for p_obj, anchor_cid in zip(passages[:3], passage_chunk_ids[:3], strict=True):
            if attached_total >= 4:
                break
            neighbors = expanded_context_by_chunk.get(anchor_cid)
            if not neighbors:
                continue
            sec_items: list[dict[str, Any]] = []
            for nb_entry in neighbors:
                if attached_total >= 4 or len(sec_items) >= 2:
                    break
                nb_cid = nb_entry.chunk.id if nb_entry.chunk is not None else ""
                nb_eid = nb_entry.evidence.id
                if (nb_cid and nb_cid in seen_chunks) or nb_eid in chosen_set:
                    continue
                if nb_cid:
                    seen_chunks.add(nb_cid)
                chosen_set.add(nb_eid)
                chosen_evidence_ids.append(nb_eid)
                sec_items.append(
                    {
                        "evidence_id": nb_eid,
                        "locator": nb_entry.evidence.locator.model_dump(mode="json"),
                        "quote": nb_entry.evidence.quote[:520],
                    }
                )
                attached_total += 1
            if sec_items:
                p_obj["section_context"] = sec_items

    def _path_priority(path: Any) -> tuple[int, int, int]:
        valid_step_count = sum(
            1
            for step in path.steps
            if any(eid in evidence_ledger.entries for eid in step.evidence_ids)
        )
        all_valid = 1 if valid_step_count == len(path.steps) and valid_step_count > 0 else 0
        return (1 if valid_step_count >= 2 else 0, all_valid, valid_step_count)

    prioritized_paths = sorted(result.paths, key=_path_priority, reverse=True)
    serialized_paths: list[dict[str, Any]] = []
    for path in prioritized_paths:
        if len(serialized_paths) >= 8:
            break
        valid_steps = []
        for step in path.steps:
            step_eids = [eid for eid in step.evidence_ids if eid in evidence_ledger.entries]
            if not step_eids:
                continue
            for eid in step_eids:
                if eid not in chosen_set:
                    entry = evidence_ledger.entries[eid]
                    chosen_set.add(eid)
                    chosen_evidence_ids.append(eid)
                    passages.append(
                        {
                            "evidence_id": eid,
                            "source_kind": entry.source_kind,
                            "locator": entry.evidence.locator.model_dump(mode="json"),
                            "quote": entry.evidence.quote[:1200],
                        }
                    )
            valid_steps.append({"relation_id": step.relation_id, "evidence_ids": step_eids})
        if valid_steps:
            serialized_paths.append({"path_id": path.id, "steps": valid_steps})

    payload: dict[str, Any] = {
        "tool": tool_name,
        "query": query_text,
        "hit_count": len(result.hits),
        "passages": passages,
        "paths": serialized_paths,
    }
    if result.warnings:
        payload["warnings"] = list(result.warnings[:5])
    return payload, chosen_evidence_ids


_EXTENDED_TOOL_MAX_CHARS = 7_200


_KEEP_EMPTY_TOP_KEYS = frozenset(
    {
        "sources",
        "revisions",
        "matches",
        "passages",
        "documents",
        "file_diffs",
        "code_changes",
        "call_changes",
        "callers",
        "callees",
        "error",
    }
)


def _prune_compact_json(value: Any, *, depth: int = 0) -> Any:
    if isinstance(value, dict):
        compacted: dict[str, Any] = {}
        for key, item in value.items():
            if item is None:
                continue
            pruned = _prune_compact_json(item, depth=depth + 1)
            if (depth > 0 or key not in _KEEP_EMPTY_TOP_KEYS) and pruned in ("", [], {}):
                continue
            compacted[key] = pruned
        return compacted
    if isinstance(value, list):
        return [_prune_compact_json(item, depth=depth + 1) for item in value if item is not None]
    return value


def _compact_diff_hunk_lines(lines: list[Any], *, max_lines: int = 12) -> list[str]:
    str_lines = [str(line)[:200] for line in lines]
    if len(str_lines) <= max_lines:
        return str_lines
    changed = [line for line in str_lines if line.startswith(("+", "-"))]
    selected = changed[:max_lines] if changed else str_lines[:max_lines]
    selected.append("... (truncated)")
    return selected


def _format_extended_tool_message_content(
    tool_name: str,
    payload: Mapping[str, Any],
    *,
    max_chars: int = _EXTENDED_TOOL_MAX_CHARS,
) -> str:
    """Serialize an extended-tool payload compactly for LLM turns without losing evidence IDs."""
    data = copy.deepcopy(dict(payload))
    if tool_name == "diff_versions":
        # Keep top-level evidence_ids and per-item from/to_evidence_id;
        # drop duplicate nested copies and internal document UUIDs that are not citable.
        if isinstance(data.get("semantic_summary"), dict):
            data["semantic_summary"].pop("evidence_ids", None)
        if isinstance(data.get("impact_analysis"), dict):
            for dup_impact_key in (
                "evidence_ids",
                "source_id",
                "from_revision_id",
                "to_revision_id",
            ):
                data["impact_analysis"].pop(dup_impact_key, None)
        if isinstance(data.get("file_diffs"), list):
            for item in data["file_diffs"]:
                if isinstance(item, dict):
                    item.pop("from_document_id", None)
                    item.pop("to_document_id", None)

    compacted = _prune_compact_json(data)
    raw = json.dumps(compacted, ensure_ascii=False, separators=(",", ":"))
    if len(raw) <= max_chars or not isinstance(compacted, dict):
        return raw

    if tool_name == "diff_versions":
        # Strip redundant metadata copies first so actual +/- text_hunks survive compaction.
        sem = compacted.get("semantic_summary")
        if isinstance(sem, dict):
            for dup_key in (
                "functional_changes",
                "structural_changes",
                "dependency_changes",
            ):
                sem.pop(dup_key, None)
            if isinstance(sem.get("narrative"), str) and len(sem["narrative"]) > 400:
                sem["narrative"] = sem["narrative"][:400]
            if isinstance(sem.get("compatibility_risks"), list):
                sem["compatibility_risks"] = sem["compatibility_risks"][:5]
        fdiffs = compacted.get("file_diffs")
        if isinstance(fdiffs, list):
            for item in fdiffs:
                if isinstance(item, dict):
                    item.pop("from_document_id", None)
                    item.pop("to_document_id", None)
                    for ev_list_key in ("from_evidence_ids", "to_evidence_ids"):
                        vals = item.get(ev_list_key)
                        if isinstance(vals, list) and len(vals) > 1:
                            item[ev_list_key] = vals[:1]
        changes = compacted.get("code_changes")
        if isinstance(changes, list):
            for item in changes:
                if isinstance(item, dict):
                    if item.get("old_signature") or item.get("new_signature"):
                        item.pop("detail", None)
                    for line_key in (
                        "old_line_start",
                        "old_line_end",
                        "new_line_start",
                        "new_line_end",
                    ):
                        item.pop(line_key, None)
        hunks = compacted.get("text_hunks")
        if isinstance(hunks, list):
            for hunk in hunks:
                if isinstance(hunk, dict) and isinstance(hunk.get("lines"), list):
                    hunk["lines"] = _compact_diff_hunk_lines(hunk["lines"], max_lines=16)
            compacted["text_hunks"] = hunks[:6]
        raw = json.dumps(compacted, ensure_ascii=False, separators=(",", ":"))
        if len(raw) <= max_chars:
            return raw

        # Pass 2: trim secondary lists while retaining +/- hunk lines.
        if isinstance(changes, list):
            primary = [
                item
                for item in changes
                if isinstance(item, dict)
                and item.get("symbol_kind") in {"function", "method", "class"}
            ]
            secondary = [
                item
                for item in changes
                if isinstance(item, dict)
                and item.get("symbol_kind") not in {"function", "method", "class"}
            ]
            compacted["code_changes"] = [*primary, *secondary][:12]
        for field, cap in (("file_diffs", 10), ("call_changes", 10)):
            if isinstance(compacted.get(field), list) and len(compacted[field]) > cap:
                compacted[field] = compacted[field][:cap]
        impact = compacted.get("impact_analysis")
        if isinstance(impact, dict) and isinstance(impact.get("direct_callers"), list):
            for caller in impact["direct_callers"]:
                if isinstance(caller, dict):
                    caller.pop("line_start", None)
                    caller.pop("line_end", None)
                    caller.pop("direction", None)
            impact["direct_callers"] = impact["direct_callers"][:8]
        if isinstance(compacted.get("text_hunks"), list):
            for hunk in compacted["text_hunks"]:
                if isinstance(hunk, dict) and isinstance(hunk.get("lines"), list):
                    hunk["lines"] = _compact_diff_hunk_lines(hunk["lines"], max_lines=10)
            compacted["text_hunks"] = compacted["text_hunks"][:4]
        compacted["truncated_for_context"] = True
        raw = json.dumps(compacted, ensure_ascii=False, separators=(",", ":"))
        if len(raw) <= max_chars:
            return raw

        # Pass 3: tighten counts further; only drop hunk lines as last resort.
        if isinstance(compacted.get("code_changes"), list):
            primary_funcs = [
                item
                for item in compacted["code_changes"]
                if isinstance(item, dict)
                and item.get("symbol_kind") in {"function", "method", "class"}
            ]
            selected_changes = primary_funcs or [
                item for item in compacted["code_changes"] if isinstance(item, dict)
            ]
            selected_changes.sort(
                key=lambda item: 0 if item.get("change_type") == "modified" else 1
            )
            compacted["code_changes"] = selected_changes[:6]
        if isinstance(compacted.get("file_diffs"), list):
            fdiffs_slim = [item for item in compacted["file_diffs"] if isinstance(item, dict)]
            fdiffs_slim.sort(
                key=lambda item: 0 if item.get("change_type") in {"modified", "renamed"} else 1
            )
            for item in fdiffs_slim:
                item.pop("lines_added", None)
                item.pop("lines_removed", None)
                item.pop("from_evidence_ids", None)
                item.pop("to_evidence_ids", None)
            compacted["file_diffs"] = fdiffs_slim[:5]
        if isinstance(compacted.get("call_changes"), list):
            compacted["call_changes"] = compacted["call_changes"][:5]
        if isinstance(impact, dict):
            impact.pop("added_dependencies", None)
            impact.pop("removed_dependencies", None)
            if isinstance(impact.get("direct_callers"), list):
                impact["direct_callers"] = impact["direct_callers"][:4]
            if isinstance(impact.get("changed_symbols"), list):
                impact["changed_symbols"] = impact["changed_symbols"][:6]
            if isinstance(impact.get("affected_modules"), list):
                impact["affected_modules"] = impact["affected_modules"][:6]
            if isinstance(impact.get("summary"), str):
                impact["summary"] = impact["summary"][:200]
        if isinstance(compacted.get("evidence_ids"), list):
            compacted["evidence_ids"] = compacted["evidence_ids"][:8]
        if isinstance(compacted.get("text_hunks"), list):
            for hunk in compacted["text_hunks"]:
                if isinstance(hunk, dict) and isinstance(hunk.get("lines"), list):
                    hunk["lines"] = _compact_diff_hunk_lines(hunk["lines"], max_lines=8)
                    hunk.pop("old_count", None)
                    hunk.pop("new_count", None)
            compacted["text_hunks"] = compacted["text_hunks"][:4]
        raw = json.dumps(compacted, ensure_ascii=False, separators=(",", ":"))
        if len(raw) > max_chars and isinstance(compacted.get("text_hunks"), list):
            compacted["text_hunks"] = compacted["text_hunks"][:2]
            raw = json.dumps(compacted, ensure_ascii=False, separators=(",", ":"))
        if len(raw) > max_chars and isinstance(compacted.get("text_hunks"), list):
            for hunk in compacted["text_hunks"]:
                if isinstance(hunk, dict):
                    hunk.pop("lines", None)
            raw = json.dumps(compacted, ensure_ascii=False, separators=(",", ":"))
        if len(raw) > max_chars:
            compacted.pop("text_hunks", None)
            raw = json.dumps(compacted, ensure_ascii=False, separators=(",", ":"))
        return raw

    # Generic JSON-safe compaction for outline, read_context, grep_text, call_graph, sources.
    for list_field in (
        "passages",
        "matches",
        "documents",
        "callers",
        "callees",
        "revisions",
        "sources",
    ):
        items = compacted.get(list_field)
        if not isinstance(items, list):
            continue
        for item in items:
            if not isinstance(item, dict):
                continue
            if isinstance(item.get("text"), str) and len(item["text"]) > 1200:
                item["text"] = item["text"][:1200]
            if isinstance(item.get("context_before"), list):
                item["context_before"] = item["context_before"][-1:]
            if isinstance(item.get("context_after"), list):
                item["context_after"] = item["context_after"][:1]
            if isinstance(item.get("entries"), list) and len(item["entries"]) > 30:
                item["entries"] = item["entries"][:30]
    raw = json.dumps(compacted, ensure_ascii=False, separators=(",", ":"))
    if len(raw) <= max_chars:
        return raw

    for list_field in (
        "matches",
        "callers",
        "callees",
        "documents",
        "passages",
        "revisions",
        "sources",
    ):
        items = compacted.get(list_field)
        while isinstance(items, list) and len(items) > 1 and len(raw) > max_chars:
            items.pop()
            compacted["truncated_for_context"] = True
            raw = json.dumps(compacted, ensure_ascii=False, separators=(",", ":"))
    return raw
