"""Revision history, 5-layer version diff, and call-graph Agent tools (B10, B11, B12)."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Literal

from knowledge_weaver.core.errors import ErrorCode, KnowledgeWeaverError
from knowledge_weaver.evolution.call_graph import analyze_version_impact, trace_symbol_call_graph
from knowledge_weaver.evolution.diff_engine import compute_version_diff
from knowledge_weaver.evolution.models import RevisionListResult
from knowledge_weaver.providers.tool_calling import ToolSpec

from .discovery_and_reading import (
    GetDocumentOutlineTool,
    GrepTextTool,
    ListSourcesTool,
    ReadContextTool,
)
from .registry import ExtendedToolRegistry, ToolExecutionContext, ToolExecutionResult
from .workspace_reader import WorkspaceReader


class ListSourceRevisionsTool:
    """B10: Query historical SourceRevisions, commits, branches, and linked Generations."""

    estimated_tokens = 128
    estimated_ms = 500
    spec = ToolSpec(
        name="list_source_revisions",
        description=(
            "List source revisions (revision_id, commit_sha, branch, tag, parent_commit, "
            "imported_at, current flag, linked generations) with optional branch, commit_prefix, "
            "ISO date/time range (since/until), and offset/limit pagination. "
            "Call before diff_versions."
        ),
        parameters={
            "type": "object",
            "properties": {
                "source_id": {
                    "type": "string",
                    "minLength": 1,
                    "description": "Authorized source_id.",
                },
                "branch": {
                    "type": "string",
                    "minLength": 1,
                    "description": "Optional branch filter.",
                },
                "commit_prefix": {
                    "type": "string",
                    "minLength": 4,
                    "description": "Optional commit SHA prefix.",
                },
                "since": {
                    "type": "string",
                    "minLength": 1,
                    "description": (
                        "Optional inclusive ISO-8601 start date/timestamp "
                        "(e.g. '2026-12-01' or '2026-12-01T00:00:00Z')."
                    ),
                },
                "until": {
                    "type": "string",
                    "minLength": 1,
                    "description": (
                        "Optional inclusive ISO-8601 end date/timestamp "
                        "(e.g. '2026-12-09' or '2026-12-09T23:59:59Z')."
                    ),
                },
                "offset": {
                    "type": "integer",
                    "minimum": 0,
                    "description": "Pagination offset into matching revisions (default 0).",
                },
                "limit": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 100,
                    "description": "Max revisions per page (default 20).",
                },
            },
            "required": ["source_id"],
            "additionalProperties": False,
        },
    )

    def __init__(self, reader: WorkspaceReader) -> None:
        self.reader = reader

    async def execute(
        self,
        arguments: Mapping[str, Any],
        context: ToolExecutionContext,
    ) -> ToolExecutionResult:
        source_id = str(arguments["source_id"])
        context.assert_source_authorized(source_id)
        offset = max(0, int(arguments.get("offset", 0)))
        limit = int(arguments.get("limit", 20))
        since = arguments.get("since")
        until = arguments.get("until")
        if hasattr(self.reader, "list_revisions_page"):
            source_name, revisions, total_revisions, current_rev = (
                await self.reader.list_revisions_page(
                    context.query_context,
                    source_id=source_id,
                    branch=arguments.get("branch"),
                    commit_prefix=arguments.get("commit_prefix"),
                    since=since,
                    until=until,
                    offset=offset,
                    limit=limit,
                )
            )
        else:
            source_name, revisions = await self.reader.list_revisions(
                context.query_context,
                source_id=source_id,
                branch=arguments.get("branch"),
                commit_prefix=arguments.get("commit_prefix"),
                limit=limit,
            )
            total_revisions = len(revisions)
            current_rev = next((r.revision_id for r in revisions if r.is_current), None)
        has_more = offset + len(revisions) < total_revisions
        result = RevisionListResult(
            source_id=source_id,
            source_name=source_name,
            total_revisions=total_revisions,
            offset=offset,
            limit=limit,
            has_more=has_more,
            next_offset=(offset + len(revisions)) if has_more else None,
            current_revision_id=current_rev,
            revisions=revisions,
        )
        return ToolExecutionResult(
            payload=result.model_dump(mode="json"),
            hit_count=len(revisions),
        )


class DiffVersionsTool:
    """B11: Five-layer version diff with optional upstream impact analysis."""

    estimated_tokens = 512
    estimated_ms = 2_000
    spec = ToolSpec(
        name="diff_versions",
        description=(
            "Compare two source revisions across files, text hunks, Python AST "
            "signatures/symbols, call-graph edges, and semantic/impact summary. "
            "Defaults to previous vs latest revision."
        ),
        parameters={
            "type": "object",
            "properties": {
                "source_id": {
                    "type": "string",
                    "minLength": 1,
                    "description": "Authorized source_id.",
                },
                "from_revision_id": {
                    "type": "string",
                    "minLength": 1,
                    "description": "Older revision_id or commit prefix.",
                },
                "to_revision_id": {
                    "type": "string",
                    "minLength": 1,
                    "description": "Newer revision_id or commit prefix.",
                },
                "detail_level": {
                    "type": "string",
                    "enum": ["summary", "standard", "full"],
                    "description": "Hunk detail (default standard).",
                },
                "path": {
                    "type": "string",
                    "minLength": 1,
                    "description": "Optional path substring filter.",
                },
                "include_impact": {
                    "type": "boolean",
                    "description": "Include upstream caller impact (default true).",
                },
            },
            "required": ["source_id"],
            "additionalProperties": False,
        },
    )

    def __init__(self, reader: WorkspaceReader) -> None:
        self.reader = reader

    async def execute(
        self,
        arguments: Mapping[str, Any],
        context: ToolExecutionContext,
    ) -> ToolExecutionResult:
        source_id = str(arguments["source_id"])
        context.assert_source_authorized(source_id)
        from_rev = arguments.get("from_revision_id")
        to_rev = arguments.get("to_revision_id")
        if not from_rev or not to_rev:
            _, revisions = await self.reader.list_revisions(
                context.query_context, source_id=source_id, limit=50
            )
            if len(revisions) < 2:
                raise KnowledgeWeaverError(
                    ErrorCode.INVALID_INPUT,
                    f"Source '{source_id}' has fewer than two revisions available for diffing.",
                    request_id=context.request_id,
                )
            if not from_rev and not to_rev:
                to_rev = revisions[0].revision_id
                from_rev = revisions[1].revision_id
            elif not from_rev and to_rev:
                to_str = str(to_rev)
                to_idx = next(
                    (
                        i
                        for i, r in enumerate(revisions)
                        if r.revision_id == to_str
                        or (r.commit_sha is not None and r.commit_sha.startswith(to_str))
                    ),
                    -1,
                )
                if to_idx >= 0 and revisions[to_idx].parent_revision_id:
                    from_rev = revisions[to_idx].parent_revision_id
                elif to_idx >= 0 and to_idx + 1 < len(revisions):
                    from_rev = revisions[to_idx + 1].revision_id
                else:
                    from_rev = next(
                        (r.revision_id for r in revisions if r.revision_id != to_str),
                        revisions[-1].revision_id,
                    )
            else:
                from_str = str(from_rev)
                to_rev = next(
                    (
                        r.revision_id
                        for r in revisions
                        if r.revision_id != from_str
                        and not (r.commit_sha is not None and r.commit_sha.startswith(from_str))
                    ),
                    revisions[0].revision_id,
                )

        from_snap = await self.reader.load_revision_snapshot(
            context.query_context, source_id=source_id, revision_id=str(from_rev)
        )
        to_snap = await self.reader.load_revision_snapshot(
            context.query_context, source_id=source_id, revision_id=str(to_rev)
        )
        detail: Literal["summary", "standard", "full"] = arguments.get("detail_level", "standard")
        report, ev_records, hist_ids = await compute_version_diff(
            from_snap,
            to_snap,
            detail_level=detail,
            path_filter=arguments.get("path"),
            llm_summarizer=context.llm_summarizer,
        )
        payload = report.model_dump(mode="json")

        if bool(arguments.get("include_impact", True)):
            impact, impact_evs, impact_hist = analyze_version_impact(
                diff_report=report,
                to_snap=to_snap,
                max_depth=2,
            )
            payload["impact_analysis"] = impact.model_dump(mode="json")
            seen = {ev.id for ev in ev_records}
            for ev in impact_evs:
                if ev.id not in seen:
                    ev_records.append(ev)
                    seen.add(ev.id)
            hist_ids.update(impact_hist)

        return ToolExecutionResult(
            payload=payload,
            evidence_ids=[ev.id for ev in ev_records],
            evidence_records=ev_records,
            historical_evidence_ids=hist_ids,
            hit_count=len(report.file_diffs),
            path_count=len(report.call_changes),
        )


class TraceCallGraphTool:
    """B12: Directional cross-file Python call-graph tracer (callers, callees, or both)."""

    estimated_tokens = 384
    estimated_ms = 1_500
    spec = ToolSpec(
        name="trace_call_graph",
        description=(
            "Trace cross-file Python callers and/or callees of a function, method, "
            "or class via AST and relation graphs (optional historical revision)."
        ),
        parameters={
            "type": "object",
            "properties": {
                "symbol": {
                    "type": "string",
                    "minLength": 1,
                    "description": "Function, method, or Class.method name.",
                },
                "source_id": {
                    "type": "string",
                    "minLength": 1,
                    "description": "Optional source_id filter.",
                },
                "revision_id": {
                    "type": "string",
                    "minLength": 1,
                    "description": "Optional historical revision_id.",
                },
                "direction": {
                    "type": "string",
                    "enum": ["callers", "callees", "both"],
                    "description": "callers, callees, or both (default both).",
                },
                "max_depth": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 4,
                    "description": "Max hop depth 1-4 (default 2).",
                },
            },
            "required": ["symbol"],
            "additionalProperties": False,
        },
    )

    def __init__(self, reader: WorkspaceReader) -> None:
        self.reader = reader

    async def execute(
        self,
        arguments: Mapping[str, Any],
        context: ToolExecutionContext,
    ) -> ToolExecutionResult:
        symbol = str(arguments["symbol"])
        source_id = arguments.get("source_id")
        revision_id = arguments.get("revision_id")
        direction: Literal["callers", "callees", "both"] = arguments.get("direction", "both")
        max_depth = int(arguments.get("max_depth", 2))
        context.assert_source_authorized(source_id)

        entities, relations, ev_map, bundle_map = await self.reader.load_relations(
            context.query_context,
            source_id=source_id,
            revision_id=revision_id,
        )
        report, ev_records, hist_ids = trace_symbol_call_graph(
            symbol=symbol,
            bundles=list(bundle_map.values()),
            entities=entities,
            relations=relations,
            ev_map=ev_map,
            source_id=source_id,
            revision_id=revision_id,
            direction=direction,
            max_depth=max_depth,
        )
        return ToolExecutionResult(
            payload=report.model_dump(mode="json"),
            evidence_ids=[ev.id for ev in ev_records],
            evidence_records=ev_records,
            historical_evidence_ids=hist_ids,
            hit_count=len(report.callers) + len(report.callees),
            path_count=len(report.callers) + len(report.callees),
        )


def build_default_extended_tools(reader: WorkspaceReader) -> ExtendedToolRegistry:
    """Register all 7 extended Agent tools backed by the provided WorkspaceReader."""
    registry = ExtendedToolRegistry()
    registry.register(ListSourcesTool(reader))
    registry.register(GetDocumentOutlineTool(reader))
    registry.register(ReadContextTool(reader))
    registry.register(GrepTextTool(reader))
    registry.register(ListSourceRevisionsTool(reader))
    registry.register(DiffVersionsTool(reader))
    registry.register(TraceCallGraphTool(reader))
    return registry
