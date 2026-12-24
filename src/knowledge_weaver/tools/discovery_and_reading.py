"""Discovery, outline, context reading, and exact grep Agent tools (B03, B04, B05, B06)."""

from __future__ import annotations

import ast
import fnmatch
import re
from collections.abc import Mapping
from typing import Any, Literal

from knowledge_weaver.core.errors import ErrorCode, KnowledgeWeaverError
from knowledge_weaver.core.ids import deterministic_id
from knowledge_weaver.evolution.models import (
    ContextPassage,
    ContextReadResult,
    DocumentOutline,
    GrepMatch,
    GrepResult,
    OutlineEntry,
    OutlineResult,
    SourceListResult,
)
from knowledge_weaver.models import (
    BlockKind,
    Chunk,
    DocxLocator,
    Evidence,
    MarkdownLocator,
    PdfLocator,
    PythonLocator,
)
from knowledge_weaver.providers.tool_calling import ToolSpec

from .registry import ToolExecutionContext, ToolExecutionResult
from .workspace_reader import DocumentBundle, WorkspaceReader

_MD_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*#*$")
_CHAPTER_HEADING_RE = re.compile(
    r"^(?:第[一二三四五六七八九十百0-9]+[章节篇部讲]\s*.*|Chapter\s+\d+.*|\d+(?:\.\d+){0,2}\s+\S.*)$",
    re.IGNORECASE,
)


def _line_number_for_offset(text: str, offset: int) -> int:
    return text.count("\n", 0, max(0, min(offset, len(text)))) + 1


def _chunk_line_span(chunk: Chunk, doc_text: str) -> tuple[int, int]:
    line_starts: list[int] = []
    line_ends: list[int] = []
    for span in chunk.spans:
        loc = span.locator
        if isinstance(loc, (PythonLocator, MarkdownLocator)):
            line_starts.append(loc.line_start)
            line_ends.append(loc.line_end)
    if line_starts:
        return min(line_starts), max(line_ends)
    if chunk.spans:
        start = min(s.document_start for s in chunk.spans)
        end = max(s.document_end for s in chunk.spans)
        return _line_number_for_offset(doc_text, start), _line_number_for_offset(
            doc_text, max(start, end - 1)
        )
    return 1, max(1, chunk.text.count("\n") + 1)


def _chunk_page(chunk: Chunk) -> int | None:
    for span in chunk.spans:
        if isinstance(span.locator, PdfLocator):
            return span.locator.page
    return None


def _evidence_for_chunk(bundle: DocumentBundle, chunk_id: str) -> Evidence | None:
    matching = [ev for ev in bundle.evidences if ev.chunk_id == chunk_id]
    if not matching:
        return None
    # Prefer the longest quote in that chunk for cleanest citation grounding.
    return max(matching, key=lambda ev: len(ev.quote))


_TRUNCATED_PY_HEADER_RE = re.compile(
    r"^\s*(?:async\s+)?(?:def|class)\s+[A-Za-z_][A-Za-z0-9_]*\s*$"
)


def _best_evidence_for_line(bundle: DocumentBundle, line_no: int) -> Evidence | None:
    candidates: list[tuple[int, int, int, Evidence]] = []
    for ev in bundle.evidences:
        loc = ev.locator
        if (
            isinstance(loc, (PythonLocator, MarkdownLocator))
            and loc.line_start <= line_no <= loc.line_end
        ):
            span_len = max(1, loc.line_end - loc.line_start + 1)
            is_stub = (
                1
                if isinstance(loc, PythonLocator)
                and bool(_TRUNCATED_PY_HEADER_RE.match(ev.quote))
                else 0
            )
            candidates.append((is_stub, span_len, -len(ev.quote), ev))
    if candidates:
        candidates.sort(key=lambda item: (item[0], item[1], item[2]))
        return candidates[0][3]
    # Fallback: locate via chunk document span offsets.
    doc_text = bundle.document.normalized_text
    for chunk in bundle.chunks:
        c_start, c_end = _chunk_line_span(chunk, doc_text)
        if c_start <= line_no <= c_end:
            chunk_ev = _evidence_for_chunk(bundle, chunk.id)
            if chunk_ev is not None:
                return chunk_ev
    return bundle.evidences[0] if bundle.evidences else None


def _best_evidence_for_page(bundle: DocumentBundle, page: int) -> Evidence | None:
    for ev in bundle.evidences:
        if isinstance(ev.locator, PdfLocator) and ev.locator.page == page:
            return ev
    return None


def _is_python_document(bundle: DocumentBundle) -> bool:
    return bundle.document.relative_path.casefold().endswith((".py", ".pyi"))


def _is_markdown_heading_evidence(ev: Evidence) -> bool:
    if not isinstance(ev.locator, MarkdownLocator):
        return False
    if ev.locator.line_start != ev.locator.line_end:
        return False
    return bool(_MD_HEADING_RE.match(ev.quote.strip()))


def _expand_markdown_heading_sections(
    entries: list[OutlineEntry],
    doc_lines: list[str],
) -> list[OutlineEntry]:
    """Expand markdown_heading line_end to cover its section while preserving heading line_start."""
    total_lines = len(doc_lines)
    if not entries or total_lines == 0:
        return entries

    heading_indices = [
        idx
        for idx, entry in enumerate(entries)
        if entry.kind == "markdown_heading" and entry.line_start is not None
    ]
    if not heading_indices:
        return entries

    updated = list(entries)
    for pos, entry_idx in enumerate(heading_indices):
        entry = updated[entry_idx]
        assert entry.line_start is not None
        raw_end = total_lines
        for next_idx in heading_indices[pos + 1 :]:
            next_entry = updated[next_idx]
            if (
                next_entry.line_start is not None
                and next_entry.line_start > entry.line_start
                and next_entry.level <= entry.level
            ):
                raw_end = next_entry.line_start - 1
                break
        section_end = max(entry.line_start, min(total_lines, raw_end))
        while section_end > entry.line_start and not doc_lines[section_end - 1].strip():
            section_end -= 1
        final_end = max(entry.line_end or entry.line_start, section_end)
        if final_end != entry.line_end:
            updated[entry_idx] = entry.model_copy(update={"line_end": final_end})
    return updated


def _markdown_section_range_for_line(doc_lines: list[str], heading_line: int) -> tuple[int, int] | None:
    """Given a 1-based Markdown heading line, return (heading_line, section_end_line)."""
    total_lines = len(doc_lines)
    if heading_line < 1 or heading_line > total_lines:
        return None
    m = _MD_HEADING_RE.match(doc_lines[heading_line - 1].strip())
    if not m:
        return None
    level = len(m.group(1))
    raw_end = total_lines
    for line_no in range(heading_line + 1, total_lines + 1):
        next_m = _MD_HEADING_RE.match(doc_lines[line_no - 1].strip())
        if next_m and len(next_m.group(1)) <= level:
            raw_end = line_no - 1
            break
    section_end = max(heading_line, raw_end)
    while section_end > heading_line and not doc_lines[section_end - 1].strip():
        section_end -= 1
    return heading_line, section_end


def _resolve_evidence_for_slice(
    bundle: DocumentBundle,
    *,
    line_start: int,
    line_end: int,
) -> Evidence | None:
    """Resolve an existing persisted evidence record covering the slice (no synthetic IDs)."""
    for line_no in (line_start, (line_start + line_end) // 2, line_end):
        ev = _best_evidence_for_line(bundle, line_no)
        if ev is not None:
            return ev
    return bundle.evidences[0] if bundle.evidences else None


class ListSourcesTool:
    """B03: Discover authorized knowledge sources, types, indexing status, and GitHub metadata."""

    estimated_tokens = 128
    estimated_ms = 500
    spec = ToolSpec(
        name="list_sources",
        description=(
            "List authorized knowledge sources with type (python_repo/markdown/pdf/docx), "
            "origin (local/github), status, file/doc counts, and latest revision."
        ),
        parameters={
            "type": "object",
            "properties": {
                "kind": {
                    "type": "string",
                    "enum": ["python_repo", "pdf", "docx", "markdown"],
                    "description": "Filter by source kind.",
                },
                "status": {
                    "type": "string",
                    "enum": ["indexed", "pending", "deleted", "all"],
                    "description": "Filter by status (default excludes deleted).",
                },
                "origin_type": {
                    "type": "string",
                    "enum": ["local", "github"],
                    "description": "Filter by origin.",
                },
                "limit": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 100,
                    "description": "Max sources (default 50).",
                },
                "offset": {
                    "type": "integer",
                    "minimum": 0,
                    "description": "Pagination offset (default 0).",
                },
            },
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
        sources, total, active_gen = await self.reader.list_sources(
            context.query_context,
            kind=arguments.get("kind"),
            status=arguments.get("status"),
            origin_type=arguments.get("origin_type"),
            limit=int(arguments.get("limit", 50)),
            offset=int(arguments.get("offset", 0)),
        )
        result = SourceListResult(
            corpus_id=context.query_context.corpus_id,
            active_generation_id=active_gen,
            total_count=total,
            offset=int(arguments.get("offset", 0)),
            limit=int(arguments.get("limit", 50)),
            sources=sources,
        )
        payload = result.model_dump(mode="json")
        # Never expose absolute host filesystem paths (logical_uri) to LLM tool outputs.
        for item in payload.get("sources", ()):
            if isinstance(item, dict):
                item.pop("logical_uri", None)
        return ToolExecutionResult(
            payload=payload,
            hit_count=len(sources),
        )


def _extract_python_outline(bundle: DocumentBundle, max_depth: int) -> list[OutlineEntry]:
    text = bundle.document.normalized_text
    entries: list[OutlineEntry] = []
    try:
        tree = ast.parse(text, filename=bundle.document.relative_path)
    except SyntaxError:
        tree = None
    if tree is not None:
        for node in tree.body:
            if isinstance(node, ast.ClassDef):
                end_line = getattr(node, "end_lineno", node.lineno) or node.lineno
                ev = _best_evidence_for_line(bundle, node.lineno)
                entries.append(
                    OutlineEntry(
                        structure_id=deterministic_id(
                            "outline", f"{bundle.document.id}:class:{node.name}:{node.lineno}"
                        ),
                        kind="class",
                        title=f"class {node.name}",
                        level=1,
                        qualname=node.name,
                        line_start=node.lineno,
                        line_end=end_line,
                        evidence_id=ev.id if ev else None,
                    )
                )
                if max_depth >= 2:
                    for item in node.body:
                        if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                            m_end = getattr(item, "end_lineno", item.lineno) or item.lineno
                            m_ev = _best_evidence_for_line(bundle, item.lineno)
                            qual = f"{node.name}.{item.name}"
                            prefix = (
                                "async def" if isinstance(item, ast.AsyncFunctionDef) else "def"
                            )
                            entries.append(
                                OutlineEntry(
                                    structure_id=deterministic_id(
                                        "outline",
                                        f"{bundle.document.id}:method:{qual}:{item.lineno}",
                                    ),
                                    kind="method",
                                    title=f"{prefix} {qual}(...)",
                                    level=2,
                                    qualname=qual,
                                    line_start=item.lineno,
                                    line_end=m_end,
                                    evidence_id=m_ev.id if m_ev else None,
                                )
                            )
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                end_line = getattr(node, "end_lineno", node.lineno) or node.lineno
                ev = _best_evidence_for_line(bundle, node.lineno)
                prefix = "async def" if isinstance(node, ast.AsyncFunctionDef) else "def"
                entries.append(
                    OutlineEntry(
                        structure_id=deterministic_id(
                            "outline", f"{bundle.document.id}:func:{node.name}:{node.lineno}"
                        ),
                        kind="function",
                        title=f"{prefix} {node.name}(...)",
                        level=1,
                        qualname=node.name,
                        line_start=node.lineno,
                        line_end=end_line,
                        evidence_id=ev.id if ev else None,
                    )
                )
    return entries


def _extract_document_outline(
    bundle: DocumentBundle, max_depth: int, limit: int
) -> DocumentOutline:
    doc = bundle.document
    text = doc.normalized_text
    line_count = text.count("\n") + 1 if text else 0
    page_numbers: set[int] = set()
    entries: list[OutlineEntry] = []

    if _is_python_document(bundle):
        entries = _extract_python_outline(bundle, max_depth=max_depth)
    else:
        for block in doc.blocks:
            loc = block.locator
            if isinstance(loc, PdfLocator):
                page_numbers.add(loc.page)
                first_lines = [ln.strip() for ln in block.text.splitlines() if ln.strip()]
                if block.kind is BlockKind.heading:
                    title = first_lines[0][:140] if first_lines else f"Page {loc.page}"
                    ev = _best_evidence_for_page(bundle, loc.page)
                    entries.append(
                        OutlineEntry(
                            structure_id=block.id,
                            kind="pdf_heading",
                            title=title,
                            level=1,
                            page=loc.page,
                            evidence_id=ev.id if ev else None,
                        )
                    )
                else:
                    # Extract chapter/section lines inside PDF page blocks.
                    matched_heading = False
                    for ln in first_lines[:12]:
                        if len(ln) <= 100 and _CHAPTER_HEADING_RE.match(ln):
                            ev = _best_evidence_for_page(bundle, loc.page)
                            entries.append(
                                OutlineEntry(
                                    structure_id=deterministic_id("outline", f"{block.id}:{ln}"),
                                    kind="pdf_section",
                                    title=ln,
                                    level=1,
                                    page=loc.page,
                                    evidence_id=ev.id if ev else None,
                                )
                            )
                            matched_heading = True
                            break
                    if not matched_heading and first_lines:
                        ev = _best_evidence_for_page(bundle, loc.page)
                        entries.append(
                            OutlineEntry(
                                structure_id=block.id,
                                kind="pdf_page",
                                title=f"Page {loc.page}: {first_lines[0][:90]}",
                                level=2,
                                page=loc.page,
                                evidence_id=ev.id if ev else None,
                            )
                        )
            elif isinstance(loc, MarkdownLocator):
                if block.kind is BlockKind.heading:
                    m = _MD_HEADING_RE.match(block.text.strip())
                    level = len(m.group(1)) if m else 1
                    title = m.group(2).strip() if m else block.text.strip().splitlines()[0][:140]
                    if level <= max_depth:
                        ev = _best_evidence_for_line(bundle, loc.line_start)
                        entries.append(
                            OutlineEntry(
                                structure_id=block.id,
                                kind="markdown_heading",
                                title=title,
                                level=level,
                                line_start=loc.line_start,
                                line_end=loc.line_end,
                                evidence_id=ev.id if ev else None,
                            )
                        )
            elif isinstance(loc, DocxLocator):
                if block.kind is BlockKind.heading:
                    title = (
                        block.text.strip().splitlines()[0][:140]
                        if block.text.strip()
                        else "Section"
                    )
                    level = max(1, len(block.heading_path))
                    if level <= max_depth:
                        ev = _best_evidence_for_line(
                            bundle, _line_number_for_offset(text, block.start)
                        )
                        entries.append(
                            OutlineEntry(
                                structure_id=block.id,
                                kind="docx_heading",
                                title=title,
                                level=level,
                                evidence_id=ev.id if ev else None,
                            )
                        )
            elif isinstance(loc, PythonLocator) and block.kind is BlockKind.code:
                ev = _best_evidence_for_line(bundle, loc.line_start)
                entries.append(
                    OutlineEntry(
                        structure_id=block.id,
                        kind="code_block",
                        title=loc.qualname or f"lines {loc.line_start}-{loc.line_end}",
                        level=1,
                        qualname=loc.qualname,
                        line_start=loc.line_start,
                        line_end=loc.line_end,
                        evidence_id=ev.id if ev else None,
                    )
                )

        # Fallback for raw Markdown text when parser produced paragraph blocks only.
        if not entries and (bundle.source_kind == "markdown" or doc.relative_path.endswith(".md")):
            for line_no, raw_line in enumerate(text.splitlines(), start=1):
                m = _MD_HEADING_RE.match(raw_line.strip())
                if m and len(m.group(1)) <= max_depth:
                    ev = _best_evidence_for_line(bundle, line_no)
                    entries.append(
                        OutlineEntry(
                            structure_id=deterministic_id("outline", f"{doc.id}:md:{line_no}"),
                            kind="markdown_heading",
                            title=m.group(2).strip(),
                            level=len(m.group(1)),
                            line_start=line_no,
                            line_end=line_no,
                            evidence_id=ev.id if ev else None,
                        )
                    )

        entries = _expand_markdown_heading_sections(entries, text.splitlines())

    return DocumentOutline(
        source_id=bundle.source_id,
        source_name=bundle.source_name,
        source_kind=bundle.source_kind,
        document_id=doc.id,
        relative_path=doc.relative_path,
        page_count=max(page_numbers) if page_numbers else None,
        line_count=line_count if not page_numbers else None,
        entries=entries[:limit],
    )


class GetDocumentOutlineTool:
    """B04: Browse Markdown/PDF/DOCX headings and Python module/class/function outlines."""

    estimated_tokens = 256
    estimated_ms = 1_000
    spec = ToolSpec(
        name="get_document_outline",
        description=(
            "Return structural outlines (Markdown/DOCX headings, PDF chapters/pages, "
            "Python classes/functions with line ranges). Use before read_context."
        ),
        parameters={
            "type": "object",
            "properties": {
                "source_id": {
                    "type": "string",
                    "minLength": 1,
                    "description": "Optional source_id.",
                },
                "path": {
                    "type": "string",
                    "minLength": 1,
                    "description": "Optional path substring filter.",
                },
                "revision_id": {
                    "type": "string",
                    "minLength": 1,
                    "description": "Optional historical revision_id.",
                },
                "max_depth": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 6,
                    "description": "Max nesting depth (default 3).",
                },
                "limit": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 200,
                    "description": "Max entries per doc (default 80).",
                },
            },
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
        source_id = arguments.get("source_id")
        context.assert_source_authorized(source_id)
        bundles = await self.reader.load_documents(
            context.query_context,
            source_id=source_id,
            path=arguments.get("path"),
            revision_id=arguments.get("revision_id"),
        )
        max_depth = int(arguments.get("max_depth", 3))
        limit = int(arguments.get("limit", 80))
        outlines = [
            _extract_document_outline(b, max_depth=max_depth, limit=limit) for b in bundles[:20]
        ]
        ev_by_id = {ev.id: ev for b in bundles for ev in b.evidences}
        cited_ids: list[str] = []
        seen_cited_ids: set[str] = set()
        records: list[Evidence] = []
        historical: set[str] = set()
        hist_doc_ids = {b.document.id for b in bundles if b.is_historical}
        for outline in outlines:
            for entry in outline.entries:
                if entry.evidence_id and entry.evidence_id not in seen_cited_ids:
                    seen_cited_ids.add(entry.evidence_id)
                    cited_ids.append(entry.evidence_id)
                    ev = ev_by_id.get(entry.evidence_id)
                    if ev is not None:
                        records.append(ev)
                    if outline.document_id in hist_doc_ids:
                        historical.add(entry.evidence_id)
        result = OutlineResult(total_documents=len(bundles), documents=outlines)
        return ToolExecutionResult(
            payload=result.model_dump(mode="json"),
            evidence_ids=cited_ids,
            evidence_records=records,
            historical_evidence_ids=historical,
            hit_count=sum(len(o.entries) for o in outlines),
        )


def _enclosing_python_def_range(text: str, target_line: int) -> tuple[int, int, str] | None:
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return None
    best: tuple[int, int, str] | None = None
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            start = node.lineno
            end = getattr(node, "end_lineno", start) or start
            if start <= target_line <= end:
                span = end - start
                if best is None or span < (best[1] - best[0]):
                    best = (start, end, node.name)
    return best


class ReadContextTool:
    """B05: Expand parent chunks, surrounding chunks, or explicit line/page ranges within budget."""

    estimated_tokens = 384
    estimated_ms = 1_000
    spec = ToolSpec(
        name="read_context",
        description=(
            "Read fuller source context around an evidence_id (mode='parent'|'surrounding') "
            "or read explicit line_start..line_end / page_start..page_end (mode='range')."
        ),
        parameters={
            "type": "object",
            "properties": {
                "mode": {
                    "type": "string",
                    "enum": ["parent", "surrounding", "range"],
                    "description": "parent, surrounding (default), or range.",
                },
                "evidence_id": {
                    "type": "string",
                    "minLength": 1,
                    "description": "Anchor evidence_id (parent/surrounding).",
                },
                "source_id": {
                    "type": "string",
                    "minLength": 1,
                    "description": "Source ID (for range mode).",
                },
                "path": {
                    "type": "string",
                    "minLength": 1,
                    "description": "Relative file path (range mode).",
                },
                "revision_id": {
                    "type": "string",
                    "minLength": 1,
                    "description": "Optional historical revision_id.",
                },
                "line_start": {
                    "type": "integer",
                    "minimum": 1,
                    "description": "1-based start line.",
                },
                "line_end": {
                    "type": "integer",
                    "minimum": 1,
                    "description": "1-based end line.",
                },
                "page_start": {
                    "type": "integer",
                    "minimum": 1,
                    "description": "1-based PDF start page.",
                },
                "page_end": {
                    "type": "integer",
                    "minimum": 1,
                    "description": "1-based PDF end page.",
                },
                "window": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 5,
                    "description": "Neighbor chunks each side (default 2).",
                },
                "max_chars": {
                    "type": "integer",
                    "minimum": 200,
                    "maximum": 16000,
                    "description": "Max returned chars (default 6000).",
                },
            },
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
        raw_mode = str(arguments.get("mode") or "surrounding")
        mode: Literal["parent", "surrounding", "range"] = (
            "parent" if raw_mode == "parent" else "range" if raw_mode == "range" else "surrounding"
        )
        ev_id = arguments.get("evidence_id")
        source_id = arguments.get("source_id")
        path = arguments.get("path")
        revision_id = arguments.get("revision_id")
        max_chars = int(arguments.get("max_chars", 6000))
        window = int(arguments.get("window", 2))
        context.assert_source_authorized(source_id)

        bundle: DocumentBundle | None = None
        anchor_chunk: Chunk | None = None
        anchor_ev: Evidence | None = None

        if ev_id:
            resolved = await self.reader.resolve_evidence_bundle(context.query_context, str(ev_id))
            if resolved is None:
                raise KnowledgeWeaverError(
                    ErrorCode.MISSING_REFERENCE,
                    f"Evidence '{ev_id}' was not found within the authorized scope.",
                    request_id=context.request_id,
                )
            bundle, anchor_chunk, anchor_ev = resolved
            context.assert_source_authorized(bundle.source_id)
            if source_id is not None and bundle.source_id != str(source_id):
                raise KnowledgeWeaverError(
                    ErrorCode.MISSING_REFERENCE,
                    f"Evidence '{ev_id}' does not belong to source '{source_id}'.",
                    request_id=context.request_id,
                )
        else:
            bundles = await self.reader.load_documents(
                context.query_context,
                source_id=source_id,
                path=path,
                revision_id=revision_id,
            )
            if not bundles:
                raise KnowledgeWeaverError(
                    ErrorCode.MISSING_REFERENCE,
                    "No authorized document matched the requested source_id/path.",
                    request_id=context.request_id,
                )
            bundle = bundles[0]

        passages: list[ContextPassage] = []
        evidence_records: list[Evidence] = []
        evidence_ids: list[str] = []
        seen_evidence_ids: set[str] = set()
        historical_ids: set[str] = set()
        truncated = False
        used_chars = 0

        def _record_evidence(ev: Evidence | None) -> None:
            if ev is not None and ev.id not in seen_evidence_ids:
                seen_evidence_ids.add(ev.id)
                evidence_ids.append(ev.id)
                evidence_records.append(ev)
                if bundle.is_historical:
                    historical_ids.add(ev.id)

        def _append_passage(
            *,
            chunk: Chunk | None,
            ev: Evidence | None,
            text_val: str,
            locator: dict[str, Any],
            is_parent: bool = False,
        ) -> None:
            nonlocal used_chars, truncated
            if used_chars >= max_chars:
                truncated = True
                return
            remaining = max_chars - used_chars
            body = text_val
            if len(body) > remaining:
                body = body[:remaining]
                truncated = True
            used_chars += len(body)
            passages.append(
                ContextPassage(
                    chunk_id=chunk.id if chunk else None,
                    evidence_id=ev.id if ev else None,
                    source_id=bundle.source_id,
                    source_name=bundle.source_name,
                    relative_path=bundle.document.relative_path,
                    is_parent=is_parent,
                    locator=locator,
                    text=body,
                )
            )
            _record_evidence(ev)

        doc_text = bundle.document.normalized_text
        doc_lines = doc_text.splitlines()
        ordered_leaves = sorted(
            [c for c in bundle.chunks if c.is_leaf],
            key=lambda c: (
                min((s.document_start for s in c.spans), default=0),
                c.id,
            ),
        )
        chunks_by_id = {c.id: c for c in bundle.chunks}

        if mode == "range":
            page_start = arguments.get("page_start")
            page_end = arguments.get("page_end")
            line_start = arguments.get("line_start")
            line_end = arguments.get("line_end")
            if page_start is not None or page_end is not None:
                p_start = int(page_start or 1)
                p_end = int(page_end or p_start)
                if p_end < p_start:
                    p_start, p_end = p_end, p_start
                for chunk in ordered_leaves:
                    pg = _chunk_page(chunk)
                    if pg is not None and p_start <= pg <= p_end:
                        ev = _evidence_for_chunk(bundle, chunk.id)
                        loc = (
                            ev.locator.model_dump(mode="json")
                            if ev
                            else {"kind": "pdf", "page": pg}
                        )
                        _append_passage(chunk=chunk, ev=ev, text_val=chunk.text, locator=loc)
            else:
                total_lines = max(1, len(doc_lines))
                l_start = int(line_start or 1)
                l_end = int(line_end if line_end is not None else min(total_lines, l_start + 80))
                if l_end < l_start:
                    l_start, l_end = l_end, l_start
                l_start = max(1, min(l_start, total_lines))
                l_end = max(l_start, min(l_end, total_lines))
                loc_kind = "python" if _is_python_document(bundle) else "markdown"

                # For non-Python documents (e.g. Markdown) spanning multiple disjoint leaf chunks,
                # emit one passage per overlapping leaf so heading and body lines each carry their
                # exact evidence_id and locator instead of collapsing body text onto a line-1 heading.
                emitted_per_leaf = False
                if not _is_python_document(bundle):
                    leaf_slices: list[tuple[int, int, Chunk, Evidence | None]] = []
                    for chunk in ordered_leaves:
                        c_start, c_end = _chunk_line_span(chunk, doc_text)
                        if c_end < l_start or c_start > l_end:
                            continue
                        cl_start = max(l_start, c_start)
                        cl_end = min(l_end, c_end)
                        leaf_slices.append(
                            (cl_start, cl_end, chunk, _evidence_for_chunk(bundle, chunk.id))
                        )
                    leaf_slices.sort(key=lambda item: (item[0], item[1], item[2].id))
                    disjoint = all(
                        leaf_slices[i][1] < leaf_slices[i + 1][0]
                        for i in range(len(leaf_slices) - 1)
                    )
                    if len(leaf_slices) >= 2 and disjoint:
                        covered_lines: set[int] = set()
                        for cl_start, cl_end, _, _ in leaf_slices:
                            covered_lines.update(range(cl_start, cl_end + 1))
                        non_blank_lines = {
                            ln
                            for ln in range(l_start, l_end + 1)
                            if ln <= len(doc_lines) and doc_lines[ln - 1].strip()
                        }
                        if non_blank_lines.issubset(covered_lines):
                            for cl_start, cl_end, chunk, leaf_ev in leaf_slices:
                                leaf_text = "\n".join(doc_lines[cl_start - 1 : cl_end])
                                _append_passage(
                                    chunk=chunk,
                                    ev=leaf_ev,
                                    text_val=leaf_text,
                                    locator={
                                        "kind": loc_kind,
                                        "path": bundle.document.relative_path,
                                        "line_start": cl_start,
                                        "line_end": cl_end,
                                    },
                                )
                            emitted_per_leaf = True

                if not emitted_per_leaf:
                    snippet = "\n".join(doc_lines[l_start - 1 : l_end]) if doc_lines else ""
                    # Collect every overlapping leaf evidence in range for complete citation fidelity.
                    overlapping_pairs: list[tuple[int, int, str, Evidence]] = []
                    for ev in bundle.evidences:
                        ev_loc = ev.locator
                        if isinstance(ev_loc, (PythonLocator, MarkdownLocator)) and not (
                            ev_loc.line_end < l_start or ev_loc.line_start > l_end
                        ):
                            overlapping_pairs.append((ev_loc.line_start, -len(ev.quote), ev.id, ev))
                    overlapping_pairs.sort(key=lambda item: (item[0], item[1], item[2]))
                    overlapping_ev = [item[3] for item in overlapping_pairs]
                    substantive_ev = [
                        ev for ev in overlapping_ev if not _is_markdown_heading_evidence(ev)
                    ]
                    primary_ev = (
                        substantive_ev[0]
                        if substantive_ev
                        else (
                            overlapping_ev[0]
                            if overlapping_ev
                            else _resolve_evidence_for_slice(
                                bundle, line_start=l_start, line_end=l_end
                            )
                        )
                    )
                    _append_passage(
                        chunk=None,
                        ev=primary_ev,
                        text_val=snippet,
                        locator={
                            "kind": loc_kind,
                            "path": bundle.document.relative_path,
                            "line_start": l_start,
                            "line_end": l_end,
                        },
                    )
                    for extra_ev in overlapping_ev[:8]:
                        if primary_ev is None or extra_ev.id != primary_ev.id:
                            _record_evidence(extra_ev)
        elif mode == "parent":
            if anchor_chunk is None:
                raise KnowledgeWeaverError(
                    ErrorCode.INVALID_INPUT,
                    "read_context(mode='parent') requires an evidence_id.",
                    request_id=context.request_id,
                )
            parent = chunks_by_id.get(anchor_chunk.parent_id) if anchor_chunk.parent_id else None
            if parent is not None:
                # Attach child evidence records under this parent so citations stay grounded.
                child_chunks = [c for c in ordered_leaves if c.parent_id == parent.id]
                p_ev = anchor_ev or _evidence_for_chunk(bundle, anchor_chunk.id)
                loc = (
                    parent.spans[0].locator.model_dump(mode="json")
                    if parent.spans
                    else (p_ev.locator.model_dump(mode="json") if p_ev else {})
                )
                _append_passage(
                    chunk=parent, ev=p_ev, text_val=parent.text, locator=loc, is_parent=True
                )
                for ch in child_chunks:
                    _record_evidence(_evidence_for_chunk(bundle, ch.id))
            elif _is_python_document(bundle):
                target_line = _chunk_line_span(anchor_chunk, doc_text)[0]
                enclosing = _enclosing_python_def_range(doc_text, target_line)
                if enclosing is not None:
                    e_start, e_end, qual = enclosing
                    snippet = "\n".join(doc_lines[e_start - 1 : e_end])
                    _append_passage(
                        chunk=anchor_chunk,
                        ev=anchor_ev,
                        text_val=snippet,
                        locator={
                            "kind": "python",
                            "path": bundle.document.relative_path,
                            "line_start": e_start,
                            "line_end": e_end,
                            "qualname": qual,
                        },
                        is_parent=True,
                    )
                    for ev in bundle.evidences:
                        ev_loc = ev.locator
                        if isinstance(ev_loc, PythonLocator) and not (
                            ev_loc.line_end < e_start or ev_loc.line_start > e_end
                        ):
                            _record_evidence(ev)
                else:
                    loc = anchor_ev.locator.model_dump(mode="json") if anchor_ev else {}
                    _append_passage(
                        chunk=anchor_chunk, ev=anchor_ev, text_val=anchor_chunk.text, locator=loc
                    )
            elif anchor_ev is not None and _is_markdown_heading_evidence(anchor_ev):
                assert isinstance(anchor_ev.locator, MarkdownLocator)
                sec_range = _markdown_section_range_for_line(
                    doc_lines, anchor_ev.locator.line_start
                )
                if sec_range is not None and sec_range[1] > sec_range[0]:
                    s_start, s_end = sec_range
                    section_leaves = [
                        ch
                        for ch in ordered_leaves
                        if not (
                            _chunk_line_span(ch, doc_text)[1] < s_start
                            or _chunk_line_span(ch, doc_text)[0] > s_end
                        )
                    ]
                    if section_leaves:
                        for ch in section_leaves:
                            ch_ev = (
                                anchor_ev
                                if ch.id == anchor_chunk.id
                                else _evidence_for_chunk(bundle, ch.id)
                            )
                            ch_loc = (
                                ch_ev.locator.model_dump(mode="json")
                                if ch_ev is not None
                                else (ch.spans[0].locator.model_dump(mode="json") if ch.spans else {})
                            )
                            _append_passage(
                                chunk=ch,
                                ev=ch_ev,
                                text_val=ch.text,
                                locator=ch_loc,
                                is_parent=(ch.id == anchor_chunk.id),
                            )
                    else:
                        snippet = "\n".join(doc_lines[s_start - 1 : s_end])
                        _append_passage(
                            chunk=anchor_chunk,
                            ev=anchor_ev,
                            text_val=snippet,
                            locator={
                                "kind": "markdown",
                                "path": bundle.document.relative_path,
                                "line_start": s_start,
                                "line_end": s_end,
                            },
                            is_parent=True,
                        )
                else:
                    loc = anchor_ev.locator.model_dump(mode="json")
                    _append_passage(
                        chunk=anchor_chunk, ev=anchor_ev, text_val=anchor_chunk.text, locator=loc
                    )
            else:
                loc = anchor_ev.locator.model_dump(mode="json") if anchor_ev else {}
                _append_passage(
                    chunk=anchor_chunk, ev=anchor_ev, text_val=anchor_chunk.text, locator=loc
                )
        else:
            # surrounding mode
            if anchor_chunk is None:
                selected = ordered_leaves[: max(1, window * 2 + 1)]
            else:
                idx = next(
                    (i for i, c in enumerate(ordered_leaves) if c.id == anchor_chunk.id),
                    -1,
                )
                if idx < 0:
                    selected = [anchor_chunk]
                else:
                    lo = max(0, idx - window)
                    hi = min(len(ordered_leaves), idx + window + 1)
                    selected = ordered_leaves[lo:hi]
            for ch in selected:
                ev = (
                    anchor_ev
                    if (anchor_chunk and ch.id == anchor_chunk.id and anchor_ev)
                    else _evidence_for_chunk(bundle, ch.id)
                )
                loc = (
                    ev.locator.model_dump(mode="json")
                    if ev is not None
                    else (ch.spans[0].locator.model_dump(mode="json") if ch.spans else {})
                )
                _append_passage(chunk=ch, ev=ev, text_val=ch.text, locator=loc)

        result = ContextReadResult(
            mode=mode,
            source_id=bundle.source_id,
            source_name=bundle.source_name,
            relative_path=bundle.document.relative_path,
            revision_id=bundle.revision_id,
            commit_sha=bundle.commit_sha,
            is_historical=bundle.is_historical,
            anchor_evidence_id=anchor_ev.id if anchor_ev else None,
            truncated=truncated,
            passages=passages,
        )
        return ToolExecutionResult(
            payload=result.model_dump(mode="json"),
            evidence_ids=evidence_ids,
            evidence_records=evidence_records,
            historical_evidence_ids=historical_ids,
            hit_count=len(passages),
        )


def _validate_safe_regex(pattern: str, request_id: str | None) -> None:
    """Reject regex constructs prone to catastrophic backtracking."""
    group_has_quantifier: list[bool] = [False]
    group_has_alternation: list[bool] = [False]
    in_char_class = False
    escaped = False
    idx = 0
    length = len(pattern)
    while idx < length:
        ch = pattern[idx]
        if escaped:
            escaped = False
            idx += 1
            continue
        if ch == "\\":
            escaped = True
            idx += 1
            continue
        if in_char_class:
            if ch == "]":
                in_char_class = False
            idx += 1
            continue
        if ch == "[":
            in_char_class = True
            idx += 1
            continue
        if ch == "(":
            group_has_quantifier.append(False)
            group_has_alternation.append(False)
            idx += 1
            continue
        if ch == "|":
            group_has_alternation[-1] = True
            idx += 1
            continue
        if ch == ")":
            inner_quantified = group_has_quantifier.pop() if len(group_has_quantifier) > 1 else False
            inner_alternation = (
                group_has_alternation.pop() if len(group_has_alternation) > 1 else False
            )
            next_idx = idx + 1
            group_quantified = False
            if next_idx < length and pattern[next_idx] in {"*", "+", "{"}:
                group_quantified = True
            if (inner_quantified or inner_alternation) and group_quantified:
                raise KnowledgeWeaverError(
                    ErrorCode.INVALID_INPUT,
                    "Nested quantified or repeated-alternation regex groups are not permitted in grep.",
                    request_id=request_id,
                )
            if inner_quantified or group_quantified:
                group_has_quantifier[-1] = True
            idx += 1
            continue
        if ch in {"*", "+", "{"}:
            if ch == "{":
                close = pattern.find("}", idx + 1)
                if close != -1 and "," in pattern[idx + 1 : close]:
                    group_has_quantifier[-1] = True
            else:
                group_has_quantifier[-1] = True
        idx += 1


class GrepTextTool:
    """B06: True literal and regex multi-file search with line context and grounded Evidence."""

    estimated_tokens = 256
    estimated_ms = 1_000
    spec = ToolSpec(
        name="grep_text",
        description=(
            "Exact literal or regex search inside file CONTENTS (not filenames) for constants, "
            "env vars, config keys, error codes, or exact strings. Use max_matches (not top_k)."
        ),
        parameters={
            "type": "object",
            "properties": {
                "pattern": {
                    "type": "string",
                    "minLength": 1,
                    "description": "Literal string or regex.",
                },
                "regex": {
                    "type": "boolean",
                    "description": "Regex mode (default false).",
                },
                "case_sensitive": {
                    "type": "boolean",
                    "description": "Case-sensitive (default true).",
                },
                "source_id": {
                    "type": "string",
                    "minLength": 1,
                    "description": "Optional source_id filter.",
                },
                "path_glob": {
                    "type": "string",
                    "minLength": 1,
                    "description": "Optional path glob (e.g. '*.py').",
                },
                "revision_id": {
                    "type": "string",
                    "minLength": 1,
                    "description": "Optional historical revision_id.",
                },
                "context_lines": {
                    "type": "integer",
                    "minimum": 0,
                    "maximum": 5,
                    "description": "Context lines before/after (default 2).",
                },
                "max_matches": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 50,
                    "description": "Max matches (default 20).",
                },
            },
            "required": ["pattern"],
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
        pattern_text = str(arguments["pattern"])
        if len(pattern_text) > 500:
            raise KnowledgeWeaverError(
                ErrorCode.INVALID_INPUT,
                "grep pattern exceeds the 500-character limit.",
                request_id=context.request_id,
            )
        is_regex = bool(arguments.get("regex", False))
        case_sensitive = bool(arguments.get("case_sensitive", True))
        source_id = arguments.get("source_id")
        raw_glob = arguments.get("path_glob")
        path_glob = str(raw_glob).replace("\\", "/") if raw_glob else None
        if path_glob is not None and (
            len(path_glob) > 256 or (path_glob.count("*") + path_glob.count("?")) > 8
        ):
            raise KnowledgeWeaverError(
                ErrorCode.INVALID_INPUT,
                "path_glob exceeds allowed length or wildcard complexity.",
                request_id=context.request_id,
            )
        revision_id = arguments.get("revision_id")
        context_lines = int(arguments.get("context_lines", 2))
        max_matches = int(arguments.get("max_matches", 20))
        context.assert_source_authorized(source_id)

        flags = 0 if case_sensitive else re.IGNORECASE
        if is_regex:
            _validate_safe_regex(pattern_text, context.request_id)
        raw_expr = pattern_text if is_regex else re.escape(pattern_text)
        try:
            compiled = re.compile(raw_expr, flags)
        except re.error as exc:
            raise KnowledgeWeaverError(
                ErrorCode.INVALID_INPUT,
                f"Invalid grep regular expression: {exc}",
                request_id=context.request_id,
            ) from exc

        bundles = await self.reader.load_documents(
            context.query_context,
            source_id=source_id,
            revision_id=revision_id,
        )
        matches: list[GrepMatch] = []
        evidence_ids: list[str] = []
        seen_evidence_ids: set[str] = set()
        evidence_records: list[Evidence] = []
        historical_ids: set[str] = set()
        total_found = 0
        truncated = False

        for bundle in bundles:
            if len(matches) >= max_matches:
                truncated = True
                break
            rel_path = bundle.document.relative_path.replace("\\", "/")
            if path_glob and not (
                fnmatch.fnmatch(rel_path, path_glob)
                or fnmatch.fnmatch(rel_path.rsplit("/", 1)[-1], path_glob)
            ):
                continue
            lines = bundle.document.normalized_text.splitlines()
            for idx, line in enumerate(lines):
                m = compiled.search(line)
                if m is None:
                    continue
                total_found += 1
                if len(matches) >= max_matches:
                    truncated = True
                    break
                line_no = idx + 1
                ev = _best_evidence_for_line(bundle, line_no)
                if ev is not None and ev.id not in seen_evidence_ids:
                    seen_evidence_ids.add(ev.id)
                    evidence_ids.append(ev.id)
                    evidence_records.append(ev)
                    if bundle.is_historical:
                        historical_ids.add(ev.id)
                loc = (
                    ev.locator.model_dump(mode="json")
                    if ev is not None
                    else {
                        "kind": "python" if rel_path.endswith(".py") else "markdown",
                        "path": rel_path,
                        "line_start": line_no,
                        "line_end": line_no,
                    }
                )
                ctx_before = lines[max(0, idx - context_lines) : idx]
                ctx_after = lines[idx + 1 : min(len(lines), idx + 1 + context_lines)]
                if ev is not None and _is_markdown_heading_evidence(ev) and ctx_after:
                    for offset, after_line in enumerate(ctx_after, start=1):
                        if not after_line.strip():
                            continue
                        after_ev = _best_evidence_for_line(bundle, line_no + offset)
                        if (
                            after_ev is not None
                            and after_ev.id not in seen_evidence_ids
                            and not _is_markdown_heading_evidence(after_ev)
                        ):
                            seen_evidence_ids.add(after_ev.id)
                            evidence_ids.append(after_ev.id)
                            evidence_records.append(after_ev)
                            if bundle.is_historical:
                                historical_ids.add(after_ev.id)
                matches.append(
                    GrepMatch(
                        source_id=bundle.source_id,
                        source_name=bundle.source_name,
                        document_id=bundle.document.id,
                        relative_path=rel_path,
                        revision_id=bundle.revision_id,
                        line_number=line_no,
                        column_start=m.start() + 1,
                        column_end=m.end() + 1,
                        line_text=line[:400],
                        context_before=[item[:300] for item in ctx_before],
                        context_after=[item[:300] for item in ctx_after],
                        evidence_id=ev.id if ev else None,
                        locator=loc,
                    )
                )

        result = GrepResult(
            pattern=pattern_text,
            regex=is_regex,
            case_sensitive=case_sensitive,
            total_matches=total_found,
            truncated=truncated or total_found > len(matches),
            matches=matches,
        )
        return ToolExecutionResult(
            payload=result.model_dump(mode="json"),
            evidence_ids=evidence_ids,
            evidence_records=evidence_records,
            historical_evidence_ids=historical_ids,
            hit_count=len(matches),
        )
