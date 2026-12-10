"""Typed DTOs for extended Agent tools, GitHub sources, revisions, diffs, and call graphs."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class EvolutionModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class GitHubRepoMetadata(EvolutionModel):
    repo_url: str
    owner: str
    repo_name: str
    ref_kind: Literal["branch", "tag", "commit"] = "branch"
    ref_name: str | None = None
    default_branch: str | None = None
    is_private: bool = False
    last_commit_sha: str | None = None
    last_synced_at: datetime | None = None


class SourceSummary(EvolutionModel):
    source_id: str
    corpus_id: str
    display_name: str
    kind: str
    origin_type: Literal["local", "github"] = "local"
    logical_uri: str
    index_status: Literal["indexed", "pending", "deleted"]
    active_generation_id: str | None = None
    document_count: int = 0
    file_count: int = 0
    revision_count: int = 0
    latest_revision_id: str | None = None
    latest_commit_sha: str | None = None
    github: GitHubRepoMetadata | None = None
    created_at: datetime | None = None


class SourceListResult(EvolutionModel):
    corpus_id: str
    active_generation_id: str | None = None
    total_count: int
    offset: int = 0
    limit: int = 50
    sources: list[SourceSummary] = Field(default_factory=list)


class OutlineEntry(EvolutionModel):
    structure_id: str
    kind: str
    title: str
    level: int = 1
    qualname: str | None = None
    page: int | None = None
    line_start: int | None = None
    line_end: int | None = None
    evidence_id: str | None = None


class DocumentOutline(EvolutionModel):
    source_id: str
    source_name: str
    source_kind: str
    document_id: str
    relative_path: str
    page_count: int | None = None
    line_count: int | None = None
    entries: list[OutlineEntry] = Field(default_factory=list)


class OutlineResult(EvolutionModel):
    total_documents: int
    documents: list[DocumentOutline] = Field(default_factory=list)


class ContextPassage(EvolutionModel):
    chunk_id: str | None = None
    evidence_id: str | None = None
    source_id: str
    source_name: str
    relative_path: str
    is_parent: bool = False
    locator: dict[str, Any]
    text: str


class ContextReadResult(EvolutionModel):
    mode: Literal["parent", "surrounding", "range"]
    source_id: str
    source_name: str
    relative_path: str
    revision_id: str | None = None
    commit_sha: str | None = None
    is_historical: bool = False
    anchor_evidence_id: str | None = None
    truncated: bool = False
    passages: list[ContextPassage] = Field(default_factory=list)


class GrepMatch(EvolutionModel):
    source_id: str
    source_name: str
    document_id: str
    relative_path: str
    revision_id: str | None = None
    line_number: int
    column_start: int
    column_end: int
    line_text: str
    context_before: list[str] = Field(default_factory=list)
    context_after: list[str] = Field(default_factory=list)
    evidence_id: str | None = None
    locator: dict[str, Any] = Field(default_factory=dict)


class GrepResult(EvolutionModel):
    pattern: str
    regex: bool = False
    case_sensitive: bool = True
    total_matches: int
    truncated: bool = False
    matches: list[GrepMatch] = Field(default_factory=list)


class SourceRevisionRecord(EvolutionModel):
    revision_id: str
    source_id: str
    source_version_id: str | None = None
    origin_type: Literal["local", "github"] = "local"
    commit_sha: str | None = None
    tree_sha: str | None = None
    branch: str | None = None
    tag: str | None = None
    parent_commit: str | None = None
    parent_revision_id: str | None = None
    manifest_hash: str
    imported_at: datetime
    revision_status: Literal["ready", "building", "failed", "superseded"] = "ready"
    file_count: int = 0
    is_current: bool = False
    generation_ids: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


class RevisionListResult(EvolutionModel):
    source_id: str
    source_name: str
    total_revisions: int
    offset: int = 0
    limit: int = 50
    has_more: bool = False
    next_offset: int | None = None
    current_revision_id: str | None = None
    revisions: list[SourceRevisionRecord] = Field(default_factory=list)


class FileDiffEntry(EvolutionModel):
    path: str
    previous_path: str | None = None
    change_type: Literal["added", "deleted", "modified", "renamed"]
    lines_added: int = 0
    lines_removed: int = 0
    from_document_id: str | None = None
    to_document_id: str | None = None
    from_evidence_ids: list[str] = Field(default_factory=list)
    to_evidence_ids: list[str] = Field(default_factory=list)


class TextDiffHunk(EvolutionModel):
    path: str
    previous_path: str | None = None
    old_start: int
    old_count: int
    new_start: int
    new_count: int
    lines: list[str] = Field(default_factory=list)
    from_evidence_id: str | None = None
    to_evidence_id: str | None = None


class CodeStructureChange(EvolutionModel):
    path: str
    symbol_kind: Literal["class", "function", "method", "import", "attribute"]
    symbol_name: str
    change_type: Literal["added", "deleted", "modified"]
    detail: str
    old_signature: str | None = None
    new_signature: str | None = None
    old_line_start: int | None = None
    old_line_end: int | None = None
    new_line_start: int | None = None
    new_line_end: int | None = None
    from_evidence_id: str | None = None
    to_evidence_id: str | None = None


class CallRelationChange(EvolutionModel):
    path: str
    caller: str
    callee: str
    change_type: Literal["added", "deleted", "target_changed"]
    previous_callee: str | None = None
    from_evidence_id: str | None = None
    to_evidence_id: str | None = None


class SemanticChangeSummary(EvolutionModel):
    functional_changes: list[str] = Field(default_factory=list)
    structural_changes: list[str] = Field(default_factory=list)
    dependency_changes: list[str] = Field(default_factory=list)
    compatibility_risks: list[str] = Field(default_factory=list)
    narrative: str = ""
    llm_generated: bool = False


class VersionDiffReport(EvolutionModel):
    source_id: str
    source_name: str
    from_revision_id: str
    to_revision_id: str
    from_commit_sha: str | None = None
    to_commit_sha: str | None = None
    detail_level: Literal["summary", "standard", "full"] = "standard"
    file_count_before: int = 0
    file_count_after: int = 0
    files_added: int = 0
    files_deleted: int = 0
    files_modified: int = 0
    files_renamed: int = 0
    file_diffs: list[FileDiffEntry] = Field(default_factory=list)
    text_hunks: list[TextDiffHunk] = Field(default_factory=list)
    code_changes: list[CodeStructureChange] = Field(default_factory=list)
    call_changes: list[CallRelationChange] = Field(default_factory=list)
    semantic_summary: SemanticChangeSummary = Field(default_factory=SemanticChangeSummary)
    evidence_ids: list[str] = Field(default_factory=list)


class CallGraphEdgeItem(EvolutionModel):
    caller: str
    callee: str
    direction: Literal["caller", "callee"]
    depth: int
    path: str
    line_start: int | None = None
    line_end: int | None = None
    evidence_id: str | None = None


class CallGraphReport(EvolutionModel):
    symbol: str
    resolved_symbols: list[str] = Field(default_factory=list)
    source_id: str | None = None
    revision_id: str | None = None
    direction: Literal["callers", "callees", "both"] = "both"
    max_depth: int = 2
    callers: list[CallGraphEdgeItem] = Field(default_factory=list)
    callees: list[CallGraphEdgeItem] = Field(default_factory=list)
    affected_modules: list[str] = Field(default_factory=list)
    evidence_ids: list[str] = Field(default_factory=list)


class ImpactAnalysisReport(EvolutionModel):
    source_id: str
    from_revision_id: str
    to_revision_id: str
    changed_symbols: list[str] = Field(default_factory=list)
    direct_callers: list[CallGraphEdgeItem] = Field(default_factory=list)
    affected_modules: list[str] = Field(default_factory=list)
    added_dependencies: list[str] = Field(default_factory=list)
    removed_dependencies: list[str] = Field(default_factory=list)
    summary: str = ""
    evidence_ids: list[str] = Field(default_factory=list)
