from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from knowledge_weaver.models import GraphOptions, SourceKind


class ApiModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class SourceCreate(ApiModel):
    path: str = Field(min_length=1, max_length=2048)
    kind: SourceKind
    corpus_id: str | None = None
    display_name: str | None = Field(default=None, max_length=120)
    license: str | None = Field(default=None, max_length=500)


class SourceView(ApiModel):
    id: str
    corpus_id: str
    kind: SourceKind
    display_name: str
    license: str | None = None
    indexed: bool = False
    origin_type: Literal["local", "github"] = "local"
    active_generation_id: str | None = None
    document_count: int = 0
    file_count: int = 0
    revision_count: int = 0
    latest_revision_id: str | None = None
    latest_commit_sha: str | None = None
    github: dict[str, Any] | None = None


class GitHubSourceCreate(ApiModel):
    repo_url: str = Field(min_length=1, max_length=2048)
    ref_kind: Literal["branch", "tag", "commit"] | None = None
    ref_name: str | None = Field(default=None, max_length=256)
    kind: SourceKind = SourceKind.python_repo
    corpus_id: str | None = None
    display_name: str | None = Field(default=None, max_length=120)
    license: str | None = Field(default=None, max_length=500)
    is_private: bool = False
    token: str | None = Field(default=None, max_length=512, repr=False)
    ingest_immediately: bool = True
    idempotency_key: str | None = Field(default=None, min_length=1, max_length=200)
    strict: bool = False
    retry_failed: bool = False


class SourceRefreshCreate(ApiModel):
    idempotency_key: str = Field(min_length=1, max_length=200)
    corpus_id: str | None = None
    ref_kind: Literal["branch", "tag", "commit"] | None = None
    ref_name: str | None = Field(default=None, max_length=256)
    token: str | None = Field(default=None, max_length=512, repr=False)
    strict: bool = False
    retry_failed: bool = False


class VersionDiffCreate(ApiModel):
    from_revision_id: str | None = None
    to_revision_id: str | None = None
    detail_level: Literal["summary", "standard", "full"] = "standard"
    path: str | None = None
    include_impact: bool = True
    use_llm_summary: bool = False
    corpus_id: str | None = None


class ContextReadCreate(ApiModel):
    mode: Literal["parent", "surrounding", "range"] = "surrounding"
    evidence_id: str | None = None
    source_id: str | None = None
    path: str | None = None
    revision_id: str | None = None
    line_start: int | None = Field(default=None, ge=1)
    line_end: int | None = Field(default=None, ge=1)
    page_start: int | None = Field(default=None, ge=1)
    page_end: int | None = Field(default=None, ge=1)
    window: int = Field(default=2, ge=1, le=5)
    max_chars: int = Field(default=6000, ge=200, le=16000)
    corpus_id: str | None = None
    generation_id: str | None = None
    source_ids: list[str] | None = None


class GrepCreate(ApiModel):
    pattern: str = Field(min_length=1, max_length=2_000)
    regex: bool = False
    case_sensitive: bool = True
    source_id: str | None = None
    path_glob: str | None = Field(default=None, max_length=256)
    revision_id: str | None = None
    context_lines: int = Field(default=2, ge=0, le=5)
    max_matches: int = Field(default=20, ge=1, le=50)
    corpus_id: str | None = None
    generation_id: str | None = None
    source_ids: list[str] | None = None


class IngestionCreate(ApiModel):
    source_id: str
    idempotency_key: str = Field(min_length=1, max_length=200)
    corpus_id: str | None = None
    strict: bool = True
    retry_failed: bool = False


class DeleteSource(ApiModel):
    idempotency_key: str = Field(min_length=1, max_length=200)
    corpus_id: str | None = None
    retry_failed: bool = False


class JobView(ApiModel):
    job_id: str
    operation: str
    state: str
    result: dict[str, Any] | None = None


class RetrievalCreate(ApiModel):
    query: str = Field(min_length=1, max_length=20_000)
    corpus_id: str | None = None
    generation_id: str | None = None
    source_ids: list[str] | None = None
    channel: Literal["bm25", "dense", "symbol", "entity", "graph", "hybrid"] = "hybrid"
    top_k: int = Field(default=10, ge=1, le=100)
    graph_options: GraphOptions | None = None


class ConversationTurn(ApiModel):
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=2_000)


class InvestigationCreate(ApiModel):
    query: str = Field(min_length=1, max_length=20_000)
    corpus_id: str | None = None
    generation_id: str | None = None
    source_ids: list[str] | None = None
    conversation_history: list[ConversationTurn] | None = Field(default=None, max_length=12)
    conversation_summary: str | None = Field(default=None, max_length=2_500)
    previous_conversation_summary: str | None = Field(default=None, max_length=2_500)
    turns_to_compress: list[ConversationTurn] | None = Field(default=None, max_length=24)
    scope_changed: bool = False
    operation: Literal["QNA", "INVESTIGATION"] | None = None
    enable_intent_recognition: bool | None = None
    idempotency_key: str = Field(min_length=1, max_length=200)
    max_steps: int = Field(default=6, ge=1, le=12)
    max_tool_calls: int = Field(default=12, ge=1, le=12)
    max_llm_calls: int = Field(default=10, ge=1, le=20)
    max_total_tokens: int = Field(default=48_000, ge=1, le=128_000)
    max_graph_edges: int = Field(default=200, ge=1, le=200)
    timeout_seconds: int = Field(default=300, ge=5, le=600)
    retry_failed: bool = False

    @field_validator("source_ids")
    @classmethod
    def unique_sources(cls, value: list[str] | None) -> list[str] | None:
        if value is not None and len(value) != len(set(value)):
            raise ValueError("source_ids must be unique")
        return value


class ExperimentEvidence(ApiModel):
    evidence_set: str
    status: str
    summary: str
    provenance: str
    provenance_sha256: str
    rows: list[dict[str, Any]]
    limitations: list[str]
    training_policy: str
