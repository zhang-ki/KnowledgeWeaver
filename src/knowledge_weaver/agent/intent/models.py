"""Strict Pydantic models for explicit intent recognition and dynamic routing."""

from __future__ import annotations

import re
from collections.abc import Sequence
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

KNOWN_TOOL_NAMES: frozenset[str] = frozenset(
    {
        "bm25",
        "dense",
        "symbol",
        "entity",
        "graph",
        "hybrid",
        "list_sources",
        "get_document_outline",
        "read_context",
        "grep_text",
        "list_source_revisions",
        "diff_versions",
        "trace_call_graph",
    }
)

MAX_SECONDARY_INTENTS = 3
MAX_ENTITIES = 12
MAX_ENTITY_LENGTH = 120
MAX_SUGGESTED_TOOLS = 6
MAX_SEARCH_QUERIES = 3
MAX_ORIGINAL_QUERY_LENGTH = 20_000
MAX_REWRITTEN_QUERY_LENGTH = 2_000
MAX_DIRECT_REPLY_LENGTH = 400


class IntentType(StrEnum):
    CHITCHAT = "CHITCHAT"
    SOURCE_DISCOVERY = "SOURCE_DISCOVERY"
    FACT_QA = "FACT_QA"
    DOCUMENT_SUMMARY = "DOCUMENT_SUMMARY"
    CODE_UNDERSTANDING = "CODE_UNDERSTANDING"
    EXACT_LOOKUP = "EXACT_LOOKUP"
    RELATION_ANALYSIS = "RELATION_ANALYSIS"
    VERSION_EVOLUTION = "VERSION_EVOLUTION"
    CONFLICT_ANALYSIS = "CONFLICT_ANALYSIS"
    UNKNOWN = "UNKNOWN"


class QueryComplexity(StrEnum):
    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"


class TaskMode(StrEnum):
    QNA = "QNA"
    INVESTIGATION = "INVESTIGATION"


class ExecutionTier(StrEnum):
    NON_KNOWLEDGE = "NON_KNOWLEDGE"
    LIGHT = "LIGHT"
    STANDARD = "STANDARD"
    DEEP = "DEEP"


NON_SUBSTANTIVE_INTENTS: frozenset[IntentType] = frozenset(
    {IntentType.CHITCHAT, IntentType.UNKNOWN}
)


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


def sanitize_tool_names(
    raw_tools: Sequence[str],
    *,
    allowed_tools: frozenset[str] = KNOWN_TOOL_NAMES,
    limit: int = MAX_SUGGESTED_TOOLS,
) -> tuple[list[str], list[str]]:
    """Filter candidate tool names against known/allowed tools without mutating order.

    Returns ``(valid_tools, rejected_unknown_tools)``.
    """
    valid: list[str] = []
    rejected: list[str] = []
    seen_valid: set[str] = set()
    seen_rejected: set[str] = set()
    for raw in raw_tools:
        name = raw.strip()
        if not name:
            continue
        if name in allowed_tools:
            if name not in seen_valid and len(valid) < limit:
                seen_valid.add(name)
                valid.append(name)
        else:
            if name not in seen_rejected:
                seen_rejected.add(name)
                rejected.append(name[:80])
    return valid, rejected


class PreprocessedInput(_StrictModel):
    """Result of deterministic input hygiene before LLM intent recognition."""

    original_query: str = Field(max_length=MAX_ORIGINAL_QUERY_LENGTH)
    normalized_query: str = Field(max_length=MAX_ORIGINAL_QUERY_LENGTH)
    is_meaningful: bool
    noise_reason: str | None = Field(default=None, max_length=64)
    is_numeric_or_code_token: bool = False
    preserved_tokens: list[str] = Field(default_factory=list, max_length=MAX_ENTITIES)


class IntentResult(_StrictModel):
    """Validated LLM intent recognition output (never directly sets system hard limits)."""

    primary_intent: IntentType
    secondary_intents: list[IntentType] = Field(
        default_factory=list, max_length=MAX_SECONDARY_INTENTS
    )
    entities: list[str] = Field(default_factory=list, max_length=MAX_ENTITIES)
    original_query: str = Field(min_length=1, max_length=MAX_ORIGINAL_QUERY_LENGTH)
    rewritten_query: str = Field(min_length=1, max_length=MAX_REWRITTEN_QUERY_LENGTH)
    requires_context: bool = False
    requires_retrieval: bool = True
    complexity: QueryComplexity = QueryComplexity.MEDIUM
    suggested_tools: list[str] = Field(default_factory=list, max_length=MAX_SUGGESTED_TOOLS)
    search_queries: list[str] = Field(default_factory=list, max_length=MAX_SEARCH_QUERIES)
    direct_reply: str | None = Field(default=None, max_length=MAX_DIRECT_REPLY_LENGTH)

    @field_validator("entities", mode="before")
    @classmethod
    def _clean_entities(cls, value: Any) -> list[str]:
        if value is None:
            return []
        if not isinstance(value, list):
            raise TypeError("entities must be a list of strings")
        cleaned: list[str] = []
        seen: set[str] = set()
        for item in value:
            if not isinstance(item, str):
                continue
            token = item.strip()[:MAX_ENTITY_LENGTH]
            if not token or token in seen:
                continue
            seen.add(token)
            cleaned.append(token)
            if len(cleaned) >= MAX_ENTITIES:
                break
        return cleaned

    @field_validator("suggested_tools")
    @classmethod
    def _validate_suggested_tools(cls, value: list[str]) -> list[str]:
        deduped: list[str] = []
        seen: set[str] = set()
        for item in value:
            name = item.strip()
            if name not in KNOWN_TOOL_NAMES:
                raise ValueError(f"unknown suggested tool name: {item!r}")
            if name not in seen:
                seen.add(name)
                deduped.append(name)
        return deduped

    @field_validator("search_queries", mode="before")
    @classmethod
    def _clean_search_queries(cls, value: Any) -> list[str]:
        if value is None:
            return []
        if not isinstance(value, list):
            return []
        cleaned: list[str] = []
        seen: set[str] = set()
        for item in value:
            if not isinstance(item, str):
                continue
            q = " ".join(item.strip().split())[:MAX_REWRITTEN_QUERY_LENGTH]
            if len(q) < 2:
                continue
            key = q.casefold()
            if key not in seen and len(cleaned) < MAX_SEARCH_QUERIES:
                seen.add(key)
                cleaned.append(q)
        return cleaned

    @field_validator("direct_reply", mode="before")
    @classmethod
    def _clean_direct_reply(cls, value: Any) -> str | None:
        if value is None:
            return None
        if not isinstance(value, str):
            return None
        stripped = value.strip()
        return stripped[:MAX_DIRECT_REPLY_LENGTH] if stripped else None

    @model_validator(mode="after")
    def _normalize_secondary_intents(self) -> IntentResult:
        deduped: list[IntentType] = []
        seen: set[IntentType] = {self.primary_intent}
        for intent in self.secondary_intents:
            if intent in seen or intent in NON_SUBSTANTIVE_INTENTS:
                continue
            seen.add(intent)
            deduped.append(intent)
            if len(deduped) >= MAX_SECONDARY_INTENTS:
                break
        self.secondary_intents = deduped
        return self


class ExecutionPolicy(_StrictModel):
    """Programmatic execution budget & control policy derived by IntentRouter."""

    tier: ExecutionTier
    task_mode: TaskMode
    max_steps: int = Field(ge=0, le=12)
    max_tool_calls: int = Field(ge=0, le=12)
    max_llm_calls: int = Field(ge=1, le=20)
    max_total_tokens: int = Field(ge=1, le=128_000)
    allow_early_stop: bool = True
    first_turn_tool_choice: Literal["required", "auto", "none"] = "required"


class IntentRouteDecision(_StrictModel):
    """Combined programmatic decision handed from IntentRouter to the Agent Planner."""

    intent: IntentResult
    policy: ExecutionPolicy
    preprocessed: PreprocessedInput
    suggested_tools: list[str] = Field(default_factory=list, max_length=MAX_SUGGESTED_TOOLS)
    effective_query: str = Field(max_length=MAX_REWRITTEN_QUERY_LENGTH)
    use_conversation_memory: bool = False
    bypass_retrieval: bool = False
    fallback_triggered: bool = False
    fallback_reason: str | None = Field(default=None, max_length=120)
    sanitized_unknown_tools: list[str] = Field(default_factory=list, max_length=12)
    elapsed_ms: int = Field(default=0, ge=0)
    input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)
    usage_reported: bool = False
    model: str | None = Field(default=None, max_length=120)

    def to_trace_entry(self, *, actual_tools: Sequence[str] | None = None) -> dict[str, Any]:
        """Serialize compact, Phase-2-ready intent trace telemetry without secrets or prompts."""
        return {
            "stage": "intent_recognition",
            "step": 0,
            "turn": 0,
            "protocol": "explicit_intent_router_v1",
            "selected_action": None,
            "stop_reason": None,
            "intent": {
                "primary_intent": self.intent.primary_intent.value,
                "secondary_intents": [item.value for item in self.intent.secondary_intents],
                "entities": list(self.intent.entities),
                "original_query": self.intent.original_query[:500],
                "rewritten_query": self.intent.rewritten_query[:500],
                "requires_context": self.intent.requires_context,
                "requires_retrieval": self.intent.requires_retrieval,
                "complexity": self.intent.complexity.value,
                "execution_tier": self.policy.tier.value,
                "task_mode": self.policy.task_mode.value,
                "bypass_retrieval": self.bypass_retrieval,
                "use_conversation_memory": self.use_conversation_memory,
                "suggested_tools": list(self.suggested_tools),
                "actual_tools": list(actual_tools or []),
                "sanitized_unknown_tools": list(self.sanitized_unknown_tools),
                "fallback_triggered": self.fallback_triggered,
                "fallback_reason": self.fallback_reason,
                "elapsed_ms": self.elapsed_ms,
                "input_tokens": self.input_tokens,
                "output_tokens": self.output_tokens,
                "model": self.model,
                "budget": {
                    "max_steps": self.policy.max_steps,
                    "max_tool_calls": self.policy.max_tool_calls,
                    "max_llm_calls": self.policy.max_llm_calls,
                    "max_total_tokens": self.policy.max_total_tokens,
                },
            },
        }


_EXPLICIT_CODE_IDENTIFIER_RE = re.compile(
    r"`[^`]+`"
    r"|\b[A-Za-z_][A-Za-z0-9_]*_[A-Za-z0-9_]+\b"
    r"|\b[A-Z][a-z0-9]+[A-Z0-9][A-Za-z0-9]*\b"
    r"|\b[a-z]+[A-Z][A-Za-z0-9]*\b"
    r"|\b[A-Za-z_][A-Za-z0-9_]*\.[A-Za-z_][A-Za-z0-9_]*\b"
    r"|\b[A-Za-z_][A-Za-z0-9_]*\(\)"
)
_ASCII_SYMBOL_ENTITY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_.:/-]{1,}$")
_GENERIC_CODE_WORDS = frozenset(
    {
        "code",
        "codes",
        "file",
        "files",
        "class",
        "classes",
        "func",
        "function",
        "functions",
        "method",
        "methods",
        "module",
        "modules",
        "package",
        "repo",
        "repository",
        "python",
        "java",
        "typescript",
        "javascript",
        "readme",
    }
)


def has_explicit_code_identifier(
    intent: IntentResult,
    preprocessed: PreprocessedInput | None = None,
) -> bool:
    """Return True when the query/entities include an explicit code symbol or file identifier."""
    if preprocessed is not None and preprocessed.preserved_tokens:
        for tok in preprocessed.preserved_tokens:
            if _EXPLICIT_CODE_IDENTIFIER_RE.search(tok) or (
                _ASCII_SYMBOL_ENTITY_RE.match(tok) and tok.casefold() not in _GENERIC_CODE_WORDS
            ):
                return True
    combined = f"{intent.original_query} {intent.rewritten_query}"
    if _EXPLICIT_CODE_IDENTIFIER_RE.search(combined):
        return True
    for ent in intent.entities:
        cleaned = ent.strip()
        if (
            cleaned
            and _ASCII_SYMBOL_ENTITY_RE.match(cleaned)
            and cleaned.casefold() not in _GENERIC_CODE_WORDS
        ):
            return True
    return False
