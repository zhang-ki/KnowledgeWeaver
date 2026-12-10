"""Unified registry and execution contracts for extended Agent Function Calling tools."""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

from jsonschema import Draft202012Validator

from knowledge_weaver.core.errors import ErrorCode, KnowledgeWeaverError
from knowledge_weaver.models import Evidence, QueryContext
from knowledge_weaver.providers.tool_calling import ToolSpec

_FORBIDDEN_SCOPE_KEYS = frozenset({"corpus_id", "generation_id", "source_ids"})


@dataclass(slots=True)
class ToolExecutionResult:
    """Standardized result returned by an extended Agent tool handler."""

    payload: dict[str, Any]
    evidence_ids: list[str] = field(default_factory=list)
    evidence_records: list[Evidence] = field(default_factory=list)
    historical_evidence_ids: set[str] = field(default_factory=set)
    hit_count: int = 0
    path_count: int = 0


@dataclass(slots=True)
class ToolExecutionContext:
    """Authorized execution scope passed by AgentServiceImpl to every extended tool."""

    query_context: QueryContext
    request_id: str | None = None
    allowed_source_ids: frozenset[str] | None = None
    timeout_seconds: float = 30.0
    llm_summarizer: Callable[[str, str], Awaitable[str | None]] | None = None

    def assert_source_authorized(self, source_id: str | None) -> None:
        if source_id is None or self.allowed_source_ids is None:
            return
        if source_id not in self.allowed_source_ids:
            raise KnowledgeWeaverError(
                ErrorCode.MISSING_REFERENCE,
                f"Source '{source_id}' is outside the authorized query scope.",
                request_id=self.request_id,
            )


@runtime_checkable
class ExtendedToolHandler(Protocol):
    """Protocol for non-retriever Agent tools (discovery, read, grep, diff, call graph)."""

    spec: ToolSpec
    estimated_tokens: int
    estimated_ms: int

    async def execute(
        self,
        arguments: Mapping[str, Any],
        context: ToolExecutionContext,
    ) -> ToolExecutionResult: ...


class ExtendedToolRegistry:
    """Registry holding extended Function Calling tools with strict JSON Schema validation."""

    def __init__(self, handlers: Mapping[str, ExtendedToolHandler] | None = None) -> None:
        self._handlers: dict[str, ExtendedToolHandler] = {}
        self._validators: dict[str, Draft202012Validator] = {}
        if handlers:
            for name, handler in handlers.items():
                self.register(handler, name=name)

    def register(self, handler: ExtendedToolHandler, *, name: str | None = None) -> None:
        tool_name = name or handler.spec.name
        if tool_name != handler.spec.name:
            raise ValueError(f"Handler name mismatch: {tool_name!r} != {handler.spec.name!r}")
        Draft202012Validator.check_schema(handler.spec.parameters)
        self._handlers[tool_name] = handler
        self._validators[tool_name] = Draft202012Validator(handler.spec.parameters)

    def __contains__(self, name: str) -> bool:
        return name in self._handlers

    def __len__(self) -> int:
        return len(self._handlers)

    def names(self) -> list[str]:
        return list(self._handlers.keys())

    def specs(self) -> dict[str, ToolSpec]:
        return {name: handler.spec for name, handler in self._handlers.items()}

    def get(self, name: str) -> ExtendedToolHandler | None:
        return self._handlers.get(name)

    def validate_arguments(
        self,
        name: str,
        arguments: Mapping[str, Any],
        *,
        request_id: str | None = None,
    ) -> dict[str, Any]:
        validator = self._validators.get(name)
        if validator is None:
            raise KnowledgeWeaverError(
                ErrorCode.SCHEMA_INVALID,
                f"model requested unregistered extended tool '{name}'",
                request_id=request_id,
            )
        if not isinstance(arguments, Mapping):
            raise KnowledgeWeaverError(
                ErrorCode.SCHEMA_INVALID,
                f"tool '{name}' arguments must be a JSON object",
                request_id=request_id,
            )
        forbidden = _FORBIDDEN_SCOPE_KEYS.intersection(arguments.keys())
        if forbidden:
            raise KnowledgeWeaverError(
                ErrorCode.SCHEMA_INVALID,
                f"tool '{name}' arguments must not override scope keys: {sorted(forbidden)}",
                request_id=request_id,
            )
        normalized = dict(arguments)
        errors = sorted(validator.iter_errors(normalized), key=lambda err: list(err.path))
        if errors:
            first = errors[0]
            path = ".".join(str(part) for part in first.path) or "<root>"
            raise KnowledgeWeaverError(
                ErrorCode.SCHEMA_INVALID,
                f"tool '{name}' argument validation failed at {path}: {first.message}",
                request_id=request_id,
            )
        return normalized

    async def execute(
        self,
        name: str,
        arguments: Mapping[str, Any],
        context: ToolExecutionContext,
    ) -> ToolExecutionResult:
        handler = self._handlers.get(name)
        if handler is None:
            raise KnowledgeWeaverError(
                ErrorCode.SCHEMA_INVALID,
                f"extended tool '{name}' is not registered",
                request_id=context.request_id,
            )
        normalized = self.validate_arguments(name, arguments, request_id=context.request_id)
        return await handler.execute(normalized, context)
