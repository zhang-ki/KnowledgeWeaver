"""Explicit single-call LLM Intent Recognizer with strict schema validation and fail-open fallback."""

from __future__ import annotations

import asyncio
import json
import re
import time
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from pydantic import ValidationError

from knowledge_weaver.core.errors import (
    BudgetExceeded,
    DeadlineExceeded,
    KnowledgeWeaverError,
    ProviderUnavailable,
)
from knowledge_weaver.models import Language, LLMRequest, LLMResult
from knowledge_weaver.providers._common import StructuredResponseInvalid

from .models import (
    KNOWN_TOOL_NAMES,
    MAX_ENTITIES,
    MAX_REWRITTEN_QUERY_LENGTH,
    MAX_SECONDARY_INTENTS,
    MAX_SUGGESTED_TOOLS,
    IntentResult,
    IntentType,
    PreprocessedInput,
    QueryComplexity,
    TaskMode,
    sanitize_tool_names,
)
from .prompts import (
    INTENT_RESPONSE_SCHEMA,
    build_intent_system_prompt,
    build_intent_user_payload,
)

IntentLlmInvoker = Callable[[LLMRequest], Awaitable[LLMResult]]

_JSON_FENCE_RE = re.compile(r"^\s*```(?:json)?\s*(.*?)\s*```\s*$", re.DOTALL | re.IGNORECASE)


@dataclass(frozen=True, slots=True)
class IntentRecognizerConfig:
    timeout_seconds: float = 8.0
    max_output_tokens: int = 384


@dataclass(frozen=True, slots=True)
class IntentRecognitionOutcome:
    intent: IntentResult
    fallback_triggered: bool = False
    fallback_reason: str | None = None
    sanitized_unknown_tools: tuple[str, ...] = ()
    elapsed_ms: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    model: str | None = None


def build_fallback_intent(
    preprocessed: PreprocessedInput,
    *,
    has_conversation_memory: bool = False,
) -> IntentResult:
    """Safe conservative IntentResult used when recognition is disabled or fails."""
    query_for_model = (
        preprocessed.normalized_query or preprocessed.original_query.strip() or "(empty)"
    )
    return IntentResult(
        primary_intent=IntentType.UNKNOWN,
        secondary_intents=[],
        entities=list(preprocessed.preserved_tokens[:MAX_ENTITIES]),
        original_query=preprocessed.original_query or "(empty)",
        rewritten_query=query_for_model[:MAX_REWRITTEN_QUERY_LENGTH],
        requires_context=has_conversation_memory and preprocessed.is_meaningful,
        requires_retrieval=preprocessed.is_meaningful,
        complexity=QueryComplexity.MEDIUM,
        suggested_tools=[],
        direct_reply=None,
    )


def _extract_json_mapping(raw: Any) -> Mapping[str, Any]:
    """Accept parsed dict or compatible raw JSON string (with optional markdown fence)."""
    if isinstance(raw, Mapping):
        return raw
    if isinstance(raw, str):
        text = raw.strip()
        fence = _JSON_FENCE_RE.match(text)
        if fence:
            text = fence.group(1).strip()
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            start = text.find("{")
            end = text.rfind("}")
            if start >= 0 and end > start:
                parsed = json.loads(text[start : end + 1])
            else:
                raise
        if isinstance(parsed, Mapping):
            return parsed
    raise ValueError("intent recognizer output is not a JSON object")


def _preserve_exact_token_casing(
    entities: list[str],
    preserved_tokens: Sequence[str],
) -> list[str]:
    """Restore exact casing for preserved identifiers/filenames when model alters case."""
    if not preserved_tokens:
        return entities
    canonical_by_lower = {token.casefold(): token for token in preserved_tokens}
    result: list[str] = []
    seen: set[str] = set()
    for entity in entities:
        mapped = canonical_by_lower.get(entity.casefold(), entity)
        if mapped not in seen and len(result) < MAX_ENTITIES:
            seen.add(mapped)
            result.append(mapped)
    return result


def parse_intent_payload(
    raw_payload: Any,
    *,
    preprocessed: PreprocessedInput,
    available_tools: Sequence[str] | None = None,
) -> tuple[IntentResult, list[str]]:
    """Validate and sanitize a raw LLM intent payload against strict Pydantic models."""
    data = _extract_json_mapping(raw_payload)

    raw_primary = data.get("primary_intent")
    if not isinstance(raw_primary, str):
        raise TypeError("missing primary_intent")
    primary_intent = IntentType(raw_primary.strip().upper())

    raw_secondary = data.get("secondary_intents", [])
    if raw_secondary is None:
        raw_secondary = []
    if not isinstance(raw_secondary, list):
        raise TypeError("secondary_intents must be a list")
    secondary_intents: list[IntentType] = []
    for item in raw_secondary:
        if not isinstance(item, str):
            continue
        try:
            secondary_intents.append(IntentType(item.strip().upper()))
        except ValueError:
            # Drop invalid secondary enum entries instead of discarding valid primary intent.
            continue
        if len(secondary_intents) >= MAX_SECONDARY_INTENTS:
            break

    raw_complexity = data.get("complexity", QueryComplexity.MEDIUM.value)
    if not isinstance(raw_complexity, str):
        raise TypeError("complexity must be a string")
    complexity = QueryComplexity(raw_complexity.strip().upper())

    raw_tools = data.get("suggested_tools", [])
    if raw_tools is None:
        raw_tools = []
    if not isinstance(raw_tools, list):
        raise TypeError("suggested_tools must be a list")
    tool_strings = [item for item in raw_tools if isinstance(item, str)]
    allowed = (
        frozenset(available_tools) & KNOWN_TOOL_NAMES
        if available_tools is not None
        else KNOWN_TOOL_NAMES
    )
    valid_tools, rejected_tools = sanitize_tool_names(
        tool_strings,
        allowed_tools=allowed,
        limit=MAX_SUGGESTED_TOOLS,
    )

    raw_entities = data.get("entities", [])
    if raw_entities is None:
        raw_entities = []
    if not isinstance(raw_entities, list):
        raise TypeError("entities must be a list")
    entity_strings = [item.strip() for item in raw_entities if isinstance(item, str) and item.strip()]
    entity_strings = _preserve_exact_token_casing(entity_strings, preprocessed.preserved_tokens)

    raw_rewritten = data.get("rewritten_query")
    rewritten_query = (
        raw_rewritten.strip()[:MAX_REWRITTEN_QUERY_LENGTH]
        if isinstance(raw_rewritten, str) and raw_rewritten.strip()
        else (preprocessed.normalized_query or preprocessed.original_query)[
            :MAX_REWRITTEN_QUERY_LENGTH
        ]
    )

    requires_context = bool(data.get("requires_context", False))
    requires_retrieval = bool(data.get("requires_retrieval", True))
    direct_reply = data.get("direct_reply")
    if not isinstance(direct_reply, str):
        direct_reply = None

    intent = IntentResult(
        primary_intent=primary_intent,
        secondary_intents=secondary_intents,
        entities=entity_strings,
        original_query=preprocessed.original_query,
        rewritten_query=rewritten_query,
        requires_context=requires_context,
        requires_retrieval=requires_retrieval,
        complexity=complexity,
        suggested_tools=valid_tools,
        direct_reply=direct_reply,
    )
    return intent, rejected_tools


class LLMIntentRecognizer:
    """Single-call async LLM intent recognizer reusing KW's GenerationProvider."""

    def __init__(
        self,
        invoke_llm: IntentLlmInvoker,
        *,
        config: IntentRecognizerConfig | None = None,
    ) -> None:
        self._invoke_llm = invoke_llm
        self.config = config or IntentRecognizerConfig()

    async def recognize(
        self,
        *,
        preprocessed: PreprocessedInput,
        task_mode: TaskMode,
        available_tools: Sequence[str],
        conversation_summary: str | None = None,
        conversation_history: Sequence[Mapping[str, str]] | None = None,
        scope_changed: bool = False,
        language: Language | None = None,
        remaining_deadline_seconds: float | None = None,
    ) -> IntentRecognitionOutcome:
        has_memory = bool(
            (conversation_summary and conversation_summary.strip()) or conversation_history
        )
        if not preprocessed.is_meaningful:
            return IntentRecognitionOutcome(
                intent=build_fallback_intent(preprocessed, has_conversation_memory=False),
                fallback_triggered=False,
                fallback_reason=None,
            )

        timeout = self.config.timeout_seconds
        if remaining_deadline_seconds is not None:
            if remaining_deadline_seconds <= 0.2:
                return IntentRecognitionOutcome(
                    intent=build_fallback_intent(preprocessed, has_conversation_memory=has_memory),
                    fallback_triggered=True,
                    fallback_reason="deadline_exhausted",
                )
            timeout = min(timeout, max(0.2, remaining_deadline_seconds))

        system_prompt = build_intent_system_prompt(available_tools, language=language)
        user_payload = build_intent_user_payload(
            preprocessed=preprocessed,
            task_mode=task_mode,
            conversation_summary=conversation_summary,
            conversation_history=conversation_history,
            scope_changed=scope_changed,
        )
        request = LLMRequest(
            system_instruction=system_prompt,
            untrusted_context=user_payload,
            response_schema=INTENT_RESPONSE_SCHEMA,
            max_output_tokens=self.config.max_output_tokens,
            timeout_seconds=timeout,
        )

        started = time.monotonic()
        try:
            async with asyncio.timeout(timeout):
                llm_result = await self._invoke_llm(request)
            elapsed_ms = max(0, int((time.monotonic() - started) * 1000))
            raw_payload: Any = llm_result.parsed_json
            if raw_payload is None:
                return IntentRecognitionOutcome(
                    intent=build_fallback_intent(preprocessed, has_conversation_memory=has_memory),
                    fallback_triggered=True,
                    fallback_reason="empty_response",
                    elapsed_ms=elapsed_ms,
                    input_tokens=llm_result.usage.input_tokens,
                    output_tokens=llm_result.usage.output_tokens,
                    model=llm_result.model,
                )
            intent, rejected_tools = parse_intent_payload(
                raw_payload,
                preprocessed=preprocessed,
                available_tools=available_tools,
            )
            return IntentRecognitionOutcome(
                intent=intent,
                fallback_triggered=False,
                fallback_reason=None,
                sanitized_unknown_tools=tuple(rejected_tools),
                elapsed_ms=elapsed_ms,
                input_tokens=llm_result.usage.input_tokens,
                output_tokens=llm_result.usage.output_tokens,
                model=llm_result.model,
            )
        except asyncio.CancelledError:
            raise
        except (TimeoutError, DeadlineExceeded):
            elapsed_ms = max(0, int((time.monotonic() - started) * 1000))
            return IntentRecognitionOutcome(
                intent=build_fallback_intent(preprocessed, has_conversation_memory=has_memory),
                fallback_triggered=True,
                fallback_reason="timeout",
                elapsed_ms=elapsed_ms,
            )
        except BudgetExceeded:
            elapsed_ms = max(0, int((time.monotonic() - started) * 1000))
            return IntentRecognitionOutcome(
                intent=build_fallback_intent(preprocessed, has_conversation_memory=has_memory),
                fallback_triggered=True,
                fallback_reason="budget_exceeded",
                elapsed_ms=elapsed_ms,
            )
        except (StructuredResponseInvalid, json.JSONDecodeError):
            elapsed_ms = max(0, int((time.monotonic() - started) * 1000))
            return IntentRecognitionOutcome(
                intent=build_fallback_intent(preprocessed, has_conversation_memory=has_memory),
                fallback_triggered=True,
                fallback_reason="invalid_json",
                elapsed_ms=elapsed_ms,
            )
        except ProviderUnavailable as exc:
            elapsed_ms = max(0, int((time.monotonic() - started) * 1000))
            return IntentRecognitionOutcome(
                intent=build_fallback_intent(preprocessed, has_conversation_memory=has_memory),
                fallback_triggered=True,
                fallback_reason=f"provider_unavailable:{exc.category}",
                elapsed_ms=elapsed_ms,
            )
        except (ValidationError, ValueError, TypeError, KeyError, KnowledgeWeaverError) as exc:
            elapsed_ms = max(0, int((time.monotonic() - started) * 1000))
            return IntentRecognitionOutcome(
                intent=build_fallback_intent(preprocessed, has_conversation_memory=has_memory),
                fallback_triggered=True,
                fallback_reason=f"invalid_output:{type(exc).__name__}",
                elapsed_ms=elapsed_ms,
            )
        except Exception as exc:  # noqa: BLE001
            elapsed_ms = max(0, int((time.monotonic() - started) * 1000))
            return IntentRecognitionOutcome(
                intent=build_fallback_intent(preprocessed, has_conversation_memory=has_memory),
                fallback_triggered=True,
                fallback_reason=f"unexpected_error:{type(exc).__name__}",
                elapsed_ms=elapsed_ms,
            )
