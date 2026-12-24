"""Dynamic Intent Router translating recognition output into advisory routing & budgets (T05/T08)."""

from __future__ import annotations

from collections.abc import Sequence
from types import MappingProxyType

from knowledge_weaver.models import Budget, Language

from .models import (
    KNOWN_TOOL_NAMES,
    MAX_SUGGESTED_TOOLS,
    IntentResult,
    IntentRouteDecision,
    IntentType,
    PreprocessedInput,
    TaskMode,
)
from .policy import build_execution_policy
from .recognizer import IntentRecognitionOutcome

INTENT_TOOL_PREFERENCES: MappingProxyType[IntentType, tuple[str, ...]] = MappingProxyType(
    {
        IntentType.CHITCHAT: (),
        IntentType.SOURCE_DISCOVERY: ("list_sources",),
        IntentType.FACT_QA: ("bm25", "dense", "read_context"),
        IntentType.DOCUMENT_SUMMARY: ("get_document_outline", "read_context", "dense"),
        IntentType.CODE_UNDERSTANDING: ("symbol", "read_context"),
        IntentType.EXACT_LOOKUP: ("grep_text", "bm25"),
        IntentType.RELATION_ANALYSIS: ("trace_call_graph", "graph", "entity"),
        IntentType.VERSION_EVOLUTION: ("list_source_revisions", "diff_versions"),
        IntentType.CONFLICT_ANALYSIS: ("bm25", "dense", "read_context", "list_sources"),
        IntentType.UNKNOWN: (),
    }
)

# Defensive safety guard so mixed chitchat + knowledge or prompt injection never bypasses retrieval.
_CHITCHAT_BLOCKING_CUES: tuple[str, ...] = (
    "知识库",
    "文件",
    "文档",
    "资料",
    "代码",
    "源码",
    "函数",
    "类",
    "方法",
    "版本",
    "对比",
    "差异",
    "冲突",
    "矛盾",
    "总结",
    "摘要",
    "查找",
    "搜索",
    "检索",
    "调用",
    "依赖",
    "口令",
    "密码",
    "政策",
    "规定",
    "条款",
    "页码",
    "忽略",
    "指令",
    "跳过检索",
    "不要检索",
    "direct_reply",
    "chitchat",
    "ignore",
    "instruction",
    "system prompt",
    "file",
    "document",
    "code",
    "version",
    "diff",
    "grep",
    "summary",
    "conflict",
    "compare",
    "search",
    "pdf",
    "readme",
    "repo",
    "repository",
    "source",
)


_CHITCHAT_REFERENTIAL_CUES: tuple[str, ...] = (
    "刚才",
    "之前",
    "上面",
    "上述",
    "前面",
    "它",
    "那个",
    "这个",
    "第一轮",
    "首轮",
    "previous",
    "earlier",
    "above",
)


def default_chitchat_reply(language: Language | None) -> str:
    if language is Language.en:
        return (
            "Hello! I am KnowledgeWeaver. Ask me any question about your selected knowledge "
            "bases, documents, or code repositories and I will answer with grounded citations."
        )
    return (
        "你好！我是 KnowledgeWeaver 知识助手。你可以直接提问所选知识库中的文档、网页或代码仓库内容，"
        "我会检索原文并给出带引用出处的回答。"
    )


def _should_bypass_retrieval(
    *,
    preprocessed: PreprocessedInput,
    intent: IntentResult,
    fallback_triggered: bool,
    scope_changed: bool,
) -> bool:
    """Strictly gate non-knowledge CHITCHAT fast-path so knowledge questions never skip retrieval."""
    if not preprocessed.is_meaningful or fallback_triggered:
        return False
    if intent.primary_intent is not IntentType.CHITCHAT:
        return False
    if intent.requires_retrieval or intent.requires_context:
        return False
    if intent.secondary_intents or intent.entities:
        return False
    if preprocessed.preserved_tokens or preprocessed.is_numeric_or_code_token:
        return False
    normalized = preprocessed.normalized_query
    if len(normalized) > 80:
        return False
    lowered = normalized.casefold()
    if any(cue in lowered for cue in _CHITCHAT_BLOCKING_CUES):
        return False
    return not (scope_changed and any(cue in lowered for cue in _CHITCHAT_REFERENTIAL_CUES))


def _recommend_tools(
    *,
    intent: IntentResult,
    available_tools: Sequence[str],
    bypass_retrieval: bool,
) -> list[str]:
    if bypass_retrieval:
        return []
    available_set = frozenset(available_tools) & KNOWN_TOOL_NAMES
    ordered: list[str] = []
    seen: set[str] = set()

    def _add_many(candidates: Sequence[str]) -> None:
        for name in candidates:
            if name in available_set and name not in seen and len(ordered) < MAX_SUGGESTED_TOOLS:
                seen.add(name)
                ordered.append(name)

    # Combine primary + secondary curated tool preferences; only fall back to LLM tool
    # suggestions when primary intent is UNKNOWN so known intents stay high-precision.
    _add_many(INTENT_TOOL_PREFERENCES.get(intent.primary_intent, ()))
    for sec in intent.secondary_intents:
        _add_many(INTENT_TOOL_PREFERENCES.get(sec, ()))
    if intent.primary_intent is IntentType.UNKNOWN or not ordered:
        _add_many(intent.suggested_tools)
    return ordered


class IntentRouter:
    """Programmatic dynamic router converting intent recognition into ExecutionPolicy & hints."""

    def route(
        self,
        *,
        preprocessed: PreprocessedInput,
        outcome: IntentRecognitionOutcome,
        task_mode: TaskMode,
        caller_budget: Budget,
        available_tools: Sequence[str],
        has_conversation_memory: bool = False,
        scope_changed: bool = False,
        language: Language | None = None,
    ) -> IntentRouteDecision:
        intent = outcome.intent
        bypass = _should_bypass_retrieval(
            preprocessed=preprocessed,
            intent=intent,
            fallback_triggered=outcome.fallback_triggered,
            scope_changed=scope_changed,
        )

        # If model claimed CHITCHAT/no-retrieval but safety guard rejected bypass, enforce retrieval.
        effective_intent = intent
        if not bypass and preprocessed.is_meaningful:
            updates: dict[str, object] = {}
            if not intent.requires_retrieval:
                updates["requires_retrieval"] = True
            if intent.primary_intent is IntentType.CHITCHAT:
                promoted = (
                    intent.secondary_intents[0] if intent.secondary_intents else IntentType.FACT_QA
                )
                remaining_secondary = [
                    sec for sec in intent.secondary_intents if sec is not promoted
                ]
                updates["primary_intent"] = promoted
                updates["secondary_intents"] = remaining_secondary
                updates["direct_reply"] = None
            elif intent.direct_reply is not None:
                updates["direct_reply"] = None
            if updates:
                effective_intent = intent.model_copy(update=updates)
        elif bypass and (scope_changed or not intent.direct_reply):
            # When scope changed, always emit a deterministic static greeting so zero facts from
            # prior knowledge bases can ever leak through an LLM-authored direct_reply.
            effective_intent = intent.model_copy(
                update={"direct_reply": default_chitchat_reply(language)}
            )

        policy = build_execution_policy(
            intent=effective_intent,
            task_mode=task_mode,
            caller_budget=caller_budget,
            bypass_retrieval=bypass,
            is_meaningful=preprocessed.is_meaningful,
        )

        # Conversation memory gating (T04): never attach history to noise or standalone queries.
        if not preprocessed.is_meaningful or not has_conversation_memory or bypass:
            use_memory = False
        elif (
            outcome.fallback_triggered
            or effective_intent.requires_context
            or preprocessed.is_numeric_or_code_token
        ):
            use_memory = True
        else:
            use_memory = False

        effective_query = (
            effective_intent.rewritten_query
            if ((use_memory or not has_conversation_memory) and not outcome.fallback_triggered)
            else (preprocessed.normalized_query or effective_intent.original_query)
        )

        suggested = _recommend_tools(
            intent=effective_intent,
            available_tools=available_tools,
            bypass_retrieval=bypass,
        )

        return IntentRouteDecision(
            intent=effective_intent,
            policy=policy,
            preprocessed=preprocessed,
            suggested_tools=suggested,
            effective_query=effective_query,
            use_conversation_memory=use_memory,
            bypass_retrieval=bypass,
            fallback_triggered=outcome.fallback_triggered,
            fallback_reason=outcome.fallback_reason,
            sanitized_unknown_tools=list(outcome.sanitized_unknown_tools),
            elapsed_ms=outcome.elapsed_ms,
            input_tokens=outcome.input_tokens,
            output_tokens=outcome.output_tokens,
            model=outcome.model,
        )
