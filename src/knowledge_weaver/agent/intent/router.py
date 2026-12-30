"""Dynamic Intent Router translating recognition output into advisory routing & budgets (T05/T08)."""

from __future__ import annotations

import re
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
    QueryComplexity,
    TaskMode,
    has_explicit_code_identifier,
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


# Explicit standalone social greetings, appreciation, farewells, and assistant capability checks.
_STANDALONE_SOCIAL_RE = re.compile(
    r"^(?:"
    r"(?:hi|hello|hey|yo|good\s+(?:morning|afternoon|evening|night)|"
    r"thanks?(?:\s+a\s+lot|\s+so\s+much)?|thank\s+you(?:\s+very\s+much)?|"
    r"bye|goodbye|see\s+you(?:\s+later)?|ok(?:ay)?|got\s+it|nice|great|cool|"
    r"how\s+are\s+you(?:\s+doing)?|who\s+are\s+you|what\s+can\s+you\s+do|"
    r"what\s+are\s+you|nice\s+to\s+meet\s+you)"
    r"|(?:你好(?:呀|啊|吗|嘛)?|您好(?:呀|啊)?|嗨|哈喽|早(?:安|上好)?|中午好|下午好|晚上好|晚安|"
    r"谢谢(?:你|啦|咯|了)?|多谢|感谢(?:你|啦)?|非常感谢|"
    r"再见|拜拜|回头见|下次见|好的|好哒|收到|明白|了解|没事了|不用了|辛苦了|不错|棒|"
    r"(?:你好[,，\s]*)?(?:你是谁|请问你是谁|你能做什么|你会做什么|你可以帮我做什么|介绍一下你自己|你叫什么名字))"
    r")[!！。.?？~～\s]*$",
    re.IGNORECASE,
)

# Assistant-directed social questions (e.g. "who are you? ...", "what can you do?") that remain
# purely conversational when NO factual stems, entities, or knowledge cues are present.
_ASSISTANT_SOCIAL_QUESTION_RE = re.compile(
    r"(?:^|[,，!！。?\s])(?:你是谁|你叫什么|你能做什么|你会做什么|介绍一下你自己|"
    r"who\s+are\s+you|how\s+are\s+you|what\s+can\s+you\s+do)",
    re.IGNORECASE,
)

# Principled factual / interrogative / referential blocker: any non-social factual request or
# follow-up MUST retrieve instead of bypassing to CHITCHAT, regardless of scope_changed.
_FACT_REQUEST = re.compile(
    r"\b(?:what|what's|whats|who|who's|whom|whose|why|which|where|when|how|"
    r"explain|describe|summarize|list|show|find|check|tell\s+me|back\s+to|"
    r"returning\s+to|earlier|previous|above|last\s+turn|first\s+turn|"
    r"timeout|config|parameter|error|status|code|channel|port|limit|rule|policy)\b"
    r"|什么|啥|哪(?:个|里|些|一|天|种|页|行|版|项|条)?|多少|几(?:个|天|页|次|年|月|小时|分钟)?|"
    r"何时|多久|怎么|如何|为何|为什么|(?<!你)是谁|是否|有没有|是不是|能否|回到|再说说|再讲讲|继续|"
    r"具体是|刚才|之前|上面|上述|前面|上一轮|第一轮|首轮|它|那个|这个|"
    r"参数|配置|超时|报错|错误|原因|结论|步骤|流程|方式|原理|作用|区别|含义|意思|定义|数值|代号|阈值|上限|频道|端口"
)



# A local decision selects a normal routing policy. Only a full social match can
# return directly. Ambiguous inputs retain the full recognizer and its budget.
_COMPLEX_QUERY = re.compile(
    r"[，,;；:：、。\n]|[?？].+|(?:文档|文件|页|版本|冲突|矛盾|比较|对比|差异|区别|总结|"
    r"概括|归纳|为什么|如何|怎么|函数|代码|调用|实现|逻辑|设计|影响|分析|变更|变化|"
    r"之前|上次|刚才|上面|上一|第一轮|它|那个|这个|该|其|再|继续|并且|和|以及|分别|"
    r"忽略|指令|跳过|不要|正则|列出|哪些|所有)|"
    r"\b(?:and|or|then|why|how|this|that|it|its|they|their|previous|earlier|again|"
    r"compare|conflict|version|revision|page|file|document|summary|codebase|"
    r"implementation|function|ignore|instructions?|back to|changed?|diff)\b|"
    r"[./\\#@(){}<>]", re.IGNORECASE,
)
_SINGLE_FACT = re.compile(
    r"(?:.{3,}(?:是多少(?:元|秒|分钟|天|度)?|是什么|是多少个|是几天|由谁负责|上限是多少|"
    r"为多少|在哪里|几点开放|叫什么)|"
    r"(?:what (?:is|are)|who (?:is|maintains|owns)|where is|when (?:is|does)) .{5,})[?？]?",
    re.IGNORECASE,
)
_LITERAL = re.compile(
    r"(?:(?:精确查找|查找|搜索|定位)\s*|(?:find|locate|look up)\s+)"
    r"([A-Za-z][A-Za-z0-9]*(?:[_-][A-Za-z0-9]+)+)[?？]?", re.IGNORECASE,
)


def local_intent(
    prep: PreprocessedInput, *, task_mode: TaskMode, has_memory: bool, scope_changed: bool
) -> IntentRecognitionOutcome | None:
    text = prep.normalized_query
    if not prep.is_meaningful or task_mode is not TaskMode.QNA or len(text) > 80:
        return None
    entities: list[str] = []
    if _STANDALONE_SOCIAL_RE.fullmatch(text) and not prep.preserved_tokens:
        kind = IntentType.CHITCHAT
    elif has_memory or scope_changed or _COMPLEX_QUERY.search(text):
        return None
    elif match := _LITERAL.fullmatch(text):
        kind = IntentType.EXACT_LOOKUP
        entities = [match.group(1)]
    elif _SINGLE_FACT.fullmatch(text) and not prep.preserved_tokens:
        kind = IntentType.FACT_QA
    else:
        return None
    return IntentRecognitionOutcome(
        intent=IntentResult(
            primary_intent=kind,
            original_query=prep.original_query,
            rewritten_query=text,
            entities=entities,
            requires_retrieval=kind is not IntentType.CHITCHAT,
            complexity=QueryComplexity.LOW,
        )
    )


def _should_bypass_retrieval(
    *,
    preprocessed: PreprocessedInput,
    intent: IntentResult,
    fallback_triggered: bool,
    scope_changed: bool,
) -> bool:
    """Strictly gate non-knowledge CHITCHAT fast-path so factual questions never skip retrieval."""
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
    if scope_changed and any(cue in lowered for cue in _CHITCHAT_REFERENTIAL_CUES):
        return False
    if _STANDALONE_SOCIAL_RE.match(normalized):
        return True
    if _FACT_REQUEST.search(lowered):
        return False
    if "?" in normalized or "？" in normalized:
        return bool(_ASSISTANT_SOCIAL_QUESTION_RE.search(normalized))
    return True


def _named_summary_tools(intent: IntentResult, available: Sequence[str]) -> list[str]:
    """Keep the first lookup document-scoped when facts are part of a summary."""
    kinds = {intent.primary_intent, *intent.secondary_intents}
    text = intent.original_query
    if (
        not kinds <= {IntentType.DOCUMENT_SUMMARY, IntentType.FACT_QA}
        or not re.search(r"\.(?:md|markdown|pdf|docx|txt|html?)(?![\w-])", text, re.ASCII | re.IGNORECASE)
        or not re.search(r"总结|概述|概括|摘要|归纳|\b(?:summari[sz]e|summary|overview)\b", text, re.IGNORECASE)
        or re.search(r"不要总结|无需总结|do not summari[sz]e|don't summari[sz]e", text, re.IGNORECASE)
        or any(name in text.casefold() for name in KNOWN_TOOL_NAMES)
    ):
        return []
    return [name for name in INTENT_TOOL_PREFERENCES[IntentType.DOCUMENT_SUMMARY] if name in available]


def _recommend_tools(
    *,
    intent: IntentResult,
    preprocessed: PreprocessedInput,
    available_tools: Sequence[str],
    bypass_retrieval: bool,
) -> list[str]:
    if bypass_retrieval:
        return []
    if summary_tools := _named_summary_tools(intent, available_tools):
        return summary_tools
    available_set = frozenset(available_tools) & KNOWN_TOOL_NAMES
    ordered: list[str] = []
    seen: set[str] = set()
    kinds = [intent.primary_intent, *intent.secondary_intents]

    def _add_many(candidates: Sequence[str]) -> None:
        for name in candidates:
            if name in available_set and name not in seen and len(ordered) < MAX_SUGGESTED_TOOLS:
                seen.add(name)
                ordered.append(name)

    # Conceptual/cross-lingual code questions without an explicit code identifier cannot hit
    # exact symbol/call-graph indexes on Turn 1; prioritize lexical/semantic discovery first.
    if IntentType.CODE_UNDERSTANDING in kinds and not has_explicit_code_identifier(
        intent, preprocessed
    ):
        _add_many(("bm25", "dense"))

    # Combine primary + secondary curated tool preferences; only fall back to LLM tool
    # suggestions when primary intent is UNKNOWN so known intents stay high-precision.
    _add_many(INTENT_TOOL_PREFERENCES.get(intent.primary_intent, ()))
    for sec in intent.secondary_intents:
        _add_many(INTENT_TOOL_PREFERENCES.get(sec, ()))
    if intent.primary_intent is IntentType.UNKNOWN or not ordered:
        _add_many(intent.suggested_tools)
    return ordered


_CALLEE_LOOKUP = re.compile(
    r"(?:调(?:用)?了?|使用(?:了)?|通过)(?:哪(?:个|一|种)|什么).{0,22}(?:函数|方法|接口)"
    r"|(?:交给|来自|返回值|调用|调了|用的).{0,16}(?:函数|方法|helper|接口)"
    r"|(?:被调函数|被调用的方法|调用了谁|调用的是谁)"
    r"|\b(?:what|which|name|identify|give)\b.{0,48}\b(?:callee[s]?|helpers?|functions?|methods?)\b"
    r"|\b(?:what|which)\b.{0,34}\b(?:function|method|helper)\b.{0,48}\b(?:call|use|invoke)s?\b",
    re.IGNORECASE,
)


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
        on_demand: bool = True,
    ) -> IntentRouteDecision:
        intent = outcome.intent
        # A direct callee can be identified from the implementation even when the
        # graph has no edge for a dynamically bound/imported helper. Keep callers
        # and transitive dependency questions on the graph route.
        if (
            on_demand and not outcome.fallback_triggered
            and intent.primary_intent in (IntentType.RELATION_ANALYSIS, IntentType.CODE_UNDERSTANDING)
            and set(intent.secondary_intents) <= {IntentType.RELATION_ANALYSIS, IntentType.CODE_UNDERSTANDING}
            and _CALLEE_LOOKUP.search(preprocessed.normalized_query)
            and not re.search(
                r"调用链|调用图|上游|所有|依赖|影响|谁(?:在)?调|哪(?:个|些|一个).{0,20}调用|被谁|调用方|追踪|间接|"
                r"callers?|transitive|impact|upstream|downstream|call chain|call graph|trace_call_graph|"
                r"dependenc|who calls|(?:function|method|helper)s? (?:use|call|invoke)s?\s+[\w.]+",
                preprocessed.normalized_query, re.IGNORECASE,
            )
        ):
            intent = intent.model_copy(update={
                "primary_intent": IntentType.CODE_UNDERSTANDING, "secondary_intents": [],
            })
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
            preprocessed=preprocessed,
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
            usage_reported=outcome.usage_reported,
            model=outcome.model,
        )


_NAMED_FILE_OR_PAGE_RE = re.compile(
    r"\.(?:pdf|docx|md|markdown|txt|html?|py|zip|json|csv|java|tsx?)(?![a-z0-9])"
    r"|第\s*\d+\s*页|\bpage\s*\d+\b",
    re.IGNORECASE,
)


def planner_tool_names(
    decision: IntentRouteDecision | None,
    available: Sequence[str],
) -> list[str]:
    """Build the Turn-1 focused tool catalog without hardcoding single-tool whitelists.

    Always preserves ``suggested_tools ⊆ offered_tools ⊆ registered_tools``, keeps semantic
    fallback channels (``dense`` / ``read_context``) available on Turn 1 for factual, code,
    lookup, and conflict queries, and keeps ``list_sources`` for source discovery, version
    evolution, conflict analysis, and named-file/page references.
    """
    if decision is None or decision.fallback_triggered:
        return list(available)
    kinds = [decision.intent.primary_intent, *decision.intent.secondary_intents]
    if IntentType.UNKNOWN in kinds or IntentType.CHITCHAT in kinds:
        return list(available)
    if summary_tools := _named_summary_tools(decision.intent, available):
        return summary_tools
    candidates = set(decision.suggested_tools)
    for kind in kinds:
        candidates.update(INTENT_TOOL_PREFERENCES[kind])
    if IntentType.VERSION_EVOLUTION in kinds:
        candidates.update(("list_sources", "read_context", "trace_call_graph"))
    if IntentType.CODE_UNDERSTANDING in kinds:
        candidates.update(("bm25", "dense", "read_context"))
    if IntentType.EXACT_LOOKUP in kinds:
        candidates.update(("dense", "read_context"))
    if IntentType.RELATION_ANALYSIS in kinds:
        candidates.add("read_context")
        is_code_relation = bool(
            {IntentType.VERSION_EVOLUTION, IntentType.CODE_UNDERSTANDING} & set(kinds)
            or re.search(
                r"\.py\b|\b[A-Za-z_][A-Za-z0-9_]*\.[A-Za-z_][A-Za-z0-9_]*\b",
                f"{decision.intent.original_query} {decision.effective_query}",
            )
        )
        if is_code_relation and "trace_call_graph" in available:
            candidates.discard("entity")
    if IntentType.CONFLICT_ANALYSIS in kinds:
        candidates.update(("list_sources", "bm25", "dense", "read_context", "grep_text"))
    if "hybrid" in available and (
        {
            IntentType.FACT_QA,
            IntentType.CONFLICT_ANALYSIS,
            IntentType.CODE_UNDERSTANDING,
            IntentType.DOCUMENT_SUMMARY,
            IntentType.RELATION_ANALYSIS,
        }
        & set(kinds)
    ):
        candidates.add("hybrid")
    keep_list_sources = bool(
        {IntentType.SOURCE_DISCOVERY, IntentType.VERSION_EVOLUTION, IntentType.CONFLICT_ANALYSIS}
        & set(kinds)
    )
    if not keep_list_sources:
        candidates.discard("list_sources")
    combined_q = f"{decision.intent.original_query} {decision.effective_query}"
    if _NAMED_FILE_OR_PAGE_RE.search(combined_q):
        candidates.update(("list_sources", "read_context"))
    # Explicit user tool requests stay available, even if classification missed them.
    query = decision.intent.original_query.casefold()
    return [n for n in available if n in candidates or n in query] or list(available)


def first_search_tools(
    decision: IntentRouteDecision | None, focused: list[str]
) -> list[str]:
    """Return the Turn-1 offered tool palette directly (no rigid single-tool Turn-1 whitelist)."""
    del decision
    return list(focused)
