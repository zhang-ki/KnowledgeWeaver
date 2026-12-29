"""Execution budget tiers and QNA vs INVESTIGATION policy resolution (T05/T06)."""

from __future__ import annotations

import re
from dataclasses import dataclass

from knowledge_weaver.models import Budget

from .models import (
    ExecutionPolicy,
    ExecutionTier,
    IntentResult,
    IntentType,
    QueryComplexity,
    TaskMode,
)
from .preprocessor import preprocess_input

# Hard system ceilings: neither the LLM nor dynamic policy may exceed these bounds.
SYSTEM_MAX_STEPS = 12
SYSTEM_MAX_TOOL_CALLS = 12
SYSTEM_MAX_LLM_CALLS = 20
SYSTEM_MAX_TOTAL_TOKENS = 128_000

_LIGHT_CANDIDATE_INTENTS: frozenset[IntentType] = frozenset(
    {
        IntentType.SOURCE_DISCOVERY,
        IntentType.EXACT_LOOKUP,
    }
)
_DEEP_INTENTS: frozenset[IntentType] = frozenset(
    {
        IntentType.VERSION_EVOLUTION,
        IntentType.CONFLICT_ANALYSIS,
        IntentType.RELATION_ANALYSIS,
    }
)


@dataclass(frozen=True, slots=True)
class TierBudgetPreset:
    tier: ExecutionTier
    max_steps: int
    max_tool_calls: int
    max_llm_calls: int
    max_total_tokens: int


TIER_BUDGET_PRESETS: dict[ExecutionTier, TierBudgetPreset] = {
    ExecutionTier.NON_KNOWLEDGE: TierBudgetPreset(
        tier=ExecutionTier.NON_KNOWLEDGE,
        max_steps=0,
        max_tool_calls=0,
        max_llm_calls=2,
        max_total_tokens=4_000,
    ),
    ExecutionTier.LIGHT: TierBudgetPreset(
        tier=ExecutionTier.LIGHT,
        max_steps=3,
        max_tool_calls=3,
        max_llm_calls=6,
        max_total_tokens=24_000,
    ),
    ExecutionTier.STANDARD: TierBudgetPreset(
        tier=ExecutionTier.STANDARD,
        max_steps=6,
        max_tool_calls=6,
        max_llm_calls=10,
        max_total_tokens=48_000,
    ),
    ExecutionTier.DEEP: TierBudgetPreset(
        tier=ExecutionTier.DEEP,
        max_steps=12,
        max_tool_calls=12,
        max_llm_calls=16,
        max_total_tokens=96_000,
    ),
}


def normalize_task_mode(raw: object) -> TaskMode:
    """Parse task operation mode with backward-compatible QNA default."""
    if isinstance(raw, TaskMode):
        return raw
    if isinstance(raw, str):
        cleaned = raw.strip().upper()
        if cleaned == TaskMode.INVESTIGATION.value:
            return TaskMode.INVESTIGATION
    return TaskMode.QNA


def default_budget_limits_for_mode(task_mode: TaskMode) -> dict[str, int]:
    """API / MQ Bridge ceiling defaults for QNA vs INVESTIGATION."""
    preset = (
        TIER_BUDGET_PRESETS[ExecutionTier.DEEP]
        if task_mode is TaskMode.INVESTIGATION
        else TIER_BUDGET_PRESETS[ExecutionTier.STANDARD]
    )
    return {
        "max_steps": preset.max_steps,
        "max_tool_calls": preset.max_tool_calls,
        "max_llm_calls": preset.max_llm_calls,
        "max_total_tokens": preset.max_total_tokens,
    }


_PAGE_OR_FILE_LOOKUP_RE = re.compile(
    r"第\s*\d+\s*页|\bpage\s*\d+\b|\.(?:pdf|docx|md|markdown|txt|html?|zip)\b",
    re.IGNORECASE,
)


def select_execution_tier(
    *,
    intent: IntentResult,
    task_mode: TaskMode,
    bypass_retrieval: bool,
    is_meaningful: bool,
) -> ExecutionTier:
    """Programmatically choose execution tier from intent, complexity, and task mode."""
    if not is_meaningful or bypass_retrieval:
        return ExecutionTier.NON_KNOWLEDGE

    has_compound = len(intent.secondary_intents) > 0
    involves_deep_intent = intent.primary_intent in _DEEP_INTENTS or any(
        sec in _DEEP_INTENTS for sec in intent.secondary_intents
    )

    if task_mode is TaskMode.INVESTIGATION:
        if (
            intent.complexity is QueryComplexity.LOW
            and not has_compound
            and not involves_deep_intent
        ):
            return ExecutionTier.STANDARD
        return ExecutionTier.DEEP

    # QNA mode: keep pure catalog discovery or explicit literal lookup in LIGHT (3 calls),
    # while named-file/page lookups or entity-less lookups get STANDARD (6 calls) headroom
    # for source resolution and cross-lingual fallback without raising global ceilings.
    if (
        intent.complexity is QueryComplexity.LOW
        and not has_compound
        and intent.primary_intent in _LIGHT_CANDIDATE_INTENTS
    ):
        if intent.primary_intent is IntentType.EXACT_LOOKUP:
            combined_q = f"{intent.original_query} {intent.rewritten_query}"
            has_explicit_literal = bool(
                intent.entities or preprocess_input(combined_q).preserved_tokens
            )
            if _PAGE_OR_FILE_LOOKUP_RE.search(combined_q) or not has_explicit_literal:
                return ExecutionTier.STANDARD
        return ExecutionTier.LIGHT
    return ExecutionTier.STANDARD


def build_execution_policy(
    *,
    intent: IntentResult,
    task_mode: TaskMode,
    caller_budget: Budget,
    bypass_retrieval: bool,
    is_meaningful: bool,
) -> ExecutionPolicy:
    """Derive programmatic execution policy strictly clamped to caller & system ceilings."""
    tier = select_execution_tier(
        intent=intent,
        task_mode=task_mode,
        bypass_retrieval=bypass_retrieval,
        is_meaningful=is_meaningful,
    )
    preset = TIER_BUDGET_PRESETS[tier]

    if tier is ExecutionTier.NON_KNOWLEDGE:
        return ExecutionPolicy(
            tier=tier,
            task_mode=task_mode,
            max_steps=0,
            max_tool_calls=0,
            max_llm_calls=min(preset.max_llm_calls, caller_budget.max_llm_calls, SYSTEM_MAX_LLM_CALLS),
            max_total_tokens=max(
                1,
                min(preset.max_total_tokens, caller_budget.max_total_tokens, SYSTEM_MAX_TOTAL_TOKENS),
            ),
            allow_early_stop=True,
            first_turn_tool_choice="none",
        )

    return ExecutionPolicy(
        tier=tier,
        task_mode=task_mode,
        max_steps=max(1, min(preset.max_steps, caller_budget.max_steps, SYSTEM_MAX_STEPS)),
        max_tool_calls=max(
            1, min(preset.max_tool_calls, caller_budget.max_tool_calls, SYSTEM_MAX_TOOL_CALLS)
        ),
        max_llm_calls=max(
            1, min(preset.max_llm_calls, caller_budget.max_llm_calls, SYSTEM_MAX_LLM_CALLS)
        ),
        max_total_tokens=max(
            1,
            min(preset.max_total_tokens, caller_budget.max_total_tokens, SYSTEM_MAX_TOTAL_TOKENS),
        ),
        allow_early_stop=True,
        first_turn_tool_choice="required",
    )


def clamp_budget_to_policy(caller_budget: Budget, policy: ExecutionPolicy) -> Budget:
    """Apply programmatic ExecutionPolicy caps without ever increasing caller hard ceilings."""
    if policy.tier is ExecutionTier.NON_KNOWLEDGE:
        return caller_budget.model_copy(
            update={
                "max_llm_calls": min(caller_budget.max_llm_calls, policy.max_llm_calls),
                "max_total_tokens": min(caller_budget.max_total_tokens, policy.max_total_tokens),
            }
        )
    return caller_budget.model_copy(
        update={
            "max_steps": min(caller_budget.max_steps, policy.max_steps),
            "max_tool_calls": min(caller_budget.max_tool_calls, policy.max_tool_calls),
            "max_llm_calls": min(caller_budget.max_llm_calls, policy.max_llm_calls),
            "max_total_tokens": min(caller_budget.max_total_tokens, policy.max_total_tokens),
        }
    )
