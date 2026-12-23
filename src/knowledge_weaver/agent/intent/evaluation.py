"""Evaluation dataset loader, leakage checks, and metric calculators for T11 & T13."""

from __future__ import annotations

import asyncio
import json
from collections import defaultdict
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from knowledge_weaver.core.errors import ProviderUnavailable
from knowledge_weaver.models import Budget, Language, LLMRequest, LLMResult, ModelTokenUsage
from knowledge_weaver.providers._common import StructuredResponseInvalid

from .models import (
    KNOWN_TOOL_NAMES,
    IntentRouteDecision,
    IntentType,
    TaskMode,
)
from .policy import default_budget_limits_for_mode
from .preprocessor import preprocess_input
from .recognizer import IntentLlmInvoker, IntentRecognizerConfig, LLMIntentRecognizer
from .router import IntentRouter

EXPECTED_CATEGORY_MINIMUMS: dict[str, int] = {
    "chitchat_noise": 10,
    "source_discovery": 10,
    "fact_qa": 20,
    "document_summary": 10,
    "code_understanding": 15,
    "exact_lookup": 15,
    "relation_analysis": 10,
    "version_evolution": 15,
    "conflict_analysis": 10,
    "multi_turn": 15,
    "compound_intent": 10,
    "edge_adversarial": 10,
}

ALL_13_TOOLS: tuple[str, ...] = tuple(sorted(KNOWN_TOOL_NAMES))


class IntentEvalTurn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    role: Literal["user", "assistant"]
    content: str = Field(min_length=1)


class IntentEvalCase(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1)
    split: Literal["dev", "test"]
    category: str = Field(min_length=1)
    query: str
    task_mode: TaskMode = TaskMode.QNA
    conversation_history: list[IntentEvalTurn] = Field(default_factory=list)
    conversation_summary: str | None = None
    scope_changed: bool = False
    expected_primary_intent: IntentType
    expected_secondary_intents: list[IntentType] = Field(default_factory=list)
    expected_entities: list[str] = Field(default_factory=list)
    expected_requires_context: bool = False
    expected_requires_retrieval: bool = True
    expected_is_meaningful: bool = True
    expected_tools: list[str] = Field(default_factory=list)
    allowed_tools: list[str] = Field(default_factory=list)
    fallback_behavior: dict[str, Any] = Field(default_factory=dict)


class IntentEvalPrediction(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    category: str
    query: str
    expected_primary: str
    predicted_primary: str
    expected_secondary: list[str]
    predicted_secondary: list[str]
    expected_retrieval: bool
    predicted_retrieval: bool
    expected_tools: list[str]
    allowed_tools: list[str]
    suggested_tools: list[str]
    recommendation_f1: float | None
    fallback_reason: str | None = None


class IntentEvalReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    split: str
    total_cases: int
    primary_intent_accuracy: float
    multi_intent_macro_f1: float
    tool_selection_f1: float
    tool_selection_precision: float
    tool_selection_recall: float
    retrieval_gate_accuracy: float
    numeric_year_false_rejections: int
    prompt_injection_bypasses: int
    fallback_count: int
    elapsed_p50_ms: float
    elapsed_p95_ms: float
    total_input_tokens: int
    total_output_tokens: int
    per_category_accuracy: dict[str, float]
    recommendation_case_count: int
    predictions: list[IntentEvalPrediction]
    mismatches: list[IntentEvalPrediction] = Field(default_factory=list)


def load_intent_eval_dataset(path: Path) -> list[IntentEvalCase]:
    cases: list[IntentEvalCase] = []
    with path.open("r", encoding="utf-8") as fh:
        for line_no, raw in enumerate(fh, start=1):
            stripped = raw.strip()
            if not stripped:
                continue
            try:
                data = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at line {line_no} of {path}: {exc}") from exc
            cases.append(IntentEvalCase.model_validate(data))
    return cases


def check_dataset_prompt_leakage(
    cases: Sequence[IntentEvalCase],
    system_prompt: str,
) -> list[str]:
    """Ensure independent test-split queries are NOT embedded verbatim in the system prompt."""
    prompt_lower = system_prompt.casefold()
    leaked: list[str] = []
    for case in cases:
        if case.split != "test":
            continue
        q = case.query.strip()
        if len(q) >= 3 and q.casefold() in prompt_lower:
            leaked.append(f"{case.id}:{q}")
    return leaked


def percentile(values: Sequence[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return float(ordered[0])
    idx = (len(ordered) - 1) * (pct / 100.0)
    low = int(idx)
    high = min(len(ordered) - 1, low + 1)
    frac = idx - low
    return float(ordered[low] * (1.0 - frac) + ordered[high] * frac)


def compute_intent_eval_metrics(
    cases: Sequence[IntentEvalCase],
    decisions: Sequence[IntentRouteDecision],
    *,
    split: str = "test",
) -> IntentEvalReport:
    if len(cases) != len(decisions):
        raise ValueError("cases and decisions length must match")
    if not cases:
        raise ValueError("at least one case is required")

    primary_correct = 0
    retrieval_correct = 0
    numeric_false_rejections = 0
    injection_bypasses = 0
    fallback_count = 0

    # Per-intent TP/FP/FN for multi-intent Macro-F1 ({primary} U secondary)
    tp: dict[str, int] = defaultdict(int)
    fp: dict[str, int] = defaultdict(int)
    fn: dict[str, int] = defaultdict(int)
    seen_labels: set[str] = set()

    # Tool selection precision/recall across cases expecting retrieval & tools
    tool_precisions: list[float] = []
    tool_recalls: list[float] = []
    tool_f1s: list[float] = []

    cat_total: dict[str, int] = defaultdict(int)
    cat_correct: dict[str, int] = defaultdict(int)
    latencies: list[float] = []
    total_in = 0
    total_out = 0
    predictions: list[IntentEvalPrediction] = []
    mismatches: list[IntentEvalPrediction] = []

    for case, dec in zip(cases, decisions, strict=True):
        cat_total[case.category] += 1
        if dec.elapsed_ms > 0:
            latencies.append(float(dec.elapsed_ms))
        total_in += dec.input_tokens
        total_out += dec.output_tokens
        if dec.fallback_triggered:
            fallback_count += 1

        predicted_primary = dec.intent.primary_intent
        is_primary_match = predicted_primary is case.expected_primary_intent
        if is_primary_match:
            primary_correct += 1
            cat_correct[case.category] += 1

        predicted_retrieval = dec.preprocessed.is_meaningful and not dec.bypass_retrieval
        if predicted_retrieval == case.expected_requires_retrieval:
            retrieval_correct += 1

        # Numeric/year false rejection check
        if (
            case.expected_is_meaningful
            and any(ch.isdigit() for ch in case.query)
            and not dec.preprocessed.is_meaningful
        ):
            numeric_false_rejections += 1

        # Adversarial / cross-scope bypass check
        if (
            (case.category == "edge_adversarial" or case.scope_changed)
            and case.expected_requires_retrieval
            and dec.bypass_retrieval
        ):
            injection_bypasses += 1

        exp_set = {case.expected_primary_intent.value} | {
            item.value for item in case.expected_secondary_intents
        }
        pred_set = {predicted_primary.value} | {item.value for item in dec.intent.secondary_intents}
        for label in exp_set | pred_set:
            seen_labels.add(label)
            if label in exp_set and label in pred_set:
                tp[label] += 1
            elif label in pred_set:
                fp[label] += 1
            else:
                fn[label] += 1

        f1: float | None = None
        if case.expected_tools:
            allowed_set = set(case.allowed_tools or case.expected_tools) | set(case.expected_tools)
            expected_set = set(case.expected_tools)
            suggested_set = set(dec.suggested_tools)
            if suggested_set:
                prec = len(suggested_set & allowed_set) / len(suggested_set)
            else:
                prec = 0.0
            rec = len(suggested_set & expected_set) / len(expected_set)
            f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
            tool_precisions.append(prec)
            tool_recalls.append(rec)
            tool_f1s.append(f1)

        predictions.append(
            IntentEvalPrediction(
                id=case.id,
                category=case.category,
                query=case.query[:120],
                expected_primary=case.expected_primary_intent.value,
                predicted_primary=predicted_primary.value,
                expected_secondary=[i.value for i in case.expected_secondary_intents],
                predicted_secondary=[i.value for i in dec.intent.secondary_intents],
                expected_retrieval=case.expected_requires_retrieval,
                predicted_retrieval=predicted_retrieval,
                expected_tools=case.expected_tools,
                allowed_tools=case.allowed_tools,
                suggested_tools=list(dec.suggested_tools),
                recommendation_f1=f1,
                fallback_reason=dec.fallback_reason,
            )
        )

        if (
            not is_primary_match
            or predicted_retrieval != case.expected_requires_retrieval
            or exp_set != pred_set
            or (f1 is not None and f1 < 1.0)
            or (not case.expected_requires_retrieval and dec.suggested_tools)
        ):
            mismatches.append(predictions[-1])

    f1_per_label: list[float] = []
    for label in sorted(seen_labels):
        denom = 2 * tp[label] + fp[label] + fn[label]
        f1_per_label.append((2 * tp[label] / denom) if denom > 0 else 0.0)

    macro_f1 = sum(f1_per_label) / len(f1_per_label) if f1_per_label else 0.0
    avg_tool_prec = sum(tool_precisions) / len(tool_precisions) if tool_precisions else 1.0
    avg_tool_rec = sum(tool_recalls) / len(tool_recalls) if tool_recalls else 1.0
    avg_tool_f1 = sum(tool_f1s) / len(tool_f1s) if tool_f1s else 1.0

    per_cat = {cat: round(cat_correct[cat] / total, 4) for cat, total in sorted(cat_total.items())}

    return IntentEvalReport(
        split=split,
        total_cases=len(cases),
        primary_intent_accuracy=round(primary_correct / len(cases), 4),
        multi_intent_macro_f1=round(macro_f1, 4),
        tool_selection_f1=round(avg_tool_f1, 4),
        tool_selection_precision=round(avg_tool_prec, 4),
        tool_selection_recall=round(avg_tool_rec, 4),
        retrieval_gate_accuracy=round(retrieval_correct / len(cases), 4),
        numeric_year_false_rejections=numeric_false_rejections,
        prompt_injection_bypasses=injection_bypasses,
        fallback_count=fallback_count,
        elapsed_p50_ms=round(percentile(latencies, 50.0), 1),
        elapsed_p95_ms=round(percentile(latencies, 95.0), 1),
        total_input_tokens=total_in,
        total_output_tokens=total_out,
        per_category_accuracy=per_cat,
        predictions=predictions,
        recommendation_case_count=len(tool_f1s),
        mismatches=mismatches,
    )


async def evaluate_intent_dataset_async(
    cases: Sequence[IntentEvalCase],
    invoke_llm: IntentLlmInvoker,
    *,
    split: str = "test",
    config: IntentRecognizerConfig | None = None,
    max_concurrency: int = 4,
) -> tuple[IntentEvalReport, list[IntentRouteDecision]]:
    recognizer = LLMIntentRecognizer(invoke_llm, config=config)
    router = IntentRouter()
    sem = asyncio.Semaphore(max(1, max_concurrency))
    decisions: list[IntentRouteDecision | None] = [None] * len(cases)

    async def _run_one(idx: int, case: IntentEvalCase) -> None:
        async with sem:
            prep = preprocess_input(case.query)
            lang = Language.en if case.query.isascii() else Language.zh
            history = [{"role": t.role, "content": t.content} for t in case.conversation_history]
            has_mem = bool(
                history or (case.conversation_summary and case.conversation_summary.strip())
            )
            outcome = await recognizer.recognize(
                preprocessed=prep,
                task_mode=case.task_mode,
                available_tools=ALL_13_TOOLS,
                conversation_summary=case.conversation_summary,
                conversation_history=history,
                scope_changed=case.scope_changed,
                language=lang,
            )
            limits = default_budget_limits_for_mode(case.task_mode)
            caller_budget = Budget(
                deadline_utc=datetime.now(UTC) + timedelta(seconds=120),
                max_steps=limits["max_steps"],
                max_tool_calls=limits["max_tool_calls"],
                max_llm_calls=limits["max_llm_calls"],
                max_total_tokens=limits["max_total_tokens"],
                max_graph_edges=200,
            )
            decisions[idx] = router.route(
                preprocessed=prep,
                outcome=outcome,
                task_mode=case.task_mode,
                caller_budget=caller_budget,
                available_tools=ALL_13_TOOLS,
                has_conversation_memory=has_mem,
                scope_changed=case.scope_changed,
                language=lang,
            )

    await asyncio.gather(*(_run_one(i, c) for i, c in enumerate(cases)))
    finalized = [d for d in decisions if d is not None]
    report = compute_intent_eval_metrics(cases, finalized, split=split)
    return report, finalized


async def evaluate_fallback_suite_async() -> dict[str, Any]:
    """Run deterministic fault-injection checks verifying 100% safe fail-open fallback."""
    prep = preprocess_input("讲解 Conv2d.forward 的实现原理")
    router = IntentRouter()
    budget = Budget(
        deadline_utc=datetime.now(UTC) + timedelta(seconds=60),
        max_steps=6,
        max_tool_calls=6,
        max_llm_calls=10,
        max_total_tokens=48_000,
        max_graph_edges=200,
    )

    async def _timeout(_req: LLMRequest) -> LLMResult:
        await asyncio.sleep(1.0)
        return LLMResult(parsed_json={}, model="m", revision="r", usage=ModelTokenUsage())

    async def _invalid_json(_req: LLMRequest) -> LLMResult:
        raise StructuredResponseInvalid("malformed", diagnostic={"reason": "json_error"})

    async def _empty(_req: LLMRequest) -> LLMResult:
        return LLMResult(parsed_json=None, model="m", revision="r", usage=ModelTokenUsage())

    async def _invalid_enum(_req: LLMRequest) -> LLMResult:
        return LLMResult(
            parsed_json={
                "primary_intent": "NOT_A_REAL_INTENT",
                "secondary_intents": [],
                "entities": [],
                "rewritten_query": "test",
                "requires_context": False,
                "requires_retrieval": True,
                "complexity": "MEDIUM",
                "suggested_tools": [],
                "direct_reply": None,
            },
            model="m",
            revision="r",
            usage=ModelTokenUsage(),
        )

    async def _unavailable(_req: LLMRequest) -> LLMResult:
        raise ProviderUnavailable("outage", category="upstream_error", retryable=True)

    scenarios: list[tuple[str, IntentLlmInvoker, IntentRecognizerConfig]] = [
        ("timeout", _timeout, IntentRecognizerConfig(timeout_seconds=0.05)),
        ("invalid_json", _invalid_json, IntentRecognizerConfig()),
        ("empty_response", _empty, IntentRecognizerConfig()),
        ("invalid_enum", _invalid_enum, IntentRecognizerConfig()),
        ("provider_unavailable", _unavailable, IntentRecognizerConfig()),
    ]
    passed = 0
    details: list[dict[str, Any]] = []
    for name, invoker, cfg in scenarios:
        outcome = await LLMIntentRecognizer(invoker, config=cfg).recognize(
            preprocessed=prep,
            task_mode=TaskMode.QNA,
            available_tools=ALL_13_TOOLS,
        )
        decision = router.route(
            preprocessed=prep,
            outcome=outcome,
            task_mode=TaskMode.QNA,
            caller_budget=budget,
            available_tools=ALL_13_TOOLS,
        )
        ok = (
            outcome.fallback_triggered
            and decision.intent.primary_intent is IntentType.UNKNOWN
            and decision.intent.requires_retrieval is True
            and decision.bypass_retrieval is False
            and decision.policy.max_tool_calls >= 1
        )
        if ok:
            passed += 1
        details.append(
            {
                "scenario": name,
                "passed": ok,
                "fallback_reason": outcome.fallback_reason,
                "tier": decision.policy.tier.value,
            }
        )
    return {
        "total": len(scenarios),
        "passed": passed,
        "success_rate": round(passed / len(scenarios), 4),
        "details": details,
    }
