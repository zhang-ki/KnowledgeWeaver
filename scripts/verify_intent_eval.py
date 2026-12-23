"""Offline replay of schema v2 metrics. No generation or network requests."""

from __future__ import annotations

import json
import sys
from dataclasses import asdict
from pathlib import Path
from statistics import mean
from typing import Any

from eval_intent_ab import _AB_CASES, DATASET_PATH

from knowledge_weaver.agent.intent.evaluation import load_intent_eval_dataset
from knowledge_weaver.agent.intent.tool_evaluation import (
    ToolExecution,
    score_execution,
    summarize_execution,
)


def check(label: str, observed: Any, expected: Any) -> None:
    if observed != expected:
        raise ValueError(f"metric or case mismatch: {label}")


def replay(data: dict[str, Any]) -> None:
    check("schema_version", data["schema_version"], 2)
    intent = data["t11_intent_test_report"]
    rows = intent["predictions"]
    cases = [c for c in load_intent_eval_dataset(DATASET_PATH) if c.split == "test"]
    check("test ids", [r["id"] for r in rows], [c.id for c in cases])
    check("test count", intent["total_cases"], len(cases))
    primary = []
    expected = []
    predicted = []
    recommendations = []
    for case, row in zip(cases, rows, strict=True):
        primary.append(case.expected_primary_intent.value == row["predicted_primary"])
        expected.append(
            {
                case.expected_primary_intent.value,
                *[i.value for i in case.expected_secondary_intents],
            }
        )
        predicted.append({row["predicted_primary"], *row["predicted_secondary"]})
        check(case.id, row["expected_tools"], case.expected_tools)
        check(case.id, row["allowed_tools"], case.allowed_tools)
        if case.expected_tools:
            actual = set(row["suggested_tools"])
            required = set(case.expected_tools)
            allowed = required.union(case.allowed_tools)
            p = len(actual & allowed) / max(1, len(actual))
            r = len(actual & required) / len(required)
            f1 = 2 * p * r / (p + r) if p + r else 0.0
            check(case.id, row["recommendation_f1"], f1)
            recommendations.append(f1)

    label_scores = []
    for label in set().union(*expected, *predicted):
        tp = sum(label in a and label in b for a, b in zip(expected, predicted, strict=True))
        label_scores.append(2 * tp / sum(label in s for s in expected + predicted))
    check("primary", intent["primary_intent_accuracy"], round(mean(primary), 4))
    check("macro", intent["multi_intent_macro_f1"], round(mean(label_scores), 4))
    check("denominator", intent["recommendation_case_count"], len(recommendations))
    check("recommendations", intent["tool_selection_f1"], round(mean(recommendations), 4))

    arms = data["t13_ab_benchmark"]
    for key in ("group_a_baseline", "group_b_intent_router"):
        arm = arms[key]
        scores = []
        for scenario, row in zip(_AB_CASES, arm["cases"], strict=True):
            check(key, row["id"], scenario.id)
            calls = [ToolExecution(**c) for c in row["executions"]]
            check(scenario.id, row["tools_called"], [c.name for c in calls])
            check(scenario.id, row["tool_call_count"], len(calls))
            groups = scenario.required_groups or (
                (scenario.expected_tools,) if scenario.expected_tools else ()
            )
            score = score_execution(calls, groups, optional=scenario.optional_tools)
            check(scenario.id, row["execution_score"], json.loads(json.dumps(asdict(score))))
            scores.append(score)
        check(key, arm["execution"], summarize_execution(scores))
        check(
            key,
            arm["retrieval_execution"],
            summarize_execution([s for s in scores if s.required_groups]),
        )
        check(
            key,
            arm["no_tool_execution"],
            summarize_execution([s for s in scores if not s.required_groups]),
        )
        print(key, arm["execution"])


if __name__ == "__main__":
    replay(json.loads(Path(sys.argv[1]).read_text(encoding="utf-8")))
    print("PASS: predictions, macro F1, recommendations and both execution traces")
