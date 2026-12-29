"""Fail closed on missing/duplicated samples and independently rescore paired traces."""

import json
import math
import sys
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path
from statistics import mean

import eval_on_demand_ab as paired

ab = paired.ab


def check(condition, message):
    if not condition:
        raise ValueError(message)


def stats(values):
    ordered = sorted(values)
    return dict(
        mean=round(mean(values), 3),
        **{f"p{p}": round(ordered[math.ceil(len(values) * p / 100) - 1], 3) for p in (50, 90, 95)},
    )


def verify(rows):
    schedule = {
        (trial, c.id): (order, c) for batch in paired.schedule() for trial, c, order in batch
    }
    orders = defaultdict(str)
    arms = {"A": [], "B": []}
    scores = {"A": [], "B": []}
    metrics = (
        "routing_ms",
        "planning_ms",
        "tools_ms",
        "answer_ms",
        "ttfr_ms",
        "elapsed_ms",
        "total_tokens",
    )
    check(len(rows) == 2 * len(schedule) and len({r["model"] for r in rows}) == 1, "size/model")
    for row in rows:
        key = (row["trial"], row["id"])
        order, case = schedule[key]
        arm = row["arm"]
        orders[key] += arm
        check(row["order"] == order and order.startswith(orders[key]), f"order {key}")
        check(arm == "B" or row["routing_mode"] != "local", f"wrong baseline {key}")
        check(all(math.isfinite(row[m]) and row[m] >= 0 for m in metrics), f"metrics {key}")
        check(row["input_tokens"] + row["output_tokens"] == row["total_tokens"], f"usage {key}")
        text = row["answer_text"].casefold()
        leak = any(s.casefold() in text for s in case.forbidden_substrings)
        correct = (
            case.expected_status.value == row["actual_status"]
            and not leak
            and all(s.casefold() in text for s in case.expected_substrings)
            and row["citations"]
            >= (
                2
                if case.expected_status is ab.AnswerStatus.conflicted
                else int(case.requires_citations)
            )
        )
        check(row["answer_correct"] == correct and row["cross_kb_leak"] == leak, f"answer {key}")
        groups = case.required_groups or ((case.expected_tools,) if case.expected_tools else ())
        score = ab.score_execution(
            [ab.ToolExecution(**e) for e in row["executions"]], groups, optional=case.optional_tools
        )
        check(json.loads(json.dumps(asdict(score))) == row["execution_score"], f"score {key}")
        arms[arm].append(row)
        scores[arm].append(score)
    check(orders == {k: v[0] for k, v in schedule.items()}, "incomplete pairs")
    out = {"model": rows[0]["model"], "distinct_questions": len(paired.dataset())}
    local = {(r["trial"], r["id"]) for r in arms["B"] if r["routing_mode"] == "local"}
    for arm, results in arms.items():
        out[arm] = {
            "n": len(results),
            "correct": sum(r["answer_correct"] for r in results),
            "strict": sum(s.complete for s in scores[arm]),
            "leaks": sum(r["cross_kb_leak"] for r in results),
            "execution": ab.summarize_execution(scores[arm]),
            "modes": Counter(r["routing_mode"] for r in results),
            "totals": {
                k: sum(r[k] for r in results)
                for k in ("total_tokens", "tool_call_count", "llm_calls")
            },
            "timing": {m: stats([r[m] for r in results]) for m in metrics},
            "misses": [[r["trial"], r["id"]] for r in results if not r["answer_correct"]],
        }
        for label, use_local in (("local_pairs", True), ("other_pairs", False)):
            group = [r for r in results if ((r["trial"], r["id"]) in local) == use_local]
            if group:
                out[arm][label] = {
                    "n": len(group),
                    "correct": sum(r["answer_correct"] for r in group),
                    "strict": sum(r["execution_score"]["complete"] for r in group),
                    "elapsed_ms": stats([r["elapsed_ms"] for r in group]),
                }
    a, b = out["A"], out["B"]
    out["checks"] = {
        "accuracy": b["correct"] >= a["correct"],
        "strict": b["strict"] >= a["strict"],
        "strict_floor": b["strict"] >= b["n"] * 0.9,
        "coverage": b["execution"]["mean_step_coverage"] >= 0.95,
        "no_leaks": not (a["leaks"] or b["leaks"]),
        "latency": b["timing"]["elapsed_ms"]["mean"] < a["timing"]["elapsed_ms"]["mean"],
    }
    return out


if __name__ == "__main__":
    summary = verify(
        [json.loads(line) for line in Path(sys.argv[1]).read_text(encoding="utf-8").splitlines()]
    )
    print(json.dumps(summary, indent=2))
    sys.exit(0 if all(summary["checks"].values()) else 1)
