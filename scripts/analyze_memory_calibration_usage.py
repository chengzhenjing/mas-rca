#!/usr/bin/env python3
"""Measure observed history use in completed test cases without claiming causal ablation effects."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import yaml


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def plan_rows(plan_root: Path) -> dict[str, dict]:
    rows = {}
    for filename in ("single_fault_plan.yaml", "double_fault_plan.yaml"):
        document = yaml.safe_load((plan_root / filename).read_text(encoding="utf-8"))
        for row in document["episodes"]:
            rows[row["episode_id"]] = row
    return rows


def accuracy(rows: list[dict]) -> dict:
    correct = sum(row["exact"] for row in rows)
    return {
        "completed": len(rows), "correct": correct,
        "exact_accuracy": correct / len(rows) if rows else None,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-plan-root", required=True, type=Path)
    parser.add_argument("--test-plan-root", required=True, type=Path)
    parser.add_argument("--status", required=True, type=Path)
    args = parser.parse_args()
    train = plan_rows(args.train_plan_root)
    test = plan_rows(args.test_plan_root)
    status = load_json(args.status)
    train_native = {row.get("native_problem_id") for row in train.values()} - {None}
    rows = []
    for episode_id, entry in sorted(status["episodes"].items()):
        if entry.get("status") != "completed" or episode_id in train:
            continue
        trace = load_json(Path(entry["trace_path"]))
        reviewed = []
        for round_row in trace.get("rounds", []):
            calibration = (round_row.get("workspace") or {}).get("memory_calibration") or {}
            reviewed.extend(calibration.get("history") or [])
        applicable = [item for item in reviewed if item.get("applicable") is True]
        native_problem_id = test[episode_id].get("native_problem_id")
        rows.append({
            "episode_id": episode_id,
            "exact": entry["exact_diagnosis"] is True,
            "native_problem_id": native_problem_id,
            "native_problem_in_train": native_problem_id in train_native,
            "rounds": len(trace.get("rounds", [])),
            "history_reviews": len(reviewed),
            "applicable_history_reviews": len(applicable),
            "unique_history_ids": sorted({item["id"] for item in reviewed}),
            "applicable_history_ids": sorted({item["id"] for item in applicable}),
            "any_history": bool(reviewed),
            "any_applicable_history": bool(applicable),
        })
    with_applicable = [row for row in rows if row["any_applicable_history"]]
    without_applicable = [row for row in rows if not row["any_applicable_history"]]
    summary = {
        "scope": "completed test episodes whose exact episode_id is absent from the frozen original training plans",
        "causal_ablation": False,
        "note": "Observed applicable-history use is not a no-memory/no-calibration causal effect estimate.",
        **accuracy(rows),
        "native_problem_in_train": sum(row["native_problem_in_train"] for row in rows),
        "native_problem_not_in_train": sum(not row["native_problem_in_train"] for row in rows),
        "with_any_history": accuracy([row for row in rows if row["any_history"]]),
        "with_applicable_history": accuracy(with_applicable),
        "without_applicable_history": accuracy(without_applicable),
        "history_reviews": sum(row["history_reviews"] for row in rows),
        "applicable_history_reviews": sum(row["applicable_history_reviews"] for row in rows),
        "applicable_review_ratio": (
            sum(row["applicable_history_reviews"] for row in rows) / sum(row["history_reviews"] for row in rows)
            if sum(row["history_reviews"] for row in rows) else None
        ),
        "without_applicable_history_episodes": [row["episode_id"] for row in without_applicable],
        "top_applicable_history_ids": Counter(
            history_id for row in rows for history_id in row["applicable_history_ids"]
        ).most_common(20),
        "per_case": rows,
    }
    output = args.status.parent / "memory_calibration_usage.json"
    output.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in summary.items() if key != "per_case"}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
