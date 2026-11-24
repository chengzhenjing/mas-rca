#!/usr/bin/env python3
"""Summarize test episodes whose native_problem_id is absent from frozen training plans."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml


def rows(plan_root: Path) -> dict[str, dict]:
    result = {}
    for filename in ("single_fault_plan.yaml", "double_fault_plan.yaml"):
        document = yaml.safe_load((plan_root / filename).read_text(encoding="utf-8"))
        for row in document["episodes"]:
            result[row["episode_id"]] = row
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-plan-root", required=True, type=Path)
    parser.add_argument("--test-plan-root", required=True, type=Path)
    parser.add_argument("--status", required=True, type=Path)
    args = parser.parse_args()
    train = rows(args.train_plan_root)
    test = rows(args.test_plan_root)
    train_native = {row.get("native_problem_id") for row in train.values()} - {None}
    test_native = {row.get("native_problem_id") for row in test.values()} - {None}
    unseen_native = test_native - train_native
    unseen_episodes = {
        episode_id for episode_id, row in test.items()
        if row.get("native_problem_id") in unseen_native
    }
    status = json.loads(args.status.read_text(encoding="utf-8"))
    completed = [
        entry for episode_id, entry in status["episodes"].items()
        if episode_id in unseen_episodes and entry.get("status") == "completed"
    ]
    correct = sum(entry.get("exact_diagnosis") is True for entry in completed)
    summary = {
        "definition": "native_problem_id absent from all frozen original training plans",
        "train_native_problem_count": len(train_native),
        "test_native_problem_count": len(test_native),
        "unseen_native_problem_ids": sorted(unseen_native),
        "unseen_native_test_episodes": sorted(unseen_episodes),
        "unseen_native_test_episode_count": len(unseen_episodes),
        "completed": len(completed),
        "correct": correct,
        "exact_accuracy": correct / len(completed) if completed else None,
    }
    output = args.status.parent / "native_problem_overlap_summary.json"
    output.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
