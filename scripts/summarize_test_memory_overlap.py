#!/usr/bin/env python3
"""Compare completed test accuracy for episode IDs seen or unseen in the frozen train plan."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def episode_ids(plan_root: Path) -> set[str]:
    ids = set()
    for filename in ("single_fault_plan.yaml", "double_fault_plan.yaml"):
        document = yaml.safe_load((plan_root / filename).read_text(encoding="utf-8"))
        ids.update(row["episode_id"] for row in document["episodes"])
    return ids


def metrics(rows: list[dict]) -> dict:
    correct = sum(row["exact_diagnosis"] is True for row in rows)
    return {
        "completed": len(rows),
        "correct": correct,
        "exact_accuracy": correct / len(rows) if rows else None,
        "incorrect_episodes": sorted(row["episode_id"] for row in rows if row["exact_diagnosis"] is not True),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-plan-root", required=True, type=Path)
    parser.add_argument("--test-plan-root", required=True, type=Path)
    parser.add_argument("--status", required=True, type=Path)
    args = parser.parse_args()
    train_ids = episode_ids(args.train_plan_root)
    test_ids = episode_ids(args.test_plan_root)
    status = load_json(args.status)
    completed = [
        {"episode_id": episode_id, **entry}
        for episode_id, entry in status["episodes"].items()
        if entry.get("status") == "completed"
    ]
    novel = [row for row in completed if row["episode_id"] not in train_ids]
    seen = [row for row in completed if row["episode_id"] in train_ids]
    summary = {
        "overlap_definition": "exact episode_id membership in the frozen original 85-case training plans",
        "train_episode_count": len(train_ids),
        "test_episode_count": len(test_ids),
        "novel_test_episode_count": len(test_ids - train_ids),
        "seen_test_episode_count": len(test_ids & train_ids),
        "completed_test_episode_count": len(completed),
        "novel_completed": metrics(novel),
        "seen_completed": metrics(seen),
        "novel_completed_episodes": sorted(row["episode_id"] for row in novel),
    }
    output = args.status.parent / "memory_overlap_summary.json"
    output.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
