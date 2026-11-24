#!/usr/bin/env python3
"""Summarize realized accuracy and efficiency for an online validation or test run."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from scripts.tune_stop_hyperparameters import load_json, sha256, single_correct


def mean(values):
    values = list(values)
    return float(np.mean(values)) if values else None


def median(values):
    values = list(values)
    return float(np.median(values)) if values else None


def efficiency(rows: list[dict]) -> dict:
    return {
        "mean_rounds": mean(row["rounds"] for row in rows),
        "median_rounds": median(row["rounds"] for row in rows),
        "mean_TTA_seconds": mean(row["TTA_seconds"] for row in rows),
        "median_TTA_seconds": median(row["TTA_seconds"] for row in rows),
        "mean_in_tokens_per_case": mean(row["in_tokens"] for row in rows),
        "mean_out_tokens_per_case": mean(row["out_tokens"] for row in rows),
        "mean_total_tokens_per_case": mean(row["total_tokens"] for row in rows),
        "total_tokens": sum(row["total_tokens"] for row in rows),
        "mean_tool_calls_per_case": mean(row["tool_calls"] for row in rows),
        "mean_llm_calls_per_case": mean(row["llm_calls"] for row in rows),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--status", required=True, type=Path)
    parser.add_argument("--expected-cases", required=True, type=int)
    parser.add_argument(
        "--allow-incomplete", action="store_true",
        help="Write clearly marked interim files from completed cases only",
    )
    args = parser.parse_args()
    status = load_json(args.status)
    if status.get("mode") != "online_confirmation":
        raise ValueError("Not an online stopping evaluation")
    complete = (
        status.get("completed") == args.expected_cases
        and status.get("failed") == 0
        and status.get("pending") == 0
    )
    if not complete and not args.allow_incomplete:
        raise ValueError("Online evaluation is not complete")
    if status.get("split") not in {"validation", "test"}:
        raise ValueError("Unsupported split")

    rows = []
    for episode_id, entry in sorted(status["episodes"].items()):
        if entry.get("status") != "completed":
            continue
        result_path = Path(entry["result_path"])
        result = load_json(result_path)
        if sha256(result_path) != entry["result_sha256"]:
            raise ValueError(f"Online result hash changed: {episode_id}")
        if result.get("episode_id") != episode_id or result.get("error") is not None:
            raise ValueError(f"Invalid online result: {episode_id}")
        fault_count = entry["fault_count"]
        exact = single_correct(result["prediction"], result["ground_truth"]) if fault_count == 1 else result["root_cause_exact_set"]
        in_tokens = result["in_tokens"]
        out_tokens = result["out_tokens"]
        rows.append({
            "episode_id": episode_id, "fault_count": fault_count,
            "observability": result.get("observability_condition"), "exact": bool(exact),
            "rounds": result["rounds"], "tool_calls": result["tool_calls"],
            "llm_calls": result["llm_calls"], "TTA_seconds": result["TTA"],
            "in_tokens": in_tokens, "out_tokens": out_tokens,
            "total_tokens": in_tokens + out_tokens,
            "root_cause_f1": None if fault_count == 1 else result.get("root_cause_f1"),
        })
    if not rows:
        raise ValueError("No completed online cases to summarize")
    singles = [row for row in rows if row["fault_count"] == 1]
    doubles = [row for row in rows if row["fault_count"] == 2]
    summary = {
        "mode": "real_non_forced_online_accuracy", "split": status["split"],
        "complete": complete, "expected_cases": args.expected_cases,
        "status_completed": status["completed"], "status_failed": status["failed"],
        "status_pending": status["pending"],
        "epsilon": status["epsilon"], "max_rounds": status["max_rounds"],
        "test_used_for_selection": False,
        "n": len(rows), "n_single": len(singles), "n_double": len(doubles),
        "overall_correct_count": sum(row["exact"] for row in rows),
        "overall_exact_accuracy": mean(int(row["exact"]) for row in rows),
        "single_correct_count": sum(row["exact"] for row in singles),
        "single_exact_accuracy": mean(int(row["exact"]) for row in singles),
        "single_mean_rounds": mean(row["rounds"] for row in singles),
        "double_exact_set_accuracy": mean(int(row["exact"]) for row in doubles),
        "double_root_f1": mean(row["root_cause_f1"] for row in doubles),
        **efficiency(rows),
        "stop_round_counts": dict(sorted(Counter(row["rounds"] for row in rows).items())),
        "incorrect_single_episodes": [row["episode_id"] for row in singles if not row["exact"]],
        "incorrect_double_episodes": [row["episode_id"] for row in doubles if not row["exact"]],
        "strata": {}, "plan_root": status.get("plan_root"),
        "source_memory_sha256_before": status["source_memory_sha256_before"],
        "source_memory_sha256_after": status["source_memory_sha256_after"],
        "source_memory_unchanged": status["source_memory_sha256_before"] == status["source_memory_sha256_after"],
    }
    for stratum in sorted({row["observability"] for row in singles if row["observability"]}):
        group = [row for row in singles if row["observability"] == stratum]
        summary["strata"][stratum] = {
            "n_single": len(group), "single_correct_count": sum(row["exact"] for row in group),
            "single_exact_accuracy": mean(int(row["exact"]) for row in group),
            **efficiency(group),
        }
    output = args.status.parent
    prefix = "accuracy" if complete else "interim"
    (output / f"{prefix}_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
    )
    (output / f"{prefix}_per_case.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
