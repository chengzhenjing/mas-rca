#!/usr/bin/env python3
"""Summarize the realized cost of completed forced-round trace-generation runs."""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from scripts.tune_stop_hyperparameters import load_json, sha256


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--status", required=True, type=Path)
    parser.add_argument("--expected-cases", required=True, type=int)
    args = parser.parse_args()
    status = load_json(args.status)
    if (
        status.get("completed") != args.expected_cases
        or status.get("failed") != 0
        or status.get("pending") != 0
    ):
        raise ValueError("Trace generation is not complete")

    rows = []
    for episode_id, entry in sorted(status["episodes"].items()):
        if entry.get("status") != "completed":
            raise ValueError(f"Unexpected episode status: {episode_id}")
        path = Path(entry["result_path"])
        result = load_json(path)
        if entry.get("result_sha256") and sha256(path) != entry["result_sha256"]:
            raise ValueError(f"Result hash changed: {episode_id}")
        if result.get("episode_id") != episode_id or result.get("error") is not None:
            raise ValueError(f"Invalid result: {episode_id}")
        config = result.get("config") or {}
        if not config.get("force_rounds") or result.get("rounds") != 5:
            raise ValueError(f"Not a forced-five-round result: {episode_id}")
        rows.append({
            "episode_id": episode_id,
            "fault_count": entry["fault_count"],
            "rounds": result["rounds"],
            "TTA_seconds": result["TTA"],
            "in_tokens": result["in_tokens"],
            "out_tokens": result["out_tokens"],
            "total_tokens": result["in_tokens"] + result["out_tokens"],
            "tool_calls": result["tool_calls"],
            "llm_calls": result["llm_calls"],
        })

    def metrics(group: list[dict]) -> dict:
        if not group:
            return {
                "n": 0, "mean_rounds": None, "mean_TTA_seconds": None,
                "median_TTA_seconds": None, "mean_in_tokens_per_case": None,
                "mean_out_tokens_per_case": None, "mean_total_tokens_per_case": None,
                "total_tokens": 0, "mean_tool_calls_per_case": None,
                "mean_llm_calls_per_case": None,
            }
        return {
            "n": len(group),
            "mean_rounds": statistics.mean(row["rounds"] for row in group),
            "mean_TTA_seconds": statistics.mean(row["TTA_seconds"] for row in group),
            "median_TTA_seconds": statistics.median(row["TTA_seconds"] for row in group),
            "mean_in_tokens_per_case": statistics.mean(row["in_tokens"] for row in group),
            "mean_out_tokens_per_case": statistics.mean(row["out_tokens"] for row in group),
            "mean_total_tokens_per_case": statistics.mean(row["total_tokens"] for row in group),
            "total_tokens": sum(row["total_tokens"] for row in group),
            "mean_tool_calls_per_case": statistics.mean(row["tool_calls"] for row in group),
            "mean_llm_calls_per_case": statistics.mean(row["llm_calls"] for row in group),
        }

    summary = {
        "mode": "forced_five_round_trace_generation_cost",
        "not_selected_configuration_online_cost": True,
        "expected_cases": args.expected_cases,
        **metrics(rows),
        "single_fault": metrics([row for row in rows if row["fault_count"] == 1]),
        "double_fault": metrics([row for row in rows if row["fault_count"] == 2]),
    }
    output = args.status.parent / "cost_summary.json"
    output.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
