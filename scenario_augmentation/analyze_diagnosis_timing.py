#!/usr/bin/env python3
"""Summarize model-call latency and token usage from one diagnosis trace."""

from __future__ import annotations

import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir", type=Path, help="Directory containing result.json and trace.json")
    args = parser.parse_args()
    result = json.loads((args.run_dir / "result.json").read_text(encoding="utf-8"))
    trace = json.loads((args.run_dir / "trace.json").read_text(encoding="utf-8"))
    calls = trace.get("llm_calls", [])
    groups = defaultdict(list)
    for call in calls:
        groups[call.get("stage", "unknown")].append(call)

    stages = []
    for stage, items in groups.items():
        durations = [item.get("seconds", 0) for item in items]
        usages = [item.get("usage") or {} for item in items]
        stages.append({
            "stage": stage,
            "calls": len(items),
            "errors": sum(item.get("error") is not None for item in items),
            "total_seconds": round(sum(durations), 3),
            "mean_seconds": round(statistics.mean(durations), 3),
            "median_seconds": round(statistics.median(durations), 3),
            "max_seconds": round(max(durations), 3),
            "input_tokens": sum(usage.get("prompt_tokens") or 0 for usage in usages),
            "output_tokens": sum(usage.get("completion_tokens") or 0 for usage in usages),
            "reasoning_tokens": sum(
                (usage.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0
                for usage in usages
            ),
        })
    stages.sort(key=lambda item: item["total_seconds"], reverse=True)
    rounds = [{
        "round": item.get("round"),
        "team_size": len(item.get("team", [])),
        "tool_calls": item.get("tool_calls"),
        "candidate_scores": len(item.get("category_scores", [])),
        "repairs": sorted(item.get("repairs", {})),
        "discarded_candidates": sum(
            len(values) for values in item.get("discarded_candidates", {}).values()
        ),
    } for item in trace.get("rounds", [])]
    durations = [call.get("seconds", 0) for call in calls]
    output = {
        "episode_id": result.get("episode_id"),
        "model": result.get("model"),
        "TTA_seconds": result.get("TTA"),
        "rounds": rounds,
        "tool_calls": result.get("tool_calls"),
        "llm_calls": len(calls),
        "failed_llm_calls": sum(call.get("error") is not None for call in calls),
        "llm_seconds_sum": round(sum(durations), 3),
        "llm_seconds_mean": round(statistics.mean(durations), 3) if durations else None,
        "llm_seconds_median": round(statistics.median(durations), 3) if durations else None,
        "llm_seconds_max": round(max(durations), 3) if durations else None,
        "calls_over_60_seconds": sum(value > 60 for value in durations),
        "calls_over_120_seconds": sum(value > 120 for value in durations),
        "input_tokens": result.get("in_tokens"),
        "output_tokens": result.get("out_tokens"),
        "reasoning_tokens": result.get("reasoning_tokens"),
        "stages": stages,
    }
    print(json.dumps(output, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
