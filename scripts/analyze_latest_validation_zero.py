#!/usr/bin/env python3
"""Audit why every latest-validation replay round has zero exact diagnoses."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from scripts.tune_extended_stop_hyperparameters import TRACE_ROOT, load_cases
from scripts.tune_stop_hyperparameters import load_json

LATEST_VALIDATION_STATUS = TRACE_ROOT / "validation_latest" / "qwen3.8-flash" / "status.json"


def component_name(value):
    return (value or {}).get("name") if isinstance(value, dict) else None


def main():
    cases = load_cases("validation", LATEST_VALIDATION_STATUS)
    rows = []
    field_hits = {key: [0] * 5 for key in ("component", "system_level", "fault_type", "exact")}
    for case in cases:
        result = load_json(Path(case["result_path"]))
        truth = result["ground_truth"]
        rounds = []
        for index, row in enumerate(case["rounds"]):
            answer = row["answer"] or {}
            matches = {
                "component": component_name(answer.get("component")) == component_name(truth.get("component")),
                "system_level": answer.get("system_level") == truth.get("system_level"),
                "fault_type": answer.get("fault_type") == truth.get("fault_type"),
                "exact": case["correct"][index],
            }
            for key, value in matches.items():
                field_hits[key][index] += int(bool(value))
            rounds.append({
                "round": index + 1,
                "prediction": {
                    "component": component_name(answer.get("component")),
                    "system_level": answer.get("system_level"),
                    "fault_type": answer.get("fault_type"),
                },
                "matches": matches,
            })
        rows.append({
            "episode_id": case["episode_id"],
            "observability": case["observability"],
            "truth": {
                "component": component_name(truth.get("component")),
                "system_level": truth.get("system_level"),
                "fault_type": truth.get("fault_type"),
            },
            "rounds": rounds,
        })
    summary = {
        "case_count": len(rows),
        "problem_groups": dict(Counter(row["episode_id"].split("--")[0] for row in rows)),
        "field_correct_counts_by_round": field_hits,
        "cases": rows,
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
