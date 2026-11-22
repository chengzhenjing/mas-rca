#!/usr/bin/env python3
"""Summarize realized non-forced validation runs against the selected replay."""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from scripts.tune_stop_hyperparameters import (
    DEFAULT_VALIDATION_STATUS, answer_key, exact_binomial_two_sided,
    load_json, sha256, single_correct,
)


def mean(values):
    return float(np.mean(values)) if values else None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--status", required=True, type=Path)
    parser.add_argument("--results", required=True, type=Path)
    parser.add_argument("--forced-status", type=Path, default=DEFAULT_VALIDATION_STATUS)
    args = parser.parse_args()
    status = load_json(args.status)
    if status.get("mode") != "online_confirmation" or status.get("completed") != 28 or status.get("failed") != 0:
        raise ValueError("Online confirmation is not complete")
    forced_status = load_json(args.forced_status)
    if forced_status.get("completed") != 28 or forced_status.get("failed") != 0:
        raise ValueError("Forced-three-round validation is not complete")
    selection = load_json(args.results / "final_selection.json")["selected"]
    if status["epsilon"] != selection["epsilon"] or status["max_rounds"] != selection["max_rounds"]:
        raise ValueError("Online status does not match selected configuration")
    replay_document = load_json(args.results / "validation" / "per_case_replay.json")
    replay_key = f"epsilon={selection['epsilon']:.3f};max_rounds={selection['max_rounds']}"
    replay = {row["episode_id"]: row for row in replay_document[replay_key]}
    rows = []
    for episode_id, entry in sorted(status["episodes"].items()):
        result_path = Path(entry["result_path"])
        result = load_json(result_path)
        if sha256(result_path) != entry["result_sha256"]:
            raise ValueError(f"Online result hash changed: {episode_id}")
        exact = single_correct(result["prediction"], result["ground_truth"]) if entry["fault_count"] == 1 else result["root_cause_exact_set"]
        forced_result = load_json(Path(forced_status["episodes"][episode_id]["result_path"]))
        forced_exact = single_correct(forced_result["prediction"], forced_result["ground_truth"]) if entry["fault_count"] == 1 else forced_result["root_cause_exact_set"]
        answers = load_json(Path(entry["round_answers_path"]))["rounds"]
        adjudication_changed = None
        if entry["fault_count"] == 1:
            prediction = result["prediction"]
            adjudication_changed = answer_key(prediction) != answer_key(answers[-1]["answer"])
        rows.append({
            "episode_id": episode_id, "fault_count": entry["fault_count"],
            "observability": result.get("observability_condition"), "exact": bool(exact),
            "forced_three_exact": bool(forced_exact),
            "forced_three_tool_calls": forced_result["tool_calls"],
            "rounds": result["rounds"], "tool_calls": result["tool_calls"],
            "llm_calls": result["llm_calls"], "TTA_seconds": result["TTA"],
            "early_stop": result["rounds"] < status["max_rounds"],
            "stop_action": answers[-1]["decision"].get("action"),
            "adjudication_changed_top1": adjudication_changed,
            "replay_exact": replay[episode_id]["correct"], "replay_rounds": replay[episode_id]["stop_round"],
        })
    singles = [row for row in rows if row["fault_count"] == 1]
    doubles = [row for row in rows if row["fault_count"] == 2]
    current = np.array([row["exact"] for row in singles], dtype=float)
    counterfactual = np.array([row["replay_exact"] for row in singles], dtype=float)
    current_rounds = np.array([row["rounds"] for row in singles], dtype=float)
    replay_rounds = np.array([row["replay_rounds"] for row in singles], dtype=float)
    rng = np.random.default_rng(20261122)
    indices = rng.integers(0, len(singles), size=(20000, len(singles)))
    accuracy_delta = current[indices].mean(axis=1) - counterfactual[indices].mean(axis=1)
    rounds_delta = current_rounds[indices].mean(axis=1) - replay_rounds[indices].mean(axis=1)
    online_only = int(np.sum((current == 1) & (counterfactual == 0)))
    replay_only = int(np.sum((current == 0) & (counterfactual == 1)))
    forced = np.array([row["forced_three_exact"] for row in singles], dtype=float)
    forced_accuracy_delta = current[indices].mean(axis=1) - forced[indices].mean(axis=1)
    online_only_forced = int(np.sum((current == 1) & (forced == 0)))
    forced_only = int(np.sum((current == 0) & (forced == 1)))
    summary = {
        "mode": "real_non_forced_online_validation",
        "epsilon": status["epsilon"], "max_rounds": status["max_rounds"],
        "n": len(rows), "n_single": len(singles), "n_double": len(doubles),
        "overall_exact_accuracy": mean([int(row["exact"]) for row in rows]),
        "single_exact_accuracy": mean([int(row["exact"]) for row in singles]),
        "single_correct_count": sum(row["exact"] for row in singles),
        "double_exact_set_accuracy": mean([int(row["exact"]) for row in doubles]),
        "double_root_f1": mean([load_json(Path(status["episodes"][row["episode_id"]]["result_path"]))["root_cause_f1"] for row in doubles]),
        "single_mean_rounds": mean([row["rounds"] for row in singles]),
        "single_mean_tool_calls": mean([row["tool_calls"] for row in singles]),
        "single_mean_llm_calls": mean([row["llm_calls"] for row in singles]),
        "single_median_TTA_seconds": float(np.median([row["TTA_seconds"] for row in singles])),
        "early_stops": sum(row["early_stop"] for row in rows),
        "single_stop_round_counts": dict(sorted(Counter(row["rounds"] for row in singles).items())),
        "single_adjudication_changed_top1": sum(bool(row["adjudication_changed_top1"]) for row in singles),
        "incorrect_single_episodes": [row["episode_id"] for row in singles if not row["exact"]],
        "incorrect_double_episodes": [row["episode_id"] for row in doubles if not row["exact"]],
        "online_minus_selected_replay": {
            "single_accuracy_delta": float(current.mean() - counterfactual.mean()),
            "single_accuracy_delta_ci95": [float(value) for value in np.percentile(accuracy_delta, [2.5, 97.5])],
            "single_rounds_delta": float(current_rounds.mean() - replay_rounds.mean()),
            "single_rounds_delta_ci95": [float(value) for value in np.percentile(rounds_delta, [2.5, 97.5])],
            "online_only_correct": online_only, "replay_only_correct": replay_only,
            "mcnemar_exact_p": exact_binomial_two_sided(min(online_only, replay_only), online_only + replay_only),
            "note": "Independent online LLM runs, not the same random trajectories; paired by episode only."
        },
        "online_vs_forced_three_final_adjudication": {
            "forced_three_single_correct_count": int(forced.sum()),
            "forced_three_single_exact_accuracy": float(forced.mean()),
            "forced_three_single_mean_tool_calls": mean([row["forced_three_tool_calls"] for row in singles]),
            "single_accuracy_delta": float(current.mean() - forced.mean()),
            "single_accuracy_delta_ci95": [float(value) for value in np.percentile(forced_accuracy_delta, [2.5, 97.5])],
            "online_only_correct": online_only_forced, "forced_three_only_correct": forced_only,
            "mcnemar_exact_p": exact_binomial_two_sided(min(online_only_forced, forced_only), online_only_forced + forced_only),
            "note": "Both are real end-to-end runs with final adjudication, but they are independent stochastic LLM runs paired only by episode."
        },
        "strata": {},
        "source_memory_sha256_before": status["source_memory_sha256_before"],
        "source_memory_sha256_after": status["source_memory_sha256_after"],
        "source_memory_unchanged": status["source_memory_sha256_before"] == status["source_memory_sha256_after"],
    }
    for stratum in sorted({row["observability"] for row in singles if row["observability"]}):
        group = [row for row in singles if row["observability"] == stratum]
        summary["strata"][stratum] = {
            "n_single": len(group), "single_exact_accuracy": mean([int(row["exact"]) for row in group]),
            "single_mean_rounds": mean([row["rounds"] for row in group]),
        }
    args.results.mkdir(parents=True, exist_ok=True)
    (args.results / "online_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    (args.results / "online_per_case.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
