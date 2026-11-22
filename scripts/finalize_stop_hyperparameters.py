#!/usr/bin/env python3
"""Apply the preregistered validation one-SE rule to three training finalists."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RESULTS = ROOT / "aiopslab" / "data" / "results" / "paper_experiments" / "hyperparameter_tuning"


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    args = parser.parse_args()
    training = load(args.results / "train" / "selection.json")
    validation = load(args.results / "validation" / "grid_results.json")
    rows = validation["rows"]
    nominees = [
        ("robust", training["robust_candidate"]),
        ("pure_accuracy", training["pure_accuracy_candidate"]),
        ("default", training["default"]),
    ]
    finalists = []
    for label, nominee in nominees:
        matches = [row for row in rows if row["epsilon"] == nominee["epsilon"] and row["max_rounds"] == nominee["max_rounds"]]
        if len(matches) != 1:
            raise ValueError(f"Missing unique validation finalist: {label} {nominee}")
        finalists.append({"label": label, **matches[0]})
    n = 27
    best_correct = max(round(row["single_exact_accuracy"] * n) for row in finalists)
    best_accuracy = best_correct / n
    standard_error = math.sqrt(best_accuracy * (1 - best_accuracy) / n)
    cutoff = best_accuracy - standard_error
    eligible = [row for row in finalists if row["single_exact_accuracy"] + 1e-12 >= cutoff]
    min_rounds = min(row["single_mean_rounds"] for row in eligible)
    eligible = [row for row in eligible if abs(row["single_mean_rounds"] - min_rounds) < 1e-12]
    eligible_best_correct = max(round(row["single_exact_accuracy"] * n) for row in eligible)
    eligible = [row for row in eligible if round(row["single_exact_accuracy"] * n) == eligible_best_correct]
    priority = {"robust": 0, "pure_accuracy": 1, "default": 2}
    selected = min(eligible, key=lambda row: priority[row["label"]])
    output = {
        "rule": "Among default/pure-accuracy/robust training finalists only: validation one-SE accuracy band, then minimum mean rounds, maximum accuracy, then robust/pure/default priority.",
        "validation_participated_in_selection": True, "test_used": False,
        "validation_single_count": n, "validation_best_correct": best_correct,
        "validation_one_standard_error": standard_error, "validation_accuracy_cutoff": cutoff,
        "finalists": finalists, "eligible_labels": [row["label"] for row in eligible],
        "selected": {
            "label": selected["label"], "epsilon": selected["epsilon"], "max_rounds": selected["max_rounds"],
            "validation_single_exact_accuracy": selected["single_exact_accuracy"],
            "validation_single_mean_rounds": selected["single_mean_rounds"],
        },
        "online_command": (
            f"venv/bin/python scripts/run_validation_online_confirmation.py "
            f"--epsilon {selected['epsilon']} --max-rounds {selected['max_rounds']} "
            f"--output-root aiopslab/data/results/paper_experiments/validation_online/"
            f"qwen3.8-flash_epsilon{selected['epsilon']}_rounds{selected['max_rounds']}"
        ),
    }
    path = args.results / "final_selection.json"
    path.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(output, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
