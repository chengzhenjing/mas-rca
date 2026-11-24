#!/usr/bin/env python3
"""Select all configurations tied for the highest combined train+validation accuracy."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def correct_count(row: dict, prefix: str) -> int:
    metric = "single_exact_accuracy" if prefix == "single" else "double_exact_set_accuracy"
    count = row[f"n_{prefix}"]
    return round(row[metric] * count) if count else 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", required=True, type=Path)
    args = parser.parse_args()
    train = load(args.results / "train" / "grid_results.json")
    validation = load(args.results / "validation" / "grid_results.json")
    train_rows = {(row["epsilon"], row["max_rounds"]): row for row in train["rows"]}
    rows = []
    for val in validation["rows"]:
        key = (val["epsilon"], val["max_rounds"])
        if key not in train_rows:
            raise ValueError(f"Validation candidate absent from training grid: {key}")
        tr = train_rows[key]
        n_single = tr["n_single"] + val["n_single"]
        single_correct = correct_count(tr, "single") + correct_count(val, "single")
        n_double = tr["n_double"] + val["n_double"]
        double_correct = correct_count(tr, "double") + correct_count(val, "double") if n_double else 0
        n = tr["n"] + val["n"]
        overall_correct = single_correct + double_correct
        rows.append({
            "epsilon": val["epsilon"], "max_rounds": val["max_rounds"],
            "train_single_correct": correct_count(tr, "single"), "train_n_single": tr["n_single"],
            "train_single_exact_accuracy": tr["single_exact_accuracy"],
            "validation_single_correct": correct_count(val, "single"), "validation_n_single": val["n_single"],
            "validation_single_exact_accuracy": val["single_exact_accuracy"],
            "joint_single_correct": single_correct, "joint_n_single": n_single,
            "joint_single_exact_accuracy": single_correct / n_single,
            "joint_overall_correct": overall_correct, "joint_n": n,
            "joint_overall_exact_accuracy": overall_correct / n,
            "joint_double_exact_set_accuracy": double_correct / n_double if n_double else None,
            "joint_mean_rounds": (tr["mean_rounds"] * tr["n"] + val["mean_rounds"] * val["n"]) / n,
        })
    if not rows:
        raise ValueError("No shared train+validation candidates")
    best = max(row["joint_single_exact_accuracy"] for row in rows)
    winners = [row for row in rows if abs(row["joint_single_exact_accuracy"] - best) < 1e-12]
    rows.sort(key=lambda row: (-row["joint_single_exact_accuracy"], row["epsilon"], row["max_rounds"]))
    output = {
        "rule": "Among training-admitted candidates only, maximize exact accuracy on the pooled 81 training + 16 latest-validation single-fault episodes; retain every exact tie for final test evaluation.",
        "test_used_for_selection": False, "candidate_count": len(rows),
        "best_joint_single_correct": winners[0]["joint_single_correct"],
        "best_joint_n_single": winners[0]["joint_n_single"],
        "best_joint_single_exact_accuracy": best,
        "highest_configurations": [
            {key: row[key] for key in (
                "epsilon", "max_rounds", "train_single_correct", "train_n_single",
                "validation_single_correct", "validation_n_single", "joint_single_correct",
                "joint_n_single", "joint_single_exact_accuracy", "joint_mean_rounds",
            )} for row in winners
        ],
        "rows": rows,
    }
    path = args.results / "joint_selection.json"
    path.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(output, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
