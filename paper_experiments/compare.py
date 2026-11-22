"""Aggregate timestamped summary.json files into paper-ready CSV tables.

Usage:
  python -m paper_experiments.compare RUN_DIR [RUN_DIR ...] --output comparison_dir
"""

import argparse
import csv
import json
from pathlib import Path

from .common import dump, joint_rca_summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    rows = []
    for run in args.runs:
        path = run / "summary.json"
        data = json.loads(path.read_text(encoding="utf-8"))
        for row in data["rows"]:
            rows.append({key: row.get(key) for key in (
                "method", "condition", "problem_id", "repeat", "success", "system_level_correct",
                "fault_type_correct", "component_correct", "pair_at_1", "rca_succ_stratus",
                "TTA", "rounds", "tool_calls", "llm_calls", "in_tokens", "out_tokens", "error",
            )})
    if not rows:
        raise ValueError("No result rows found")
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "per_run.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    grouped = {}
    for row in rows:
        grouped.setdefault((row["method"], row["condition"]), []).append(row)
    aggregate = []
    for (method, condition), items in sorted(grouped.items()):
        done = [row for row in items if not row.get("error")]

        def mean(key):
            values = [float(row[key]) for row in done if row.get(key) is not None]
            return sum(values) / len(values) if values else None

        aggregate.append({
            "method": method, "condition": condition, "runs": len(items), "completed": len(done),
            "success_rate": mean("success"), "pair_at_1": mean("pair_at_1"),
            "rca_succ_stratus": mean("rca_succ_stratus"), "component_accuracy": mean("component_correct"),
            "avg_TTA": mean("TTA"), "avg_tool_calls": mean("tool_calls"),
            "avg_in_tokens": mean("in_tokens"), "avg_out_tokens": mean("out_tokens"),
        })
        if method in {"stratus", "aoi"}:
            aggregate[-1].update(joint_rca_summary(items))
            aggregate[-1]["success_rate"] = aggregate[-1]["joint_accuracy"]
    with (args.output / "comparison.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(dict.fromkeys(key for row in aggregate for key in row)))
        writer.writeheader()
        writer.writerows(aggregate)
    dump(args.output / "comparison.json", aggregate)
    print(args.output)


if __name__ == "__main__":
    main()
