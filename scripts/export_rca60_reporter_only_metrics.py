"""Summarize the same 60 verified cases for all seven RCA60 methods."""

from __future__ import annotations

import argparse
import json
from math import isfinite
from pathlib import Path
from statistics import mean


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def export(work):
    cohort = read_json(work / "cohort.json")
    summary = read_json(work / "paired_summary.json")
    cases, arms = set(cohort["cases"]), cohort["arms"]
    scoped = set(cohort.get("case_observation_scopes", ())) == cases
    if len(cases) != 60 or len(arms) != 7 or len(set(arms)) != 7:
        raise ValueError("Expected the locked seven-method, 60-case comparison")
    if not scoped and cohort.get("observation_scope") != "reporter_only":
        raise ValueError("Expected the comparison to declare its observation scopes")

    rows = summary["rows"]
    by_case_arm = {(row["case"], row["arm"]): row for row in rows if row["valid"]}
    expected = {(case, arm) for case in cases for arm in arms}
    if (set(by_case_arm) != expected or len(rows) != len(expected)
            or set(summary["all_arms_paired_cases"]) != cases or summary["problems"]):
        raise ValueError("Final metrics require every case to be verified for all seven methods")

    per_arm = {}
    dual = cohort.get("root_cause_count") == 2
    for arm in arms:
        values = [by_case_arm[case, arm] for case in cohort["cases"]]
        for row in values:
            for field in ("TTA", "tokens", "rounds"):
                value = row[field]
                if type(value) not in (int, float) or not isfinite(value) or value <= 0:
                    raise ValueError(f"Missing or invalid {field} for {arm}, {row['case']}")
        exact = sum(row["pair_at_1"] for row in values)
        per_arm[arm] = {
            "cases": len(values),
            "correct": exact,
            "success_rate": exact / len(values),
            "mean_diagnosis_seconds": mean(row["TTA"] for row in values),
            "mean_llm_tokens": mean(row["tokens"] for row in values),
            "mean_rounds": mean(row["rounds"] for row in values),
        }
        if dual:
            for field in ("root_cause_f1", "root_cause_recall"):
                per_arm[arm][f"mean_{field}"] = mean(row[field] for row in values)
    return {
        "run": work.name,
        "model": cohort["model"],
        "design_sha256": cohort["design_sha256"],
        **({"case_manifest_sha256": cohort["case_manifest_sha256"]} if scoped else {}),
        "definitions": {
            "success_rate": ("Fraction with both root components and their system levels and fault types exactly correct"
                             if dual else "Fraction with the exact root component, system level and fault type"),
            "mean_diagnosis_seconds": "Mean diagnosis duration (TTA), in seconds",
            "mean_llm_tokens": "Mean sum of model input and output tokens per case",
            "mean_rounds": "Mean number of diagnostic rounds completed per case",
        },
        "per_arm": per_arm,
        **({"paired_full": summary["paired_full"]} if "paired_full" in summary else {}),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    args = parser.parse_args()
    print(json.dumps(export(args.work), indent=2))


if __name__ == "__main__":
    main()
