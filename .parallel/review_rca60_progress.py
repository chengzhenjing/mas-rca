#!/usr/bin/env python3
"""Report the available Full comparisons and exact bounds on unfinished scores."""

from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
import json
from pathlib import Path
import time

import summarize_rca60_mechanism_study as scoring


def review(report, lock):
    cases = lock["cases"]
    controls = [arm for arm in lock["arms"] if arm != "full"]
    rows = {(r["case"], r["arm"]): r for r in report["rows"] if r["valid"]}
    comparisons = {}
    for arm in controls:
        counts, minimum, maximum = Counter(), 0, 0
        for case in cases:
            full, control = rows.get((case, "full")), rows.get((case, arm))
            left = int(full["pair_at_1"]) if full else None
            right = int(control["pair_at_1"]) if control else None
            minimum += (left if left is not None else 0) - (right if right is not None else 1)
            maximum += (left if left is not None else 1) - (right if right is not None else 0)
            if left is not None and right is not None:
                counts[left - right] += 1
        comparisons[arm] = {
            "paired": sum(counts.values()), "wins": counts[1], "ties": counts[0], "losses": counts[-1],
            "final_margin_min": minimum, "final_margin_max": maximum,
        }
    cases_with_results = {}
    for case in cases:
        available = {}
        for arm in lock["arms"]:
            row = rows.get((case, arm))
            if row:
                available[arm] = {
                    "exact": row["pair_at_1"],
                    "failed_fields": [name for name in ("component", "system_level", "fault_type")
                                      if not row[f"{name}_correct"]],
                    "rounds": row["rounds"], "seconds": row["TTA"],
                }
        if available:
            cases_with_results[case] = available
    return {
        "verified_runs": report["valid"], "expected_runs": report["expected"],
        "paired_all_arms": len(report["all_arms_paired_cases"]), "per_arm": report["per_arm"],
        "eligible_for_early_conclusion": bool(controls) and all(x["final_margin_min"] > 0 for x in comparisons.values()),
        "vs_full": comparisons, "cases": cases_with_results, "problems": report["problems"],
    }


def validate_variant_locks(reference_lock, variant_lock):
    for field in ("cases", "design_sha256", "model", "memory_sha256", "memory_blocks",
                  "opening_rosters", "four_expert_rosters", "opening_trace_followup", "case_profile",
                  "case_manifest_sha256", "case_observation_scopes"):
        if reference_lock.get(field) != variant_lock.get(field):
            raise ValueError(f"The controls cannot be reused with a different {field}")
    if variant_lock.get("arms") != ["full"] or variant_lock.get("full_variant") != "required_route_v1":
        raise ValueError("Expected a standalone required-route Full run")
    if set(reference_lock["arms"]) != {*scoring.FIXED4_ARMS, "full"}:
        raise ValueError("Expected six compatible fixed-team controls")
    original_code, variant_code = reference_lock["code_sha256"], variant_lock["code_sha256"]
    for path in ("paper_experiments/core.py", "paper_experiments/vanilla_mas.py", "paper_experiments/common.py",
                 "scenario_augmentation/rca60/observations.py", "scenario_augmentation/rca60/problem.py",
                 "scenario_augmentation/rca60/runtime.py", "scenario_augmentation/rca60/case_profile.py",
                 "scenario_augmentation/rca60/episode.py", "scenario_augmentation/rca60/manifests.py"):
        if original_code[path] != variant_code[path]:
            raise ValueError(f"The controls cannot be reused after changing {path}")


def compare_variant(reference, variant, reference_lock, variant_lock):
    validate_variant_locks(reference_lock, variant_lock)
    rows = [row for row in reference["rows"] if row["arm"] != "full"] + variant["rows"]
    valid = {(row["case"], row["arm"]) for row in rows if row["valid"]}
    return {
        **reference, "rows": rows, "valid": len(valid),
        "per_arm": {**reference["per_arm"], "full": variant["per_arm"]["full"]},
        "all_arms_paired_cases": [case for case in reference_lock["cases"]
                                  if all((case, arm) in valid for arm in reference_lock["arms"])],
        "problems": {**{key: value for key, value in reference["problems"].items() if not key.endswith(":full")},
                     **variant["problems"]},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_name")
    parser.add_argument("--full-run-name", help="Replace original Full with a compatible standalone revised Full run")
    parser.add_argument("--reference-work", type=Path, help="Read the control run from another checkout")
    parser.add_argument("--watch", action="store_true")
    args = parser.parse_args()
    if any(Path(name).name != name for name in (args.run_name, args.full_run_name) if name is not None):
        parser.error("run_name must be a single directory name")
    work = args.reference_work.resolve() if args.reference_work else scoring.ROOT / ".parallel" / args.run_name
    if work.name != args.run_name:
        parser.error("The reference work directory must match run_name")
    lock = scoring.read_json(work / "cohort.json")
    status = work / "status.json"
    variant_work = scoring.ROOT / ".parallel" / args.full_run_name if args.full_run_name else None
    variant_lock = scoring.read_json(variant_work / "cohort.json") if variant_work else None
    original = scoring.evaluate_run
    cache = {}

    def evaluate_cached(record, *params):
        path = record["result_path"]
        if path not in cache:
            cache[path] = original(record, *params)
        return deepcopy(cache[path])

    scoring.evaluate_run = evaluate_cached
    modification = None
    while True:
        current = (status.stat().st_mtime_ns, (variant_work / "status.json").stat().st_mtime_ns if variant_work else None)
        done = (work / "paired_summary.json").exists()
        if variant_work:
            done = done and (variant_work / "paired_summary.json").exists()
        if modification != current or done:
            scored = scoring.summarize(work)
            if variant_work:
                scored = compare_variant(scored, scoring.summarize(variant_work), lock, variant_lock)
            result = review(scored, lock)
            result["run_name"] = work.name
            if variant_work:
                result["revised_full_run"] = variant_work.name
                result["reused_full_traces"] = sum(
                    row["valid"] and row.get("execution_origin") == "verified_trace_prefix"
                    for row in scored["rows"] if row["arm"] == "full"
                )
            target = (variant_work or work) / "incremental_review.json"
            staged = target.with_suffix(".tmp")
            staged.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            staged.replace(target)
            modification = current
            print(json.dumps({key: value for key, value in result.items() if key not in {"cases", "per_arm"}},
                             ensure_ascii=False), flush=True)
        if done or not args.watch:
            return
        time.sleep(30)


if __name__ == "__main__":
    main()
