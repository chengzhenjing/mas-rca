#!/usr/bin/env python3
"""Check a required-dependency rerank using already recorded Full tool results."""

import argparse
import json
from pathlib import Path
import time

from summarize_rca60_mechanism_study import ROOT, read_json
from summarize_rca60_g001_additive import evaluate
from scenario_augmentation.rca60.required_route import reconcile_prediction


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_name")
    parser.add_argument("--watch", action="store_true")
    args = parser.parse_args()
    if Path(args.run_name).name != args.run_name:
        parser.error("run_name must be a single directory name")
    work = ROOT / ".parallel" / args.run_name
    development = set(read_json(work / "route_replay_development_cases.json"))
    case_cache = {}
    previous_mtime = None
    while True:
        checkpoint = work / "incremental_review.json"
        modified = checkpoint.stat().st_mtime_ns
        final = work / "paired_summary.json"
        finished = final.exists() and read_json(final)["valid"] == read_json(checkpoint)["verified_runs"]
        if previous_mtime != modified or finished:
            progress = read_json(checkpoint)
            runs = read_json(work / "status.json")["runs"]
            rows = []
            for case, arms in progress["cases"].items():
                if "full" not in arms:
                    continue
                record = runs[f"{case}:full"]
                result_path = record["result_path"]
                if result_path not in case_cache:
                    raw = read_json(Path(result_path))
                    trace = read_json(Path(record["trace_path"]))
                    revised, route = reconcile_prediction(raw["prediction"], trace["rounds"], trace["llm_calls"])
                    case_cache[result_path] = {
                        "case": case, "development": case in development,
                        "original_exact": arms["full"]["exact"],
                        "replay_exact": evaluate(revised, raw["ground_truth"])["pair_at_1"],
                        "original_component": raw["prediction"]["component"],
                        "replay_component": revised["component"], "observed_required_route": route,
                    }
                rows.append(case_cache[result_path])
            summary = {}
            for key, included in (("development", True), ("later_cases", False)):
                part = [row for row in rows if row["development"] == included]
                summary[key] = {
                    "n": len(part), "original_exact": sum(r["original_exact"] for r in part),
                    "replay_exact": sum(r["replay_exact"] for r in part),
                    "regressions": sum(r["original_exact"] and not r["replay_exact"] for r in part),
                }
            staged = work / ".route_replay.tmp"
            staged.write_text(json.dumps({"summary": summary, "rows": rows}, indent=2) + "\n")
            staged.replace(work / "route_replay.json")
            print(json.dumps(summary), flush=True)
            previous_mtime = modified
        if finished or not args.watch:
            return
        time.sleep(30)


if __name__ == "__main__":
    main()
