#!/usr/bin/env python3
"""Recompute final 37-case metrics and verify every result/trace artifact hash."""

from __future__ import annotations

import argparse
from pathlib import Path
from statistics import mean
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.run_original_stop_replay import load_json, sha256, utc_now, write_json

FIELDS = ("joint_correct", "component_correct", "system_level_correct", "fault_type_correct")
COSTS = ("rounds", "tool_calls", "in_tokens", "out_tokens", "llm_seconds")


def final_runs(root: Path, workers: tuple[str, str]) -> dict[str, dict]:
    runs: dict[str, dict] = {}
    for worker in workers:
        first = load_json(root / worker / "status.json")
        retry = load_json(root / "retry1" / worker / "status.json")
        if first["pending"] or retry["pending"]:
            raise ValueError(f"Nonterminal status under {worker}")
        for source in (first, retry):
            for key, row in source["runs"].items():
                if key in runs and runs[key].get("status") == "completed":
                    raise ValueError(f"Completed run was duplicated: {key}")
                runs[key] = row
    if len(runs) != 37:
        raise ValueError(f"Expected 37 final runs, found {len(runs)}")
    return runs


def audit(runs: dict[str, dict], merged: dict, key: str) -> dict:
    valid = [row for row in runs.values() if row.get("status") == "completed"]
    metrics = merged[key]
    if len(valid) != metrics["valid"]:
        raise ValueError(f"Valid-count mismatch for {key}")
    for row in valid:
        result_path = Path(row["result_path"])
        trace_path = Path(row["trace_path"])
        if sha256(result_path) != row["result_sha256"] or sha256(trace_path) != row["trace_sha256"]:
            raise ValueError(f"Artifact hash mismatch: {row['episode_id']}")
        result = load_json(result_path)
        trace = load_json(trace_path)
        if result.get("episode_id") != row["episode_id"] or result.get("model") != "qwen3.8-flash":
            raise ValueError(f"Artifact identity mismatch: {row['episode_id']}")
        if result.get("error") is not None or trace.get("error") is not None:
            raise ValueError(f"Completed artifact contains an error: {row['episode_id']}")
        config = result.get("config") or {}
        expected_controls = {
            "max_steps": 6, "max_rounds": 4,
            "max_team_size": 3 if key == "frozen_memory" else 4,
        }
        if any(config.get(name) != value for name, value in expected_controls.items()):
            raise ValueError(f"Artifact controls mismatch: {row['episode_id']}: {config}")
    recomputed = {
        "valid": len(valid),
        "artifact_hash_pairs_verified": len(valid),
        "correct": sum(row.get("joint_correct") is True for row in valid),
    }
    if recomputed["correct"] != metrics["correct"]:
        raise ValueError(f"Joint-correct mismatch for {key}")
    for field in FIELDS:
        recomputed[field] = sum(row.get(field) is True for row in valid)
    for cost in COSTS:
        value = float(mean(row[cost] for row in valid)) if valid else None
        recomputed[f"mean_{cost}_valid"] = value
        if abs(value - metrics[f"mean_{cost}_valid"]) > 1e-8:
            raise ValueError(f"Cost mismatch for {key}: {cost}")
    recomputed["failed_without_result"] = sorted(
        row["episode_id"] for row in runs.values()
        if row.get("status") == "failed" and not row.get("result_path")
    )
    return recomputed


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ours-root", type=Path, required=True)
    parser.add_argument("--vanilla-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    ours_root, vanilla_root = args.ours_root.resolve(), args.vanilla_root.resolve()
    ours_runs = final_runs(ours_root, ("shard1", "shard2"))
    vanilla_runs = final_runs(vanilla_root, ("worker-c", "worker-d"))
    ours_merged = load_json(ours_root / "memory_effect.json")
    vanilla_merged = load_json(vanilla_root / "vanilla_results.json")
    result = {
        "schema_version": 1,
        "audited_at": utc_now(),
        "ours": audit(ours_runs, ours_merged, "frozen_memory"),
        "vanilla_mas": audit(vanilla_runs, vanilla_merged, "vanilla_mas"),
        "all_result_and_trace_hashes_match": True,
        "all_summary_counts_and_costs_recomputed": True,
    }
    write_json(args.output.resolve(), result)
    print(f"output={args.output.resolve()}")
    print(f"ours={result['ours']}")
    print(f"vanilla_mas={result['vanilla_mas']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
