#!/usr/bin/env python3
"""Replay the full epsilon=[0,1], max_rounds={1..5} stopping grid."""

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
import scripts.tune_stop_hyperparameters as base
from paper_experiments.multi_root import evaluate_root_causes

TRACE_ROOT = ROOT / "aiopslab" / "data" / "results" / "paper_experiments" / "extended_round_traces"
DEFAULT_TRAIN_STATUS = TRACE_ROOT / "train" / "qwen3.8-flash" / "status.json"
DEFAULT_VALIDATION_STATUS = TRACE_ROOT / "validation" / "qwen3.8-flash" / "status.json"
DEFAULT_OUTPUT = ROOT / "aiopslab" / "data" / "results" / "paper_experiments" / "hyperparameter_tuning_extended"
FULL_GRID = [*base.GRID, 0.35, 0.40, 0.45, 0.50, 0.60, 0.70, 0.80, 0.90, 1.0]
ROUND_GRID = [1, 2, 3, 4, 5]
TRACE_ROUNDS = 5


def load_cases(split: str, status_path: Path) -> list[dict]:
    status = base.load_json(status_path)
    entries = [row for row in status["episodes"].values() if row.get("status") == "completed"]
    entries.sort(key=lambda row: row["episode_id"])
    counts = Counter(row["fault_count"] for row in entries)
    if split == "train":
        expected = Counter({1: 81, 2: 4})
        if counts != expected:
            raise ValueError(f"Incomplete extended {split} trajectories: {dict(counts)}, expected {dict(expected)}")
    elif not entries or status.get("failed") != 0 or status.get("pending") != 0 or status.get("completed") != len(entries):
        raise ValueError(f"Incomplete extended {split} trajectories: {dict(counts)}")
    cases = []
    for entry in entries:
        paths = {key: Path(entry[f"{key}_path"]) for key in ("result", "trace")}
        paths["answers"] = Path(entry["round_answers_path"])
        for label, path in paths.items():
            if not path.is_file():
                raise ValueError(f"Missing {label}: {path}")
            hash_key = {"result": "result_sha256", "trace": "trace_sha256", "answers": "round_answers_sha256"}[label]
            if entry.get(hash_key) and entry[hash_key] != base.sha256(path):
                raise ValueError(f"Extended trajectory hash changed: {path}")
        result, trace, answers = (base.load_json(paths[key]) for key in ("result", "trace", "answers"))
        episode_id = entry["episode_id"]
        if result.get("error") is not None or result.get("episode_id") != episode_id:
            raise ValueError(f"Invalid extended result: {episode_id}")
        if answers.get("model") != "qwen3.8-flash" or trace.get("model") != "qwen3.8-flash":
            raise ValueError(f"Unexpected extended model: {episode_id}")
        if not answers.get("complete") or not answers.get("force_rounds") or not trace.get("force_rounds"):
            raise ValueError(f"Not a complete forced-five-round trajectory: {episode_id}")
        rounds, trace_rounds = answers.get("rounds") or [], trace.get("rounds") or []
        if [row.get("round") for row in rounds] != list(range(1, 6)) or len(trace_rounds) != 5:
            raise ValueError(f"Expected five extended rounds: {episode_id}")
        config = result["config"]
        if config["max_rounds"] != 5 or config["max_steps"] != 6 or config["max_team_size"] != 3:
            raise ValueError(f"Extended fixed controls changed: {episode_id}")
        if config["stop_rule"] != "delta" or config["tau"] != 0.8:
            raise ValueError(f"Extended stop controls changed: {episode_id}")
        per_round = []
        for answer_row, trace_row in zip(rounds, trace_rounds):
            if answer_row["round"] != trace_row["round"]:
                raise ValueError(f"Extended round mismatch: {episode_id}")
            decision = answer_row.get("decision") or {}
            if answer_row["round"] < 5 and type(decision.get("delta_hat")) not in (int, float):
                raise ValueError(f"Missing extended delta_hat: {episode_id} round {answer_row['round']}")
            per_round.append({
                "round": answer_row["round"], "answer": answer_row["answer"],
                "root_causes": answer_row["root_cause_answers"], "decision": decision,
                "tool_calls": trace_row["tool_calls"],
            })
        truth, fault_count = result["ground_truth"], entry["fault_count"]
        correctness, root_f1 = [], []
        for row in per_round:
            if fault_count == 1:
                correctness.append(base.single_correct(row["answer"], truth))
                root_f1.append(None)
            else:
                metrics = evaluate_root_causes(row["root_causes"], truth["root_causes"])
                correctness.append(metrics["root_cause_exact_set"])
                root_f1.append(metrics["root_cause_f1"])
        cases.append({
            "episode_id": episode_id, "fault_count": fault_count,
            "observability": result.get("observability_condition"),
            "original_epsilon": config["epsilon"], "rounds": per_round,
            "correct": correctness, "root_f1": root_f1,
            "result_path": str(paths["result"]), "trace_path": str(paths["trace"]),
            "round_answers_path": str(paths["answers"]),
        })
    return cases


def audit_decision_parity(cases: list[dict]) -> dict:
    checks = 0
    for case in cases:
        previous_key, streak = None, 0
        for row in case["rounds"][:-1]:
            key = base.answer_key(row["answer"])
            same_top = previous_key is not None and key == previous_key
            low_gain = float(row["decision"]["delta_hat"]) < case["original_epsilon"]
            streak = (streak + 1 if same_top else 1) if low_gain else 0
            decision = row["decision"]
            if decision.get("same_top1") != same_top or decision.get("low_gain_streak") != streak:
                raise ValueError(f"Extended saved-decision parity failed: {case['episode_id']} round {row['round']}")
            previous_key = key
            checks += 1
    return {"checks": checks, "mismatches": 0, "rule": "all four non-final rounds recomputed from candidate identity and strict delta < epsilon"}


def boundary_sensitivity(cases: list[dict]) -> dict:
    observed = sorted({float(row["decision"]["delta_hat"]) for case in cases for row in case["rounds"][:-1]})
    representatives = sorted(set([0.0, *FULL_GRID, *[float(np.nextafter(value, math.inf)) for value in observed if value > 0]]))
    signatures = {}
    for max_rounds in ROUND_GRID:
        for epsilon in representatives:
            signature = tuple(base.replay(case, epsilon, max_rounds)["stop_round"] for case in cases)
            signatures.setdefault(max_rounds, {}).setdefault(signature, []).append(epsilon)
    classes = []
    for max_rounds, groups in signatures.items():
        for stops, epsilons in groups.items():
            classes.append({
                "max_rounds": max_rounds, "representative_epsilon": epsilons[0],
                "epsilon_interval_representatives": [min(epsilons), max(epsilons)],
                "stop_round_counts": dict(sorted(Counter(stops).items())),
            })
    return {
        "observed_delta_count": len(observed), "observed_delta_min": min(observed), "observed_delta_max": max(observed),
        "observed_delta_quantiles": {str(q): float(np.quantile(observed, q)) for q in (0.5, 0.75, 0.9, 0.95, 0.99)},
        "representative_threshold_count": len(representatives), "equivalence_classes": classes,
        "note": "All four non-final observed rounds contribute boundaries. nextafter preserves the strict delta < epsilon side of each boundary.",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", required=True, choices=["train", "validation"])
    parser.add_argument("--train-status", type=Path, default=DEFAULT_TRAIN_STATUS)
    parser.add_argument("--validation-status", type=Path, default=DEFAULT_VALIDATION_STATUS)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--candidates", type=Path)
    args = parser.parse_args()
    status_path = args.train_status if args.split == "train" else args.validation_status
    cases = load_cases(args.split, status_path.resolve())
    parity = audit_decision_parity(cases)
    base.GRID, base.MAX_ROUNDS_GRID = FULL_GRID, ROUND_GRID
    rows, per_case = base.evaluate_grid(cases, FULL_GRID)
    if args.split == "validation":
        if not args.candidates:
            parser.error("Extended validation requires --candidates from extended training selection")
        candidates = base.load_json(args.candidates)["validation_candidates"]
        allowed = {(row["epsilon"], row["max_rounds"]) for row in candidates}
        rows = [row for row in rows if (row["epsilon"], row["max_rounds"]) in allowed]
        per_case = {
            key: value for key, value in per_case.items()
            if (float(key.split(";")[0].split("=")[1]), int(key.split(";")[1].split("=")[1])) in allowed
        }
        selection = {"candidate_source": str(args.candidates.resolve()), "no_validation_grid_expansion": True}
    else:
        selection = base.select_on_training(rows)
    output = args.output_root / args.split
    base.write_json(output / "grid_results.json", {
        "split": args.split, "model": "qwen3.8-flash", "case_count": len(cases),
        "trajectory_rounds": TRACE_ROUNDS, "search_grid": FULL_GRID, "max_rounds_grid": ROUND_GRID,
        "default": {"epsilon": base.DEFAULT[0], "max_rounds": base.DEFAULT[1]},
        "bootstrap": {"samples": base.BOOTSTRAP_SAMPLES, "seed": base.BOOTSTRAP_SEED, "unit": "episode", "method": "paired percentile"},
        "saved_decision_parity": parity, "selection": selection, "rows": rows,
    })
    base.write_json(output / "per_case_replay.json", per_case)
    base.write_csv(output / "grid_results.csv", rows)
    (output / "grid_results.md").write_text(base.markdown_table(rows) + "\n", encoding="utf-8")
    if args.split == "train":
        base.write_json(output / "selection.json", selection)
        base.write_json(output / "delta_boundary_sensitivity.json", boundary_sensitivity(cases))
    base.write_json(output / "trajectory_inventory.json", {
        "split": args.split, "case_count": len(cases), "trajectory_rounds": TRACE_ROUNDS,
        "cases": [{key: value for key, value in case.items() if key not in {"rounds", "correct", "root_f1"}} for case in cases],
    })
    print(json.dumps({"split": args.split, "cases": len(cases), "configurations": len(rows), "selection": selection, "output": str(output)}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
