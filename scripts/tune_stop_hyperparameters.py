#!/usr/bin/env python3
"""Replay delta stopping on observed train/validation trajectories.

This script never loads the test split.  Train trajectories come from the frozen
85-case memory-build manifest; validation trajectories come from the dedicated
sequential validation runner's status file.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from paper_experiments.multi_root import evaluate_root_causes

SNAPSHOT = ROOT / "memory_snapshots" / "qwen3.8-flash_train85_v1"
DEFAULT_VALIDATION_STATUS = (
    ROOT / "aiopslab" / "data" / "results" / "paper_experiments"
    / "validation_memory_replay" / "qwen3.8-flash" / "status.json"
)
DEFAULT_OUTPUT = (
    ROOT / "aiopslab" / "data" / "results" / "paper_experiments"
    / "hyperparameter_tuning"
)
GRID = [0.0, 0.025, 0.05, 0.075, 0.10, 0.125, 0.15, 0.175, 0.20, 0.25, 0.30]
MAX_ROUNDS_GRID = [1, 2, 3]
DEFAULT = (0.175, 3)
BOOTSTRAP_SAMPLES = 20_000
BOOTSTRAP_SEED = 20_261_122


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def normalized(value) -> str:
    return str(value or "").strip().casefold()


def answer_key(answer: dict) -> tuple:
    component = answer["component"]
    return (
        normalized(component.get("namespace")), normalized(component["kind"]),
        normalized(component["name"]), normalized(answer["system_level"]),
        normalized(answer["fault_type"]),
    )


def single_correct(answer: dict, truth: dict) -> bool:
    component = answer.get("component") or {}
    expected = truth.get("component") or {}
    labels_correct = (
        normalized(answer.get("system_level")) == normalized(truth.get("system_level"))
        and normalized(answer.get("fault_type")) == normalized(truth.get("fault_type"))
    )
    if not expected:
        return bool(labels_correct)
    return bool(
        component
        and normalized(component.get("namespace")) == normalized(expected.get("namespace"))
        and normalized(component.get("kind")) == normalized(expected.get("kind"))
        and normalized(component.get("name")) == normalized(expected.get("name"))
        and labels_correct
    )


def load_cases(split: str, validation_status: Path) -> list[dict]:
    if split == "train":
        manifest_path = SNAPSHOT / "manifest.json"
        entries = load_json(manifest_path)["episodes"]
        expected = {1: 81, 2: 4}
    elif split == "validation":
        manifest_path = validation_status
        status = load_json(manifest_path)
        entries = [row for row in status["episodes"].values() if row.get("status") == "completed"]
        entries.sort(key=lambda row: row["episode_id"])
        expected = {1: 27, 2: 1}
    else:
        raise ValueError("Only train and validation are permitted")
    counts = Counter(row["fault_count"] for row in entries)
    if counts != Counter(expected):
        raise ValueError(f"Incomplete {split} trajectories: {dict(counts)}, expected {expected}")
    cases = []
    for entry in entries:
        result_path = Path(entry["result_path"])
        trace_path = Path(entry["trace_path"])
        answers_path = Path(entry["round_answers_path"])
        for label, path in (("result", result_path), ("trace", trace_path), ("answers", answers_path)):
            if not path.is_file():
                raise ValueError(f"Missing {label}: {path}")
            recorded_hash = entry.get({"result": "result_sha256", "trace": "trace_sha256", "answers": "round_answers_sha256"}[label])
            if recorded_hash and recorded_hash != sha256(path):
                raise ValueError(f"Trajectory hash changed: {path}")
        result, trace, answers = (load_json(path) for path in (result_path, trace_path, answers_path))
        episode_id = entry["episode_id"]
        if result.get("error") is not None or result.get("episode_id") != episode_id:
            raise ValueError(f"Invalid result identity/status: {episode_id}")
        if answers.get("model") != "qwen3.8-flash" or trace.get("model") != "qwen3.8-flash":
            raise ValueError(f"Unexpected model: {episode_id}")
        if not answers.get("complete") or not answers.get("force_rounds") or not trace.get("force_rounds"):
            raise ValueError(f"Not a complete forced-round trajectory: {episode_id}")
        rounds = answers.get("rounds") or []
        trace_rounds = trace.get("rounds") or []
        if [row.get("round") for row in rounds] != [1, 2, 3] or len(trace_rounds) != 3:
            raise ValueError(f"Expected three rounds: {episode_id}")
        if result["config"]["max_steps"] != 6 or result["config"]["max_team_size"] != 3:
            raise ValueError(f"Fixed controls changed: {episode_id}")
        if result["config"]["stop_rule"] != "delta" or result["config"]["tau"] != 0.8:
            raise ValueError(f"Stop controls changed: {episode_id}")
        per_round = []
        for answer_row, trace_row in zip(rounds, trace_rounds):
            if answer_row["round"] != trace_row["round"]:
                raise ValueError(f"Round mismatch: {episode_id}")
            decision = answer_row.get("decision") or {}
            if answer_row["round"] < 3 and type(decision.get("delta_hat")) not in (int, float):
                raise ValueError(f"Missing delta_hat: {episode_id} round {answer_row['round']}")
            per_round.append({
                "round": answer_row["round"], "answer": answer_row["answer"],
                "root_causes": answer_row["root_cause_answers"], "decision": decision,
                "tool_calls": trace_row["tool_calls"],
            })
        fault_count = entry["fault_count"]
        truth = result["ground_truth"]
        correctness, root_f1 = [], []
        for row in per_round:
            if fault_count == 1:
                correctness.append(single_correct(row["answer"], truth))
                root_f1.append(None)
            else:
                metrics = evaluate_root_causes(row["root_causes"], truth["root_causes"])
                correctness.append(metrics["root_cause_exact_set"])
                root_f1.append(metrics["root_cause_f1"])
        cases.append({
            "episode_id": episode_id, "fault_count": fault_count,
            "observability": result.get("observability_condition"),
            "original_epsilon": result["config"]["epsilon"],
            "rounds": per_round, "correct": correctness, "root_f1": root_f1,
            "result_path": str(result_path), "trace_path": str(trace_path),
            "round_answers_path": str(answers_path),
        })
    return cases


def audit_decision_parity(cases: list[dict]) -> dict:
    """Reproduce saved same_top1/low_gain_streak values under each run's epsilon."""
    checks = 0
    for case in cases:
        previous_key, streak = None, 0
        for row in case["rounds"][:2]:
            key = answer_key(row["answer"])
            same_top = previous_key is not None and key == previous_key
            low_gain = float(row["decision"]["delta_hat"]) < case["original_epsilon"]
            streak = (streak + 1 if same_top else 1) if low_gain else 0
            decision = row["decision"]
            if decision.get("same_top1") != same_top or decision.get("low_gain_streak") != streak:
                raise ValueError(f"Saved decision parity failed: {case['episode_id']} round {row['round']}")
            previous_key = key
            checks += 1
    return {"checks": checks, "mismatches": 0, "rule": "candidate identity, strict delta < epsilon, same-top streak recomputed from round 1"}


def replay(case: dict, epsilon: float, max_rounds: int) -> dict:
    previous_key, streak = None, 0
    for index, row in enumerate(case["rounds"][:max_rounds]):
        round_num = row["round"]
        if round_num == max_rounds:
            return {
                "stop_round": round_num, "stop_reason": "round_budget",
                "early_stop": False, "correct": case["correct"][index],
                "root_f1": case["root_f1"][index],
                "tool_calls": sum(item["tool_calls"] for item in case["rounds"][:round_num]),
            }
        key = answer_key(row["answer"])
        same_top = previous_key is not None and key == previous_key
        delta = float(row["decision"]["delta_hat"])
        low_gain = delta < epsilon
        streak = (streak + 1 if same_top else 1) if low_gain else 0
        if streak >= 2:
            return {
                "stop_round": round_num, "stop_reason": "two_low_gain_same_top1",
                "early_stop": True, "correct": case["correct"][index],
                "root_f1": case["root_f1"][index],
                "tool_calls": sum(item["tool_calls"] for item in case["rounds"][:round_num]),
            }
        previous_key = key
    raise AssertionError("Unreachable replay state")


def exact_binomial_two_sided(successes: int, trials: int) -> float:
    if trials == 0:
        return 1.0
    observed = math.comb(trials, successes)
    total = sum(
        math.comb(trials, value) for value in range(trials + 1)
        if math.comb(trials, value) <= observed
    )
    return min(1.0, total / (2 ** trials))


def mean(values) -> float:
    return float(np.mean(values)) if len(values) else None


def paired_statistics(cases: list[dict], outcomes: list[dict], defaults: list[dict]) -> dict:
    singles = [index for index, case in enumerate(cases) if case["fault_count"] == 1]
    current = np.array([outcomes[index]["correct"] for index in singles], dtype=float)
    baseline = np.array([defaults[index]["correct"] for index in singles], dtype=float)
    current_rounds = np.array([outcomes[index]["stop_round"] for index in singles], dtype=float)
    baseline_rounds = np.array([defaults[index]["stop_round"] for index in singles], dtype=float)
    candidate_only = int(np.sum((current == 1) & (baseline == 0)))
    default_only = int(np.sum((current == 0) & (baseline == 1)))
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    indices = rng.integers(0, len(singles), size=(BOOTSTRAP_SAMPLES, len(singles)))
    accuracy_delta = current[indices].mean(axis=1) - baseline[indices].mean(axis=1)
    rounds_delta = current_rounds[indices].mean(axis=1) - baseline_rounds[indices].mean(axis=1)
    return {
        "single_accuracy_delta_vs_default": float(current.mean() - baseline.mean()),
        "single_accuracy_delta_ci95": [float(value) for value in np.percentile(accuracy_delta, [2.5, 97.5])],
        "single_rounds_delta_vs_default": float(current_rounds.mean() - baseline_rounds.mean()),
        "single_rounds_delta_ci95": [float(value) for value in np.percentile(rounds_delta, [2.5, 97.5])],
        "mcnemar_candidate_only_correct": candidate_only,
        "mcnemar_default_only_correct": default_only,
        "mcnemar_exact_p": exact_binomial_two_sided(min(candidate_only, default_only), candidate_only + default_only),
    }


def summarize(cases: list[dict], outcomes: list[dict], defaults: list[dict]) -> dict:
    single = [index for index, case in enumerate(cases) if case["fault_count"] == 1]
    double = [index for index, case in enumerate(cases) if case["fault_count"] == 2]
    def exact(indices):
        return mean([int(outcomes[index]["correct"]) for index in indices])
    result = {
        "n": len(cases), "n_single": len(single), "n_double": len(double),
        "overall_exact_accuracy": exact(range(len(cases))),
        "single_exact_accuracy": exact(single), "double_exact_set_accuracy": exact(double),
        "double_root_f1": mean([outcomes[index]["root_f1"] for index in double]),
        "mean_rounds": mean([row["stop_round"] for row in outcomes]),
        "single_mean_rounds": mean([outcomes[index]["stop_round"] for index in single]),
        "mean_tool_calls": mean([row["tool_calls"] for row in outcomes]),
        "single_mean_tool_calls": mean([outcomes[index]["tool_calls"] for index in single]),
        "early_stops": sum(row["early_stop"] for row in outcomes),
        "budget_exhausted": sum(not row["early_stop"] for row in outcomes),
        "single_stop_round_counts": dict(sorted(Counter(outcomes[index]["stop_round"] for index in single).items())),
        "strata": {},
    }
    for stratum in sorted({case["observability"] for case in cases if case["observability"]}):
        indices = [index for index, case in enumerate(cases) if case["observability"] == stratum and case["fault_count"] == 1]
        result["strata"][stratum] = {
            "n_single": len(indices), "single_exact_accuracy": exact(indices),
            "single_mean_rounds": mean([outcomes[index]["stop_round"] for index in indices]),
        }
    result.update(paired_statistics(cases, outcomes, defaults))
    return result


def evaluate_grid(cases: list[dict], grid=GRID) -> tuple[list[dict], dict]:
    defaults = [replay(case, *DEFAULT) for case in cases]
    rows, per_case = [], {}
    for max_rounds in MAX_ROUNDS_GRID:
        for epsilon in grid:
            key = f"epsilon={epsilon:.3f};max_rounds={max_rounds}"
            outcomes = [replay(case, epsilon, max_rounds) for case in cases]
            row = {"epsilon": epsilon, "max_rounds": max_rounds}
            row.update(summarize(cases, outcomes, defaults))
            rows.append(row)
            per_case[key] = [
                {"episode_id": case["episode_id"], "fault_count": case["fault_count"],
                 "observability": case["observability"], **outcome}
                for case, outcome in zip(cases, outcomes)
            ]
    return rows, per_case


def select_on_training(rows: list[dict]) -> dict:
    singles_n = 81
    best_correct = max(round(row["single_exact_accuracy"] * singles_n) for row in rows)
    best_accuracy = best_correct / singles_n
    standard_error = math.sqrt(best_accuracy * (1 - best_accuracy) / singles_n)
    cutoff = best_accuracy - standard_error
    eligible = [row for row in rows if row["single_exact_accuracy"] + 1e-12 >= cutoff]
    cheapest = min(row["single_mean_rounds"] for row in eligible)
    eligible = [row for row in eligible if abs(row["single_mean_rounds"] - cheapest) < 1e-12]
    eligible_best_correct = max(round(row["single_exact_accuracy"] * singles_n) for row in eligible)
    tied = [row for row in eligible if round(row["single_exact_accuracy"] * singles_n) == eligible_best_correct]
    plateau_targets = {}
    for row in tied:
        plateau = [item["epsilon"] for item in rows
                   if item["max_rounds"] == row["max_rounds"]
                   and abs(item["single_mean_rounds"] - row["single_mean_rounds"]) < 1e-12
                   and round(item["single_exact_accuracy"] * singles_n) == eligible_best_correct]
        plateau_targets[(row["epsilon"], row["max_rounds"])] = float(np.median(plateau))
    robust = min(tied, key=lambda row: (
        abs(row["epsilon"] - plateau_targets[(row["epsilon"], row["max_rounds"])]),
        -row["max_rounds"], row["epsilon"],
    ))
    pure_tied = [row for row in rows if round(row["single_exact_accuracy"] * singles_n) == best_correct]
    pure = min(pure_tied, key=lambda row: (row["single_mean_rounds"], -row["max_rounds"], abs(row["epsilon"] - DEFAULT[0])))
    default = next(row for row in rows if (row["epsilon"], row["max_rounds"]) == DEFAULT)
    candidate_keys = {(row["epsilon"], row["max_rounds"]) for row in tied + pure_tied + [default, robust, pure]}
    return {
        "best_single_correct": best_correct, "best_single_accuracy": best_accuracy,
        "one_standard_error": standard_error, "one_se_accuracy_cutoff": cutoff,
        "robust_candidate": {key: robust[key] for key in ("epsilon", "max_rounds", "single_exact_accuracy", "single_mean_rounds")},
        "pure_accuracy_candidate": {key: pure[key] for key in ("epsilon", "max_rounds", "single_exact_accuracy", "single_mean_rounds")},
        "default": {key: default[key] for key in ("epsilon", "max_rounds", "single_exact_accuracy", "single_mean_rounds")},
        "robust_plateau_epsilon_median": plateau_targets[(robust["epsilon"], robust["max_rounds"])],
        "validation_candidates": [{"epsilon": epsilon, "max_rounds": max_rounds} for epsilon, max_rounds in sorted(candidate_keys)],
    }


def boundary_sensitivity(cases: list[dict]) -> dict:
    observed = sorted({float(row["decision"]["delta_hat"]) for case in cases for row in case["rounds"][:2]})
    representatives = sorted(set([0.0, *GRID, *[float(np.nextafter(value, math.inf)) for value in observed if value > 0]]))
    signatures = {}
    for max_rounds in MAX_ROUNDS_GRID:
        for epsilon in representatives:
            signature = tuple(replay(case, epsilon, max_rounds)["stop_round"] for case in cases)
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
        "representative_threshold_count": len(representatives), "equivalence_classes": classes,
        "note": "nextafter(delta,+inf) places epsilon immediately above an observed strict-inequality boundary; classes summarize stop-round signatures, not new search winners.",
    }


def write_csv(path: Path, rows: list[dict]) -> None:
    flat = []
    for row in rows:
        item = {key: value for key, value in row.items() if key not in {"strata", "single_accuracy_delta_ci95", "single_rounds_delta_ci95", "single_stop_round_counts"}}
        item["single_accuracy_delta_ci95_low"], item["single_accuracy_delta_ci95_high"] = row["single_accuracy_delta_ci95"]
        item["single_rounds_delta_ci95_low"], item["single_rounds_delta_ci95_high"] = row["single_rounds_delta_ci95"]
        for name, values in row["strata"].items():
            for key, value in values.items():
                item[f"{name}_{key}"] = value
        flat.append(item)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(flat[0]))
        writer.writeheader()
        writer.writerows(flat)


def markdown_table(rows: list[dict]) -> str:
    lines = [
        "| ε | 最大轮数 | 单故障正确数/总数 | 单故障准确率 | 单故障均轮数 | 单故障均工具调用 | 双故障 exact/F1 | 提前停止 | Δ准确率 95% CI | McNemar p |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        ci = row["single_accuracy_delta_ci95"]
        double_metrics = (
            f"{row['double_exact_set_accuracy']:.3f}/{row['double_root_f1']:.3f}"
            if row["n_double"] else "NA/NA"
        )
        lines.append(
            f"| {row['epsilon']:.3f} | {row['max_rounds']} | "
            f"{round(row['single_exact_accuracy'] * row['n_single'])}/{row['n_single']} | "
            f"{row['single_exact_accuracy']:.3f} | {row['single_mean_rounds']:.3f} | "
            f"{row['single_mean_tool_calls']:.2f} | {double_metrics} | "
            f"{row['early_stops']} | [{ci[0]:+.3f}, {ci[1]:+.3f}] | {row['mcnemar_exact_p']:.4f} |"
        )
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", required=True, choices=["train", "validation"])
    parser.add_argument("--validation-status", type=Path, default=DEFAULT_VALIDATION_STATUS)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--candidates", type=Path, help="Training selection JSON; restrict validation to preregistered candidates")
    args = parser.parse_args()
    cases = load_cases(args.split, args.validation_status.resolve())
    decision_parity = audit_decision_parity(cases)
    grid = GRID
    if args.split == "validation":
        if not args.candidates:
            parser.error("Validation requires --candidates from the completed training selection")
        candidates = load_json(args.candidates)["validation_candidates"]
        keys = {(row["epsilon"], row["max_rounds"]) for row in candidates}
        grid = sorted({epsilon for epsilon, _ in keys})
    rows, per_case = evaluate_grid(cases, grid)
    if args.split == "validation":
        allowed = {(row["epsilon"], row["max_rounds"]) for row in load_json(args.candidates)["validation_candidates"]}
        rows = [row for row in rows if (row["epsilon"], row["max_rounds"]) in allowed]
        per_case = {key: value for key, value in per_case.items()
                    if tuple([float(key.split(";")[0].split("=")[1]), int(key.split(";")[1].split("=")[1])]) in allowed}
        selection = {"candidate_source": str(args.candidates.resolve()), "no_validation_grid_expansion": True}
    else:
        selection = select_on_training(rows)
    output = args.output_root / args.split
    write_json(output / "grid_results.json", {
        "split": args.split, "model": "qwen3.8-flash", "case_count": len(cases),
        "search_grid": GRID if args.split == "train" else grid,
        "max_rounds_grid": MAX_ROUNDS_GRID, "default": {"epsilon": DEFAULT[0], "max_rounds": DEFAULT[1]},
        "bootstrap": {"samples": BOOTSTRAP_SAMPLES, "seed": BOOTSTRAP_SEED, "unit": "episode", "method": "paired percentile"},
        "saved_decision_parity": decision_parity,
        "selection": selection, "rows": rows,
    })
    write_json(output / "per_case_replay.json", per_case)
    write_csv(output / "grid_results.csv", rows)
    (output / "grid_results.md").write_text(markdown_table(rows) + "\n", encoding="utf-8")
    if args.split == "train":
        write_json(output / "selection.json", selection)
        write_json(output / "delta_boundary_sensitivity.json", boundary_sensitivity(cases))
    write_json(output / "trajectory_inventory.json", {
        "split": args.split, "case_count": len(cases),
        "cases": [{key: value for key, value in case.items() if key not in {"rounds", "correct", "root_f1"}} for case in cases],
    })
    print(json.dumps({"split": args.split, "cases": len(cases), "configurations": len(rows), "selection": selection, "output": str(output)}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
