#!/usr/bin/env python3
"""Paper-style discrete optimization of the observed stopping-configuration grid.

Uses only the existing train/validation replay artifacts.  It performs exhaustive
multi-objective Pareto analysis, identifies exact configuration equivalence
classes, and repeats the one-SE/minimum-cost selection under episode and
case-cluster bootstrap resampling.  No test artifact is read.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "aiopslab" / "data" / "results" / "paper_experiments" / "hyperparameter_tuning"
GRID = [0.0, 0.025, 0.05, 0.075, 0.10, 0.125, 0.15, 0.175, 0.20, 0.25, 0.30]
BOOTSTRAP_SAMPLES = 20_000
SEED = 20_261_122


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def config_key(epsilon: float, max_rounds: int) -> str:
    return f"epsilon={epsilon:.3f};max_rounds={max_rounds}"


def split_groups(split: str) -> dict[str, str]:
    manifest = load(ROOT / "scenario_augmentation" / "splits" / split / "manifest.json")
    return {
        row["episode_id"]: row.get("native_problem_id") or row["primary_problem_id"]
        for row in manifest["episodes"]
    }


def arrays_for(split: str) -> tuple[list[dict], dict, np.ndarray, np.ndarray, np.ndarray, list[str]]:
    document = load(RESULTS / split / "grid_results.json")
    replay = load(RESULTS / split / "per_case_replay.json")
    groups = split_groups(split)
    rows = document["rows"]
    singles = [row["episode_id"] for row in replay[config_key(rows[0]["epsilon"], rows[0]["max_rounds"])] if row["fault_count"] == 1]
    correct, rounds, tools = [], [], []
    for row in rows:
        observations = {item["episode_id"]: item for item in replay[config_key(row["epsilon"], row["max_rounds"])]}
        correct.append([int(observations[episode]["correct"]) for episode in singles])
        rounds.append([observations[episode]["stop_round"] for episode in singles])
        tools.append([observations[episode]["tool_calls"] for episode in singles])
    return rows, replay, np.array(correct), np.array(rounds, dtype=float), np.array(tools, dtype=float), [groups[episode] for episode in singles]


def pareto_mask(rows: list[dict]) -> list[bool]:
    """Maximize exact accuracy; minimize rounds and tool calls."""
    mask = []
    for index, row in enumerate(rows):
        dominated = False
        for other_index, other in enumerate(rows):
            if index == other_index:
                continue
            no_worse = (
                other["single_exact_accuracy"] >= row["single_exact_accuracy"] - 1e-12
                and other["single_mean_rounds"] <= row["single_mean_rounds"] + 1e-12
                and other["single_mean_tool_calls"] <= row["single_mean_tool_calls"] + 1e-12
            )
            strictly_better = (
                other["single_exact_accuracy"] > row["single_exact_accuracy"] + 1e-12
                or other["single_mean_rounds"] < row["single_mean_rounds"] - 1e-12
                or other["single_mean_tool_calls"] < row["single_mean_tool_calls"] - 1e-12
            )
            if no_worse and strictly_better:
                dominated = True
                break
        mask.append(not dominated)
    return mask


def equivalence_classes(replay: dict, rows: list[dict]) -> tuple[list[dict], dict[str, int]]:
    groups = {}
    for row in rows:
        key = config_key(row["epsilon"], row["max_rounds"])
        signature = tuple(
            (item["episode_id"], item["stop_round"], item["correct"], item["tool_calls"])
            for item in replay[key]
        )
        groups.setdefault(signature, []).append(row)
    output, labels = [], {}
    for class_id, members in enumerate(sorted(groups.values(), key=lambda items: (items[0]["max_rounds"], items[0]["epsilon"])), start=1):
        for row in members:
            labels[config_key(row["epsilon"], row["max_rounds"])] = class_id
        output.append({
            "class_id": class_id,
            "members": [{"epsilon": row["epsilon"], "max_rounds": row["max_rounds"]} for row in members],
            "single_exact_accuracy": members[0]["single_exact_accuracy"],
            "single_mean_rounds": members[0]["single_mean_rounds"],
            "single_mean_tool_calls": members[0]["single_mean_tool_calls"],
        })
    return output, labels


def selection_for_indices(
    indices: np.ndarray, rows: list[dict], correct: np.ndarray, rounds: np.ndarray,
) -> int:
    """One-SE band -> minimum rounds -> max accuracy -> max R -> median tied epsilon."""
    accuracy = correct[:, indices].mean(axis=1)
    mean_rounds = rounds[:, indices].mean(axis=1)
    best = float(accuracy.max())
    standard_error = math.sqrt(best * (1 - best) / len(indices))
    eligible = np.flatnonzero(accuracy >= best - standard_error - 1e-12)
    cheapest = mean_rounds[eligible].min()
    eligible = eligible[np.abs(mean_rounds[eligible] - cheapest) < 1e-12]
    eligible = eligible[np.abs(accuracy[eligible] - accuracy[eligible].max()) < 1e-12]
    max_rounds = max(rows[index]["max_rounds"] for index in eligible)
    tied = [index for index in eligible if rows[index]["max_rounds"] == max_rounds]
    target = float(np.median([rows[index]["epsilon"] for index in tied]))
    return min(tied, key=lambda index: (abs(rows[index]["epsilon"] - target), rows[index]["epsilon"]))


def bootstrap_stability(
    rows: list[dict], correct: np.ndarray, rounds: np.ndarray, groups: list[str],
) -> dict:
    rng = np.random.default_rng(SEED)
    n = correct.shape[1]
    episode_counts, episode_round_counts = Counter(), Counter()
    for _ in range(BOOTSTRAP_SAMPLES):
        indices = rng.integers(0, n, size=n)
        selected = selection_for_indices(indices, rows, correct, rounds)
        key = config_key(rows[selected]["epsilon"], rows[selected]["max_rounds"])
        episode_counts[key] += 1
        episode_round_counts[rows[selected]["max_rounds"]] += 1
    unique_groups = sorted(set(groups))
    group_indices = {group: np.flatnonzero(np.array(groups) == group) for group in unique_groups}
    cluster_counts, cluster_round_counts = Counter(), Counter()
    cluster_sizes = []
    for _ in range(BOOTSTRAP_SAMPLES):
        sampled = rng.choice(unique_groups, size=len(unique_groups), replace=True)
        indices = np.concatenate([group_indices[group] for group in sampled])
        cluster_sizes.append(len(indices))
        selected = selection_for_indices(indices, rows, correct, rounds)
        key = config_key(rows[selected]["epsilon"], rows[selected]["max_rounds"])
        cluster_counts[key] += 1
        cluster_round_counts[rows[selected]["max_rounds"]] += 1
    def distribution(counts):
        return {key: {"count": value, "probability": value / BOOTSTRAP_SAMPLES} for key, value in counts.most_common()}
    return {
        "samples_per_method": BOOTSTRAP_SAMPLES, "seed": SEED,
        "selection_rule": "Repeat one-SE band, minimum mean rounds, maximum accuracy, larger round cap, median tied epsilon on every resample.",
        "episode_bootstrap": {
            "unit": "single-fault episode", "n": n,
            "round_cap_probability": distribution(episode_round_counts),
            "configuration_probability": distribution(episode_counts),
        },
        "case_cluster_bootstrap": {
            "unit": "native problem ID; all augmented episodes of a sampled problem enter together",
            "n_clusters": len(unique_groups), "mean_resample_episode_count": float(np.mean(cluster_sizes)),
            "round_cap_probability": distribution(cluster_round_counts),
            "configuration_probability": distribution(cluster_counts),
        },
    }


def plot_frontiers(
    train_rows, train_mask, validation_rows, validation_mask, path: Path,
    selected_epsilon: float, selected_max_rounds: int,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), dpi=180)
    for axis, rows, mask, title in (
        (axes[0], train_rows, train_mask, "Training grid (81 single-fault episodes)"),
        (axes[1], validation_rows, validation_mask, "Validation grid (27 single-fault episodes)"),
    ):
        for row, is_pareto in zip(rows, mask):
            color = {1: "#7a7a7a", 2: "#167d6d", 3: "#386cb0", 4: "#8c62aa", 5: "#c44e52"}[row["max_rounds"]]
            axis.scatter(
                row["single_mean_rounds"], row["single_exact_accuracy"] * 100,
                s=24 + row["single_mean_tool_calls"], color=color,
                alpha=0.85 if is_pareto else 0.22,
                edgecolor="black" if is_pareto else "none", linewidth=0.5, zorder=3,
            )
        front = sorted((row for row, keep in zip(rows, mask) if keep), key=lambda row: row["single_mean_rounds"])
        axis.plot([row["single_mean_rounds"] for row in front], [row["single_exact_accuracy"] * 100 for row in front], color="#c44e52", linewidth=1.2, alpha=0.8, label="Pareto frontier")
        selected = next(row for row in rows if row["epsilon"] == selected_epsilon and row["max_rounds"] == selected_max_rounds)
        axis.scatter(selected["single_mean_rounds"], selected["single_exact_accuracy"] * 100, marker="*", s=210, color="#e3a008", edgecolor="black", linewidth=0.7, label="Selected representative", zorder=5)
        default = next(row for row in rows if row["epsilon"] == 0.175 and row["max_rounds"] == 3)
        axis.scatter(default["single_mean_rounds"], default["single_exact_accuracy"] * 100, marker="x", s=80, color="#c44e52", linewidth=2, label="Original default", zorder=5)
        axis.set_title(title, fontsize=10)
        axis.set_xlabel("Mean diagnostic rounds (lower is better)")
        axis.set_ylabel("Exact diagnosis accuracy (%)")
        axis.grid(alpha=0.2)
        axis.set_ylim(bottom=0)
    axes[0].legend(fontsize=8, loc="lower right")
    fig.suptitle("Exhaustive stopping-configuration search and Pareto frontiers", fontsize=12)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    global BOOTSTRAP_SAMPLES, RESULTS
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bootstrap-samples", type=int, default=BOOTSTRAP_SAMPLES)
    parser.add_argument("--results", type=Path, default=RESULTS)
    parser.add_argument("--selected-epsilon", type=float)
    parser.add_argument("--selected-max-rounds", type=int)
    args = parser.parse_args()
    RESULTS = args.results.resolve()
    BOOTSTRAP_SAMPLES = args.bootstrap_samples
    if BOOTSTRAP_SAMPLES < 1:
        parser.error("--bootstrap-samples must be positive")
    selection_path = RESULTS / "final_selection.json"
    selected = load(selection_path)["selected"] if selection_path.exists() else {"epsilon": 0.125, "max_rounds": 2}
    selected_epsilon = args.selected_epsilon if args.selected_epsilon is not None else selected["epsilon"]
    selected_max_rounds = args.selected_max_rounds if args.selected_max_rounds is not None else selected["max_rounds"]
    train_rows, train_replay, train_correct, train_rounds, train_tools, train_groups = arrays_for("train")
    validation_rows, validation_replay, _, _, _, _ = arrays_for("validation")
    train_mask = pareto_mask(train_rows)
    validation_mask = pareto_mask(validation_rows)
    train_classes, train_class_labels = equivalence_classes(train_replay, train_rows)
    validation_classes, validation_class_labels = equivalence_classes(validation_replay, validation_rows)
    selected_key = config_key(selected_epsilon, selected_max_rounds)
    selected_class = next(item for item in train_classes if any(config_key(row["epsilon"], row["max_rounds"]) == selected_key for row in item["members"]))
    stability = bootstrap_stability(train_rows, train_correct, train_rounds, train_groups)
    output = {
        "method": "exhaustive_grid_search_with_constrained_multiobjective_selection",
        "formal_objective": {
            "maximize": "single-fault exact diagnosis accuracy",
            "minimize": ["mean diagnostic rounds", "mean prefix tool calls"],
            "constraint": "training accuracy >= best grid accuracy - one binomial standard error",
            "representative": "median epsilon inside the selected exact equivalence plateau",
            "test_used": False,
        },
        "train_pareto_front": [{**row, "epsilon": row["epsilon"], "max_rounds": row["max_rounds"]} for row, keep in zip(train_rows, train_mask) if keep],
        "validation_pareto_front": [{**row, "epsilon": row["epsilon"], "max_rounds": row["max_rounds"]} for row, keep in zip(validation_rows, validation_mask) if keep],
        "train_pareto_size": sum(train_mask), "validation_pareto_size": sum(validation_mask),
        "original_default_train_pareto_optimal": train_mask[next(index for index, row in enumerate(train_rows) if row["epsilon"] == 0.175 and row["max_rounds"] == 3)],
        "selected_equivalence_class": selected_class,
        "train_equivalence_class_count": len(train_classes), "validation_equivalence_class_count": len(validation_classes),
        "selection_stability": stability,
        "interpretation": "The two-round cap is an equivalence class, not a uniquely identified epsilon. Pareto optimality and bootstrap selection frequency are distinct from proof of future exact-accuracy equivalence.",
    }
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "optimization_analysis.json").write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    flat = []
    validation_by_key = {config_key(row["epsilon"], row["max_rounds"]): row for row in validation_rows}
    for index, row in enumerate(train_rows):
        key = config_key(row["epsilon"], row["max_rounds"])
        validation = validation_by_key.get(key)
        flat.append({
            "epsilon": row["epsilon"], "max_rounds": row["max_rounds"],
            "train_accuracy": row["single_exact_accuracy"], "train_rounds": row["single_mean_rounds"], "train_tools": row["single_mean_tool_calls"],
            "train_pareto": train_mask[index], "train_equivalence_class": train_class_labels[key],
            "validation_accuracy": validation["single_exact_accuracy"] if validation else None,
            "validation_rounds": validation["single_mean_rounds"] if validation else None,
            "validation_tools": validation["single_mean_tool_calls"] if validation else None,
            "validation_pareto": validation_mask[validation_rows.index(validation)] if validation else None,
            "validation_equivalence_class": validation_class_labels.get(key),
        })
    with (RESULTS / "optimization_grid.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(flat[0]))
        writer.writeheader()
        writer.writerows(flat)
    plot_frontiers(
        train_rows, train_mask, validation_rows, validation_mask,
        RESULTS / "stop_configuration_pareto.png", selected_epsilon, selected_max_rounds,
    )
    print(json.dumps({
        "train_pareto_size": output["train_pareto_size"], "validation_pareto_size": output["validation_pareto_size"],
        "original_default_train_pareto_optimal": output["original_default_train_pareto_optimal"],
        "selected_equivalence_class_size": len(selected_class["members"]),
        "episode_round_cap_probability": stability["episode_bootstrap"]["round_cap_probability"],
        "cluster_round_cap_probability": stability["case_cluster_bootstrap"]["round_cap_probability"],
        "output": str(RESULTS / "optimization_analysis.json"),
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
