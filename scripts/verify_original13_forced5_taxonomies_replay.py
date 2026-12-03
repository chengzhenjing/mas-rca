#!/usr/bin/env python3
"""Independently verify native-13 forced-five-round replay artifacts."""

from __future__ import annotations

import argparse
from collections import Counter
import csv
import hashlib
import json
import math
from pathlib import Path


CLASSIFICATIONS = ("system_layer", "fault_type", "observability")
PROBLEMS = (
    "assign_to_non_existent_node_social_net-analysis-1",
    "auth_miss_mongodb-analysis-1",
    "k8s_target_port-misconfig-analysis-1",
    "k8s_target_port-misconfig-analysis-2",
    "k8s_target_port-misconfig-analysis-3",
    "misconfig_app_hotel_res-analysis-1",
    "redeploy_without_PV-analysis-1",
    "revoke_auth_mongodb-analysis-1",
    "revoke_auth_mongodb-analysis-2",
    "scale_pod_zero_social_net-analysis-1",
    "user_unregistered_mongodb-analysis-1",
    "user_unregistered_mongodb-analysis-2",
    "wrong_bin_usage-analysis-1",
)
ROUNDS = (1, 2, 3, 4, 5)
EPSILONS = (0.0, 0.025, 0.05, 0.075, 0.10, 0.125, 0.15, 0.175, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50)


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def close(left: float, right: float) -> bool:
    return math.isclose(left, right, rel_tol=1e-10, abs_tol=1e-5)


def normalized(value) -> str:
    return str(value or "").strip().casefold()


def independently_correct(answer: dict, truth: dict) -> bool:
    labels_correct = all(
        normalized(answer.get(key)) == normalized(truth.get(key))
        for key in ("system_level", "fault_type")
    )
    expected_component = truth.get("component") or {}
    if not expected_component:
        return labels_correct
    actual_component = answer.get("component") or {}
    component_correct = bool(actual_component) and all(
        normalized(actual_component.get(key)) == normalized(expected_component.get(key))
        for key in ("namespace", "kind", "name")
    )
    return labels_correct and component_correct


def verify_case(case: dict, model: str, isolated_memory: bool = False) -> None:
    assert len(case["rounds"]) == 5
    assert [row["round"] for row in case["rounds"]] == list(ROUNDS)
    assert not any(row["history_ids"] for row in case["rounds"])
    paths = {name: Path(case["artifacts"][f"{name}_path"]) for name in ("result", "trace", "answers")}
    documents = {name: load(path) for name, path in paths.items()}
    for name, path in paths.items():
        assert path.is_file(), path
        assert file_hash(path) == case["artifacts"][f"{name}_sha256"], path
        assert documents[name].get("error") is None
        assert documents[name].get("model") == model
    result, trace, answers = documents["result"], documents["trace"], documents["answers"]
    expected_condition = "full" if isolated_memory else "no_memory"
    assert result["method"] == "ours" and result["condition"] == expected_condition
    assert result["rounds"] == trace["round_count"] == 5
    assert trace["force_rounds"] is True and answers["force_rounds"] is True
    assert answers["complete"] is True
    assert result["config"]["use_memory"] is isolated_memory
    assert result["config"]["force_rounds"] is True
    assert result["config"]["max_rounds"] == 5
    expected_record = f"{case['case_id']}:experience-1" if isolated_memory else None
    assert result.get("memory_record") == expected_record
    assert len(trace["rounds"]) == len(answers["rounds"]) == 5
    assert not any(row.get("history_ids") for row in trace["rounds"])
    assert not any(row.get("history_ids") for row in answers["rounds"])
    for case_round, answer_round in zip(case["rounds"], answers["rounds"]):
        assert case_round["answer"] == answer_round["answer"]
        expected_correct = independently_correct(answer_round["answer"], result["ground_truth"])
        assert case_round["joint_correct"] == expected_correct

    calls = trace["llm_calls"]
    expected = {
        "llm_calls": len(calls),
        "failed_llm_calls": sum(call.get("error") is not None for call in calls),
        "in_tokens": sum((call.get("usage") or {}).get("prompt_tokens") or 0 for call in calls),
        "out_tokens": sum((call.get("usage") or {}).get("completion_tokens") or 0 for call in calls),
        "reasoning_tokens": sum(((call.get("usage") or {}).get("completion_tokens_details") or {}).get("reasoning_tokens") or 0 for call in calls),
        "llm_seconds": sum(call.get("seconds") or 0.0 for call in calls),
        "tool_calls": sum(row["tool_calls"] for row in trace["rounds"]),
    }
    actual = {key: 0 for key in expected}
    for cost in [case["setup_cost"], *(row["cost"] for row in case["rounds"])]:
        for key in actual:
            actual[key] += cost.get(key, 0)
    for key in expected:
        if key == "llm_seconds":
            assert close(actual[key], expected[key]), (case["case_id"], key, actual[key], expected[key])
        else:
            assert actual[key] == expected[key], (case["case_id"], key, actual[key], expected[key])
    assert all(row["cost"]["llm_calls"] > 0 for row in case["rounds"])


def best_key(row: dict):
    return (
        row["mean_total_tokens_including_setup"],
        row["mean_stop_round"],
        row["max_rounds"],
        row["epsilon"],
    )


def compact(row: dict) -> dict:
    return {
        "max_rounds": row["max_rounds"],
        "epsilon": row["epsilon"],
        "correct": row["correct"],
        "accuracy": row["accuracy"],
        "mean_stop_round": row["mean_stop_round"],
        "early_stops": row["early_stops"],
        "mean_total_tokens_including_setup": row["mean_total_tokens_including_setup"],
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("replay_root", type=Path)
    parser.add_argument("--model", default="qwen3.5-35b-a3b")
    parser.add_argument("--isolated-memory", action="store_true")
    args = parser.parse_args()
    root = args.replay_root.resolve()
    selection = load(root / "selection.json")
    assert selection["trajectory_count"] == 39
    assert selection["rounds_per_trajectory"] == 5
    assert selection["configurations_per_taxonomy"] == 75
    assert selection["round_grid"] == list(ROUNDS)
    assert selection["epsilon_grid"] == list(EPSILONS)
    assert selection["offline_only"] is True and selection["model_calls_during_replay"] == 0
    assert selection["model"] == args.model
    expected_memory_mode = "per_case_empty_isolated" if args.isolated_memory else "disabled"
    assert selection.get("memory_mode", "disabled") == expected_memory_mode

    with (root / "grid_results.csv").open(encoding="utf-8", newline="") as handle:
        combined_csv = list(csv.DictReader(handle))
    assert len(combined_csv) == 225
    assert Counter(row["classification"] for row in combined_csv) == Counter({name: 75 for name in CLASSIFICATIONS})
    csv_index = {(row["classification"], float(row["epsilon"]), int(row["max_rounds"])): row for row in combined_csv}
    assert len(csv_index) == 225

    report = {"verified_trajectories": 0, "verified_grid_rows": 0, "classifications": {}}
    for classification in CLASSIFICATIONS:
        directory = root / classification
        trajectories = load(directory / "trajectories.json")
        grid = load(directory / "grid_results.json")
        per_case = load(directory / "per_case_replay.json")
        cases = trajectories["cases"]
        assert len(cases) == 13
        assert tuple(case["case_id"] for case in cases) == PROBLEMS
        assert len({case["case_id"] for case in cases}) == 13
        assert trajectories["model"] == args.model
        assert trajectories["force_rounds"] is True
        assert trajectories["use_memory"] is args.isolated_memory
        assert trajectories.get("memory_mode", "disabled") == expected_memory_mode
        for case in cases:
            verify_case(case, args.model, args.isolated_memory)
        report["verified_trajectories"] += len(cases)

        rows = grid["rows"]
        assert len(rows) == 75 == grid["configuration_count"]
        assert {(row["max_rounds"], row["epsilon"]) for row in rows} == {(r, e) for r in ROUNDS for e in EPSILONS}
        assert grid["round_grid"] == list(ROUNDS) and grid["epsilon_grid"] == list(EPSILONS)
        assert grid["offline_only"] is True and grid["model_calls_during_replay"] == 0
        assert len(per_case["configurations"]) == 75
        per_case_index = {(row["max_rounds"], row["epsilon"]): row for row in per_case["configurations"]}
        assert len(per_case_index) == 75
        case_index = {case["case_id"]: case for case in cases}
        for row in rows:
            key = (row["max_rounds"], row["epsilon"])
            details = per_case_index[key]["cases"]
            assert len(details) == 13
            assert len({case["episode_id"] for case in details}) == 13
            for detail in details:
                source_case = case_index[detail["episode_id"]]
                expected_correct = source_case["rounds"][detail["stop_round"] - 1]["joint_correct"]
                assert detail["correct"] == expected_correct
            assert row["correct"] == sum(case["correct"] for case in details)
            assert row["case_count"] == 13 and close(row["accuracy"], row["correct"] / 13)
            assert close(row["mean_stop_round"], sum(case["stop_round"] for case in details) / 13)
            assert row["early_stops"] == sum(case["early_stop"] for case in details)
            assert Counter(str(case["stop_round"]) for case in details) == Counter(row["stop_round_counts"])
            csv_row = csv_index[(classification, row["epsilon"], row["max_rounds"])]
            assert int(csv_row["correct"]) == row["correct"]
            assert close(float(csv_row["mean_total_tokens_including_setup"]), row["mean_total_tokens_including_setup"])
        report["verified_grid_rows"] += len(rows)

        best_accuracy = max(row["accuracy"] for row in rows)
        best_rows = [row for row in rows if row["accuracy"] == best_accuracy]
        best = min(best_rows, key=best_key)
        assert best == grid["selected_best"] == selection["classifications"][classification]["best"]
        assert grid["best_accuracy_configurations"] == [
            {"epsilon": row["epsilon"], "max_rounds": row["max_rounds"], "correct": row["correct"]}
            for row in best_rows
        ]
        default = next(row for row in rows if row["max_rounds"] == 4 and row["epsilon"] == 0.075)
        full_five = next(row for row in rows if row["max_rounds"] == 5 and row["epsilon"] == 0.075)
        assert default == grid["default_result"] == selection["classifications"][classification]["default_result"]
        assert full_five == grid["full_five_round_result"] == selection["classifications"][classification]["full_five_round_result"]
        report["classifications"][classification] = {
            "best": compact(best),
            "default": compact(default),
            "best_accuracy_tie_count": len(best_rows),
            "best_accuracy_ties": [compact(row) for row in best_rows],
        }

    assert report["verified_trajectories"] == 39
    assert report["verified_grid_rows"] == 225
    report["status"] = "passed"
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
