#!/usr/bin/env python3
"""Replay the stopping grid on forced-five-round native-13 taxonomy traces."""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

from scripts.run_original_stop_replay import (
    DEFAULT,
    ROUND_GRID,
    TRACE_ROUNDS,
    is_number,
    markdown_table as base_markdown_table,
    replay,
    sha256,
    single_correct,
    split_llm_costs,
    summarize,
    write_csv,
    write_json,
)
from scripts.run_original13_zero_memory_classifications import CLASSIFICATIONS, PROBLEMS
from scripts.summarize_original13_zero_memory_classifications import select_records

EPSILON_GRID = [
    0.0, 0.025, 0.05, 0.075, 0.10, 0.125, 0.15, 0.175,
    0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50,
]


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def validate_documents(
    classification: str, problem_id: str, model: str,
    summary: dict, result: dict, trace: dict, answers: dict,
    isolated_memory: bool = False,
) -> None:
    if any(document.get("error") is not None for document in (result, trace, answers)):
        raise ValueError(f"Trajectory contains an error: {classification}/{problem_id}")
    if result.get("problem_id") != problem_id or answers.get("problem_id") != problem_id:
        raise ValueError(f"Problem identity mismatch: {classification}/{problem_id}")
    if result.get("repeat") != 1 or answers.get("repeat") != 1:
        raise ValueError(f"Repeat mismatch: {classification}/{problem_id}")
    if any(document.get("model") != model for document in (result, trace, answers)):
        raise ValueError(f"Model mismatch: {classification}/{problem_id}")
    expected_condition = "full" if isolated_memory else "no_memory"
    if result.get("method") != "ours" or result.get("condition") != expected_condition:
        raise ValueError(f"Method or ablation mismatch: {classification}/{problem_id}")
    if summary.get("classification") != classification or summary.get("memory_snapshot") is not None:
        raise ValueError(f"Classification or memory mismatch: {classification}/{problem_id}")
    config = result.get("config") or {}
    expected = {
        "max_rounds": TRACE_ROUNDS,
        "max_steps": 6,
        "max_team_size": 3,
        "force_rounds": True,
        "use_memory": isolated_memory,
        "dynamic_team": True,
        "stop_rule": "delta",
        "tau": 0.8,
        "epsilon": DEFAULT["epsilon"],
    }
    if any(config.get(key) != value for key, value in expected.items()):
        raise ValueError(f"Fixed configuration mismatch: {classification}/{problem_id}: {config}")
    expected_record = f"{problem_id}:experience-1" if isolated_memory else None
    if result.get("memory_record") != expected_record:
        raise ValueError(f"Memory record mismatch: {classification}/{problem_id}")
    if result.get("rounds") != TRACE_ROUNDS or trace.get("round_count") != TRACE_ROUNDS:
        raise ValueError(f"Not exactly five rounds: {classification}/{problem_id}")
    if not trace.get("force_rounds") or not answers.get("force_rounds") or not answers.get("complete"):
        raise ValueError(f"Incomplete forced-round trajectory: {classification}/{problem_id}")
    trace_rounds = trace.get("rounds") or []
    answer_rounds = answers.get("rounds") or []
    if len(trace_rounds) != TRACE_ROUNDS or [row.get("round") for row in answer_rounds] != list(range(1, 6)):
        raise ValueError(f"Incomplete or misnumbered rounds: {classification}/{problem_id}")
    for answer_row, trace_row in zip(answer_rounds, trace_rounds):
        round_num = answer_row["round"]
        if trace_row.get("round") != round_num:
            raise ValueError(f"Trace/answer round mismatch: {classification}/{problem_id} round {round_num}")
        answer = answer_row.get("answer") or {}
        if not answer or not is_number(answer.get("confidence")) or not 0 <= answer["confidence"] <= 1:
            raise ValueError(f"Missing valid confidence: {classification}/{problem_id} round {round_num}")
        if not all(answer.get(key) for key in ("system_level", "fault_type")):
            raise ValueError(f"Incomplete answer: {classification}/{problem_id} round {round_num}")
        decision = answer_row.get("decision") or {}
        if round_num < TRACE_ROUNDS and not is_number(decision.get("delta_hat")):
            raise ValueError(f"Missing numeric delta_hat: {classification}/{problem_id} round {round_num}")
        if round_num == TRACE_ROUNDS and not (decision.get("action") == "stop" and decision.get("forced")):
            raise ValueError(f"Final round is not budget exhaustion: {classification}/{problem_id}")
        if not is_number(trace_row.get("tool_calls")) or trace_row["tool_calls"] < 0:
            raise ValueError(f"Invalid tool cost: {classification}/{problem_id} round {round_num}")
        if answer_row.get("history_ids") or trace_row.get("history_ids"):
            raise ValueError(f"Zero-memory run retrieved history: {classification}/{problem_id} round {round_num}")


def build_case(
    classification: str, problem_id: str, model: str, source_root: Path, record: dict,
    isolated_memory: bool = False,
) -> dict:
    summary_path = source_root / record["summary"]
    summary = load_json(summary_path)
    paths = {
        "result": summary_path.parent / problem_id / "repeat1" / "result.json",
        "trace": summary_path.parent / problem_id / "repeat1" / "trace.json",
        "answers": summary_path.parent / problem_id / "repeat1" / "round_answers.json",
    }
    for label, path in paths.items():
        if not path.is_file():
            raise ValueError(f"Missing {label}: {path}")
    result, trace, answers = (load_json(paths[key]) for key in ("result", "trace", "answers"))
    validate_documents(
        classification, problem_id, model, summary, result, trace, answers, isolated_memory,
    )
    try:
        costs = split_llm_costs(trace.get("llm_calls") or [], round_count=TRACE_ROUNDS)
    except ValueError as exc:
        raise ValueError(
            f"LLM cost segmentation failed: {classification}/{problem_id}: {exc}"
        ) from exc
    rounds = []
    for answer_row, trace_row, llm_cost in zip(answers["rounds"], trace["rounds"], costs["rounds"]):
        answer = answer_row["answer"]
        decision = answer_row.get("decision") or {}
        rounds.append({
            "round": answer_row["round"],
            "team": answer_row.get("team") or [],
            "answer": answer,
            "confidence": answer["confidence"],
            "delta_hat": decision.get("delta_hat"),
            "expected_gain": decision.get("expected_gain"),
            "actual_gain": decision.get("actual_gain"),
            "decision": decision,
            "history_ids": answer_row.get("history_ids") or [],
            "joint_correct": single_correct(answer, result["ground_truth"]),
            "cost": {**llm_cost, "tool_calls": trace_row["tool_calls"]},
        })
    return {
        "episode_id": problem_id,
        "case_id": problem_id,
        "native_problem_id": problem_id,
        "classification": classification,
        "repeat": 1,
        "ground_truth": result["ground_truth"],
        "initial_team": (trace.get("team_selection") or {}).get("roles") or [],
        "setup_cost": costs["setup"],
        "rounds": rounds,
        "artifacts": {
            **{f"{key}_path": str(path.resolve()) for key, path in paths.items()},
            **{f"{key}_sha256": sha256(path) for key, path in paths.items()},
        },
    }


def replay_taxonomy(
    classification: str, cases: list[dict], model: str, output_root: Path,
    isolated_memory: bool = False,
) -> dict:
    trajectories = {
        "schema_version": 1,
        "source": "original AIOpsLab native 13, repeat 1",
        "model": model,
        "classification": classification,
        "case_count": len(PROBLEMS),
        "force_rounds": True,
        "use_memory": isolated_memory,
        "memory_mode": "per_case_empty_isolated" if isolated_memory else "disabled",
        "collection_config": {
            "method": "ours",
            "ablation": "full" if isolated_memory else "no_memory",
            "classification": classification,
            "max_team_size": 3,
            "max_rounds": TRACE_ROUNDS,
            "max_steps": 6,
            "force_rounds": True,
        },
        "cost_convention": "Per-round costs exclude setup; replay totals include initial team-selection LLM cost.",
        "cases": cases,
    }
    write_json(output_root / "trajectories.json", trajectories)
    rows = []
    per_case = []
    for max_rounds in ROUND_GRID:
        for epsilon in EPSILON_GRID:
            outcomes = [replay(case, epsilon, max_rounds) for case in cases]
            rows.append(summarize(cases, outcomes, epsilon, max_rounds))
            per_case.append({
                "epsilon": epsilon,
                "max_rounds": max_rounds,
                "cases": [
                    {"episode_id": case["episode_id"], **outcome}
                    for case, outcome in zip(cases, outcomes)
                ],
            })
    expected_configurations = len(ROUND_GRID) * len(EPSILON_GRID)
    if len(rows) != expected_configurations or any(len(row["cases"]) != 13 for row in per_case):
        raise AssertionError(
            f"Replay grid must contain {expected_configurations} configurations × 13 cases"
        )
    best_accuracy = max(row["accuracy"] for row in rows)
    best_rows = [row for row in rows if row["accuracy"] == best_accuracy]
    best = min(
        best_rows,
        key=lambda row: (
            row["mean_total_tokens_including_setup"],
            row["mean_stop_round"],
            row["max_rounds"],
            row["epsilon"],
        ),
    )
    default = next(
        row for row in rows
        if row["epsilon"] == DEFAULT["epsilon"] and row["max_rounds"] == DEFAULT["max_rounds"]
    )
    full_five = next(
        row for row in rows
        if row["epsilon"] == DEFAULT["epsilon"] and row["max_rounds"] == TRACE_ROUNDS
    )
    grid = {
        "schema_version": 1,
        "offline_only": True,
        "model_calls_during_replay": 0,
        "model": model,
        "classification": classification,
        "case_count": len(PROBLEMS),
        "configuration_count": len(ROUND_GRID) * len(EPSILON_GRID),
        "round_grid": ROUND_GRID,
        "epsilon_grid": EPSILON_GRID,
        "default": DEFAULT,
        "scoring": "Joint component (when supplied by truth), system_level and fault_type exact match",
        "selection_rule": "Highest joint accuracy, then lowest mean total tokens including setup, mean stop round, max rounds, and epsilon",
        "cost_convention": "Mean LLM calls/tokens/seconds include initial team selection and all rounds through stopping; tool calls have no setup cost.",
        "default_result": default,
        "full_five_round_result": full_five,
        "best_accuracy": best_accuracy,
        "best_accuracy_configurations": [
            {"epsilon": row["epsilon"], "max_rounds": row["max_rounds"], "correct": row["correct"]}
            for row in best_rows
        ],
        "selected_best": best,
        "rows": rows,
    }
    write_json(output_root / "grid_results.json", grid)
    write_json(output_root / "per_case_replay.json", {
        "schema_version": 1,
        "classification": classification,
        "case_count": len(PROBLEMS),
        "configuration_count": len(ROUND_GRID) * len(EPSILON_GRID),
        "configurations": per_case,
    })
    write_csv(output_root / "grid_results.csv", rows)
    markdown = base_markdown_table(rows).replace(
        "# 原始 AIOpsLab 13 例：五轮轨迹离线停止重放",
        f"# 原始 AIOpsLab 13 例：{classification} 五轮轨迹离线停止重放",
        1,
    )
    (output_root / "grid_results.md").write_text(markdown, encoding="utf-8")
    return grid


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-root", type=Path, required=True)
    parser.add_argument("--retry-root", type=Path, action="append", default=[])
    parser.add_argument("--model", default="qwen3.5-35b-a3b")
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--isolated-memory", action="store_true")
    args = parser.parse_args()
    batch_root = args.batch_root.resolve()
    retry_roots = [path.resolve() for path in args.retry_root]
    output_root = args.output_root.resolve() if args.output_root else batch_root / "replay"
    selected = select_records(batch_root, retry_roots)
    overview = {
        "schema_version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "offline_only": True,
        "model_calls_during_replay": 0,
        "model": args.model,
        "memory_mode": "per_case_empty_isolated" if args.isolated_memory else "disabled",
        "trajectory_count": len(selected),
        "rounds_per_trajectory": TRACE_ROUNDS,
        "configurations_per_taxonomy": len(ROUND_GRID) * len(EPSILON_GRID),
        "round_grid": ROUND_GRID,
        "epsilon_grid": EPSILON_GRID,
        "selection_rule": "Highest joint accuracy, then lowest mean total token cost including setup",
        "classifications": {},
    }
    combined_rows = []
    for classification in CLASSIFICATIONS:
        cases = []
        for problem_id in PROBLEMS:
            source_name, source_root, record = selected[(classification, problem_id)]
            case = build_case(
                classification, problem_id, args.model, source_root, record, args.isolated_memory,
            )
            case["source_batch"] = source_name
            cases.append(case)
        grid = replay_taxonomy(
            classification, cases, args.model, output_root / classification, args.isolated_memory,
        )
        best = grid["selected_best"]
        overview["classifications"][classification] = {
            "best": best,
            "best_accuracy_configurations": grid["best_accuracy_configurations"],
            "default_result": grid["default_result"],
            "full_five_round_result": grid["full_five_round_result"],
        }
        for row in grid["rows"]:
            combined_rows.append({"classification": classification, **row})
    write_json(output_root / "selection.json", overview)
    flat = []
    for row in combined_rows:
        item = {key: value for key, value in row.items() if key != "stop_round_counts"}
        for round_num in ROUND_GRID:
            item[f"stop_round_{round_num}_count"] = row["stop_round_counts"].get(round_num, 0)
        flat.append(item)
    with (output_root / "grid_results.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(flat[0]))
        writer.writeheader()
        writer.writerows(flat)
    print(json.dumps(overview, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
