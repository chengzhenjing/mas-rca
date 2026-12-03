#!/usr/bin/env python3
"""Audit and merge initial/retry results for native-13 taxonomy evaluation."""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
from statistics import mean
from typing import Any

from paper_experiments.runner import write_summary
from scripts.run_original13_zero_memory_classifications import CLASSIFICATIONS, PROBLEMS


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def average(rows: list[dict[str, Any]], key: str) -> float | None:
    values = [float(row[key]) for row in rows if row.get(key) is not None]
    return float(mean(values)) if values else None


def metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    pair_rows = [row for row in rows if row.get("pair_at_1") is not None]
    component_rows = [row for row in rows if row.get("component_correct") is not None]
    return {
        "runs": len(rows),
        "correct": sum(row.get("success") is True for row in rows),
        "accuracy": sum(row.get("success") is True for row in rows) / len(PROBLEMS),
        "system_level_correct": sum(row.get("system_level_correct") is True for row in rows),
        "system_level_accuracy": sum(row.get("system_level_correct") is True for row in rows) / len(PROBLEMS),
        "fault_type_correct": sum(row.get("fault_type_correct") is True for row in rows),
        "fault_type_accuracy": sum(row.get("fault_type_correct") is True for row in rows) / len(PROBLEMS),
        "component_correct": sum(row.get("component_correct") is True for row in rows),
        "component_accuracy_eligible": (
            sum(row.get("component_correct") is True for row in component_rows) / len(component_rows)
            if component_rows else None
        ),
        "pair_at_1": sum(row.get("pair_at_1") is True for row in pair_rows),
        "pair_at_1_accuracy_eligible": (
            sum(row.get("pair_at_1") is True for row in pair_rows) / len(pair_rows)
            if pair_rows else None
        ),
        "mean_tta_seconds": average(rows, "TTA"),
        "mean_rounds": average(rows, "rounds"),
        "mean_tool_calls": average(rows, "tool_calls"),
        "mean_llm_calls": average(rows, "llm_calls"),
        "mean_in_tokens": average(rows, "in_tokens"),
        "mean_out_tokens": average(rows, "out_tokens"),
        "mean_reasoning_tokens": average(rows, "reasoning_tokens"),
        "mean_llm_seconds": average(rows, "llm_seconds"),
        "total_in_tokens": sum(row.get("in_tokens") or 0 for row in rows),
        "total_out_tokens": sum(row.get("out_tokens") or 0 for row in rows),
        "total_reasoning_tokens": sum(row.get("reasoning_tokens") or 0 for row in rows),
    }


def select_records(batch_root: Path, retry_roots: list[Path]) -> dict[tuple[str, str], tuple[str, Path, dict]]:
    expected = {(classification, problem) for classification in CLASSIFICATIONS for problem in PROBLEMS}
    selected: dict[tuple[str, str], tuple[str, Path, dict]] = {}
    sources = [("initial", batch_root), *[(path.name, path) for path in retry_roots]]
    for source_name, source_root in sources:
        state_path = source_root / "run_state.json"
        state = load_json(state_path)
        allowed_statuses = {"finished", "interrupted"} if source_name == "initial" else {"finished"}
        if state.get("status") not in allowed_statuses:
            raise ValueError(f"Source batch is not complete or safely interrupted: {state_path}")
        seen = set()
        for record in state.get("records", []):
            key = (record["classification"], record["problem_id"])
            if key not in expected or key in seen:
                raise ValueError(f"Unexpected or duplicate task in {state_path}: {key}")
            seen.add(key)
            if record.get("status") != "passed":
                continue
            if source_name != "initial" and key in selected:
                raise ValueError(f"Retry unexpectedly replaces an already valid result: {key}")
            selected[key] = (source_name, source_root, record)
    missing = expected - set(selected)
    if missing:
        raise ValueError(f"Missing valid results: {sorted(missing)}")
    if len(selected) != 39:
        raise ValueError(f"Expected 39 selected results, found {len(selected)}")
    return selected


def audited_result(
    key: tuple[str, str], selected: tuple[str, Path, dict], model: str,
) -> tuple[dict, dict[str, Any]]:
    classification, problem_id = key
    source_name, source_root, record = selected
    summary_path = source_root / record["summary"]
    summary = load_json(summary_path)
    result_path = summary_path.parent / problem_id / "repeat1" / "result.json"
    trace_path = summary_path.parent / problem_id / "repeat1" / "trace.json"
    answers_path = summary_path.parent / problem_id / "repeat1" / "round_answers.json"
    result = load_json(result_path)
    trace = load_json(trace_path)
    answers = load_json(answers_path)
    if summary.get("runs") != 1 or summary.get("completed") != 1 or summary.get("errors") != 0:
        raise ValueError(f"Invalid batch summary: {summary_path}")
    if summary.get("classification") != classification or summary.get("memory_snapshot") is not None:
        raise ValueError(f"Classification or memory snapshot mismatch: {summary_path}")
    if result.get("error") is not None or trace.get("error") is not None:
        raise ValueError(f"Selected result contains an error: {result_path}")
    if result.get("method") != "ours" or result.get("condition") != "no_memory":
        raise ValueError(f"Method or ablation mismatch: {result_path}")
    if result.get("problem_id") != problem_id or result.get("repeat") != 1:
        raise ValueError(f"Problem or repeat mismatch: {result_path}")
    if result.get("model") != model or trace.get("model") != model or answers.get("model") != model:
        raise ValueError(f"Model mismatch: {result_path}")
    if not answers.get("complete"):
        raise ValueError(f"Incomplete round answers: {answers_path}")
    config = result.get("config") or {}
    expected = {
        "max_rounds": 4,
        "max_steps": 6,
        "dynamic_team": True,
        "max_team_size": 3,
        "use_memory": False,
        "force_rounds": False,
        "epsilon": 0.075,
    }
    if any(config.get(key) != value for key, value in expected.items()):
        raise ValueError(f"Configuration mismatch: {result_path}: {config}")
    history_ids = [
        history_id
        for round_row in trace.get("rounds") or []
        for history_id in (round_row.get("history_ids") or [])
    ]
    if history_ids:
        raise ValueError(f"Zero-memory run contains history retrieval: {trace_path}")
    provenance = {
        "classification": classification,
        "problem_id": problem_id,
        "source": source_name,
        "result_path": str(result_path.resolve()),
        "trace_path": str(trace_path.resolve()),
        "success": result.get("success"),
        "system_level_correct": result.get("system_level_correct"),
        "fault_type_correct": result.get("fault_type_correct"),
        "component_correct": result.get("component_correct"),
        "pair_at_1": result.get("pair_at_1"),
        "rounds": result.get("rounds"),
        "tool_calls": result.get("tool_calls"),
        "llm_calls": result.get("llm_calls"),
        "in_tokens": result.get("in_tokens"),
        "out_tokens": result.get("out_tokens"),
        "reasoning_tokens": result.get("reasoning_tokens"),
        "TTA": result.get("TTA"),
    }
    return result, provenance


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-root", type=Path, required=True)
    parser.add_argument("--retry-root", type=Path, action="append", default=[])
    parser.add_argument("--model", default="qwen3.5-35b-a3b")
    parser.add_argument("--output-root", type=Path)
    args = parser.parse_args()
    batch_root = args.batch_root.resolve()
    retry_roots = [path.resolve() for path in args.retry_root]
    output_root = args.output_root.resolve() if args.output_root else batch_root / "final"
    selected = select_records(batch_root, retry_roots)
    grouped_rows: dict[str, list[dict]] = {classification: [] for classification in CLASSIFICATIONS}
    provenance = []
    for key in sorted(selected):
        result, row_provenance = audited_result(key, selected[key], args.model)
        grouped_rows[key[0]].append(result)
        provenance.append(row_provenance)
    overview = {
        "schema_version": 1,
        "mode": "original13_zero_memory_three_classifications",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "model": args.model,
        "method": "ours",
        "ablation": "no_memory",
        "controls": {
            "max_rounds": 4,
            "max_steps": 6,
            "dynamic_team": True,
            "max_team_size": 3,
            "use_memory": False,
            "force_rounds": False,
            "epsilon": 0.075,
        },
        "audit": {
            "expected_results": 39,
            "valid_unique_results": len(provenance),
            "results_per_classification": 13,
            "initial_results": sum(row["source"] == "initial" for row in provenance),
            "retry_results": sum(row["source"] != "initial" for row in provenance),
            "model_mismatches": 0,
            "configuration_mismatches": 0,
            "history_retrieval_events": 0,
        },
        "classifications": {},
        "per_case": provenance,
    }
    for classification, rows in grouped_rows.items():
        rows.sort(key=lambda row: PROBLEMS.index(row["problem_id"]))
        metadata = {
            "method": "ours",
            "provider": "qwen",
            "model": args.model,
            "reasoning_effort": None,
            "ablation": "no_memory",
            "config": rows[0]["config"],
            "classification": classification,
            "memory_snapshot": None,
            "memory_retrieval": None,
            "scheduled_runs": len(PROBLEMS),
            "missing_runs": 0,
        }
        write_summary(output_root / classification, rows, metadata)
        overview["classifications"][classification] = metrics(rows)
    output_root.mkdir(parents=True, exist_ok=True)
    (output_root / "summary.json").write_text(
        json.dumps(overview, ensure_ascii=False, indent=2), encoding="utf-8",
    )
    with (output_root / "per_case.csv").open("w", encoding="utf-8", newline="") as handle:
        fieldnames = list(provenance[0])
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(provenance)
    print(json.dumps({
        "audit": overview["audit"],
        "classifications": overview["classifications"],
        "output": str(output_root),
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
