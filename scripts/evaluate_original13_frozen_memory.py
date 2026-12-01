#!/usr/bin/env python3
"""Evaluate only the frozen original-13 memory arm on 37 test cases."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path
from statistics import mean

import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.run_original_stop_replay import (
    DEFAULT, DEFAULT_SNAPSHOT, MODEL, TEST_PLAN, load_json, sha256, single_correct,
    utc_now, write_json,
)

DEFAULT_OUTPUT = (
    ROOT / "aiopslab" / "data" / "results" / "paper_experiments"
    / "original13_frozen_memory_test37" / "qwen3.8-flash"
)
ARMS = ("frozen_memory",)


def test_tasks(plan: Path = TEST_PLAN) -> list[dict]:
    document = yaml.safe_load(plan.read_text(encoding="utf-8"))
    rows = [
        {
            "episode_id": row["episode_id"], "repeat": row["repeat"],
            "root_cause_id": row["root_cause_id"], "category": row["category"],
            "plan": plan,
        }
        for row in document["episodes"]
    ]
    if len(rows) != 37 or len({row["episode_id"] for row in rows}) != 37:
        raise ValueError(f"Expected exactly 37 unique test episodes, found {len(rows)}")
    if any(len((row.get("faults") or [])) != 1 for row in document["episodes"]):
        raise ValueError("This evaluator requires 37 single-fault episodes")
    return rows


def shard_tasks(tasks: list[dict], count: int, index: int) -> list[dict]:
    if count < 1 or not 0 <= index < count:
        raise ValueError("Require shard-count >= 1 and 0 <= shard-index < shard-count")
    selected = tasks[index::count]
    if not selected:
        raise ValueError("This shard contains no test episodes")
    return selected


def verify_snapshot(snapshot: Path) -> dict:
    memory_path = snapshot / "memory.json"
    manifest_path = snapshot / "manifest.json"
    records = load_json(memory_path)
    manifest = load_json(manifest_path)
    if not manifest.get("complete") or manifest.get("record_count") != 13 or len(records) != 13:
        raise ValueError("Frozen original-13 snapshot must contain exactly 13 complete records")
    if manifest.get("training_protocol") != "sequential_append_only_from_empty":
        raise ValueError("Snapshot was not trained sequentially from empty memory")
    if len({row.get("id") for row in records}) != 13 or len({row.get("episode_id") for row in records}) != 13:
        raise ValueError("Frozen snapshot has duplicate or missing episode identities")
    return {
        "path": str(snapshot), "record_count": 13,
        "memory_sha256": sha256(memory_path), "manifest_sha256": sha256(manifest_path),
        "record_to_training_episode": {row["id"]: row["episode_id"] for row in records},
    }


def command_for(task: dict, arm: str, args) -> list[str]:
    if arm != "frozen_memory":
        raise ValueError("Only the frozen_memory arm is enabled")
    return [
        str(args.python), "-m", "paper_experiments.run", "--method", "ours",
        "--provider", "qwen", "--model", MODEL, "--ablation", "full",
        "--classification", "observability", "--episode-id", task["episode_id"],
        "--plan", str(task["plan"]), "--max-team-size", "3",
        "--max-rounds", str(args.max_rounds), "--epsilon", str(args.epsilon),
        "--max-steps", "6", "--repeats", "1", "--memory-snapshot", str(args.snapshot),
        "--output-root", str(args.output_root / task["episode_id"] / arm),
    ]


def artifact_paths(task: dict, arm: str, output_root: Path) -> dict:
    root = output_root / task["episode_id"] / arm
    # Layout: <output>/<episode>/<arm>/<episode>/<timestamp>/<problem>/repeatN.
    # An overwritten retry may leave earlier timestamped attempts; select only the latest run root.
    candidates = sorted(
        (path for path in root.glob("*/*") if path.is_dir()),
        key=lambda path: path.stat().st_mtime,
    )
    for run_root in reversed(candidates):
        matches = list(run_root.glob(f"*/repeat{task['repeat']}/result.json"))
        if len(matches) == 1:
            result = matches[0]
            return {
                "result": result, "trace": result.parent / "trace.json",
                "memory": run_root / "_memory" / result.parent.parent.name / f"repeat{task['repeat']}" / "memory.json",
            }
    raise ValueError(f"No unique result folder: {task['episode_id']} {arm}")


def memory_usage(trace: dict, snapshot_records: dict[str, str]) -> dict:
    retrieval_ids = []
    reviews = []
    fallbacks = 0
    for row in trace.get("rounds") or []:
        retrieval_ids.extend(row.get("history_ids") or [])
        calibration = (row.get("workspace") or {}).get("memory_calibration") or {}
        reviews.extend(calibration.get("history") or [])
        fallbacks += int(calibration.get("method") == "assessment_fallback")
    applicable = [item for item in reviews if item.get("applicable") is True]
    unique_ids = sorted(set(retrieval_ids))
    return {
        "retrieval_events": len(retrieval_ids), "unique_history_ids": unique_ids,
        "unique_training_episode_ids": sorted({snapshot_records[item] for item in unique_ids if item in snapshot_records}),
        "history_reviews": len(reviews), "applicable_history_reviews": len(applicable),
        "applicable_history_ids": sorted({item["id"] for item in applicable}),
        "any_history": bool(unique_ids), "any_applicable_history": bool(applicable),
        "calibration_fallbacks": fallbacks,
    }


def validate_run(task: dict, arm: str, args, snapshot: dict) -> dict:
    paths = artifact_paths(task, arm, args.output_root)
    for key in ("result", "trace"):
        if not paths[key].is_file():
            raise ValueError(f"Missing {key}: {paths[key]}")
    result, trace = load_json(paths["result"]), load_json(paths["trace"])
    if result.get("error") is not None or trace.get("error") is not None:
        raise ValueError(f"Run error: {result.get('error') or trace.get('error')}")
    if result.get("episode_id") != task["episode_id"] or result.get("model") != MODEL:
        raise ValueError("Run identity or model mismatch")
    config = result.get("config") or {}
    expected = {
        "max_rounds": args.max_rounds, "max_steps": 6, "max_team_size": 3,
        "epsilon": args.epsilon, "force_rounds": False, "use_memory": True, "calibration": True,
    }
    if any(config.get(key) != value for key, value in expected.items()):
        raise ValueError(f"Run configuration mismatch: {config}")
    if result.get("condition") != "full":
        raise ValueError("Run ablation mismatch")
    if not paths["memory"].is_file():
        raise ValueError("Missing isolated test memory copy")
    records = load_json(paths["memory"])
    if len(records) != 14:
        raise ValueError("Test memory must contain 13 frozen records and the current test record")
    usage = memory_usage(trace, snapshot["record_to_training_episode"])
    return {
        "episode_id": task["episode_id"], "root_cause_id": task["root_cause_id"],
        "category": task["category"], "arm": arm, "status": "completed", "error": None,
        "result_path": str(paths["result"].resolve()), "trace_path": str(paths["trace"].resolve()),
        "result_sha256": sha256(paths["result"]), "trace_sha256": sha256(paths["trace"]),
        "joint_correct": single_correct(result.get("prediction") or {}, result["ground_truth"]),
        "system_level_correct": result.get("system_level_correct") is True,
        "fault_type_correct": result.get("fault_type_correct") is True,
        "component_correct": result.get("component_correct") is True,
        "rounds": result.get("rounds"), "tool_calls": result.get("tool_calls") or 0,
        "llm_calls": result.get("llm_calls") or 0, "in_tokens": result.get("in_tokens") or 0,
        "out_tokens": result.get("out_tokens") or 0, "llm_seconds": result.get("llm_seconds") or 0.0,
        "memory_usage": usage, "test_memory_reused_by_other_cases": False,
        "updated_at": utc_now(),
    }


def save_status(path: Path, status: dict) -> None:
    values = list(status["runs"].values())
    status["completed"] = sum(row.get("status") == "completed" for row in values)
    status["failed"] = sum(row.get("status") == "failed" for row in values)
    status["pending"] = status.get("shard_size", 37) - status["completed"] - status["failed"]
    status["updated_at"] = utc_now()
    write_json(path, status)


def average(values) -> float | None:
    return float(mean(values)) if values else None


def arm_metrics(entries: list[dict], total: int = 37) -> dict:
    valid = [row for row in entries if row.get("status") == "completed"]
    correct = sum(row.get("joint_correct") is True for row in valid)
    return {
        "attempted": len(entries), "valid": len(valid), "failed": len(entries) - len(valid),
        "correct": correct, "accuracy": correct / total, "accuracy_over_37": correct / total,
        "system_level_accuracy_over_37": sum(row.get("system_level_correct") is True for row in valid) / total,
        "fault_type_accuracy_over_37": sum(row.get("fault_type_correct") is True for row in valid) / total,
        "component_accuracy_over_37": sum(row.get("component_correct") is True for row in valid) / total,
        "mean_rounds_valid": average([row["rounds"] for row in valid]),
        "mean_tool_calls_valid": average([row["tool_calls"] for row in valid]),
        "mean_in_tokens_valid": average([row["in_tokens"] for row in valid]),
        "mean_out_tokens_valid": average([row["out_tokens"] for row in valid]),
        "mean_llm_seconds_valid": average([row["llm_seconds"] for row in valid]),
        "incorrect_or_failed_episodes": sorted(row["episode_id"] for row in entries if row.get("joint_correct") is not True),
    }


def summarize(tasks: list[dict], status: dict, snapshot: dict, args) -> dict:
    entries = [
        status["runs"][f"{task['episode_id']}|frozen_memory"]
        for task in tasks if f"{task['episode_id']}|frozen_memory" in status["runs"]
    ]
    per_case = []
    for task in tasks:
        memory = status["runs"].get(f"{task['episode_id']}|frozen_memory", {})
        per_case.append({
            "episode_id": task["episode_id"], "root_cause_id": task["root_cause_id"], "category": task["category"],
            "correct": memory.get("joint_correct") is True,
            "status": memory.get("status", "pending"), "memory_usage": memory.get("memory_usage"),
        })
    categories = {}
    for category in sorted({row["category"] for row in per_case}):
        selected = [row for row in per_case if row["category"] == category]
        categories[category] = {"n": len(selected), "correct": sum(row["correct"] for row in selected)}
    valid_memory = [row for row in entries if row.get("status") == "completed"]
    applicable = [row for row in valid_memory if (row.get("memory_usage") or {}).get("any_applicable_history")]
    not_applicable = [row for row in valid_memory if not (row.get("memory_usage") or {}).get("any_applicable_history")]
    usage = {
        "note": "Applicable-history strata are descriptive, not a causal ablation estimate.",
        "cases_with_retrieval": sum((row.get("memory_usage") or {}).get("any_history") is True for row in valid_memory),
        "cases_with_applicable_history": len(applicable),
        "correct_with_applicable_history": sum(row["joint_correct"] for row in applicable),
        "accuracy_with_applicable_history": average([int(row["joint_correct"]) for row in applicable]),
        "correct_without_applicable_history": sum(row["joint_correct"] for row in not_applicable),
        "accuracy_without_applicable_history": average([int(row["joint_correct"]) for row in not_applicable]),
        "retrieval_events": sum((row.get("memory_usage") or {}).get("retrieval_events", 0) for row in valid_memory),
        "history_reviews": sum((row.get("memory_usage") or {}).get("history_reviews", 0) for row in valid_memory),
        "applicable_history_reviews": sum((row.get("memory_usage") or {}).get("applicable_history_reviews", 0) for row in valid_memory),
        "calibration_fallbacks": sum((row.get("memory_usage") or {}).get("calibration_fallbacks", 0) for row in valid_memory),
        "training_episode_use_counts": dict(Counter(
            episode for row in valid_memory
            for episode in (row.get("memory_usage") or {}).get("unique_training_episode_ids", [])
        )),
    }
    return {
        "schema_version": 1, "test_case_count": len(tasks),
        "frozen_memory": arm_metrics(entries, total=len(tasks)),
        "controls": {
            "model": MODEL, "max_rounds": args.max_rounds, "epsilon": args.epsilon,
            "max_steps": 6, "max_team_size": 3, "classification": "observability",
            "force_rounds": False, "frozen_snapshot": snapshot,
            "test_memory_reused_by_other_cases": False,
        },
        "categories": categories, "memory_usage": usage, "per_case": per_case,
    }


def write_markdown(path: Path, summary: dict) -> None:
    frozen = summary["frozen_memory"]
    rounds = frozen["mean_rounds_valid"]
    tools = frozen["mean_tool_calls_valid"]
    total = summary["test_case_count"]
    lines = [
        f"# 原始 13 例冻结记忆在 {total} 例测试集上的结果", "",
        f"所有测试案例从同一冻结快照独立启动；测试产生的新记忆不传递到其他案例。失败案例按答错计入 {total} 例分母。", "",
        f"| 联合正确数/{total} | 联合准确率 | 系统层级 | 故障类型 | 组件 | 有效/失败 | 平均轮数 | 平均工具调用 |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
        f"| {frozen['correct']}/{total} | {frozen['accuracy']:.3f} | "
        f"{frozen['system_level_accuracy_over_37']:.3f} | {frozen['fault_type_accuracy_over_37']:.3f} | "
        f"{frozen['component_accuracy_over_37']:.3f} | {frozen['valid']}/{frozen['failed']} | "
        f"{rounds if rounds is not None else float('nan'):.3f} | {tools if tools is not None else float('nan'):.2f} |",
        "",
        f"记忆检索覆盖 {summary['memory_usage']['cases_with_retrieval']} 例；"
        f"校准器判定存在适用历史 {summary['memory_usage']['cases_with_applicable_history']} 例；"
        f"校准回退 {summary['memory_usage']['calibration_fallbacks']} 次。",
        "适用历史分层是描述性统计，不代表因果消融效果。", "",
        "| 类别 | 案例数 | 正确数 |", "|---|---:|---:|",
    ]
    for category, row in summary["categories"].items():
        lines.append(f"| {category} | {row['n']} | {row['correct']} |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=TEST_PLAN)
    parser.add_argument("--snapshot", type=Path, default=DEFAULT_SNAPSHOT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--python", type=Path, default=ROOT / "venv" / "bin" / "python")
    parser.add_argument("--max-rounds", type=int, default=DEFAULT["max_rounds"])
    parser.add_argument("--epsilon", type=float, default=DEFAULT["epsilon"])
    parser.add_argument("--settle-seconds", type=int, default=30)
    parser.add_argument("--shard-count", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--retry-from", type=Path, help="Run only failed cases from this earlier status.json")
    parser.add_argument("--include-known-unexecutable", action="store_true", help="Also retry rc23 when explicitly requested")
    parser.add_argument("--only-episodes", nargs="+", help="Restrict this attempt to these episode IDs")
    parser.add_argument("--overwrite-failed", action="store_true", help="Overwrite selected failed rows in the existing output root")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    args.plan = args.plan.resolve()
    args.snapshot = args.snapshot.resolve()
    args.output_root = args.output_root.resolve()
    args.python = Path(os.path.abspath(args.python))
    try:
        tasks = shard_tasks(test_tasks(args.plan), args.shard_count, args.shard_index)
    except ValueError as exc:
        parser.error(str(exc))
    if args.retry_from:
        previous = load_json(args.retry_from.resolve())
        retry_ids = {
            row["episode_id"] for row in previous.get("runs", {}).values()
            if row.get("status") == "failed"
        }
        if not args.include_known_unexecutable:
            retry_ids -= {"rc23_auth_chain--r001"}
        tasks = [task for task in tasks if task["episode_id"] in retry_ids]
    if args.only_episodes:
        requested = set(args.only_episodes)
        available = {task["episode_id"] for task in tasks}
        missing = requested - available
        if missing:
            parser.error(f"Episodes are not failed cases in this shard: {sorted(missing)}; available={sorted(available)}")
        tasks = [task for task in tasks if task["episode_id"] in requested]
    snapshot = verify_snapshot(args.snapshot)
    if args.max_rounds not in range(1, 6) or args.epsilon not in {0.025, 0.05, 0.075, 0.10, 0.15}:
        parser.error("Use a parameter pair from the preregistered five-round replay grid")
    if args.dry_run:
        print(json.dumps({
            "runs": len(tasks), "cases": len(tasks),
            "shard_count": args.shard_count, "shard_index": args.shard_index,
            "retry_from": str(args.retry_from) if args.retry_from else None,
            "snapshot": snapshot,
            "jobs": [{"episode_id": task["episode_id"], "arm": arm, "command": command_for(task, arm, args)}
                     for task in tasks for arm in ARMS],
        }, ensure_ascii=False, indent=2))
        return 0
    status_path = args.output_root / "status.json"
    retry_from = str(args.retry_from) if args.retry_from else None
    status = load_json(status_path) if status_path.exists() else {
        "schema_version": 1, "mode": "original13_frozen_memory_test37",
        "model": MODEL, "plan": str(args.plan), "plan_sha256": sha256(args.plan),
        "snapshot": snapshot, "max_rounds": args.max_rounds, "epsilon": args.epsilon,
        "shard_count": args.shard_count, "shard_index": args.shard_index,
        "shard_size": len(tasks), "retry_from": retry_from, "runs": {},
    }
    if (
        status.get("mode") != "original13_frozen_memory_test37"
        or status.get("plan_sha256") != sha256(args.plan)
        or (status.get("snapshot") or {}).get("memory_sha256") != snapshot["memory_sha256"]
        or status.get("max_rounds") != args.max_rounds or status.get("epsilon") != args.epsilon
        or status.get("shard_count", 1) != args.shard_count
        or status.get("shard_index", 0) != args.shard_index
        or (not args.overwrite_failed and status.get("shard_size", 37) != len(tasks))
        or status.get("retry_from") != retry_from
    ):
        raise ValueError("Output root belongs to a different test configuration")
    if not tasks:
        save_status(status_path, status)
        write_json(args.output_root / "memory_effect.json", {
            "schema_version": 1, "test_case_count": 0,
            "message": "No failed cases selected for retry", "per_case": [],
        })
        print("No failed cases selected for retry", flush=True)
        return 0
    for task in tasks:
        for arm in ARMS:
            key = f"{task['episode_id']}|{arm}"
            command = command_for(task, arm, args)
            existing = status["runs"].get(key, {})
            if existing.get("status") == "failed" and not args.overwrite_failed:
                print(f"SKIP failed {key}; deferred to final retry", flush=True)
                continue
            try:
                entry = validate_run(task, arm, args, snapshot)
                entry["command"] = command
                status["runs"][key] = entry
                save_status(status_path, status)
                print(f"SKIP validated {key}", flush=True)
                continue
            except (ValueError, OSError, json.JSONDecodeError):
                pass
            log_path = args.output_root / "logs" / task["episode_id"] / f"{arm}.log"
            log_path.parent.mkdir(parents=True, exist_ok=True)
            status["runs"][key] = {
                "episode_id": task["episode_id"], "arm": arm, "category": task["category"],
                "status": "running", "started_at": utc_now(), "command": command,
                "log_path": str(log_path.resolve()),
            }
            save_status(status_path, status)
            print(f"START {key}; log={log_path}", flush=True)
            with log_path.open("w", encoding="utf-8") as log:
                completed = subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=False)
            try:
                if completed.returncode != 0:
                    raise ValueError(f"runner exited with status {completed.returncode}")
                entry = validate_run(task, arm, args, snapshot)
                entry.update(command=command, log_path=str(log_path.resolve()))
                status["runs"][key] = entry
                save_status(status_path, status)
                print(f"DONE {key}; correct={entry['joint_correct']}", flush=True)
            except (ValueError, OSError, json.JSONDecodeError) as exc:
                status["runs"][key] = {
                    **status["runs"].get(key, {}), "status": "failed", "error": str(exc),
                    "returncode": completed.returncode, "joint_correct": False,
                    "log_path": str(log_path.resolve()), "updated_at": utc_now(),
                }
                save_status(status_path, status)
                print(f"FAILED {key}: {exc}; deferred to final retry", flush=True)
            time.sleep(args.settle_seconds)
    summary = summarize(tasks, status, snapshot, args)
    write_json(args.output_root / "memory_effect.json", summary)
    write_markdown(args.output_root / "memory_effect.md", summary)
    print(json.dumps({
        "completed": status["completed"], "failed": status["failed"], "pending": status["pending"],
        "frozen_memory": summary["frozen_memory"], "memory_usage": summary["memory_usage"],
        "output": str(args.output_root),
    }, ensure_ascii=False, indent=2))
    return 1 if status["failed"] or status["pending"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
