#!/usr/bin/env python3
"""Evaluate independent vanilla_mas on the selected 37-case single-fault suite."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.evaluate_original13_frozen_memory import (
    arm_metrics,
    artifact_paths,
    save_status,
    shard_tasks,
    test_tasks,
)
from scripts.run_original_stop_replay import (
    MODEL,
    load_json,
    sha256,
    single_correct,
    utc_now,
    write_json,
)

ARM = "vanilla_mas"
KNOWN_UNEXECUTABLE = {"rc23_auth_chain--r001"}
DEFAULT_OUTPUT = (
    ROOT / "aiopslab" / "data" / "results" / "paper_experiments"
    / "selected37_vanilla_mas_dual_v1" / "qwen3.8-flash"
)


def command_for(task: dict, args) -> list[str]:
    return [
        str(args.python), "-m", "paper_experiments.run", "--method", ARM,
        "--provider", "qwen", "--model", MODEL, "--ablation", "full",
        "--classification", "observability", "--episode-id", task["episode_id"],
        "--plan", str(task["plan"]), "--max-team-size", "4", "--max-rounds", "4",
        "--max-steps", "6", "--repeats", "1",
        "--output-root", str(args.output_root / task["episode_id"] / ARM),
    ]


def failed_episode_ids(path: Path) -> set[str]:
    status = load_json(path)
    return {
        row["episode_id"] for row in status.get("runs", {}).values()
        if row.get("status") == "failed"
    }


def validate_run(task: dict, args) -> dict:
    paths = artifact_paths(task, ARM, args.output_root)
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
        "max_rounds": 4, "max_steps": 6, "max_team_size": 4,
        "force_rounds": False, "dynamic_team": False,
        "use_memory": False, "calibration": False,
    }
    if any(config.get(key) != value for key, value in expected.items()):
        raise ValueError(f"Run configuration mismatch: {config}")
    if result.get("condition") != "full":
        raise ValueError("Run ablation mismatch")
    return {
        "episode_id": task["episode_id"], "root_cause_id": task["root_cause_id"],
        "category": task["category"], "arm": ARM, "status": "completed", "error": None,
        "result_path": str(paths["result"].resolve()), "trace_path": str(paths["trace"].resolve()),
        "result_sha256": sha256(paths["result"]), "trace_sha256": sha256(paths["trace"]),
        "joint_correct": single_correct(result.get("prediction") or {}, result["ground_truth"]),
        "system_level_correct": result.get("system_level_correct") is True,
        "fault_type_correct": result.get("fault_type_correct") is True,
        "component_correct": result.get("component_correct") is True,
        "rounds": result.get("rounds"), "tool_calls": result.get("tool_calls") or 0,
        "llm_calls": result.get("llm_calls") or 0, "in_tokens": result.get("in_tokens") or 0,
        "out_tokens": result.get("out_tokens") or 0, "llm_seconds": result.get("llm_seconds") or 0.0,
        "updated_at": utc_now(),
    }


def summary_for(tasks: list[dict], status: dict) -> dict:
    entries = [
        status["runs"][f"{task['episode_id']}|{ARM}"]
        for task in tasks if f"{task['episode_id']}|{ARM}" in status["runs"]
    ]
    return {
        "schema_version": 1,
        "test_case_count": len(tasks),
        "vanilla_mas": arm_metrics(entries, total=len(tasks)),
        "controls": {
            "model": MODEL, "max_rounds": 4, "max_steps": 6, "max_team_size": 4,
            "classification": "observability", "dynamic_team": False,
            "use_memory": False, "calibration": False,
        },
        "per_case": [
            {
                "episode_id": task["episode_id"], "root_cause_id": task["root_cause_id"],
                "category": task["category"],
                "status": status["runs"].get(f"{task['episode_id']}|{ARM}", {}).get("status", "pending"),
                "correct": status["runs"].get(f"{task['episode_id']}|{ARM}", {}).get("joint_correct") is True,
            }
            for task in tasks
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--python", type=Path, default=ROOT / "venv" / "bin" / "python")
    parser.add_argument("--shard-count", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--settle-seconds", type=int, default=10)
    parser.add_argument("--retry-from", type=Path, help="Run only failed cases from this earlier status.json")
    parser.add_argument("--include-known-unexecutable", action="store_true", help="Also retry rc23 when explicitly requested")
    parser.add_argument("--only-episodes", nargs="+", help="Restrict this attempt to these episode IDs")
    parser.add_argument("--overwrite-failed", action="store_true", help="Overwrite selected failed rows in the existing output root")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    args.output_root = args.output_root.resolve()
    args.python = Path(os.path.abspath(args.python))
    try:
        tasks = shard_tasks(test_tasks(), args.shard_count, args.shard_index)
    except ValueError as exc:
        parser.error(str(exc))
    retry_ids = None
    if args.retry_from:
        retry_ids = failed_episode_ids(args.retry_from.resolve())
        if not args.include_known_unexecutable:
            retry_ids -= KNOWN_UNEXECUTABLE
        tasks = [task for task in tasks if task["episode_id"] in retry_ids]
    if args.only_episodes:
        requested = set(args.only_episodes)
        available = {task["episode_id"] for task in tasks}
        missing = requested - available
        if missing:
            parser.error(f"Episodes are not failed cases in this shard: {sorted(missing)}; available={sorted(available)}")
        tasks = [task for task in tasks if task["episode_id"] in requested]
    if args.dry_run:
        print(json.dumps({
            "runs": len(tasks), "shard_count": args.shard_count, "shard_index": args.shard_index,
            "retry_from": str(args.retry_from) if args.retry_from else None,
            "jobs": [{"episode_id": task["episode_id"], "command": command_for(task, args)} for task in tasks],
        }, ensure_ascii=False, indent=2))
        return 0
    status_path = args.output_root / "status.json"
    status = load_json(status_path) if status_path.exists() else {
        "schema_version": 1, "mode": "selected37_vanilla_mas",
        "model": MODEL, "plan_sha256": sha256(tasks[0]["plan"] if tasks else test_tasks()[0]["plan"]),
        "max_rounds": 4, "max_team_size": 4,
        "shard_count": args.shard_count, "shard_index": args.shard_index,
        "shard_size": len(tasks), "retry_from": str(args.retry_from) if args.retry_from else None,
        "runs": {},
    }
    if (
        status.get("mode") != "selected37_vanilla_mas"
        or status.get("max_rounds") != 4 or status.get("max_team_size") != 4
        or status.get("shard_count") != args.shard_count
        or status.get("shard_index") != args.shard_index
        or (not args.overwrite_failed and status.get("shard_size") != len(tasks))
        or status.get("retry_from") != (str(args.retry_from) if args.retry_from else None)
    ):
        raise ValueError("Output root belongs to a different vanilla_mas configuration")
    if not tasks:
        save_status(status_path, status)
        write_json(args.output_root / "vanilla_results.json", {
            "schema_version": 1, "test_case_count": 0,
            "message": "No failed cases selected for retry", "per_case": [],
        })
        print("No failed cases selected for retry", flush=True)
        return 0

    for task in tasks:
        key = f"{task['episode_id']}|{ARM}"
        command = command_for(task, args)
        existing = status["runs"].get(key, {})
        if existing.get("status") == "failed" and not args.overwrite_failed:
            print(f"SKIP failed {key}; deferred to final retry", flush=True)
            continue
        try:
            entry = validate_run(task, args)
            entry["command"] = command
            status["runs"][key] = entry
            save_status(status_path, status)
            print(f"SKIP validated {key}", flush=True)
            continue
        except (ValueError, OSError, json.JSONDecodeError):
            pass
        log_path = args.output_root / "logs" / task["episode_id"] / f"{ARM}.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        status["runs"][key] = {
            "episode_id": task["episode_id"], "arm": ARM, "category": task["category"],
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
            entry = validate_run(task, args)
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
    summary = summary_for(tasks, status)
    write_json(args.output_root / "vanilla_results.json", summary)
    print(json.dumps({
        "completed": status["completed"], "failed": status["failed"], "pending": status["pending"],
        "vanilla_mas": summary["vanilla_mas"], "output": str(args.output_root),
    }, ensure_ascii=False, indent=2))
    return 1 if status["failed"] or status["pending"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
