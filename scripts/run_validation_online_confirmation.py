#!/usr/bin/env python3
"""Run one preregistered stopping configuration end-to-end on validation cases."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.run_validation_memory_replay import (
    ROOT, SNAPSHOT, artifact_paths, load_json, save_status, sha256, tasks,
)


def command_for(task: dict, args) -> list[str]:
    return [
        str(args.python), "-m", "paper_experiments.run", "--method", "ours",
        "--provider", "qwen", "--model", "qwen3.8-flash",
        "--episode-id", task["episode_id"], "--plan", str(task["plan"]),
        "--max-rounds", str(args.max_rounds), "--epsilon", str(args.epsilon),
        "--max-steps", "6", "--repeats", "1",
        "--memory-snapshot", str(SNAPSHOT), "--output-root", str(args.output_root),
    ]


def collect(task: dict, args, source_hash: str) -> dict:
    if sha256(SNAPSHOT / "memory.json") != source_hash:
        raise ValueError("Frozen training memory changed during online confirmation")
    paths = artifact_paths(task, args)
    for key in ("result", "trace", "answers", "memory"):
        if not paths[key].is_file():
            raise ValueError(f"Missing {key}: {paths[key]}")
    result, trace, answers = (load_json(paths[key]) for key in ("result", "trace", "answers"))
    if result.get("error") is not None:
        raise ValueError(f"Result error: {result['error']}")
    if result.get("episode_id") != task["episode_id"] or answers.get("episode_id") != task["episode_id"]:
        raise ValueError("Episode identity mismatch")
    if result.get("model") != "qwen3.8-flash" or trace.get("model") != "qwen3.8-flash":
        raise ValueError("Model mismatch")
    config = result.get("config") or {}
    if config.get("force_rounds") or trace.get("force_rounds") or answers.get("force_rounds"):
        raise ValueError("Online confirmation must not force rounds")
    if config.get("epsilon") != args.epsilon or config.get("max_rounds") != args.max_rounds:
        raise ValueError("Stopping configuration mismatch")
    rounds = answers.get("rounds") or []
    if not answers.get("complete") or not 1 <= len(rounds) <= args.max_rounds:
        raise ValueError("Incomplete or over-budget online answers")
    if result.get("rounds") != len(rounds) or trace.get("round_count") != len(rounds):
        raise ValueError("Round count mismatch")
    if len(rounds) < args.max_rounds and rounds[-1]["decision"].get("action") != "stop":
        raise ValueError("Early termination lacks a real stop decision")
    if len(load_json(paths["memory"])) != 86:
        raise ValueError("Per-case memory must contain 85 frozen records plus one new record")
    return {
        "episode_id": task["episode_id"], "repeat": task["repeat"],
        "fault_count": task["fault_count"], "status": "completed", "error": None,
        "result_path": str(paths["result"].resolve()), "trace_path": str(paths["trace"].resolve()),
        "round_answers_path": str(paths["answers"].resolve()), "memory_path": str(paths["memory"].resolve()),
        "result_sha256": sha256(paths["result"]), "trace_sha256": sha256(paths["trace"]),
        "round_answers_sha256": sha256(paths["answers"]), "source_memory_sha256": source_hash,
        "rounds": result["rounds"], "tool_calls": result["tool_calls"],
        "success": result["success"], "exact_diagnosis": result["pair_at_1"] if task["fault_count"] == 1 else result["root_cause_exact_set"],
        "updated_at": datetime.now(timezone.utc).isoformat(),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epsilon", required=True, type=float)
    parser.add_argument("--max-rounds", required=True, type=int, choices=[1, 2, 3, 4, 5])
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--python", type=Path, default=ROOT / "venv" / "bin" / "python")
    parser.add_argument("--episode-id")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if not 0 <= args.epsilon <= 1:
        parser.error("--epsilon must be between 0 and 1")
    selected = tasks()
    if args.episode_id:
        selected = [row for row in selected if row["episode_id"] == args.episode_id]
        if len(selected) != 1:
            parser.error("Unknown validation episode")
    if args.dry_run:
        print(json.dumps({"jobs": [{"episode_id": row["episode_id"], "command": command_for(row, args)} for row in selected]}, ensure_ascii=False, indent=2))
        return 0
    source_hash = sha256(SNAPSHOT / "memory.json")
    status_path = args.output_root / "status.json"
    status = load_json(status_path) if status_path.exists() else {
        "schema_version": 1, "split": "validation", "mode": "online_confirmation",
        "model": "qwen3.8-flash", "epsilon": args.epsilon, "max_rounds": args.max_rounds,
        "memory_snapshot": str(SNAPSHOT), "source_memory_sha256_before": source_hash,
        "force_rounds": False, "episodes": {},
    }
    if status.get("epsilon") != args.epsilon or status.get("max_rounds") != args.max_rounds:
        raise ValueError("Output root belongs to another stopping configuration")
    if status.get("source_memory_sha256_before") != source_hash:
        raise ValueError("Frozen training memory hash changed")
    failures = 0
    for task in selected:
        episode_id = task["episode_id"]
        try:
            status["episodes"][episode_id] = collect(task, args, source_hash)
            save_status(status_path, status)
            print(f"SKIP validated {episode_id}", flush=True)
            continue
        except (ValueError, OSError, json.JSONDecodeError):
            pass
        log_path = args.output_root / "logs" / f"{episode_id}.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        status["episodes"][episode_id] = {
            "episode_id": episode_id, "status": "running",
            "command": command_for(task, args), "log_path": str(log_path.resolve()),
        }
        save_status(status_path, status)
        print(f"START {episode_id}; log={log_path}", flush=True)
        with log_path.open("w", encoding="utf-8") as log:
            completed = subprocess.run(command_for(task, args), cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=False)
        try:
            if completed.returncode != 0:
                raise ValueError(f"runner exited with status {completed.returncode}")
            entry = collect(task, args, source_hash)
            entry["log_path"] = str(log_path.resolve())
            status["episodes"][episode_id] = entry
            save_status(status_path, status)
            print(f"DONE {episode_id} ({entry['rounds']} rounds)", flush=True)
        except (ValueError, OSError, json.JSONDecodeError) as exc:
            failures += 1
            status["episodes"][episode_id] = {
                **status["episodes"].get(episode_id, {}), "episode_id": episode_id,
                "status": "failed", "error": str(exc), "returncode": completed.returncode,
                "log_path": str(log_path.resolve()),
            }
            save_status(status_path, status)
            print(f"FAILED {episode_id}: {exc}", flush=True)
    print(f"Online confirmation: {status['completed']}/28 completed, {status['failed']} failed, {status['pending']} pending", flush=True)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
