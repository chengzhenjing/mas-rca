#!/usr/bin/env python3
"""Run a selected stopping configuration end-to-end on a frozen validation or test plan."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import run_extended_round_traces as extended
from scripts import run_validation_online_confirmation as online
from scripts.run_validation_memory_replay import SNAPSHOT, load_json, sha256


def save_status(path: Path, status: dict, total: int, source_hash: str) -> None:
    extended.save_status(path, status, total, source_hash)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", required=True, choices=["validation", "test"])
    parser.add_argument("--plan-root", required=True, type=Path)
    parser.add_argument("--expected-cases", required=True, type=int)
    parser.add_argument("--epsilon", required=True, type=float)
    parser.add_argument("--max-rounds", required=True, type=int, choices=[1, 2, 3, 4, 5])
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--python", type=Path, default=ROOT / "venv" / "bin" / "python")
    parser.add_argument("--episode-id")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.expected_cases <= 0:
        parser.error("--expected-cases must be positive")
    if not 0 <= args.epsilon <= 1:
        parser.error("--epsilon must be between 0 and 1")
    selected = extended.tasks(args.split, args.plan_root, args.expected_cases)
    total = len(selected)
    if args.episode_id:
        selected = [row for row in selected if row["episode_id"] == args.episode_id]
        if len(selected) != 1:
            parser.error(f"Unknown {args.split} episode")
    if args.dry_run:
        print(json.dumps({"jobs": [{"episode_id": row["episode_id"], "command": online.command_for(row, args)} for row in selected]}, ensure_ascii=False, indent=2))
        return 0

    source_hash = sha256(SNAPSHOT / "memory.json")
    status_path = args.output_root / "status.json"
    status = load_json(status_path) if status_path.exists() else {
        "schema_version": 1, "split": args.split, "mode": "online_confirmation",
        "model": "qwen3.8-flash", "epsilon": args.epsilon, "max_rounds": args.max_rounds,
        "memory_snapshot": str(SNAPSHOT), "source_memory_sha256_before": source_hash,
        "force_rounds": False, "plan_root": str(args.plan_root.resolve()), "episodes": {},
    }
    if status.get("split") != args.split:
        raise ValueError("Output root belongs to another split")
    if status.get("epsilon") != args.epsilon or status.get("max_rounds") != args.max_rounds:
        raise ValueError("Output root belongs to another stopping configuration")
    if status.get("source_memory_sha256_before") != source_hash:
        raise ValueError("Frozen training memory hash changed")
    if status.get("plan_root") != str(args.plan_root.resolve()):
        raise ValueError("Output root belongs to another frozen plan")

    failures = 0
    for task in selected:
        episode_id = task["episode_id"]
        try:
            status["episodes"][episode_id] = online.collect(task, args, source_hash)
            save_status(status_path, status, total, source_hash)
            print(f"SKIP validated {episode_id}", flush=True)
            continue
        except (ValueError, OSError, json.JSONDecodeError):
            pass
        log_path = args.output_root / "logs" / f"{episode_id}.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        status["episodes"][episode_id] = {
            "episode_id": episode_id, "status": "running",
            "command": online.command_for(task, args), "log_path": str(log_path.resolve()),
        }
        save_status(status_path, status, total, source_hash)
        print(f"START {episode_id}; log={log_path}", flush=True)
        with log_path.open("w", encoding="utf-8") as log:
            completed = subprocess.run(online.command_for(task, args), cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=False)
        try:
            if completed.returncode != 0:
                raise ValueError(f"runner exited with status {completed.returncode}")
            entry = online.collect(task, args, source_hash)
            entry["log_path"] = str(log_path.resolve())
            status["episodes"][episode_id] = entry
            save_status(status_path, status, total, source_hash)
            print(f"DONE {episode_id} ({entry['rounds']} rounds)", flush=True)
        except (ValueError, OSError, json.JSONDecodeError) as exc:
            failures += 1
            status["episodes"][episode_id] = {
                **status["episodes"].get(episode_id, {}), "episode_id": episode_id,
                "status": "failed", "error": str(exc), "returncode": completed.returncode,
                "log_path": str(log_path.resolve()),
            }
            save_status(status_path, status, total, source_hash)
            print(f"FAILED {episode_id}: {exc}", flush=True)
    print(f"Online {args.split}: {status['completed']}/{total} completed, {status['failed']} failed, {status['pending']} pending", flush=True)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
