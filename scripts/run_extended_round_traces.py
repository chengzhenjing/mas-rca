#!/usr/bin/env python3
"""Collect independent forced-N-round train or validation trajectories sequentially."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from scripts.run_validation_memory_replay import SNAPSHOT, artifact_paths, load_json, sha256


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def tasks(split: str, plan_root: Path | None = None, expected_cases: int | None = None) -> list[dict]:
    expected = expected_cases if expected_cases is not None else (85 if split == "train" else 28)
    rows = []
    for fault_count, filename in ((1, "single_fault_plan.yaml"), (2, "double_fault_plan.yaml")):
        plan = (plan_root or ROOT / "scenario_augmentation" / "splits" / split) / filename
        document = yaml.safe_load(plan.read_text(encoding="utf-8"))
        for episode in document["episodes"]:
            rows.append({
                "episode_id": episode["episode_id"], "repeat": episode["repeat"],
                "fault_count": fault_count, "plan": plan,
            })
    if len(rows) != expected or len({row["episode_id"] for row in rows}) != expected:
        raise ValueError(f"Expected {expected} unique {split} episodes, found {len(rows)}")
    return rows


def command_for(task: dict, args) -> list[str]:
    command = [
        str(args.python), "-m", "paper_experiments.run", "--method", "ours",
        "--provider", "qwen", "--model", "qwen3.8-flash",
        "--episode-id", task["episode_id"], "--plan", str(task["plan"]),
        "--max-rounds", str(args.trace_rounds), "--max-steps", "6", "--repeats", "1", "--force-rounds",
        "--output-root", str(args.output_root),
    ]
    if args.split == "validation":
        command.extend(["--memory-snapshot", str(SNAPSHOT)])
    return command


def collect(task: dict, args, source_hash: str) -> dict:
    if sha256(SNAPSHOT / "memory.json") != source_hash:
        raise ValueError("Frozen training snapshot changed during extended trace collection")
    paths = artifact_paths(task, args)
    for key in ("result", "trace", "answers", "memory"):
        if not paths[key].is_file():
            raise ValueError(f"Missing {key}: {paths[key]}")
    result, trace, answers = (load_json(paths[key]) for key in ("result", "trace", "answers"))
    expected_rounds = list(range(1, args.trace_rounds + 1))
    if result.get("error") is not None:
        raise ValueError(f"Result error: {result['error']}")
    if result.get("model") != "qwen3.8-flash" or trace.get("model") != "qwen3.8-flash" or answers.get("model") != "qwen3.8-flash":
        raise ValueError("Model mismatch")
    if result.get("episode_id") != task["episode_id"] or answers.get("episode_id") != task["episode_id"]:
        raise ValueError("Episode identity mismatch")
    if result.get("rounds") != args.trace_rounds or trace.get("round_count") != args.trace_rounds or len(trace.get("rounds", [])) != args.trace_rounds:
        raise ValueError(f"Not exactly {args.trace_rounds} rounds")
    if result["config"].get("max_rounds") != args.trace_rounds or not result["config"].get("force_rounds"):
        raise ValueError("Result configuration mismatch")
    if not trace.get("force_rounds") or not answers.get("force_rounds") or not answers.get("complete"):
        raise ValueError("Forced-round answer status mismatch")
    if [row.get("round") for row in answers.get("rounds", [])] != expected_rounds:
        raise ValueError("Incomplete or misnumbered round answers")
    memory = load_json(paths["memory"])
    expected_memory = 86 if args.split == "validation" else 1
    if len(memory) != expected_memory:
        raise ValueError(f"Expected {expected_memory} per-case memory records, found {len(memory)}")
    if args.split == "validation":
        source_ids = {row["id"] for row in load_json(SNAPSHOT / "memory.json")}
        if not source_ids.issubset({row["id"] for row in memory}):
            raise ValueError("Validation memory copy lacks frozen training records")
    return {
        "episode_id": task["episode_id"], "repeat": task["repeat"],
        "fault_count": task["fault_count"], "status": "completed", "error": None,
        "result_path": str(paths["result"].resolve()), "trace_path": str(paths["trace"].resolve()),
        "round_answers_path": str(paths["answers"].resolve()), "memory_path": str(paths["memory"].resolve()),
        "result_sha256": sha256(paths["result"]), "trace_sha256": sha256(paths["trace"]),
        "round_answers_sha256": sha256(paths["answers"]), "source_memory_sha256": source_hash,
        "round_answer_count": args.trace_rounds, "updated_at": utc_now(),
    }


def save_status(path: Path, status: dict, total: int, source_hash: str) -> None:
    values = list(status["episodes"].values())
    status["completed"] = sum(row.get("status") == "completed" for row in values)
    status["failed"] = sum(row.get("status") == "failed" for row in values)
    status["pending"] = total - status["completed"] - status["failed"]
    status["source_memory_sha256_after"] = sha256(SNAPSHOT / "memory.json")
    if status["source_memory_sha256_after"] != source_hash:
        raise ValueError("Frozen training snapshot hash changed")
    status["updated_at"] = utc_now()
    write_json(path, status)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", required=True, choices=["train", "validation"])
    parser.add_argument("--trace-rounds", type=int, default=5)
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--python", type=Path, default=ROOT / "venv" / "bin" / "python")
    parser.add_argument("--plan-root", type=Path, help="Frozen directory containing single_fault_plan.yaml and double_fault_plan.yaml")
    parser.add_argument("--expected-cases", type=int, help="Override the expected episode count for an explicitly supplied latest split")
    parser.add_argument("--episode-id")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.trace_rounds != 5:
        parser.error("This extension runner requires --trace-rounds 5")
    if args.expected_cases is not None and args.expected_cases <= 0:
        parser.error("--expected-cases must be positive")
    selected = tasks(args.split, args.plan_root, args.expected_cases)
    total = len(selected)
    if args.episode_id:
        selected = [row for row in selected if row["episode_id"] == args.episode_id]
        if len(selected) != 1:
            parser.error("Unknown episode for the selected split")
    if args.dry_run:
        print(json.dumps({"jobs": [{"episode_id": row["episode_id"], "command": command_for(row, args)} for row in selected]}, ensure_ascii=False, indent=2))
        return 0
    source_hash = sha256(SNAPSHOT / "memory.json")
    status_path = args.output_root / "status.json"
    status = load_json(status_path) if status_path.exists() else {
        "schema_version": 1, "split": args.split, "mode": "extended_forced_round_traces",
        "model": "qwen3.8-flash", "force_rounds": True, "rounds_per_episode": args.trace_rounds,
        "memory_snapshot": str(SNAPSHOT) if args.split == "validation" else None,
        "source_memory_sha256_before": source_hash, "episodes": {},
    }
    if status.get("rounds_per_episode") != args.trace_rounds or status.get("split") != args.split:
        raise ValueError("Output root belongs to another split or trace length")
    if status.get("source_memory_sha256_before") != source_hash:
        raise ValueError("Frozen training snapshot differs from collection start")
    failures = 0
    for task in selected:
        episode_id = task["episode_id"]
        try:
            status["episodes"][episode_id] = collect(task, args, source_hash)
            save_status(status_path, status, total, source_hash)
            print(f"SKIP validated {episode_id}", flush=True)
            continue
        except (ValueError, OSError, json.JSONDecodeError):
            pass
        log_path = args.output_root / "logs" / f"{episode_id}.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        status["episodes"][episode_id] = {
            "episode_id": episode_id, "status": "running", "started_at": utc_now(),
            "command": command_for(task, args), "log_path": str(log_path.resolve()),
        }
        save_status(status_path, status, total, source_hash)
        print(f"START {episode_id}; log={log_path}", flush=True)
        with log_path.open("w", encoding="utf-8") as log:
            completed = subprocess.run(command_for(task, args), cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=False)
        try:
            if completed.returncode != 0:
                raise ValueError(f"runner exited with status {completed.returncode}")
            entry = collect(task, args, source_hash)
            entry["log_path"] = str(log_path.resolve())
            status["episodes"][episode_id] = entry
            save_status(status_path, status, total, source_hash)
            print(f"DONE {episode_id} ({args.trace_rounds} rounds)", flush=True)
        except (ValueError, OSError, json.JSONDecodeError) as exc:
            failures += 1
            status["episodes"][episode_id] = {
                **status["episodes"].get(episode_id, {}), "episode_id": episode_id,
                "status": "failed", "error": str(exc), "returncode": completed.returncode,
                "log_path": str(log_path.resolve()), "updated_at": utc_now(),
            }
            save_status(status_path, status, total, source_hash)
            print(f"FAILED {episode_id}: {exc}", flush=True)
    print(f"Extended {args.split} pass: {status['completed']}/{total} completed, {status['failed']} failed, {status['pending']} pending", flush=True)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
