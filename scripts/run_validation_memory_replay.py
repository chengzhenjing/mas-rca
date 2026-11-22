#!/usr/bin/env python3
"""Sequentially collect forced-three-round validation traces with frozen shared memory."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
VALIDATION = ROOT / "scenario_augmentation" / "splits" / "validation"
SNAPSHOT = ROOT / "memory_snapshots" / "qwen3.8-flash_train85_v1"
DEFAULT_OUTPUT = (
    ROOT / "aiopslab" / "data" / "results" / "paper_experiments"
    / "validation_memory_replay" / "qwen3.8-flash"
)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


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


def tasks() -> list[dict]:
    rows = []
    for fault_count, filename in ((1, "single_fault_plan.yaml"), (2, "double_fault_plan.yaml")):
        plan = VALIDATION / filename
        document = yaml.safe_load(plan.read_text(encoding="utf-8"))
        for episode in document["episodes"]:
            rows.append({
                "episode_id": episode["episode_id"], "repeat": episode["repeat"],
                "fault_count": fault_count, "plan": plan,
            })
    if len(rows) != 28 or len({row["episode_id"] for row in rows}) != 28:
        raise ValueError("Expected exactly 28 unique validation episodes")
    return rows


def command_for(task: dict, args) -> list[str]:
    return [
        str(args.python), "-m", "paper_experiments.run", "--method", "ours",
        "--provider", "qwen", "--model", "qwen3.8-flash",
        "--episode-id", task["episode_id"], "--plan", str(task["plan"]),
        "--max-rounds", "3", "--max-steps", "6", "--repeats", "1", "--force-rounds",
        "--memory-snapshot", str(SNAPSHOT), "--output-root", str(args.output_root),
    ]


def artifact_paths(task: dict, args) -> dict:
    episode_root = args.output_root / task["episode_id"]
    candidates = sorted((path for path in episode_root.glob("*") if path.is_dir()), key=lambda path: path.stat().st_mtime)
    for run_root in reversed(candidates):
        matches = list(run_root.glob(f"*/repeat{task['repeat']}/result.json"))
        if len(matches) == 1:
            result = matches[0]
            memory = run_root / "_memory" / result.parent.parent.name / f"repeat{task['repeat']}" / "memory.json"
            return {
                "run_root": run_root, "folder": result.parent, "result": result,
                "trace": result.parent / "trace.json", "answers": result.parent / "round_answers.json",
                "memory": memory,
            }
    raise ValueError("No unique validation result folder found")


def collect(task: dict, args, source_hash: str) -> dict:
    if sha256(SNAPSHOT / "memory.json") != source_hash:
        raise ValueError("Frozen training memory changed during validation")
    paths = artifact_paths(task, args)
    for key in ("result", "trace", "answers", "memory"):
        if not paths[key].is_file():
            raise ValueError(f"Missing {key}: {paths[key]}")
    result, trace, answers = (load_json(paths[key]) for key in ("result", "trace", "answers"))
    if result.get("error") is not None:
        raise ValueError(f"Result error: {result['error']}")
    if result.get("model") != "qwen3.8-flash" or trace.get("model") != "qwen3.8-flash" or answers.get("model") != "qwen3.8-flash":
        raise ValueError("Model mismatch")
    if result.get("episode_id") != task["episode_id"] or answers.get("episode_id") != task["episode_id"]:
        raise ValueError("Episode identity mismatch")
    if result.get("rounds") != 3 or trace.get("round_count") != 3 or len(trace.get("rounds", [])) != 3:
        raise ValueError("Not exactly three rounds")
    if not result["config"].get("force_rounds") or not trace.get("force_rounds") or not answers.get("force_rounds"):
        raise ValueError("force_rounds was not enabled")
    if not answers.get("complete") or [row.get("round") for row in answers.get("rounds", [])] != [1, 2, 3]:
        raise ValueError("Incomplete round answers")
    memory = load_json(paths["memory"])
    if len(memory) != 86:
        raise ValueError(f"Expected 85 frozen records plus one validation record, found {len(memory)}")
    source_ids = {row["id"] for row in load_json(SNAPSHOT / "memory.json")}
    if not source_ids.issubset({row["id"] for row in memory}):
        raise ValueError("Per-case memory copy does not contain all frozen training records")
    return {
        "episode_id": task["episode_id"], "repeat": task["repeat"],
        "fault_count": task["fault_count"], "status": "completed", "error": None,
        "result_path": str(paths["result"].resolve()), "trace_path": str(paths["trace"].resolve()),
        "round_answers_path": str(paths["answers"].resolve()), "memory_path": str(paths["memory"].resolve()),
        "result_sha256": sha256(paths["result"]), "trace_sha256": sha256(paths["trace"]),
        "round_answers_sha256": sha256(paths["answers"]), "source_memory_sha256": source_hash,
        "updated_at": utc_now(),
    }


def save_status(path: Path, status: dict) -> None:
    values = list(status["episodes"].values())
    status["completed"] = sum(row.get("status") == "completed" for row in values)
    status["failed"] = sum(row.get("status") == "failed" for row in values)
    status["pending"] = 28 - status["completed"] - status["failed"]
    status["source_memory_sha256_after"] = sha256(SNAPSHOT / "memory.json")
    status["updated_at"] = utc_now()
    write_json(path, status)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--python", type=Path, default=ROOT / "venv" / "bin" / "python")
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--episode-id", help="Run one validation episode as a real smoke test")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    selected = tasks()
    if args.episode_id:
        selected = [row for row in selected if row["episode_id"] == args.episode_id]
        if len(selected) != 1:
            parser.error("Unknown validation episode")
    if args.dry_run:
        print(json.dumps({"jobs": [{"episode_id": row["episode_id"], "command": command_for(row, args)} for row in selected]}, ensure_ascii=False, indent=2))
        return 0
    status_path = args.output_root / "status.json"
    source_hash = sha256(SNAPSHOT / "memory.json")
    status = load_json(status_path) if status_path.exists() else {
        "schema_version": 1, "split": "validation", "model": "qwen3.8-flash",
        "memory_snapshot": str(SNAPSHOT), "source_memory_sha256_before": source_hash,
        "force_rounds": True, "rounds_per_episode": 3, "episodes": {},
    }
    if status.get("source_memory_sha256_before") != source_hash:
        raise ValueError("Training memory hash differs from the hash at validation start")
    failures = 0
    for task in selected:
        episode_id = task["episode_id"]
        try:
            entry = collect(task, args, source_hash)
            status["episodes"][episode_id] = entry
            save_status(status_path, status)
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
            print(f"DONE {episode_id} (3 rounds)", flush=True)
        except (ValueError, OSError, json.JSONDecodeError) as exc:
            failures += 1
            status["episodes"][episode_id] = {
                **status["episodes"].get(episode_id, {}), "episode_id": episode_id,
                "status": "failed", "error": str(exc), "returncode": completed.returncode,
                "log_path": str(log_path.resolve()), "updated_at": utc_now(),
            }
            save_status(status_path, status)
            print(f"FAILED {episode_id}: {exc}", flush=True)
    if status["source_memory_sha256_after"] != source_hash:
        raise ValueError("Frozen source memory changed")
    print(f"Validation pass finished: {status['completed']}/28 completed, {status['failed']} failed, {status['pending']} pending", flush=True)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
