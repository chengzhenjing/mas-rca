#!/usr/bin/env python3
"""Build isolated, model-specific memory snapshots from the frozen training split."""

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
TRAIN = (
    ROOT / "aiopslab" / "data" / "results" / "paper_experiments"
    / "extended_round_traces" / "plan_snapshot" / "train"
)
DEFAULT_MODELS = ["qwen3.8-flash", "qwen3.8-max"]
DEFAULT_OUTPUT = ROOT / "aiopslab" / "data" / "results" / "paper_experiments" / "memory_build"
DEFAULT_SNAPSHOTS = ROOT / "memory_snapshots"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def training_tasks(model: str) -> list[dict]:
    tasks = []
    for fault_count, filename in ((1, "single_fault_plan.yaml"), (2, "double_fault_plan.yaml")):
        plan = TRAIN / filename
        document = yaml.safe_load(plan.read_text(encoding="utf-8"))
        for row in document["episodes"]:
            tasks.append({
                "model": model, "episode_id": row["episode_id"], "repeat": row["repeat"],
                "fault_count": fault_count, "plan": plan,
            })
    if len(tasks) != 85 or len({task["episode_id"] for task in tasks}) != 85:
        raise ValueError(f"Expected 85 unique training episodes, found {len(tasks)}")
    if sum(task["fault_count"] == 1 for task in tasks) != 81:
        raise ValueError("Expected 81 single-fault and 4 double-fault training episodes")
    return tasks


def command_for(task: dict, args) -> list[str]:
    return [
        str(args.python), "-m", "paper_experiments.run", "--method", "ours",
        "--provider", "qwen", "--model", task["model"],
        "--episode-id", task["episode_id"], "--plan", str(task["plan"]),
        "--max-rounds", "3", "--max-steps", str(args.max_steps), "--repeats", "1",
        "--force-rounds", "--output-root", str(args.output_root / task["model"]),
    ]


def artifact_paths(task: dict, args) -> dict:
    episode_root = args.output_root / task["model"] / task["episode_id"]
    candidates = sorted(
        (path for path in episode_root.glob("*") if path.is_dir()),
        key=lambda path: path.stat().st_mtime,
    )
    for run_root in reversed(candidates):
        matches = list(run_root.glob(f"*/repeat{task['repeat']}/result.json"))
        if len(matches) == 1:
            result = matches[0]
            folder = result.parent
            memory = run_root / "_memory" / result.parent.parent.name / f"repeat{task['repeat']}" / "memory.json"
            return {
                "run_root": run_root, "folder": folder, "result": result,
                "trace": folder / "trace.json", "answers": folder / "round_answers.json",
                "memory": memory,
            }
    raise ValueError("No unique result folder found for the training episode")


def collect_valid_artifacts(task: dict, args) -> dict:
    paths = artifact_paths(task, args)
    for key in ("result", "trace", "answers", "memory"):
        if not paths[key].is_file():
            raise ValueError(f"Missing {key}: {paths[key]}")
    result = load_json(paths["result"])
    trace = load_json(paths["trace"])
    answers = load_json(paths["answers"])
    records = load_json(paths["memory"])
    errors = []
    if result.get("error") is not None:
        errors.append(f"result error: {result.get('error')}")
    if result.get("model") != task["model"] or trace.get("model") != task["model"]:
        errors.append("result/trace model mismatch")
    if answers.get("model") != task["model"]:
        errors.append("round-answer model mismatch")
    if result.get("episode_id") != task["episode_id"] or answers.get("episode_id") != task["episode_id"]:
        errors.append("episode identity mismatch")
    if result.get("rounds") != 3 or trace.get("round_count") != 3 or len(trace.get("rounds", [])) != 3:
        errors.append("result/trace does not contain exactly three rounds")
    if not (result.get("config") or {}).get("force_rounds") or not trace.get("force_rounds"):
        errors.append("force_rounds was not enabled")
    if not answers.get("complete") or not answers.get("force_rounds"):
        errors.append("round answers are incomplete or not forced")
    answer_rounds = answers.get("rounds") or []
    if [item.get("round") for item in answer_rounds] != [1, 2, 3]:
        errors.append("round answers must be numbered 1, 2, 3")
    if any(not isinstance(item.get("answer"), dict) for item in answer_rounds):
        errors.append("every round needs a top-1 answer")
    if any(not isinstance(item.get("root_cause_answers"), list) for item in answer_rounds):
        errors.append("every round needs a root-cause answer list")
    if not isinstance(records, list) or len(records) != 1 or records[0].get("schema_version") != 2:
        errors.append("isolated per-case memory must contain exactly one schema-2 record")
    if errors:
        raise ValueError("; ".join(errors))
    if result.get("memory_record") != records[0].get("id"):
        raise ValueError("result memory_record does not match the isolated memory record")
    return {
        "episode_id": task["episode_id"], "repeat": task["repeat"],
        "fault_count": task["fault_count"], "status": "completed", "error": None,
        "result_path": str(paths["result"].resolve()), "trace_path": str(paths["trace"].resolve()),
        "round_answers_path": str(paths["answers"].resolve()),
        "source_memory_path": str(paths["memory"].resolve()),
        "result_sha256": sha256(paths["result"]), "trace_sha256": sha256(paths["trace"]),
        "round_answers_sha256": sha256(paths["answers"]), "source_memory_sha256": sha256(paths["memory"]),
        "round_answer_count": 3, "updated_at": utc_now(),
    }


def status_file(snapshot: Path) -> Path:
    return snapshot / "status.json"


def rebuild_snapshot(task: dict, args, status: dict) -> None:
    snapshot = args.snapshot_root / f"{task['model']}_train85_v1"
    ordered = training_tasks(task["model"])
    entries = []
    records = []
    for item in ordered:
        entry = status["episodes"].get(item["episode_id"])
        if not entry or entry.get("status") != "completed":
            continue
        source_records = load_json(Path(entry["source_memory_path"]))
        if len(source_records) != 1:
            raise ValueError(f"Completed source memory changed: {item['episode_id']}")
        record = dict(source_records[0])
        source_round_id = record["round_id"]
        unique = f"{task['model']}:{item['episode_id']}:{source_round_id}"
        record.update(
            id=unique, round_id=unique, source_round_id=source_round_id,
            episode_id=item["episode_id"], model=task["model"],
            source_result_path=entry["result_path"], source_trace_sha256=entry["trace_sha256"],
            source_round_answers_path=entry["round_answers_path"],
            source_round_answers_sha256=entry["round_answers_sha256"], round_answer_count=3,
        )
        records.append(record)
        entries.append(entry)
    write_json(snapshot / "memory.json", records)
    manifest = {
        "schema_version": 1, "model": task["model"], "provider": "qwen",
        "snapshot": snapshot.name, "expected_episode_count": 85,
        "record_count": len(records), "complete": len(records) == 85,
        "force_rounds": True, "rounds_per_episode": 3,
        "training_plans": [
            {"path": str(path.resolve()), "sha256": sha256(path)}
            for path in (TRAIN / "single_fault_plan.yaml", TRAIN / "double_fault_plan.yaml")
        ],
        "episodes": entries, "updated_at": utc_now(),
    }
    write_json(snapshot / "manifest.json", manifest)


def save_status(snapshot: Path, status: dict) -> None:
    values = list(status["episodes"].values())
    status["completed"] = sum(item.get("status") == "completed" for item in values)
    status["failed"] = sum(item.get("status") == "failed" for item in values)
    status["pending"] = 85 - status["completed"] - status["failed"]
    status["updated_at"] = utc_now()
    write_json(status_file(snapshot), status)


def execute_task(task: dict, args, snapshot: Path, status: dict) -> bool:
    episode_id = task["episode_id"]
    try:
        entry = collect_valid_artifacts(task, args)
        status["episodes"][episode_id] = entry
        save_status(snapshot, status)
        rebuild_snapshot(task, args, status)
        print(f"SKIP validated {task['model']} {episode_id} (3 rounds)", flush=True)
        return True
    except (ValueError, OSError, json.JSONDecodeError):
        pass

    log_path = snapshot / "logs" / f"{episode_id}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    status["episodes"][episode_id] = {
        "episode_id": episode_id, "status": "running", "started_at": utc_now(),
        "command": command_for(task, args), "log_path": str(log_path.resolve()),
    }
    save_status(snapshot, status)
    print(f"START {task['model']} {episode_id}; log={log_path}", flush=True)
    with log_path.open("w", encoding="utf-8") as log:
        completed = subprocess.run(
            command_for(task, args), cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
            check=False,
        )
    try:
        if completed.returncode != 0:
            raise ValueError(f"runner exited with status {completed.returncode}")
        entry = collect_valid_artifacts(task, args)
        entry["log_path"] = str(log_path.resolve())
        status["episodes"][episode_id] = entry
        save_status(snapshot, status)
        rebuild_snapshot(task, args, status)
        print(f"DONE {task['model']} {episode_id} (3 rounds)", flush=True)
        return True
    except (ValueError, OSError, json.JSONDecodeError) as exc:
        status["episodes"][episode_id] = {
            **status["episodes"].get(episode_id, {}), "episode_id": episode_id,
            "status": "failed", "error": str(exc), "returncode": completed.returncode,
            "log_path": str(log_path.resolve()), "updated_at": utc_now(),
        }
        save_status(snapshot, status)
        rebuild_snapshot(task, args, status)
        print(f"FAILED {task['model']} {episode_id}: {exc}", flush=True)
        return False


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", choices=DEFAULT_MODELS, default=DEFAULT_MODELS)
    parser.add_argument("--episode-id", help="Run only this training episode (for a real smoke test)")
    parser.add_argument("--dry-run", action="store_true", help="Validate and print all jobs without model calls")
    parser.add_argument("--python", type=Path, default=ROOT / "venv" / "bin" / "python")
    parser.add_argument("--max-steps", type=int, default=6)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--snapshot-root", type=Path, default=DEFAULT_SNAPSHOTS)
    args = parser.parse_args()
    if args.max_steps < 2:
        parser.error("--max-steps must be >= 2")
    if not args.python.is_file():
        parser.error(f"Python executable not found: {args.python}")
    return args


def main() -> int:
    args = parse_args()
    all_tasks = [(model, task) for model in args.models for task in training_tasks(model)]
    if args.episode_id:
        all_tasks = [(model, task) for model, task in all_tasks if task["episode_id"] == args.episode_id]
        if len(all_tasks) != len(args.models):
            raise ValueError("--episode-id must exist in the training split for every requested model")
    plan = [{
        "model": model, "episode_id": task["episode_id"], "plan": str(task["plan"]),
        "snapshot": str((args.snapshot_root / f"{model}_train85_v1").resolve()),
        "command": command_for(task, args),
    } for model, task in all_tasks]
    if args.dry_run:
        print(json.dumps({
            "job_count": len(plan), "model_counts": {model: sum(task["model"] == model for _, task in all_tasks) for model in args.models},
            "jobs": plan,
        }, ensure_ascii=False, indent=2))
        return 0
    failures = 0
    for model, task in all_tasks:
        snapshot = args.snapshot_root / f"{model}_train85_v1"
        path = status_file(snapshot)
        status = load_json(path) if path.exists() else {
            "model": model, "expected_episode_count": 85, "episodes": {},
        }
        if status.get("model") != model:
            raise ValueError(f"Snapshot model mismatch: {path}")
        if not execute_task(task, args, snapshot, status):
            failures += 1
    print(f"Build pass finished: {len(all_tasks) - failures} completed, {failures} failed", flush=True)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
