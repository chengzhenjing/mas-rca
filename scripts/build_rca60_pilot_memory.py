#!/usr/bin/env python3
"""Build a model-specific RCA60 memory snapshot using only the frozen g001 pilot."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scenario_augmentation.rca60.evaluation import (  # noqa: E402
    DEVELOPMENT_GROUPS, PILOT_GROUPS, VALIDATION_GROUPS, expand_groups,
)

PLAN = ROOT / "scenario_augmentation/rca60/generated/plan.yaml"
PILOT_CASES = tuple(row["episode_id"] for row in expand_groups(PLAN, PILOT_GROUPS))
EVALUATION_CASES = {
    row["episode_id"]
    for groups in (DEVELOPMENT_GROUPS, VALIDATION_GROUPS)
    for row in expand_groups(PLAN, groups)
}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def command_for(case: str, args) -> list[str]:
    if case not in PILOT_CASES or case in EVALUATION_CASES:
        raise ValueError(f"RCA60 memory source is outside the frozen pilot: {case}")
    return [
        str(args.python), "-m", "paper_experiments.run", "--method", "ours",
        "--provider", "qwen", "--model", args.model, "--ablation", "full",
        "--classification", "observability", "--episode-id", case, "--plan", str(PLAN),
        "--max-team-size", "3", "--max-rounds", "3", "--max-steps", str(args.max_steps),
        "--repeats", "1", "--force-rounds", "--output-root", str(args.output_root),
    ]


def artifact_paths(case: str, args) -> dict[str, Path]:
    candidates = list((args.output_root / case).glob(
        f"*/rca60-{case}-analysis/repeat1/result.json",
    ))
    if not candidates:
        raise ValueError(f"No result artifact for {case}")
    result = max(candidates, key=lambda path: path.stat().st_mtime)
    run_root = result.parents[2]
    folder = result.parent
    return {
        "result": result,
        "trace": folder / "trace.json",
        "answers": folder / "round_answers.json",
        "memory": run_root / "_memory" / folder.parent.name / "repeat1" / "memory.json",
    }


def collect(case: str, args) -> dict:
    if case not in PILOT_CASES or case in EVALUATION_CASES:
        raise ValueError(f"Evaluation leakage detected in memory source: {case}")
    paths = artifact_paths(case, args)
    for name, path in paths.items():
        if not path.is_file():
            raise ValueError(f"Missing {name}: {path}")
    result, trace, answers, records = (load(paths[name]) for name in ("result", "trace", "answers", "memory"))
    errors = []
    if result.get("error") is not None:
        errors.append(f"result error: {result['error']}")
    if result.get("model") != args.model or trace.get("model") != args.model or answers.get("model") != args.model:
        errors.append("model mismatch")
    if result.get("episode_id") != case or answers.get("episode_id") != case:
        errors.append("episode identity mismatch")
    if result.get("temperature") != 0:
        errors.append("result temperature must be zero")
    if not all(call.get("temperature") == 0 for call in trace.get("llm_calls", [])):
        errors.append("an LLM call did not use temperature zero")
    if result.get("rounds") != 3 or trace.get("round_count") != 3 or len(trace.get("rounds", [])) != 3:
        errors.append("exactly three rounds are required")
    if not (result.get("config") or {}).get("force_rounds") or not trace.get("force_rounds"):
        errors.append("force_rounds is not enabled")
    if not answers.get("complete") or not answers.get("force_rounds"):
        errors.append("round answers are incomplete or not forced")
    if [item.get("round") for item in answers.get("rounds", [])] != [1, 2, 3]:
        errors.append("round answers must be numbered 1, 2, 3")
    if not isinstance(records, list) or len(records) != 1 or records[0].get("schema_version") != 2:
        errors.append("isolated memory must contain exactly one schema-2 record")
    if errors:
        raise ValueError("; ".join(errors))
    if result.get("memory_record") != records[0].get("id"):
        raise ValueError("result memory record does not match isolated memory")
    return {
        "episode_id": case, "status": "completed", "error": None,
        "result_path": str(paths["result"].resolve()),
        "trace_path": str(paths["trace"].resolve()),
        "round_answers_path": str(paths["answers"].resolve()),
        "source_memory_path": str(paths["memory"].resolve()),
        "result_sha256": sha256(paths["result"]), "trace_sha256": sha256(paths["trace"]),
        "round_answers_sha256": sha256(paths["answers"]),
        "source_memory_sha256": sha256(paths["memory"]), "updated_at": utc_now(),
    }


def save_status(args, status: dict) -> None:
    values = list(status["episodes"].values())
    status["completed"] = sum(item.get("status") == "completed" for item in values)
    status["failed"] = sum(item.get("status") == "failed" for item in values)
    status["pending"] = len(PILOT_CASES) - status["completed"] - status["failed"]
    status["updated_at"] = utc_now()
    write(args.snapshot / "status.json", status)


def freeze_snapshot(args, status: dict) -> None:
    entries = [status["episodes"][case] for case in PILOT_CASES
               if status["episodes"].get(case, {}).get("status") == "completed"]
    if any(entry["episode_id"] not in PILOT_CASES or entry["episode_id"] in EVALUATION_CASES for entry in entries):
        raise ValueError("Refusing to freeze evaluation data into pilot memory")
    records = []
    for entry in entries:
        source = load(Path(entry["source_memory_path"]))
        if len(source) != 1 or sha256(Path(entry["source_memory_path"])) != entry["source_memory_sha256"]:
            raise ValueError(f"Memory source changed after validation: {entry['episode_id']}")
        record = dict(source[0])
        source_round_id = record["round_id"]
        unique = f"{args.model}:rca60-g001:{entry['episode_id']}:{source_round_id}"
        record.update(
            id=unique, round_id=unique, source_round_id=source_round_id,
            episode_id=entry["episode_id"], model=args.model,
            source_result_path=entry["result_path"], source_trace_sha256=entry["trace_sha256"],
            source_round_answers_path=entry["round_answers_path"],
            source_round_answers_sha256=entry["round_answers_sha256"], round_answer_count=3,
        )
        records.append(record)
    write(args.snapshot / "memory.json", records)
    write(args.snapshot / "manifest.json", {
        "schema_version": 1, "model": args.model, "provider": "qwen",
        "snapshot": args.snapshot.name, "source_groups": list(PILOT_GROUPS),
        "source_episodes": list(PILOT_CASES), "excluded_evaluation_episodes": sorted(EVALUATION_CASES),
        "expected_episode_count": len(PILOT_CASES), "record_count": len(records),
        "complete": len(records) == len(PILOT_CASES), "temperature": 0,
        "force_rounds": True, "rounds_per_episode": 3,
        "training_plan": {"path": str(PLAN.resolve()), "sha256": sha256(PLAN)},
        "episodes": entries, "updated_at": utc_now(),
    })


def execute(case: str, args, status: dict) -> bool:
    try:
        status["episodes"][case] = collect(case, args)
        save_status(args, status)
        freeze_snapshot(args, status)
        print(f"SKIP validated {case}", flush=True)
        return True
    except (ValueError, OSError, json.JSONDecodeError):
        pass
    log_path = args.snapshot / "logs" / f"{case}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    command = command_for(case, args)
    status["episodes"][case] = {
        "episode_id": case, "status": "running", "started_at": utc_now(),
        "command": command, "log_path": str(log_path.resolve()),
    }
    save_status(args, status)
    print(f"START {case}; log={log_path}", flush=True)
    environment = os.environ.copy()
    environment["RCA60_LLM_TEMPERATURE"] = "0"
    with log_path.open("w", encoding="utf-8") as log:
        completed = subprocess.run(
            command, cwd=ROOT, env=environment, stdout=log, stderr=subprocess.STDOUT, check=False,
        )
    try:
        if completed.returncode != 0:
            raise ValueError(f"runner exited with status {completed.returncode}")
        status["episodes"][case] = {**collect(case, args), "log_path": str(log_path.resolve())}
        save_status(args, status)
        freeze_snapshot(args, status)
        print(f"DONE {case}", flush=True)
        return True
    except (ValueError, OSError, json.JSONDecodeError) as exc:
        status["episodes"][case] = {
            **status["episodes"].get(case, {}), "episode_id": case,
            "status": "failed", "error": str(exc), "returncode": completed.returncode,
            "log_path": str(log_path.resolve()), "updated_at": utc_now(),
        }
        save_status(args, status)
        freeze_snapshot(args, status)
        print(f"FAILED {case}: {exc}", flush=True)
        return False


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="qwen3.7-plus")
    parser.add_argument("--python", type=Path, default=ROOT / "venv/bin/python")
    parser.add_argument("--max-steps", type=int, default=6)
    parser.add_argument("--output-root", type=Path,
                        default=ROOT / "results/rca60_g001_qwen37plus_temp0_memory_v1")
    parser.add_argument("--snapshot", type=Path,
                        default=ROOT / "memory_snapshots/qwen3.7-plus_rca60_g001_forced3_temp0_v1")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.max_steps < 2:
        parser.error("--max-steps must be >= 2")
    if not args.python.is_file():
        parser.error(f"Python executable not found: {args.python}")
    return args


def main() -> int:
    args = parse_args()
    if args.dry_run:
        print(json.dumps({
            "model": args.model, "temperature": 0, "source_groups": list(PILOT_GROUPS),
            "cases": list(PILOT_CASES), "excluded_evaluation_count": len(EVALUATION_CASES),
            "snapshot": str(args.snapshot),
            "commands": [{"case": case, "command": command_for(case, args)} for case in PILOT_CASES],
        }, ensure_ascii=False, indent=2))
        return 0
    status = {"model": args.model, "temperature": 0, "source_groups": list(PILOT_GROUPS), "episodes": {}}
    if (args.snapshot / "status.json").exists():
        previous = load(args.snapshot / "status.json")
        if previous.get("model") != args.model or previous.get("source_groups") != list(PILOT_GROUPS):
            raise ValueError("Existing memory status belongs to another configuration")
        status = previous
    for case in PILOT_CASES:
        execute(case, args, status)
    complete = all(status["episodes"].get(case, {}).get("status") == "completed" for case in PILOT_CASES)
    print(f"FINISHED: {status['completed']}/{len(PILOT_CASES)} validated memory records", flush=True)
    return 0 if complete else 1


if __name__ == "__main__":
    raise SystemExit(main())
