#!/usr/bin/env python3
"""Collect five forced rounds on the original 13 cases, then replay stopping offline."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import subprocess
import sys
import shutil
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean

import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

PLAN = ROOT / "scenario_augmentation" / "native_only_plan.yaml"
DEFAULT_OUTPUT = (
    ROOT / "aiopslab" / "data" / "results" / "paper_experiments"
    / "original13_memory_training" / "qwen3.8-flash"
)
DEFAULT_SNAPSHOT = ROOT / "memory_snapshots" / "qwen3.8-flash_original13_forced5_v1"
TEST_PLAN = ROOT / "scenario_augmentation" / "paired_cases" / "selected_test_plan.yaml"
MODEL = "qwen3.8-flash"
TRACE_ROUNDS = 5
ROUND_GRID = [1, 2, 3, 4, 5]
EPSILON_GRID = [0.025, 0.05, 0.075, 0.10, 0.15]
DEFAULT = {"max_rounds": 4, "epsilon": 0.075}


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


def tasks(plan: Path = PLAN) -> list[dict]:
    document = yaml.safe_load(plan.read_text(encoding="utf-8"))
    rows = [
        {
            "episode_id": episode["episode_id"],
            "repeat": episode["repeat"],
            "case_id": episode["case_id"],
            "native_problem_id": episode["native_problem_id"],
            "plan": plan,
        }
        for episode in document["episodes"]
        if (episode.get("observability") or {}).get("name") == "full"
        and episode.get("repeat") == 1
    ]
    if len(rows) != 13 or len({row["episode_id"] for row in rows}) != 13:
        raise ValueError(f"Expected exactly 13 unique full-observability r001 episodes, found {len(rows)}")
    return rows


def command_for(task: dict, args, memory_snapshot: Path | None = None) -> list[str]:
    command = [
        str(args.python), "-m", "paper_experiments.run", "--method", "ours",
        "--provider", "qwen", "--model", MODEL,
        "--ablation", "full", "--classification", "observability",
        "--episode-id", task["episode_id"], "--plan", str(task["plan"]),
        "--max-team-size", "3", "--max-rounds", str(TRACE_ROUNDS),
        "--max-steps", "6", "--repeats", "1", "--force-rounds",
        "--output-root", str(args.output_root),
    ]
    if memory_snapshot is not None:
        command.extend(["--memory-snapshot", str(memory_snapshot)])
    return command


def artifact_paths(task: dict, output_root: Path) -> dict:
    episode_root = output_root / task["episode_id"]
    candidates = sorted(
        (path for path in episode_root.glob("*") if path.is_dir()),
        key=lambda path: path.stat().st_mtime,
    )
    for run_root in reversed(candidates):
        matches = list(run_root.glob(f"*/repeat{task['repeat']}/result.json"))
        if len(matches) == 1:
            result = matches[0]
            memory = run_root / "_memory" / result.parent.parent.name / f"repeat{task['repeat']}" / "memory.json"
            return {
                "run_root": run_root,
                "result": result,
                "trace": result.parent / "trace.json",
                "answers": result.parent / "round_answers.json",
                "memory": memory,
            }
    raise ValueError(f"No unique result folder found for {task['episode_id']}")


def is_number(value) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


def validate_documents(task: dict, result: dict, trace: dict, answers: dict) -> None:
    episode_id = task["episode_id"]
    if result.get("error") is not None or trace.get("error") is not None or answers.get("error") is not None:
        raise ValueError(f"Trajectory contains an error: {episode_id}")
    if result.get("episode_id") != episode_id or answers.get("episode_id") != episode_id:
        raise ValueError(f"Episode identity mismatch: {episode_id}")
    if any(document.get("model") != MODEL for document in (result, trace, answers)):
        raise ValueError(f"Model mismatch: {episode_id}")
    if result.get("condition") != "full" or result.get("observability_condition") != "full":
        raise ValueError(f"Ablation or observability mismatch: {episode_id}")
    config = result.get("config") or {}
    expected_config = {
        "max_rounds": TRACE_ROUNDS, "max_steps": 6, "max_team_size": 3,
        "force_rounds": True, "use_memory": True, "calibration": True,
        "stop_rule": "delta", "tau": 0.8,
    }
    if any(config.get(key) != value for key, value in expected_config.items()):
        raise ValueError(f"Fixed configuration mismatch: {episode_id}: {config}")
    if result.get("rounds") != TRACE_ROUNDS or trace.get("round_count") != TRACE_ROUNDS:
        raise ValueError(f"Not exactly five rounds: {episode_id}")
    if not trace.get("force_rounds") or not answers.get("force_rounds") or not answers.get("complete"):
        raise ValueError(f"Not a complete forced-round trajectory: {episode_id}")
    trace_rounds = trace.get("rounds") or []
    answer_rounds = answers.get("rounds") or []
    if len(trace_rounds) != TRACE_ROUNDS or [row.get("round") for row in answer_rounds] != list(range(1, 6)):
        raise ValueError(f"Incomplete or misnumbered rounds: {episode_id}")
    for answer_row, trace_row in zip(answer_rounds, trace_rounds):
        round_num = answer_row["round"]
        if trace_row.get("round") != round_num:
            raise ValueError(f"Trace/answer round mismatch: {episode_id} round {round_num}")
        answer = answer_row.get("answer") or {}
        if not answer or not is_number(answer.get("confidence")) or not 0 <= answer["confidence"] <= 1:
            raise ValueError(f"Missing valid confidence: {episode_id} round {round_num}")
        if not all(answer.get(key) for key in ("system_level", "fault_type")):
            raise ValueError(f"Incomplete answer: {episode_id} round {round_num}")
        decision = answer_row.get("decision") or {}
        if round_num < TRACE_ROUNDS and not is_number(decision.get("delta_hat")):
            raise ValueError(f"Missing numeric delta_hat: {episode_id} round {round_num}")
        if round_num == TRACE_ROUNDS and not (decision.get("action") == "stop" and decision.get("forced")):
            raise ValueError(f"Final round is not budget exhaustion: {episode_id}")
        if not is_number(trace_row.get("tool_calls")) or trace_row["tool_calls"] < 0:
            raise ValueError(f"Invalid tool cost: {episode_id} round {round_num}")


def empty_cost() -> dict:
    return {
        "llm_calls": 0, "failed_llm_calls": 0, "in_tokens": 0,
        "out_tokens": 0, "reasoning_tokens": 0, "llm_seconds": 0.0,
    }


def add_call(cost: dict, call: dict) -> None:
    usage = call.get("usage") or {}
    cost["llm_calls"] += 1
    cost["failed_llm_calls"] += int(call.get("error") is not None)
    cost["in_tokens"] += usage.get("prompt_tokens") or 0
    cost["out_tokens"] += usage.get("completion_tokens") or 0
    cost["reasoning_tokens"] += (usage.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0
    cost["llm_seconds"] += call.get("seconds") or 0.0


def split_llm_costs(calls: list[dict], round_count: int = TRACE_ROUNDS) -> dict:
    """Assign every recorded call once; team selection is a separate setup cost."""
    setup = empty_cost()
    rounds = [empty_cost() for _ in range(round_count)]
    stop_adjust = [empty_cost() for _ in range(round_count)]
    current = 0
    assessment_seen = False
    expert_roles_seen = set()
    for index, call in enumerate(calls):
        stage = call.get("stage") or ""
        if current == 0 and stage == "team_selection":
            add_call(setup, call)
            continue
        if stage.startswith("expert:"):
            role = stage.split(":", 2)[1] if stage.count(":") >= 2 else ""
            repeated_first_step = stage.endswith(":round_step1") and role in expert_roles_seen
            if current == 0 or assessment_seen or repeated_first_step:
                # With no assessment or stop call, the same expert restarting
                # at step 1 is the remaining unambiguous round boundary.
                current += 1
                assessment_seen = False
                expert_roles_seen = set()
            expert_roles_seen.add(role)
            if current > round_count:
                raise ValueError(f"LLM calls imply more than {round_count} rounds at call {index}")
        elif current == 0:
            raise ValueError(f"Unexpected pre-diagnosis LLM stage at call {index}: {stage}")
        elif stage == "workspace_assessment":
            if assessment_seen:
                raise ValueError(f"Duplicate workspace assessment before next expert round at call {index}")
            assessment_seen = True
        elif stage in {"stop_adjust", "stop_adjust:repair"}:
            # A round can skip workspace assessment; its stop decision still
            # marks the boundary before the next expert round.
            assessment_seen = True
            add_call(stop_adjust[current - 1], call)
        elif stage not in {"memory_calibration", "memory_calibration:repair", "root_cause_adjudication"}:
            raise ValueError(f"Unknown LLM stage at call {index}: {stage}")
        add_call(rounds[current - 1], call)
    if current != round_count:
        raise ValueError(f"LLM calls cover {current} rounds, expected {round_count}")
    for cost in [setup, *rounds, *stop_adjust]:
        cost["llm_seconds"] = round(cost["llm_seconds"], 6)
    return {"setup": setup, "rounds": rounds, "stop_adjust": stop_adjust}


def normalized(value) -> str:
    return str(value or "").strip().casefold()


def answer_key(answer: dict) -> tuple:
    component = answer.get("component") or {}
    return (
        normalized(component.get("namespace")), normalized(component.get("kind")),
        normalized(component.get("name")), normalized(answer.get("system_level")),
        normalized(answer.get("fault_type")),
    )


def single_correct(answer: dict, truth: dict) -> bool:
    component = answer.get("component") or {}
    expected = truth.get("component") or {}
    labels_correct = (
        normalized(answer.get("system_level")) == normalized(truth.get("system_level"))
        and normalized(answer.get("fault_type")) == normalized(truth.get("fault_type"))
    )
    if not expected:
        return bool(labels_correct)
    return bool(
        component
        and normalized(component.get("namespace")) == normalized(expected.get("namespace"))
        and normalized(component.get("kind")) == normalized(expected.get("kind"))
        and normalized(component.get("name")) == normalized(expected.get("name"))
        and labels_correct
    )


def combined_cost(setup: dict, rounds: list[dict]) -> dict:
    result = empty_cost()
    for source in [setup, *rounds]:
        for key in result:
            result[key] += source[key]
    result["llm_seconds"] = round(result["llm_seconds"], 6)
    result["tool_calls"] = sum(row["tool_calls"] for row in rounds)
    return result


def build_case(task: dict, entry: dict) -> dict:
    paths = {
        "result": Path(entry["result_path"]),
        "trace": Path(entry["trace_path"]),
        "answers": Path(entry["round_answers_path"]),
    }
    for key, path in paths.items():
        if not path.is_file():
            raise ValueError(f"Missing {key}: {path}")
        hash_key = {"answers": "round_answers_sha256"}.get(key, f"{key}_sha256")
        if entry.get(hash_key) != sha256(path):
            raise ValueError(f"Artifact hash changed or absent: {path}")
    result, trace, answers = (load_json(paths[key]) for key in ("result", "trace", "answers"))
    validate_documents(task, result, trace, answers)
    costs = split_llm_costs(trace.get("llm_calls") or [])
    rounds = []
    for answer_row, trace_row, llm_cost in zip(answers["rounds"], trace["rounds"], costs["rounds"]):
        answer = answer_row["answer"]
        decision = answer_row.get("decision") or {}
        rounds.append({
            "round": answer_row["round"], "team": answer_row.get("team") or [],
            "answer": answer, "confidence": answer["confidence"],
            "delta_hat": decision.get("delta_hat"),
            "expected_gain": decision.get("expected_gain"),
            "actual_gain": decision.get("actual_gain"),
            "decision": decision, "history_ids": answer_row.get("history_ids") or [],
            "joint_correct": single_correct(answer, result["ground_truth"]),
            "cost": {**llm_cost, "tool_calls": trace_row["tool_calls"]},
        })
    return {
        "episode_id": task["episode_id"], "case_id": task["case_id"],
        "native_problem_id": task["native_problem_id"], "repeat": task["repeat"],
        "ground_truth": result["ground_truth"], "initial_team": (trace.get("team_selection") or {}).get("roles") or [],
        "setup_cost": costs["setup"], "rounds": rounds,
        "artifacts": {
            "result_path": str(paths["result"].resolve()), "trace_path": str(paths["trace"].resolve()),
            "round_answers_path": str(paths["answers"].resolve()),
            "result_sha256": entry["result_sha256"], "trace_sha256": entry["trace_sha256"],
            "round_answers_sha256": entry["round_answers_sha256"],
        },
    }


def validated_entry(
    task: dict, args, expected_records: int,
    source_snapshot: Path | None, source_hash: str | None,
) -> dict:
    paths = artifact_paths(task, args.output_root)
    for key in ("result", "trace", "answers", "memory"):
        if not paths[key].is_file():
            raise ValueError(f"Missing {key}: {paths[key]}")
    result, trace, answers = (load_json(paths[key]) for key in ("result", "trace", "answers"))
    validate_documents(task, result, trace, answers)
    split_llm_costs(trace.get("llm_calls") or [])
    records = load_json(paths["memory"])
    if not isinstance(records, list) or len(records) != expected_records:
        raise ValueError(f"Expected {expected_records} cumulative memory records, found {len(records)}")
    # Keep only basic count/record checks; no per-case hash chain or prefix audit.
    if not records or records[-1].get("schema_version") != 2 or result.get("memory_record") != records[-1].get("id"):
        raise ValueError("Current training memory record is missing or inconsistent")
    return {
        "episode_id": task["episode_id"], "case_id": task["case_id"], "repeat": task["repeat"],
        "status": "completed", "error": None,
        "result_path": str(paths["result"].resolve()), "trace_path": str(paths["trace"].resolve()),
        "round_answers_path": str(paths["answers"].resolve()), "memory_path": str(paths["memory"].resolve()),
        "result_sha256": sha256(paths["result"]), "trace_sha256": sha256(paths["trace"]),
        "round_answers_sha256": sha256(paths["answers"]), "memory_sha256": sha256(paths["memory"]),
        "memory_record_count": len(records), "memory_record_id": records[-1]["id"],
        "source_memory_path": str(source_snapshot.resolve()) if source_snapshot else None,
        "source_memory_sha256": source_hash,
        "round_answer_count": TRACE_ROUNDS, "updated_at": utc_now(),
    }


def save_status(path: Path, status: dict, total: int = 13) -> None:
    values = list(status["episodes"].values())
    status["completed"] = sum(row.get("status") == "completed" for row in values)
    status["failed"] = sum(row.get("status") == "failed" for row in values)
    status["pending"] = total - status["completed"] - status["failed"]
    status["updated_at"] = utc_now()
    write_json(path, status)


def freeze_snapshot(all_tasks: list[dict], status: dict, args) -> dict:
    """Freeze the final 13-record memory with lightweight source provenance."""
    if status.get("completed") != 13 or status.get("failed") or status.get("pending"):
        raise ValueError("Cannot freeze an incomplete training memory")
    final_entry = status["episodes"][all_tasks[-1]["episode_id"]]
    source_path = Path(final_entry["memory_path"])
    if sha256(source_path) != final_entry["memory_sha256"]:
        raise ValueError("Final cumulative memory changed before freezing")
    source_records = load_json(source_path)
    if len(source_records) != 13:
        raise ValueError("Frozen memory requires exactly 13 records")
    records = []
    manifest_entries = []
    for task, source in zip(all_tasks, source_records):
        entry = status["episodes"][task["episode_id"]]
        original_id = source["id"]
        unique_id = f"{MODEL}:{task['episode_id']}:{original_id}"
        record = {
            **source, "id": unique_id, "round_id": unique_id, "source_round_id": original_id,
            "episode_id": task["episode_id"], "model": MODEL,
            "source_result_path": entry["result_path"], "source_trace_sha256": entry["trace_sha256"],
            "source_round_answers_path": entry["round_answers_path"],
            "source_round_answers_sha256": entry["round_answers_sha256"], "round_answer_count": TRACE_ROUNDS,
        }
        records.append(record)
        manifest_entries.append(entry)
    manifest = {
        "schema_version": 1, "snapshot": args.snapshot.name, "model": MODEL, "provider": "qwen",
        "training_protocol": "sequential_append_only_from_empty",
        "record_count": 13, "expected_episode_count": 13, "complete": True,
        "force_rounds": True, "rounds_per_episode": TRACE_ROUNDS,
        "training_plan": {"path": str(args.plan), "sha256": sha256(args.plan)},
        "training_order": [task["episode_id"] for task in all_tasks],
        "episodes": manifest_entries, "frozen_at": utc_now(),
    }
    if args.snapshot.exists():
        if load_json(args.snapshot / "memory.json") != records:
            raise ValueError("Existing frozen snapshot differs from the completed training chain")
        existing = load_json(args.snapshot / "manifest.json")
        if not existing.get("complete") or existing.get("record_count") != 13:
            raise ValueError("Existing frozen snapshot manifest is incomplete")
    else:
        temporary = args.snapshot.with_name(args.snapshot.name + f".{os.getpid()}.tmp")
        if temporary.exists():
            shutil.rmtree(temporary)
        temporary.mkdir(parents=True)
        write_json(temporary / "memory.json", records)
        write_json(temporary / "manifest.json", manifest)
        temporary.replace(args.snapshot)
    return {
        "snapshot_path": str(args.snapshot), "record_count": 13,
        "memory_sha256": sha256(args.snapshot / "memory.json"),
        "manifest_sha256": sha256(args.snapshot / "manifest.json"),
    }


def collect_command(args) -> int:
    all_tasks = tasks(args.plan)
    selected = all_tasks
    if args.episode_id:
        selected = [row for row in all_tasks if row["episode_id"] == args.episode_id]
        if len(selected) != 1:
            raise ValueError(f"Unknown original episode: {args.episode_id}")
    if args.dry_run:
        jobs = []
        for index, task in enumerate(selected):
            source = None if all_tasks.index(task) == 0 else "<previous-case-cumulative-memory-directory>"
            jobs.append({
                "episode_id": task["episode_id"], "input_memory": "empty" if source is None else source,
                "command": command_for(task, args, source),
            })
        print(json.dumps({"case_count": len(selected), "jobs": jobs}, ensure_ascii=False, indent=2))
        return 0
    status_path = args.output_root / "status.json"
    plan_hash = sha256(args.plan)
    status = load_json(status_path) if status_path.exists() else {
        "schema_version": 1, "mode": "original13_forced5_sequential_memory",
        "model": MODEL, "force_rounds": True, "rounds_per_episode": TRACE_ROUNDS,
        "training_protocol": "sequential_append_only_from_empty",
        "plan": str(args.plan), "plan_sha256": plan_hash, "episodes": {},
    }
    if status.get("mode") != "original13_forced5_sequential_memory" or status.get("plan_sha256") != plan_hash:
        raise ValueError("Output root belongs to a different collection or the plan changed")
    failures = 0
    for task in selected:
        index = all_tasks.index(task)
        episode_id = task["episode_id"]
        source_snapshot, source_hash = None, None
        if index:
            previous = status["episodes"].get(all_tasks[index - 1]["episode_id"]) or {}
            if previous.get("status") != "completed":
                raise ValueError("Sequential training requires the immediately preceding completed case")
            source_snapshot = Path(previous["memory_path"]).parent
            source_hash = previous["memory_sha256"]
        command = command_for(task, args, source_snapshot)
        try:
            entry = validated_entry(task, args, index + 1, source_snapshot, source_hash)
            entry.update(command=command, log_path=str((args.output_root / "logs" / f"{episode_id}.log").resolve()))
            status["episodes"][episode_id] = entry
            save_status(status_path, status)
            print(f"SKIP validated {episode_id} (memory={index + 1})", flush=True)
            continue
        except (ValueError, OSError, json.JSONDecodeError):
            pass
        log_path = args.output_root / "logs" / f"{episode_id}.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        status["episodes"][episode_id] = {
            "episode_id": episode_id, "case_id": task["case_id"], "status": "running",
            "input_memory_records": index, "started_at": utc_now(),
            "command": command, "log_path": str(log_path.resolve()),
        }
        save_status(status_path, status)
        print(f"START {episode_id}; input_memory={index}; log={log_path}", flush=True)
        with log_path.open("w", encoding="utf-8") as log:
            completed = subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=False)
        try:
            if completed.returncode != 0:
                raise ValueError(f"runner exited with status {completed.returncode}")
            entry = validated_entry(task, args, index + 1, source_snapshot, source_hash)
            entry.update(command=command, log_path=str(log_path.resolve()))
            status["episodes"][episode_id] = entry
            save_status(status_path, status)
            print(f"DONE {episode_id} (5 rounds, cumulative memory={index + 1})", flush=True)
        except (ValueError, OSError, json.JSONDecodeError) as exc:
            failures += 1
            status["episodes"][episode_id] = {
                **status["episodes"].get(episode_id, {}), "episode_id": episode_id,
                "status": "failed", "error": str(exc), "returncode": completed.returncode,
                "log_path": str(log_path.resolve()), "updated_at": utc_now(),
            }
            save_status(status_path, status)
            print(f"FAILED {episode_id}: {exc}; stopping dependent training chain", flush=True)
            break
    if status["completed"] == 13 and not status["failed"] and not status["pending"]:
        status["frozen_snapshot"] = freeze_snapshot(all_tasks, status, args)
        save_status(status_path, status)
        print(f"FROZEN {status['frozen_snapshot']}", flush=True)
    print(
        f"Original13 training: {status['completed']}/13 completed, "
        f"{status['failed']} failed, {status['pending']} pending", flush=True,
    )
    return 1 if failures else 0


def replay(case: dict, epsilon: float, max_rounds: int) -> dict:
    previous_key, streak = None, 0
    for index, row in enumerate(case["rounds"][:max_rounds]):
        round_num = row["round"]
        if round_num == max_rounds:
            stop_round, reason, early = round_num, "round_budget", False
            break
        key = answer_key(row["answer"])
        same_top = previous_key is not None and key == previous_key
        delta = row["delta_hat"]
        if not is_number(delta):
            raise ValueError(f"Missing replay delta: {case['episode_id']} round {round_num}")
        low_gain = float(delta) < epsilon
        streak = (streak + 1 if same_top else 1) if low_gain else 0
        if streak >= 2:
            stop_round, reason, early = round_num, "two_low_gain_same_top1", True
            break
        previous_key = key
        if (row.get("decision") or {}).get("streak_reset") == "team_adjusted_observation_window":
            streak = 0
    else:
        raise AssertionError("Unreachable replay state")
    selected = case["rounds"][:stop_round]
    return {
        "stop_round": stop_round, "stop_reason": reason, "early_stop": early,
        "correct": selected[-1]["joint_correct"], "submitted_answer": selected[-1]["answer"],
        "submitted_confidence": selected[-1]["confidence"],
        "cost": combined_cost(case["setup_cost"], [row["cost"] for row in selected]),
    }


def average(values) -> float:
    return float(mean(values))


def summarize(cases: list[dict], outcomes: list[dict], epsilon: float, max_rounds: int) -> dict:
    correct = sum(bool(row["correct"]) for row in outcomes)
    costs = [row["cost"] for row in outcomes]
    return {
        "epsilon": epsilon, "max_rounds": max_rounds,
        "is_current_default": epsilon == DEFAULT["epsilon"] and max_rounds == DEFAULT["max_rounds"],
        "case_count": len(cases), "correct": correct, "accuracy": correct / len(cases),
        "mean_stop_round": average([row["stop_round"] for row in outcomes]),
        "stop_round_counts": dict(sorted(Counter(row["stop_round"] for row in outcomes).items())),
        "early_stops": sum(row["early_stop"] for row in outcomes),
        "budget_exhausted": sum(not row["early_stop"] for row in outcomes),
        "mean_tool_calls": average([row["tool_calls"] for row in costs]),
        "mean_llm_calls_including_setup": average([row["llm_calls"] for row in costs]),
        "mean_in_tokens_including_setup": average([row["in_tokens"] for row in costs]),
        "mean_out_tokens_including_setup": average([row["out_tokens"] for row in costs]),
        "mean_total_tokens_including_setup": average([row["in_tokens"] + row["out_tokens"] for row in costs]),
        "mean_llm_seconds_including_setup": average([row["llm_seconds"] for row in costs]),
    }


def write_csv(path: Path, rows: list[dict]) -> None:
    flat = []
    for row in rows:
        item = {key: value for key, value in row.items() if key != "stop_round_counts"}
        for round_num in ROUND_GRID:
            item[f"stop_round_{round_num}_count"] = row["stop_round_counts"].get(round_num, 0)
        flat.append(item)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(flat[0]))
        writer.writeheader()
        writer.writerows(flat)


def markdown_table(rows: list[dict]) -> str:
    lines = [
        "# 原始 AIOpsLab 13 例：五轮轨迹离线停止重放", "",
        "所有组合共享同一批 `force_rounds=True` 的五轮轨迹；重放不调用模型。",
        "正确要求组件（若真值提供）、系统层级和故障类型同时正确。Token 与 LLM 耗时包含开局团队选择成本。", "",
        f"当前默认：`max_rounds={DEFAULT['max_rounds']}, epsilon={DEFAULT['epsilon']}`。", "",
        "| ε | 最大轮数 | 正确数/13 | 准确率 | 平均停止轮数 | 提前停止 | 平均工具调用 | 平均输入 token | 平均输出 token | 平均 LLM 秒 |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['epsilon']:.3f} | {row['max_rounds']} | {row['correct']}/13 | "
            f"{row['accuracy']:.3f} | {row['mean_stop_round']:.3f} | {row['early_stops']} | "
            f"{row['mean_tool_calls']:.2f} | {row['mean_in_tokens_including_setup']:.1f} | "
            f"{row['mean_out_tokens_including_setup']:.1f} | {row['mean_llm_seconds_including_setup']:.2f} |"
        )
    return "\n".join(lines) + "\n"


def replay_command(args) -> int:
    all_tasks = tasks(args.plan)
    status = load_json(args.output_root / "status.json")
    expected_ids = {row["episode_id"] for row in all_tasks}
    completed = {
        episode_id: row for episode_id, row in (status.get("episodes") or {}).items()
        if row.get("status") == "completed"
    }
    if set(completed) != expected_ids or status.get("completed") != 13:
        raise ValueError(
            f"Refusing incomplete replay: completed={len(completed)}/13, "
            f"missing={sorted(expected_ids - set(completed))}"
        )
    frozen = status.get("frozen_snapshot") or {}
    frozen_memory = Path(frozen.get("snapshot_path", "")) / "memory.json"
    if not frozen_memory.is_file() or sha256(frozen_memory) != frozen.get("memory_sha256"):
        raise ValueError("Training must finish and freeze its 13-record memory before replay")
    cases = [build_case(task, completed[task["episode_id"]]) for task in all_tasks]
    trajectories = {
        "schema_version": 1, "source": "original AIOpsLab full-observability r001",
        "model": MODEL, "case_count": 13, "force_rounds": True,
        "training_protocol": "sequential_append_only_from_empty", "frozen_snapshot": frozen,
        "collection_config": {
            "method": "ours", "ablation": "full", "classification": "observability",
            "max_team_size": 3, "max_rounds": 5, "max_steps": 6,
        },
        "cost_convention": "Per-round costs exclude setup; replay totals include initial team-selection LLM cost.",
        "cases": cases,
    }
    write_json(args.output_root / "trajectories.json", trajectories)
    rows, per_case = [], []
    for max_rounds in ROUND_GRID:
        for epsilon in EPSILON_GRID:
            outcomes = [replay(case, epsilon, max_rounds) for case in cases]
            rows.append(summarize(cases, outcomes, epsilon, max_rounds))
            per_case.append({
                "epsilon": epsilon, "max_rounds": max_rounds,
                "cases": [{"episode_id": case["episode_id"], **outcome} for case, outcome in zip(cases, outcomes)],
            })
    if len(rows) != 25 or any(len(row["cases"]) != 13 for row in per_case):
        raise AssertionError("Replay grid must contain 25 configurations × 13 cases")
    best_accuracy = max(row["accuracy"] for row in rows)
    best_rows = [row for row in rows if row["accuracy"] == best_accuracy]
    best_cost = min(
        best_rows,
        key=lambda row: (row["mean_total_tokens_including_setup"], row["mean_stop_round"], row["max_rounds"], row["epsilon"]),
    )
    default_row = next(
        row for row in rows
        if row["epsilon"] == DEFAULT["epsilon"] and row["max_rounds"] == DEFAULT["max_rounds"]
    )
    grid = {
        "schema_version": 1, "offline_only": True, "model_calls_during_replay": 0,
        "case_count": 13, "configuration_count": 25,
        "round_grid": ROUND_GRID, "epsilon_grid": EPSILON_GRID, "default": DEFAULT,
        "scoring": "Joint component (when supplied by truth), system_level and fault_type exact match",
        "cost_convention": "Mean LLM calls/tokens/seconds include initial team selection and all rounds through stopping; tool calls have no setup cost.",
        "default_result": default_row,
        "best_accuracy": best_accuracy,
        "best_accuracy_configurations": [
            {"epsilon": row["epsilon"], "max_rounds": row["max_rounds"], "correct": row["correct"]}
            for row in best_rows
        ],
        "lowest_token_cost_among_best_accuracy": best_cost,
        "rows": rows,
    }
    write_json(args.output_root / "grid_results.json", grid)
    write_json(args.output_root / "per_case_replay.json", {
        "schema_version": 1, "case_count": 13, "configuration_count": 25,
        "configurations": per_case,
    })
    write_csv(args.output_root / "grid_results.csv", rows)
    (args.output_root / "grid_results.md").write_text(markdown_table(rows), encoding="utf-8")
    print(json.dumps({
        "cases": len(cases), "configurations": len(rows), "default": default_row,
        "best_accuracy": best_accuracy, "lowest_token_cost_among_best_accuracy": best_cost,
        "output": str(args.output_root),
    }, ensure_ascii=False, indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command_name", required=True)

    def common(subparser):
        subparser.add_argument("--plan", type=Path, default=PLAN)
        subparser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT)

    collect = subparsers.add_parser("collect", help="Sequentially collect all five-round trajectories")
    common(collect)
    collect.add_argument("--python", type=Path, default=ROOT / "venv" / "bin" / "python")
    collect.add_argument("--snapshot", type=Path, default=DEFAULT_SNAPSHOT)
    collect.add_argument("--episode-id", help="Collect only one episode; full replay still requires all 13")
    collect.add_argument("--dry-run", action="store_true")
    replay_parser = subparsers.add_parser("replay", help="Replay 25 stopping configurations without LLM calls")
    common(replay_parser)
    args = parser.parse_args()
    args.plan = args.plan.resolve()
    args.output_root = args.output_root.resolve()
    if hasattr(args, "snapshot"):
        args.snapshot = args.snapshot.resolve()
    if hasattr(args, "python"):
        # Preserve the project's venv symlink; resolve() would silently replace it
        # with the base interpreter and drop the virtual-environment context.
        args.python = Path(os.path.abspath(args.python))
    return collect_command(args) if args.command_name == "collect" else replay_command(args)


if __name__ == "__main__":
    raise SystemExit(main())
