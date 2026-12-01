#!/usr/bin/env python3
"""Run five paired methods on the nine replacement validation cases."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.evaluate_original13_frozen_memory import artifact_paths, test_tasks, verify_snapshot
from scripts.run_original_stop_replay import (
    DEFAULT_SNAPSHOT,
    MODEL,
    TEST_PLAN,
    load_json,
    sha256,
    single_correct,
    utc_now,
    write_json,
)

ARMS = ("full", "threshold_stop", "no_calibration", "static_initial", "vanilla_mas")
MAX_ROUNDS = 4
EPSILON = 0.15
TAU = 0.8


def replacement_tasks(plan: Path = TEST_PLAN) -> list[dict]:
    document = yaml.safe_load(plan.read_text(encoding="utf-8"))
    rows = []
    for row in document["episodes"]:
        provenance = row.get("provenance") or {}
        if "replacement_of" not in provenance:
            continue
        rows.append({
            "episode_id": row["episode_id"],
            "repeat": row["repeat"],
            "root_cause_id": row["root_cause_id"],
            "category": row["category"],
            "plan": plan,
            "replacement_of": provenance["replacement_of"],
            "replacement_reason": provenance["replacement_reason"],
        })
    if len(rows) != 9 or len({row["episode_id"] for row in rows}) != 9:
        raise ValueError(f"Expected nine unique replacement episodes, found {len(rows)}")
    return rows


def unchanged_static_tasks(plan: Path, source_root: Path) -> list[dict]:
    """Bind the 28 retained cases to their audited Ours full opening traces."""
    replacements = {row["episode_id"] for row in replacement_tasks(plan)}
    source_by_episode = {}
    for status_path in source_root.rglob("status.json"):
        status = load_json(status_path)
        for row in status.get("runs", {}).values():
            if row.get("status") != "completed":
                continue
            episode_id = row["episode_id"]
            if episode_id in source_by_episode:
                raise ValueError(f"Duplicate completed source run: {episode_id}")
            trace_path = Path(row["trace_path"])
            if not trace_path.is_file() or sha256(trace_path) != row.get("trace_sha256"):
                raise ValueError(f"Source trace hash mismatch: {episode_id}")
            source_by_episode[episode_id] = trace_path
    tasks = []
    for row in test_tasks(plan):
        if row["episode_id"] in replacements:
            continue
        trace_path = source_by_episode.get(row["episode_id"])
        if trace_path is None:
            raise ValueError(f"Missing Ours full source trace: {row['episode_id']}")
        tasks.append({
            **row, "replacement_of": None, "replacement_reason": None,
            "full_trace_path": str(trace_path.resolve()),
        })
    if len(tasks) != 28:
        raise ValueError(f"Expected 28 retained cases, found {len(tasks)}")
    return tasks


def build_jobs(tasks: list[dict], arms: tuple[str, ...] = ARMS) -> list[dict]:
    unknown = set(arms) - set(ARMS)
    if unknown:
        raise ValueError(f"Unknown ablation arms: {sorted(unknown)}")
    return [{**task, "arm": arm} for task in tasks for arm in arms]


def shard_jobs(jobs: list[dict], count: int, index: int) -> list[dict]:
    """Keep every arm of an episode on one worker so static_initial can pair with full."""
    if count < 1 or not 0 <= index < count:
        raise ValueError("Require shard-count >= 1 and 0 <= shard-index < shard-count")
    episode_ids = list(dict.fromkeys(job["episode_id"] for job in jobs))
    selected_ids = set(episode_ids[index::count])
    selected = [job for job in jobs if job["episode_id"] in selected_ids]
    if not selected:
        raise ValueError("This shard contains no runs")
    return selected


def initial_team_for(job: dict, args) -> list[str]:
    trace_path = (Path(job["full_trace_path"]) if job.get("full_trace_path")
                  else artifact_paths(job, "full", args.output_root)["trace"])
    trace = load_json(trace_path)
    roles = (trace.get("team_selection") or {}).get("roles")
    if not roles:
        raise ValueError(f"Ours full has no opening team for {job['episode_id']}")
    return roles


def command_for(job: dict, args) -> list[str]:
    if job["arm"] == "vanilla_mas":
        return [
            str(args.python), "-m", "paper_experiments.run", "--method", "vanilla_mas",
            "--provider", "qwen", "--model", MODEL, "--ablation", "full",
            "--classification", "observability", "--episode-id", job["episode_id"],
            "--plan", str(job["plan"]), "--max-team-size", "4",
            "--max-rounds", str(MAX_ROUNDS), "--max-steps", "6", "--repeats", "1",
            "--output-root", str(args.output_root / job["episode_id"] / job["arm"]),
        ]
    command = [
        str(args.python), "-m", "paper_experiments.run", "--method", "ours",
        "--provider", "qwen", "--model", MODEL, "--ablation", job["arm"],
        "--classification", "observability", "--episode-id", job["episode_id"],
        "--plan", str(job["plan"]), "--max-team-size", "3",
        "--max-rounds", str(MAX_ROUNDS), "--epsilon", str(EPSILON),
        "--max-steps", "6", "--repeats", "1",
        "--memory-snapshot", str(args.snapshot),
        "--output-root", str(args.output_root / job["episode_id"] / job["arm"]),
    ]
    if job["arm"] == "static_initial":
        command.extend(["--initial-team", *(job.get("initial_team") or initial_team_for(job, args))])
    return command


def collect(job: dict, args, source_hash: str) -> dict:
    if sha256(args.snapshot / "memory.json") != source_hash:
        raise ValueError("Frozen source memory changed during the experiment")
    paths = artifact_paths(job, job["arm"], args.output_root)
    vanilla = job["arm"] == "vanilla_mas"
    for key in ("result", "trace") + (() if vanilla else ("memory",)):
        if not paths[key].is_file():
            raise ValueError(f"Missing {key}: {paths[key]}")
    result, trace = load_json(paths["result"]), load_json(paths["trace"])
    if result.get("error") is not None or trace.get("error") is not None:
        raise ValueError(f"Run error: {result.get('error') or trace.get('error')}")
    if result.get("episode_id") != job["episode_id"] or result.get("model") != MODEL:
        raise ValueError("Run identity or model mismatch")
    if trace.get("model") != MODEL or trace.get("round_count") != result.get("rounds"):
        raise ValueError("Trace identity or round count mismatch")
    config = result.get("config") or {}
    if vanilla:
        expected = {
            "max_rounds": MAX_ROUNDS, "max_steps": 6, "max_team_size": 4,
            "force_rounds": False, "dynamic_team": False,
            "use_memory": False, "calibration": False,
        }
    else:
        expected = {
            "max_rounds": MAX_ROUNDS, "max_steps": 6, "max_team_size": 3,
            "epsilon": EPSILON, "force_rounds": False, "use_memory": True,
            "calibration": job["arm"] != "no_calibration",
            "stop_rule": "threshold" if job["arm"] == "threshold_stop" else "delta",
            "tau": TAU, "freeze_team": job["arm"] == "static_initial",
        }
    if any(config.get(key) != value for key, value in expected.items()):
        raise ValueError(f"Run configuration mismatch: {config}")
    expected_condition = "full" if vanilla else job["arm"]
    if result.get("condition") != expected_condition:
        raise ValueError("Run ablation mismatch")
    pairing = {}
    if job["arm"] == "static_initial":
        initial_team = initial_team_for(job, args)
        full_trace_path = (Path(job["full_trace_path"]) if job.get("full_trace_path")
                           else artifact_paths(job, "full", args.output_root)["trace"])
        if config.get("initial_team") != initial_team:
            raise ValueError("static_initial did not receive the paired Ours full opening team")
        if (trace.get("team_selection") or {}).get("roles") != initial_team:
            raise ValueError("static_initial trace has a different opening team")
        if any(row.get("team") != initial_team for row in trace.get("rounds") or []):
            raise ValueError("static_initial changed its team after the opening round")
        pairing = {
            "initial_team": initial_team,
            "paired_full_trace_path": str(full_trace_path.resolve()),
            "paired_full_trace_sha256": sha256(full_trace_path),
        }
    if not vanilla:
        memory = load_json(paths["memory"])
        source_records = load_json(args.snapshot / "memory.json")
        if len(memory) != len(source_records) + 1:
            raise ValueError("Per-case memory must contain 13 frozen records and one new record")
        if not {row["id"] for row in source_records}.issubset({row["id"] for row in memory}):
            raise ValueError("Per-case memory does not preserve every frozen source record")
    return {
        "episode_id": job["episode_id"],
        "root_cause_id": job["root_cause_id"],
        "category": job["category"],
        "arm": job["arm"],
        "replacement_of": job["replacement_of"],
        "replacement_reason": job["replacement_reason"],
        "status": "completed",
        "error": None,
        "result_path": str(paths["result"].resolve()),
        "trace_path": str(paths["trace"].resolve()),
        "memory_path": None if vanilla else str(paths["memory"].resolve()),
        "result_sha256": sha256(paths["result"]),
        "trace_sha256": sha256(paths["trace"]),
        "source_memory_sha256": None if vanilla else source_hash,
        "joint_correct": single_correct(result.get("prediction") or {}, result["ground_truth"]),
        "system_level_correct": result.get("system_level_correct") is True,
        "fault_type_correct": result.get("fault_type_correct") is True,
        "component_correct": result.get("component_correct") is True,
        "rounds": result.get("rounds"),
        "tool_calls": result.get("tool_calls") or 0,
        "llm_calls": result.get("llm_calls") or 0,
        "in_tokens": result.get("in_tokens") or 0,
        "out_tokens": result.get("out_tokens") or 0,
        "llm_seconds": result.get("llm_seconds") or 0.0,
        "updated_at": utc_now(),
        **pairing,
    }


def save_status(path: Path, status: dict, total: int, source_hash: str) -> None:
    rows = list(status["runs"].values())
    status["completed"] = sum(row.get("status") == "completed" for row in rows)
    status["failed"] = sum(row.get("status") == "failed" for row in rows)
    status["pending"] = total - status["completed"] - status["failed"]
    snapshot_path = Path(status["snapshot_path"])
    status["source_memory_sha256_after"] = sha256(snapshot_path / "memory.json")
    if status["source_memory_sha256_after"] != source_hash:
        raise ValueError("Frozen source memory hash changed")
    status["updated_at"] = utc_now()
    write_json(path, status)


def summary_for(jobs: list[dict], status: dict) -> dict:
    per_arm = {}
    for arm in ARMS:
        selected = [job for job in jobs if job["arm"] == arm]
        entries = [status["runs"].get(f"{job['episode_id']}|{arm}", {}) for job in selected]
        valid = [row for row in entries if row.get("status") == "completed"]
        correct = sum(row.get("joint_correct") is True for row in valid)
        per_arm[arm] = {
            "assigned": len(selected),
            "completed": len(valid),
            "failed_or_pending": len(selected) - len(valid),
            "joint_correct": correct,
            "accuracy_over_assigned": correct / len(selected) if selected else None,
            "incorrect_or_invalid": [
                job["episode_id"] for job, row in zip(selected, entries)
                if row.get("joint_correct") is not True
            ],
        }
    return {
        "schema_version": 1,
        "model": MODEL,
        "max_rounds": MAX_ROUNDS,
        "epsilon": EPSILON,
        "tau": TAU,
        "shard_count": status["shard_count"],
        "shard_index": status["shard_index"],
        "per_arm": per_arm,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=TEST_PLAN)
    parser.add_argument("--snapshot", type=Path, default=DEFAULT_SNAPSHOT)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--python", type=Path, default=ROOT / "venv" / "bin" / "python")
    parser.add_argument("--shard-count", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--only-episodes", nargs="+")
    parser.add_argument("--arms", nargs="+", choices=list(ARMS), default=list(ARMS))
    parser.add_argument(
        "--unchanged-static-source", type=Path,
        help="Run only static_initial on the 28 retained cases using these old Ours full statuses",
    )
    parser.add_argument("--settle-seconds", type=int, default=10)
    parser.add_argument("--overwrite-failed", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    args.plan = args.plan.resolve()
    args.snapshot = args.snapshot.resolve()
    args.output_root = args.output_root.resolve()
    args.python = Path(os.path.abspath(args.python))
    snapshot = verify_snapshot(args.snapshot)
    if args.unchanged_static_source:
        args.unchanged_static_source = args.unchanged_static_source.resolve()
        if tuple(args.arms) != ("static_initial",):
            parser.error("--unchanged-static-source requires --arms static_initial")
        tasks = unchanged_static_tasks(args.plan, args.unchanged_static_source)
    else:
        tasks = replacement_tasks(args.plan)
    if args.only_episodes:
        requested = set(args.only_episodes)
        available = {task["episode_id"] for task in tasks}
        missing = requested - available
        if missing:
            parser.error(f"Unknown episodes for this run mode: {sorted(missing)}")
        tasks = [task for task in tasks if task["episode_id"] in requested]
    jobs = shard_jobs(build_jobs(tasks, tuple(args.arms)), args.shard_count, args.shard_index)
    mode = ("selected28_static_initial" if args.unchanged_static_source
            else "selected9_evidencefix_paired_methods")
    if args.dry_run:
        print(json.dumps({
            "runs": len(jobs),
            "shard_count": args.shard_count,
            "shard_index": args.shard_index,
            "snapshot": snapshot,
            "jobs": [{"episode_id": job["episode_id"], "arm": job["arm"],
                      "command": command_for(
                          {**job, "initial_team": ["<paired-full-opening-team>"]}, args,
                      ) if job["arm"] == "static_initial" else command_for(job, args)}
                     for job in jobs],
        }, ensure_ascii=False, indent=2))
        return 0

    status_path = args.output_root / "status.json"
    source_hash = snapshot["memory_sha256"]
    status = load_json(status_path) if status_path.exists() else {
        "schema_version": 2,
        "mode": mode,
        "model": MODEL,
        "plan": str(args.plan),
        "plan_sha256": sha256(args.plan),
        "snapshot_path": str(args.snapshot),
        "snapshot": snapshot,
        "unchanged_static_source": (
            str(args.unchanged_static_source) if args.unchanged_static_source else None
        ),
        "max_rounds": MAX_ROUNDS,
        "epsilon": EPSILON,
        "tau": TAU,
        "shard_count": args.shard_count,
        "shard_index": args.shard_index,
        "runs": {},
    }
    if (
        status.get("mode") != mode
        or status.get("unchanged_static_source") != (
            str(args.unchanged_static_source) if args.unchanged_static_source else None
        )
        or status.get("plan_sha256") != sha256(args.plan)
        or status.get("snapshot_path") != str(args.snapshot)
        or (status.get("snapshot") or {}).get("memory_sha256") != source_hash
        or status.get("max_rounds") != MAX_ROUNDS
        or status.get("epsilon") != EPSILON
        or status.get("tau") != TAU
        or status.get("shard_count") != args.shard_count
        or status.get("shard_index") != args.shard_index
    ):
        raise ValueError("Output root belongs to a different experiment configuration")

    for job in jobs:
        key = f"{job['episode_id']}|{job['arm']}"
        existing = status["runs"].get(key, {})
        if existing.get("status") == "failed" and not args.overwrite_failed:
            print(f"SKIP failed {key}; use --overwrite-failed to retry", flush=True)
            continue
        if job["arm"] == "static_initial":
            try:
                job = {**job, "initial_team": initial_team_for(job, args)}
            except (ValueError, OSError, json.JSONDecodeError) as exc:
                status["runs"][key] = {
                    "episode_id": job["episode_id"], "arm": job["arm"],
                    "category": job["category"], "status": "failed",
                    "error": f"Cannot pair with Ours full: {exc}", "joint_correct": False,
                    "updated_at": utc_now(),
                }
                save_status(status_path, status, len(jobs), source_hash)
                print(f"FAILED {key}: missing paired Ours full", flush=True)
                continue
        try:
            entry = collect(job, args, source_hash)
            entry["command"] = command_for(job, args)
            status["runs"][key] = entry
            save_status(status_path, status, len(jobs), source_hash)
            print(f"SKIP validated {key}", flush=True)
            continue
        except (ValueError, OSError, json.JSONDecodeError):
            pass
        log_path = args.output_root / "logs" / job["episode_id"] / f"{job['arm']}.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        status["runs"][key] = {
            "episode_id": job["episode_id"], "arm": job["arm"],
            "category": job["category"], "status": "running",
            "started_at": utc_now(), "command": command_for(job, args),
            "log_path": str(log_path.resolve()),
        }
        save_status(status_path, status, len(jobs), source_hash)
        print(f"START {key}; log={log_path}", flush=True)
        with log_path.open("w", encoding="utf-8") as log:
            completed = subprocess.run(
                command_for(job, args), cwd=ROOT,
                stdout=log, stderr=subprocess.STDOUT, check=False,
            )
        try:
            if completed.returncode != 0:
                raise ValueError(f"runner exited with status {completed.returncode}")
            entry = collect(job, args, source_hash)
            entry.update(command=command_for(job, args), log_path=str(log_path.resolve()))
            status["runs"][key] = entry
            save_status(status_path, status, len(jobs), source_hash)
            print(f"DONE {key}; correct={entry['joint_correct']}", flush=True)
        except (ValueError, OSError, json.JSONDecodeError) as exc:
            status["runs"][key] = {
                **status["runs"].get(key, {}), "status": "failed", "error": str(exc),
                "returncode": completed.returncode, "joint_correct": False,
                "log_path": str(log_path.resolve()), "updated_at": utc_now(),
            }
            save_status(status_path, status, len(jobs), source_hash)
            print(f"FAILED {key}: {exc}", flush=True)
        time.sleep(args.settle_seconds)
    write_json(args.output_root / "summary.json", summary_for(jobs, status))
    print(json.dumps({
        "completed": status["completed"], "failed": status["failed"],
        "pending": status["pending"], "output": str(args.output_root),
    }, ensure_ascii=False, indent=2))
    return 1 if status["failed"] or status["pending"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
