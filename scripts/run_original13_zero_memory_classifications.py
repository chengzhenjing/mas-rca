#!/usr/bin/env python3
"""Run ours without memory on the native 13 cases under all role taxonomies."""

from __future__ import annotations

import argparse
import asyncio
from datetime import datetime, timezone
import json
import os
from pathlib import Path
from typing import Any

from paper_experiments.common import GROUND_TRUTH
from paper_experiments.runner import write_summary
from scenario_augmentation.dynamic_single.run_local_parallel import (
    WorkerSpec,
    dump,
    load_workers,
    worker_environment,
)

ROOT = Path(__file__).resolve().parents[1]
PYTHON = ROOT / "venv" / "bin" / "python"
DEFAULT_WORKERS = ROOT / ".parallel" / "local_workers.yaml"
CLASSIFICATIONS = ("system_layer", "fault_type", "observability")
PROBLEMS = (
    "assign_to_non_existent_node_social_net-analysis-1",
    "auth_miss_mongodb-analysis-1",
    "k8s_target_port-misconfig-analysis-1",
    "k8s_target_port-misconfig-analysis-2",
    "k8s_target_port-misconfig-analysis-3",
    "misconfig_app_hotel_res-analysis-1",
    "redeploy_without_PV-analysis-1",
    "revoke_auth_mongodb-analysis-1",
    "revoke_auth_mongodb-analysis-2",
    "scale_pod_zero_social_net-analysis-1",
    "user_unregistered_mongodb-analysis-1",
    "user_unregistered_mongodb-analysis-2",
    "wrong_bin_usage-analysis-1",
)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def build_tasks() -> list[dict[str, str]]:
    if len(PROBLEMS) != 13 or set(PROBLEMS) != set(GROUND_TRUTH):
        raise ValueError("The native problem list must exactly match the 13 ground-truth cases")
    return [
        {"classification": classification, "problem_id": problem_id}
        for classification in CLASSIFICATIONS
        for problem_id in PROBLEMS
    ]


def command_for(task: dict[str, str], args: argparse.Namespace, output_root: Path) -> list[str]:
    command = [
        str(PYTHON), "-m", "paper_experiments.run",
        "--method", "ours", "--provider", "qwen", "--model", args.model,
        "--problem", task["problem_id"],
        "--ablation", "full" if args.isolated_memory else "no_memory",
        "--classification", task["classification"],
        "--max-rounds", str(args.max_rounds), "--epsilon", str(args.epsilon),
        "--max-team-size", "3", "--max-steps", "6", "--repeats", "1",
        "--output-root", str(output_root),
    ]
    if args.force_rounds:
        command.append("--force-rounds")
    return command


def latest_run_root(output_root: Path) -> Path | None:
    candidates = sorted(
        (path for path in output_root.iterdir() if path.is_dir()),
        key=lambda path: path.stat().st_mtime,
    ) if output_root.is_dir() else []
    for candidate in reversed(candidates):
        if (candidate / "summary.json").is_file():
            return candidate
    return None


def validate_result(
    task: dict[str, str], args: argparse.Namespace, output_root: Path,
) -> tuple[Path, dict[str, Any], dict[str, Any]]:
    run_root = latest_run_root(output_root)
    if run_root is None:
        raise ValueError("Missing timestamped summary.json")
    problem_id = task["problem_id"]
    summary_path = run_root / "summary.json"
    result_path = run_root / problem_id / "repeat1" / "result.json"
    trace_path = run_root / problem_id / "repeat1" / "trace.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    result = json.loads(result_path.read_text(encoding="utf-8"))
    trace = json.loads(trace_path.read_text(encoding="utf-8"))
    if summary.get("runs") != 1 or summary.get("completed") != 1 or summary.get("errors") != 0:
        raise ValueError(f"Batch summary is not successfully complete: {summary_path}")
    if result.get("error") is not None or trace.get("error") is not None:
        raise ValueError(f"Run error: {result.get('error') or trace.get('error')}")
    expected_condition = "full" if args.isolated_memory else "no_memory"
    if result.get("method") != "ours" or result.get("condition") != expected_condition:
        raise ValueError("Method or ablation mismatch")
    if result.get("problem_id") != problem_id or result.get("repeat") != 1:
        raise ValueError("Problem or repeat mismatch")
    if result.get("model") != args.model or trace.get("model") != args.model:
        raise ValueError("Requested model was not recorded in result and trace")
    if summary.get("classification") != task["classification"]:
        raise ValueError("Role taxonomy mismatch")
    if summary.get("memory_snapshot") is not None:
        raise ValueError("Run must start from empty memory, not a snapshot")
    config = result.get("config") or {}
    expected = {
        "max_rounds": args.max_rounds,
        "max_steps": 6,
        "max_team_size": 3,
        "epsilon": args.epsilon,
        "use_memory": args.isolated_memory,
        "dynamic_team": True,
        "force_rounds": args.force_rounds,
    }
    if any(config.get(key) != value for key, value in expected.items()):
        raise ValueError(f"Experiment configuration mismatch: {config}")
    if any((round_row.get("history_ids") or []) for round_row in trace.get("rounds") or []):
        raise ValueError("Empty-memory run unexpectedly retrieved history")
    if args.isolated_memory:
        memory_path = run_root / "_memory" / problem_id / "repeat1" / "memory.json"
        records = json.loads(memory_path.read_text(encoding="utf-8"))
        expected_record = f"{problem_id}:experience-1"
        if result.get("memory_record") != expected_record or len(records) != 1:
            raise ValueError("Isolated-memory run did not save exactly its own first experience")
        if records[0].get("id") != expected_record or records[0].get("problem_id") != problem_id:
            raise ValueError("Isolated-memory record identity mismatch")
    elif result.get("memory_record") is not None:
        raise ValueError("Zero-memory run unexpectedly saved a memory record")
    return summary_path, summary, result


async def run_task(
    spec: WorkerSpec, task: dict[str, str], args: argparse.Namespace,
) -> dict[str, Any]:
    classification = task["classification"]
    problem_id = task["problem_id"]
    output_root = args.batch_root / "results" / classification / problem_id
    log_path = args.batch_root / "logs" / spec.worker_id / classification / f"{problem_id}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    command = command_for(task, args, output_root)
    record: dict[str, Any] = {
        **task,
        "worker_id": spec.worker_id,
        "cluster": spec.cluster,
        "status": "running",
        "started_at": utc_now(),
        "command": command,
        "log": str(log_path.relative_to(args.batch_root)),
    }
    print(f"START {spec.worker_id} {classification} {problem_id}", flush=True)
    process = None
    try:
        with log_path.open("w", encoding="utf-8") as log:
            process = await asyncio.create_subprocess_exec(
                *command,
                cwd=ROOT,
                env=worker_environment(spec),
                stdout=log,
                stderr=asyncio.subprocess.STDOUT,
            )
            returncode = await process.wait()
        summary_path, summary, result = validate_result(task, args, output_root)
        record.update({
            "returncode": returncode,
            "status": "passed" if returncode == 0 else "failed",
            "finished_at": utc_now(),
            "summary": str(summary_path.relative_to(args.batch_root)),
            "metrics": {
                key: result.get(key) for key in (
                    "success", "system_level_correct", "fault_type_correct",
                    "component_correct", "pair_at_1", "TTA", "rounds", "tool_calls",
                    "llm_calls", "in_tokens", "out_tokens", "reasoning_tokens",
                    "llm_seconds",
                )
            },
            "run_error": None,
        })
        if returncode != 0:
            record["run_error"] = f"Runner exited with status {returncode}"
    except asyncio.CancelledError:
        if process and process.returncode is None:
            process.terminate()
            await process.wait()
        raise
    except Exception as exc:
        record.update({
            "returncode": process.returncode if process else None,
            "status": "failed",
            "finished_at": utc_now(),
            "run_error": f"{type(exc).__name__}: {exc}",
        })
    print(
        f"END {spec.worker_id} {classification} {problem_id}: {record['status']}",
        flush=True,
    )
    return record


def save_state(batch_root: Path, state: dict[str, Any]) -> None:
    records = state["records"]
    state["completed_runs"] = len(records)
    state["passed_runs"] = sum(item["status"] == "passed" for item in records)
    state["failed_runs"] = sum(item["status"] == "failed" for item in records)
    dump(batch_root / "run_state.json", state)


def write_combined_summaries(
    batch_root: Path, records: list[dict[str, Any]], args: argparse.Namespace,
) -> None:
    for classification in CLASSIFICATIONS:
        rows = []
        for record in records:
            if record["classification"] != classification or not record.get("summary"):
                continue
            summary_path = batch_root / record["summary"]
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            rows.extend(summary.get("rows") or [])
        if not rows:
            continue
        metadata = {
            "method": "ours",
            "provider": "qwen",
            "model": args.model,
            "reasoning_effort": None,
            "ablation": "full" if args.isolated_memory else "no_memory",
            "config": {
                "max_rounds": rows[0]["config"]["max_rounds"],
                "max_steps": 6,
                "dynamic_team": True,
                "max_team_size": 3,
                "use_memory": args.isolated_memory,
                "force_rounds": rows[0]["config"]["force_rounds"],
            },
            "classification": classification,
            "memory_snapshot": None,
            "memory_retrieval": (
                {"mode": "per_case_empty_isolated"} if args.isolated_memory else None
            ),
            "scheduled_runs": len(PROBLEMS),
            "missing_runs": len(PROBLEMS) - len(rows),
        }
        write_summary(batch_root / "combined" / classification, rows, metadata)


def select_tasks(args: argparse.Namespace) -> list[dict[str, str]]:
    tasks = build_tasks()
    if args.retry_from and args.resume_from:
        raise ValueError("--retry-from and --resume-from are mutually exclusive")
    source = args.resume_from or args.retry_from
    if not source:
        return tasks
    previous = json.loads(source.read_text(encoding="utf-8"))
    if args.resume_from:
        passed = {
            (record["classification"], record["problem_id"])
            for record in previous.get("records", [])
            if record.get("status") == "passed"
        }
        selected = [
            task for task in tasks
            if (task["classification"], task["problem_id"]) not in passed
        ]
        if not selected:
            raise ValueError("The previous batch has no incomplete tasks to resume")
        return selected
    failed = {
        (record["classification"], record["problem_id"])
        for record in previous.get("records", [])
        if record.get("status") == "failed"
    }
    selected = [
        task for task in tasks
        if (task["classification"], task["problem_id"]) in failed
    ]
    if not selected:
        raise ValueError("The previous batch contains no failed tasks to retry")
    return selected


async def run_pool(args: argparse.Namespace) -> dict[str, Any]:
    tasks = select_tasks(args)
    workers = load_workers(args.workers_config)
    if args.worker_limit:
        workers = workers[:args.worker_limit]
    queue = asyncio.Queue()
    for task in tasks:
        queue.put_nowait(task)
    state: dict[str, Any] = {
        "schema_version": 1,
        "status": "running",
        "mode": (
            "original13_isolated_memory_three_classifications" if args.isolated_memory
            else "original13_zero_memory_three_classifications"
        ),
        "model": args.model,
        "ablation": "full" if args.isolated_memory else "no_memory",
        "classifications": list(CLASSIFICATIONS),
        "problems": list(PROBLEMS),
        "max_rounds": args.max_rounds,
        "epsilon": args.epsilon,
        "force_rounds": args.force_rounds,
        "created_at": utc_now(),
        "started_at": utc_now(),
        "total_runs": len(tasks),
        "records": [],
        "workers": [
            {
                "id": item.worker_id,
                "cluster": item.cluster,
                "kubeconfig": str(item.kubeconfig),
                "prometheus_port": item.prometheus_port,
                "jaeger_port": item.jaeger_port,
            }
            for item in workers
        ],
        "current": {},
    }
    save_state(args.batch_root, state)
    lock = asyncio.Lock()

    async def work(spec: WorkerSpec) -> None:
        while True:
            try:
                task = queue.get_nowait()
            except asyncio.QueueEmpty:
                return
            async with lock:
                state["current"][spec.worker_id] = {
                    "classification": task["classification"],
                    "problem_id": task["problem_id"],
                }
                save_state(args.batch_root, state)
            record = await run_task(spec, task, args)
            async with lock:
                state["records"].append(record)
                state["current"].pop(spec.worker_id, None)
                save_state(args.batch_root, state)
            queue.task_done()
            if args.settle_seconds and not queue.empty():
                await asyncio.sleep(args.settle_seconds)

    try:
        await asyncio.gather(*(work(spec) for spec in workers))
    finally:
        if state["current"]:
            state["status"] = "interrupted"
            save_state(args.batch_root, state)
    state["status"] = "finished"
    state["finished_at"] = utc_now()
    save_state(args.batch_root, state)
    write_combined_summaries(args.batch_root, state["records"], args)
    return state


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-root", type=Path, required=True)
    parser.add_argument("--workers-config", type=Path, default=DEFAULT_WORKERS)
    parser.add_argument("--model", default="qwen3.5-35b-a3b")
    parser.add_argument("--max-rounds", type=int, default=4)
    parser.add_argument("--epsilon", type=float, default=0.075)
    parser.add_argument("--force-rounds", action="store_true")
    parser.add_argument(
        "--isolated-memory", action="store_true",
        help="Start each case with empty isolated memory and save only its own experience",
    )
    parser.add_argument("--worker-limit", type=int, default=0)
    parser.add_argument("--settle-seconds", type=int, default=15)
    parser.add_argument("--retry-from", type=Path, help="Retry only failed tasks from this run_state.json")
    parser.add_argument(
        "--resume-from", type=Path,
        help="Run all tasks not marked passed in this run_state.json; preserve passed results",
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    args.batch_root = args.batch_root.resolve()
    args.workers_config = args.workers_config.resolve()
    args.retry_from = args.retry_from.resolve() if args.retry_from else None
    args.resume_from = args.resume_from.resolve() if args.resume_from else None
    if args.dry_run:
        jobs = []
        for task in select_tasks(args):
            output_root = args.batch_root / "results" / task["classification"] / task["problem_id"]
            jobs.append({**task, "command": command_for(task, args, output_root)})
        print(json.dumps({"runs": len(jobs), "jobs": jobs}, ensure_ascii=False, indent=2))
        return 0
    if not PYTHON.is_file():
        parser.error(f"Project Python does not exist: {PYTHON}")
    args.batch_root.mkdir(parents=True, exist_ok=False)
    state = asyncio.run(run_pool(args))
    print(
        f"FINISHED runs={state['completed_runs']} passed={state['passed_runs']} "
        f"failed={state['failed_runs']} root={args.batch_root}",
        flush=True,
    )
    return 0 if state["failed_runs"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
