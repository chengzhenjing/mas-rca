#!/usr/bin/env python3
"""Run independent episode/method tasks on isolated local kind clusters."""

from __future__ import annotations

import argparse
import asyncio
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import os
from pathlib import Path
from typing import Any

import yaml

from paper_experiments.runner import write_summary
from scenario_augmentation.dynamic_single.run_paired import (
    PLANS,
    PYTHON,
    ROOT,
    latest_summary,
    method_arguments,
    suite_rows,
)


@dataclass(frozen=True)
class WorkerSpec:
    worker_id: str
    cluster: str
    kubeconfig: Path
    prometheus_port: int
    jaeger_port: int


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def dump(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def load_workers(path: Path) -> list[WorkerSpec]:
    path = path.resolve()
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    workers = []
    for index, item in enumerate(raw.get("workers", [])):
        kubeconfig = Path(item["kubeconfig"]).expanduser()
        if not kubeconfig.is_absolute():
            kubeconfig = path.parent / kubeconfig
        kubeconfig = kubeconfig.resolve()
        if not kubeconfig.is_file():
            raise ValueError(f"Worker kubeconfig does not exist: {kubeconfig}")
        workers.append(WorkerSpec(
            worker_id=str(item["id"]),
            cluster=str(item["cluster"]),
            kubeconfig=kubeconfig,
            prometheus_port=int(item.get("prometheus_port", 32000 + index)),
            jaeger_port=int(item.get("jaeger_port", 16686 + index)),
        ))
    if not workers:
        raise ValueError("Worker config must contain at least one worker")
    for field in ("worker_id", "cluster", "kubeconfig", "prometheus_port", "jaeger_port"):
        values = [getattr(item, field) for item in workers]
        if len(set(values)) != len(values):
            raise ValueError(f"Worker {field} values must be unique")
    return workers


def build_tasks(
    suites: list[str], episode_ids: list[str] | None, methods: list[str],
) -> list[dict[str, Any]]:
    selected = set(episode_ids or [])
    found = set()
    tasks = []
    for suite in suites:
        for row in suite_rows(suite):
            episode_id = row["episode_id"]
            if selected and episode_id not in selected:
                continue
            found.add(episode_id)
            for method in methods:
                tasks.append({"suite": suite, "row": row, "method": method})
    missing = selected - found
    if missing:
        raise ValueError(f"Episodes not found in selected suites: {sorted(missing)}")
    if not tasks:
        raise ValueError("No tasks selected")
    return tasks


def worker_environment(spec: WorkerSpec) -> dict[str, str]:
    env = os.environ.copy()
    pythonpath = [str(ROOT)]
    if env.get("PYTHONPATH"):
        pythonpath.append(env["PYTHONPATH"])
    env.update({
        "KUBECONFIG": str(spec.kubeconfig),
        "AIOPSLAB_CLUSTER": spec.cluster,
        "AIOPSLAB_PROMETHEUS_PORT": str(spec.prometheus_port),
        "AIOPSLAB_JAEGER_PORT": str(spec.jaeger_port),
        "PYTHONPATH": os.pathsep.join(pythonpath),
        "PYTHONUNBUFFERED": "1",
    })
    return env


def summary_metrics(summary: dict[str, Any] | None) -> dict[str, Any] | None:
    if not summary:
        return None
    return {
        key: summary.get(key) for key in (
            "success_rate", "rca_succ_stratus_mean", "component_accuracy",
            "pair_at_1_mean", "avg_rounds", "avg_tool_calls",
            "total_in_tokens", "total_out_tokens",
        )
    }


async def run_task(
    spec: WorkerSpec, task: dict[str, Any], batch_root: Path,
) -> dict[str, Any]:
    row = task["row"]
    suite = task["suite"]
    method = task["method"]
    episode_id = row["episode_id"]
    output_root = batch_root / "results" / suite / episode_id / method
    workdir = batch_root / "workers" / spec.worker_id / "cwd"
    workdir.mkdir(parents=True, exist_ok=True)
    log_path = (
        batch_root / "logs" / spec.worker_id / suite / episode_id / f"{method}.log"
    )
    log_path.parent.mkdir(parents=True, exist_ok=True)
    command = [
        str(PYTHON), "-m", "paper_experiments.run",
        "--method", method, "--plan", str(PLANS[suite]),
        "--episode-id", episode_id,
        *method_arguments(method, scoped="incident_ticket" in row),
        "--output-root", str(output_root),
    ]
    record = {
        "suite": suite, "episode_id": episode_id, "method": method,
        "worker_id": spec.worker_id, "cluster": spec.cluster,
        "status": "running", "started_at": utc_now(), "command": command,
        "log": str(log_path.relative_to(batch_root)),
    }
    print(f"START {spec.worker_id} {suite} {episode_id} {method}", flush=True)
    process = None
    try:
        with log_path.open("w", encoding="utf-8") as log:
            process = await asyncio.create_subprocess_exec(
                *command, cwd=workdir, env=worker_environment(spec),
                stdout=log, stderr=asyncio.subprocess.STDOUT,
            )
            returncode = await process.wait()
        summary_path = latest_summary(output_root)
        summary = (
            json.loads(summary_path.read_text(encoding="utf-8"))
            if summary_path else None
        )
        record.update({
            "returncode": returncode,
            "status": (
                "passed" if returncode == 0 and summary and summary.get("errors") == 0
                else "failed"
            ),
            "finished_at": utc_now(),
            "output_root": str(output_root.relative_to(batch_root)),
            "summary": str(summary_path.relative_to(batch_root)) if summary_path else None,
            "metrics": summary_metrics(summary),
            "run_error": (
                summary["rows"][0].get("error")
                if summary and summary.get("rows") else None
            ),
        })
    except asyncio.CancelledError:
        if process and process.returncode is None:
            process.terminate()
            await process.wait()
        raise
    except Exception as exc:
        record.update({
            "returncode": None, "status": "failed", "finished_at": utc_now(),
            "run_error": f"{type(exc).__name__}: {exc}",
        })
    print(
        f"END {spec.worker_id} {suite} {episode_id} {method}: {record['status']}",
        flush=True,
    )
    return record


def save_state(batch_root: Path, state: dict[str, Any]) -> None:
    records = state["records"]
    state["completed_runs"] = len(records)
    state["passed_runs"] = sum(item["status"] == "passed" for item in records)
    state["failed_runs"] = sum(item["status"] == "failed" for item in records)
    dump(batch_root / "run_state.json", state)


def write_combined_summaries(batch_root: Path, records: list[dict[str, Any]]) -> None:
    by_method: dict[str, list[dict[str, Any]]] = {}
    metadata_by_method: dict[str, dict[str, Any]] = {}
    for record in records:
        if not record.get("summary"):
            continue
        summary_path = batch_root / record["summary"]
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        method = record["method"]
        by_method.setdefault(method, []).extend(summary.get("rows", []))
        metadata_by_method[method] = {
            key: summary.get(key) for key in (
                "method", "provider", "model", "reasoning_effort", "ablation",
                "config", "classification", "memory_snapshot", "memory_retrieval",
            )
        }
    for method, rows in by_method.items():
        write_summary(batch_root / "combined" / method, rows, metadata_by_method[method])


async def run_pool(
    tasks: list[dict[str, Any]], workers: list[WorkerSpec], batch_root: Path,
    *, settle_seconds: int = 0,
) -> dict[str, Any]:
    queue = asyncio.Queue()
    for task in tasks:
        queue.put_nowait(task)
    state: dict[str, Any] = {
        "status": "running", "created_at": utc_now(), "started_at": utc_now(),
        "total_runs": len(tasks), "records": [],
        "workers": [
            {
                "id": item.worker_id, "cluster": item.cluster,
                "kubeconfig": str(item.kubeconfig),
                "prometheus_port": item.prometheus_port,
                "jaeger_port": item.jaeger_port,
            }
            for item in workers
        ],
        "current": {},
    }
    save_state(batch_root, state)
    lock = asyncio.Lock()

    async def work(spec: WorkerSpec) -> None:
        while True:
            try:
                task = queue.get_nowait()
            except asyncio.QueueEmpty:
                return
            identity = {
                "suite": task["suite"], "episode_id": task["row"]["episode_id"],
                "method": task["method"],
            }
            async with lock:
                state["current"][spec.worker_id] = identity
                save_state(batch_root, state)
            record = await run_task(spec, task, batch_root)
            async with lock:
                state["records"].append(record)
                state["current"].pop(spec.worker_id, None)
                save_state(batch_root, state)
            queue.task_done()
            if settle_seconds and not queue.empty():
                await asyncio.sleep(settle_seconds)

    try:
        await asyncio.gather(*(work(spec) for spec in workers))
    finally:
        if state["current"]:
            state["status"] = "interrupted"
            save_state(batch_root, state)
    state["status"] = "finished"
    state["finished_at"] = utc_now()
    save_state(batch_root, state)
    write_combined_summaries(batch_root, state["records"])
    return state


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-root", type=Path, required=True)
    parser.add_argument("--workers-config", type=Path, required=True)
    parser.add_argument("--suites", nargs="+", choices=list(PLANS), default=["native", "chaos"])
    parser.add_argument("--episode-id", action="append", help="May be repeated")
    parser.add_argument("--methods", nargs="+", choices=["ours", "vanilla_mas"], default=["ours", "vanilla_mas"])
    parser.add_argument("--settle-seconds", type=int, default=0)
    args = parser.parse_args()
    batch_root = args.batch_root.resolve()
    batch_root.mkdir(parents=True, exist_ok=False)
    workers = load_workers(args.workers_config)
    tasks = build_tasks(args.suites, args.episode_id, args.methods)
    state = asyncio.run(run_pool(
        tasks, workers, batch_root, settle_seconds=args.settle_seconds,
    ))
    print(
        f"FINISHED runs={state['completed_runs']} passed={state['passed_runs']} "
        f"failed={state['failed_runs']} root={batch_root}", flush=True,
    )
    return 0 if state["failed_runs"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
