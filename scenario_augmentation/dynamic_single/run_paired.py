#!/usr/bin/env python3
"""Run ours/vanilla_mas sequentially over both new single-fault suites."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import time
from typing import Any

import yaml

from paper_experiments.common import GROUND_TRUTH


ROOT = Path(__file__).resolve().parents[2]
PYTHON = ROOT / "venv/bin/python"
PLANS = {
    "original": None,
    "native": ROOT / "scenario_augmentation/dynamic_single/native/native_mechanism_plan.yaml",
    "chaos": ROOT / "scenario_augmentation/dynamic_single/chaos/chaos_single_plan.yaml",
}


def suite_rows(suite: str) -> list[dict[str, Any]]:
    if suite == "original":
        return [{"episode_id": problem_id, "problem_id": problem_id} for problem_id in sorted(GROUND_TRUTH)]
    return yaml.safe_load(PLANS[suite].read_text(encoding="utf-8"))["episodes"]


def case_arguments(suite: str, row: dict[str, Any]) -> list[str]:
    if suite == "original":
        return ["--problem", row["problem_id"]]
    return ["--plan", str(PLANS[suite]), "--episode-id", row["episode_id"]]


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def dump(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def process_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False


def latest_summary(output_root: Path) -> Path | None:
    candidates = sorted(output_root.rglob("summary.json"), key=lambda path: path.stat().st_mtime)
    return candidates[-1] if candidates else None


def method_arguments(method: str, *, scoped: bool = False) -> list[str]:
    common = [
        "--ablation", "no_memory", "--max-rounds", "4",
        "--classification", "observability",
    ]
    if method == "ours":
        # --v2 would override the requested classification with "channels".
        return [*common, "--max-team-size", "3", *([] if scoped else ["--scan-rules"])]
    return [*common, "--max-team-size", "4", "--vanilla-seed", "0"]


def run_one(
    suite: str, row: dict[str, Any], method: str, batch_root: Path,
) -> dict[str, Any]:
    episode_id = row["episode_id"]
    output_root = batch_root / suite / episode_id / method
    log_path = batch_root / "logs" / suite / episode_id / f"{method}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    command = [
        str(PYTHON), "-m", "paper_experiments.run",
        "--method", method, *case_arguments(suite, row),
        *method_arguments(method, scoped="incident_ticket" in row),
        "--output-root", str(output_root),
    ]
    record = {
        "suite": suite, "episode_id": episode_id, "method": method,
        "status": "running", "started_at": utc_now(),
        "command": command, "log": str(log_path.relative_to(batch_root)),
    }
    print(f"START {suite} {episode_id} {method} {utc_now()}", flush=True)
    with log_path.open("w", encoding="utf-8") as log:
        completed = subprocess.run(
            command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
            env={**os.environ, "PYTHONUNBUFFERED": "1"}, check=False,
        )
    summary_path = latest_summary(output_root)
    summary = None
    if summary_path:
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
    record.update({
        "returncode": completed.returncode,
        "status": (
            "passed" if completed.returncode == 0 and summary and summary.get("errors") == 0
            else "failed"
        ),
        "finished_at": utc_now(),
        "output_root": str(output_root.relative_to(batch_root)),
        "summary": str(summary_path.relative_to(batch_root)) if summary_path else None,
        "metrics": {
            key: summary.get(key) for key in (
                "success_rate", "rca_succ_stratus_mean", "component_accuracy",
                "pair_at_1_mean", "avg_rounds", "avg_tool_calls",
                "total_in_tokens", "total_out_tokens",
            )
        } if summary else None,
        "run_error": summary["rows"][0].get("error") if summary and summary.get("rows") else None,
    })
    print(f"END {suite} {episode_id} {method}: {record['status']}", flush=True)
    return record


def save_state(batch_root: Path, state: dict[str, Any]) -> None:
    records = state["records"]
    state["completed_runs"] = len(records)
    state["passed_runs"] = sum(item["status"] == "passed" for item in records)
    state["failed_runs"] = sum(item["status"] == "failed" for item in records)
    dump(batch_root / "run_state.json", state)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-root", type=Path, required=True)
    parser.add_argument("--wait-pid", type=int)
    parser.add_argument("--settle-seconds", type=int, default=30)
    parser.add_argument("--suites", nargs="+", choices=list(PLANS), default=["original"])
    args = parser.parse_args()
    selected = [(suite, suite_rows(suite)) for suite in args.suites]
    batch_root = args.batch_root.resolve()
    batch_root.mkdir(parents=True, exist_ok=False)
    state: dict[str, Any] = {
        "status": "waiting", "created_at": utc_now(), "wait_pid": args.wait_pid,
        "suites": args.suites, "total_runs": 2 * sum(len(rows) for _, rows in selected), "records": [],
    }
    save_state(batch_root, state)
    if args.wait_pid:
        print(f"WAIT for existing experiment pid={args.wait_pid}", flush=True)
        while process_alive(args.wait_pid):
            time.sleep(30)
        print(f"WAIT finished pid={args.wait_pid}; starting paired suite", flush=True)
    state["status"] = "running"
    state["started_at"] = utc_now()
    save_state(batch_root, state)
    for suite, rows in selected:
        for row in rows:
            for method in ("ours", "vanilla_mas"):
                state["current"] = {"suite": suite, "episode_id": row["episode_id"], "method": method}
                save_state(batch_root, state)
                record = run_one(suite, row, method, batch_root)
                state["records"].append(record)
                state["current"] = None
                save_state(batch_root, state)
                time.sleep(args.settle_seconds)
    state["status"] = "finished"
    state["finished_at"] = utc_now()
    save_state(batch_root, state)
    print(
        f"FINISHED runs={state['completed_runs']} passed={state['passed_runs']} "
        f"failed={state['failed_runs']} root={batch_root}",
        flush=True,
    )
    return 0 if state["failed_runs"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
