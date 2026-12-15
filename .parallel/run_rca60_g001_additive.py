#!/usr/bin/env python3
"""Run the 18-run RCA60 g001 Vanilla+one matrix on isolated Kind clusters."""

from __future__ import annotations

import argparse
import concurrent.futures
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import threading
import time

ROOT = Path(__file__).resolve().parents[1]
RUN_NAME = os.environ.get("RCA60_RUN_NAME", "rca60_g001_qwen37plus_additive_v1")
MODEL = os.environ.get("RCA60_MODEL", "qwen3.7-plus")
TEMPERATURE = float(os.environ["RCA60_LLM_TEMPERATURE"]) if os.environ.get("RCA60_LLM_TEMPERATURE") is not None else None
WORK = ROOT / ".parallel" / RUN_NAME
LOGS = WORK / "logs"
STATUS = WORK / "status.json"
PLAN = ROOT / "scenario_augmentation/rca60/generated/plan.yaml"
SNAPSHOT = Path(os.environ.get(
    "RCA60_MEMORY_SNAPSHOT",
    ROOT / "memory_snapshots/qwen3.8-flash_original13_forced5_v1",
))
EPSILON = float(os.environ.get("RCA60_EPSILON", "0.075"))
OUTPUT = ROOT / "results" / RUN_NAME
PYTHON = ROOT / "venv/bin/python"
CASES = tuple(filter(None, os.environ.get(
    "RCA60_CASES", "rca-463931,rca-471820,rca-898939",
).split(",")))
SUPPORTED_ARMS = (
    "vanilla",
    "vanilla_dynamic_team",
    "vanilla_marginal_stop",
    "vanilla_memory",
    "vanilla_calibration",
    "full",
)
ARMS = SUPPORTED_ARMS
PREDECESSORS: dict[str, str] = {}
RETRY_ON_FAILURE_ARMS: set[str] = set()
CHECK_PROVIDER_FAILURES = False
CLUSTERS = (
    ("aiops-g", ROOT / ".parallel/aiops-g.kubeconfig"),
    ("aiops-d", ROOT / ".parallel/aiops-d.kubeconfig"),
)
PRINT_LOCK = threading.Lock()


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def save(payload: dict) -> None:
    WORK.mkdir(parents=True, exist_ok=True)
    temporary = STATUS.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(STATUS)


def command_for(case: str, arm: str) -> list[str]:
    if arm not in SUPPORTED_ARMS or case not in CASES:
        raise ValueError(f"Unknown additive run: {case}:{arm}")
    method = "ours" if arm == "full" else "vanilla_mas"
    command = [
        str(PYTHON), "-m", "paper_experiments.run", "--method", method,
        "--provider", "qwen", "--model", MODEL, "--ablation", arm,
        "--classification", "observability", "--episode-id", case, "--plan", str(PLAN),
        "--max-team-size", "3", "--max-rounds", "4", "--max-steps", "6",
        "--repeats", "1", "--output-root", str(OUTPUT / arm),
    ]
    if arm in {"full", "vanilla_memory"}:
        command.extend(["--memory-snapshot", str(SNAPSHOT)])
    if arm in {"full", "vanilla_marginal_stop"}:
        command.extend(["--epsilon", str(EPSILON)])
    return command


def jobs() -> list[dict]:
    return [{"case": case, "arm": arm} for case in CASES for arm in ARMS]


def result_for(case: str, arm: str) -> Path | None:
    pattern = f"{case}/*/rca60-{case}-analysis/repeat1/result.json"
    candidates = list((OUTPUT / arm).glob(pattern))
    return max(candidates, key=lambda path: path.stat().st_mtime) if candidates else None


def execute(job: dict, cluster: str, kubeconfig: Path, earliest_start: float = 0) -> dict:
    delay = earliest_start - time.monotonic()
    if delay > 0:
        time.sleep(delay)
    case, arm = job["case"], job["arm"]
    key = f"{case}:{arm}"
    started = now()
    previous_result = result_for(case, arm)
    command = command_for(case, arm)
    if memory_input := job.get("memory_input"):
        snapshot = Path(memory_input["output_path"])
        if hashlib.sha256((snapshot / "memory.json").read_bytes()).hexdigest() != memory_input["output_sha256"]:
            raise ValueError(f"Invalid predecessor memory snapshot for {key}")
        command[command.index("--memory-snapshot") + 1] = str(snapshot)
    LOGS.mkdir(parents=True, exist_ok=True)
    log_path = LOGS / f"{key.replace(':', '__')}.log"
    env = os.environ.copy()
    env.update(job.get("environment", {}))
    cluster_index = next(index for index, (name, _) in enumerate(CLUSTERS) if name == cluster)
    port_offset = int(os.environ.get("RCA60_WORKER_PORT_OFFSET", "0")) + cluster_index
    env.update({
        "KUBECONFIG": str(kubeconfig),
        "AIOPSLAB_CLUSTER": cluster,
        "AIOPSLAB_PROMETHEUS_PORT": str(32000 + port_offset),
        "AIOPSLAB_JAEGER_PORT": str(16686 + port_offset),
        "PYTHONPATH": str(ROOT) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else ""),
        "PYTHONUNBUFFERED": "1",
    })
    with PRINT_LOCK:
        print(f"START {key} on {cluster}", flush=True)
    with log_path.open("w", encoding="utf-8") as log:
        process = subprocess.run(
            command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, check=False,
        )
    result_path = result_for(case, arm)
    record = {
        "case": case, "arm": arm, "cluster": cluster, "status": "failed",
        "started_at": started, "finished_at": now(), "returncode": process.returncode,
        "command": command, "log_path": str(log_path),
        "result_path": str(result_path) if result_path else None,
        "trace_path": str(result_path.parent / "trace.json") if result_path else None,
    }
    if result_path is None or result_path == previous_result:
        record["error"] = "Missing new result.json"
    else:
        result = json.loads(result_path.read_text(encoding="utf-8"))
        record.update(
            error=result.get("error"), success=result.get("success"),
            score=result.get("rca_succ_stratus"), rounds=result.get("rounds"),
            recovery_passed=((result.get("augmentation") or {}).get("recovery") or {}).get("passed"),
        )
        if CHECK_PROVIDER_FAILURES and result.get("failed_llm_calls"):
            from paper_experiments.common import retryable_provider_failures

            failures = retryable_provider_failures(json.loads(Path(record["trace_path"]).read_text(encoding="utf-8")))
            if failures:
                record.update(provider_failures=failures,
                              error=f"Provider request failed after retries: {'; '.join(failures)}")
        if (process.returncode == 0 and not record["error"]
                and (record["recovery_passed"] is True or "--problem" in command)):
            record["status"] = "completed"
            if "--online-memory" in command:
                lineage = result.get("online_memory")
                source = Path(command[command.index("--memory-snapshot") + 1]) / "memory.json"
                if (not lineage or lineage["input_sha256"] != hashlib.sha256(source.read_bytes()).hexdigest()
                        or lineage["output_count"] != lineage["input_count"] + 1
                        or lineage["output_sha256"] != hashlib.sha256(
                            (Path(lineage["output_path"]) / "memory.json").read_bytes()).hexdigest()):
                    record.update(status="failed", error="Invalid online memory lineage")
                else:
                    record["online_memory"] = lineage
    with PRINT_LOCK:
        print(
            f"END {key} on {cluster}: {record['status']}; "
            f"score={record.get('score')}; error={record.get('error')}", flush=True,
        )
    return record


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.dry_run:
        print(json.dumps({
            "run_name": RUN_NAME, "model": MODEL, "temperature": TEMPERATURE,
            "expected_runs": len(jobs()), "output": str(OUTPUT), "commands": [
                {"case": job["case"], "arm": job["arm"], "command": command_for(job["case"], job["arm"]),
                 **({"environment": job["environment"]} if "environment" in job else {}),
                 **({"after": prev} if (prev := PREDECESSORS.get(f"{job['case']}:{job['arm']}")) else {})}
                for job in jobs()
            ],
        }, ensure_ascii=False, indent=2))
        return 0

    started_at = now()
    runs = {}
    if STATUS.exists():
        previous = json.loads(STATUS.read_text(encoding="utf-8"))
        if (
            previous.get("model") != MODEL
            or previous.get("mode") != "vanilla_plus_one"
            or previous.get("temperature") != TEMPERATURE
            or previous.get("case_ids") != list(CASES)
            or previous.get("epsilon") != EPSILON
            or previous.get("memory_snapshot") != str(SNAPSHOT)
        ):
            raise ValueError("Existing status belongs to a different additive configuration")
        runs = {
            key: row for key, row in previous.get("runs", {}).items()
            if row.get("status") == "completed"
        }
    pending = [job for job in jobs() if f"{job['case']}:{job['arm']}" not in runs]
    decision_report = os.environ.get("RCA60_EARLY_DECISION_REPORT")
    watch_all_arms = os.environ.get("RCA60_STOP_ON_CERTIFIED_RANKING") == "1"
    drain_path = os.environ.get("RCA60_DRAIN_FILE")
    certified = False
    drained = False
    save({
        "started_at": started_at, "updated_at": now(), "mode": "vanilla_plus_one",
        "model": MODEL, "temperature": TEMPERATURE,
        "classification": "observability", "epsilon": EPSILON,
        "memory_snapshot": str(SNAPSHOT), "case_ids": list(CASES),
                    "expected_runs": len(jobs()), "runs": runs,
    })
    running = {}
    retried = set()
    available = list(CLUSTERS)
    stagger = float(os.environ.get("RCA60_WORKER_START_STAGGER_SECONDS", "0"))
    if not math.isfinite(stagger) or stagger < 0:
        raise ValueError("RCA60_WORKER_START_STAGGER_SECONDS must be a finite nonnegative duration")
    started = time.monotonic()
    first_start = {cluster: started + index * stagger for index, (cluster, _) in enumerate(CLUSTERS)}
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(CLUSTERS)) as pool:
        while pending or running:
            if pending and drain_path and Path(drain_path).is_file():
                print(f"Draining workers with {len(pending)} runs still pending.", flush=True)
                pending.clear()
                drained = True
            if decision_report and pending and (ARMS == ("full",) or watch_all_arms) and Path(decision_report).is_file():
                proof = json.loads(Path(decision_report).read_text(encoding="utf-8"))
                margins = proof.get("vs_full", {})
                run_field = "revised_full_run" if ARMS == ("full",) else "run_name"
                certified = (proof.get(run_field) == RUN_NAME and len(margins) == 6
                             and proof.get("expected_runs") == 7 * len(CASES)
                             and proof.get("eligible_for_early_conclusion") is True
                             and all(pair["final_margin_min"] > 0 for pair in margins.values()))
                if certified:
                    print(f"Final ranking certified; skipped {len(pending)} pending runs.", flush=True)
                    pending.clear()
            while pending and available:
                ready_index = next((i for i, job in enumerate(pending)
                                    if not (prev := PREDECESSORS.get(f"{job['case']}:{job['arm']}"))
                                    or runs.get(prev, {}).get("status") == "completed"), None)
                if ready_index is None:
                    break
                job = pending.pop(ready_index)
                if prev := PREDECESSORS.get(f"{job['case']}:{job['arm']}"):
                    job["memory_input"] = runs[prev]["online_memory"]
                cluster, kubeconfig = available.pop(0)
                future = pool.submit(execute, job, cluster, kubeconfig, first_start[cluster])
                running[future] = (job, cluster, kubeconfig)
            if not running:
                break
            done, _ = concurrent.futures.wait(
                running, return_when=concurrent.futures.FIRST_COMPLETED,
            )
            for future in done:
                job, cluster, kubeconfig = running.pop(future)
                available.append((cluster, kubeconfig))
                key = f"{job['case']}:{job['arm']}"
                try:
                    runs[key] = future.result()
                except Exception as exc:
                    runs[key] = {
                        **job, "cluster": cluster, "status": "failed",
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                if (job["arm"] in RETRY_ON_FAILURE_ARMS and key not in retried and not drained
                        and runs[key]["status"] == "failed" and runs[key].get("returncode") != 75):
                    # An invalid setup must not stall a dependent memory chain for an entire pass.
                    retried.add(key)
                    pending.insert(0, job)
                save({
                    "started_at": started_at, "updated_at": now(), "mode": "vanilla_plus_one",
                    "model": MODEL, "temperature": TEMPERATURE,
                    "classification": "observability", "epsilon": EPSILON,
                    "memory_snapshot": str(SNAPSHOT), "case_ids": list(CASES),
                    "expected_runs": len(jobs()), "runs": runs,
                })
    selected = {f"{job['case']}:{job['arm']}" for job in jobs()}
    completed = sum(runs.get(key, {}).get("status") == "completed" for key in selected)
    print(f"FINISHED: {completed}/{len(selected)} completed", flush=True)
    return 0 if certified or drained or completed == len(selected) else 1


if __name__ == "__main__":
    raise SystemExit(main())
