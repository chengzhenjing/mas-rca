#!/usr/bin/env python3
"""Collect read-only progress for the remote RCA60 g001 additive matrix."""

from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shlex
import subprocess

ROOT = Path(__file__).resolve().parents[1]
RUN_NAME = os.environ.get("RCA60_RUN_NAME", "rca60_g001_qwen37plus_additive_v1")
WORK = ROOT / ".parallel" / RUN_NAME
STATUS = WORK / "status.json"
SUMMARY = WORK / "additive_summary.json"
MONITOR_STATE = WORK / "monitor_state.json"
SERVICE = os.environ.get("RCA60_SERVICE", "aiopslab-rca60-additive.service")
PYTHON = ROOT / "venv/bin/python"
SUMMARIZER = ROOT / ".parallel/summarize_rca60_g001_additive.py"
CASES = tuple(filter(None, os.environ.get(
    "RCA60_CASES", "rca-463931,rca-471820,rca-898939",
).split(",")))
ARMS = (
    "vanilla",
    "vanilla_dynamic_team",
    "vanilla_marginal_stop",
    "vanilla_memory",
    "vanilla_calibration",
    "full",
)
EXPECTED = [f"{case}:{arm}" for case in CASES for arm in ARMS]


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def run(command: list[str], timeout: int = 30) -> subprocess.CompletedProcess:
    return subprocess.run(command, cwd=ROOT, text=True, capture_output=True, timeout=timeout, check=False)


def belongs_to_this_project(tokens: list[str]) -> bool:
    """Separate otherwise identical episode IDs running in isolated project roots."""
    try:
        output = Path(tokens[tokens.index("--output-root") + 1]).resolve()
    except (ValueError, IndexError):
        return False
    results = (ROOT / "results").resolve()
    return output == results or results in output.parents


def active_from_processes() -> tuple[list[dict], int, list[str]]:
    result = run(["ps", "-eo", "pid=,args="])
    if result.returncode != 0:
        return [], 0, [f"ps failed: {result.stderr.strip()}"]
    active = []
    process_count = 0
    for line in result.stdout.splitlines():
        if "paper_experiments.run" not in line:
            continue
        try:
            pid_text, command_text = line.strip().split(None, 1)
            tokens = shlex.split(command_text)
            if not belongs_to_this_project(tokens):
                continue
            process_count += 1
            episode = tokens[tokens.index("--episode-id") + 1]
            arm = tokens[tokens.index("--ablation") + 1]
            active.append({"run": f"{episode}:{arm}", "pid": int(pid_text)})
        except (ValueError, IndexError):
            active.append({"run": "unparsed", "command": line.strip()})
    return active, process_count, []


def main() -> None:
    errors: list[str] = []
    status = load(STATUS) if STATUS.exists() else {"runs": {}}
    records = status.get("runs") or {}
    completed = sorted(key for key, row in records.items() if row.get("status") == "completed")
    failed = sorted(key for key, row in records.items() if row.get("status") == "failed")
    active, process_count, process_errors = active_from_processes()
    errors.extend(process_errors)
    active_keys = sorted({item["run"] for item in active if item["run"] in EXPECTED})
    unfinished = [key for key in EXPECTED if key not in completed and key not in failed]
    pending = [key for key in unfinished if key not in active_keys]

    service_show = run([
        "systemctl", "show", SERVICE, "--no-pager", "--property",
        "ActiveState,SubState,MainPID,ExecMainStartTimestamp,NRestarts",
    ])
    service_active = run(["systemctl", "is-active", SERVICE])
    journal = run(["journalctl", "-u", SERVICE, "-n", "30", "--no-pager", "-o", "short-iso"])
    for name, result in (("systemctl show", service_show), ("systemctl is-active", service_active), ("journalctl", journal)):
        if result.returncode != 0:
            errors.append(f"{name} failed: {result.stderr.strip()}")
    service = {
        "name": SERVICE,
        "is_active": service_active.stdout.strip() or None,
        "properties": dict(
            line.split("=", 1) for line in service_show.stdout.splitlines() if "=" in line
        ),
        "experiment_processes": process_count,
    }
    journal_lines = journal.stdout.splitlines()
    recent_events = [
        line for line in journal_lines
        if any(marker in line for marker in ("START ", "END ", "FINISHED", "Failed", "failed", "error", "Error"))
    ][-20:]

    summary = None
    summary_run = run([str(PYTHON), str(SUMMARIZER)], timeout=120)
    if summary_run.returncode != 0:
        errors.append(f"summarizer failed: {(summary_run.stderr or summary_run.stdout).strip()[-2000:]}")
    elif SUMMARY.exists():
        summary = load(SUMMARY)
    else:
        errors.append("summarizer succeeded but additive_summary.json is missing")

    previous = load(MONITOR_STATE) if MONITOR_STATE.exists() else {"seen_terminal": {}}
    seen = previous.get("seen_terminal") or {}
    current_terminal = {
        key: f"{records[key].get('status')}:{records[key].get('finished_at')}"
        for key in completed + failed
    }
    newly_completed = [] if not seen else [key for key in completed if seen.get(key) != current_terminal[key]]
    newly_failed = [] if not seen else [key for key in failed if seen.get(key) != current_terminal[key]]
    MONITOR_STATE.write_text(json.dumps({
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "seen_terminal": current_terminal,
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    failed_details = [
        {
            "run": key,
            "cluster": records[key].get("cluster"),
            "error": records[key].get("error"),
            "returncode": records[key].get("returncode"),
            "recovery_passed": records[key].get("recovery_passed"),
            "log_path": records[key].get("log_path"),
        }
        for key in failed
    ]
    payload = {
        "collected_at": datetime.now(timezone.utc).isoformat(),
        "run_name": WORK.name,
        "model": status.get("model"),
        "expected_runs": status.get("expected_runs", len(EXPECTED)),
        "counts": {
            "completed": len(completed),
            "failed": len(failed),
            "active": len(active_keys),
            "pending": len(pending),
        },
        "completed": completed,
        "failed": failed,
        "failed_details": failed_details,
        "active": active,
        "pending": pending,
        "newly_completed": newly_completed,
        "newly_failed": newly_failed,
        "status_updated_at": status.get("updated_at"),
        "service": service,
        "recent_events": recent_events,
        "recent_journal": journal_lines[-30:],
        "summary": summary,
        "all_finished": not unfinished,
        "errors": errors,
    }
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
