#!/usr/bin/env python3
"""Run augmentation lifecycle smoke tests without making LLM calls."""

from __future__ import annotations

import argparse
import json
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

from aiopslab.orchestrator.orchestrator import Orchestrator
from paper_experiments.runner import _cleanup
from scenario_augmentation.episode import Episode
from scenario_augmentation.target_topology_adapter import DEFAULT_PLAN, load_episode

DEFAULT_EPISODES = [
    "assign_nonexistent_node_user--target-single_replica--r001",
    "assign_nonexistent_node_user--workload-burst--r001",
    "assign_nonexistent_node_user--timing-transient--r001",
]


def kubectl_json(*args: str) -> dict:
    result = subprocess.run(
        ["kubectl", *args, "-o", "json"], text=True, capture_output=True, timeout=30
    )
    if result.returncode:
        return {"error": result.stderr.strip()}
    return json.loads(result.stdout)


def post_cleanup_state(namespace: str, timeout_s: int = 90) -> dict:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        pods = kubectl_json("get", "pods", "-n", namespace).get("items", [])
        if not pods:
            break
        time.sleep(2)
    deployments = kubectl_json("get", "deployments", "-n", namespace).get("items", [])
    jobs = kubectl_json("get", "jobs", "-n", namespace).get("items", [])
    configmaps = kubectl_json("get", "configmaps", "-n", namespace).get("items", [])
    return {
        "pod_count": len(pods),
        "deployments": [item["metadata"]["name"] for item in deployments],
        "jobs": [item["metadata"]["name"] for item in jobs],
        "paper_configmaps": [
            item["metadata"]["name"]
            for item in configmaps
            if item["metadata"]["name"].startswith("paper-wrk-")
        ],
    }


def scenario_checks(episode: Episode) -> dict:
    variation = episode.row["variation"]
    if variation == "target:single_replica":
        return {"target_verified": episode.report.get("target_verification", {}).get("passed") is True}
    if variation == "workload:burst":
        phases = episode.report.get("workload", {}).get("phases", [])
        peak = next((item for item in phases if item["name"] == "peak"), None)
        return {
            "all_phases_measured": len(phases) == 14,
            "peak_rate_recorded": bool(peak and peak["rate"] == 30),
            # 故障期间请求失败或高延迟都可能使吞吐量为零；冒烟测试只验证测量结果存在。
            "peak_measurement_present": bool(
                peak and isinstance(peak.get("requests_per_second"), (int, float))
            ),
        }
    if variation == "timing:transient":
        events = episode.report.get("events", {})
        return {
            "injection_executed": "injection_returned" in events,
            "scheduled_recovery_executed": "recovery_returned" in events,
            "pods_ready_after_recovery": episode.report.get("recovery_pods_ready") is True,
        }
    raise ValueError(f"No smoke assertion for {variation}")


def run_one(plan: Path, episode_id: str, output_root: Path) -> dict:
    episode = Episode(load_episode(plan, episode_id))
    folder = output_root / episode_id
    folder.mkdir(parents=True, exist_ok=False)
    orch = Orchestrator(results_dir=folder)
    orch.register_agent(None, name="scenario-smoke")
    report = {
        "episode_id": episode_id,
        "started_at": datetime.now(timezone.utc).isoformat(),
        "llm_used": False,
        "status": "running",
    }
    try:
        orch.init_problem(episode.problem_id, start_scenario=episode.start)
        episode.finish()
        report["checks"] = scenario_checks(episode)
        report["status"] = "passed" if all(report["checks"].values()) else "failed"
    except Exception as exc:
        report["status"] = "error"
        report["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        try:
            episode.abort()
        except Exception as exc:
            report["status"] = "error"
            report["recovery_error"] = f"{type(exc).__name__}: {exc}"
        try:
            _cleanup(orch, native_recovery=False)
        except Exception as exc:
            report["status"] = "error"
            report["cleanup_error"] = f"{type(exc).__name__}: {exc}"
        report["post_cleanup"] = post_cleanup_state(episode.row["ground_truth"]["namespace"])
        cleanup = report["post_cleanup"]
        report["post_cleanup_passed"] = (
            cleanup["pod_count"] == 0
            and not cleanup["deployments"]
            and not cleanup["jobs"]
            and not cleanup["paper_configmaps"]
        )
        if not report["post_cleanup_passed"]:
            report["status"] = "failed"
        report["augmentation"] = episode.report
        report["finished_at"] = datetime.now(timezone.utc).isoformat()
        (folder / "smoke.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=DEFAULT_PLAN)
    parser.add_argument("--episode-id", action="append", dest="episode_ids")
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()
    args.output_root.mkdir(parents=True, exist_ok=False)
    reports = []
    for episode_id in args.episode_ids or DEFAULT_EPISODES:
        print(f"SMOKE START {episode_id}", flush=True)
        report = run_one(args.plan, episode_id, args.output_root)
        reports.append(report)
        print(f"SMOKE END {episode_id}: {report['status']}", flush=True)
    summary = {
        "llm_used": False,
        "total": len(reports),
        "passed": sum(item["status"] == "passed" for item in reports),
        "results": [
            {
                "episode_id": item["episode_id"],
                "status": item["status"],
                "checks": item.get("checks"),
                "post_cleanup_passed": item.get("post_cleanup_passed"),
                "error": item.get("error"),
                "recovery_error": item.get("recovery_error"),
                "cleanup_error": item.get("cleanup_error"),
            }
            for item in reports
        ],
    }
    (args.output_root / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return 0 if summary["passed"] == summary["total"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
