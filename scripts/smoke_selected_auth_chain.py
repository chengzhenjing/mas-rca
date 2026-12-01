#!/usr/bin/env python3
"""Smoke-test the Social Network authentication-chain episode without LLM calls."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

from aiopslab.orchestrator.orchestrator import Orchestrator
from paper_experiments.runner import _cleanup
from scenario_augmentation.paired_cases.selected_single_fault import (
    SelectedSingleFaultEpisode,
    load_episode,
)
from scenario_augmentation.smoke_episode import post_cleanup_state


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PLAN = ROOT / "scenario_augmentation/paired_cases/selected_test_plan.yaml"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=DEFAULT_PLAN)
    parser.add_argument("--episode-id", default="rc23_auth_chain--r001")
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()

    episode = SelectedSingleFaultEpisode(load_episode(args.plan, args.episode_id))
    folder = args.output_root / args.episode_id
    folder.mkdir(parents=True, exist_ok=False)
    orch = Orchestrator(results_dir=folder)
    orch.register_agent(None, name="selected-auth-smoke")
    report = {
        "episode_id": args.episode_id,
        "started_at": datetime.now(timezone.utc).isoformat(),
        "llm_used": False,
        "status": "running",
    }
    try:
        print(f"SMOKE START {args.episode_id}", flush=True)
        orch.init_problem(episode.problem_id, start_scenario=episode.start)
        baseline = episode.report.get("auth_baseline_verification")
        report["baseline_passed"] = (
            baseline.get("passed") is True if baseline is not None else None
        )
        report["fault_passed"] = episode.report.get(
            "fault_verification", {}
        ).get("passed") is True
        episode.finish()
        report["recovery_passed"] = episode.report.get(
            "recovery_verification", {}
        ).get("passed") is True
        report["status"] = (
            "passed"
            if report["baseline_passed"] is not False
            and report["fault_passed"]
            and report["recovery_passed"]
            else "failed"
        )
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
        report["post_cleanup"] = post_cleanup_state(episode.namespace)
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
        (folder / "smoke.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(
            f"SMOKE END {args.episode_id}: {report['status']}; "
            f"baseline={report.get('baseline_passed')}; "
            f"fault={report.get('fault_passed')}; "
            f"recovery={report.get('recovery_passed')}; "
            f"cleanup={report['post_cleanup_passed']}",
            flush=True,
        )
        if report.get("error"):
            print(report["error"], flush=True)
    return 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
