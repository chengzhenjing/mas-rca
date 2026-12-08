#!/usr/bin/env python3
"""Add the pinned official text clients to the three locked RCA studies."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from run_rca60_mechanism_study import DESIGN, PLAN, case_manifest_protocols, cohort
from paper_experiments.common import GROUND_TRUTH
from paper_experiments.official_clients import REVISION, SOURCE_SHA256, source_path

DUAL = ROOT / "experiment_archive/rca60_dual_60/cases.json"
MODEL = "qwen3.8-flash"
METHODS = ("flash", "react")
NATIVE_CONTROLS = ("native_full", "native_fixed4")
SEED = "aiopslab-official-baselines-133-v1"


def design_jobs():
    single = cohort("confirmation", DESIGN)
    dual = cohort("confirmation", DUAL)
    scopes, _ = case_manifest_protocols(DESIGN)
    if len(single) != 60 or len(dual) != 60 or len(GROUND_TRUTH) != 13:
        raise ValueError("Expected the locked 60 + 60 RCA60 cases and native 13")
    cases = {
        row["episode_id"]: ("single", scopes[row["episode_id"]]) for row in single
    }
    cases.update({row["episode_id"]: ("dual", row["observation_scope"]) for row in dual})
    cases.update({case: ("native", "native_read_only") for case in sorted(GROUND_TRUTH)})
    if len(cases) != 133:
        raise ValueError("Overlapping case identifiers")
    jobs = []
    for case, (panel, scope) in cases.items():
        environment = ({
            "AIOPSLAB_DIAGNOSTIC_READ_ONLY": "1",
        } if panel == "native" else {
            "RCA60_CASE_PROFILE": "matched_branch_v1",
            "RCA60_HEALTHY_BACKGROUND": "1" if scope == "reporter_only" else "0",
            "RCA60_REPORTER_LOGS_ONLY": "1" if scope == "reporter_only" else "0",
            "RCA60_TELEMETRY_GAP": "0",
            "RCA60_OPENING_TRACE_FOLLOWUP": "0",
        })
        for arm in (*METHODS, *NATIVE_CONTROLS) if panel == "native" else METHODS:
            jobs.append({"case": case, "arm": arm, "cohort": panel, "environment": environment})
    random.Random(SEED).shuffle(jobs)
    jobs.sort(key=lambda job: job["cohort"] != "native")
    return cases, jobs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-name", default="official_baselines_133_v1")
    parser.add_argument("--clusters", default=",".join(f"aiops-{letter}" for letter in "bcdefghijklmnopqrst"))
    parser.add_argument("--smoke", action="store_true", help="Run the first case for each cohort/method pair")
    parser.add_argument("--panel", choices=("all", "rca60", "native"), default="all")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if Path(args.run_name).name != args.run_name or args.run_name in {"", ".", ".."}:
        parser.error("Use one folder name")

    cases, jobs = design_jobs()
    os.environ.update(
        RCA60_RUN_NAME=args.run_name, RCA60_CASES=",".join(cases), RCA60_MODEL=MODEL,
        RCA60_LLM_TEMPERATURE="0", RCA60_EPSILON="0.075",
    )
    import run_rca60_g001_additive as runner

    runner.ARMS = (*METHODS, *NATIVE_CONTROLS)
    clusters = tuple(
        (name, ROOT / ".parallel" / f"{name}.kubeconfig") for name in args.clusters.split(",")
    )
    if len(dict(clusters)) != len(clusters):
        parser.error("Repeated worker cluster")
    worker_limit = runner.WORK / "max_workers"
    if worker_limit.is_file():
        try:
            limit = int(worker_limit.read_text(encoding="utf-8"))
        except ValueError:
            parser.error(f"{worker_limit} must contain a positive worker count")
        if limit < 1:
            parser.error(f"{worker_limit} must contain a positive worker count")
        clusters = clusters[:limit]
    runner.CLUSTERS = clusters
    if not args.dry_run:
        for method in METHODS:
            source_path(method)
        for _, path in runner.CLUSTERS:
            if not path.is_file():
                parser.error(f"Worker kubeconfig is missing: {path.name}")

    def command_for(case, arm):
        panel, _ = cases[case]
        method = {"native_full": "ours", "native_fixed4": "vanilla_mas"}.get(arm, arm)
        cmd = [
            str(runner.PYTHON), "-m", "paper_experiments.run", "--method", method,
            "--provider", "qwen", "--model", MODEL, "--repeats", "1",
            "--output-root", str(runner.OUTPUT / arm),
            "--max-steps", "30" if arm in METHODS else "6",
        ]
        if panel == "native":
            cmd.extend(("--problem", case))
            if arm in NATIVE_CONTROLS:
                cmd.extend(("--classification", "observability", "--max-rounds", "4", "--max-team-size", "3",
                            "--ablation", "vanilla" if arm == "native_fixed4" else "full"))
        else:
            cmd.extend(("--episode-id", case, "--plan", str(DUAL if panel == "dual" else PLAN)))
        return cmd

    def result_for(case, arm):
        panel, _ = cases[case]
        pattern = f"*/{case}/repeat1/result.json" if panel == "native" else f"{case}/*/rca60-{case}-analysis/repeat1/result.json"
        candidates = list((runner.OUTPUT / arm).glob(pattern))
        return max(candidates, key=lambda path: path.stat().st_mtime) if candidates else None

    protocol = {
        "seed": SEED, "model": MODEL, "temperature": 0, "official_revision": REVISION,
        "source_sha256": SOURCE_SHA256, "cases": cases, "jobs": jobs,
        "design_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (DESIGN, DUAL)},
        "native_full_memory": "fresh per case",
    }
    if not args.dry_run:
        runner.WORK.mkdir(parents=True, exist_ok=True)
        lock = runner.WORK / "protocol.json"
        serialized = json.dumps(protocol, ensure_ascii=False, indent=2) + "\n"
        if lock.exists() and lock.read_text() != serialized:
            parser.error("Existing run has a different locked protocol")
        if not lock.exists():
            lock.write_text(serialized, encoding="utf-8")
    if args.smoke:
        first = {}
        for job in jobs:
            pair = job["cohort"], job["arm"]
            first.setdefault(pair, job)
        jobs = list(first.values())
    if args.panel != "all":
        jobs = [job for job in jobs if (job["cohort"] == "native") == (args.panel == "native")]
    runner.jobs = lambda: jobs
    runner.command_for = command_for
    runner.result_for = result_for
    sys.argv[1:] = ["--dry-run"] if args.dry_run else []
    return runner.main()


if __name__ == "__main__":
    raise SystemExit(main())
