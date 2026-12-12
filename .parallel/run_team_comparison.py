#!/usr/bin/env python3
"""Run paired Full team controls, mABC-style, and native additive ablations."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from run_official_baseline_study import DESIGN, DUAL, MODEL, PLAN, design_jobs

PAIRED = ("full_paired", "full_frozen_team")
COMPARISONS = (*PAIRED, "mabc_style")
NATIVE_ADDITIONS = ("vanilla_dynamic_team", "vanilla_marginal_stop", "vanilla_calibration", "vanilla_memory")
NATIVE_ONLINE = ("vanilla_calibration", "vanilla_memory")
SEED = "aiopslab-team-comparison-133-v1"
EMPTY_MEMORY = b"[]\n"
SOURCE_FILES = (
    "paper_experiments/common.py", "paper_experiments/core.py", "paper_experiments/runner.py",
    "paper_experiments/run.py", "paper_experiments/vanilla_mas.py", "paper_experiments/static_mas.py",
    "paper_experiments/dual_evidence.py", "paper_experiments/memory_evidence.py", "paper_experiments/multi_root.py",
    "paper_experiments/catalogs/observability.yaml", "paper_experiments/catalogs/mabc.yaml",
    "scenario_augmentation/rca60/observations.py", "aiopslab/orchestrator/action_backend.py",
)


def read(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def frozen_inputs(path: Path, cases: set[str]) -> dict:
    """Use each archived Full run's pre-case memory and actual opening roster."""
    status = read(path)["runs"]
    inputs = {}
    for case in sorted(cases):
        row = status[f"{case}:full"]
        result = read(Path(row["result_path"]))
        trace = read(Path(row["trace_path"]))
        config = result["config"]
        roster = config["initial_team"]
        lineage = result["online_memory"]
        command = row["command"]
        snapshot = Path(command[command.index("--memory-snapshot") + 1])
        memory = snapshot / "memory.json"
        if (row["status"] != "completed" or result["episode_id"] != case or result["model"] != MODEL
                or result["error"] or not config["lean_full"] or config["freeze_team"]
                or len(set(roster)) != 3 or trace["rounds"][0]["team"] != roster
                or config["max_rounds"] != 4 or config["max_steps"] != 6
                or sha256(memory) != lineage["input_sha256"]
                or any(record.get("problem_id") == result["problem_id"] for record in read(memory))):
            raise ValueError(f"Invalid archived Full inputs for {case}")
        inputs[case] = {"roster": roster, "snapshot": str(snapshot), "sha256": lineage["input_sha256"]}
    return inputs


def jobs_for_study() -> tuple[dict, list, list]:
    cases, reference_jobs = design_jobs()
    environment = {job["case"]: job["environment"] for job in reference_jobs}
    rng = random.Random(SEED)
    ordered = sorted(cases)
    rng.shuffle(ordered)
    jobs = []
    for case in ordered:
        panel = cases[case][0]
        arms = list((*COMPARISONS, *NATIVE_ADDITIONS) if panel == "native" else COMPARISONS)
        rng.shuffle(arms)
        jobs.extend({"case": case, "arm": arm, "cohort": panel, "environment": environment[case]} for arm in arms)
    return cases, jobs, [case for case in ordered if cases[case][0] == "native"]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--clusters", required=True)
    parser.add_argument("--panel", choices=("all", "native", "rca60"), default="all")
    parser.add_argument("--single-full-ledger", type=Path)
    parser.add_argument("--dual-full-ledger", type=Path)
    parser.add_argument("--smoke", action="store_true", help="Run the first case from each selected cohort")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if Path(args.run_name).name != args.run_name or args.run_name in {"", ".", ".."}:
        parser.error("Use one folder name")
    if not args.dry_run and (args.single_full_ledger is None or args.dual_full_ledger is None):
        parser.error("Provide both verified Full ledgers to lock the opening teams and memory inputs")

    cases, jobs, native_order = jobs_for_study()
    empty = ROOT / ".parallel" / "team_comparison_inputs" / "empty_memory"
    ordered_inputs = {}
    for panel, path in (("single", args.single_full_ledger), ("dual", args.dual_full_ledger)):
        if path:
            ordered_inputs.update(frozen_inputs(path, {case for case, (group, _) in cases.items() if group == panel}))
    os.environ.update(RCA60_RUN_NAME=args.run_name, RCA60_CASES=",".join(sorted(cases)),
                      RCA60_MODEL=MODEL, RCA60_LLM_TEMPERATURE="0", RCA60_EPSILON="0.075",
                      RCA60_MEMORY_SNAPSHOT=str(empty))
    import run_rca60_g001_additive as runner

    clusters = args.clusters.split(",")
    extra_workers = runner.WORK / "extra_workers"
    if extra_workers.is_file():
        clusters.extend(extra_workers.read_text(encoding="utf-8").split())
    if len(set(clusters)) != len(clusters) or any(name not in {f"aiops-{c}" for c in "bcdefghijklmnopqrst"} for name in clusters):
        parser.error("Use distinct study worker clusters aiops-b through aiops-t")
    runner.CLUSTERS = tuple((name, ROOT / ".parallel" / f"{name}.kubeconfig") for name in clusters)
    runner.ARMS = (*COMPARISONS, *NATIVE_ADDITIONS)
    runner.RETRY_ON_FAILURE_ARMS = set(NATIVE_ONLINE)
    runner.PREDECESSORS = {
        f"{case}:{arm}": f"{prior}:{arm}"
        for arm in NATIVE_ONLINE for prior, case in zip(native_order, native_order[1:])
    }

    def command_for(case, arm):
        panel = cases[case][0]
        method = "ours" if arm in PAIRED else "mabc_style" if arm == "mabc_style" else "vanilla_mas"
        cmd = [str(runner.PYTHON), "-m", "paper_experiments.run", "--method", method,
               "--provider", "qwen", "--model", MODEL, "--repeats", "1", "--max-steps", "6",
               "--output-root", str(runner.OUTPUT / arm)]
        if panel == "native":
            cmd.extend(("--problem", case))
        else:
            cmd.extend(("--episode-id", case, "--plan", str(DUAL if panel == "dual" else PLAN)))
        if arm == "mabc_style":
            return cmd
        cmd.extend(("--classification", "observability", "--max-rounds", "4", "--max-team-size", "3"))
        if arm in PAIRED:
            cmd.extend(("--ablation", "static_initial" if arm == "full_frozen_team" else "full"))
            snapshot = empty
            if panel != "native":
                item = ordered_inputs.get(case)
                snapshot = item["snapshot"] if item else f"<verified Full memory input: {case}>"
                roster = item["roster"] if item else ["<verified Full opening roster>"]
                cmd.extend(("--lean-full", "--initial-team", *roster))
            cmd.extend(("--memory-snapshot", str(snapshot), "--online-memory"))
        else:
            cmd.extend(("--ablation", arm))
            if arm in NATIVE_ONLINE:
                cmd.extend(("--memory-snapshot", str(empty), "--online-memory"))
        return cmd

    def result_for(case, arm):
        pattern = (f"*/{case}/repeat1/result.json" if cases[case][0] == "native"
                   else f"{case}/*/rca60-{case}-analysis/repeat1/result.json")
        return max((runner.OUTPUT / arm).glob(pattern), key=lambda path: path.stat().st_mtime, default=None)

    protocol = {
        "seed": SEED, "model": MODEL, "temperature": 0, "cases": cases, "jobs": jobs,
        "native_order": native_order, "native_empty_sha256": hashlib.sha256(EMPTY_MEMORY).hexdigest(),
        "full_inputs": ordered_inputs,
        "design_sha256": {str(path.relative_to(ROOT)): sha256(path)
                          for path in (PLAN, DESIGN, DUAL, DESIGN.with_name("cases.json"))},
        "source_sha256": {name: sha256(ROOT / name) for name in SOURCE_FILES},
    }
    if not args.dry_run:
        for _, config in runner.CLUSTERS:
            if not config.is_file():
                parser.error(f"Worker kubeconfig is missing: {config.name}")
        empty.mkdir(parents=True, exist_ok=True)
        seed = empty / "memory.json"
        if not seed.exists():
            seed.write_bytes(EMPTY_MEMORY)
        if seed.read_bytes() != EMPTY_MEMORY:
            parser.error("The native study requires a frozen empty memory seed")
        runner.WORK.mkdir(parents=True, exist_ok=True)
        lock = runner.WORK / "protocol.json"
        serialized = json.dumps(protocol, ensure_ascii=False, indent=2) + "\n"
        if lock.exists() and lock.read_text(encoding="utf-8") != serialized:
            parser.error("This run name is locked to different inputs")
        if not lock.exists():
            lock.write_text(serialized, encoding="utf-8")
    if args.smoke:
        first = {}
        for job in jobs:
            first.setdefault(job["cohort"], job["case"])
        jobs = [job for job in jobs if job["case"] == first[job["cohort"]]]
    if args.panel != "all":
        jobs = [job for job in jobs if (job["cohort"] == "native") == (args.panel == "native")]
    runner.jobs = lambda: jobs
    runner.command_for = command_for
    runner.result_for = result_for
    sys.argv[1:] = ["--dry-run"] if args.dry_run else []
    return runner.main()


if __name__ == "__main__":
    raise SystemExit(main())
