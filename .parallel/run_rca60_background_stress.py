#!/usr/bin/env python3
"""Run the frozen matched-background cohorts on distinct test workers."""

import argparse
import json
import os
from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from run_team_comparison import PLAN, MODEL, PAIRED, frozen_inputs, read, sha256
from run_rca60_mechanism_study import DESIGN, FIXED4_ARMS, FIXED_CONTROL, FIXED_FOUR_EXPERTS, ONLINE_ARMS, memory_digest
from paper_experiments.common import load_roles, paired_initial_team
from scenario_augmentation.rca60.observations import ROUTES_VISIBLE_GAP, scoped_roles
from scenario_augmentation.rca60.stress import DEFAULT_OUTPUT, SEED

ARMS = (*FIXED4_ARMS, *PAIRED, "mabc_style", "flash", "react")
CLASSIFICATIONS = ("observability", "fault_type", "system_layer")
EPSILON = 0.125
MEMORY_ARMS = (*PAIRED, *ONLINE_ARMS)
DEFAULT_MEMORY = ROOT / "memory_snapshots/rca60_mechanism_archive_v1"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--clusters", required=True)
    parser.add_argument("--single-full-ledger", type=Path)
    parser.add_argument("--dual-full-ledger", type=Path)
    parser.add_argument("--memory-snapshot", type=Path, default=DEFAULT_MEMORY)
    parser.add_argument("--pilot", action="store_true", help="Two matched-branch cases per cohort with Full and mABC-style")
    parser.add_argument("--arms")
    parser.add_argument("--dispatch-arms", help="Run selected methods from the locked matrix now; resume with the same run name")
    parser.add_argument("--cohort", choices=("both", "single", "dual"), default="both")
    parser.add_argument("--case-ids", nargs="+", help="Use the specified cases for a separate paired trial")
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--case-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--classification", choices=CLASSIFICATIONS, default="observability")
    parser.add_argument("--full-epsilon", type=float, default=EPSILON)
    parser.add_argument("--full-max-rounds", type=int, choices=range(1, 6), default=4)
    parser.add_argument("--single-marginal-epsilon", type=float, default=EPSILON)
    parser.add_argument("--dual-marginal-epsilon", type=float, default=EPSILON)
    parser.add_argument("--defer-memory", action="store_true", help="Run only jobs that do not need Embedding; keep the full protocol for resuming")
    preview = parser.add_mutually_exclusive_group()
    preview.add_argument("--dry-run", action="store_true")
    preview.add_argument("--prepare-only", action="store_true", help="Lock the protocol without starting workers")
    args = parser.parse_args()
    if Path(args.run_name).name != args.run_name or args.run_name in {"", ".", ".."}:
        parser.error("Use a single run directory name")
    requested_cases = set(args.case_ids or [])
    if args.case_ids and len(requested_cases) != len(args.case_ids):
        parser.error("Trial case IDs must be distinct")
    default_arms = ("full_paired", "mabc_style") if args.pilot else ARMS
    arms = tuple(args.arms.split(",")) if args.arms else default_arms
    if len(set(arms)) != len(arms) or not set(arms) <= set(ARMS):
        parser.error("Unknown or repeated arm")
    dispatch_arms = set(args.dispatch_arms.split(",")) if args.dispatch_arms else set(arms)
    if not dispatch_arms <= set(arms):
        parser.error("Dispatch methods must belong to the locked matrix")
    if args.defer_memory:
        dispatch_arms.difference_update(MEMORY_ARMS)
    if not dispatch_arms:
        parser.error("There are no selected methods to dispatch")
    marginal_epsilon = {"single": args.single_marginal_epsilon, "dual": args.dual_marginal_epsilon}
    if any(not 0 <= value <= 1 for value in (args.full_epsilon, *marginal_epsilon.values())):
        parser.error("Stopping thresholds must be between zero and one")
    single = args.case_dir.resolve() / "single_cases.json"
    dual = args.case_dir.resolve() / "dual_cases.json"
    single_data, dual_data = read(single), read(dual)
    single_groups = read(DESIGN)["confirmation_batches"]
    single_blocks = []
    for index, groups in enumerate(single_groups, 1):
        block = [row["episode_id"] for row in single_data["cases"] if row["group_id"] in groups]
        random.Random(f"rca60-online-memory:confirmation:{index}").shuffle(block)
        single_blocks.append(block)
    by_panel = {"single": single_data["cases"], "dual": dual_data["episodes"]}
    blocks = single_blocks + dual_data["memory_blocks"]
    roles = scoped_roles(load_roles(args.classification))
    snapshot = args.memory_snapshot.resolve()
    digest = None
    if not args.dry_run:
        digest = memory_digest(snapshot, dual)
        memory_digest(snapshot, DESIGN)
    rng = random.Random(SEED + ":run-order")
    cases = {}
    jobs = []
    inputs = {}
    for panel, rows in by_panel.items():
        if len(rows) != 60:
            raise ValueError(f"Expected sixty {panel} cases")
        rows = sorted(rows, key=lambda row: row["episode_id"])
        rng.shuffle(rows)
        if args.cohort not in {"both", panel}:
            continue
        ledger = args.single_full_ledger if panel == "single" else args.dual_full_ledger
        if args.classification == "observability":
            if ledger:
                for case, item in frozen_inputs(ledger, {row["episode_id"] for row in rows}).items():
                    inputs[case] = {"roster": item["roster"], "snapshot": str(snapshot), "sha256": digest}
            elif not args.dry_run:
                parser.error(f"Provide the {panel} verified Full ledger to lock opening teams")
        if requested_cases:
            rows = [row for row in rows if row["episode_id"] in requested_cases]
        elif args.pilot:
            pilot = {}
            for row in rows:
                if row.get("matched_background") or row.get("background_fault"):
                    pilot.setdefault(row["group_id"], row)
            rows = list(pilot.values())[:2]
        for row in rows:
            case = row["episode_id"]
            cases[case] = panel
            gap = row.get("telemetry_gap", False)
            if type(gap) is not bool and gap != ROUTES_VISIBLE_GAP:
                parser.error(f"Unknown telemetry gap for {case}: {gap!r}")
            if gap and row["visible_application_logs"]:
                parser.error(f"Telemetry gap for {case} requires an empty log scope")
            if args.classification != "observability":
                roster = paired_initial_team(roles, f"0:rca60-{case}-analysis:1", 3)
                inputs[case] = {"roster": [role.id for role in roster], "snapshot": str(snapshot), "sha256": digest}
            environment = {
                "RCA60_CASE_PROFILE": "matched_branch_v1",
                "RCA60_HEALTHY_BACKGROUND": "0" if row.get("matched_background") else "1",
                "RCA60_REPORTER_LOGS_ONLY": "1" if row["observation_scope"] == "reporter_only" else "0",
                "RCA60_BACKGROUND_NEGATIVE_CONTROL": "0",
                "RCA60_TELEMETRY_GAP": gap if gap == ROUTES_VISIBLE_GAP else str(int(gap)),
                "RCA60_OPENING_TRACE_FOLLOWUP": "0",
            }
            for arm in arms:
                job = {"case": case, "arm": arm, "cohort": panel, "environment": environment}
                if arm in PAIRED:
                    job["epsilon"] = args.full_epsilon
                elif arm == "vanilla_marginal_stop":
                    job["epsilon"] = marginal_epsilon[panel]
                jobs.append(job)
    if requested_cases - cases.keys():
        parser.error("Every requested case must exist in the selected cohort")
    rng.shuffle(jobs)
    blocks = [[case for case in block if case in cases] for block in blocks]
    if sorted(case for block in blocks for case in block) != sorted(cases):
        raise ValueError("Memory blocks must partition the selected cases")
    predecessors = {
        f"{case}:{arm}": f"{prior}:{arm}"
        for arm in arms if arm in MEMORY_ARMS for block in blocks for prior, case in zip(block, block[1:])
    }
    wave = {case: index for block in blocks for index, case in enumerate(block)}
    jobs.sort(key=lambda job: (wave[job["case"]], job["arm"] not in MEMORY_ARMS))
    os.environ.update(RCA60_RUN_NAME=args.run_name, RCA60_CASES=",".join(sorted(cases)),
                      RCA60_MODEL=args.model, RCA60_LLM_TEMPERATURE="0", RCA60_EPSILON=str(args.full_epsilon),
                      RCA60_MEMORY_SNAPSHOT=str(snapshot))
    import run_rca60_g001_additive as runner

    clusters = tuple(args.clusters.split(","))
    if len(set(clusters)) != len(clusters) or any(c not in {f"aiops-{i}" for i in "bcdefghijklmnopqrst"} for c in clusters):
        parser.error("Use distinct isolated test clusters aiops-b through aiops-t")
    runner.CLUSTERS = tuple((cluster, ROOT / ".parallel" / f"{cluster}.kubeconfig") for cluster in clusters)
    runner.ARMS = arms
    runner.RETRY_ON_FAILURE_ARMS = set(arms)
    runner.CHECK_PROVIDER_FAILURES = True
    runner.PREDECESSORS = predecessors
    pool = [role.id for role in roles]
    seeds = {}
    for case, item in inputs.items():
        for seed in range(4096):
            roster = paired_initial_team(roles, f"{seed}:rca60-{case}-analysis:1", 3)
            if [role.id for role in roster] == item["roster"]:
                seeds[case] = seed
                break
        else:
            raise ValueError(f"No seeded additive opening matches {case}")

    def command_for(case, arm):
        panel = cases[case]
        method = "ours" if arm in PAIRED else arm if arm in {"mabc_style", "flash", "react"} else "vanilla_mas"
        cmd = [str(runner.PYTHON), "-m", "paper_experiments.run", "--method", method,
               "--provider", "qwen", "--model", args.model, "--repeats", "1",
               "--max-steps", "30" if arm in {"flash", "react"} else "6",
               "--output-root", str(runner.OUTPUT / arm), "--episode-id", case,
               "--plan", str(PLAN if panel == "single" else dual)]
        if method in {"flash", "react", "mabc_style"}:
            return cmd
        item = inputs.get(case, {})
        roster = item.get("roster", pool[:3])[:]
        if arm == FIXED_FOUR_EXPERTS:
            roster.append(random.Random(f"{SEED}:{case}").choice(sorted(set(pool) - set(roster))))
        max_rounds = args.full_max_rounds if arm in PAIRED else 4
        cmd.extend(("--classification", args.classification, "--max-rounds", str(max_rounds), "--max-team-size", str(len(roster))))
        if arm in (*PAIRED, FIXED_CONTROL, FIXED_FOUR_EXPERTS):
            cmd.extend(("--initial-team", *roster))
        else:
            cmd.extend(("--vanilla-seed", str(seeds.get(case, 0))))
        if arm in PAIRED:
            cmd.extend(("--ablation", "static_initial" if arm == "full_frozen_team" else "full", "--lean-full"))
        else:
            cmd.extend(("--ablation", "vanilla" if arm in {FIXED_CONTROL, FIXED_FOUR_EXPERTS} else arm))
        if arm in PAIRED:
            cmd.extend(("--epsilon", str(args.full_epsilon)))
        elif arm == "vanilla_marginal_stop":
            cmd.extend(("--epsilon", str(marginal_epsilon[panel])))
        if arm in MEMORY_ARMS:
            cmd.extend(("--memory-snapshot", str(snapshot), "--online-memory"))
        return cmd

    if not args.dry_run:
        for _, config in runner.CLUSTERS:
            if not config.is_file():
                parser.error(f"Missing worker kubeconfig: {config.name}")
        lock = runner.WORK / "protocol.json"
        sources = [path for folder in (ROOT / "paper_experiments", ROOT / "scenario_augmentation/rca60")
                   for path in sorted(folder.rglob("*.py")) if "tests" not in path.parts]
        sources.extend(sorted((ROOT / "paper_experiments/catalogs").glob("*.yaml")))
        sources.append(Path(runner.__file__))
        protocol = {
            "model": args.model, "temperature": 0, "epsilon": args.full_epsilon, "marginal_epsilon": marginal_epsilon,
            "classification": args.classification, "full_max_rounds": args.full_max_rounds,
            "seed": SEED, "jobs": jobs,
            "full_inputs": {case: inputs[case] for case in sorted(cases)},
            "memory_predecessors": predecessors,
            "case_manifests": {"single": os.path.relpath(single, ROOT), "dual": os.path.relpath(dual, ROOT)},
            "design_sha256": {os.path.relpath(p, ROOT): sha256(p) for p in (single, dual, DESIGN, PLAN)},
            "code_sha256": {str(p.relative_to(ROOT)): sha256(p) for p in (*sources, Path(__file__).resolve())},
        }
        serialized = json.dumps(protocol, ensure_ascii=False, indent=2) + "\n"
        runner.WORK.mkdir(parents=True, exist_ok=True)
        if lock.exists() and lock.read_text(encoding="utf-8") != serialized:
            parser.error("This run directory is locked to a different protocol")
        if not lock.exists():
            lock.write_text(serialized, encoding="utf-8")
        if args.prepare_only:
            print(f"Locked {len(jobs)} jobs in {lock}")
            return 0
    runner.jobs = lambda: [job for job in jobs if job["arm"] in dispatch_arms]
    runner.command_for = command_for
    sys.argv[1:] = ["--dry-run"] if args.dry_run else []
    return runner.main()


if __name__ == "__main__":
    raise SystemExit(main())
