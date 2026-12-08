#!/usr/bin/env python3
"""Run a locked RCA60 cohort with additive and fixed-round controls."""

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

from scenario_augmentation.rca60.evaluation import expand_groups  # noqa: E402
from scenario_augmentation.rca60.case_profile import profile_episode  # noqa: E402
from scenario_augmentation.rca60.dual import DUAL_MODE, validate_plan  # noqa: E402
from scenario_augmentation.rca60.observations import scoped_roles  # noqa: E402
from paper_experiments.common import load_roles, paired_initial_team  # noqa: E402

PLAN = ROOT / "scenario_augmentation/rca60/generated/plan.yaml"
DESIGN = ROOT / "experiment_archive/rca60_current_60/design.json"
FIXED_CONTROL = "vanilla_fixed4"
FIXED_FOUR_EXPERTS = "vanilla_fixed4_experts4"
ONLINE_ARMS = ("vanilla_calibration", "vanilla_memory")
LEGACY_FIXED4_ARMS = (FIXED_CONTROL, "vanilla_dynamic_team", "vanilla_marginal_stop", *ONLINE_ARMS)
FIXED4_ARMS = (*LEGACY_FIXED4_ARMS, FIXED_FOUR_EXPERTS)
MODEL = "qwen3.8-flash"


def case_manifest_protocols(design_path: Path) -> tuple[dict[str, str], str | None]:
    design_bytes = design_path.read_bytes()
    design = json.loads(design_bytes)
    if design.get("mode") == DUAL_MODE:
        return {case["episode_id"]: case["observation_scope"] for case in design["episodes"]}, hashlib.sha256(
            design_bytes
        ).hexdigest()
    name = design.get("case_manifest")
    if not name:
        return {}, None
    raw = design_path.with_name(name).read_bytes()
    cases = json.loads(raw)["cases"]
    scopes = {case["episode_id"]: case["observation_scope"] for case in cases}
    if len(scopes) != len(cases) or set(scopes.values()) - {"reporter_only", "scoped_all_services"}:
        raise ValueError("Expected unique cases with supported observation scopes")
    return scopes, hashlib.sha256(raw).hexdigest()


def cohort(split: str, design_path: Path = DESIGN) -> list[dict]:
    design = json.loads(design_path.read_text(encoding="utf-8"))
    if design.get("mode") == DUAL_MODE:
        if split != "confirmation" or hashlib.sha256(PLAN.read_bytes()).hexdigest() != design["source_sha256"]:
            raise ValueError("The dual plan requires the locked confirmation source")
        validate_plan(design)
        return design["episodes"]
    if design["schema_version"] != 1 or hashlib.sha256(PLAN.read_bytes()).hexdigest() != design["plan_sha256"]:
        raise ValueError("The locked cohort does not match the RCA60 plan")
    development = set(design["development_groups"])
    confirmation = set(design["confirmation_groups"])
    if development & confirmation or "g001" in development | confirmation:
        raise ValueError("The development, confirmation, and memory groups must be disjoint")
    episodes = expand_groups(PLAN, design[f"{split}_groups"])
    if len(episodes) != 3 * len(design[f"{split}_groups"]):
        raise ValueError("Each cohort group must retain all three cases")
    episodes = [profile_episode(episode, design.get("case_profile")) for episode in episodes]
    scopes, _ = case_manifest_protocols(design_path)
    if scopes and (split != "confirmation" or set(scopes) != {row["episode_id"] for row in episodes}):
        raise ValueError("The case manifest must match the confirmation cohort")
    return episodes


def memory_digest(snapshot: Path, design_path: Path = DESIGN) -> str:
    manifest = json.loads((snapshot / "manifest.json").read_text(encoding="utf-8"))
    records_path = snapshot / "memory.json"
    records = json.loads(records_path.read_text(encoding="utf-8"))
    expected = set(manifest["source_groups"])
    actual = {row["context"]["namespace"].removeprefix("rca60-") for row in records}
    design = json.loads(design_path.read_text(encoding="utf-8"))
    if design.get("mode") == DUAL_MODE:
        evaluation = {row["source_group_id"] for row in design["episodes"]}
    else:
        evaluation = set(design["development_groups"]) | set(design["confirmation_groups"])
    if (not manifest["complete"] or not records or len(records) != manifest["record_count"]
            or expected != actual or actual & evaluation):
        raise ValueError("The historical records must match their manifest and exclude all study groups")
    digest = hashlib.sha256(records_path.read_bytes()).hexdigest()
    if design.get("mode") == DUAL_MODE and digest != design["frozen_memory_sha256"]:
        raise ValueError("The dual study must start from its frozen memory snapshot")
    return digest


def opening_rosters(design: dict, episodes: list[dict]) -> dict:
    missing_tools = design.get("opening_missing_tool", {})
    if not missing_tools:
        return {}
    groups = set(design["development_groups"]) | set(design["confirmation_groups"])
    if set(missing_tools) != groups:
        raise ValueError("Every group in the stress study must have one declared missing tool")
    roles = scoped_roles(load_roles("observability"))
    rosters = {}
    for group, tool in missing_tools.items():
        eligible = [role.id for role in roles if tool not in (role.tools or ())]
        if len(eligible) < 3 or len(eligible) == len(roles):
            raise ValueError(f"The full pool must offer {tool} while the opening team omits it")
        rosters[group] = random.Random(f"rca60-stress-roster:{group}").sample(eligible, 3)

    settings = {}
    for episode in episodes:
        case, group = episode["episode_id"], episode["group_id"]
        target = rosters[group]
        for seed in range(4096):
            selected = paired_initial_team(roles, f"{seed}:{episode['problem_id']}:1", 3)
            if [role.id for role in selected] == target:
                settings[case] = {"seed": seed, "roles": target, "missing_tool": missing_tools[group]}
                break
        else:
            raise ValueError(f"Could not find a stable seed for the agreed opening roster: {case}")
    return settings


def configure(args, episodes, openings, design, memory_blocks, four_expert_rosters, case_scopes):
    if "observation_scope" in design:
        if design["observation_scope"] != "reporter_only" or design.get("case_profile") != "matched_branch_v1":
            raise ValueError("Reporter-only scope requires the matched-branch runtime profile")
        os.environ.update(RCA60_REPORTER_LOGS_ONLY="1", RCA60_HEALTHY_BACKGROUND="1")
    os.environ.update(
        RCA60_RUN_NAME=args.run_name,
        RCA60_CASES=",".join(row["episode_id"] for row in episodes),
        RCA60_MODEL=args.model,
        RCA60_LLM_TEMPERATURE="0",
        RCA60_EPSILON="0.075",
        RCA60_MEMORY_SNAPSHOT=str(args.memory_snapshot.resolve()),
        RCA60_BACKGROUND_NEGATIVE_CONTROL="1" if design.get("background_negative_control") else "0",
        RCA60_CASE_PROFILE=design.get("case_profile", ""),
        RCA60_OPENING_TRACE_FOLLOWUP="1" if args.opening_trace_followup or design.get("opening_trace_followup") else "0",
    )
    import run_rca60_g001_additive as runner

    if design.get("mode") == DUAL_MODE:
        runner.PLAN = args.design.resolve()
    base_command = runner.command_for
    original_jobs = runner.jobs
    default_arms = (*runner.ARMS, FIXED_CONTROL)
    comparison = (
        ("full",) if args.route_full_only or (args.full_only and args.fixed4_additive)
        else (*FIXED4_ARMS, "full") if args.with_full else FIXED4_ARMS
    )
    online_arms = (*ONLINE_ARMS, "full") if args.with_full else ONLINE_ARMS
    runner.ARMS = comparison if args.fixed4_additive else (
        tuple(args.arms.split(",")) if args.arms else default_arms
    )
    allowed = comparison if args.fixed4_additive else default_arms
    if len(set(runner.ARMS)) != len(runner.ARMS) or not set(runner.ARMS) <= set(allowed):
        raise ValueError(f"Use each of these conditions at most once: {', '.join(default_arms)}")
    runner.PREDECESSORS = {
        f"{case}:{arm}": f"{before}:{arm}"
        for arm in online_arms for block in memory_blocks for before, case in zip(block, block[1:])
    }

    def command_for(case, arm):
        fixed = arm in {FIXED_CONTROL, FIXED_FOUR_EXPERTS}
        command = base_command(case, "vanilla" if fixed else arm)
        if arm == FIXED_CONTROL or args.fixed4_additive:
            command[command.index("--max-rounds") + 1] = "4"
        if fixed:
            command[command.index("--output-root") + 1] = str(runner.OUTPUT / arm)
        if arm == FIXED_FOUR_EXPERTS:
            command[command.index("--max-team-size") + 1] = "4"
            command.extend(("--initial-team", *four_expert_rosters[case]))
        if args.fixed4_additive and arm in online_arms:
            if "--memory-snapshot" not in command:
                command.extend(("--memory-snapshot", str(runner.SNAPSHOT)))
            command.append("--online-memory")
        if args.route_full_only and arm == "full":
            command.append("--required-route-check")
        if args.lean_full and arm == "full":
            command.append("--lean-full")
        if args.dual_path_coverage and arm == "full":
            command.append("--dual-path-coverage")
        if args.dual_evidence_sweep and arm == "full":
            command.append("--dual-evidence-sweep")
        if case in openings:
            command.extend(("--vanilla-seed", str(openings[case]["seed"])))
        return command

    wave_by_case = {case: index for block in memory_blocks for index, case in enumerate(block)}

    def jobs():
        ordered = original_jobs()
        for job in ordered:
            if job["case"] in case_scopes:
                reporter_only = "1" if case_scopes[job["case"]] == "reporter_only" else "0"
                job["environment"] = {
                    "RCA60_REPORTER_LOGS_ONLY": reporter_only,
                    "RCA60_HEALTHY_BACKGROUND": reporter_only,
                    "RCA60_TELEMETRY_GAP": "0",
                }
        random.Random(f"rca60-mechanism-study:{args.split}").shuffle(ordered)
        if memory_blocks:
            # Prioritize the head of each memory chain, then controls for the same cases.
            ordered.sort(key=lambda job: (wave_by_case[job["case"]], job["arm"] not in online_arms))
        return ordered

    runner.command_for = command_for
    runner.jobs = jobs
    runner.CLUSTERS = tuple(
        (name, ROOT / ".parallel" / f"{name}.kubeconfig") for name in args.clusters.split(",")
    )
    if len({name for name, _ in runner.CLUSTERS}) != len(runner.CLUSTERS):
        raise ValueError("Each worker must have a distinct cluster")
    return runner


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=("development", "confirmation"))
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--design", type=Path, default=DESIGN)
    parser.add_argument("--model", default=MODEL, help="Provider model used by every condition in this run")
    parser.add_argument("--opening-trace-followup", action="store_true",
                        help="Let Full dispatch a trace expert when the opening report implicates a dependency")
    parser.add_argument("--clusters", default="aiops-b,aiops-c,aiops-d,aiops-e,aiops-f,aiops-g,aiops-h,aiops-i")
    parser.add_argument(
        "--memory-snapshot", type=Path,
        default=ROOT / "memory_snapshots/rca60_mechanism_archive_v1",
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--with-full", action="store_true", help="Include Full in the fixed-team comparison")
    parser.add_argument("--lean-full", action=argparse.BooleanOptionalAction, default=None,
                        help="Use the lean Full variant (default for the current 60-case set)")
    parser.add_argument("--dual-path-coverage", action="store_true",
                        help="Run the dual-fault Full variant that investigates each observed failing operation")
    parser.add_argument("--dual-evidence-sweep", action="store_true",
                        help="Collect scoped deployment, Service and endpoint evidence before Full's dual-fault decision")
    parser.add_argument("--route-full-only", action="store_true",
                        help="Run only the revised Full under the fixed-team study's online memory protocol")
    parser.add_argument("--seed-route-prefix-from", type=Path,
                        help="Reuse Full trace prefixes with unchanged memory inputs from a comparable run")
    subset = parser.add_mutually_exclusive_group()
    subset.add_argument("--full-only", action="store_true", help="Run only Full on the selected cohort")
    subset.add_argument("--arms", help="Comma-separated subset of conditions for an isolated development comparison")
    subset.add_argument("--fixed4-additive", action="store_true",
                        help="Compare each single addition against the four-round fixed team")
    args = parser.parse_args()
    if args.full_only and args.split == "confirmation":
        args.with_full = args.fixed4_additive = True
    if args.with_full and not args.fixed4_additive:
        parser.error("--with-full requires --fixed4-additive")
    if args.lean_full and not args.with_full:
        parser.error("--lean-full requires --with-full")
    if args.route_full_only and not (args.fixed4_additive and args.with_full):
        parser.error("--route-full-only requires --fixed4-additive and --with-full")
    if args.seed_route_prefix_from and not args.route_full_only:
        parser.error("--seed-route-prefix-from requires --route-full-only")
    if Path(args.run_name).name != args.run_name or args.run_name in {"", ".", ".."}:
        parser.error("--run-name must be a single directory name")
    if not args.model or any(char.isspace() for char in args.model):
        parser.error("--model must be a provider model identifier")
    if args.arms and args.split != "development":
        parser.error("--arms is restricted to development")
    if args.full_only and args.split == "development":
        args.arms = "full"
    design_path = args.design.resolve()
    if args.lean_full is None:
        args.lean_full = args.with_full and not args.route_full_only and design_path == DESIGN
    try:
        design_name = str(design_path.relative_to(ROOT))
    except ValueError:
        parser.error("Use a design file within the experiment checkout")
    episodes = cohort(args.split, design_path)
    design = json.loads(design_path.read_text(encoding="utf-8"))
    if args.dual_path_coverage and not (args.full_only and args.lean_full and design.get("mode") == DUAL_MODE):
        parser.error("--dual-path-coverage requires the dual-fault manifest, --full-only, and --lean-full")
    if args.dual_evidence_sweep and not (args.full_only and args.lean_full and design.get("mode") == DUAL_MODE):
        parser.error("--dual-evidence-sweep requires the dual-fault manifest, --full-only, and --lean-full")
    case_scopes, manifest_digest = case_manifest_protocols(design_path)
    if design.get("background_negative_control") and any(not r["topology"]["background_chain"] for r in episodes):
        parser.error("Every negative-control case must have a background branch")
    openings = opening_rosters(design, episodes)
    memory_blocks, four_expert_rosters = [], {}
    if args.fixed4_additive:
        if design.get("mode") == DUAL_MODE:
            memory_blocks = design["memory_blocks"]
        else:
            group_batches = design.get(f"{args.split}_batches", [design[f"{args.split}_groups"]])
            if [group for batch in group_batches for group in batch] != design[f"{args.split}_groups"]:
                parser.error("Batches must partition the registered groups in manifest order")
            for index, groups in enumerate(group_batches, 1):
                block = [row["episode_id"] for row in episodes if row["group_id"] in groups]
                random.Random(f"rca60-online-memory:{args.split}:{index}").shuffle(block)
                memory_blocks.append(block)
        roles = scoped_roles(load_roles("observability"))
        for row in episodes:
            case = row["episode_id"]
            seed = openings.get(case, {}).get("seed", 0)
            base = [role.id for role in paired_initial_team(roles, f"{seed}:{row['problem_id']}:1", 3)]
            extra = random.Random(f"rca60-fourth-expert:{case}").choice([r.id for r in roles if r.id not in base])
            four_expert_rosters[case] = [*base, extra]
    runner = configure(args, episodes, openings, design, memory_blocks, four_expert_rosters, case_scopes)
    if not args.dry_run:
        missing = [path for _, path in runner.CLUSTERS if not path.is_file()]
        if missing or not (args.memory_snapshot / "memory.json").is_file():
            parser.error(f"Missing kubeconfig or shared memory snapshot: {missing}, {args.memory_snapshot}")
        lock = runner.WORK / "cohort.json"
        payload = {
            "split": args.split,
            "design_path": design_name,
            "design_sha256": hashlib.sha256(design_path.read_bytes()).hexdigest(),
            "groups": list(dict.fromkeys(row["group_id"] for row in episodes)),
            "cases": list(runner.CASES),
            "arms": list(runner.ARMS),
            "model": args.model,
            "memory_sha256": memory_digest(args.memory_snapshot, design_path),
            "opening_rosters": openings,
            "background_negative_control": bool(design.get("background_negative_control")),
            "opening_trace_followup": args.opening_trace_followup or bool(design.get("opening_trace_followup")),
            "code_sha256": {
                path: hashlib.sha256((ROOT / path).read_bytes()).hexdigest()
                for path in (
                    "paper_experiments/common.py", "paper_experiments/core.py",
                    "paper_experiments/runner.py", "paper_experiments/vanilla_mas.py",
                    "scenario_augmentation/rca60/observations.py", "scenario_augmentation/rca60/problem.py",
                    "scenario_augmentation/rca60/runtime.py",
                )
            },
        }
        if design.get("case_profile"):
            payload["case_profile"] = design["case_profile"]
            for path in ("scenario_augmentation/rca60/case_profile.py", "scenario_augmentation/rca60/episode.py",
                         "scenario_augmentation/rca60/manifests.py"):
                payload["code_sha256"][path] = hashlib.sha256((ROOT / path).read_bytes()).hexdigest()
        if design.get("observation_scope") == "reporter_only":
            payload["observation_scope"] = "reporter_only"
            payload["background_status"] = 200
        if manifest_digest:
            payload["case_manifest_sha256"] = manifest_digest
            payload["case_observation_scopes"] = case_scopes
        if design.get("mode") == DUAL_MODE:
            payload["root_cause_count"] = 2
            for path in ("scenario_augmentation/rca60/dual.py", "scenario_augmentation/rca60/dual_runtime.py",
                         "paper_experiments/multi_root.py"):
                payload["code_sha256"][path] = hashlib.sha256((ROOT / path).read_bytes()).hexdigest()
        if args.fixed4_additive:
            payload["baseline_arm"] = FIXED_CONTROL
            payload["online_memory_case_order"] = [case for block in memory_blocks for case in block]
            payload["memory_blocks"] = memory_blocks
            payload["four_expert_rosters"] = four_expert_rosters
            for path in (".parallel/run_rca60_mechanism_study.py", ".parallel/run_rca60_g001_additive.py",
                         ".parallel/summarize_rca60_mechanism_study.py", "paper_experiments/run.py"):
                payload["code_sha256"][path] = hashlib.sha256((ROOT / path).read_bytes()).hexdigest()
        if args.route_full_only:
            payload["full_variant"] = "required_route_v1"
            path = "scenario_augmentation/rca60/required_route.py"
            payload["code_sha256"][path] = hashlib.sha256((ROOT / path).read_bytes()).hexdigest()
        if args.lean_full:
            payload["lean_full"] = True
        if args.dual_path_coverage:
            payload["dual_path_coverage"] = True
        if args.dual_evidence_sweep:
            payload["dual_evidence_sweep"] = True
            path = "paper_experiments/dual_evidence.py"
            payload["code_sha256"][path] = hashlib.sha256((ROOT / path).read_bytes()).hexdigest()
        if args.full_only:
            payload["full_only"] = True
        if args.seed_route_prefix_from:
            payload["prefix_source"] = str(args.seed_route_prefix_from.resolve())
            path = ".parallel/seed_rca60_route_prefix.py"
            payload["code_sha256"][path] = hashlib.sha256((ROOT / path).read_bytes()).hexdigest()
        runner.WORK.mkdir(parents=True, exist_ok=True)
        if lock.exists():
            if json.loads(lock.read_text(encoding="utf-8")) != payload:
                parser.error("The cohort differs from the locked run. Use a distinct run name.")
        else:
            with lock.open("x", encoding="utf-8") as handle:
                json.dump(payload, handle, indent=2)
                handle.write("\n")
        if args.seed_route_prefix_from and not runner.STATUS.exists():
            from seed_rca60_route_prefix import seed, write_json

            runner.SEEDED_RUNS, cuts = seed(args.seed_route_prefix_from, payload, args.memory_snapshot,
                                           runner.OUTPUT, episodes)
            write_json(runner.WORK / "prefix_reuse.json", {"reused_runs": len(runner.SEEDED_RUNS), "batches": cuts})
    sys.argv = [sys.argv[0], *(["--dry-run"] if args.dry_run else [])]
    return runner.main()


if __name__ == "__main__":
    raise SystemExit(main())
