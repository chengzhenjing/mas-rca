"""Run paper experiments.

Examples (from the AIOpsLab repository root):
  python -m paper_experiments.run --method ours --problem scale_pod_zero_social_net-analysis-1
  python -m paper_experiments.run --method vanilla_mas --problems all --max-team-size 4
  python -m paper_experiments.run --method react --problems all --max-steps 20
  python -m paper_experiments.run --method flash --problems all --max-steps 20
"""

import argparse
import asyncio
from dataclasses import replace
from pathlib import Path

from .common import (
    ABLATIONS, FULL_VARIANTS, GROUND_TRUTH, ONLINE_MEMORY_CONDITIONS, SUPPORTED_METHODS,
    VANILLA_ADDITIONS, ExperimentConfig, config_for,
    vanilla_config_for,
)
from .runner import run_batch


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--method", required=True, choices=SUPPORTED_METHODS)
    target = parser.add_mutually_exclusive_group()
    target.add_argument("--episode-id", help="One augmentation episode from --plan")
    parser.add_argument("--plan", type=Path, help="Scenario plan (defaults to the generated RCA60 single-fault plan)")
    target.add_argument("--problem", help="One AIOpsLab analysis problem ID")
    target.add_argument("--problems", help="Comma-separated IDs, or 'all'")
    parser.add_argument("--provider", choices=["qwen", "deepseek"], default="qwen")
    parser.add_argument("--model", help="Override the provider model from .env for this run")
    parser.add_argument(
        "--reasoning-effort",
        choices=["low", "medium", "high", "xhigh"],
        help="Optional provider reasoning effort; omitted by default for baseline compatibility",
    )
    parser.add_argument(
        "--ablation", metavar="{" + ",".join((*ABLATIONS, *VANILLA_ADDITIONS)) + "}",
        help="Full, frozen-team Full, fixed-team baseline, or one additive mechanism",
    )
    parser.add_argument("--classification", choices=["system_layer", "fault_type", "observability"],
                        help="Default: observability for scoped incident tickets, otherwise system_layer")
    parser.add_argument(
        "--max-rounds", type=int,
        help="Round budget (default: 4 for Full and fixed-team comparisons)",
    )
    parser.add_argument(
        "--epsilon", type=float,
        help="Marginal-gain threshold for ours or vanilla_marginal_stop (default: 0.075)",
    )
    parser.add_argument(
        "--force-rounds", action="store_true",
        help="Run every round even when threshold or low-gain stopping would trigger",
    )
    parser.add_argument(
        "--v2", action="store_true",
        help="Enable channel-isolated experts, hypothesis-free broadcast scan "
             "and observable stop signals",
    )
    parser.add_argument(
        "--scan-rules", action="store_true",
        help="Enable scan-level signature forensics rules (default: off)",
    )
    parser.add_argument(
        "--max-team-size", type=int, default=None,
        help="Expert count: dynamic-team cap for ours; random team size for vanilla_mas (default: 3)",
    )
    parser.add_argument(
        "--initial-team", nargs="+",
        help="Exact opening roster for Full, frozen-team Full or a fixed-team comparison",
    )
    parser.add_argument(
        "--vanilla-seed", type=int, default=0,
        help="Base seed for reproducible random expert selection in the multi-expert comparisons (default: 0)",
    )
    parser.add_argument("--max-steps", type=int, help="Our method/vanilla_mas: default 6; ReAct/FLASH: default 20")
    parser.add_argument(
        "--no-tool-optimization", action="store_false", dest="tool_optimization", default=True,
        help="Disable tool-output trimming and per-round query caching for ours/vanilla_mas",
    )
    parser.add_argument("--lean-full", action=argparse.BooleanOptionalAction, default=None,
                        help="Use compact tool replies and a guarded three-round stop for RCA60 Full")
    parser.add_argument("--dual-evidence-sweep", action=argparse.BooleanOptionalAction, default=True,
                        help="Recheck scoped evidence for dual-fault Full (on by default)")
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--memory-snapshot", type=Path, help="Initial memory copied independently into each repeat")
    parser.add_argument("--online-memory", action="store_true", help="Append the episode's evidence and unverified diagnosis to its private memory copy")
    parser.add_argument("--native-guarded-ablations", action="store_true",
                        help="Enable guarded Vanilla mechanisms for a single native case")
    parser.add_argument("--output-root", type=Path, help="Output base; a timestamped batch directory is added")
    args = parser.parse_args()
    if args.ablation is None:
        args.ablation = "vanilla" if args.method == "vanilla_mas" else "full"
    # Frozen plans and taxonomy runners use this spelling for Full with memory disabled.
    full_without_memory = args.method == "ours" and args.ablation == "no_memory"
    allowed = VANILLA_ADDITIONS if args.method == "vanilla_mas" else ABLATIONS if args.method == "ours" else {"full"}
    if args.ablation not in allowed and not full_without_memory:
        parser.error(f"Invalid condition {args.ablation!r} for {args.method}")

    episode = None
    if args.episode_id:
        from scenario_augmentation.episode import Episode
        from scenario_augmentation.target_topology_adapter import load_episode
        if args.repeats != 1:
            parser.error("--episode-id selects one diagnosis run including its planned repeat")
        try:
            import yaml
            from scenario_augmentation.rca60.design import DEFAULT_OUTPUT, MODE as RCA60_MODE
            from scenario_augmentation.rca60.design import load_episode as load_rca60_episode
            from scenario_augmentation.rca60.dual import DUAL_MODE, load_dual_episode

            plan = args.plan or DEFAULT_OUTPUT / "plan.yaml"
            plan_data = yaml.safe_load(plan.read_text(encoding="utf-8"))
            if args.method in {"flash", "react"} and plan_data.get("mode") not in {RCA60_MODE, DUAL_MODE}:
                parser.error("Official text agents require RCA60 scoped observations for augmented cases")
            row = (
                load_dual_episode(plan, args.episode_id) if plan_data.get("mode") == DUAL_MODE
                else load_rca60_episode(plan, args.episode_id) if plan_data.get("mode") == RCA60_MODE
                else load_episode(plan, args.episode_id)
            )
            if (row.get("incident_ticket") or {}).get("protocol") == "rca60_controlled_v1":
                from scenario_augmentation.rca60.episode import RCA60Episode

                episode = RCA60Episode(row)
            elif (row.get("incident_ticket") or {}).get("protocol") == "selected_single_fault_test_v1":
                from scenario_augmentation.paired_cases.selected_single_fault import (
                    SelectedSingleFaultEpisode,
                    load_episode as load_selected_episode,
                )

                episode = SelectedSingleFaultEpisode(load_selected_episode(plan, args.episode_id))
            elif "faults" in row:
                if row.get("workflow_yaml"):
                    from scenario_augmentation.chaos_workflow.workflow_faults import WorkflowFaultEpisode

                    episode = WorkflowFaultEpisode(row)
                elif row.get("native_fault"):
                    from scenario_augmentation.dynamic_single.native.native_faults import NativeMechanismEpisode

                    episode = NativeMechanismEpisode(row)
                else:
                    from scenario_augmentation.parallel_faults import (
                        ParallelFaultEpisode, load_episode as load_parallel_episode,
                    )

                    episode = ParallelFaultEpisode(load_parallel_episode(plan, args.episode_id))
            else:
                episode = Episode(row)
        except (KeyError, ValueError, OSError) as exc:
            parser.error(str(exc))
    elif args.plan or not (args.problem or args.problems):
        parser.error("Use --episode-id with a plan, or select --problem/--problems")
    if args.memory_snapshot and not args.memory_snapshot.is_dir():
        parser.error("--memory-snapshot must be an existing directory")
    ids = ([episode.problem_id] if episode else [args.problem] if args.problem else
           sorted(GROUND_TRUTH) if args.problems == "all" else args.problems.split(","))
    config = None
    max_steps = args.max_steps or 30
    if args.method in {"ours", "vanilla_mas", "mabc_style"}:
        max_steps = args.max_steps or 6
    if args.v2 and args.method != "ours":
        parser.error("--v2 is only supported for ours")
    if args.method == "mabc_style" and args.max_team_size is not None:
        parser.error("Paper-style baselines always use all original roles; do not set --max-team-size")
    if args.method == "mabc_style" and args.max_rounds not in {None, 1}:
        parser.error("Paper-style static baselines use exactly one coordination pass")
    default_team_size = 7 if args.method == "mabc_style" else 3
    max_team_size = args.max_team_size if args.max_team_size is not None else default_team_size
    default_classification = "observability" if episode and episode.row.get("incident_ticket") else "system_layer"
    classification = (
        "mabc" if args.method == "mabc_style" else
        "channels" if args.v2 else args.classification or default_classification
    )
    if args.max_rounds is not None and args.max_rounds < 1:
        parser.error("--max-rounds must be >= 1")
    if max_team_size < 1:
        parser.error("--max-team-size must be >= 1")
    if args.epsilon is not None and not 0 <= args.epsilon <= 1:
        parser.error("--epsilon must be between 0 and 1")
    if args.epsilon is not None and not (
        args.method == "ours"
        or (args.method == "vanilla_mas" and args.ablation == "vanilla_marginal_stop")
    ):
        parser.error("--epsilon is only configurable for ours or vanilla_marginal_stop")
    if args.method == "vanilla_mas" and args.force_rounds:
        parser.error("--force-rounds is only supported for ours")
    if args.method == "vanilla_mas" and args.ablation == "vanilla_memory" and not args.memory_snapshot:
        parser.error("vanilla_memory requires --memory-snapshot")
    if (
        args.method == "vanilla_mas" and args.memory_snapshot
        and args.ablation != "vanilla_memory" and not (args.online_memory and args.ablation == "vanilla_calibration")
    ):
        parser.error("For vanilla_mas, --memory-snapshot is only valid for vanilla_memory")
    if args.online_memory and ((args.method, args.ablation) not in ONLINE_MEMORY_CONDITIONS
                               or not (episode or args.problem) or args.repeats != 1 or not args.memory_snapshot):
        parser.error("--online-memory requires one eligible case, one repeat and --memory-snapshot")
    rca60_full = bool(
        args.method == "ours" and args.ablation in FULL_VARIANTS and episode
        and episode.row.get("incident_ticket", {}).get("protocol") == "rca60_controlled_v1"
    )
    if args.lean_full is None:
        args.lean_full = rca60_full and episode.root_cause_count == 2
    if args.lean_full and not rca60_full:
        parser.error("--lean-full requires a Full RCA60 episode")
    if args.native_guarded_ablations and (args.method != "vanilla_mas" or episode or not args.problem):
        parser.error("--native-guarded-ablations requires vanilla_mas and one native --problem")
    if args.initial_team and not (args.method == "ours" and args.ablation in FULL_VARIANTS
                                  or (args.method, args.ablation) == ("vanilla_mas", "vanilla")
                                  or args.native_guarded_ablations):
        parser.error("--initial-team requires Full, a fixed-team baseline, or a guarded native ablation")
    if args.method == "ours":
        config = config_for(
            "full" if full_without_memory else args.ablation,
            max_rounds=args.max_rounds or 4, max_steps=max_steps, use_memory=not full_without_memory,
            max_team_size=max_team_size, tool_optimization=args.tool_optimization,
            force_rounds=args.force_rounds, epsilon=args.epsilon if args.epsilon is not None else 0.075,
            v2=args.v2, scan_rules=args.scan_rules,
            initial_team=tuple(args.initial_team) if args.initial_team else None,
            lean_full=args.lean_full, dual_evidence_sweep=args.dual_evidence_sweep,
        )
    elif args.method == "vanilla_mas":
        config = vanilla_config_for(
            args.ablation, max_rounds=args.max_rounds, max_steps=max_steps,
            max_team_size=max_team_size, tool_optimization=args.tool_optimization,
            epsilon=args.epsilon if args.epsilon is not None else 0.075,
        )
        if args.initial_team:
            config = replace(config, initial_team=tuple(args.initial_team))
    elif args.method == "mabc_style":
        config = ExperimentConfig(
            max_rounds=1, max_steps=max_steps, dynamic_team=False, max_team_size=max_team_size,
            use_memory=False, calibration=False, share_evidence=False, adjudication=False,
            tool_optimization=args.tool_optimization, force_rounds=False,
        )
    root, summary = await run_batch(
        args.method, ids, provider=args.provider, model=args.model, ablation=args.ablation, config=config,
        repeats=args.repeats, max_steps=max_steps, classification=classification,
        memory_snapshot=args.memory_snapshot,
        output_root=args.output_root, episode=episode, reasoning_effort=args.reasoning_effort,
        vanilla_seed=args.vanilla_seed,
        **({"online_memory": True} if args.online_memory else {}),
        **({"native_guarded_ablations": True} if args.native_guarded_ablations else {}),
    )
    print(
        f"\nDone: {summary['completed']}/{summary['runs']} completed; "
        f"success_rate={summary['success_rate']}; output={root}", flush=True,
    )

    if episode and summary["errors"]:
        raise SystemExit(1)


if __name__ == "__main__":
    asyncio.run(main())
