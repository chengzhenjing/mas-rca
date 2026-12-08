"""Run paper experiments.

Examples (from the AIOpsLab repository root):
  python -m paper_experiments.run --method ours --problem scale_pod_zero_social_net-analysis-1
  python -m paper_experiments.run --method ours --problems all --ablation no_memory --repeats 3
  python -m paper_experiments.run --method react --problems all --max-steps 20
  python -m paper_experiments.run --method flash --problems all --max-steps 20
  python -m paper_experiments.run --method stratus --problems all --external-results /path/to/stratus
  python -m paper_experiments.run --method aoi --problems all --external-results /path/to/aoi
"""

import argparse
import asyncio
from dataclasses import replace
from pathlib import Path

from .common import (
    ABLATIONS, GROUND_TRUTH, VANILLA_ADDITIONS, ExperimentConfig, config_for,
    vanilla_config_for,
)
from .runner import run_batch


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--method", required=True, choices=[
        "ours", "vanilla_mas", "trioxpert_style", "mabc_style", "react", "stratus", "aoi", "flash",
    ])
    target = parser.add_mutually_exclusive_group()
    target.add_argument("--episode-id", help="One augmentation episode from --plan")
    parser.add_argument("--plan", type=Path, help="Expanded scenario plan (default: scenario_augmentation/expanded_plan.yaml)")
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
        "--ablation", choices=[*ABLATIONS, *VANILLA_ADDITIONS], default="full",
        help="Ours full-minus-one condition, or an explicit Vanilla/Vanilla+one condition",
    )
    parser.add_argument("--classification", choices=["system_layer", "fault_type", "observability"],
                        help="Default: observability for scoped incident tickets, otherwise system_layer")
    parser.add_argument(
        "--max-rounds", type=int,
        help="Round override (defaults: ours 4; legacy Vanilla 3; Vanilla+one 1 or 4)",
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
        "--combination-adjudication", action="store_true",
        help="Dual-fault ours only: select/repair/synthesize expert root sets while inheriting candidate labels",
    )
    parser.add_argument(
        "--max-team-size", type=int, default=None,
        help="Expert count: dynamic-team cap for ours; random team size for vanilla_mas (default: 3)",
    )
    parser.add_argument(
        "--initial-team", nargs="+",
        help="Exact roster for Ours static_initial or a fixed-team comparison",
    )
    parser.add_argument(
        "--vanilla-seed", type=int, default=0,
        help="Base seed for reproducible random expert selection in vanilla_mas and Ours static_team (default: 0)",
    )
    parser.add_argument("--max-steps", type=int, help="Our method/vanilla_mas: default 6; ReAct/FLASH: default 20")
    parser.add_argument(
        "--no-tool-optimization", action="store_false", dest="tool_optimization", default=True,
        help="Disable tool-output trimming and per-round query caching for ours/vanilla_mas",
    )
    parser.add_argument("--lean-full", action="store_true",
                        help="Use compact tool replies and a guarded three-round stop for RCA60 Full")
    parser.add_argument("--dual-path-coverage", action="store_true",
                        help="Ask Full to collect separate evidence along each observed failed operation")
    parser.add_argument("--dual-evidence-sweep", action="store_true",
                        help="Verify dual-fault roots with a bounded set of scoped configuration and endpoint observations")
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--memory-snapshot", type=Path, help="Initial memory copied independently into each repeat")
    parser.add_argument("--online-memory", action="store_true", help="Append the episode's evidence and unverified diagnosis to its private memory copy")
    parser.add_argument("--required-route-check", action="store_true", help="Reconcile a matched-branch Full prediction using observed deployment routing")
    parser.add_argument("--external-results", type=Path, help="Existing STRATUS/AOI output directory")
    parser.add_argument("--output-root", type=Path, help="Output base; a timestamped batch directory is added")
    args = parser.parse_args()

    episode = None
    if args.episode_id:
        from scenario_augmentation.episode import Episode
        from scenario_augmentation.target_topology_adapter import DEFAULT_PLAN, load_episode
        if args.method not in {"ours", "vanilla_mas", "trioxpert_style", "mabc_style"} or args.repeats != 1:
            parser.error("--episode-id selects one multi-agent run including its planned repeat")
        try:
            plan = args.plan or DEFAULT_PLAN
            import yaml
            from scenario_augmentation.rca60.design import MODE as RCA60_MODE
            from scenario_augmentation.rca60.design import load_episode as load_rca60_episode
            from scenario_augmentation.rca60.dual import DUAL_MODE, load_dual_episode

            plan_data = yaml.safe_load(plan.read_text(encoding="utf-8"))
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
    if args.method in {"stratus", "aoi"} and not args.external_results:
        parser.error("STRATUS/AOI require --external-results")
    if args.method not in {"stratus", "aoi"} and args.external_results:
        parser.error("--external-results is only valid for STRATUS/AOI")
    if args.memory_snapshot and not args.memory_snapshot.is_dir():
        parser.error("--memory-snapshot must be an existing directory")
    ids = ([episode.problem_id] if episode else [args.problem] if args.problem else
           sorted(GROUND_TRUTH) if args.problems == "all" else args.problems.split(","))
    config = None
    static_styles = {"trioxpert_style", "mabc_style"}
    max_steps = args.max_steps or 20
    if args.method in {"ours", "vanilla_mas", *static_styles}:
        max_steps = args.max_steps or 6
    if args.v2 and args.method != "ours":
        parser.error("--v2 is only supported for ours")
    if args.method in static_styles and args.max_team_size is not None:
        parser.error("Paper-style baselines always use all original roles; do not set --max-team-size")
    if args.method in static_styles and args.max_rounds not in {None, 1}:
        parser.error("Paper-style static baselines use exactly one coordination pass")
    default_team_size = 7 if args.method == "mabc_style" else 3
    max_team_size = args.max_team_size if args.max_team_size is not None else default_team_size
    default_classification = "observability" if episode and episode.row.get("incident_ticket") else "system_layer"
    classification = (
        "trioxpert" if args.method == "trioxpert_style" else
        "mabc" if args.method == "mabc_style" else
        "channels" if args.v2 else args.classification or default_classification
    )
    if args.max_rounds is not None and args.max_rounds < 1:
        parser.error("--max-rounds must be >= 1")
    if max_team_size < 1:
        parser.error("--max-team-size must be >= 1")
    if args.epsilon is not None and not 0 <= args.epsilon <= 1:
        parser.error("--epsilon must be between 0 and 1")
    if args.method != "vanilla_mas" and args.ablation in VANILLA_ADDITIONS:
        parser.error("Vanilla additive conditions require --method vanilla_mas")
    if args.method == "vanilla_mas" and args.ablation not in {"full", *VANILLA_ADDITIONS}:
        parser.error("Ours ablations cannot be applied to vanilla_mas")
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
    if args.combination_adjudication and args.method != "ours":
        parser.error("--combination-adjudication is only supported for ours")
    if args.online_memory and ((args.method, args.ablation) not in {("ours", "full"), ("vanilla_mas", "vanilla_memory"),
                                                                    ("vanilla_mas", "vanilla_calibration")}
                               or not episode or not args.memory_snapshot):
        parser.error("--online-memory requires an eligible episode and --memory-snapshot")
    if args.lean_full and ((args.method, args.ablation) != ("ours", "full") or not episode
                          or episode.row.get("incident_ticket", {}).get("protocol") != "rca60_controlled_v1"):
        parser.error("--lean-full requires a Full RCA60 episode")
    if args.dual_path_coverage and (not args.lean_full or episode.root_cause_count != 2):
        parser.error("--dual-path-coverage requires a dual-fault RCA60 Full episode with --lean-full")
    if args.dual_evidence_sweep and (not args.lean_full or episode.root_cause_count != 2 or not args.tool_optimization):
        parser.error("--dual-evidence-sweep requires dual-fault RCA60 lean Full with tool caching")
    if args.initial_team and (args.method, args.ablation) not in {("ours", "static_initial"), ("vanilla_mas", "vanilla")}:
        parser.error("--initial-team requires a fixed-team condition")
    if args.method == "ours":
        config = config_for(
            args.ablation, max_rounds=args.max_rounds or 4, max_steps=max_steps,
            max_team_size=max_team_size, tool_optimization=args.tool_optimization,
            force_rounds=args.force_rounds, epsilon=args.epsilon if args.epsilon is not None else 0.075,
            v2=args.v2, scan_rules=args.scan_rules,
            combination_adjudication=args.combination_adjudication,
            initial_team=tuple(args.initial_team) if args.initial_team else None,
            lean_full=args.lean_full, dual_path_coverage=args.dual_path_coverage,
            dual_evidence_sweep=args.dual_evidence_sweep,
        )
    elif args.method == "vanilla_mas":
        config = vanilla_config_for(
            args.ablation, max_rounds=args.max_rounds, max_steps=max_steps,
            max_team_size=max_team_size, tool_optimization=args.tool_optimization,
            epsilon=args.epsilon if args.epsilon is not None else 0.075,
        )
        if args.initial_team:
            config = replace(config, initial_team=tuple(args.initial_team))
    elif args.method in static_styles:
        config = ExperimentConfig(
            max_rounds=1, max_steps=max_steps, dynamic_team=False, max_team_size=max_team_size,
            use_memory=False, calibration=False, share_evidence=False, adjudication=False,
            tool_optimization=args.tool_optimization, force_rounds=False,
        )
    root, summary = await run_batch(
        args.method, ids, provider=args.provider, model=args.model, ablation=args.ablation, config=config,
        repeats=args.repeats, max_steps=max_steps, classification=classification,
        memory_snapshot=args.memory_snapshot, external_results=args.external_results,
        output_root=args.output_root, episode=episode, reasoning_effort=args.reasoning_effort,
        vanilla_seed=args.vanilla_seed,
        **({"online_memory": True} if args.online_memory else {}),
        **({"required_route_check": True} if args.required_route_check else {}),
    )
    print(
        f"\nDone: {summary['completed']}/{summary['runs']} completed; "
        f"success_rate={summary['success_rate']}; output={root}", flush=True,
    )

    if episode and summary["errors"]:
        raise SystemExit(1)


if __name__ == "__main__":
    asyncio.run(main())
