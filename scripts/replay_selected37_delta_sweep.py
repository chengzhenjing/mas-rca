#!/usr/bin/env python3
"""Sweep early-stop delta thresholds over the audited 37 existing ours trajectories."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.audit_selected37_clusterfix import final_runs
from scripts.replay_selected37_low_gain import (
    COSTS,
    EPSILON,
    build_case,
    replay,
    summarize,
    validate_baseline,
)
from scripts.run_original_stop_replay import load_json, utc_now, write_json

THRESHOLDS = (0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50, 0.60, 0.75, 1.00)
STRATEGIES = {
    "current_same_top1": True,
    "no_top1_requirement": False,
}


def transitions(cases: list[dict], reference: list[dict], outcomes: list[dict]) -> dict:
    counts = Counter()
    episodes = {"correct_to_wrong": [], "wrong_to_correct": []}
    for case, before, after in zip(cases, reference, outcomes):
        old, new = before["correct"]["joint"], after["correct"]["joint"]
        key = ("correct" if old else "wrong") + "_to_" + ("correct" if new else "wrong")
        counts[key] += 1
        if key in episodes:
            episodes[key].append(case["episode_id"])
    return {
        **{
            key: counts.get(key, 0)
            for key in ("correct_to_correct", "correct_to_wrong", "wrong_to_correct", "wrong_to_wrong")
        },
        **{key + "_episodes": value for key, value in episodes.items()},
    }


def markdown(result: dict) -> str:
    baseline = result["reference"]["summary"]
    lines = [
        "# 37 例早停 delta 阈值离线重放",
        "",
        "重放 `delta_hat < epsilon` 的早停阈值。当前规则要求连续两轮低收益且 top-1 不变；"
        "候选规则只要求连续两轮低收益。两者均保留团队调整后的 streak reset 和最多 4 轮。"
        "成本包含开局团队选择及截至停止轮的实际记录成本。",
        "",
        "这只是已有轨迹的离线前缀重放，不是在线反事实重跑，不能用于显著性或因果声明。",
        "",
        "| 规则 | delta | 联合正确 | 组件正确 | 层级正确 | 类型正确 | 平均轮数 | 提前停止 | 平均总 tokens | tokens 节省 | 平均 LLM 秒数 | 时间节省 | 对→错 | 错→对 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    labels = {"current_same_top1": "当前：top-1 稳定", "no_top1_requirement": "候选：仅低收益"}
    for row in result["sweep"]:
        summary = row["summary"]
        change = row["joint_transitions_vs_reference"]
        lines.append(
            f"| {labels[row['rule']]} | {row['epsilon']:.2f} | "
            f"{summary['joint_correct']}/37 ({summary['joint_accuracy']:.1%}) | "
            f"{summary['component_correct']}/37 ({summary['component_accuracy']:.1%}) | "
            f"{summary['system_level_correct']}/37 ({summary['system_level_accuracy']:.1%}) | "
            f"{summary['fault_type_correct']}/37 ({summary['fault_type_accuracy']:.1%}) | "
            f"{summary['mean_rounds']:.3f} | {summary['early_stops']} | "
            f"{summary['mean_total_tokens']:.1f} | {row['total_token_saving_vs_reference']:.2%} | "
            f"{summary['mean_llm_seconds']:.2f} | {row['llm_seconds_saving_vs_reference']:.2%} | "
            f"{change['correct_to_wrong']} | {change['wrong_to_correct']} |"
        )
    lines += [
        "",
        f"参考点为当前规则 `epsilon={EPSILON:.2f}`：联合 {baseline['joint_correct']}/37，"
        f"平均 {baseline['mean_rounds']:.3f} 轮，平均总 tokens {baseline['mean_total_tokens']:.1f}。",
        "",
    ]
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ours-root", type=Path, required=True)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()

    root = args.ours_root.resolve()
    entries = final_runs(root, ("shard1", "shard2"))
    cases = [build_case(entry) for _, entry in sorted(entries.items())]
    audit = load_json(args.audit.resolve())
    if not audit.get("all_result_and_trace_hashes_match"):
        raise ValueError("Input audit has not verified all artifact hashes")

    reference = [replay(case, require_same_top=True, epsilon=EPSILON) for case in cases]
    validate_baseline(cases, reference, entries, audit)
    reference_summary = summarize(reference)

    sweep = []
    per_case = [{"episode_id": case["episode_id"], "runs": {}} for case in cases]
    for epsilon in THRESHOLDS:
        for rule, require_same_top in STRATEGIES.items():
            outcomes = [
                replay(case, require_same_top=require_same_top, epsilon=epsilon)
                for case in cases
            ]
            summary = summarize(outcomes)
            row = {
                "epsilon": epsilon,
                "rule": rule,
                "summary": summary,
                "joint_transitions_vs_reference": transitions(cases, reference, outcomes),
                "total_token_saving_vs_reference": (
                    1 - summary["mean_total_tokens"] / reference_summary["mean_total_tokens"]
                ),
                "llm_seconds_saving_vs_reference": (
                    1 - summary["mean_llm_seconds"] / reference_summary["mean_llm_seconds"]
                ),
                "mean_cost_delta_vs_reference": {
                    cost: summary[f"mean_{cost}"] - reference_summary[f"mean_{cost}"]
                    for cost in COSTS
                },
            }
            sweep.append(row)
            for index, outcome in enumerate(outcomes):
                per_case[index]["runs"][f"{rule}@{epsilon:.2f}"] = outcome

    result = {
        "schema_version": 1,
        "created_at": utc_now(),
        "offline_only": True,
        "model_calls_during_replay": 0,
        "case_count": len(cases),
        "thresholds": THRESHOLDS,
        "team_adjustment_streak_reset_preserved": True,
        "max_rounds": 4,
        "reference": {"rule": "current_same_top1", "epsilon": EPSILON, "summary": reference_summary},
        "sweep": sweep,
        "interpretation": "Offline prefix replay only; not an online counterfactual or significance test.",
    }
    output = args.output_root.resolve()
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "comparison.json", result)
    write_json(output / "per_case.json", {"schema_version": 1, "cases": per_case})
    (output / "comparison.md").write_text(markdown(result), encoding="utf-8")
    print(json.dumps({
        "sweep": [
            {
                "epsilon": row["epsilon"],
                "rule": row["rule"],
                "joint_correct": row["summary"]["joint_correct"],
                "component_correct": row["summary"]["component_correct"],
                "system_level_correct": row["summary"]["system_level_correct"],
                "fault_type_correct": row["summary"]["fault_type_correct"],
                "mean_rounds": row["summary"]["mean_rounds"],
                "early_stops": row["summary"]["early_stops"],
                "total_token_saving": row["total_token_saving_vs_reference"],
                "llm_seconds_saving": row["llm_seconds_saving_vs_reference"],
                "correct_to_wrong": row["joint_transitions_vs_reference"]["correct_to_wrong"],
                "wrong_to_correct": row["joint_transitions_vs_reference"]["wrong_to_correct"],
            }
            for row in sweep
        ],
        "output": str(output),
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
