#!/usr/bin/env python3
"""Replay 37 trajectories with neither top-1 stability nor team-adjustment streak resets."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.audit_selected37_clusterfix import final_runs
from scripts.replay_selected37_delta_sweep import THRESHOLDS as BASE_THRESHOLDS, transitions
from scripts.replay_selected37_low_gain import (
    COSTS,
    EPSILON,
    build_case,
    replay,
    summarize,
    validate_baseline,
)
from scripts.run_original_stop_replay import load_json, utc_now, write_json

THRESHOLDS = BASE_THRESHOLDS


def markdown(result: dict) -> str:
    lines = [
        "# 37 例离线重放：仅连续低收益，团队调整不重置计数",
        "",
        "规则：连续两轮 `delta_hat < epsilon` 即停止；不要求 top-1 不变，"
        "团队调整后也不重置连续低收益计数。最多 4 轮，评分和成本口径保持不变。",
        "",
        "成本节省相对于原始在线规则（top-1 稳定、团队调整重置、epsilon=0.15）。"
        "这只是已有轨迹的离线前缀重放，不是在线反事实重跑。",
        "",
        "| delta | 联合正确 | 组件正确 | 层级正确 | 类型正确 | 平均轮数 | 提前停止 | 轮数分布 | 平均总 tokens | tokens 节省 | 平均 LLM 秒数 | 时间节省 | 对→错 | 错→对 |",
        "|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in result["sweep"]:
        summary = row["summary"]
        change = row["joint_transitions_vs_reference"]
        distribution = ", ".join(
            f"{round_num} 轮 {count} 例" for round_num, count in summary["stop_round_counts"].items()
        )
        lines.append(
            f"| {row['epsilon']:.3f} | {summary['joint_correct']}/37 ({summary['joint_accuracy']:.1%}) | "
            f"{summary['component_correct']}/37 ({summary['component_accuracy']:.1%}) | "
            f"{summary['system_level_correct']}/37 ({summary['system_level_accuracy']:.1%}) | "
            f"{summary['fault_type_correct']}/37 ({summary['fault_type_accuracy']:.1%}) | "
            f"{summary['mean_rounds']:.3f} | {summary['early_stops']} | {distribution} | "
            f"{summary['mean_total_tokens']:.1f} | {row['total_token_saving_vs_reference']:.2%} | "
            f"{summary['mean_llm_seconds']:.3f} | {row['llm_seconds_saving_vs_reference']:.2%} | "
            f"{change['correct_to_wrong']} | {change['wrong_to_correct']} |"
        )
    lines += [
        "",
        "离线前缀重放不能用于显著性或因果声明；在同一测试集上选择阈值也存在过拟合风险。",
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
        outcomes = [
            replay(
                case,
                require_same_top=False,
                epsilon=epsilon,
                reset_on_team_adjustment=False,
            )
            for case in cases
        ]
        summary = summarize(outcomes)
        sweep.append({
            "epsilon": epsilon,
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
        })
        for index, outcome in enumerate(outcomes):
            per_case[index]["runs"][f"no_top1_no_reset@{epsilon:.3f}"] = outcome

    result = {
        "schema_version": 1,
        "created_at": utc_now(),
        "offline_only": True,
        "model_calls_during_replay": 0,
        "case_count": len(cases),
        "rule": {
            "required_consecutive_low_gain_rounds": 2,
            "require_same_top1": False,
            "team_adjustment_streak_reset_preserved": False,
            "max_rounds": 4,
        },
        "thresholds": THRESHOLDS,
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
                "joint_correct": row["summary"]["joint_correct"],
                "component_correct": row["summary"]["component_correct"],
                "system_level_correct": row["summary"]["system_level_correct"],
                "fault_type_correct": row["summary"]["fault_type_correct"],
                "mean_rounds": row["summary"]["mean_rounds"],
                "stop_round_counts": row["summary"]["stop_round_counts"],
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
