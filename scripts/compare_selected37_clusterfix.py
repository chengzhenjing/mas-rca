#!/usr/bin/env python3
"""Compare ours and vanilla_mas on the same 37 single-fault test episodes."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.run_original_stop_replay import load_json, utc_now, write_json

METRICS = ("joint", "component", "system_level", "fault_type")
COSTS = ("rounds", "tool_calls", "in_tokens", "out_tokens", "llm_seconds")


def method_view(summary: dict, key: str) -> dict:
    metrics = summary[key]
    valid = metrics["valid"]
    view = {
        "valid": valid,
        "failed": metrics["failed"],
        "correct": metrics["correct"],
        "pre_diagnosis_failures": summary["pre_diagnosis_failures"],
        "known_unexecutable": summary["known_unexecutable"],
    }
    for metric in METRICS:
        source = "joint_correct" if metric == "joint" else f"{metric}_correct"
        count = sum(
            row.get("status") == "completed" and row.get(source) is True
            for row in summary.get("runs", {}).values()
        ) if "runs" in summary else None
        view[metric] = {
            "accuracy_over_valid": metrics[f"{metric}_accuracy_over_valid"],
            "accuracy_over_37": metrics["accuracy_over_37"] if metric == "joint" else metrics[f"{metric}_accuracy_over_37"],
        }
        if count is not None:
            view[metric]["correct"] = count
    for cost in COSTS:
        view[f"mean_{cost}_valid"] = metrics[f"mean_{cost}_valid"]
    view["component_correct_but_joint_wrong"] = sum(
        row["status"] == "completed" and row.get("component_correct") is True and row.get("joint_correct") is not True
        for row in summary.get("runs", {}).values()
    ) if "runs" in summary else round(
        metrics["component_accuracy_over_valid"] * valid - metrics["correct"]
    )
    return view


def per_case_map(summary: dict) -> dict[str, dict]:
    rows = summary["per_case"]
    if len(rows) != 37 or len({row["episode_id"] for row in rows}) != 37:
        raise ValueError("Each method must contain exactly 37 unique per-case rows")
    return {row["episode_id"]: row for row in rows}


def compare(ours: dict, vanilla: dict) -> dict:
    if not ours.get("all_37_covered_exactly_once") or not vanilla.get("all_37_covered_exactly_once"):
        raise ValueError("Both merged summaries must pass exact 37-case coverage validation")
    if ours["test_case_count"] != 37 or vanilla["test_case_count"] != 37:
        raise ValueError("Both methods must use the 37-case test set")
    oc, vc = ours["controls"], vanilla["controls"]
    for key in ("model", "max_rounds", "max_steps", "classification"):
        if oc.get(key) != vc.get(key):
            raise ValueError(f"Control mismatch for {key}: {oc.get(key)} != {vc.get(key)}")
    if oc.get("max_team_size") != 3 or vc.get("max_team_size") != 4:
        raise ValueError("Unexpected team-size controls")
    if oc.get("epsilon") != 0.15:
        raise ValueError("Ours must use the frozen replay-selected epsilon=0.15")

    op, vp = per_case_map(ours), per_case_map(vanilla)
    if set(op) != set(vp):
        raise ValueError("Ours and vanilla episode sets differ")
    common_valid = sorted(
        episode for episode in op
        if op[episode]["status"] == "completed" and vp[episode]["status"] == "completed"
    )
    paired = {
        "common_valid": len(common_valid),
        "both_correct": sum(op[e]["correct"] and vp[e]["correct"] for e in common_valid),
        "ours_only_correct": sum(op[e]["correct"] and not vp[e]["correct"] for e in common_valid),
        "vanilla_only_correct": sum(not op[e]["correct"] and vp[e]["correct"] for e in common_valid),
        "neither_correct": sum(not op[e]["correct"] and not vp[e]["correct"] for e in common_valid),
        "ours_correct_on_common_valid": sum(op[e]["correct"] for e in common_valid),
        "vanilla_correct_on_common_valid": sum(vp[e]["correct"] for e in common_valid),
        "ours_only_correct_episodes": [e for e in common_valid if op[e]["correct"] and not vp[e]["correct"]],
        "vanilla_only_correct_episodes": [e for e in common_valid if not op[e]["correct"] and vp[e]["correct"]],
    }
    paired["ours_accuracy_on_common_valid"] = paired["ours_correct_on_common_valid"] / len(common_valid) if common_valid else None
    paired["vanilla_accuracy_on_common_valid"] = paired["vanilla_correct_on_common_valid"] / len(common_valid) if common_valid else None

    categories = {}
    for category in sorted({row["category"] for row in op.values()}):
        episodes = [e for e, row in op.items() if row["category"] == category]
        categories[category] = {"total": len(episodes)}
        for name, rows in (("ours", op), ("vanilla_mas", vp)):
            valid = [e for e in episodes if rows[e]["status"] == "completed"]
            correct = sum(rows[e]["correct"] for e in valid)
            categories[category][name] = {
                "valid": len(valid), "correct": correct,
                "accuracy_over_valid": correct / len(valid) if valid else None,
                "accuracy_over_category_total": correct / len(episodes),
            }

    return {
        "schema_version": 1,
        "created_at": utc_now(),
        "test_case_count": 37,
        "controls": {
            "model": oc["model"], "classification": oc["classification"],
            "max_rounds": oc["max_rounds"], "max_steps": oc["max_steps"],
            "ours_max_team_size": oc["max_team_size"], "vanilla_max_team_size": vc["max_team_size"],
            "ours_epsilon": oc["epsilon"], "ours_memory": "original13_frozen_snapshot",
            "vanilla_memory": False,
        },
        "methods": {
            "ours": method_view(ours, "frozen_memory"),
            "vanilla_mas": method_view(vanilla, "vanilla_mas"),
        },
        "paired_joint_results": paired,
        "categories": categories,
        "interpretation_notes": [
            "Valid-diagnosis accuracy excludes execution failures; conservative 37-case accuracy counts them as incorrect.",
            "Execution failures without a result are pre-diagnosis failures, not wrong model diagnoses.",
            "Component accuracy and joint accuracy answer different questions; component-only matches are not joint successes.",
            "Category and paired results are descriptive single-run comparisons, not causal ablations or significance tests.",
        ],
    }


def fmt(value: float | None, digits: int = 3) -> str:
    return "—" if value is None else f"{value:.{digits}f}"


def write_markdown(path: Path, result: dict) -> None:
    lines = [
        "# ours 与 vanilla_mas：单故障 37 例同口径对比", "",
        "两种方法使用相同模型、观测分类、最大轮数和单专家步数。ours 使用原始 13 例训练后冻结的记忆，测试案例间不传递新记忆；vanilla_mas 不使用记忆并随机选择 4 个专家。", "",
        "## 准确率与成本", "",
        "有效诊断口径排除执行失败；37 例保守口径将失败和不可执行案例计入分母且不计为正确。成本均为各自有效诊断案例的平均值。", "",
        "| 方法 | 有效诊断 | 联合正确 | 联合准确率（有效） | 联合准确率（37例） | 组件（有效） | 层级（有效） | 类型（有效） | 平均轮数 | 平均工具调用 | 平均输入 tokens | 平均输出 tokens | 平均 LLM 秒数 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, label in (("ours", "ours"), ("vanilla_mas", "vanilla_mas")):
        row = result["methods"][name]
        lines.append(
            f"| {label} | {row['valid']}/37 | {row['correct']} | "
            f"{fmt(row['joint']['accuracy_over_valid'])} | {fmt(row['joint']['accuracy_over_37'])} | "
            f"{fmt(row['component']['accuracy_over_valid'])} | {fmt(row['system_level']['accuracy_over_valid'])} | "
            f"{fmt(row['fault_type']['accuracy_over_valid'])} | {fmt(row['mean_rounds_valid'], 2)} | "
            f"{fmt(row['mean_tool_calls_valid'], 2)} | {fmt(row['mean_in_tokens_valid'], 1)} | "
            f"{fmt(row['mean_out_tokens_valid'], 1)} | {fmt(row['mean_llm_seconds_valid'], 2)} |"
        )
    paired = result["paired_joint_results"]
    lines += [
        "", "## 共同有效案例上的逐例配对", "",
        f"共同有效诊断 {paired['common_valid']} 例：ours 联合正确 {paired['ours_correct_on_common_valid']} 例，"
        f"vanilla_mas 联合正确 {paired['vanilla_correct_on_common_valid']} 例；"
        f"仅 ours 正确 {paired['ours_only_correct']} 例，仅 vanilla_mas 正确 {paired['vanilla_only_correct']} 例，"
        f"两者均正确 {paired['both_correct']} 例，两者均错误 {paired['neither_correct']} 例。", "",
        f"仅 ours 正确：{paired['ours_only_correct_episodes'] or '无'}。",
        f"仅 vanilla_mas 正确：{paired['vanilla_only_correct_episodes'] or '无'}。", "",
        "## 分设计类别", "",
        "| 类别 | 总数 | ours 有效/正确 | ours 准确率（有效） | vanilla 有效/正确 | vanilla 准确率（有效） |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for category, row in result["categories"].items():
        o, v = row["ours"], row["vanilla_mas"]
        lines.append(
            f"| {category} | {row['total']} | {o['valid']}/{o['correct']} | {fmt(o['accuracy_over_valid'])} | "
            f"{v['valid']}/{v['correct']} | {fmt(v['accuracy_over_valid'])} |"
        )
    lines += ["", "## 执行完整性", ""]
    for name, label in (("ours", "ours"), ("vanilla_mas", "vanilla_mas")):
        row = result["methods"][name]
        lines.append(
            f"- {label}：诊断前执行失败 {row['pre_diagnosis_failures'] or '无'}；"
            f"已知不可执行 {row['known_unexecutable']}；组件正确但联合错误 {row['component_correct_but_joint_wrong']} 例。"
        )
    lines += [
        "", "这些是单次运行的描述性结果；执行失败不是模型输出了错误诊断，组件单独正确也不等于联合诊断正确。", "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ours", type=Path, required=True, help="Merged memory_effect.json")
    parser.add_argument("--vanilla", type=Path, required=True, help="Merged vanilla_results.json")
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()
    result = compare(load_json(args.ours.resolve()), load_json(args.vanilla.resolve()))
    output = args.output_root.resolve()
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "comparison.json", result)
    write_markdown(output / "comparison.md", result)
    print(f"output={output / 'comparison.json'}")
    print(f"paired={result['paired_joint_results']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
