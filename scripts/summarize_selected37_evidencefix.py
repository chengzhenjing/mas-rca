#!/usr/bin/env python3
"""Merge retained results with post-fix replacement and static-initial runs."""

from __future__ import annotations

import argparse
from pathlib import Path
from statistics import mean
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.run_original_stop_replay import TEST_PLAN, load_json, utc_now, write_json
from scripts.run_selected_replacement_ablations import ARMS, replacement_tasks
from scripts.evaluate_original13_frozen_memory import test_tasks

COSTS = ("rounds", "tool_calls", "llm_calls", "in_tokens", "out_tokens", "llm_seconds")
LABELS = {
    "full": "Ours full",
    "static_initial": "Ours-static",
    "threshold_stop": "Threshold Stop",
    "no_calibration": "w/o Calibration",
    "vanilla_mas": "vanilla_mas",
}


def status_rows(root: Path, mode: str) -> dict[tuple[str, str], dict]:
    grouped = {}
    for path in root.rglob("status.json"):
        status = load_json(path)
        if status.get("mode") != mode:
            continue
        for row in status.get("runs", {}).values():
            key = (row["episode_id"], row["arm"])
            grouped.setdefault(key, []).append(row)
    result = {}
    for key, rows in grouped.items():
        completed = [row for row in rows if row.get("status") == "completed"]
        if len(completed) > 1:
            raise ValueError(f"Duplicate completed runs for {key}")
        selected = completed[0] if completed else max(rows, key=lambda row: row.get("updated_at") or "")
        if selected.get("status") == "completed":
            result_path = Path(selected["result_path"])
            trace_path = Path(selected["trace_path"])
            from scripts.run_original_stop_replay import sha256
            if not result_path.is_file() or sha256(result_path) != selected.get("result_sha256"):
                raise ValueError(f"Result hash mismatch for {key}")
            if not trace_path.is_file() or sha256(trace_path) != selected.get("trace_sha256"):
                raise ValueError(f"Trace hash mismatch for {key}")
        result[key] = selected
    return result


def total_cost(case: dict, stop_round: int) -> dict:
    selected = [row for row in case["rounds"] if row["round"] <= stop_round]
    if len(selected) != stop_round:
        raise ValueError(f"Non-contiguous rounds in {case['episode_id']}")
    cost = {"rounds": stop_round}
    for key in COSTS[1:]:
        cost[key] = case["setup_cost"].get(key, 0) + sum(
            (row.get("cost") or {}).get(key, 0) for row in selected
        )
    return cost


def offline_row(task: dict, arm: str, replay: dict) -> dict:
    episode_id = task["episode_id"]
    case = next(row for row in replay["cases"] if row["episode_id"] == episode_id)
    if arm == "threshold_stop":
        projection = next(
            row for row in replay[arm]["per_case"] if row["episode_id"] == episode_id
        )
        stop_round = projection["threshold_stop_round"]
        correct = case["rounds"][stop_round - 1]["correct"]
    elif arm == "no_calibration":
        projection = next(
            row for row in replay[arm]["per_case"] if row["episode_id"] == episode_id
        )
        stop_round = projection["stop_round"]
        correct = projection["correct"]
    else:
        raise ValueError(arm)
    return {
        **task, "arm": arm, "status": "completed", "error": None,
        "origin": "retained_offline_replay_zero_new_model_calls",
        "joint_correct": correct["joint"] is True,
        "component_correct": correct["component"] is True,
        "system_level_correct": correct["system_level"] is True,
        "fault_type_correct": correct["fault_type"] is True,
        **total_cost(case, stop_round),
    }


def online_row(task: dict, arm: str, row: dict, origin: str) -> dict:
    return {
        **task, **row, "arm": arm, "origin": origin,
        "joint_correct": row.get("joint_correct") is True,
        "component_correct": row.get("component_correct") is True,
        "system_level_correct": row.get("system_level_correct") is True,
        "fault_type_correct": row.get("fault_type_correct") is True,
    }


def metrics(rows: list[dict]) -> dict:
    valid = [row for row in rows if row.get("status") == "completed"]
    result = {
        "total": len(rows), "valid": len(valid), "failed": len(rows) - len(valid),
        "joint_correct": sum(row.get("joint_correct") is True for row in rows),
        "joint_accuracy_over_37": sum(row.get("joint_correct") is True for row in rows) / 37,
    }
    for metric in ("component", "system_level", "fault_type"):
        result[f"{metric}_correct"] = sum(row.get(f"{metric}_correct") is True for row in rows)
        result[f"{metric}_accuracy_over_37"] = result[f"{metric}_correct"] / 37
    for cost in COSTS:
        values = [row.get(cost) for row in valid if row.get(cost) is not None]
        result[f"mean_{cost}_valid"] = float(mean(values)) if values else None
    return result


def merge(args) -> dict:
    tasks = test_tasks(args.plan)
    replacement_ids = {row["episode_id"] for row in replacement_tasks(args.plan)}
    old_ours = status_rows(args.old_ours_root, "original13_frozen_memory_test37")
    old_vanilla = status_rows(args.old_vanilla_root, "selected37_vanilla_mas")
    replacements = status_rows(args.replacement_root, "selected9_evidencefix_paired_methods")
    static28 = status_rows(args.static28_root, "selected28_static_initial")
    replay = load_json(args.old_replay)
    rows = {arm: [] for arm in ARMS}
    for task in tasks:
        episode_id = task["episode_id"]
        for arm in ARMS:
            if episode_id in replacement_ids:
                row = replacements.get((episode_id, arm))
                if row is None:
                    raise ValueError(f"Missing replacement run: {episode_id} {arm}")
                rows[arm].append(online_row(
                    task, arm, row, "post_evidencefix_online_rerun",
                ))
            elif arm in {"threshold_stop", "no_calibration"}:
                rows[arm].append(offline_row(task, arm, replay))
            elif arm == "static_initial":
                row = static28.get((episode_id, arm))
                if row is None:
                    raise ValueError(f"Missing retained static run: {episode_id}")
                rows[arm].append(online_row(
                    task, arm, row, "post_evidencefix_online_paired_to_retained_full",
                ))
            else:
                source = old_ours if arm == "full" else old_vanilla
                source_arm = "frozen_memory" if arm == "full" else "vanilla_mas"
                row = source.get((episode_id, source_arm))
                if row is None:
                    raise ValueError(f"Missing retained run: {episode_id} {arm}")
                rows[arm].append(online_row(
                    task, arm, row, "retained_pre_evidencefix_online_reuse",
                ))
    if any(len(selected) != 37 for selected in rows.values()):
        raise ValueError("Every method must cover exactly 37 cases")
    paired = {}
    for arm in ARMS[1:]:
        both = full_only = ablation_only = neither = 0
        full_only_ids, ablation_only_ids = [], []
        for full, other in zip(rows["full"], rows[arm]):
            if full["joint_correct"] and other["joint_correct"]:
                both += 1
            elif full["joint_correct"]:
                full_only += 1
                full_only_ids.append(full["episode_id"])
            elif other["joint_correct"]:
                ablation_only += 1
                ablation_only_ids.append(full["episode_id"])
            else:
                neither += 1
        paired[arm] = {
            "both_correct": both, "full_only_correct": full_only,
            "ablation_only_correct": ablation_only, "neither_correct": neither,
            "full_only_episodes": full_only_ids,
            "ablation_only_episodes": ablation_only_ids,
        }
    return {
        "schema_version": 1, "created_at": utc_now(), "test_case_count": 37,
        "protocol": {
            "model": "qwen3.8-flash", "classification": "observability",
            "max_rounds": 4, "max_steps": 6, "ours_max_team_size": 3,
            "vanilla_max_team_size": 4, "epsilon": 0.15, "tau": 0.8,
            "memory": "13-case frozen source; independent copy per Ours run",
            "static_initial": "Exact paired Ours full opening roles; later team changes disabled",
            "retained_28": (
                "Ours full/vanilla: reused online results; Threshold Stop/w/o Calibration: "
                "reused offline replay; Ours-static: new online runs"
            ),
            "replacement_9": "All five methods rerun online after evidence fixes",
            "independent_holdout": False,
        },
        "methods": {arm: metrics(rows[arm]) for arm in ARMS},
        "paired_with_full": paired,
        "per_case": [
            {
                "episode_id": task["episode_id"], "root_cause_id": task["root_cause_id"],
                "category": task["category"], "replacement": task["episode_id"] in replacement_ids,
                "methods": {
                    arm: {
                        "status": rows[arm][index].get("status"),
                        "joint_correct": rows[arm][index]["joint_correct"],
                        "origin": rows[arm][index]["origin"],
                    } for arm in ARMS
                },
            }
            for index, task in enumerate(tasks)
        ],
    }


def write_markdown(path: Path, result: dict) -> None:
    lines = [
        "# 37 例五方法汇总（验证池）", "",
        "28 个未替换案例复用旧结果，9 个替换案例在证据修复后全部重跑；本池不是独立 holdout。", "",
        "| 方法 | 联合正确 | 联合准确率 | 组件正确 | 层级正确 | 类型正确 | 平均轮数 | 平均工具调用 | 平均输入 tokens | 平均输出 tokens |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for arm, label in LABELS.items():
        row = result["methods"][arm]
        lines.append(
            f"| {label} | {row['joint_correct']}/37 | {row['joint_accuracy_over_37']:.3f} | "
            f"{row['component_correct']}/37 | {row['system_level_correct']}/37 | "
            f"{row['fault_type_correct']}/37 | {row['mean_rounds_valid']:.2f} | "
            f"{row['mean_tool_calls_valid']:.2f} | {row['mean_in_tokens_valid']:.1f} | "
            f"{row['mean_out_tokens_valid']:.1f} |"
        )
    lines += ["", "## 与 Ours full 的逐例联合正确性对比", "",
              "| 方法 | 两者均对 | 仅 Ours 对 | 仅消融/基线对 | 两者均错 |", "|---|---:|---:|---:|---:|"]
    for arm in ARMS[1:]:
        row = result["paired_with_full"][arm]
        lines.append(
            f"| {LABELS[arm]} | {row['both_correct']} | {row['full_only_correct']} | "
            f"{row['ablation_only_correct']} | {row['neither_correct']} |"
        )
    lines += ["", "## 结果来源", "",
              "- 28 例：Ours full、vanilla_mas 复用旧在线结果；Threshold Stop、w/o Calibration 复用旧离线重放；Ours-static 为修复后的新在线运行。",
              "- 9 例：五种方法全部为证据修复后的新在线运行。",
              "- 失败在 37 例保守口径中计为错误；成本只统计有效完成运行。", ""]
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=TEST_PLAN)
    parser.add_argument("--old-ours-root", type=Path, required=True)
    parser.add_argument("--old-vanilla-root", type=Path, required=True)
    parser.add_argument("--old-replay", type=Path, required=True)
    parser.add_argument("--replacement-root", type=Path, required=True)
    parser.add_argument("--static28-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()
    for name in ("plan", "old_ours_root", "old_vanilla_root", "old_replay", "replacement_root", "static28_root", "output_root"):
        setattr(args, name, getattr(args, name).resolve())
    result = merge(args)
    args.output_root.mkdir(parents=True, exist_ok=True)
    write_json(args.output_root / "comparison.json", result)
    write_markdown(args.output_root / "comparison.md", result)
    print(args.output_root / "comparison.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
