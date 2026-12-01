#!/usr/bin/env python3
"""Register dataset boundaries, prior outcomes, and the 37-case test pool."""

from __future__ import annotations

from collections import defaultdict
import json
from pathlib import Path
from typing import Any

import yaml

if __package__:
    from .build_selected_paired import TEST_PLAN
    from .case_provenance import (
        MECHANISM_CASE_STUDIES,
        NATIVE_SUCCESS_EPISODES,
        PRIOR_COHORT_ROOT,
        PRIOR_EPISODES,
    )
else:
    from build_selected_paired import TEST_PLAN
    from case_provenance import (
        MECHANISM_CASE_STUDIES,
        NATIVE_SUCCESS_EPISODES,
        PRIOR_COHORT_ROOT,
        PRIOR_EPISODES,
    )


ROOT = Path(__file__).resolve().parents[2]
PAIRED_DIR = ROOT / "scenario_augmentation/paired_cases"
REGISTRY_PATH = PAIRED_DIR / "case_registry.yaml"
MAPPING_PATH = PAIRED_DIR / "CASE_MAPPING.md"


def load_rows(path: Path) -> list[dict[str, Any]]:
    return yaml.safe_load(path.read_text(encoding="utf-8"))["episodes"]


def old_result(record: dict[str, Any] | None) -> dict[str, Any] | None:
    if record is None:
        return None
    metrics = record.get("metrics") or {}
    return {
        "status": record["status"],
        "diagnosis_correct": metrics.get("success_rate"),
        "joint_correct": metrics.get("pair_at_1_mean"),
        "component_accuracy": metrics.get("component_accuracy"),
        "run_error": record.get("run_error"),
    }


def display_result(record: dict[str, Any] | None) -> str:
    if record is None:
        return "无记录"
    if record["status"] != "passed":
        return "执行失败"
    return (
        f"层级＋根因={'对' if record['diagnosis_correct'] == 1 else '错'}；"
        f"联合={'对' if record['joint_correct'] == 1 else '错'}"
    )


def build_registry() -> dict[str, Any]:
    cohort_root = ROOT / PRIOR_COHORT_ROOT
    state = json.loads((cohort_root / "run_state.json").read_text(encoding="utf-8"))
    dynamic = json.loads((cohort_root / "dynamic_analysis.json").read_text(encoding="utf-8"))
    records = {(r["suite"], r["episode_id"], r["method"]): r for r in state["records"]}
    assert len(state["records"]) == 78
    assert len({(r["suite"], r["episode_id"]) for r in state["records"]}) == 39

    prior_groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for record in state["records"]:
        prior_groups[(record["suite"], record["episode_id"])].append(record)
    prior_cases = []
    for (suite, episode_id), group in prior_groups.items():
        by_method = {r["method"]: r for r in group}
        assert set(by_method) == {"ours", "vanilla_mas"}
        prior_cases.append({
            "suite": suite,
            "episode_id": episode_id,
            "ours": old_result(by_method["ours"]),
            "vanilla_mas": old_result(by_method["vanilla_mas"]),
        })

    def suite_items(suite: str) -> list[dict[str, Any]]:
        return [item for item in prior_cases if item["suite"] == suite]

    original_items = suite_items("original")
    native_items = suite_items("native")
    chaos_items = suite_items("chaos")
    assert len(original_items) == len(native_items) == len(chaos_items) == 13
    actual_native_successes = {
        item["episode_id"] for item in native_items
        if item["ours"]["status"] == "passed" and item["ours"]["joint_correct"] == 1
    }
    assert actual_native_successes == set(NATIVE_SUCCESS_EPISODES)

    rows = {row["root_cause_id"]: row for row in load_rows(TEST_PLAN)}
    assert len(rows) == 37
    assert set(rows) == set(PRIOR_EPISODES)
    assert all("chaos" not in item["suite"] for row in rows.values()
               for item in row["provenance"]["prior_episodes"])

    selected_cases = []
    included_native_successes = set()
    for root_cause_id in sorted(rows):
        row = rows[root_cause_id]
        provenance = row["provenance"]
        assert provenance["old_score_reuse_allowed"] is False
        previous = []
        for item in provenance["prior_episodes"]:
            key = (item["suite"], item["episode_id"])
            if key[0] == "native" and key[1] in actual_native_successes:
                included_native_successes.add(key[1])
            previous.append({
                **item,
                "ours": old_result(records.get((*key, "ours"))),
                "vanilla_mas": old_result(records.get((*key, "vanilla_mas"))),
            })
        selected_item = {
            "root_cause_id": root_cause_id,
            "category": row["category"],
            "episode_id": row["episode_id"],
            "statistics_group": root_cause_id,
            "selection_basis": provenance["selection_basis"],
            "relation_to_prior_cohort": provenance["relation_to_prior_cohort"],
            "prior_episodes": previous,
            "usage": "provenance_only_rerun_required",
            "old_score_reuse_allowed": False,
            "final_holdout": False,
        }
        for key in ("replacement_of", "replacement_reason"):
            if key in provenance:
                selected_item[key] = provenance[key]
        selected_cases.append(selected_item)
    assert included_native_successes == actual_native_successes

    dynamic_by_key = {(c["suite"], c["episode_id"]): c for c in dynamic["cases"]}
    case_studies = []
    for key in MECHANISM_CASE_STUDIES:
        assert key[0] != "chaos"
        case = dynamic_by_key[key]
        assert case["dynamic_pair_contribution_and_vanilla_wrong"] is True
        contribution = case["dynamic_contribution"]
        case_studies.append({
            "suite": key[0],
            "episode_id": key[1],
            "first_joint_correct_round": contribution["first_pair_round"],
            "contributing_added_roles": contribution["contributing_added_roles"],
            "selection": "post_hoc_illustrative_success",
            "usage": "qualitative_trajectory_analysis_only",
            "include_in_aggregate_accuracy": False,
        })

    replacement_count = sum("replacement_of" in item for item in selected_cases)
    return {
        "schema_version": "3.0.0",
        "purpose": (
            "Thirty-seven single-version validation cases with disclosed "
            f"outcome-informed selection and {replacement_count} replacements; "
            "not an independent holdout."
        ),
        "policies": {
            "original_cohort": "Development only.",
            "native_transfer_cohort": "All seven prior ours joint-success mechanisms remain represented.",
            "chaos_cohort": "Excluded; retained only for historical audit.",
            "selected_test": (
                "Validation pool only: one episode per root cause; "
                f"{replacement_count} result-informed replacements are disclosed; "
                "rerun every method; never claim independent holdout."
            ),
            "case_studies": "Illustrative trajectories only; never a stand-alone accuracy cohort.",
            "final_holdout": "A separate generalization set with no outcome-based inclusion.",
        },
        "development_original": {
            "result_root": PRIOR_COHORT_ROOT,
            "cases": 13,
            "runs": 26,
            "items": original_items,
        },
        "native_transfer_source": {
            "result_root": PRIOR_COHORT_ROOT,
            "cases": 13,
            "runs": 26,
            "prior_ours_joint_successes": 7,
            "included_prior_ours_joint_successes": 7,
            "items": native_items,
        },
        "excluded_chaos_cohort": {
            "result_root": PRIOR_COHORT_ROOT,
            "cases": 13,
            "runs": 26,
            "usage": "historical_audit_only",
            "items": chaos_items,
        },
        "selected_test": {
            "root_causes": 37,
            "episodes": 37,
            "episodes_per_root_cause": 1,
            "statistics_unit": "root_cause_id",
            "outcome_informed_selection": True,
            "validation_replacements": replacement_count,
            "independent_holdout": False,
            "old_scores_are_test_results": False,
            "items": selected_cases,
        },
        "mechanism_case_studies": {
            "count": 5,
            "include_in_aggregate_accuracy": False,
            "items": case_studies,
        },
        "final_holdout": {
            "status": "pending_freeze",
            "planned_applications": ["TrainTicket", "AstronomyShop"],
            "planned_cases": "6-8",
            "outcome_based_case_inclusion": False,
            "results_available": False,
        },
    }


def build_markdown(registry: dict[str, Any]) -> str:
    replacement_count = registry["selected_test"]["validation_replacements"]
    lines = [
        "# 案例来源、旧结果与使用边界",
        "",
        f"原始 AIOpsLab 13 例只作为开发集；Chaos Mesh 13 例排除；当前验证池包含 37 个根因，每个根因只有 1 个 episode。案例选择优先采用 ours 旧成功机制及其组件迁移，其中 {replacement_count} 例是按 Ours 与消融旧结果进行的验证集替换。该结果知情规则必须披露，本池不作为正式独立测试集。旧分数只作溯源，所有方法均需按新协议重跑。",
        "",
        "## 数据集组成",
        "",
        "| 类别 | 数量 | 用途 |",
        "|---|---:|---|",
        "| 原始开发集 | 13 例／26 次旧运行 | 方法开发与基准参照 |",
        "| Native-transfer 来源集 | 13 例／26 次旧运行 | 7 个 ours 联合成功机制全部保留在验证池 |",
        "| 当前验证池 | 37 根因／37 episodes | 每根因一个 episode；统一重跑；非独立 holdout |",
        "| 机制案例研究 | 5 例 | 仅作轨迹分析，不计算汇总准确率 |",
        "| 已排除 Chaos 集 | 13 例／26 次旧运行 | 仅保留历史审计记录 |",
        "| 独立 Cross-App Holdout | 计划 6–8 例 | 另一个独立泛化集合 |",
        "",
        "## 三十七根因与旧案例映射",
        "",
        "| 新根因 | 类别 | 来源关系 | 旧 episode | 旧 ours | 旧 vanilla_mas | 新用途 |",
        "|---|---|---|---|---|---|---|",
    ]
    for case in registry["selected_test"]["items"]:
        previous = case["prior_episodes"]
        old_ids = "<br>".join(item["episode_id"] for item in previous)
        ours = "<br>".join(display_result(item["ours"]) for item in previous)
        vanilla = "<br>".join(display_result(item["vanilla_mas"]) for item in previous)
        relation = "同组件同机制" if case["relation_to_prior_cohort"] == "same_component_and_mechanism" else "同机制、不同组件"
        usage = "验证重跑；结果知情替换" if "replacement_of" in case else "验证重跑"
        lines.append(
            f"| `{case['root_cause_id']}` | {case['category']} | {relation} | {old_ids} | {ours} | {vanilla} | {usage} |"
        )

    reason_labels = {
        "ours_loss_threshold_stop": "旧验证中 Ours 错、Threshold Stop 对",
        "ours_loss_no_calibration": "旧验证中 Ours 错、w/o Calibration 对",
        "both_wrong_threshold_stop": "旧验证中 Ours 与 Threshold Stop 均错（共同失败，非消融胜例）",
        "both_wrong_no_calibration": "旧验证中 Ours 与 w/o Calibration 均错（共同失败，非消融胜例）",
    }
    lines.extend([
        "",
        "## 结果知情的验证集替换",
        "",
        "以下替换只用于开发和验证，不能据此报告独立测试集上的泛化提升。",
        "",
        "| 删除案例 | 新增案例 | 替换动因 |",
        "|---|---|---|",
    ])
    for case in registry["selected_test"]["items"]:
        if "replacement_of" not in case:
            continue
        reason = reason_labels[case["replacement_reason"]]
        lines.append(
            f"| `{case['replacement_of']}` | `{case['root_cause_id']}` | {reason} |"
        )

    lines.extend([
        "",
        "## 动态调整成功案例（仅作轨迹分析）",
        "",
        "| 旧 episode | 首次联合答对轮次 | 调整时新增角色 |",
        "|---|---:|---|",
    ])
    for case in registry["mechanism_case_studies"]["items"]:
        roles = "、".join(case["contributing_added_roles"])
        lines.append(f"| `{case['episode_id']}` | {case['first_joint_correct_round']} | {roles} |")

    reverse: dict[tuple[str, str], list[str]] = defaultdict(list)
    for root_cause_id, item in PRIOR_EPISODES.items():
        for key in item["previous"]:
            reverse[key].append(root_cause_id)
    study_keys = set(MECHANISM_CASE_STUDIES)
    lines.extend([
        "",
        "## 上一轮 39 例完整去向",
        "",
        "| 旧 episode | 旧 ours | 旧 vanilla_mas | 当前验证池关联 | 用途 |",
        "|---|---|---|---|---|",
    ])
    all_items = (
        registry["development_original"]["items"]
        + registry["native_transfer_source"]["items"]
        + registry["excluded_chaos_cohort"]["items"]
    )
    for case in all_items:
        key = (case["suite"], case["episode_id"])
        roots = reverse.get(key, [])
        linked = "、".join(f"`{root}`" for root in roots) if roots else "—"
        if case["suite"] == "original":
            usage = "原始开发集"
        elif case["suite"] == "native":
            usage = "native-transfer 来源记录"
        else:
            usage = "已排除，仅历史审计"
        if roots:
            usage += "；进入验证池或作为机制迁移来源并重跑"
        if key in study_keys:
            usage += "；成功轨迹案例"
        lines.append(
            f"| `{case['episode_id']}` | {display_result(case['ours'])} | {display_result(case['vanilla_mas'])} | {linked} | {usage} |"
        )
    lines.extend([
        "",
        "## 使用规则",
        "",
        "- 原始 13 例只作为开发集，不与当前验证池混用。",
        "- Chaos Mesh 13 例不进入当前验证池，也不进入机制案例研究。",
        f"- 验证池按 ours 旧成功机制优先选择，且有 {replacement_count} 例结果知情替换，必须在实验记录中披露。",
        "- 共同失败替换只表示双方旧结果均错，不代表消融方法胜出。",
        "- 每个根因只有一个 episode；旧分数不是新验证结果。",
        "- 当前 37 例不是正式独立测试集，不能用于声称无偏泛化性能。",
        "- Cross-App Holdout 是另一个独立泛化集合，独立冻结且不按旧结果筛选。",
        "",
    ])
    return "\n".join(lines)


def main() -> int:
    registry = build_registry()
    REGISTRY_PATH.write_text(yaml.safe_dump(registry, allow_unicode=True, sort_keys=False), encoding="utf-8")
    MAPPING_PATH.write_text(build_markdown(registry), encoding="utf-8")
    print(f"Wrote {REGISTRY_PATH}")
    print(f"Wrote {MAPPING_PATH}")
    print("Verified: 13 original dev, 13 native source, 13 Chaos excluded")
    print("Verified: 37 single-version test cases, all 7 native successes represented")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
