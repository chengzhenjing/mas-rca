#!/usr/bin/env python3
"""校验并展开精简 AIOpsLab 场景矩阵；只生成计划，不连接集群或执行故障。

在 AIOpsLab 仓库根目录运行：
  venv/bin/python scenario_augmentation/expand_matrix.py --check
  venv/bin/python scenario_augmentation/expand_matrix.py
  venv/bin/python scenario_augmentation/expand_matrix.py --native-only
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import shlex
import sys
from pathlib import Path
from typing import Any

import yaml

if __package__:
    from .targets import resolve_target, single_replica_name
else:
    from targets import resolve_target, single_replica_name

AXES = ("target", "workload", "timing")
SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent


def load_yaml(path: Path) -> dict[str, Any]:
    value = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"{path} 的根节点必须是 mapping")
    return value


def stable_seed(base_seed: int, problem_id: str, repeat: int) -> int:
    raw = f"{base_seed}:{problem_id}:{repeat}".encode("utf-8")
    return int.from_bytes(hashlib.sha256(raw).digest()[:4], "big") & 0x7FFFFFFF


def validate_matrix(matrix: dict[str, Any], repo_root: Path) -> None:
    required = {
        "schema_version", "experiment", "fixed_environment", "observability_schedule",
        "defaults", "axes", "cases", "controls",
    }
    missing = required - matrix.keys()
    if missing:
        raise ValueError(f"缺少根字段：{sorted(missing)}")
    if matrix["schema_version"] != "2.1.0":
        raise ValueError("schema_version 必须为 2.1.0")
    if matrix["fixed_environment"]["deployment"] != "kind":
        raise ValueError("精简矩阵要求固定使用 kind 环境")
    if set(matrix["axes"]) != set(AXES):
        raise ValueError("精简矩阵只能包含 target、workload、timing 三个增强维度")

    expected_schedule = [
        {"repeat": 1, "name": "full", "masked_actions": []},
        {"repeat": 2, "name": "no_trace", "masked_actions": ["get_traces", "read_traces"]},
    ]
    schedule = matrix["observability_schedule"]
    if len(schedule) != matrix["defaults"]["repeats"]:
        raise ValueError("observability_schedule 必须覆盖每个 repeat")
    for actual, expected in zip(schedule, expected_schedule):
        if any(actual.get(key) != value for key, value in expected.items()):
            raise ValueError("观测轮次必须依次为 full 和 no_trace，且第二轮仅屏蔽 Trace 动作")

    cases = matrix["cases"]
    if len(cases) != 13:
        raise ValueError(f"基础案例必须为 13 个，实际为 {len(cases)}")
    for collection, key in ((cases, "case_id"), (cases, "native_problem_id")):
        values = [item[key] for item in collection]
        if len(values) != len(set(values)):
            raise ValueError(f"{key} 存在重复值")

    for axis in AXES:
        if axis not in matrix["axes"] or not matrix["axes"][axis]:
            raise ValueError(f"axes.{axis} 不能为空")
        if axis not in matrix["defaults"]["matrix"]:
            raise ValueError(f"defaults.matrix 缺少 {axis}")
        for name, profile in matrix["axes"][axis].items():
            implementation = profile.get("implementation")
            if implementation not in {"native", "adapter_required"}:
                raise ValueError(f"axes.{axis}.{name} 的 implementation 无效")
            if implementation == "adapter_required" and not profile.get("adapter"):
                raise ValueError(f"axes.{axis}.{name} 缺少 adapter")
            if not isinstance(profile.get("parameters"), dict):
                raise ValueError(f"axes.{axis}.{name}.parameters 必须是 mapping")

    registry_text = (repo_root / "aiopslab/orchestrator/problems/registry.py").read_text(
        encoding="utf-8"
    )
    truth = json.loads(
        (repo_root / "paper_experiments/analysis_ground_truth.json").read_text(encoding="utf-8")
    )
    if set(truth) != {case["native_problem_id"] for case in cases}:
        raise ValueError("矩阵案例与 paper_experiments/analysis_ground_truth.json 不一致")

    for case in cases:
        problem_id = case["native_problem_id"]
        if f'"{problem_id}":' not in registry_text:
            raise ValueError(f"ProblemRegistry 中不存在 {problem_id}")
        expected = truth[problem_id]
        actual = case["ground_truth"]
        expected_component = (
            None
            if expected.get("faulty_service") is None
            else {
                "kind": expected.get("faulty_kind", "Deployment"),
                "name": expected["faulty_service"],
            }
        )
        comparisons = {
            "namespace": expected["namespace"],
            "application": expected["application"],
            "component": expected_component,
            "system_level": expected["system_level"],
            "fault_type": expected["fault_type"],
        }
        for field, value in comparisons.items():
            if actual.get(field) != value:
                raise ValueError(
                    f"{problem_id} 的 ground_truth.{field} 不一致："
                    f"{actual.get(field)!r} != {value!r}"
                )

        selection = selection_for(case, matrix["defaults"]["matrix"])
        for axis in AXES:
            names = selection[axis]
            if not names or len(names) != len(set(names)):
                raise ValueError(f"{case['case_id']} 的 {axis} 列表为空或有重复")
            unknown = set(names) - matrix["axes"][axis].keys()
            if unknown:
                raise ValueError(f"{case['case_id']} 引用了未知 {axis} profile：{sorted(unknown)}")
            baseline = matrix["axes"][axis][names[0]]
            if baseline["implementation"] != "native":
                raise ValueError(f"{case['case_id']} 的 {axis} 首项必须是 native 基线")



def selection_for(case: dict[str, Any], defaults: dict[str, Any]) -> dict[str, list[str]]:
    overrides = case.get("matrix_overrides", {})
    return {axis: overrides.get(axis, defaults[axis]) for axis in AXES}


def combinations(selection: dict[str, list[str]], native_only: bool) -> list[tuple[str, dict[str, str]]]:
    baseline = {axis: selection[axis][0] for axis in AXES}
    result = [("baseline", baseline)]
    if native_only:
        return result
    for axis in AXES:
        for value in selection[axis][1:]:
            chosen = dict(baseline)
            chosen[axis] = value
            result.append((f"{axis}:{value}", chosen))
    return result


def native_command(matrix: dict[str, Any], problem_id: str) -> str:
    runner = matrix["defaults"]["runner"]
    return runner["command_template"].format(
        problem_id=problem_id,
        max_rounds=runner["max_rounds"],
    )


def make_episode(
    matrix: dict[str, Any],
    case: dict[str, Any],
    chosen: dict[str, str],
    variation: str,
    repeat: int,
    cases: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    profiles = {
        axis: copy.deepcopy(matrix["axes"][axis][name])
        for axis, name in chosen.items()
    }
    adapters = sorted(
        {
            profile["adapter"]
            for profile in profiles.values()
            if profile["implementation"] == "adapter_required"
        }
    )

    case_id = case["case_id"]
    problem_id = case["native_problem_id"]
    scenario = {
        axis: {
            "name": chosen[axis],
            "implementation": profiles[axis]["implementation"],
            "parameters": profiles[axis]["parameters"],
        }
        for axis in AXES
    }
    episode_id = f"{case_id}--{variation.replace(':', '-')}--r{repeat:03d}"
    # Both observations diagnose the same sampled fault, including alternate-service selection.
    seed = stable_seed(matrix["experiment"]["seed"], problem_id, 1)
    effective_id = resolve_target(problem_id, chosen["target"], seed, cases)
    ground_truth = copy.deepcopy(cases[effective_id]["ground_truth"])
    if chosen["target"] == "single_replica":
        ground_truth["component"]["name"] = single_replica_name(
            ground_truth["component"]["name"]
        )
    observability = copy.deepcopy(matrix["observability_schedule"][repeat - 1])
    args = shlex.split(native_command(matrix, problem_id))
    index = args.index("--problem")
    args[index:index + 2] = ["--episode-id", episode_id]
    return {
        "episode_id": episode_id,
        "case_id": case_id,
        "native_problem_id": problem_id,
        "variation": variation,
        "pair_id": f"{case_id}--r{repeat:03d}",
        "observability_pair_id": f"{case_id}--{variation.replace(':', '-')}",
        "observability": observability,
        "repeat": repeat,
        "seed": seed,
        "dataset": {
            "role": matrix["experiment"]["dataset_role"],
            "split_policy": matrix["experiment"]["split_policy"],
            "split_group": case.get("split_group", problem_id),
        },
        "fixed_environment": copy.deepcopy(matrix["fixed_environment"]),
        "ground_truth": ground_truth,
        "base_ground_truth": copy.deepcopy(case["ground_truth"]),
        "labels": {"fault_injected": True, "root_cause_set": [case_id]},
        "scenario": scenario,
        "execution": {
            "status": "adapter_ready" if adapters else "native_ready",
            "reason": None,
            "required_adapters": adapters,
            "cwd": str(REPO_ROOT.resolve()),
            "command": shlex.join(args),
            "auto_execute": False,
            "seed_passed_to_runner": True,
            "seed_note": "runner 从 episode 读取 seed，用于配对和已注册替代目标的选择。",
        },
        "validation": {
            "verify_service_ready": matrix["controls"]["verify_service_ready"],
            "verify_fault_active": matrix["controls"]["verify_fault_active"],
            "verify_recovery": matrix["controls"]["verify_recovery"],
        },
    }


def expand(matrix: dict[str, Any], mode: str, native_only: bool) -> dict[str, Any]:
    controls = matrix["controls"]
    if mode != "paired_ofat" or controls["generation_mode"] != mode or not controls["paired_episodes"]:
        raise ValueError("当前实验仅支持 paired_ofat 配对单因素设计")
    if controls["noops"] or controls["hard_negatives"]:
        raise ValueError("当前实验仅包含故障场景，请清空 noops 和 hard_negatives")
    cases = {case["native_problem_id"]: case for case in matrix["cases"]}
    episodes = []
    for case in matrix["cases"]:
        overrides = case.get("matrix_overrides", {})
        if not overrides.get("enabled", True):
            continue
        selection = selection_for(case, matrix["defaults"]["matrix"])
        repeats = overrides.get("repeats", matrix["defaults"]["repeats"])
        if repeats != len(matrix["observability_schedule"]):
            raise ValueError("每个故障配置必须完整运行 full 和 no_trace 两个观测轮次")
        variants = combinations(selection, native_only)
        for repeat in range(1, repeats + 1):
            for variation, chosen in variants:
                episodes.append(make_episode(matrix, case, chosen, variation, repeat, cases))

    native_count = sum(e["execution"]["status"] == "native_ready" for e in episodes)
    total = len(episodes)
    if not native_only:
        lower, upper = matrix["controls"]["target_total_range"]
        if not lower <= total <= upper:
            raise ValueError(f"总场景数 {total} 不在要求的 [{lower}, {upper}] 范围内")

    return {
        "schema_version": matrix["schema_version"],
        "experiment": matrix["experiment"]["name"],
        "generation_mode": mode,
        "native_only": native_only,
        "fixed_environment": copy.deepcopy(matrix["fixed_environment"]),
        "observability_schedule": copy.deepcopy(matrix["observability_schedule"]),
        "summary": {
            "base_cases": len(matrix["cases"]),
            "fault_configurations": len({e["observability_pair_id"] for e in episodes}),
            "full_observability_episodes": sum(e["observability"]["name"] == "full" for e in episodes),
            "no_trace_episodes": sum(e["observability"]["name"] == "no_trace" for e in episodes),
            "fault_episodes": len(episodes),
            "native_ready_fault_episodes": native_count,
            "adapter_ready_fault_episodes": total - native_count,
            "adapter_required_fault_episodes": 0,
            "noop_episodes": 0,
            "total_episodes": total,
        },
        "episodes": episodes,
        "noop_episodes": [],
        "hard_negative_templates": [],
        "execution_notice": "本文件只是执行计划；命令仅表示配置可执行，未自动运行或验证集群。",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--matrix", type=Path, default=SCRIPT_DIR / "experiment_matrix.template.yaml"
    )
    parser.add_argument(
        "--schema",
        type=Path,
        default=SCRIPT_DIR / "scenario.schema.yaml",
        help="检查 Schema 为可解析 YAML；完整字段校验由本脚本执行。",
    )
    parser.add_argument("--output", type=Path, default=SCRIPT_DIR / "expanded_plan.yaml")
    parser.add_argument("--mode", choices=["paired_ofat"])
    parser.add_argument("--native-only", action="store_true")
    parser.add_argument("--check", action="store_true", help="只校验和统计，不写输出文件")
    args = parser.parse_args()

    try:
        load_yaml(args.schema)
        matrix = load_yaml(args.matrix)
        validate_matrix(matrix, REPO_ROOT)
        mode = args.mode or matrix["controls"]["generation_mode"]
        plan = expand(matrix, mode, args.native_only)
        if not args.check:
            plan_path = args.output.resolve()
            if plan_path.is_relative_to(REPO_ROOT):
                plan_path = plan_path.relative_to(REPO_ROOT)
            for episode in plan["episodes"]:
                episode["execution"]["command"] += " --plan " + shlex.quote(str(plan_path))
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(
                yaml.safe_dump(plan, allow_unicode=True, sort_keys=False, width=100),
                encoding="utf-8",
            )
        print(json.dumps(plan["summary"], ensure_ascii=False, indent=2))
        if not args.check:
            print(f"执行计划已写入：{args.output.resolve()}")
        print("校验通过；未连接集群，未执行任何故障。")
        return 0
    except (OSError, ValueError, KeyError, TypeError, yaml.YAMLError) as exc:
        print(f"校验失败：{exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
