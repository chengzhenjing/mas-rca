#!/usr/bin/env python3
"""Replay the 37 existing ours trajectories without requiring a stable top-1 to stop."""

from __future__ import annotations

import argparse
from collections import Counter
import json
import math
from pathlib import Path
from statistics import mean
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.audit_selected37_clusterfix import final_runs
from scripts.run_original_stop_replay import (
    answer_key,
    combined_cost,
    is_number,
    load_json,
    normalized,
    sha256,
    single_correct,
    split_llm_costs,
    utc_now,
    write_json,
)

EPSILON = 0.15
MAX_ROUNDS = 4
METRICS = ("joint", "component", "system_level", "fault_type")
COSTS = ("tool_calls", "llm_calls", "in_tokens", "out_tokens", "llm_seconds")


def correctness(answer: dict, truth: dict) -> dict:
    component = answer.get("component") or {}
    expected = truth.get("component") or {}
    component_correct = not expected or bool(component) and all(
        normalized(component.get(key)) == normalized(expected.get(key))
        for key in ("namespace", "kind", "name")
    )
    result = {
        "component": component_correct,
        "system_level": normalized(answer.get("system_level")) == normalized(truth.get("system_level")),
        "fault_type": normalized(answer.get("fault_type")) == normalized(truth.get("fault_type")),
    }
    result["joint"] = single_correct(answer, truth)
    if result["joint"] != all(result[key] for key in ("component", "system_level", "fault_type")):
        raise ValueError("Joint correctness differs from its three component predicates")
    return result


def build_case(entry: dict) -> dict:
    result_path = Path(entry["result_path"])
    trace_path = Path(entry["trace_path"])
    answers_path = result_path.parent / "round_answers.json"
    for path in (result_path, trace_path, answers_path):
        if not path.is_file():
            raise ValueError(f"Missing replay artifact: {path}")
    if sha256(result_path) != entry["result_sha256"] or sha256(trace_path) != entry["trace_sha256"]:
        raise ValueError(f"Replay artifact hash mismatch: {entry['episode_id']}")
    result, trace, answers = (load_json(path) for path in (result_path, trace_path, answers_path))
    episode_id = entry["episode_id"]
    # The trace schema has no top-level episode_id; its audited hash and colocated
    # result/answers paths bind it to the episode recorded in those two documents.
    if any(document.get("episode_id") != episode_id for document in (result, answers)):
        raise ValueError(f"Replay episode identity mismatch: {episode_id}")
    if any(document.get("model") != result.get("model") for document in (trace, answers)):
        raise ValueError(f"Replay model identity mismatch: {episode_id}")
    if any(document.get("error") is not None for document in (result, trace, answers)):
        raise ValueError(f"Cannot replay an errored trajectory: {episode_id}")
    config = result.get("config") or {}
    expected = {
        "max_rounds": MAX_ROUNDS, "max_steps": 6, "max_team_size": 3,
        "force_rounds": False, "stop_rule": "delta", "epsilon": EPSILON,
    }
    if any(config.get(key) != value for key, value in expected.items()):
        raise ValueError(f"Unexpected replay controls for {episode_id}: {config}")
    answer_rounds = answers.get("rounds") or []
    trace_rounds = trace.get("rounds") or []
    round_count = len(answer_rounds)
    if not 2 <= round_count <= MAX_ROUNDS:
        raise ValueError(f"Unexpected round count for {episode_id}: {round_count}")
    if (
        result.get("rounds") != round_count or trace.get("round_count") != round_count
        or entry.get("rounds") != round_count or len(trace_rounds) != round_count
        or [row.get("round") for row in answer_rounds] != list(range(1, round_count + 1))
    ):
        raise ValueError(f"Inconsistent rounds for {episode_id}")
    costs = split_llm_costs(trace.get("llm_calls") or [], round_count=round_count)
    rounds = []
    for answer_row, trace_row, llm_cost in zip(answer_rounds, trace_rounds, costs["rounds"]):
        if trace_row.get("round") != answer_row["round"]:
            raise ValueError(f"Trace round mismatch for {episode_id}")
        answer = answer_row.get("answer") or {}
        answer_decision = answer_row.get("decision") or {}
        # round_answers is persisted before core.py annotates a team-change reset;
        # trace.json contains the final decision object used by the controller.
        decision = trace_row.get("decision") or answer_decision
        if decision.get("delta_hat") != answer_decision.get("delta_hat"):
            raise ValueError(f"Decision delta mismatch for {episode_id} round {answer_row['round']}")
        if not answer or not is_number(answer.get("confidence")):
            raise ValueError(f"Missing answer for {episode_id} round {answer_row['round']}")
        if answer_row["round"] < round_count and not is_number(decision.get("delta_hat")):
            raise ValueError(f"Missing delta for {episode_id} round {answer_row['round']}")
        rounds.append({
            "round": answer_row["round"], "answer": answer,
            "confidence": answer["confidence"], "delta_hat": decision.get("delta_hat"),
            "decision": decision, "correct": correctness(answer, result["ground_truth"]),
            "cost": {**llm_cost, "tool_calls": trace_row["tool_calls"]},
        })
    return {
        "episode_id": episode_id, "ground_truth": result["ground_truth"],
        "setup_cost": costs["setup"], "rounds": rounds,
        "source_result": str(result_path.resolve()),
    }


def replay(
    case: dict,
    *,
    require_same_top: bool,
    epsilon: float = EPSILON,
    reset_on_team_adjustment: bool = True,
) -> dict:
    previous_key, streak = None, 0
    for row in case["rounds"]:
        round_num = row["round"]
        if round_num == MAX_ROUNDS:
            stop_round, reason, early = round_num, "round_budget", False
            break
        key = answer_key(row["answer"])
        same_top = previous_key is not None and key == previous_key
        delta = row["delta_hat"]
        if not is_number(delta):
            raise ValueError(f"Missing replay delta: {case['episode_id']} round {round_num}")
        low_gain = float(delta) < epsilon
        if require_same_top:
            streak = (streak + 1 if same_top else 1) if low_gain else 0
        else:
            streak = streak + 1 if low_gain else 0
        if streak >= 2:
            reason = "two_low_gain_same_top1" if require_same_top else "two_consecutive_low_gain"
            stop_round, reason, early = round_num, reason, True
            break
        previous_key = key
        if reset_on_team_adjustment and row["decision"].get("streak_reset") == "team_adjusted_observation_window":
            streak = 0
    else:
        # Existing two- and three-round trajectories must reproduce their early stop.
        raise ValueError(f"Trajectory ended without a replayed stop: {case['episode_id']}")
    selected = case["rounds"][:stop_round]
    return {
        "stop_round": stop_round, "stop_reason": reason, "early_stop": early,
        "correct": selected[-1]["correct"],
        "answer_key": answer_key(selected[-1]["answer"]),
        "confidence": selected[-1]["confidence"],
        "cost": combined_cost(case["setup_cost"], [row["cost"] for row in selected]),
    }


def summarize(outcomes: list[dict]) -> dict:
    summary = {
        "case_count": len(outcomes),
        "mean_rounds": mean(row["stop_round"] for row in outcomes),
        "stop_round_counts": dict(sorted(Counter(row["stop_round"] for row in outcomes).items())),
        "early_stops": sum(row["early_stop"] for row in outcomes),
        "budget_exhausted": sum(not row["early_stop"] for row in outcomes),
    }
    for metric in METRICS:
        correct = sum(row["correct"][metric] for row in outcomes)
        summary[f"{metric}_correct"] = correct
        summary[f"{metric}_accuracy"] = correct / len(outcomes)
    for cost in COSTS:
        summary[f"mean_{cost}"] = mean(row["cost"][cost] for row in outcomes)
    summary["mean_total_tokens"] = mean(
        row["cost"]["in_tokens"] + row["cost"]["out_tokens"] for row in outcomes
    )
    return summary


def validate_baseline(cases: list[dict], outcomes: list[dict], entries: dict, audit: dict) -> None:
    for case, outcome in zip(cases, outcomes):
        entry = entries[case["episode_id"] + "|frozen_memory"]
        for metric in METRICS:
            field = "joint_correct" if metric == "joint" else f"{metric}_correct"
            if outcome["correct"][metric] != entry.get(field):
                raise ValueError(f"Baseline answer mismatch: {case['episode_id']} {metric}")
        if outcome["stop_round"] != entry["rounds"]:
            raise ValueError(f"Baseline stop mismatch: {case['episode_id']}")
        for cost in COSTS:
            if not math.isclose(outcome["cost"][cost], entry[cost], rel_tol=0, abs_tol=1e-3):
                raise ValueError(f"Baseline cost mismatch: {case['episode_id']} {cost}")
    summary = summarize(outcomes)
    reference = audit["ours"]
    if summary["case_count"] != 37 or summary["joint_correct"] != reference["joint_correct"]:
        raise ValueError("Baseline does not reproduce the audited 37-case accuracy")
    for metric in METRICS:
        if summary[f"{metric}_correct"] != reference[f"{metric}_correct"]:
            raise ValueError(f"Baseline does not reproduce audited metric: {metric}")
    for cost in COSTS:
        key = f"mean_{cost}_valid"
        tolerance = 1e-3 if cost == "llm_seconds" else 1e-6
        if key in reference and not math.isclose(
            summary[f"mean_{cost}"], reference[key], rel_tol=0, abs_tol=tolerance
        ):
            raise ValueError(f"Baseline does not reproduce audited cost: {cost}")


def write_markdown(path: Path, result: dict) -> None:
    baseline, proposed = result["baseline"], result["no_top1_requirement"]
    lines = [
        "# 37 例离线重放：仅要求连续低收益", "",
        "规则：连续两轮 `delta_hat < 0.15` 即停止，不再要求 top-1 不变。"
        "最大轮数、团队调整后的 streak reset、答案评分和成本口径均保持不变。"
        "仅截断已有轨迹，不调用模型，也不代表重新运行后的反事实结果。", "",
        "| 规则 | 联合正确 | 组件正确 | 层级正确 | 类型正确 | 平均轮数 | 提前停止 | 平均工具调用 | 平均 LLM 调用 | 平均输入 tokens | 平均输出 tokens | 平均 LLM 秒数 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for label, row in (("当前：低收益且 top-1 稳定", baseline), ("候选：仅连续低收益", proposed)):
        lines.append(
            f"| {label} | {row['joint_correct']}/37 ({row['joint_accuracy']:.1%}) | "
            f"{row['component_correct']}/37 ({row['component_accuracy']:.1%}) | "
            f"{row['system_level_correct']}/37 ({row['system_level_accuracy']:.1%}) | "
            f"{row['fault_type_correct']}/37 ({row['fault_type_accuracy']:.1%}) | "
            f"{row['mean_rounds']:.3f} | {row['early_stops']} | {row['mean_tool_calls']:.2f} | "
            f"{row['mean_llm_calls']:.2f} | {row['mean_in_tokens']:.1f} | "
            f"{row['mean_out_tokens']:.1f} | {row['mean_llm_seconds']:.2f} |"
        )
    transitions = result["joint_transitions"]
    lines += [
        "", "## 联合答案变化", "",
        f"- 保持正确：{transitions['correct_to_correct']}；保持错误：{transitions['wrong_to_wrong']}。",
        f"- 由对变错：{transitions['correct_to_wrong']}；由错变对：{transitions['wrong_to_correct']}。",
        f"- 由对变错案例：{transitions['correct_to_wrong_episodes'] or '无'}。",
        f"- 由错变对案例：{transitions['wrong_to_correct_episodes'] or '无'}。", "",
        "这是离线前缀重放，不是多次在线重复实验，不能用于显著性或因果声明。", "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ours-root", type=Path, required=True)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()
    root = args.ours_root.resolve()
    entries = final_runs(root, ("shard1", "shard2"))
    cases = [build_case(entry) for _, entry in sorted(entries.items())]
    baseline_outcomes = [replay(case, require_same_top=True) for case in cases]
    proposed_outcomes = [replay(case, require_same_top=False) for case in cases]
    audit = load_json(args.audit.resolve())
    if not audit.get("all_result_and_trace_hashes_match"):
        raise ValueError("Input audit has not verified all artifact hashes")
    validate_baseline(cases, baseline_outcomes, entries, audit)
    baseline, proposed = summarize(baseline_outcomes), summarize(proposed_outcomes)
    per_case = []
    transitions = Counter()
    transition_episodes = {"correct_to_wrong": [], "wrong_to_correct": []}
    for case, before, after in zip(cases, baseline_outcomes, proposed_outcomes):
        old, new = before["correct"]["joint"], after["correct"]["joint"]
        transition = ("correct" if old else "wrong") + "_to_" + ("correct" if new else "wrong")
        transitions[transition] += 1
        if transition in transition_episodes:
            transition_episodes[transition].append(case["episode_id"])
        per_case.append({
            "episode_id": case["episode_id"], "source_result": case["source_result"],
            "baseline": before, "no_top1_requirement": after,
        })
    result = {
        "schema_version": 1, "created_at": utc_now(), "offline_only": True,
        "model_calls_during_replay": 0, "case_count": 37,
        "rule": {
            "epsilon": EPSILON, "max_rounds": MAX_ROUNDS,
            "required_consecutive_low_gain_rounds": 2,
            "require_same_top1": False, "team_adjustment_streak_reset_preserved": True,
        },
        "baseline": baseline, "no_top1_requirement": proposed,
        "joint_transitions": {
            **{
                key: transitions.get(key, 0)
                for key in ("correct_to_correct", "correct_to_wrong", "wrong_to_correct", "wrong_to_wrong")
            },
            **{key + "_episodes": value for key, value in transition_episodes.items()},
        },
        "cost_delta_proposed_minus_baseline": {
            f"mean_{cost}": proposed[f"mean_{cost}"] - baseline[f"mean_{cost}"] for cost in COSTS
        },
        "interpretation": "Offline prefix replay only; not an online counterfactual or significance test.",
    }
    output = args.output_root.resolve()
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "comparison.json", result)
    write_json(output / "per_case.json", {"schema_version": 1, "cases": per_case})
    write_markdown(output / "comparison.md", result)
    print(json.dumps({
        "baseline": baseline, "no_top1_requirement": proposed,
        "joint_transitions": result["joint_transitions"], "output": str(output),
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
