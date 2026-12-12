#!/usr/bin/env python3
"""Replay current Full's native stopping decisions on validated trajectory prefixes."""

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from paper_experiments.common import GROUND_TRUTH, config_for, ground_truth_for
from scripts.run_native_full_stop_grid import CLASSIFICATIONS, NAME, MODEL, ROUND_GRID, EPSILON_GRID, sha
from scripts.run_original_stop_replay import DEFAULT, combined_cost, is_number, normalized, single_correct, split_llm_costs, summarize, write_csv, write_json


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def label_correct(answer, truth):
    return all(normalized(answer.get(k)) == normalized(truth[k]) for k in ("system_level", "fault_type"))


def replay_current(case, epsilon, max_rounds):
    prefix = []
    for row in case["rounds"][:max_rounds]:
        reason = None
        decision = row["decision"]
        if not row["answer"]:
            reason = "unsubmitted_diagnosis"
        elif row["round"] == max_rounds:
            reason = "round_budget"
        elif (is_number(delta := decision.get("delta_hat")) and delta < epsilon
              and not decision["low_gain_stop_deferred"]):
            reason = "single_low_gain"
        cost = dict(row["cost"])
        if reason == "round_budget":
            for key, value in row["stop_adjust_cost"].items():
                cost[key] -= value
        prefix.append(cost)
        if reason:
            return {"stop_round": row["round"], "stop_reason": reason, "early_stop": reason == "single_low_gain",
                    "correct": row["label_correct"], "component_and_labels_correct": row["component_and_labels_correct"],
                    "cost": combined_cost(case["setup_cost"], prefix)}
    raise ValueError(f"No valid stopping outcome: {case['case_id']}")


def trajectory(case, run, protocol, classification=None):
    result_path, trace_path = Path(run["result_path"]), Path(run["trace_path"])
    answer_path = result_path.with_name("round_answers.json")
    result, trace, answers = map(read, (result_path, trace_path, answer_path))
    truth = ground_truth_for(case)
    assert all(not x.get("error") and x["model"] == MODEL for x in (result, trace, answers)), case
    assert result["problem_id"] == answers["problem_id"] == case and answers["complete"], case
    assert result["method"] == "ours" and result["condition"] == "full" and result["temperature"] == 0, case
    assert result["ground_truth"] == truth and result["online_memory"]["input_sha256"] == protocol["empty_memory_sha256"], case
    opening_teams = protocol["opening_teams"]
    if classification is not None:
        command = run["command"]
        assert run["arm"] == classification == command[command.index("--classification") + 1], case
        opening_teams = opening_teams[classification]
    opening = opening_teams[case]
    expected = config_for("full", max_rounds=5, max_steps=6, initial_team=opening,
                          force_rounds=True, epsilon=1, dual_evidence_sweep=False).to_dict()
    assert result["config"] == expected and trace["force_rounds"] and answers["force_rounds"], case
    count = result["rounds"]
    assert count == trace["round_count"] == len(trace["rounds"]) == len(answers["rounds"]), case
    assert trace["rounds"][0]["team"] == opening, case
    calls = trace["llm_calls"]
    assert all(call["temperature"] == 0 for call in calls), case
    costs = split_llm_costs(calls, round_count=count)
    assert all(sum(r[key] for r in [costs["setup"], *costs["rounds"]]) == result[key]
               for key in ("llm_calls", "in_tokens", "out_tokens")), case
    rounds = []
    for index, (snap, live) in enumerate(zip(answers["rounds"], trace["rounds"]), 1):
        answer, decision = snap["answer"], snap["decision"]
        assert snap["round"] == live["round"] == index and answer == live["answer"], case
        assert all(live["decision"].get(key) == value for key, value in decision.items()), case
        assert not live["history_ids"], case
        if not answer:
            assert index == count and result["diagnosis_abstention"] == "no_valid_proposal", case
        elif index < count:
            assert (decision.get("stop_estimate_invalid") or
                    (is_number(decision.get("delta_hat")) and "low_gain_stop_deferred" in decision
                     and decision.get("early_stop_suppressed"))), case
        else:
            assert index == 5 and decision["forced"] and decision["reason"] == "round budget exhausted", case
        rounds.append({"round": index, "team": live["team"],
                       "answer": {k: answer[k] for k in ("component", "system_level", "fault_type", "confidence") if k in answer},
                       "decision": {k: decision[k] for k in ("action", "reason", "delta_hat", "low_gain_stop_deferred", "stop_estimate_invalid") if k in decision},
                       "label_correct": label_correct(answer, truth), "component_and_labels_correct": single_correct(answer, truth),
                       "cost": {**costs["rounds"][index-1], "tool_calls": live["tool_calls"]},
                       "stop_adjust_cost": costs["stop_adjust"][index-1]})
    return {"case_id": case, "ground_truth": truth, "setup_cost": costs["setup"], "rounds": rounds,
            "collected_wall_seconds": result["TTA"],
            "artifact_sha256": {p.name: sha(p) for p in (result_path, trace_path, answer_path)}}


def markdown(out):
    rows = {(r["epsilon"], r["max_rounds"]): r["correct"] for r in out["rows"]}
    lines = [
        "# Full 在 AIOpsLab 原生 13 例上的停止参数网格",
        "",
        "固定 qwen3.8-flash、温度 0、每例已锁定的开局团队和空记忆，每轮每位专家最多六步。"
        "用每例最多五轮的 Full 轨迹，离线回放当前的单轮低增益停止和延期条件。",
        "",
        "主指标要求系统层和故障类型均正确。组件联合正确数另见逐例结果。"
        "同一批案例用于网格选择，表中准确率是这 13 例的回放结果。"
        "Token 按轨迹前缀累计，LLM 秒数为请求时间之和。",
        "",
        "| 配置 | 最大轮数 | ε | 正确数 | 平均停止轮数 | 平均诊断 Token |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for label, row in (("当前默认", out["default_result"]), ("准确率最优时 Token 最少", out["selected_best"])):
        lines.append(f"| {label} | {row['max_rounds']} | {row['epsilon']:.3f} | {row['correct']}/13 | "
                     f"{row['mean_stop_round']:.2f} | {row['mean_total_tokens_including_setup']:,.0f} |")
    lines.extend(["", "## 网格正确数（满分 13）", "", "| ε | 1 轮 | 2 轮 | 3 轮 | 4 轮 | 5 轮 |",
                  "| ---: | ---: | ---: | ---: | ---: | ---: |"])
    for epsilon in EPSILON_GRID:
        lines.append(f"| {epsilon:.3f} | " + " | ".join(str(rows[epsilon, n]) for n in ROUND_GRID) + " |")
    lines.extend(["", "[完整网格和成本](grid.csv) · [逐例结果、轨迹和源码指纹](results.json)", ""])
    return "\n".join(lines)


def replay_grid(cases):
    rows, per_case = [], []
    for length in ROUND_GRID:
        for epsilon in EPSILON_GRID:
            outcomes = [replay_current(case, epsilon, length) for case in cases]
            row = summarize(cases, outcomes, epsilon, length)
            reasons = Counter(item["stop_reason"] for item in outcomes)
            row.update(budget_exhausted=reasons["round_budget"], unsubmitted=reasons["unsubmitted_diagnosis"],
                       component_and_labels_correct=sum(item["component_and_labels_correct"] for item in outcomes))
            rows.append(row)
            per_case.append({"epsilon": epsilon, "max_rounds": length,
                             "cases": [{"case": case["case_id"], **outcome} for case, outcome in zip(cases, outcomes)]})
    assert len(rows) == 75 and all(len(row["cases"]) == len(cases) for row in per_case)
    best = min(rows, key=lambda x: (-x["correct"], x["mean_total_tokens_including_setup"],
                                   x["mean_stop_round"], x["max_rounds"], x["epsilon"]))
    default = next(row for row in rows if row["is_current_default"])
    return {"case_count": len(cases), "configuration_count": len(rows),
           "default": DEFAULT, "default_result": default, "selected_best": best,
           "rows": rows, "per_case": per_case, "trajectories": cases}


TAXONOMY_LABELS = {"system_layer": "按系统层", "fault_type": "按故障类型", "observability": "按可观测信号"}


def endpoint_provenance(path, results):
    transition = read(path)
    preserved = set(transition["preserved_trajectory_ids"])
    case_ids = {arm: {case["case_id"] for case in grid["trajectories"]} for arm, grid in results.items()}
    assert transition["diagnosis_model"] == MODEL
    assert preserved <= {f"{case}:{arm}" for arm, cases in case_ids.items() for case in cases}
    resumed = {arm: {case for case in cases if f"{case}:{arm}" not in preserved} for arm, cases in case_ids.items()}
    paired = sorted(set.intersection(*resumed.values()))
    return {
        **transition,
        "trajectory_counts": {arm: {"before_switch": len(case_ids[arm] - cases), "after_switch": len(cases)}
                              for arm, cases in resumed.items()},
        "all_new_endpoint_case_ids": paired,
        "all_new_endpoint_default_correct": {
            arm: sum(replay_current(case, DEFAULT["epsilon"], DEFAULT["max_rounds"])["correct"]
                     for case in grid["trajectories"] if case["case_id"] in paired)
            for arm, grid in results.items()
        },
    }


def markdown_taxonomies(out):
    lines = [
        "# Full 在 AIOpsLab 原生 13 例上的三种智能体划分网格",
        "",
        "三种划分各自重新诊断同一批原生案例。固定 qwen3.8-flash、温度 0、三人开局、六步工具预算和空记忆。"
        "每例在对应角色库中按同一规则锁定开局团队，后续轮次可调整团队。每例的写入记忆独立保存。",
        "",
        "每例最多采集五轮。每种划分离线回放 5 个最大轮数与 15 个 ε 的组合。"
        "默认最大轮数为 4，ε 为 0.075。网格最优先按系统层与故障类型联合正确数排序，再按平均诊断 Token 和轮数排序。"
        "耗时指标为模型请求耗时之和。网格参数和准确率使用同一批 13 例。",
        "",
    ]
    if provenance := out.get("diagnosis_endpoint_provenance"):
        previous = len(provenance["preserved_trajectory_ids"])
        resumed = out["trajectory_count"] - previous
        lines.extend([f"前 {previous} 条已核验轨迹使用百炼工作空间，后续 {resumed} 条使用 Token Plan。"
                      "两段均请求 qwen3.8-flash，端点差异可能影响准确率、Token 和耗时。", ""])
    lines.extend(["| 智能体划分 | 配置 | 最大轮数 | ε | 正确数 | 组件与标签联合正确 | 平均轮数 | 平均诊断 Token | 平均 LLM 秒数 |",
                  "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"])
    for classification, result in out["classifications"].items():
        name = TAXONOMY_LABELS[classification]
        for label, row in (("默认", result["default_result"]), ("网格最优", result["selected_best"])):
            lines.append(f"| {name} | {label} | {row['max_rounds']} | {row['epsilon']:.3f} | {row['correct']}/13 | "
                         f"{row['component_and_labels_correct']}/13 | {row['mean_stop_round']:.2f} | "
                         f"{row['mean_total_tokens_including_setup']:,.0f} | {row['mean_llm_seconds_including_setup']:,.1f} |")
    if provenance and (count := len(provenance["all_new_endpoint_case_ids"])):
        paired = "、".join(f"{TAXONOMY_LABELS[arm]} {correct}/{count}" for arm, correct in
                          provenance["all_new_endpoint_default_correct"].items())
        lines.extend(["", f"三种划分均使用 Token Plan 的 {count} 个配对案例，默认参数下的正确数为{paired}。"])
    for classification, result in out["classifications"].items():
        scores = {(r["epsilon"], r["max_rounds"]): r["correct"] for r in result["rows"]}
        lines.extend(["", f"## {TAXONOMY_LABELS[classification]}的网格正确数", "",
                      "| ε | 1 轮 | 2 轮 | 3 轮 | 4 轮 | 5 轮 |",
                      "| ---: | ---: | ---: | ---: | ---: | ---: |"])
        for epsilon in EPSILON_GRID:
            lines.append(f"| {epsilon:.3f} | " + " | ".join(str(scores[epsilon, n]) for n in ROUND_GRID) + " |")
    lines.extend(["", "[完整网格和成本](grid.csv) · [逐例结果、轨迹和源码指纹](results.json)", ""])
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, default=ROOT / ".parallel" / NAME)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--progress", action="store_true", help="Verify and report finished trajectories without publishing a grid")
    args = parser.parse_args()
    if not args.progress and args.output is None:
        parser.error("--output is required to publish a grid")
    protocol, status = (read(args.work / name) for name in ("protocol.json", "status.json"))
    assert protocol["rounds"] == ROUND_GRID and protocol["epsilons"] == EPSILON_GRID and protocol["collection_epsilon"] == 1
    assert all(sha(ROOT / name) == digest for name, digest in protocol["source_sha256"].items())
    taxonomies = protocol.get("classifications")
    assert taxonomies is None or taxonomies == list(CLASSIFICATIONS)
    arms = taxonomies or ["full_paired"]
    expected = sorted(GROUND_TRUTH)
    runs = status["runs"]
    keys = {f"{case}:{arm}" for case in expected for arm in arms}
    assert not runs.keys() - keys
    assert {f"{job['case']}:{job['arm']}" for job in protocol["jobs"]} == keys
    verified = {}
    for arm in arms:
        verified[arm] = [trajectory(case, run, protocol, arm if taxonomies else None) for case in expected
                         if (run := runs.get(f"{case}:{arm}", {})).get("status") == "completed"]
    if args.progress:
        paired = set.intersection(*(set(row["case_id"] for row in group) for group in verified.values()))
        def correct_at_default(case):
            return replay_current(case, DEFAULT["epsilon"], DEFAULT["max_rounds"])["correct"]

        print(json.dumps({"expected": len(keys), "paired_cases_completed": len(paired), "arms": {
            arm: {"completed": len(cases), "default_correct": sum(correct_at_default(case) for case in cases),
                  "paired_default_correct": sum(correct_at_default(case) for case in cases if case["case_id"] in paired)}
            for arm, cases in verified.items()
        }}))
        return
    assert all(len(group) == len(expected) for group in verified.values()), "Some trajectories are incomplete"
    results = {arm: replay_grid(cases) for arm, cases in verified.items()}
    out = {"complete": True, "protocol": protocol,
           "evaluation": "offline_prefix_replay_current_single_low_gain_stop",
           "selection": "native label exact accuracy, then mean diagnosis tokens, rounds, cap, epsilon"}
    if taxonomies:
        out.update(case_count=len(expected), trajectory_count=len(keys),
                   configuration_count=sum(result["configuration_count"] for result in results.values()),
                   classifications=results)
        transition = args.work / "endpoint_transition.json"
        if transition.is_file():
            out["diagnosis_endpoint_provenance"] = endpoint_provenance(transition, results)
        rows = [{"classification": arm, **row} for arm, result in results.items() for row in result["rows"]]
        report = markdown_taxonomies(out)
    else:
        out.update(results["full_paired"])
        rows, report = out["rows"], markdown(out)
    write_json(args.output / "results.json", out)
    write_csv(args.output / "grid.csv", rows)
    (args.output / "README.md").write_text(report, encoding="utf-8")
    print(json.dumps({"complete": True, "case_count": len(expected), "configuration_count": len(rows), "arms": {
        arm: {key: result[key] for key in ("default_result", "selected_best")} for arm, result in results.items()
    }}, ensure_ascii=False))


if __name__ == "__main__":
    main()
