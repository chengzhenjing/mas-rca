#!/usr/bin/env python3
"""Re-score a locked RCA60 study, keeping failures and paired denominators visible."""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from statistics import mean

from run_rca60_mechanism_study import (
    DESIGN, FIXED4_ARMS, FIXED_CONTROL, FIXED_FOUR_EXPERTS, LEGACY_FIXED4_ARMS, MODEL, ONLINE_ARMS, ROOT,
    case_manifest_protocols, cohort,
)
from summarize_rca60_g001_additive import evaluate, mechanism_observations
from paper_experiments.multi_root import evaluate_root_causes
from scenario_augmentation.rca60.dual import DUAL_MODE, fault_http
from scenario_augmentation.rca60.observations import TELEMETRY_GAP_BRIEF


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _dual_probes_match(episode, augmentation):
    symptoms = [fault_http(fault["mechanism"]) for fault in episode["faults"]]
    injection = augmentation["injection"]
    recovery = augmentation["recovery"]
    phases = (
        (augmentation["baseline_verification"], (200, 200)),
        (injection["primary_only"], (symptoms[0], 200)),
        (injection["injected"], tuple(symptoms)),
        (recovery["secondary_only"], (200, symptoms[1])),
        (recovery["verification"], (200, 200)),
    )
    return all(
        phase["passed"] and phase["operation_statuses"] == {"primary": a, "secondary": b, "background": 200}
        for phase, (a, b) in phases
    )


def evaluate_run(record, episode, arm, model, background_control=False, fixed4_additive=False,
                 route_variant=False, observation_scope=None, lean_full=False, dual_path_coverage=False,
                 dual_evidence_sweep=False):
    path = Path(record["result_path"])
    result = read_json(path)
    trace = read_json(path.parent / "trace.json")
    config = result["config"]
    rounds = trace["rounds"]
    condition = "vanilla" if arm in {FIXED_CONTROL, FIXED_FOUR_EXPERTS} else arm
    is_full = arm == "full"
    dynamic = arm in {"full", "vanilla_dynamic_team"}
    marginal = arm in {"full", "vanilla_marginal_stop"}
    memory = arm in {"full", "vanilla_memory"}
    calibration = arm in {"full", "vanilla_calibration"}
    cap = 4 if fixed4_additive or dynamic or marginal or arm == FIXED_CONTROL else 1
    team_size = 4 if arm == FIXED_FOUR_EXPERTS else 3
    truth = episode["ground_truth"]
    dual = episode.get("execution_mode") == DUAL_MODE
    if dual:
        truth_ok = evaluate_root_causes(result["ground_truth"]["root_causes"], truth["root_causes"])["root_cause_exact_set"]
        scores = evaluate_root_causes(result["prediction"]["root_causes"], truth["root_causes"])
        fields = scores["per_root_cause"]
        prediction_score = {
            "pair_at_1": scores["root_cause_exact_set"], "score": 100 * scores["root_cause_recall"],
            "component_correct": scores["component_exact_set"],
            "system_level_correct": all(row["system_level_correct"] for row in fields),
            "fault_type_correct": all(row["fault_type_correct"] for row in fields),
            "root_cause_f1": scores["root_cause_f1"], "root_cause_recall": scores["root_cause_recall"],
        }
    else:
        truth_ok = evaluate(result["ground_truth"], truth)["pair_at_1"]
        prediction_score = evaluate(result["prediction"], truth)
    checks = {
        "identity": result.get("episode_id") == episode["episode_id"] and result.get("condition") == condition,
        "method": result.get("method") == ("ours" if is_full else "vanilla_mas"),
        "model": result.get("model") == model
        and (result.get("temperature") == 0 or dual and "temperature" not in result),
        "call_temperature": bool(trace.get("llm_calls")) and all(call.get("temperature") == 0 for call in trace["llm_calls"]),
        "truth": truth_ok,
        "verified_fault": (
            result["augmentation"]["baseline_verification"]["passed"] is True
            and result["augmentation"]["injection"]["injected"]["passed"] is True
        ),
        "recovered": result["error"] is None and result["augmentation"]["recovery"]["passed"] is True,
        "config": all((
            config["max_rounds"] == cap, config["max_steps"] == 6, config["max_team_size"] == team_size,
            config["dynamic_team"] == dynamic, config["use_memory"] == memory,
            config["calibration"] == calibration, (config["stop_rule"] == "delta") == marginal,
            not config["force_rounds"], config.get("lean_full", False) == (lean_full and is_full),
            config.get("dual_path_coverage", False) == (dual_path_coverage and is_full),
            config.get("dual_evidence_sweep", False) == (dual_evidence_sweep and is_full),
        )),
        "rounds": result["rounds"] == len(rounds) and (0 < len(rounds) <= cap if marginal else len(rounds) == cap),
    }
    if dual_path_coverage and is_full:
        checks["separate_failed_operation_evidence"] = any(
            "逐项核实实际失败的子操作" in message["content"]
            for call in trace["llm_calls"] for message in call["messages"]
            if message.get("role") == "user" and isinstance(message.get("content"), str)
        )
    if dual_evidence_sweep and is_full:
        adjudication = trace.get("adjudication") or {}
        checks["direct_evidence_decision"] = (
            adjudication.get("method") == "direct_failed_operation_verification"
            or bool(adjudication.get("direct_verification_error"))
        )
    activity = mechanism_observations(arm, rounds)
    if fixed4_additive:
        if not is_full:
            checks["single_mechanism_exercised"] = all(activity.values())
        checks["fixed_roster_when_required"] = dynamic or all(
            row["team"] == trace["team_selection"]["roles"] for row in rounds
        )
        checks["exact_stopping_rule"] = config["stop_rule"] == ("delta" if marginal else "fixed")
    if route_variant:
        observed = result.get("required_route_check")
        checks["required_route_submission"] = (bool(observed) and trace.get("required_route_check") == observed
                                               and observed["submitted_component"] == result["prediction"]["component"])
    profile = episode.get("case_profile")
    if dual:
        checks["paired_operation_counterfactuals"] = _dual_probes_match(episode, result["augmentation"])
        checks["case_profile"] = result["augmentation"]["case_profile"] == profile
    elif background_control or profile:
        augmentation = result["augmentation"]
        phases = (
            augmentation["baseline_verification"], augmentation["injection"]["injected"],
            augmentation["recovery"]["verification"],
        )
        expected = 500
        if profile:
            expected = {"business_http_500": 500, "api_contract_v1_v2": 422}.get(episode["faults"][0]["mechanism"], 503)
            checks["case_profile"] = augmentation["case_profile"] == profile
            checks["matched_entry_control"] = [phase["entry_probe"]["status"] for phase in phases] == [200, expected, 200]
        background_status = 200 if observation_scope in {"reporter_only", "telemetry_gap_v1"} else expected
        checks["background_negative_control"] = all(
            phase["entry_probe"]["negative_control"]["statuses"] == [background_status] for phase in phases
        )
        checks["main_chain_inferred_from_observations"] = not any(
            "Controlled RCA chain; main chain" in message.get("content", "")
            for call in trace["llm_calls"] for message in call["messages"]
            if message.get("role") == "user"
        )
    if observation_scope == "reporter_only":
        checks["reporter_only_observations"] = any(
            "业务日志及由日志聚合的调用观测仅覆盖报障服务" in message["content"]
            for call in trace["llm_calls"] for message in call["messages"]
            if message.get("role") == "user" and isinstance(message.get("content"), str)
        )
    if observation_scope == "telemetry_gap_v1":
        checks["telemetry_gap_observations"] = any(
            TELEMETRY_GAP_BRIEF in message["content"]
            for call in trace["llm_calls"] for message in call["messages"]
            if message.get("role") == "user" and isinstance(message.get("content"), str)
        )
    return {
        "case": episode["episode_id"], "group": episode["group_id"], "arm": arm,
        **prediction_score,
        "valid": all(checks.values()), "checks": checks,
        "initial_team": trace["team_selection"]["roles"],
        "rounds": len(rounds), "TTA": result.get("TTA"),
        "tokens": (result.get("in_tokens") or 0) + (result.get("out_tokens") or 0),
        "tool_calls": result.get("tool_calls"),
        "failed_llm_calls": result.get("failed_llm_calls"),
        "mechanism_activity": activity,
        **({"execution_origin": result["execution_origin"]} if "execution_origin" in result else {}),
        **({"online_memory": result["online_memory"], "memory_record": result["memory_record"]}
           if "online_memory" in result else {}),
        "result_path": str(path),
    }


def aggregate(rows):
    if not rows:
        return {"n": 0}
    tta = [row["TTA"] for row in rows if row["TTA"] is not None]
    return {
        "n": len(rows), "exact": sum(row["pair_at_1"] for row in rows),
        "mean_score": mean(row["score"] for row in rows),
        "mean_minutes": mean(tta) / 60 if tta else None,
        "mean_tokens": mean(row["tokens"] for row in rows),
        "mean_rounds": mean(row["rounds"] for row in rows),
        **({"mean_root_cause_f1": mean(row["root_cause_f1"] for row in rows),
            "mean_root_cause_recall": mean(row["root_cause_recall"] for row in rows)}
           if "root_cause_f1" in rows[0] else {}),
    }


def summarize(work):
    lock = read_json(work / "cohort.json")
    status = read_json(work / "status.json")
    design_path = ROOT / lock["design_path"] if lock.get("design_path") else DESIGN
    episodes = {r["episode_id"]: r for r in cohort(lock["split"], design_path)}
    case_scopes, manifest_digest = case_manifest_protocols(design_path)
    if lock.get("case_manifest_sha256") != manifest_digest or lock.get("case_observation_scopes", {}) != case_scopes:
        raise ValueError("The results do not match the locked case manifest")
    arms = lock["arms"]
    fixed4_additive = lock.get("baseline_arm") == FIXED_CONTROL
    online_order = lock.get("online_memory_case_order")
    combined = fixed4_additive and "full" in arms
    route_variant = lock.get("full_variant") == "required_route_v1"
    full_only = route_variant or lock.get("full_only", False)
    comparison = ("full",) if full_only else (*FIXED4_ARMS, "full") if combined else FIXED4_ARMS
    if fixed4_additive and tuple(arms) != (comparison if online_order is not None else LEGACY_FIXED4_ARMS):
        raise ValueError("The four-round comparison must contain the fixed team and all four additions")
    if lock["design_sha256"] != hashlib.sha256(design_path.read_bytes()).hexdigest() or list(episodes) != lock["cases"]:
        raise ValueError("The results do not match the locked design")
    rows, problems, found = {}, {}, Counter()
    for case, episode in episodes.items():
        for arm in arms:
            key = f"{case}:{arm}"
            record = status["runs"].get(key, {"status": "pending"})
            found[record["status"]] += 1
            if record["status"] == "completed":
                try:
                    rows[case, arm] = evaluate_run(record, episode, arm, lock.get("model", MODEL),
                                                   lock.get("background_negative_control", False), fixed4_additive,
                                                   route_variant, case_scopes.get(case, lock.get("observation_scope")),
                                                   lean_full=lock.get("lean_full", False),
                                                   dual_path_coverage=lock.get("dual_path_coverage", False),
                                                   dual_evidence_sweep=lock.get("dual_evidence_sweep", False))
                except (KeyError, OSError, ValueError) as exc:
                    problems[key] = f"Artifact verification failed: {exc}"
            elif record["status"] == "failed":
                problems[key] = {"returncode": record.get("returncode"), "log": record.get("log_path")}
    if online_order is not None:
        if len(online_order) != len(episodes) or set(online_order) != set(episodes):
            raise ValueError("Online memory order must cover every case exactly once")
        blocks = lock.get("memory_blocks", [online_order])
        if [case for block in blocks for case in block] != online_order:
            raise ValueError("Memory blocks do not cover the locked case order")
        online_arms = [arm for arm in (*ONLINE_ARMS, "full") if arm in arms]
        for arm, block in ((arm, block) for arm in online_arms for block in blocks):
            previous_sha, previous_count = lock["memory_sha256"], None
            for case in block:
                row = rows.get((case, arm))
                if row is None:
                    previous_sha, previous_count = None, None
                    continue
                memory = row.get("online_memory", {})
                passed = False
                try:
                    raw = (Path(memory["output_path"]) / "memory.json").read_bytes()
                    records = json.loads(raw)
                    current = records[-1]
                    passed = (
                        previous_sha is not None and memory["input_sha256"] == previous_sha
                        and (previous_count is None or memory["input_count"] == previous_count)
                        and hashlib.sha256(raw).hexdigest() == memory["output_sha256"]
                        and len(records) == memory["output_count"] == memory["input_count"] + 1
                        and current["id"] == row["memory_record"] and current["problem_id"] == episodes[case]["problem_id"]
                        and current["ground_truth"] is None and bool(current["unverified_prediction"])
                    )
                except (KeyError, OSError, ValueError, TypeError, IndexError):
                    pass
                row["checks"]["online_memory_lineage"] = passed
                previous_sha = memory["output_sha256"] if passed else None
                previous_count = memory["output_count"] if passed else None
    for case in episodes:
        case_rows = [rows[case, arm] for arm in arms if (case, arm) in rows]
        same_team = len({tuple(row["initial_team"]) for row in case_rows if row["arm"] != FIXED_FOUR_EXPERTS}) <= 1
        opening = lock.get("opening_rosters", {}).get(case)
        for row in case_rows:
            row["checks"]["same_initial_team"] = same_team
            if opening:
                row["checks"]["locked_initial_team"] = row["initial_team"][:3] == opening["roles"]
            if online_order is not None:
                planned = lock["four_expert_rosters"][case]
                row["checks"]["paired_expert_count"] = row["initial_team"] == (
                    planned if row["arm"] == FIXED_FOUR_EXPERTS else planned[:3]
                )
            row["valid"] = all(row["checks"].values())
            if not row["valid"]:
                problems[f"{case}:{row['arm']}"] = [name for name, passed in row["checks"].items() if not passed]
    valid = {key: row for key, row in rows.items() if row["valid"]}
    common = [case for case in episodes if all((case, arm) in valid for arm in arms)]
    paired = {}
    reference = FIXED_CONTROL if fixed4_additive and not full_only else "full"
    for arm in arms:
        if arm == reference:
            continue
        first, second = (arm, reference) if fixed4_additive else (reference, arm)
        pairs = [(valid[case, first], valid[case, second]) for case in episodes
                 if (case, first) in valid and (case, second) in valid]
        exact_diffs = [a["pair_at_1"] - b["pair_at_1"] for a, b in pairs]
        paired[arm] = {
            "n": len(pairs), "wins": exact_diffs.count(1), "ties": exact_diffs.count(0),
            "losses": exact_diffs.count(-1),
            "mean_score_delta": mean(a["score"] - b["score"] for a, b in pairs) if pairs else None,
        }
    report = {
        "split": lock["split"], "model": lock.get("model", MODEL), "expected": len(episodes) * len(arms),
        "runner_counts": dict(found),
        "valid": len(valid), "all_arms_paired_cases": common, "problems": problems,
        "per_arm": {arm: aggregate([r for (c, k), r in valid.items() if k == arm]) for arm in arms},
        "common_cases_per_arm": {arm: aggregate([valid[c, arm] for c in common]) for arm in arms},
        "rows": list(rows.values()),
    }
    if fixed4_additive:
        if route_variant:
            report["full_variant"] = lock["full_variant"]
        elif not full_only:
            report.update(baseline_arm=reference, paired_vs_fixed4=paired)
        if online_order is not None:
            report["online_memory_case_order"] = online_order
            report["per_batch"] = [
                {"cases": block, "per_arm": {arm: aggregate([valid[c, arm] for c in block if (c, arm) in valid])
                                            for arm in arms}}
                for block in blocks
            ]
        if combined and not full_only:
            for arm in arms:
                if arm == "full":
                    continue
                differences = [valid[c, "full"]["pair_at_1"] - valid[c, arm]["pair_at_1"] for c in common]
                report.setdefault("paired_full", {})[arm] = {
                    "n": len(common), "wins": differences.count(1), "ties": differences.count(0),
                    "losses": differences.count(-1),
                }
            report["full_wins_every_exact_comparison"] = (
                all(pair["wins"] > pair["losses"] for pair in report["paired_full"].values())
                if len(common) == len(episodes) else None
            )
    else:
        report.update(paired_full=paired, full_wins_every_exact_comparison=(
            all(stats["wins"] > stats["losses"] for stats in paired.values())
            if paired and len(common) == len(episodes) else None
        ))
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_name")
    args = parser.parse_args()
    if Path(args.run_name).name != args.run_name or args.run_name in {"", ".", ".."}:
        parser.error("run_name must be a single directory name")
    work = ROOT / ".parallel" / args.run_name
    report = summarize(work)
    temp = work / "paired_summary.json.tmp"
    temp.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    temp.replace(work / "paired_summary.json")
    print(json.dumps({key: value for key, value in report.items() if key != "rows"}, indent=2))


if __name__ == "__main__":
    main()
