#!/usr/bin/env python3
"""Validate and summarize the RCA60 g001 Vanilla+one matrix."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import replace
import json
import os
from pathlib import Path
from statistics import mean
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from paper_experiments.common import (  # noqa: E402
    config_for, load_roles, paired_initial_team, vanilla_config_for,
)
from scenario_augmentation.rca60.observations import scoped_roles  # noqa: E402
RUN_NAME = os.environ.get("RCA60_RUN_NAME", "rca60_g001_qwen37plus_additive_v1")
EXPECTED_TEMPERATURE = float(os.environ["RCA60_LLM_TEMPERATURE"]) if os.environ.get("RCA60_LLM_TEMPERATURE") is not None else None
EPSILON = float(os.environ.get("RCA60_EPSILON", "0.075"))
WORK = ROOT / ".parallel" / RUN_NAME
STATUS = WORK / "status.json"
OUTPUT = WORK / "additive_summary.json"
ARMS = (
    "vanilla",
    "vanilla_dynamic_team",
    "vanilla_marginal_stop",
    "vanilla_memory",
    "vanilla_calibration",
    "full",
)
CASES = tuple(filter(None, os.environ.get(
    "RCA60_CASES", "rca-463931,rca-471820,rca-898939",
).split(",")))
ADDITIONS = {
    "vanilla": [],
    "vanilla_dynamic_team": ["dynamic_team"],
    "vanilla_marginal_stop": ["marginal_stop"],
    "vanilla_memory": ["memory"],
    "vanilla_calibration": ["calibration"],
    "full": [],
}


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def same(left, right) -> bool:
    return str(left or "").strip().casefold() == str(right or "").strip().casefold()


def evaluate(answer: dict, truth: dict) -> dict:
    predicted = answer.get("component") or {}
    expected = truth.get("component") or {}
    component = all(same(predicted.get(key), expected.get(key)) for key in ("namespace", "kind", "name"))
    level = same(answer.get("system_level"), truth.get("system_level"))
    fault = same(answer.get("fault_type"), truth.get("fault_type"))
    dimensions = (component, level, fault)
    return {
        "component_correct": component,
        "system_level_correct": level,
        "fault_type_correct": fault,
        "pair_at_1": all(dimensions),
        # Equal weight for the three reported dimensions; never hide a wrong component.
        "score": 100.0 * mean(dimensions),
    }


def answer_text(answer: dict) -> str:
    component = answer.get("component") or {}
    return f"{component.get('kind')}/{component.get('name')} · {answer.get('system_level')} · {answer.get('fault_type')}"


def expected_config(case: str, arm: str):
    if arm != "full":
        return vanilla_config_for(arm, max_steps=6, max_team_size=3, epsilon=EPSILON)
    expected = config_for("full", max_rounds=4, max_steps=6, max_team_size=3, epsilon=EPSILON,
                          dual_evidence_sweep=False)
    if expected.initial_team is None:
        roles = scoped_roles(load_roles("observability"))
        opening = paired_initial_team(
            roles, f"0:rca60-{case}-analysis:1", expected.max_team_size,
        )
        expected = replace(expected, initial_team=tuple(role.id for role in opening))
    return expected


def matches_config(config: dict, expected) -> bool:
    recorded = dict(config)
    for retired in ("combination_adjudication", "dual_path_coverage"):
        if recorded.get(retired) is False:
            del recorded[retired]
    recorded.setdefault("dual_evidence_sweep", False)
    # JSON artifacts serialize the paired initial-team tuple as a list.
    return recorded == json.loads(json.dumps(expected.to_dict()))


def mechanism_observations(arm: str, rounds: list[dict]) -> dict[str, bool]:
    """Distinguish an exercised code path from an actual team adjustment."""
    decisions = [item.get("decision") or {} for item in rounds]
    observations = {
        "dynamic_team": any(
            decision.get("add_roles") or decision.get("remove_roles")
            for decision in decisions
        ),
        "marginal_stop": any("delta_hat" in decision for decision in decisions),
        "memory": any(item.get("history_ids") for item in rounds),
        "calibration": any(
            (item.get("workspace") or {}).get("calibration")
            or (item.get("answer") or {}).get("calibration")
            or (
                (item.get("workspace") or {}).get("memory_calibration")
                and (item.get("workspace") or {})["memory_calibration"].get("method")
                not in {"disabled", "assessment_fallback"}
            )
            for item in rounds
        ),
    }
    if arm == "full":
        # Full must demonstrate all four mechanisms, including a real membership
        # change; merely emitting an empty adjustment decision is insufficient.
        return observations
    if arm == "vanilla_dynamic_team":
        # A single-mechanism baseline is still protocol-valid when its policy
        # ran but decided that no replacement was useful. team_changes records
        # whether it actually adjusted, without selectively dropping that row.
        return {"dynamic_team": any(
            "add_roles" in decision or "remove_roles" in decision or "next_team" in decision
            for decision in decisions
        )}
    addition = {
        "vanilla_marginal_stop": "marginal_stop",
        "vanilla_memory": "memory",
        "vanilla_calibration": "calibration",
    }.get(arm)
    return {addition: observations[addition]} if addition else {}


def answer_migrated(rounds: list[dict]) -> bool:
    answers = [item.get("answer") or {} for item in rounds]
    signatures = [
        (
            answer.get("component"),
            answer.get("system_level"),
            answer.get("fault_type"),
        )
        for answer in answers
    ]
    return len(signatures) > 1 and signatures[0] != signatures[-1]


def round_error_count(rounds: list[dict]) -> int:
    return sum(
        len(errors) if isinstance(errors := item.get("errors"), list) else int(bool(errors))
        for item in rounds
    )


def calibration_winner_changes(rounds: list[dict]) -> list[dict]:
    """Report observable before/after winners for Vanilla+calibration."""
    changes = []
    for item in rounds:
        aggregation = (item.get("workspace") or {}).get("vote_aggregation") or {}
        before = aggregation.get("vote_winner_combination_id")
        after = aggregation.get("winner_combination_id")
        if before is not None and after is not None:
            changes.append({
                "round": item.get("round"), "before": before, "after": after,
                "changed": before != after,
            })
    return changes


def main() -> None:
    status = load(STATUS)
    rows = []
    problems = []
    for case in CASES:
        for arm in ARMS:
            key = f"{case}:{arm}"
            record = status.get("runs", {}).get(key)
            if not record:
                problems.append({"run": key, "error": "missing"})
                continue
            if record.get("status") != "completed":
                problems.append({"run": key, "error": record.get("error") or record.get("status")})
                continue
            result_path = Path(record["result_path"])
            result = load(result_path)
            trace = load(result_path.parent / "trace.json")
            evaluation = evaluate(result["prediction"], result["ground_truth"])
            config = result.get("config") or {}
            expected = expected_config(case, arm)
            rounds = trace.get("rounds") or []
            mechanisms = mechanism_observations(arm, rounds)
            decisions = [item.get("decision") or {} for item in rounds]
            team_changes = sum(
                bool(decision.get("add_roles") or decision.get("remove_roles"))
                for decision in decisions
            )
            checks = {
                "model": result.get("model") == "qwen3.7-plus",
                "temperature": EXPECTED_TEMPERATURE is None or result.get("temperature") == EXPECTED_TEMPERATURE,
                "call_temperatures": EXPECTED_TEMPERATURE is None or (
                    bool(trace.get("llm_calls"))
                    and all(call.get("temperature") == EXPECTED_TEMPERATURE for call in trace["llm_calls"])
                ),
                "method": result.get("method") == ("ours" if arm == "full" else "vanilla_mas"),
                "condition": result.get("condition") == arm,
                "no_error": result.get("error") is None,
                "recovered": ((result.get("augmentation") or {}).get("recovery") or {}).get("passed") is True,
                "exact_config": matches_config(config, expected),
                "round_budget": (
                    result.get("rounds") is not None
                    and result["rounds"] <= expected.max_rounds
                    and (expected.max_rounds > 1 or result["rounds"] == 1)
                ),
                "active_additions": trace.get("active_additions") == ADDITIONS[arm],
                # Protocol validity is separate from whether Full actually needed
                # a team replacement; never drop a valid Full row merely because
                # its already-sufficient opening team required no adjustment.
                "mechanism_observed": all(mechanisms.values()) if arm != "full" else True,
            }
            valid = all(checks.values())
            if not valid:
                problems.append({"run": key, "checks": checks})
            rows.append({
                "case": case,
                "arm": arm,
                **evaluation,
                "rounds": result.get("rounds"),
                "round_cap": expected.max_rounds,
                "tool_calls": result.get("tool_calls"),
                "llm_calls": result.get("llm_calls"),
                "failed_llm_calls": result.get("failed_llm_calls"),
                "expert_partial_failures": round_error_count(rounds),
                "TTA": result.get("TTA"),
                "llm_seconds": result.get("llm_seconds"),
                "in_tokens": result.get("in_tokens"),
                "out_tokens": result.get("out_tokens"),
                "total_tokens": (result.get("in_tokens") or 0) + (result.get("out_tokens") or 0),
                "initial_team": (trace.get("team_selection") or {}).get("roles"),
                "answers": [answer_text(item["answer"]) for item in rounds],
                "answer_migrated": answer_migrated(rounds),
                "answer_transitions": sum(
                    answer_text(rounds[index - 1]["answer"]) != answer_text(rounds[index]["answer"])
                    for index in range(1, len(rounds))
                ),
                "team_changes": team_changes,
                "config_retentions": sum(bool(decision.get("retained_config_roles")) for decision in decisions),
                "focus_redirects": sum(bool(decision.get("focus_redirected")) for decision in decisions),
                "skipped_add_roles": [role for decision in decisions for role in (decision.get("skipped_add_roles") or [])],
                "stop_action": decisions[-1].get("action") if decisions else None,
                "stop_reason": decisions[-1].get("reason") if decisions else None,
                "delta_hats": [decision.get("delta_hat") for decision in decisions if "delta_hat" in decision],
                "mechanisms": mechanisms,
                "all_core_mechanisms_observed": all(mechanisms.values()) if arm == "full" else None,
                "calibration_winner_changes": calibration_winner_changes(rounds),
                "final_answer": answer_text(result["prediction"]),
                "valid": valid,
                "checks": checks,
                "result_path": str(result_path),
            })
    for case in CASES:
        case_rows = {row["arm"]: row for row in rows if row["case"] == case}
        vanilla = case_rows.get("vanilla")
        full = case_rows.get("full")
        if not vanilla or not full:
            continue
        paired = (
            vanilla.get("initial_team") is not None
            and vanilla.get("initial_team") == full.get("initial_team")
        )
        for row in (vanilla, full):
            row["checks"]["paired_initial_team"] = paired
            row["valid"] = row["valid"] and paired
        if not paired:
            problems.append({
                "run": f"{case}:vanilla+full",
                "checks": {"paired_initial_team": False},
                "vanilla_team": vanilla.get("initial_team"),
                "full_team": full.get("initial_team"),
            })
    grouped = defaultdict(list)
    for row in rows:
        if row["valid"]:
            grouped[row["arm"]].append(row)
    aggregates = {
        arm: {
            "completed": len(grouped[arm]),
            "complete_successes": sum(row["pair_at_1"] for row in grouped[arm]),
            "component_correct": sum(row["component_correct"] for row in grouped[arm]),
            "system_level_correct": sum(row["system_level_correct"] for row in grouped[arm]),
            "fault_type_correct": sum(row["fault_type_correct"] for row in grouped[arm]),
            "component_accuracy": mean(row["component_correct"] for row in grouped[arm]) if grouped[arm] else None,
            "system_level_accuracy": mean(row["system_level_correct"] for row in grouped[arm]) if grouped[arm] else None,
            "fault_type_accuracy": mean(row["fault_type_correct"] for row in grouped[arm]) if grouped[arm] else None,
            "mean_score": mean(row["score"] for row in grouped[arm]) if grouped[arm] else None,
            "mean_rounds": mean(row["rounds"] for row in grouped[arm]) if grouped[arm] else None,
            "answer_migrations": sum(row["answer_migrated"] for row in grouped[arm]),
            "team_changes": sum(row["team_changes"] for row in grouped[arm]),
            "config_retentions": sum(row["config_retentions"] for row in grouped[arm]),
            "focus_redirects": sum(row["focus_redirects"] for row in grouped[arm]),
            "total_tool_calls": sum(row["tool_calls"] or 0 for row in grouped[arm]),
            "total_failed_llm_calls": sum(row["failed_llm_calls"] or 0 for row in grouped[arm]),
            "total_expert_partial_failures": sum(row["expert_partial_failures"] for row in grouped[arm]),
            "total_tokens": sum(row["total_tokens"] for row in grouped[arm]),
            "mean_TTA_seconds": mean(row["TTA"] for row in grouped[arm] if row["TTA"] is not None) if any(row["TTA"] is not None for row in grouped[arm]) else None,
            "mean_llm_seconds": mean(row["llm_seconds"] for row in grouped[arm] if row["llm_seconds"] is not None) if any(row["llm_seconds"] is not None for row in grouped[arm]) else None,
        }
        for arm in ARMS
    }
    payload = {
        "design": "vanilla_plus_one",
        "score_semantics": "equal-weight mean of component, system level, and fault type correctness",
        "complete": len(rows) == len(ARMS) * len(CASES) and not problems,
        "valid_completed_runs": sum(row["valid"] for row in rows),
        "expected_runs": len(ARMS) * len(CASES),
        "problems": problems,
        "aggregates": aggregates,
        "rows": rows,
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in payload.items() if key != "rows"}, ensure_ascii=False, indent=2))
    print("\n| case | arm | score | complete | rounds/cap | final answer |")
    print("|---|---|---:|---|---:|---|")
    for row in rows:
        print(
            f"| {row['case']} | {row['arm']} | {row['score']:.0f} | {row['pair_at_1']} "
            f"| {row['rounds']}/{row['round_cap']} | {row['final_answer']} |"
        )
    print(f"OUTPUT={OUTPUT}")


if __name__ == "__main__":
    main()
