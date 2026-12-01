#!/usr/bin/env python3
"""Audit team adjustments and their observable contribution to final correctness.

The attribution is temporal, not causal: a static-team ablation is required to
claim that an adjustment caused an accuracy improvement.
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
from typing import Any


SUITES = ("original", "native", "chaos")
CORRECTNESS_METRICS = (
    "success", "system_level_correct", "fault_type_correct", "component_correct", "pair_at_1",
)


def _same(left: Any, right: Any) -> bool:
    return str(left or "").strip().casefold() == str(right or "").strip().casefold()


def score_answer(answer: dict[str, Any], truth: dict[str, Any]) -> dict[str, bool | None]:
    """Score a round answer with the same single-fault rules as the runner."""
    level = _same(answer.get("system_level"), truth.get("system_level"))
    fault = _same(answer.get("fault_type"), truth.get("fault_type"))
    predicted = answer.get("component")
    expected = truth.get("component") or {}
    if isinstance(predicted, dict):
        component = all(_same(predicted.get(key), expected.get(key)) for key in ("namespace", "kind", "name"))
    elif isinstance(predicted, str) and predicted:
        component = _same(predicted, expected.get("name"))
    else:
        component = None
    return {
        "success": level and fault,
        "system_level_correct": level,
        "fault_type_correct": fault,
        "component_correct": component,
        "pair_at_1": level and fault and component if component is not None else None,
    }


def _first_correct(round_scores: list[dict[str, Any]], metric: str) -> int | None:
    return next((item["round"] for item in round_scores if item[metric] is True), None)


def _roles_from_evidence(prediction: dict[str, Any]) -> list[str]:
    return sorted({
        role
        for evidence in prediction.get("evidence") or []
        for role in evidence.get("agents") or []
    })


def analyze_case(
    trace: dict[str, Any], result: dict[str, Any], *, suite: str, episode_id: str,
    vanilla_result: dict[str, Any] | None = None,
) -> dict[str, Any]:
    rounds = trace.get("rounds") or []
    teams = [item.get("team") or [] for item in rounds]
    initial = (trace.get("team_selection") or {}).get("roles") or (teams[0] if teams else [])
    truth = result.get("ground_truth") or {}
    round_scores = []
    for index, round_record in enumerate(rounds, 1):
        round_scores.append({
            "round": round_record.get("round", index),
            **score_answer(round_record.get("answer") or {}, truth),
        })

    changes = []
    seen_before = set(initial)
    reentries = []
    for index in range(1, len(rounds)):
        previous, current = rounds[index - 1], rounds[index]
        before_team, after_team = teams[index - 1], teams[index]
        if set(before_team) == set(after_team):
            continue
        added = sorted(set(after_team) - set(before_team))
        removed = sorted(set(before_team) - set(after_team))
        reentered = sorted(set(added) & seen_before)
        reentries.extend(reentered)
        transitions = {}
        for metric in CORRECTNESS_METRICS:
            before = round_scores[index - 1][metric]
            after = round_scores[index][metric]
            transitions[metric] = {
                "before": before, "after": after,
                "corrected": before is not True and after is True,
                "regressed": before is True and after is not True,
            }
        changes.append({
            "decision_round": previous.get("round", index),
            "round": current.get("round", index + 1),
            "from": before_team, "to": after_team,
            "added_roles": added, "removed_roles": removed, "reentered_roles": reentered,
            "decision": previous.get("decision") or {},
            "transitions": transitions,
        })
        seen_before.update(after_team)

    first_success = _first_correct(round_scores, "success")
    first_pair = _first_correct(round_scores, "pair_at_1")
    changed_rounds = {item["round"] for item in changes}
    for change in changes:
        change["introduced_first_success"] = change["round"] == first_success
        change["introduced_first_pair"] = change["round"] == first_pair
    contributing = [item for item in changes if item["introduced_first_success"] or item["introduced_first_pair"]]
    contributing_added_roles = sorted({role for item in contributing for role in item["added_roles"]})

    final_prediction = result.get("prediction") or (rounds[-1].get("answer") if rounds else {}) or {}
    final_answer_roles = sorted(final_prediction.get("agents") or [])
    final_evidence_roles = _roles_from_evidence(final_prediction)
    final_success = result.get("success") is True
    final_pair = result.get("pair_at_1") is True
    success_after_change = first_success is not None and first_success in changed_rounds
    pair_after_change = first_pair is not None and first_pair in changed_rounds
    if not final_pair:
        pair_attribution = "not_finally_correct"
    elif first_pair is None:
        pair_attribution = "final_prediction_only_no_correct_round"
    elif pair_after_change:
        pair_attribution = "first_correct_after_team_change"
    elif first_pair == 1:
        pair_attribution = "correct_before_any_adjustment"
    else:
        pair_attribution = "first_correct_without_team_change"

    if not rounds:
        category = "execution_error"
    elif any(set(team) - set(initial) for team in teams):
        category = "new_expert_activated"
    elif reentries:
        category = "expert_reentered"
    elif changes:
        category = "membership_changed"
    else:
        category = "fixed_membership_all_rounds"

    vanilla_pair = (vanilla_result or {}).get("pair_at_1")
    return {
        "suite": suite, "episode_id": episode_id,
        "success": result.get("success"),
        "system_level_correct": result.get("system_level_correct"),
        "fault_type_correct": result.get("fault_type_correct"),
        "component_correct": result.get("component_correct"),
        "pair_at_1": result.get("pair_at_1"),
        "error": result.get("error") or trace.get("error"),
        "selection_method": (trace.get("team_selection") or {}).get("method"),
        "configured_cap": (result.get("config") or {}).get("max_team_size"),
        "initial_team": initial, "initial_team_size": len(initial),
        "max_observed_team_size": max((len(team) for team in teams), default=0),
        "teams_by_round": teams, "round_scores": round_scores,
        "requested_adjustments": sum(
            (item.get("decision") or {}).get("action") == "adjust" for item in rounds
        ),
        "actual_team_changes": len(changes), "team_changes": changes,
        "reentries": sorted(set(reentries)), "dynamic_category": category,
        "dynamic_contribution": {
            "first_success_round": first_success, "first_pair_round": first_pair,
            "success_first_emergence_after_team_change": final_success and success_after_change,
            "pair_first_emergence_after_team_change": final_pair and pair_after_change,
            "success_corrected_by_any_team_change": final_success and any(
                item["transitions"]["success"]["corrected"] for item in changes
            ),
            "pair_corrected_by_any_team_change": final_pair and any(
                item["transitions"]["pair_at_1"]["corrected"] for item in changes
            ),
            "pair_attribution": pair_attribution,
            "contributing_adjustment_rounds": [item["round"] for item in contributing],
            "contributing_added_roles": contributing_added_roles,
            "contributing_roles_in_final_answer": sorted(
                set(contributing_added_roles) & (set(final_answer_roles) | set(final_evidence_roles))
            ),
            "final_answer_roles": final_answer_roles,
            "final_evidence_roles": final_evidence_roles,
        },
        "vanilla_pair_at_1": vanilla_pair,
        "dynamic_pair_contribution_and_vanilla_wrong": final_pair and pair_after_change and vanilla_pair is not True,
    }


def summarize_cases(cases: list[dict[str, Any]]) -> dict[str, Any]:
    valid = [item for item in cases if item["teams_by_round"]]
    changed = [item for item in valid if item["actual_team_changes"]]
    pair_correct = [item for item in valid if item["pair_at_1"] is True]
    return {
        "cases_with_trace": len(cases), "valid_diagnoses": len(valid),
        "execution_errors": sum(item["dynamic_category"] == "execution_error" for item in cases),
        "selection_methods": dict(Counter(item["selection_method"] for item in valid)),
        "initial_team_sizes": dict(Counter(item["initial_team_size"] for item in valid)),
        "cap_respected": all(
            item["configured_cap"] is None or item["max_observed_team_size"] <= item["configured_cap"]
            for item in valid
        ),
        "requested_adjustments": sum(item["requested_adjustments"] for item in valid),
        "actual_team_changes": sum(item["actual_team_changes"] for item in valid),
        "team_change_cases": len(changed),
        "new_expert_activation_cases": sum(item["dynamic_category"] == "new_expert_activated" for item in valid),
        "reentry_cases": sum(bool(item["reentries"]) for item in valid),
        "final_success": sum(item["success"] is True for item in valid),
        "final_pair_at_1": len(pair_correct),
        "success_first_emergence_after_team_change": sum(
            item["dynamic_contribution"]["success_first_emergence_after_team_change"] for item in valid
        ),
        "pair_first_emergence_after_team_change": sum(
            item["dynamic_contribution"]["pair_first_emergence_after_team_change"] for item in valid
        ),
        "success_corrected_by_any_team_change": sum(
            item["dynamic_contribution"]["success_corrected_by_any_team_change"] for item in valid
        ),
        "pair_corrected_by_any_team_change": sum(
            item["dynamic_contribution"]["pair_corrected_by_any_team_change"] for item in valid
        ),
        "dynamic_pair_contribution_and_vanilla_wrong": sum(
            item["dynamic_pair_contribution_and_vanilla_wrong"] for item in valid
        ),
        "pair_attribution_categories": dict(Counter(
            item["dynamic_contribution"]["pair_attribution"] for item in valid
        )),
        "pair_dynamic_contribution_rate_among_correct": (
            round(sum(item["dynamic_contribution"]["pair_first_emergence_after_team_change"] for item in pair_correct) / len(pair_correct), 4)
            if pair_correct else None
        ),
        "accuracy_with_team_change": {
            "cases": len(changed),
            "success": sum(item["success"] is True for item in changed),
            "pair_at_1": sum(item["pair_at_1"] is True for item in changed),
        },
        "accuracy_without_team_change": {
            "cases": len(valid) - len(changed),
            "success": sum(item["success"] is True for item in valid if not item["actual_team_changes"]),
            "pair_at_1": sum(item["pair_at_1"] is True for item in valid if not item["actual_team_changes"]),
        },
    }


def _latest(path: Path, filename: str) -> Path | None:
    candidates = sorted(path.rglob(filename), key=lambda item: item.stat().st_mtime) if path.exists() else []
    return candidates[-1] if candidates else None


def analyze_batch(root: Path) -> dict[str, Any]:
    cases = []
    for suite in SUITES:
        for episode_root in sorted((root / suite).glob("*")):
            if not episode_root.is_dir():
                continue
            trace_path = _latest(episode_root / "ours", "trace.json")
            if trace_path is None:
                continue
            result_path = trace_path.with_name("result.json")
            result = json.loads(result_path.read_text(encoding="utf-8")) if result_path.exists() else {}
            vanilla_path = _latest(episode_root / "vanilla_mas", "result.json")
            vanilla = json.loads(vanilla_path.read_text(encoding="utf-8")) if vanilla_path else None
            trace = json.loads(trace_path.read_text(encoding="utf-8"))
            cases.append(analyze_case(
                trace, result, suite=suite, episode_id=episode_root.name, vanilla_result=vanilla,
            ))
    output = {
        "summary": summarize_cases(cases),
        "by_suite": {suite: summarize_cases([item for item in cases if item["suite"] == suite]) for suite in SUITES},
        "causal_claim": "调整后首次答对是时间序列归因，不等于因果贡献；因果贡献需要静态同专家池消融。",
        "cases": cases,
    }
    (root / "dynamic_analysis.json").write_text(
        json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8",
    )
    return output


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-root", type=Path, required=True)
    args = parser.parse_args()
    output = analyze_batch(args.batch_root.resolve())
    print(json.dumps({
        "summary": output["summary"], "by_suite": output["by_suite"],
        "causal_claim": output["causal_claim"],
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
