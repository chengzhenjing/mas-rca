#!/usr/bin/env python3
"""Audit actual team dynamics from saved ours traces; never infer causality from accuracy."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
from typing import Any


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-root", type=Path, required=True)
    args = parser.parse_args()
    root = args.batch_root.resolve()
    traces = sorted((root / "native").glob("*/ours/**/trace.json"))
    cases = []
    for trace_path in traces:
        trace = json.loads(trace_path.read_text(encoding="utf-8"))
        result_path = trace_path.with_name("result.json")
        result = json.loads(result_path.read_text(encoding="utf-8")) if result_path.exists() else {}
        episode_id = next(part for part in trace_path.parts if part.startswith("native_"))
        rounds = trace.get("rounds", [])
        teams = [item.get("team", []) for item in rounds]
        initial = (trace.get("team_selection") or {}).get("roles", [])
        changes = []
        reentries = []
        declared_reentries = []
        additions = []
        removals = []
        routed = []
        seen_before = set(initial)
        for index, (round_record, team) in enumerate(zip(rounds, teams), 1):
            decision = round_record.get("decision") or {}
            additions.extend(decision.get("add_roles") or [])
            removals.extend(decision.get("remove_roles") or [])
            declared_reentries.extend(decision.get("reentered_roles") or [])
            if decision.get("channel_routed"):
                routed.append({
                    "round": index,
                    "gap_gated_team": decision.get("gap_gated_team") or [],
                    "declared_reentered_roles": decision.get("reentered_roles") or [],
                })
            if index > 1 and set(team) != set(teams[index - 2]):
                changes.append({"round": index, "from": teams[index - 2], "to": team})
                reactivated = (set(team) & seen_before) - set(teams[index - 2])
                reentries.extend(sorted(reactivated))
            seen_before.update(team)
        if not rounds:
            category = "execution_error"
        elif any(set(team) - set(initial) for team in teams):
            category = "new_expert_activated"
        elif reentries:
            category = "expert_reentered"
        elif changes:
            category = "membership_shrink_or_route"
        else:
            category = "fixed_membership_all_rounds"
        cases.append({
            "episode_id": episode_id,
            "success": result.get("success"),
            "pair_at_1": result.get("pair_at_1"),
            "error": result.get("error") or trace.get("error"),
            "selection_method": (trace.get("team_selection") or {}).get("method"),
            "configured_cap": 3,
            "initial_team": initial,
            "initial_team_size": len(initial),
            "max_observed_team_size": max((len(team) for team in teams), default=0),
            "teams_by_round": teams,
            "team_changes": changes,
            "requested_or_actual_additions": additions,
            "removals": removals,
            "reentries": sorted(set(reentries)),
            "channel_routed_rounds": routed,
            "dynamic_category": category,
        })
    valid = [item for item in cases if item["teams_by_round"]]
    summary = {
        "cases_with_trace": len(cases),
        "valid_diagnoses": len(valid),
        "execution_errors": sum(item["dynamic_category"] == "execution_error" for item in cases),
        "selection_methods": dict(Counter(item["selection_method"] for item in valid)),
        "initial_team_sizes": dict(Counter(item["initial_team_size"] for item in valid)),
        "cap_respected": all(item["max_observed_team_size"] <= 3 for item in valid),
        "new_expert_activation_cases": sum(item["dynamic_category"] == "new_expert_activated" for item in valid),
        "reentry_cases": sum(bool(item["reentries"]) for item in valid),
        "team_change_cases": sum(bool(item["team_changes"]) for item in valid),
        "channel_routed_cases": sum(bool(item["channel_routed_rounds"]) for item in valid),
        "dynamic_categories": dict(Counter(item["dynamic_category"] for item in valid)),
        "accuracy_by_dynamic_category": {},
        "causal_claim": "轨迹只能证明团队是否变化；动态机制对准确率的因果贡献需要静态同信道消融。",
    }
    for category in sorted({item["dynamic_category"] for item in valid}):
        group = [item for item in valid if item["dynamic_category"] == category]
        summary["accuracy_by_dynamic_category"][category] = {
            "cases": len(group),
            "success": sum(item["success"] is True for item in group),
            "pair_at_1": sum(item["pair_at_1"] is True for item in group),
        }
    output = {"summary": summary, "cases": cases}
    output_path = root / "native_dynamic_analysis.json"
    output_path.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    for item in cases:
        print(
            item["episode_id"], item["dynamic_category"],
            f"teams={item['teams_by_round']}",
            f"routed={len(item['channel_routed_rounds'])}",
            f"success={item['success']}", f"pair={item['pair_at_1']}",
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
