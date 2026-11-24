#!/usr/bin/env python3
"""O4 collaboration metrics from diagnosis traces.

Per case:
- per-round team size, new unique evidence, expert top-1 agreement
- counterfactual credit: does removing an expert's sole-authored candidates flip
  the final workspace top-1?
- stop reason / discriminative review usage

Works on v2 traces (round_record["collaboration"]) and falls back to recomputing
agreement and new-evidence counts from older traces' workspace/category_scores.
"""
import argparse
import json
import math
from collections import Counter
from pathlib import Path


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def candidate_key(component, system_level, fault_type):
    return (component.get("namespace"), component.get("kind"), component.get("name"),
            system_level, fault_type)


def workspace_top1(workspace):
    candidates = workspace.get("candidates") or []
    scored = [c for c in candidates if c.get("confidence") is not None]
    if not scored:
        return None
    top = sorted(scored, key=lambda c: (-c["confidence"], c["id"]))[0]
    return candidate_key(top["component"], top["system_level"], top["fault_type"])


def scorecard_top1s(round_row):
    """Each expert's own top-1 from full category scorecards (old traces)."""
    by_agent = {}
    for card in round_row.get("category_scores") or []:
        try:
            score = (max(card["system_level_scores"].values())
                     * max(card["fault_type_scores"].values()))
        except (KeyError, ValueError, TypeError):
            continue
        key = candidate_key(card["component"], None, None)
        if by_agent.get(card["agent"], (None, -1))[1] < score:
            by_agent[card["agent"]] = (key, score)
    return {agent: key for agent, (key, score) in by_agent.items()}


def fallback_agreement(round_row):
    tops = scorecard_top1s(round_row)
    top = workspace_top1(round_row.get("workspace") or {})
    if not tops or top is None:
        return {"agree": 0, "total": 0, "rate": None}
    # scorecard-derived keys carry no level/type; compare component identity only
    agree = sum(1 for key in tops.values() if key[:3] == top[:3])
    return {"agree": agree, "total": len(tops), "rate": agree / len(tops)}


def scorecard_label_disagreement(round_row):
    """C4: rule-based per-round label disagreement from full category scorecards."""
    by_component = {}
    for card in round_row.get("category_scores") or []:
        try:
            label = (
                max(card["system_level_scores"], key=card["system_level_scores"].get),
                max(card["fault_type_scores"], key=card["fault_type_scores"].get),
            )
        except (KeyError, ValueError, TypeError, AttributeError):
            continue
        key = candidate_key(card["component"], None, None)
        by_component.setdefault(key, {})[card["agent"]] = label
    multi = sum(1 for positions in by_component.values() if len(positions) >= 2)
    disagreed = sum(
        1 for positions in by_component.values()
        if len(positions) >= 2 and len(set(positions.values())) >= 2
    )
    return {
        "components_scored_by_multiple": multi,
        "disagreed_components": disagreed,
        "rate": (disagreed / multi) if multi else None,
    }


def counterfactual_credit(workspace):
    """Flip of final top-1 when each expert's sole-authored candidates are removed."""
    candidates = workspace.get("candidates") or []
    if not candidates:
        return {}
    original = workspace_top1(workspace)
    if original is None:
        return {}
    experts = sorted({agent for c in candidates for agent in c.get("agents", [])})
    credit = {}
    for expert in experts:
        remaining = [c for c in candidates if c.get("agents") != [expert]]
        reduced_top = workspace_top1({"candidates": remaining})
        credit[expert] = {
            "sole_authored_candidates": sum(1 for c in candidates if c.get("agents") == [expert]),
            "removal_flips_top1": reduced_top is not None and reduced_top != original,
        }
    return credit


def analyze_trace(path):
    trace = load(path)
    rounds = trace.get("rounds") or []
    per_round = []
    previous_evidence = set()
    for row in rounds:
        collab = row.get("collaboration") or {}
        workspace = row.get("workspace") or {}
        evidence_ids = {item["id"] for item in workspace.get("evidence", [])}
        new_unique = collab.get("new_unique_evidence")
        if new_unique is None:
            new_unique = sum(1 for item in evidence_ids if item not in previous_evidence)
        agreement = collab.get("expert_top1_agreement") or fallback_agreement(row)
        disagreement = collab.get("scorecard_disagreement")
        if isinstance(disagreement, dict) and "rate" in disagreement:
            disagreement = {
                "rate": disagreement.get("rate"),
                "disagreed_components": len(disagreement.get("disagreed_components") or []),
            }
        else:
            fallback = scorecard_label_disagreement(row)
            disagreement = {
                "rate": fallback["rate"],
                "disagreed_components": fallback["disagreed_components"],
            }
        per_round.append({
            "round": row.get("round"),
            "team": row.get("team") or [],
            "team_size": len(row.get("team") or []),
            "new_unique_evidence": new_unique,
            "evidence_total": len(evidence_ids),
            "expert_top1_agreement": agreement,
            "fresh_ratio": collab.get("fresh_ratio"),
            "label_disagreement": disagreement,
            "action": (row.get("decision") or {}).get("action"),
            "stop_reason": (row.get("decision") or {}).get("reason"),
            "observable_signal": (row.get("decision") or {}).get("observable_signal"),
        })
        previous_evidence = evidence_ids
    final_workspace = rounds[-1].get("workspace") if rounds else {}
    return {
        "trace_path": str(path.resolve()),
        "team_selection": trace.get("team_selection"),
        "discriminative_review": trace.get("discriminative_review"),
        "round_count": len(rounds),
        "rounds": per_round,
        "counterfactual_credit": counterfactual_credit(final_workspace or {}),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--traces", type=Path, required=True,
                        help="Results root; trace.json files are found recursively")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    paths = sorted(args.traces.rglob("trace.json"))
    cases = []
    for path in paths:
        try:
            case = analyze_trace(path)
        except Exception as exc:
            case = {"trace_path": str(path.resolve()), "error": f"{type(exc).__name__}: {exc}"}
        result = path.with_name("result.json")
        if result.exists():
            try:
                row = load(result)
                case["problem_id"] = row.get("problem_id")
                case["episode_id"] = row.get("episode_id")
                case["success"] = row.get("success")
            except Exception:
                pass
        cases.append(case)
    valid = [c for c in cases if "error" not in c]
    flip_counts = Counter()
    for case in valid:
        for expert, credit in (case.get("counterfactual_credit") or {}).items():
            flip_counts[(expert, credit["removal_flips_top1"])] += 1
    # C4: team-composition distribution and selection entropy.
    initial_teams = Counter(
        tuple(sorted(c["rounds"][0]["team"])) for c in valid if c["rounds"]
    )
    total_teams = sum(initial_teams.values())
    entropy = (
        -sum((n / total_teams) * math.log2(n / total_teams) for n in initial_teams.values())
        if total_teams else 0.0
    )
    disagreement_rates = [
        row["label_disagreement"]["rate"]
        for c in valid for row in c["rounds"]
        if row["label_disagreement"]["rate"] is not None
    ]
    summary = {
        "cases": len(cases), "valid_cases": len(valid),
        "round_count_distribution": dict(sorted(Counter(c["round_count"] for c in valid).items())),
        "discriminative_review_cases": sum(1 for c in valid if c.get("discriminative_review")),
        "mean_final_team_size": (
            sum(c["rounds"][-1]["team_size"] for c in valid if c["rounds"])
            / max(1, sum(1 for c in valid if c["rounds"]))
        ),
        "initial_team_distribution": {
            "+".join(team): count
            for team, count in sorted(initial_teams.items(), key=lambda item: -item[1])
        },
        "initial_team_entropy_bits": round(entropy, 4),
        "label_disagreement": {
            "rounds_measured": len(disagreement_rates),
            "rounds_with_disagreement": sum(1 for rate in disagreement_rates if rate > 0),
            "mean_round_rate": (
                round(sum(disagreement_rates) / len(disagreement_rates), 4)
                if disagreement_rates else None
            ),
        },
        "expert_credit_flip_counts": {
            f"{expert}|flip={flip}": count
            for (expert, flip), count in sorted(flip_counts.items())
        },
        "stop_signals": dict(Counter(
            (c["rounds"][-1].get("observable_signal") or c["rounds"][-1].get("action"))
            for c in valid if c["rounds"]
        )),
    }
    payload = {"summary": summary, "cases": cases}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
