#!/usr/bin/env python3
"""Offline replay over existing traces; zero model calls.

Three questions:
1. Pseudo-consensus (C1): if stale (reused) expert votes are dropped from each
   round, how often does the round top-1 change, and what happens to final
   pair@1 accuracy? Fresh-only scoring uses fresh agents' raw_scores as a
   deterministic proxy for re-aggregating without stale judgments.
2. Observable stop (O5): stop at the first round r>=2 with zero new unique
   evidence and unchanged top-1. Does the replayed answer match the actual
   final answer, and how many rounds would have been saved?
3. Dynamic adjustments (D3): do team adjustments actually bring new evidence?
   Split cases by whether every adjustment round was followed by new unique
   evidence, and compare final pair@1 across groups. Also reports the share of
   non-first rounds with at most one fresh expert judgment.

Ground-truth comparison mirrors runner.make_result: namespace/kind/name +
system_level + fault_type, case-insensitive; pairs with null truth component
are excluded from accuracy but counted.
"""
import argparse
import json
from collections import Counter
from pathlib import Path


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _same(left, right) -> bool:
    return str(left or "").strip().casefold() == str(right or "").strip().casefold()


def candidate_key(candidate):
    component = candidate.get("component") or {}
    return (
        component.get("namespace"), component.get("kind"), component.get("name"),
        candidate.get("system_level"), candidate.get("fault_type"),
    )


def workspace_top1(workspace):
    candidates = [c for c in (workspace or {}).get("candidates") or []
                  if c.get("confidence") is not None]
    if not candidates:
        return None
    return sorted(candidates, key=lambda c: (-c["confidence"], c["id"]))[0]


def fresh_only_top1(workspace, fresh_roles):
    """Re-rank candidates using only fresh agents' raw scores (deterministic proxy)."""
    best = None
    for candidate in (workspace or {}).get("candidates") or []:
        fresh_scores = [
            score["confidence"] for score in candidate.get("raw_scores") or []
            if score.get("agent") in fresh_roles and score.get("confidence") is not None
        ]
        if not fresh_scores:
            continue
        score = max(fresh_scores)
        if best is None or score > best[0] or (score == best[0] and candidate["id"] < best[1]["id"]):
            best = (score, candidate)
    return best[1] if best else None


def pair_at_1(candidate, truth):
    if not candidate or not isinstance(truth, dict):
        return None
    true_component = truth.get("component")
    if not isinstance(true_component, dict):
        return None
    component = candidate.get("component") or {}
    component_ok = all(
        _same(component.get(field), true_component.get(field))
        for field in ("namespace", "kind", "name")
    )
    return bool(
        component_ok
        and _same(candidate.get("system_level"), truth.get("system_level"))
        and _same(candidate.get("fault_type"), truth.get("fault_type"))
    )


def fresh_roles_of(row):
    collab = row.get("collaboration") or {}
    if collab.get("fresh_roles") is not None:
        return set(collab["fresh_roles"]), set(collab.get("reused_roles") or [])
    stats = row.get("tool_stats") or {}
    active = set(stats.get("active_role_ids") or row.get("team") or [])
    reused = set(stats.get("reused_role_ids") or [])
    return set(row.get("team") or []) - reused, reused


def analyze_case(trace_path):
    trace = load(trace_path)
    rounds = trace.get("rounds") or []
    result_path = trace_path.with_name("result.json")
    truth = load(result_path).get("ground_truth") if result_path.exists() else None
    rows = []
    previous_evidence, previous_top = set(), None
    for row in rounds:
        workspace = row.get("workspace") or {}
        evidence_ids = {item["id"] for item in workspace.get("evidence", [])}
        collab = row.get("collaboration") or {}
        new_unique = collab.get("new_unique_evidence")
        if new_unique is None:
            new_unique = sum(1 for item in evidence_ids if item not in previous_evidence)
        fresh, reused = fresh_roles_of(row)
        top = workspace_top1(workspace)
        fresh_top = fresh_only_top1(workspace, fresh) if reused else top
        rows.append({
            "round": row.get("round"),
            "team": row.get("team") or [],
            "fresh_roles": sorted(fresh), "reused_roles": sorted(reused),
            "fresh_count": len(fresh),
            "new_unique_evidence": new_unique,
            "top1": top, "fresh_top1": fresh_top,
            "same_top1": previous_top is not None and top is not None
            and candidate_key(top) == candidate_key(previous_top),
            "top1_pair": pair_at_1(top, truth),
            "fresh_top1_pair": pair_at_1(fresh_top, truth),
            "fresh_differs": (
                top is not None and fresh_top is not None
                and candidate_key(top) != candidate_key(fresh_top)
            ),
        })
        previous_evidence, previous_top = evidence_ids, top
    # O5 replay: first round with no new evidence and unchanged top-1.
    replay_stop = next(
        (row for row in rows if row["round"] and row["round"] >= 2
         and row["new_unique_evidence"] == 0 and row["same_top1"]),
        None,
    )
    # D3: was each team change followed by a round with new evidence?
    adjustments = []
    for index in range(1, len(rows)):
        if set(rows[index]["team"]) != set(rows[index - 1]["team"]):
            adjustments.append({
                "round": rows[index]["round"],
                "brought_new_evidence": rows[index]["new_unique_evidence"] > 0,
            })
    final = rows[-1] if rows else None
    return {
        "trace_path": str(trace_path.resolve()),
        "rounds": rows, "truth_component_known": isinstance((truth or {}).get("component"), dict),
        "replay_stop": (
            {
                "round": replay_stop["round"],
                "rounds_saved": (rows[-1]["round"] or 0) - replay_stop["round"],
                "same_answer_as_final": (
                    replay_stop["top1"] is not None and final["top1"] is not None
                    and candidate_key(replay_stop["top1"]) == candidate_key(final["top1"])
                ),
                "pair_at_replay_stop": replay_stop["top1_pair"],
            } if replay_stop else None
        ),
        "adjustments": adjustments,
        "final_pair": final["top1_pair"] if final else None,
        "final_fresh_pair": final["fresh_top1_pair"] if final else None,
        "final_fresh_differs": final["fresh_differs"] if final else None,
        "thin_rounds": sum(
            1 for row in rows if (row["round"] or 0) >= 2 and row["fresh_count"] <= 1
        ),
        "non_first_rounds": sum(1 for row in rows if (row["round"] or 0) >= 2),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--traces", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    cases = []
    for path in sorted(args.traces.rglob("trace.json")):
        try:
            case = analyze_case(path)
            result = path.with_name("result.json")
            if result.exists():
                row = load(result)
                case["problem_id"] = row.get("problem_id")
                case["actual_pair_at_1"] = row.get("pair_at_1")
            cases.append(case)
        except Exception as exc:
            cases.append({"trace_path": str(path.resolve()),
                          "error": f"{type(exc).__name__}: {exc}"})
    valid = [c for c in cases if "error" not in c and c["rounds"]]
    scored = [c for c in valid if c["final_pair"] is not None]

    def accuracy(cases_subset, field):
        subset = [c for c in cases_subset if c[field] is not None]
        return (round(sum(bool(c[field]) for c in subset) / len(subset), 4)) if subset else None

    replays = [c["replay_stop"] for c in valid if c["replay_stop"]]
    adjustments = [a for c in valid for a in c["adjustments"]]
    all_evidence_productive = [
        c for c in valid if c["adjustments"] and all(a["brought_new_evidence"] for a in c["adjustments"])
    ]
    some_unproductive = [
        c for c in valid if c["adjustments"] and not all(a["brought_new_evidence"] for a in c["adjustments"])
    ]
    summary = {
        "cases": len(cases), "valid_cases": len(valid), "accuracy_scored_cases": len(scored),
        "pseudo_consensus": {
            "non_first_rounds": sum(c["non_first_rounds"] for c in valid),
            "thin_rounds_at_most_one_fresh": sum(c["thin_rounds"] for c in valid),
            "final_top1_changes_without_stale_votes": sum(
                1 for c in valid if c["final_fresh_differs"]
            ),
            "actual_final_accuracy": accuracy(scored, "final_pair"),
            "fresh_only_final_accuracy": accuracy(scored, "final_fresh_pair"),
        },
        "observable_stop_replay": {
            "cases_with_replayable_stop": len(replays),
            "stop_preserves_final_answer": sum(1 for r in replays if r["same_answer_as_final"]),
            "mean_rounds_saved": (
                round(sum(r["rounds_saved"] for r in replays) / len(replays), 3) if replays else None
            ),
            "accuracy_at_replay_stop": round(
                sum(1 for r in replays if r["pair_at_replay_stop"]) /
                max(1, sum(1 for r in replays if r["pair_at_replay_stop"] is not None)), 4,
            ) if replays else None,
        },
        "adjustments": {
            "total": len(adjustments),
            "brought_new_evidence": sum(1 for a in adjustments if a["brought_new_evidence"]),
            "cases_all_adjustments_productive": len(all_evidence_productive),
            "accuracy_all_productive": accuracy(all_evidence_productive, "final_pair"),
            "cases_some_unproductive": len(some_unproductive),
            "accuracy_some_unproductive": accuracy(some_unproductive, "final_pair"),
            "cases_no_adjustments": sum(1 for c in valid if not c["adjustments"]),
            "accuracy_no_adjustments": accuracy(
                [c for c in valid if not c["adjustments"]], "final_pair"
            ),
        },
        "stop_round_signals": dict(Counter(
            f"r{c['replay_stop']['round']}" for c in valid if c["replay_stop"]
        )),
    }
    payload = {"summary": summary, "cases": cases}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
