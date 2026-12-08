"""Select fallback roots and score variable-size root sets."""

from __future__ import annotations

import copy
import itertools
from typing import Any


def _component_key(component: dict[str, Any]) -> tuple[str, str, str]:
    return tuple(str(component.get(key) or "").strip().casefold() for key in ("namespace", "kind", "name"))


def _root_key(root: dict[str, Any]) -> tuple:
    return (
        *_component_key(root["component"]),
        str(root["system_level"]).strip().casefold(),
        str(root["fault_type"]).strip().casefold(),
    )


def workspace_root_causes(workspace: dict, *, min_confidence: float = 0.8) -> list[dict]:
    """无裁决时至少保留 top-1，并加入其他达到阈值的不同组件候选。"""
    from .core import ranked

    ordered = ranked(workspace)
    if not ordered:
        raise ValueError("工作区没有可用于根因回退的候选")
    roots = [copy.deepcopy(ordered[0])]
    seen = {_component_key(ordered[0]["component"])}
    for candidate in ordered[1:]:
        if len(roots) == 2:
            break
        if (candidate.get("confidence") or 0.0) < min_confidence:
            continue
        key = _component_key(candidate["component"])
        if key not in seen:
            roots.append(copy.deepcopy(candidate))
            seen.add(key)
    return roots


def _pair_match(expected: dict, actual: dict, truth_index: int, predicted_index: int) -> dict:
    component_correct = _component_key(expected["component"]) == _component_key(actual["component"])
    system_correct = str(expected["system_level"]).casefold() == str(actual["system_level"]).casefold()
    fault_correct = str(expected["fault_type"]).casefold() == str(actual["fault_type"]).casefold()
    return {
        "fault_id": expected.get("fault_id"),
        "truth_index": truth_index,
        "prediction_index": predicted_index,
        "component_correct": component_correct,
        "system_level_correct": system_correct,
        "fault_type_correct": fault_correct,
        "exact_match": component_correct and system_correct and fault_correct,
        "prediction": actual,
    }


def _match_score(matches: list[dict]) -> tuple[int, int, int]:
    return (
        sum(item["exact_match"] for item in matches),
        sum(item["component_correct"] for item in matches),
        sum(item["system_level_correct"] and item["fault_type_correct"] for item in matches),
    )


def _f1(true_positive: int, predicted_count: int, truth_count: int) -> float:
    denominator = predicted_count + truth_count
    return 2 * true_positive / denominator if denominator else 0.0


def evaluate_root_causes(predicted: list[dict], truth: list[dict]) -> dict:
    """可变预测集合与真值集合的一对一最优匹配，并计算集合 PR/F1。"""
    if not truth:
        raise ValueError("根因真值集合不能为空")
    match_size = min(len(predicted), len(truth))
    best_matches = None
    best_score = None
    for truth_indices in itertools.combinations(range(len(truth)), match_size):
        for predicted_indices in itertools.permutations(range(len(predicted)), match_size):
            matches = [
                _pair_match(truth[truth_index], predicted[predicted_index], truth_index, predicted_index)
                for truth_index, predicted_index in zip(truth_indices, predicted_indices)
            ]
            score = _match_score(matches)
            if best_score is None or score > best_score:
                best_matches, best_score = matches, score
    matches = best_matches or []
    matched_truth = {item["truth_index"] for item in matches}
    for truth_index, expected in enumerate(truth):
        if truth_index not in matched_truth:
            matches.append({
                "fault_id": expected.get("fault_id"), "truth_index": truth_index,
                "prediction_index": None, "component_correct": False,
                "system_level_correct": False, "fault_type_correct": False,
                "exact_match": False, "prediction": None,
            })
    matches.sort(key=lambda item: item["truth_index"])

    predicted_count, truth_count = len(predicted), len(truth)
    root_tp = sum(item["exact_match"] for item in matches)
    component_tp = sum(item["component_correct"] for item in matches)
    return {
        "root_cause_precision": root_tp / predicted_count if predicted_count else 0.0,
        "root_cause_recall": root_tp / truth_count,
        "root_cause_f1": _f1(root_tp, predicted_count, truth_count),
        "root_cause_exact_set": root_tp == truth_count and predicted_count == truth_count,
        "component_set_precision": component_tp / predicted_count if predicted_count else 0.0,
        "component_set_recall": component_tp / truth_count,
        "component_set_f1": _f1(component_tp, predicted_count, truth_count),
        "component_exact_set": component_tp == truth_count and predicted_count == truth_count,
        "predicted_root_cause_count": predicted_count,
        "truth_root_cause_count": truth_count,
        "per_root_cause": matches,
    }
