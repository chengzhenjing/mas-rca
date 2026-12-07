"""根因数量未知的双故障真值场景：可变根因集合裁决、回退与评分。"""

from __future__ import annotations

import copy
import itertools
import json
from typing import Any

from .common import TrackedLLM


def _component_key(component: dict[str, Any]) -> tuple[str, str, str]:
    return tuple(str(component.get(key) or "").strip().casefold() for key in ("namespace", "kind", "name"))


def _root_key(root: dict[str, Any]) -> tuple:
    return (
        *_component_key(root["component"]),
        str(root["system_level"]).strip().casefold(),
        str(root["fault_type"]).strip().casefold(),
    )


async def adjudicate_root_causes(
    workspace: dict, scorecards: list[dict], history: list[dict], llm: TrackedLLM,
    *, tau: float = 0.8, combinations: list[dict] | None = None,
) -> tuple[list[dict], dict]:
    """Select existing roots and inherit their labels without revealing root count."""
    from .core import (
        FAULT_TYPE_GUIDELINES, SYSTEM_LEVEL_GUIDELINES,
        _workspace_prompt, candidate_evidence,
    )

    candidates = workspace.get("candidates", [])
    if not candidates:
        raise ValueError("根因裁决需要至少一个工作区候选")
    combination_mode = combinations is not None
    detail_ids = {
        candidate["id"] for candidate in candidates
        if (candidate.get("confidence") or 0.0) >= tau
        or any(ref["relation"] == "REFUTES" for ref in candidate["evidence"])
    }
    payload = {
        "workspace": _workspace_prompt(workspace, detail_ids=detail_ids),
        "expert_scorecards": scorecards,
        "history": [
            {
                "id": item["id"],
                "observations": [node["value"] for node in item.get("observed_evidence", {}).values()],
                **({"unverified_prediction": item["unverified_prediction"]} if "unverified_prediction" in item
                   else {"ground_truth": item["ground_truth"]}),
            }
            for item in history
        ],
    }
    combination_instructions = ""
    output_contract = (
        '只返回JSON：{"root_causes":[{"candidate_id":"c1","evidence_ids":[],"reason":"..."}]}。'
        "root_causes数组可以包含一个或两个对象。"
    )
    if combination_mode:
        payload["expert_combinations"] = combinations
        combination_instructions = (
            "expert_combinations保留各专家提出的完整根因集合及其supporters支持来源。"
            "支持来源只用于溯源，不是票数，也不得作为多数决依据；必须逐项核对直接证据。"
            "select表示采用某个selectable=true组合的完整candidate_id集合；"
            "repair表示以某个已有组合为起点增删候选；synthesize表示跨专家、跨组合综合。"
            "select和repair必须引用已有source_combination_id，synthesize的source_combination_id必须为null。"
            "所有动作都只能输出一到两个根因，并继承所选候选的既有标签，不得修正标签。"
        )
        output_contract = (
            '只返回JSON：{"source_combination_id":"combo_1或null","combo_action":"select|repair|synthesize",'
            '"root_causes":[{"candidate_id":"c1","evidence_ids":[],"reason":"..."}]}。'
            "root_causes数组可以包含一个或两个对象；select时必须与来源组合完全一致。"
        )
    data = await llm.json("parallel_root_cause_adjudication", [
        {"role": "system", "content": (
            "你是并行独立故障的最终根因裁决器。本事故可能有一个或两个独立根因，具体数量未知。"
            "根据直接证据自行决定输出一个或两个根因；每个根因必须选择不同组件的candidate_id。"
            "不得为凑数量选择证据不足的候选，也不得因已找到一个根因而忽略其他有直接证据的独立故障。"
            "不得新增组件或事实。每个根因的证据只能引用该候选已经关联的evidence id。"
            "最终裁决只选择候选并继承其system_level和fault_type，不得在本阶段修改标签。"
            "直接根因机制优先于下游症状，历史根因不能替代当前证据，不得按多数票直接裁决。"
            "unverified_prediction 是未经确认的历史模型判断。"
            "每个reason必须解释所选候选的component及其现有system_level和fault_type为何符合直接机制。"
            "如果现有标签与直接机制不一致，应改选其他候选，不得在本阶段修正标签。"
            "禁止根据下游数据库、存储或网络连接报错填写fault_type；"
            "例如直接机制是CPU/内存资源压力时，不能因下游MongoDB连接失败而标为Network/Storage Issue。\n"
            f"{FAULT_TYPE_GUIDELINES}\n{SYSTEM_LEVEL_GUIDELINES}\n"
            f"{combination_instructions}{output_contract}"
        )},
        {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
    ], max_tokens=4096, temperature=0.0)
    expected_keys = {"root_causes"}
    if combination_mode:
        expected_keys |= {"source_combination_id", "combo_action"}
    if not isinstance(data, dict) or set(data) != expected_keys:
        raise ValueError(f"根因裁决只能包含 {sorted(expected_keys)}")
    combo_action = source_combination_id = None
    source_combination = None
    if combination_mode:
        combo_action = data["combo_action"]
        source_combination_id = data["source_combination_id"]
        if combo_action not in {"select", "repair", "synthesize"}:
            raise ValueError("combo_action必须为select、repair或synthesize")
        combinations_by_id = {item["id"]: item for item in combinations}
        if combo_action == "synthesize":
            if source_combination_id is not None:
                raise ValueError("synthesize的source_combination_id必须为null")
        else:
            if not isinstance(source_combination_id, str) or source_combination_id not in combinations_by_id:
                raise ValueError("select和repair必须引用已有source_combination_id")
            source_combination = combinations_by_id[source_combination_id]
            if combo_action == "select" and not source_combination.get("selectable", False):
                raise ValueError("select只能选择selectable=true的已有组合")
    selected = data["root_causes"]
    if not isinstance(selected, list) or not 1 <= len(selected) <= 2:
        raise ValueError("根因裁决必须输出一到两个根因，最多两个")
    by_id = {item["id"]: item for item in candidates}
    roots, seen_ids, seen_components, records = [], set(), set(), []
    required = {"candidate_id", "evidence_ids", "reason"}
    for item in selected:
        if not isinstance(item, dict) or set(item) != required:
            raise ValueError(f"每个根因必须恰好包含 {sorted(required)}")
        candidate_id = item["candidate_id"]
        if candidate_id not in by_id or candidate_id in seen_ids:
            raise ValueError("根因引用未知或重复的 candidate_id")
        if not isinstance(item["reason"], str) or not item["reason"].strip():
            raise ValueError("根因裁决理由不能为空")
        candidate = by_id[candidate_id]
        component = _component_key(candidate["component"])
        if component in seen_components:
            raise ValueError("多个根因必须指向不同组件")
        evidence_ids = item["evidence_ids"]
        root = copy.deepcopy(candidate)
        root["id"] = f"adjudicated:{candidate_id}"
        root["evidence"] = candidate_evidence(workspace, candidate, set(evidence_ids))
        root["adjudication_reason"] = item["reason"]
        roots.append(root)
        records.append({
            "candidate_id": candidate_id,
            "system_level": candidate["system_level"], "fault_type": candidate["fault_type"],
            "evidence_ids": evidence_ids, "reason": item["reason"],
        })
        seen_ids.add(candidate_id)
        seen_components.add(component)
    if combo_action == "select" and set(seen_ids) != set(source_combination["candidate_ids"]):
        raise ValueError("select的root_causes必须与来源组合的candidate_id集合一致")
    record = {
        "method": "evidence_aware_parallel_root_selection",
        "label_contract": "inherited_candidate_labels_v1",
        "root_count_known_to_agent": False,
        "root_causes": records,
    }
    if combination_mode:
        record.update({
            "combo_action": combo_action,
            "source_combination_id": source_combination_id,
            "expert_combination_count": len(combinations),
        })
    return roots, record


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
