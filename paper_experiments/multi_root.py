"""双故障根因集合裁决与评分；单故障 top-1 路径不调用本模块。"""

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
    *, expected_count: int = 2,
) -> tuple[list[dict], dict]:
    """从已有工作区选择恰好 N 个不同组件，不新增组件、标签或证据。"""
    from .core import _workspace_prompt, candidate_evidence

    if expected_count != 2:
        raise ValueError("当前多根因裁决仅支持双故障")
    candidates = workspace.get("candidates", [])
    if len({_component_key(item["component"]) for item in candidates}) < expected_count:
        raise ValueError("工作区不足两个不同组件候选")
    payload = {
        "workspace": _workspace_prompt(workspace),
        "expert_scorecards": scorecards,
        "history": [
            {
                "id": item["id"],
                "observations": [node["value"] for node in item.get("observed_evidence", {}).values()],
                "ground_truth": item["ground_truth"],
            }
            for item in history
        ],
    }
    data = await llm.json("parallel_root_cause_adjudication", [
        {"role": "system", "content": (
            "你是双故障最终裁决器。本事故已知恰好包含两个并行独立故障。"
            "必须从workspace候选中选择恰好两个不同组件的candidate_id；不得合并为一个根因，也不得输出第三个。"
            "不得新增组件、标签或事实。每个根因的证据只能引用该候选已经关联的evidence id。"
            "直接根因机制优先于下游症状，历史根因不能替代当前证据，不得按多数票直接裁决。"
            '只返回JSON：{"root_causes":[{"candidate_id":"c1","evidence_ids":[],"reason":"..."},'
            '{"candidate_id":"c2","evidence_ids":[],"reason":"..."}]}。'
        )},
        {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
    ], max_tokens=4096, temperature=0.0)
    if not isinstance(data, dict) or set(data) != {"root_causes"}:
        raise ValueError("双根因裁决只能包含 root_causes")
    selected = data["root_causes"]
    if not isinstance(selected, list) or len(selected) != expected_count:
        raise ValueError("双根因裁决必须恰好输出两个根因")
    by_id = {item["id"]: item for item in candidates}
    roots, seen_ids, seen_components, records = [], set(), set(), []
    for item in selected:
        if not isinstance(item, dict) or set(item) != {"candidate_id", "evidence_ids", "reason"}:
            raise ValueError("每个根因必须恰好包含 candidate_id、evidence_ids、reason")
        candidate_id = item["candidate_id"]
        if candidate_id not in by_id or candidate_id in seen_ids:
            raise ValueError("根因引用未知或重复的 candidate_id")
        if not isinstance(item["reason"], str) or not item["reason"].strip():
            raise ValueError("根因裁决理由不能为空")
        candidate = by_id[candidate_id]
        component = _component_key(candidate["component"])
        if component in seen_components:
            raise ValueError("两个根因必须指向不同组件")
        evidence_ids = item["evidence_ids"]
        available = {ref["id"] for ref in candidate["evidence"]}
        if not isinstance(evidence_ids, list) or len(set(evidence_ids)) != len(evidence_ids) or set(evidence_ids) - available:
            raise ValueError("根因证据ID必须唯一且属于所选候选")
        root = copy.deepcopy(candidate)
        root["id"] = f"adjudicated:{candidate_id}"
        root["evidence"] = candidate_evidence(workspace, candidate, set(evidence_ids))
        root["adjudication_reason"] = item["reason"]
        roots.append(root)
        records.append({"candidate_id": candidate_id, "evidence_ids": evidence_ids, "reason": item["reason"]})
        seen_ids.add(candidate_id)
        seen_components.add(component)
    return roots, {"method": "evidence_aware_parallel_root_selection", "root_causes": records}


def workspace_root_causes(workspace: dict, *, expected_count: int = 2) -> list[dict]:
    """裁决失败时仅从已有候选回退，保持不同组件和确定数量。"""
    from .core import ranked

    roots, seen = [], set()
    for candidate in ranked(workspace):
        key = _component_key(candidate["component"])
        if key not in seen:
            roots.append(copy.deepcopy(candidate))
            seen.add(key)
        if len(roots) == expected_count:
            return roots
    raise ValueError("工作区不足两个不同组件候选")


def evaluate_root_causes(predicted: list[dict], truth: list[dict]) -> dict:
    """一对一匹配预测与真值，分别计算完整根因和组件集合指标。"""
    if len(predicted) != 2 or len(truth) != 2:
        raise ValueError("当前双故障评分要求预测和真值都恰好有两个根因")
    best = None
    for order in itertools.permutations(range(2)):
        matches = []
        for truth_index, predicted_index in enumerate(order):
            expected, actual = truth[truth_index], predicted[predicted_index]
            component_correct = _component_key(expected["component"]) == _component_key(actual["component"])
            system_correct = str(expected["system_level"]).casefold() == str(actual["system_level"]).casefold()
            fault_correct = str(expected["fault_type"]).casefold() == str(actual["fault_type"]).casefold()
            matches.append({
                "fault_id": expected.get("fault_id"),
                "truth_index": truth_index,
                "prediction_index": predicted_index,
                "component_correct": component_correct,
                "system_level_correct": system_correct,
                "fault_type_correct": fault_correct,
                "exact_match": component_correct and system_correct and fault_correct,
                "prediction": actual,
            })
        score = (
            sum(item["exact_match"] for item in matches),
            sum(item["component_correct"] for item in matches),
            sum(item["system_level_correct"] and item["fault_type_correct"] for item in matches),
        )
        if best is None or score > best[0]:
            best = (score, matches)
    matches = best[1]
    root_tp = sum(item["exact_match"] for item in matches)
    component_tp = sum(item["component_correct"] for item in matches)
    precision = root_tp / 2
    recall = root_tp / 2
    component_precision = component_tp / 2
    component_recall = component_tp / 2
    return {
        "root_cause_precision": precision,
        "root_cause_recall": recall,
        "root_cause_f1": precision,
        "root_cause_exact_set": root_tp == 2,
        "component_set_precision": component_precision,
        "component_set_recall": component_recall,
        "component_set_f1": component_precision,
        "component_exact_set": component_tp == 2,
        "per_root_cause": matches,
    }
