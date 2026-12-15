"""Standalone vanilla MAS: random experts, independent root sets, combination vote.

This module deliberately does not import the dynamic-expert implementation in core.py.
Each expert proposes one complete root-cause combination. After deduplication, every
selected expert casts one vote for an existing combination; roots are never mixed
across combinations during aggregation.
"""

from __future__ import annotations

import asyncio
import copy
import json
import re
from collections import Counter
from datetime import datetime, timezone

from .common import (
    FAULT_TYPES, SYSTEM_LEVELS, ExperimentConfig, Role, TrackedLLM, UnsubmittedAgentOutput,
    paired_initial_team, parse_json, probability,
)
from .core import FAULT_TYPE_GUIDELINES, SYSTEM_LEVEL_GUIDELINES
from .memory_evidence import history_observations


def _text(value) -> str:
    return " ".join(str(value or "").split())


def _trim(output: str, limit: int) -> str:
    if len(output) <= limit:
        return output
    marker = "\n...[OUTPUT TRIMMED]...\n"
    side = (limit - len(marker)) // 2
    return output[:side] + marker + output[-side:]


def _component_key(component: dict) -> tuple[str, str, str]:
    return tuple(_text(component.get(key)).casefold() for key in ("namespace", "kind", "name"))


def _root_key(root: dict) -> tuple:
    return (
        *_component_key(root["component"]),
        _text(root["system_level"]).casefold(),
        _text(root["fault_type"]).casefold(),
    )


def _combination_key(roots: list[dict]) -> tuple:
    return tuple(sorted(_root_key(root) for root in roots))


def _validate_root(original: dict, namespace: str, records: dict[str, dict]) -> dict:
    required = {"component", "system_level", "fault_type", "confidence", "evidence"}
    if not isinstance(original, dict) or set(original) != required:
        raise ValueError(f"Each root cause must contain exactly {sorted(required)}")
    root = copy.deepcopy(original)
    component = root["component"]
    if not isinstance(component, dict) or set(component) != {"namespace", "kind", "name"}:
        raise ValueError("component requires namespace, kind and name")
    if component["namespace"] not in {namespace, None}:
        raise ValueError("Root cause is outside the incident namespace")
    if not isinstance(component["kind"], str) or not re.fullmatch(r"[A-Z][A-Za-z0-9]*", component["kind"]):
        raise ValueError("component.kind must be a Kubernetes API Kind")
    if not isinstance(component["name"], str) or not component["name"].strip():
        raise ValueError("component.name must be nonempty")
    if root["system_level"] not in SYSTEM_LEVELS or root["fault_type"] not in FAULT_TYPES:
        raise ValueError("Unknown AIOpsLab diagnosis label")
    root["confidence"] = probability(root["confidence"])
    if not isinstance(root["evidence"], list):
        raise ValueError("evidence must be an array")
    checked, warnings = [], []
    for fact in root["evidence"]:
        if not isinstance(fact, dict) or set(fact) != {"source_id", "observation"}:
            raise ValueError("Each evidence item requires source_id and observation")
        record = records.get(fact["source_id"])
        if record is None or not record["ok"]:
            raise ValueError("Evidence must cite a successful tool result from this expert")
        if not _text(fact["observation"]):
            raise ValueError("Evidence observation must be nonempty")
        checked_fact = {
            **fact,
            "source": copy.deepcopy(record["source"]),
            "quote_verified": _text(fact["observation"]) in _text(record["output"]),
        }
        if not checked_fact["quote_verified"]:
            warning = "Evidence observation is not a verbatim substring of the cited tool output"
            checked_fact["quote_warning"] = warning
            warnings.append({"source_id": fact["source_id"], "warning": warning})
        checked.append(checked_fact)
    root["evidence"] = checked
    root["evidence_warnings"] = warnings
    return root


def _parse_proposal(data: dict, namespace: str, records: dict[str, dict], max_roots: int) -> list[dict]:
    if not isinstance(data, dict) or set(data) != {"root_causes"}:
        raise ValueError("Expert output must contain only root_causes")
    raw_roots = data["root_causes"]
    if not isinstance(raw_roots, list) or not 1 <= len(raw_roots) <= max_roots:
        raise ValueError(f"root_causes must contain 1 to {max_roots} items")
    roots = [_validate_root(item, namespace, records) for item in raw_roots]
    components = [_component_key(root["component"]) for root in roots]
    if len(set(components)) != len(components):
        raise ValueError("Roots in one combination must point to different components")
    if len({_root_key(root) for root in roots}) != len(roots):
        raise ValueError("Duplicate root cause in one combination")
    return roots


def _history_view(history: list[dict], *, evidence_only: bool = False) -> list[dict]:
    if evidence_only:
        return [
            {"id": f"prior-{index}", "observations": [text[:240] for text in history_observations(item, limit=2)]}
            for index, item in enumerate(history[:2], 1)
        ]
    return [
        {
            "id": item["id"],
            "observations": history_observations(item),
            **({"unverified_prediction": item["unverified_prediction"]} if "unverified_prediction" in item
               else {"ground_truth": item["ground_truth"]}),
        }
        for item in history
    ]


def _abstained_diagnosis(
    selection: dict, team: list[Role], reason: str, errors: dict, failed: list,
    *, rounds=(), proposals=(), votes=(), history=(),
) -> dict:
    records = {key: record for proposal in proposals for key, record in proposal["tool_records"].items()}
    for attempt in failed:
        if isinstance(attempt, UnsubmittedAgentOutput):
            records.update(attempt.tool_records)
    round_num = len(rounds) + 1
    attempted_records = {key: record for key, record in records.items() if f":r{round_num}:" in key}
    return {
        "prediction": {}, "root_causes": [], "workspace": {}, "diagnosis_abstention": reason,
        "team_selection": selection, "inter_round_context": None, "expert_proposals": list(proposals),
        "votes": list(votes), "aggregation": None, "tool_records": records,
        "rounds": [*rounds, {
            "round": round_num, "phase": "unsubmitted_diagnosis", "team": [role.id for role in team],
            "answer": {}, "root_cause_answers": [], "errors": errors, "tool_calls": len(attempted_records),
            "history_ids": [item["id"] for item in history], "workspace": {},
            "decision": {"action": "stop", "reason": reason, "forced": True},
        }],
    }


async def _run_expert(
    role: Role, task: str, namespace: str, backend, llm: TrackedLLM,
    config: ExperimentConfig, max_roots: int, round_num: int,
    previous_vote: dict | None, *, stage_prefix: str = "vanilla_expert",
    collaboration_mode: str = "independent", history: list[dict] | None = None,
    native_guarded: bool = False,
) -> dict:
    if collaboration_mode not in {"independent", "sequential"}:
        raise ValueError(f"Unknown expert collaboration mode: {collaboration_mode}")
    count_rule = (
        "本事故可能有一个或两个相互独立的根因，具体数量未知。根据证据输出一个或两个根因；"
        "不要为了凑数量增加证据不足的根因，也不要把独立故障合并。"
        if max_roots == 2 else "本事故按单根因任务处理，输出一个根因。"
    )
    collaboration_rule = (
        "独立取证，不与其他专家讨论"
        if collaboration_mode == "independent"
        else "按固定顺序协作；可以参考任务中前序专家的判断，但必须本人重新取证，不得把前序判断当作系统事实"
    )
    system = f"""你是故障诊断专家 {role.id}。职责：{role.description}。
在命名空间 {namespace} 中{collaboration_rule}。只能使用注册的原生只读工具，不得调用 submit 或修改系统。
{count_rule}
每个根因必须包含 component(namespace/kind/name)、system_level、fault_type、0到1的confidence和evidence。
system_level只能是 {json.dumps(SYSTEM_LEVELS)}；fault_type只能是 {json.dumps(FAULT_TYPES)}。
{FAULT_TYPE_GUIDELINES}
{SYSTEM_LEVEL_GUIDELINES}
evidence只能引用本人本轮成功工具返回的source_id；observation应尽量摘录连续原文，未逐字匹配只记录警告，不影响提交；没有证据时evidence为空数组。
最多进行 {config.max_steps} 次模型交互，包含最终JSON提交和格式修正。最终只输出：
{{"root_causes":[{{"component":{{"namespace":"{namespace}","kind":"Deployment","name":"实际资源名"}},
"system_level":"...","fault_type":"...","confidence":0.0,
"evidence":[{{"source_id":"{role.id}:r{round_num}:q1","observation":"工具原文"}}]}}]}}
"""
    offered_tools = backend.tools
    scoped = getattr(backend, "scoped_observations", False) and role.tools is not None
    if scoped:
        offered_tools = [t for t in offered_tools if t["function"]["name"] in role.tools]
    user_task = task
    if history:
        prediction_note = (
            "unverified_prediction 是未经确认的历史模型判断。"
            if not native_guarded and any("unverified_prediction" in item for item in history) else ""
        )
        user_task += (
            "\n\n以下是以往事故的检索记忆，只能作为调查先验。历史根因不是本轮事实，"
            "不得作为本轮证据或直接复制为答案；仍须通过本轮工具取证独立确认。"
            + prediction_note + "\n"
            + json.dumps(_history_view(history, evidence_only=native_guarded), ensure_ascii=False)
        )
    if previous_vote is not None:
        user_task += (
            "\n\n上一轮投票结果如下。它是专家判断而非系统事实，只能作为本轮独立诊断的先验；"
            "不得把它当作当前证据，必须根据本轮取证确认、修正或推翻上一轮结论。"
            "除这份投票汇总外，没有传递上一轮工作区、证据或对话：\n"
            + json.dumps(previous_vote, ensure_ascii=False)
        )
    messages = [{"role": "system", "content": system}, {"role": "user", "content": user_task}]
    records: dict[str, dict] = {}
    for step in range(config.max_steps):
        final = step == config.max_steps - 1
        message = await llm.complete(
            f"{stage_prefix}:{role.id}:round{round_num}:step{step + 1}", messages,
            tools=None if final else offered_tools,
            json_mode=True, max_tokens=8192, temperature=0.0,
        )
        if message.tool_calls:
            if final:
                raise UnsubmittedAgentOutput(f"{role.id} must submit JSON on its final step", records)
            messages.append(message.model_dump(exclude_none=True))
            for call in message.tool_calls:
                source_id = f"{role.id}:r{round_num}:q{len(records) + 1}"
                try:
                    parameters = json.loads(call.function.arguments)
                    if scoped and call.function.name not in role.tools:
                        raise ValueError(f"{role.id} cannot execute {call.function.name}")
                    raw_output = await backend.execute(call.function.name, parameters)
                    ok = not raw_output.lstrip().lower().startswith(("[error]", "error:", "failed to"))
                except Exception as exc:
                    parameters = {}
                    raw_output = f"[ERROR] {type(exc).__name__}: {exc}"
                    ok = False
                prompt_output = _trim(raw_output, config.tool_output_chars) if config.tool_optimization else raw_output
                records[source_id] = {
                    "source": {"tool": call.function.name, "parameters": parameters},
                    "output": raw_output, "prompt_output": prompt_output, "ok": ok,
                }
                messages.append({
                    "role": "tool", "tool_call_id": call.id,
                    "content": json.dumps({
                        "source_id": source_id,
                        "tool": call.function.name,
                        "parameters": parameters,
                        "output": prompt_output,
                        "ok": ok,
                    }, ensure_ascii=False),
                })
            continue
        try:
            data = parse_json(message.content or "")
            roots = _parse_proposal(data, namespace, records, max_roots)
            return {
                "role_id": role.id, "root_causes": roots,
                "tool_calls": len(records), "tool_records": records,
            }
        except (KeyError, TypeError, ValueError) as exc:
            error = f"{type(exc).__name__}: {exc}"
            if final:
                raise UnsubmittedAgentOutput(f"{role.id} exhausted its {config.max_steps}-step budget: {error}", records) from exc
            messages.extend([
                message.model_dump(exclude_none=True),
                {"role": "user", "content": (
                    f"输出校验失败：{error}。请继续只读取证，或提交符合约定的JSON；"
                    "根因数量必须为1到" + str(max_roots) + "，证据引用必须来自本轮已有工具输出。"
                )},
            ])
    raise UnsubmittedAgentOutput(f"{role.id} did not submit a diagnosis", records)


def _merge_combinations(proposals: list[dict]) -> list[dict]:
    combinations: list[dict] = []
    by_key: dict[tuple, dict] = {}
    for proposal in proposals:
        key = _combination_key(proposal["root_causes"])
        combo = by_key.get(key)
        if combo is None:
            roots = []
            for original in proposal["root_causes"]:
                root = copy.deepcopy(original)
                root["support"] = []
                roots.append(root)
            combo = {
                "id": f"combo_{len(combinations) + 1}",
                "root_causes": roots,
                "supporters": [],
            }
            by_key[key] = combo
            combinations.append(combo)
        combo["supporters"].append(proposal["role_id"])
        roots_by_key = {_root_key(root): root for root in combo["root_causes"]}
        for proposed in proposal["root_causes"]:
            root = roots_by_key[_root_key(proposed)]
            root["support"].append({
                "expert": proposal["role_id"], "confidence": proposed["confidence"],
            })
            root["confidence"] = max(item["confidence"] for item in root["support"])
            known = {(item["source_id"], _text(item["observation"])) for item in root["evidence"]}
            for fact in proposed["evidence"]:
                identity = (fact["source_id"], _text(fact["observation"]))
                if identity not in known:
                    root["evidence"].append(copy.deepcopy(fact))
                    known.add(identity)
    return combinations


def _voting_view(combinations: list[dict]) -> list[dict]:
    return [
        {
            "combination_id": combo["id"],
            "root_causes": [
                {
                    "component": root["component"],
                    "system_level": root["system_level"],
                    "fault_type": root["fault_type"],
                    "evidence": [
                        {"source_id": fact["source_id"], "observation": fact["observation"]}
                        for fact in root["evidence"]
                    ],
                }
                for root in combo["root_causes"]
            ],
        }
        for combo in combinations
    ]


def _vote_summary(round_num: int, combinations: list[dict], aggregation: dict) -> dict:
    """The only inter-round workspace: aggregate votes and root labels, without evidence."""
    def roots(combo):
        return [
            {
                "component": root["component"],
                "system_level": root["system_level"],
                "fault_type": root["fault_type"],
            }
            for root in combo["root_causes"]
        ]

    by_id = {combo["id"]: combo for combo in combinations}
    return {
        "round": round_num,
        "valid_votes": aggregation["valid_votes"],
        "winner_combination_id": aggregation["winner_combination_id"],
        "winner_root_causes": roots(by_id[aggregation["winner_combination_id"]]),
        "combinations": [
            {
                "combination_id": combo["id"],
                "vote_count": combo["vote_count"],
                "root_causes": roots(combo),
            }
            for combo in combinations
        ],
    }


async def _vote(
    role: Role, task: str, combinations: list[dict], llm: TrackedLLM, round_num: int,
    *, stage_prefix: str = "vanilla_vote",
) -> dict:
    valid_ids = {combo["id"] for combo in combinations}
    system = f"""你是故障诊断专家 {role.id}，现在对完整根因组合投票。
每个组合包含一个或两个根因。根据任务和摘要中的证据，选择整体最可信的一个组合。
必须投给现有combination_id，不得新增、删除、替换或重新拼接根因。每个专家只有一票。只输出：
{{"combination_id":"combo_1","reason":"选择该完整组合的证据理由"}}"""
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": json.dumps({
            "task": task, "combinations": _voting_view(combinations),
        }, ensure_ascii=False)},
    ]
    for attempt in range(1, 3):
        try:
            data = await llm.json(
                f"{stage_prefix}:{role.id}:round{round_num}:attempt{attempt}", messages,
                max_tokens=1024, temperature=0.0,
            )
            if not isinstance(data, dict) or set(data) != {"combination_id", "reason"}:
                raise ValueError("Vote must contain only combination_id and reason")
            if data["combination_id"] not in valid_ids:
                raise ValueError("Vote references an unknown combination_id")
            if not isinstance(data["reason"], str) or not data["reason"].strip():
                raise ValueError("Vote reason must be nonempty")
            return {"expert": role.id, **data}
        except Exception as exc:
            if attempt == 2:
                if isinstance(exc, (KeyError, TypeError, ValueError)):
                    raise UnsubmittedAgentOutput(f"{role.id} did not submit a valid vote: {exc}") from exc
                raise
            messages.append({"role": "user", "content": (
                f"投票校验失败：{type(exc).__name__}: {exc}。请只返回一个有效组合的投票JSON。"
            )})
    raise AssertionError("unreachable")


def _aggregate_combination_votes(combinations: list[dict], votes: list[dict]) -> tuple[list[dict], dict]:
    counts = Counter(vote["combination_id"] for vote in votes)
    for combo in combinations:
        combo["vote_count"] = counts[combo["id"]]
        combo["votes"] = [vote for vote in votes if vote["combination_id"] == combo["id"]]
    winner = min(combinations, key=lambda combo: (-combo["vote_count"], combo["id"]))
    aggregation = {
        "method": "one_complete_combination_vote_per_expert",
        "valid_votes": len(votes),
        "winner_combination_id": winner["id"],
        "winner_vote_count": winner["vote_count"],
        "tie_break": "combination_id",
        "combination_vote_counts": {combo["id"]: combo["vote_count"] for combo in combinations},
    }
    return copy.deepcopy(winner["root_causes"]), aggregation


async def _calibrate_combinations(
    task: str, combinations: list[dict], llm: TrackedLLM, round_num: int,
    *, history: list[dict] | None = None, native_guarded: bool = False,
) -> dict:
    """Calibrate complete combinations from current evidence and optional prior cases."""
    guidance = (
        "历史记录只提供校准先验，不能代替本轮证据；unverified_prediction 是未经确认的模型判断。"
        if history else "不得使用历史事故；"
    )
    messages = [
        {"role": "system", "content": (
            "你是置信度校准器。根据本轮任务与各完整根因组合的证据，重新估计每个组合正确的概率。"
            "不得新增或修改根因，" + guidance + "证据不足或候选难以区分时必须降低置信度。"
            "每个输入组合恰好输出一次，只返回JSON："
            '{"scores":[{"combination_id":"combo_1","confidence":0.0,"reason":"..."}]}。'
        )},
        {"role": "user", "content": json.dumps({
            "task": task, "combinations": _voting_view(combinations),
            **({"prior_cases": _history_view(history, evidence_only=native_guarded)} if history else {}),
        }, ensure_ascii=False)},
    ]
    expected_ids = {combo["id"] for combo in combinations}
    initial_error = None
    for attempt in range(2):
        try:
            data = await llm.json(
                f"vanilla_calibration:round{round_num}" + (":repair" if attempt else ""),
                messages, max_tokens=2048, temperature=0.0,
            )
            if not isinstance(data, dict) or set(data) != {"scores"}:
                raise ValueError("Calibration must contain only scores")
            scores = data["scores"]
            if not isinstance(scores, list) or len(scores) != len(combinations):
                raise ValueError("Calibration must score every combination exactly once")
            by_id = {}
            for item in scores:
                if not isinstance(item, dict) or set(item) != {"combination_id", "confidence", "reason"}:
                    raise ValueError("Malformed calibration score")
                combination_id = item["combination_id"]
                if combination_id not in expected_ids or combination_id in by_id:
                    raise ValueError("Unknown or duplicate calibrated combination")
                if not isinstance(item["reason"], str) or not item["reason"].strip():
                    raise ValueError("Calibration reason must be nonempty")
                by_id[combination_id] = {
                    "combination_id": combination_id,
                    "confidence": probability(item["confidence"]),
                    "reason": item["reason"],
                }
            for combo in combinations:
                score = by_id[combo["id"]]
                combo["calibrated_confidence"] = score["confidence"]
                combo["calibration_reason"] = score["reason"]
                for root in combo["root_causes"]:
                    root["pre_calibration_confidence"] = root["confidence"]
                    root["confidence"] = score["confidence"]
            result = {
                "method": "current_evidence_combination_calibration",
                "scores": [by_id[combo["id"]] for combo in combinations],
                "attempt": attempt + 1,
            }
            if initial_error is not None:
                result["initial_error"] = initial_error
            return result
        except Exception as exc:
            initial_error = f"{type(exc).__name__}: {exc}"
            if attempt == 1:
                raise
            messages.append({"role": "user", "content": (
                f"校准输出校验失败：{initial_error}。请修复JSON，且不得新增组合或事实。"
            )})
    raise AssertionError("unreachable")


def _aggregate_calibrated_combinations(
    combinations: list[dict], aggregation: dict, calibration: dict, *, native_guarded: bool = False,
) -> tuple[list[dict], dict]:
    """Let calibrated confidence choose the answer; votes break confidence ties."""
    aggregation = copy.deepcopy(aggregation)
    aggregation["vote_winner_combination_id"] = aggregation["winner_combination_id"]
    candidates = combinations
    if native_guarded:
        candidates = [combo for combo in combinations if combo["vote_count"] == aggregation["winner_vote_count"]]
    winner = min(
        candidates,
        key=lambda combo: (-combo["calibrated_confidence"], -combo["vote_count"], combo["id"]),
    )
    aggregation.update(
        method="vote_plurality_then_calibrated_tie_break" if native_guarded else "calibrated_confidence_then_vote_tie_break",
        winner_combination_id=winner["id"],
        winner_vote_count=winner["vote_count"],
        tie_break="vote_count_then_combination_id",
        calibration=calibration,
    )
    return copy.deepcopy(winner["root_causes"]), aggregation


async def _adjust_vanilla_team(
    task: str, combinations: list[dict], team: list[Role], roles: list[Role],
    llm: TrackedLLM, config: ExperimentConfig, round_num: int, *, protected_role: str | None = None,
    native_guarded: bool = False,
) -> tuple[list[Role], dict]:
    """Only adjust membership; stopping remains the fixed round budget."""
    data = await llm.json(f"vanilla_adjust_team:round{round_num}", [
        {"role": "system", "content": (
            "你是动态团队调整器。根据当前竞争组合和证据，增删最能补充关键证据信道的专家。"
            "存在配置类竞争解释时，应保留或引入能取得对应配置证据的角色。"
            + ("至多更换一名专家，保持团队人数，保留已取得关键证据的专家。"
               if native_guarded else "") +
            "不得创建角色，不决定是否停止。只返回JSON："
            '{"add_roles":[],"remove_roles":[],"reason":"..."}。'
        )},
        {"role": "user", "content": json.dumps({
            "task": task,
            "combinations": _voting_view(combinations),
            "current_team": [role.id for role in team],
            "available_roles": [
                {
                    "role_id": role.id, "description": role.description,
                    "tools": list(role.tools) if role.tools is not None else None,
                }
                for role in roles
            ],
            "max_team_size": config.max_team_size,
            **({"protected_role": protected_role} if native_guarded else {}),
        }, ensure_ascii=False)},
    ], max_tokens=1536, temperature=0.0)
    if not isinstance(data, dict) or set(data) != {"add_roles", "remove_roles", "reason"}:
        raise ValueError("Team adjustment must contain add_roles, remove_roles and reason")
    add, remove = data["add_roles"], data["remove_roles"]
    if (
        not isinstance(add, list) or not isinstance(remove, list)
        or len(set(add)) != len(add) or len(set(remove)) != len(remove)
        or not all(isinstance(role_id, str) for role_id in add + remove)
    ):
        raise ValueError("Team adjustment roles must be unique string arrays")
    by_id = {role.id: role for role in roles}
    if any(role_id not in by_id for role_id in add + remove):
        raise ValueError("Team adjustment selected an unknown role")
    current_ids = [role.id for role in team]
    if native_guarded:
        outgoing = next((role_id for role_id in remove if role_id in current_ids and role_id != protected_role), None)
        incoming = next((role_id for role_id in add if role_id not in current_ids), None)
        if outgoing and incoming:
            remove, add = [outgoing], [incoming]
        else:
            remove, add = [], []
    next_ids = [role_id for role_id in current_ids if role_id not in remove]
    fallback = None
    if not next_ids:
        next_ids = current_ids[:1]
        fallback = next_ids[0]
    next_ids = next_ids[:config.max_team_size]
    added, skipped = [], []
    for role_id in add:
        if role_id in next_ids:
            continue
        if len(next_ids) >= config.max_team_size:
            skipped.append(role_id)
            continue
        next_ids.append(role_id)
        added.append(role_id)
    next_team = [by_id[role_id] for role_id in next_ids]
    return next_team, {
        "action": "adjust", "forced": False,
        "reason": data["reason"], "requested_add_roles": add,
        "requested_remove_roles": remove, "add_roles": added,
        "remove_roles": [role_id for role_id in remove if role_id in current_ids],
        "skipped_add_roles": skipped, "minimum_team_fallback": fallback,
        "next_team": next_ids, "changed": next_ids != current_ids,
    }


def _mean_confidence(root_causes: list[dict]) -> float:
    return sum(root["confidence"] for root in root_causes) / len(root_causes)


async def _vanilla_marginal_stop(
    task: str, combinations: list[dict], root_causes: list[dict], aggregation: dict,
    previous_top: list[dict] | None, llm: TrackedLLM, config: ExperimentConfig, round_num: int,
    *, native_guarded: bool = False,
) -> dict:
    """Single-round delta_hat stopping; top-1 stability is not required."""
    data = await llm.json(f"vanilla_marginal_stop:round{round_num}", [
        {"role": "system", "content": (
            "你是边际收益估计器。根据当前组合、投票和证据，估计再调查一轮补齐关键不确定性的"
            "概率p_close，以及若补齐后诊断正确性的预期提升delta_p，二者均为0到1。"
            "不调整团队，不新增根因。只返回JSON："
            '{"p_close":0.0,"delta_p":0.0,"reason":"..."}。'
        )},
        {"role": "user", "content": json.dumps({
            "task": task, "combinations": _voting_view(combinations),
            "winner_combination_id": aggregation["winner_combination_id"],
            "previous_winner_root_causes": previous_top,
        }, ensure_ascii=False)},
    ], max_tokens=1024, temperature=0.0)
    if not isinstance(data, dict) or set(data) != {"p_close", "delta_p", "reason"}:
        raise ValueError("Marginal stop must contain p_close, delta_p and reason")
    p_close, delta_p = probability(data["p_close"]), probability(data["delta_p"])
    same_top = previous_top is not None and _combination_key(root_causes) == _combination_key(previous_top)
    confidence = _mean_confidence(root_causes)
    actual = (
        max(0.0, confidence - _mean_confidence(previous_top))
        if same_top and previous_top is not None else None
    )
    expected = p_close * delta_p
    delta_hat = 0.5 * actual + 0.5 * expected if actual is not None else expected
    low_gain = delta_hat < config.epsilon
    defer_low_gain = low_gain and confidence < config.tau and expected > 0
    stop = low_gain and not defer_low_gain
    reason = (
        "single low-gain round: delta_hat < epsilon" if stop
        else "low-gain stop deferred: confidence < tau and expected_gain > 0" if defer_low_gain
        else data["reason"]
    )
    if native_guarded:
        supported = any(fact.get("quote_verified") for root in root_causes for fact in root["evidence"])
        majority = aggregation["winner_vote_count"] * 2 > config.max_team_size
        if stop and not (same_top and majority and supported):
            stop, reason = False, "low gain without a stable, evidence-backed majority"
    return {
        "action": "stop" if stop else "continue", "forced": False,
        "reason": reason, "confidence": confidence,
        "low_gain_stop_deferred": defer_low_gain,
        "p_close": p_close, "delta_p": delta_p, "expected_gain": expected,
        "actual_gain": actual, "same_top1": same_top, "delta_hat": delta_hat,
        "epsilon": config.epsilon, "tau": config.tau,
    }


async def diagnose_vanilla(
    task: str, namespace: str, backend, roles: list[Role], llm: TrackedLLM,
    config: ExperimentConfig, memory=None, *, context: dict | None = None,
    services: dict | None = None, root_cause_count: int = 1, seed: int | str = 0,
    round_callback=None, calibration_history: bool = False, native_guarded: bool = False,
) -> dict:
    """Run Vanilla or exactly one additive mechanism inside the Vanilla pipeline."""
    if root_cause_count not in {1, 2}:
        raise ValueError("root_cause_count currently supports only 1 or 2")
    if config.max_rounds < 1:
        raise ValueError("vanilla_mas max_rounds must be >= 1")
    if config.max_steps < 2:
        raise ValueError("vanilla_mas max_steps must be >= 2")
    if config.stop_rule not in {"fixed", "delta"}:
        raise ValueError("vanilla_mas stop_rule must be fixed or delta")
    if config.dynamic_team and config.stop_rule == "delta":
        raise ValueError("Vanilla additive runs cannot combine dynamic team and marginal stop")
    if (config.use_memory or calibration_history) and memory is None:
        raise ValueError("A historical diagnosis requires a memory store")
    if calibration_history and (not config.calibration or config.use_memory):
        raise ValueError("Calibration history is only valid for the calibration-only condition")
    team_size = config.max_team_size
    if not 1 <= team_size <= len(roles):
        raise ValueError("vanilla_mas team size must be between 1 and the expert-pool size")
    if len({role.id for role in roles}) != len(roles):
        raise ValueError("Expert-pool role IDs must be unique")

    history = []
    if config.use_memory or calibration_history:
        history = memory.retrieve(
            context=context or {"namespace": namespace, "symptom": task},
            services=services or {}, before=datetime.now(timezone.utc).isoformat(),
        )
        if native_guarded:
            history = [item for item in history if item.get("context", {}).get("namespace") == namespace][:2]
    if config.initial_team is None:
        team = paired_initial_team(roles, seed, team_size)
    else:
        by_id = {role.id: role for role in roles}
        if len(set(config.initial_team)) != team_size or len(config.initial_team) != team_size or not set(config.initial_team) <= by_id.keys():
            raise ValueError("initial_team must contain exactly team_size distinct expert IDs")
        team = [by_id[role_id] for role_id in config.initial_team]
    selection = {
        "method": "random_without_replacement" if config.initial_team is None else "paired_fixed_roster",
        "seed": seed,
        "roles": [role.id for role in team],
        "team_size": team_size,
        "dynamic_team": config.dynamic_team,
    }
    max_roots = root_cause_count
    rounds, all_proposals, all_votes = [], [], []
    previous_vote, previous_top = None, None
    for round_num in range(1, config.max_rounds + 1):
        current_team = list(team)
        proposal_results = await asyncio.gather(*(
            _run_expert(
                role, task, namespace, backend, llm, config, max_roots, round_num, previous_vote,
                history=history if config.use_memory else None, native_guarded=native_guarded,
            )
            for role in current_team
        ), return_exceptions=True)
        proposals, errors = [], {}
        for role, result in zip(current_team, proposal_results):
            if isinstance(result, Exception):
                errors[f"diagnosis:{role.id}"] = f"{type(result).__name__}: {result}"
            else:
                proposals.append({**result, "round": round_num})
        if not proposals:
            if all(isinstance(attempt, UnsubmittedAgentOutput) for attempt in proposal_results):
                return _abstained_diagnosis(
                    selection, current_team, "no_valid_proposal", errors, proposal_results,
                    rounds=rounds, proposals=all_proposals, votes=all_votes, history=history,
                )
            raise ValueError(f"All vanilla experts failed to propose roots in round {round_num}: {errors}")

        combinations = _merge_combinations(proposals)
        vote_results = await asyncio.gather(*(
            _vote(role, task, combinations, llm, round_num) for role in current_team
        ), return_exceptions=True)
        votes = []
        for role, result in zip(current_team, vote_results):
            if isinstance(result, Exception):
                errors[f"vote:{role.id}"] = f"{type(result).__name__}: {result}"
            else:
                votes.append({**result, "round": round_num})
        if not votes:
            if all(isinstance(attempt, UnsubmittedAgentOutput) for attempt in vote_results):
                return _abstained_diagnosis(
                    selection, current_team, "no_valid_vote", errors, [*proposal_results, *vote_results],
                    rounds=rounds, proposals=[*all_proposals, *proposals], votes=all_votes, history=history,
                )
            raise ValueError(f"All vanilla experts failed to vote in round {round_num}: {errors}")
        root_causes, aggregation = _aggregate_combination_votes(combinations, votes)
        calibration = None
        if config.calibration:
            try:
                calibration = await _calibrate_combinations(
                    task, combinations, llm, round_num, history=history, native_guarded=native_guarded,
                )
            except (KeyError, TypeError, ValueError) as exc:
                if not native_guarded:
                    raise
                calibration = {"error": f"{type(exc).__name__}: {exc}", "fallback": "votes"}
            else:
                root_causes, aggregation = _aggregate_calibrated_combinations(
                    combinations, aggregation, calibration, native_guarded=native_guarded,
                )

        workspace = {"combinations": combinations, "vote_aggregation": aggregation}
        if calibration is not None:
            workspace["calibration"] = calibration
        final = round_num == config.max_rounds
        next_team = current_team
        if final:
            decision = {"action": "stop", "reason": "round budget exhausted", "forced": True}
        elif config.stop_rule == "delta":
            if native_guarded and previous_top is None:
                decision = {"action": "continue", "reason": "minimum two rounds", "forced": True}
            else:
                decision = await _vanilla_marginal_stop(
                    task, combinations, root_causes, aggregation, previous_top, llm, config, round_num,
                    native_guarded=native_guarded,
                )
        elif config.dynamic_team:
            grounded_roles = {
                fact["source_id"].partition(":")[0] for root in root_causes for fact in root["evidence"]
                if fact.get("quote_verified")
            } if native_guarded else set()
            if grounded_roles and aggregation["winner_vote_count"] == len(current_team):
                decision = {"action": "continue", "reason": "unanimous evidence-backed vote", "changed": False}
            else:
                protected = next((role.id for role in current_team if role.id in grounded_roles), None)
                next_team, decision = await _adjust_vanilla_team(
                    task, combinations, current_team, roles, llm, config, round_num,
                    native_guarded=native_guarded, protected_role=protected,
                )
        else:
            decision = {
                "action": "continue", "reason": "fixed random team and fixed round budget",
                "forced": False,
            }
        round_record = {
            "round": round_num,
            "phase": "parallel_independent_diagnosis_then_combination_vote",
            "team": [role.id for role in current_team],
            "previous_vote": copy.deepcopy(previous_vote),
            "errors": errors,
            "answer": copy.deepcopy(root_causes[0]),
            "root_cause_answers": copy.deepcopy(root_causes),
            "discarded_candidates": {},
            "discarded_evidence": {},
            "repairs": {},
            "tool_calls": sum(proposal["tool_calls"] for proposal in proposals),
            "tool_stats": {
                proposal["role_id"]: {"tool_calls": proposal["tool_calls"]}
                for proposal in proposals
            },
            "workspace": workspace,
            "decision": decision,
            "history_ids": [item["id"] for item in history],
        }
        rounds.append(round_record)
        all_proposals.extend(proposals)
        all_votes.extend(votes)
        if round_callback:
            round_callback(copy.deepcopy(round_record))
        previous_vote = _vote_summary(round_num, combinations, aggregation)
        previous_top = copy.deepcopy(root_causes)
        if decision["action"] == "stop":
            break
        team = next_team

    active = [
        name for name, enabled in (
            ("dynamic_team", config.dynamic_team),
            ("marginal_stop", config.stop_rule == "delta"),
            ("memory", config.use_memory), ("calibration", config.calibration),
        ) if enabled
    ]
    return {
        "prediction": copy.deepcopy(root_causes[0]),
        "root_causes": root_causes,
        "workspace": workspace,
        "rounds": rounds,
        "team_selection": selection,
        "active_additions": active,
        "inter_round_context": "previous_aggregate_vote_only",
        "expert_proposals": all_proposals,
        "votes": all_votes,
        "tool_records": {
            source_id: record
            for proposal in all_proposals
            for source_id, record in proposal["tool_records"].items()
        },
    }
