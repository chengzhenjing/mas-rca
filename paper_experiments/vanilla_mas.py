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
import random
import re
from collections import Counter

from .common import (
    FAULT_TYPES, SYSTEM_LEVELS, ExperimentConfig, Role, TrackedLLM,
    parse_json, probability,
)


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


async def _run_expert(
    role: Role, task: str, namespace: str, backend, llm: TrackedLLM,
    config: ExperimentConfig, max_roots: int, round_num: int,
    previous_vote: dict | None, *, stage_prefix: str = "vanilla_expert",
    collaboration_mode: str = "independent",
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
                raise ValueError(f"{role.id} must submit JSON on its final step")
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
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
            if final:
                raise ValueError(f"{role.id} exhausted its {config.max_steps}-step budget: {error}") from exc
            messages.extend([
                message.model_dump(exclude_none=True),
                {"role": "user", "content": (
                    f"输出校验失败：{error}。请继续只读取证，或提交符合约定的JSON；"
                    "根因数量必须为1到" + str(max_roots) + "，证据引用必须来自本轮已有工具输出。"
                )},
            ])
    raise ValueError(f"{role.id} did not submit a diagnosis")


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


async def diagnose_vanilla(
    task: str, namespace: str, backend, roles: list[Role], llm: TrackedLLM,
    config: ExperimentConfig, *, root_cause_count: int = 1, seed: int | str = 0,
    round_callback=None,
) -> dict:
    """Run fixed-random-team rounds; carry only the previous aggregate vote."""
    if root_cause_count not in {1, 2}:
        raise ValueError("root_cause_count currently supports only 1 or 2")
    if config.max_rounds < 1:
        raise ValueError("vanilla_mas max_rounds must be >= 1")
    if config.max_steps < 2:
        raise ValueError("vanilla_mas max_steps must be >= 2")
    team_size = config.max_team_size
    if not 1 <= team_size <= len(roles):
        raise ValueError("vanilla_mas team size must be between 1 and the expert-pool size")
    if len({role.id for role in roles}) != len(roles):
        raise ValueError("Expert-pool role IDs must be unique")

    team = random.Random(seed).sample(list(roles), team_size)
    selection = {
        "method": "random_without_replacement",
        "seed": seed,
        "roles": [role.id for role in team],
        "team_size": team_size,
    }
    max_roots = root_cause_count
    rounds, all_proposals, all_votes = [], [], []
    previous_vote = None
    for round_num in range(1, config.max_rounds + 1):
        proposal_results = await asyncio.gather(*(
            _run_expert(
                role, task, namespace, backend, llm, config, max_roots, round_num, previous_vote,
            )
            for role in team
        ), return_exceptions=True)
        proposals, errors = [], {}
        for role, result in zip(team, proposal_results):
            if isinstance(result, Exception):
                errors[f"diagnosis:{role.id}"] = f"{type(result).__name__}: {result}"
            else:
                proposals.append({**result, "round": round_num})
        if not proposals:
            raise ValueError(f"All vanilla experts failed to propose roots in round {round_num}: {errors}")

        combinations = _merge_combinations(proposals)
        vote_results = await asyncio.gather(*(
            _vote(role, task, combinations, llm, round_num) for role in team
        ), return_exceptions=True)
        votes = []
        for role, result in zip(team, vote_results):
            if isinstance(result, Exception):
                errors[f"vote:{role.id}"] = f"{type(result).__name__}: {result}"
            else:
                votes.append({**result, "round": round_num})
        if not votes:
            raise ValueError(f"All vanilla experts failed to vote in round {round_num}: {errors}")
        root_causes, aggregation = _aggregate_combination_votes(combinations, votes)

        workspace = {"combinations": combinations, "vote_aggregation": aggregation}
        final = round_num == config.max_rounds
        round_record = {
            "round": round_num,
            "phase": "parallel_independent_diagnosis_then_combination_vote",
            "team": selection["roles"],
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
            "decision": {
                "action": "stop" if final else "continue",
                "reason": "fixed random team; only the previous aggregate vote is carried forward",
                "forced": final,
            },
            "history_ids": [],
        }
        rounds.append(round_record)
        all_proposals.extend(proposals)
        all_votes.extend(votes)
        if round_callback:
            round_callback(copy.deepcopy(round_record))
        previous_vote = _vote_summary(round_num, combinations, aggregation)

    return {
        "prediction": copy.deepcopy(root_causes[0]),
        "root_causes": root_causes,
        "workspace": workspace,
        "rounds": rounds,
        "team_selection": selection,
        "inter_round_context": "previous_aggregate_vote_only",
        "expert_proposals": all_proposals,
        "votes": all_votes,
        "tool_records": {
            source_id: record
            for proposal in all_proposals
            for source_id, record in proposal["tool_records"].items()
        },
    }
