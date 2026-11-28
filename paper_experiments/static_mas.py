"""Paper-inspired static MAS baselines with their original role taxonomies.

These are AIOpsLab adaptations, not executions of the original repositories:
- TrioXpert-style: Numerical/Textual Experts diagnose independently, then the
  Incident Expert reconciles their complete root-cause combinations.
- mABC-style: the seven original roles diagnose in a fixed sequential chain and
  all roles vote for one existing complete root-cause combination.
"""

from __future__ import annotations

import asyncio
import copy
import json

from .common import ExperimentConfig, Role, TrackedLLM
from .vanilla_mas import (
    _aggregate_combination_votes,
    _merge_combinations,
    _run_expert,
    _vote,
    _voting_view,
)


TRIOXPERT_ROLES = ("numerical_expert", "textual_expert", "incident_expert")
MABC_ROLES = (
    "alert_receiver",
    "process_scheduler",
    "data_detective",
    "dependency_explorer",
    "probability_oracle",
    "fault_mapper",
    "solution_engineer",
)


class _RoleBackend:
    """Expose only the native read tools assigned to an original paper role."""

    def __init__(self, backend, role: Role):
        self._backend = backend
        self.tools = (
            [tool for tool in backend.tools if tool.get("function", {}).get("name") in role.tools]
            if role.tools is not None else backend.tools
        )

    async def execute(self, name: str, parameters: dict):
        if getattr(self._backend, "scoped_observations", False) and name not in {t["function"]["name"] for t in self.tools}:
            raise ValueError(f"Tool outside role scope: {name}")
        return await self._backend.execute(name, parameters)


def _check_inputs(roles: list[Role], expected: tuple[str, ...], config: ExperimentConfig, roots: int) -> None:
    if roots not in {1, 2}:
        raise ValueError("root_cause_count currently supports only 1 or 2")
    if config.max_rounds != 1:
        raise ValueError("Static paper-style baselines use exactly one coordination pass")
    if config.max_steps < 2:
        raise ValueError("Static paper-style baselines require max_steps >= 2")
    if tuple(role.id for role in roles) != expected:
        raise ValueError(f"Roles must be the original ordered roles: {list(expected)}")


def _selection(method: str, roles: list[Role], diagnostic_roles: list[str], aggregator: str) -> dict:
    return {
        "method": method,
        "roles": [role.id for role in roles],
        "diagnostic_roles": diagnostic_roles,
        "aggregator": aggregator,
        "dynamic_team": False,
    }


def _tool_records(proposals: list[dict]) -> dict:
    return {
        source_id: record
        for proposal in proposals
        for source_id, record in proposal["tool_records"].items()
    }


def _round_record(
    proposals: list[dict], root_causes: list[dict], workspace: dict,
    selection: dict, phase: str, errors: dict,
) -> dict:
    return {
        "round": 1,
        "phase": phase,
        "team": selection["roles"],
        "previous_vote": None,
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
            "action": "stop",
            "reason": "one fixed coordination pass; no dynamic team, memory, or inter-round state",
            "forced": True,
        },
        "history_ids": [],
    }


async def _incident_aggregate(
    task: str, combinations: list[dict], llm: TrackedLLM,
) -> tuple[list[dict], dict]:
    valid_ids = {combo["id"] for combo in combinations}
    system = """你是 TrioXpert 的 Incident Expert，负责消解 Numerical Expert 与 Textual Expert 的分歧。
根据任务、完整根因组合及其证据，选择整体最可信的一个现有组合。数值证据通常更稳定，冲突时可优先考虑；
但文本中存在决定性故障语义时可以推翻数值判断。不得新增、删除、替换或跨组合拼接根因。只输出：
{"combination_id":"combo_1","reason":"如何解决分歧并选择该完整组合"}"""
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": json.dumps({
            "task": task, "combinations": _voting_view(combinations),
        }, ensure_ascii=False)},
    ]
    for attempt in range(1, 3):
        try:
            data = await llm.json(
                f"trioxpert_aggregator:incident_expert:attempt{attempt}", messages,
                max_tokens=1024, temperature=0.0,
            )
            if not isinstance(data, dict) or set(data) != {"combination_id", "reason"}:
                raise ValueError("Aggregation must contain only combination_id and reason")
            if data["combination_id"] not in valid_ids:
                raise ValueError("Aggregation references an unknown combination_id")
            if not isinstance(data["reason"], str) or not data["reason"].strip():
                raise ValueError("Aggregation reason must be nonempty")
            selected = next(combo for combo in combinations if combo["id"] == data["combination_id"])
            return copy.deepcopy(selected["root_causes"]), {
                "method": "incident_expert_complete_combination_aggregation",
                "selected_by": "incident_expert",
                **data,
                "candidate_count": len(combinations),
            }
        except Exception as exc:
            if attempt == 2:
                raise
            messages.append({"role": "user", "content": (
                f"聚合校验失败：{type(exc).__name__}: {exc}。请只返回一个有效组合的聚合JSON。"
            )})
    raise AssertionError("unreachable")


async def diagnose_trioxpert(
    task: str, namespace: str, backend, roles: list[Role], llm: TrackedLLM,
    config: ExperimentConfig, *, root_cause_count: int = 1, round_callback=None,
) -> dict:
    """One independent two-expert pass followed by Incident Expert aggregation."""
    _check_inputs(roles, TRIOXPERT_ROLES, config, root_cause_count)
    diagnostic_team = [role for role in roles if role.id != "incident_expert"]
    selection = _selection(
        "fixed_original_trioxpert_roles", roles,
        [role.id for role in diagnostic_team], "incident_expert",
    )
    results = await asyncio.gather(*(
        _run_expert(
            role, task, namespace, _RoleBackend(backend, role), llm, config,
            root_cause_count, 1, None,
            stage_prefix="trioxpert_expert", collaboration_mode="independent",
        )
        for role in diagnostic_team
    ), return_exceptions=True)
    proposals, errors = [], {}
    for role, result in zip(diagnostic_team, results):
        if isinstance(result, Exception):
            errors[f"diagnosis:{role.id}"] = f"{type(result).__name__}: {result}"
        else:
            proposals.append({**result, "round": 1})
    if not proposals:
        raise ValueError(f"Both TrioXpert diagnostic experts failed: {errors}")
    combinations = _merge_combinations(proposals)
    root_causes, aggregation = await _incident_aggregate(task, combinations, llm)
    workspace = {"combinations": combinations, "incident_aggregation": aggregation}
    round_record = _round_record(
        proposals, root_causes, workspace, selection,
        "independent_numerical_textual_diagnosis_then_incident_aggregation", errors,
    )
    if round_callback:
        round_callback(copy.deepcopy(round_record))
    return {
        "prediction": copy.deepcopy(root_causes[0]),
        "root_causes": root_causes,
        "workspace": workspace,
        "rounds": [round_record],
        "team_selection": selection,
        "inter_round_context": "none_single_pass",
        "expert_proposals": proposals,
        "votes": [],
        "aggregation": aggregation,
        "tool_records": _tool_records(proposals),
    }


def _with_previous_proposals(task: str, proposals: list[dict]) -> str:
    if not proposals:
        return task
    previous = [
        {
            "expert": proposal["role_id"],
            "root_causes": [
                {
                    "component": root["component"],
                    "system_level": root["system_level"],
                    "fault_type": root["fault_type"],
                    "confidence": root["confidence"],
                    "evidence": [
                        {"source_id": fact["source_id"], "observation": fact["observation"]}
                        for fact in root["evidence"]
                    ],
                }
                for root in proposal["root_causes"]
            ],
        }
        for proposal in proposals
    ]
    return task + (
        "\n\n以下是固定流程中前序角色的判断与证据摘要。它们不是系统事实；"
        "请利用自己的角色视角和本人工具取证确认、补充或反驳，不得直接引用他人的 source_id：\n"
        + json.dumps(previous, ensure_ascii=False)
    )


async def diagnose_mabc(
    task: str, namespace: str, backend, roles: list[Role], llm: TrackedLLM,
    config: ExperimentConfig, *, root_cause_count: int = 1, round_callback=None,
) -> dict:
    """Seven original mABC roles in a fixed sequential chain, then Agent-Chain voting."""
    _check_inputs(roles, MABC_ROLES, config, root_cause_count)
    selection = _selection(
        "fixed_original_mabc_roles", roles,
        [role.id for role in roles], "agent_chain_complete_combination_vote",
    )
    proposals, errors = [], {}
    for role in roles:
        try:
            result = await _run_expert(
                role, _with_previous_proposals(task, proposals), namespace,
                _RoleBackend(backend, role), llm, config, root_cause_count, 1, None,
                stage_prefix="mabc_expert", collaboration_mode="sequential",
            )
            proposals.append({**result, "round": 1})
        except Exception as exc:
            errors[f"diagnosis:{role.id}"] = f"{type(exc).__name__}: {exc}"
    if not proposals:
        raise ValueError(f"All mABC roles failed to propose roots: {errors}")

    combinations = _merge_combinations(proposals)
    vote_results = await asyncio.gather(*(
        _vote(role, task, combinations, llm, 1, stage_prefix="mabc_vote")
        for role in roles
    ), return_exceptions=True)
    votes = []
    for role, result in zip(roles, vote_results):
        if isinstance(result, Exception):
            errors[f"vote:{role.id}"] = f"{type(result).__name__}: {result}"
        else:
            votes.append({**result, "round": 1})
    if not votes:
        raise ValueError(f"All mABC roles failed to vote: {errors}")
    root_causes, aggregation = _aggregate_combination_votes(combinations, votes)
    aggregation["method"] = "mabc_agent_chain_one_complete_combination_vote_per_role"
    workspace = {"combinations": combinations, "vote_aggregation": aggregation}
    round_record = _round_record(
        proposals, root_causes, workspace, selection,
        "fixed_sequential_original_roles_then_agent_chain_vote", errors,
    )
    if round_callback:
        round_callback(copy.deepcopy(round_record))
    return {
        "prediction": copy.deepcopy(root_causes[0]),
        "root_causes": root_causes,
        "workspace": workspace,
        "rounds": [round_record],
        "team_selection": selection,
        "inter_round_context": "previous_original_role_proposals_within_single_pass",
        "expert_proposals": proposals,
        "votes": votes,
        "aggregation": aggregation,
        "tool_records": _tool_records(proposals),
    }
