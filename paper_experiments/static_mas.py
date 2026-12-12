"""mABC-style diagnosis with its original roles and complete-combination voting."""

from __future__ import annotations

import asyncio
import copy
import json

from .common import ExperimentConfig, Role, TrackedLLM, UnsubmittedAgentOutput
from .vanilla_mas import (
    _abstained_diagnosis,
    _aggregate_combination_votes,
    _merge_combinations,
    _run_expert,
    _vote,
)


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
    proposals, errors, failures = [], {}, []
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
            failures.append(exc)
    if not proposals:
        if all(isinstance(exc, UnsubmittedAgentOutput) for exc in failures):
            return _abstained_diagnosis(selection, roles, "no_valid_proposal", errors, failures)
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
        if all(isinstance(exc, UnsubmittedAgentOutput) for exc in vote_results):
            return _abstained_diagnosis(
                selection, roles, "no_valid_vote", errors, [*failures, *vote_results], proposals=proposals,
            )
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
