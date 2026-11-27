import asyncio
import json

import pytest

from paper_experiments.common import ExperimentConfig, load_roles
from paper_experiments.static_mas import MABC_ROLES, TRIOXPERT_ROLES, diagnose_mabc, diagnose_trioxpert


NAMESPACE = "ns"


def root(name="a-service"):
    return {
        "component": {"namespace": NAMESPACE, "kind": "Deployment", "name": name},
        "system_level": "Operating System",
        "fault_type": "Network/Storage Issue",
        "confidence": 0.8,
        "evidence": [],
    }


class Backend:
    tools = [
        {"type": "function", "function": {"name": name}}
        for name in ("get_metrics", "read_metrics", "get_logs", "get_traces", "read_traces", "exec_shell")
    ]

    async def execute(self, name, parameters):
        return "ok"


class Message:
    def __init__(self, content):
        self.content = content
        self.tool_calls = None

    def model_dump(self, exclude_none=True):
        return {"role": "assistant", "content": self.content}


class StaticLLM:
    def __init__(self):
        self.stages = []
        self.diagnosis_messages = {}
        self.diagnosis_tools = {}

    async def complete(self, stage, messages, **kwargs):
        self.stages.append(stage)
        role = stage.split(":")[1]
        self.diagnosis_messages[role] = messages[1]["content"]
        self.diagnosis_tools[role] = kwargs.get("tools")
        roots = [root("a-service"), root("b-service")] if role in {"textual_expert", "solution_engineer"} else [root()]
        return Message(json.dumps({"root_causes": roots}))

    async def json(self, stage, messages, **kwargs):
        self.stages.append(stage)
        payload = json.loads(messages[1]["content"])
        combo = next(item for item in payload["combinations"] if len(item["root_causes"]) == 2)
        return {"combination_id": combo["combination_id"], "reason": "complete evidence"}


def config():
    return ExperimentConfig(max_rounds=1, max_steps=2)


def test_catalogs_preserve_original_roles_and_empty_tool_sets():
    trioxpert = load_roles("trioxpert")
    mabc = load_roles("mabc")
    assert tuple(role.id for role in trioxpert) == TRIOXPERT_ROLES
    assert tuple(role.id for role in mabc) == MABC_ROLES
    assert trioxpert[-1].tools == ()
    assert mabc[0].tools == ()


def test_trioxpert_uses_two_independent_original_experts_and_incident_aggregation():
    llm = StaticLLM()
    outcome = asyncio.run(diagnose_trioxpert(
        "task", NAMESPACE, Backend(), load_roles("trioxpert"), llm, config(), root_cause_count=2,
    ))

    assert outcome["team_selection"]["roles"] == list(TRIOXPERT_ROLES)
    assert outcome["team_selection"]["diagnostic_roles"] == ["numerical_expert", "textual_expert"]
    assert [item["role_id"] for item in outcome["expert_proposals"]] == [
        "numerical_expert", "textual_expert",
    ]
    assert [item["component"]["name"] for item in outcome["root_causes"]] == ["a-service", "b-service"]
    assert outcome["workspace"]["incident_aggregation"]["selected_by"] == "incident_expert"
    assert outcome["votes"] == []
    assert len(outcome["rounds"]) == 1
    assert "前序角色" not in llm.diagnosis_messages["numerical_expert"]
    assert "前序角色" not in llm.diagnosis_messages["textual_expert"]
    numerical_tools = {item["function"]["name"] for item in llm.diagnosis_tools["numerical_expert"]}
    textual_tools = {item["function"]["name"] for item in llm.diagnosis_tools["textual_expert"]}
    assert numerical_tools == {"get_metrics", "read_metrics", "get_traces", "read_traces"}
    assert textual_tools == {"get_logs", "get_traces", "read_traces"}
    assert not any(stage.startswith("trioxpert_expert:incident_expert:") for stage in llm.stages)


def test_mabc_uses_all_original_roles_sequentially_then_complete_combination_votes():
    llm = StaticLLM()
    outcome = asyncio.run(diagnose_mabc(
        "task", NAMESPACE, Backend(), load_roles("mabc"), llm, config(), root_cause_count=2,
    ))

    assert outcome["team_selection"]["roles"] == list(MABC_ROLES)
    assert [item["role_id"] for item in outcome["expert_proposals"]] == list(MABC_ROLES)
    assert len(outcome["votes"]) == 7
    assert [item["component"]["name"] for item in outcome["root_causes"]] == ["a-service", "b-service"]
    assert outcome["workspace"]["vote_aggregation"]["winner_vote_count"] == 7
    assert "前序角色" not in llm.diagnosis_messages["alert_receiver"]
    for role in MABC_ROLES[1:]:
        assert "前序角色" in llm.diagnosis_messages[role]
        assert "不得直接引用他人的 source_id" in llm.diagnosis_messages[role]
    diagnosis_stages = [stage for stage in llm.stages if stage.startswith("mabc_expert:")]
    assert [stage.split(":")[1] for stage in diagnosis_stages] == list(MABC_ROLES)
    assert llm.diagnosis_tools["alert_receiver"] == []
    assert llm.diagnosis_tools["process_scheduler"] == []


def test_original_roles_and_single_pass_are_enforced():
    with pytest.raises(ValueError, match="original ordered roles"):
        asyncio.run(diagnose_trioxpert(
            "task", NAMESPACE, Backend(), load_roles("channels"), StaticLLM(), config(),
        ))
    with pytest.raises(ValueError, match="exactly one"):
        asyncio.run(diagnose_mabc(
            "task", NAMESPACE, Backend(), load_roles("mabc"), StaticLLM(),
            ExperimentConfig(max_rounds=2, max_steps=2),
        ))
