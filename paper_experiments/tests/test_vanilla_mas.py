import asyncio
import json

import pytest

from paper_experiments.common import ExperimentConfig, Role
from paper_experiments.vanilla_mas import diagnose_vanilla


NAMESPACE = "ns"


def root(name="user-service"):
    return {
        "component": {"namespace": NAMESPACE, "kind": "Deployment", "name": name},
        "system_level": "Operating System",
        "fault_type": "Network/Storage Issue",
        "confidence": 0.8,
        "evidence": [],
    }


class Backend:
    tools = []


class Message:
    def __init__(self, content):
        self.content = content
        self.tool_calls = None

    def model_dump(self, exclude_none=True):
        return {"role": "assistant", "content": self.content}


class IndependentLLM:
    """Return one proposal per expert, then vote for an existing whole combination."""

    def __init__(self, dual_roles=()):
        self.dual_roles = set(dual_roles)
        self.stages = []
        self.diagnosis_inputs = {}

    async def complete(self, stage, messages, **kwargs):
        self.stages.append(stage)
        assert stage.startswith("vanilla_expert:")
        self.diagnosis_inputs[stage] = messages[1]["content"]
        role = stage.split(":")[1]
        roots = [root("a-service"), root("b-service")] if role in self.dual_roles else [root("a-service")]
        return Message(json.dumps({"root_causes": roots}))

    async def json(self, stage, messages, **kwargs):
        self.stages.append(stage)
        assert stage.startswith("vanilla_vote:")
        role = stage.split(":")[1]
        payload = json.loads(messages[1]["content"])
        want_dual = role in self.dual_roles
        combo = next(
            item for item in payload["combinations"]
            if (len(item["root_causes"]) == 2) == want_dual
        )
        return {"combination_id": combo["combination_id"], "reason": "evidence matches"}


def roles(count=6):
    return [Role(f"role{index}", f"expert {index}") for index in range(count)]


def config(team_size):
    return ExperimentConfig(max_rounds=1, max_steps=2, max_team_size=team_size)


def test_random_team_size_is_configurable_and_seed_reproducible():
    for size in (3, 4, 5):
        llm = IndependentLLM()
        first = asyncio.run(diagnose_vanilla(
            "task", NAMESPACE, Backend(), roles(), llm, config(size), seed=17,
        ))
        second = asyncio.run(diagnose_vanilla(
            "task", NAMESPACE, Backend(), roles(), IndependentLLM(), config(size), seed=17,
        ))
        assert len(first["team_selection"]["roles"]) == size
        assert len(set(first["team_selection"]["roles"])) == size
        assert first["team_selection"] == second["team_selection"]
        assert first["team_selection"]["method"] == "random_without_replacement"
        assert len(first["expert_proposals"]) == size
        assert len(first["votes"]) == size
        assert [item["component"]["name"] for item in first["root_causes"]] == ["a-service"]
        assert all(stage.startswith(("vanilla_expert:", "vanilla_vote:")) for stage in llm.stages)


def test_complete_dual_root_combination_wins_without_cross_combination_mixing():
    llm = IndependentLLM(dual_roles={"role0", "role1", "role2"})
    outcome = asyncio.run(diagnose_vanilla(
        "task", NAMESPACE, Backend(), roles(5), llm, config(5),
        root_cause_count=2, seed=5,
    ))

    assert [item["component"]["name"] for item in outcome["root_causes"]] == [
        "a-service", "b-service",
    ]
    aggregation = outcome["workspace"]["vote_aggregation"]
    assert aggregation["method"] == "one_complete_combination_vote_per_expert"
    assert aggregation["valid_votes"] == 5
    assert aggregation["winner_vote_count"] == 3
    votes_by_size = {
        len(combo["root_causes"]): combo["vote_count"]
        for combo in outcome["workspace"]["combinations"]
    }
    assert votes_by_size == {1: 2, 2: 3}
    assert len(outcome["rounds"]) == 1
    assert outcome["rounds"][0]["root_cause_answers"] == outcome["root_causes"]
    assert all(stage.startswith(("vanilla_expert:", "vanilla_vote:")) for stage in llm.stages)


def test_team_size_cannot_exceed_expert_pool():
    with pytest.raises(ValueError, match="team size"):
        asyncio.run(diagnose_vanilla(
            "task", NAMESPACE, Backend(), roles(2), IndependentLLM(), config(3),
        ))



def test_multiple_rounds_carry_only_previous_aggregate_vote():
    llm = IndependentLLM()
    callbacks = []
    three_round_config = ExperimentConfig(max_rounds=3, max_steps=2, max_team_size=3)
    outcome = asyncio.run(diagnose_vanilla(
        "task", NAMESPACE, Backend(), roles(3), llm, three_round_config,
        seed=9, round_callback=callbacks.append,
    ))
    assert len(outcome["rounds"]) == 3
    assert len(callbacks) == 3
    assert outcome["inter_round_context"] == "previous_aggregate_vote_only"
    assert outcome["rounds"][0]["previous_vote"] is None
    assert [item["decision"]["action"] for item in outcome["rounds"]] == [
        "continue", "continue", "stop",
    ]
    assert all(item["team"] == outcome["team_selection"]["roles"] for item in outcome["rounds"])
    for round_num in (2, 3):
        previous = outcome["rounds"][round_num - 1]["previous_vote"]
        assert previous["round"] == round_num - 1
        assert "evidence" not in json.dumps(previous)
        assert "winner_root_causes" in previous
        assert "combinations" in previous
    for stage, content in llm.diagnosis_inputs.items():
        if ":round1:" in stage:
            assert "上一轮投票结果" not in content
        else:
            assert "上一轮投票结果" in content
            assert "没有传递上一轮工作区、证据或对话" in content



def test_case_validation_error_is_an_incorrect_prediction():
    from paper_experiments.runner import error_result

    result = error_result("vanilla_mas", "problem", 1, "full", ValueError("invalid evidence"))
    assert result["success"] is False
    assert result["system_level_correct"] is False
    assert result["fault_type_correct"] is False
    assert result["component_correct"] is False
    assert result["root_cause_exact_set"] is False
    assert result["component_exact_set"] is False
    assert result["predicted_root_cause_count"] == 0
    assert "invalid evidence" in result["error"]


def test_nonverbatim_evidence_is_retained_with_warning():
    from paper_experiments.vanilla_mas import _validate_root

    proposed = root()
    proposed["evidence"] = [{"source_id": "role0:r1:q1", "observation": "paraphrased evidence"}]
    records = {
        "role0:r1:q1": {
            "ok": True,
            "output": "actual tool output: replicas=0",
            "source": {"tool": "exec_shell", "parameters": {"command": "kubectl get deploy"}},
        },
    }

    validated = _validate_root(proposed, NAMESPACE, records)

    assert len(validated["evidence"]) == 1
    assert validated["evidence"][0]["quote_verified"] is False
    assert "quote_warning" in validated["evidence"][0]
    assert validated["evidence_warnings"] == [{
        "source_id": "role0:r1:q1",
        "warning": "Evidence observation is not a verbatim substring of the cited tool output",
    }]


def test_unknown_evidence_source_is_still_rejected():
    from paper_experiments.vanilla_mas import _validate_root

    proposed = root()
    proposed["evidence"] = [{"source_id": "missing", "observation": "anything"}]
    with pytest.raises(ValueError, match="successful tool result"):
        _validate_root(proposed, NAMESPACE, {})
