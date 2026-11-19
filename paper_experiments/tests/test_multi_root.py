import asyncio
import copy
import json
from types import SimpleNamespace

import pytest

from paper_experiments.common import ExperimentConfig, Role
from paper_experiments.core import build_workspace, diagnose
from paper_experiments.multi_root import adjudicate_root_causes, evaluate_root_causes


def candidate(name, fault_type="Operation Error", observation="replicas: 0"):
    return {
        "component": {"namespace": "ns", "kind": "Deployment", "name": name},
        "system_level": "Virtualization", "fault_type": fault_type,
        "confidence": 0.8,
        "evidence": [{"source_id": "k8s:q1", "observation": observation, "relation": "SUPPORTS"}],
        "gaps": [],
    }


def workspace_with(*candidates):
    enriched = copy.deepcopy(list(candidates))
    for item in enriched:
        for evidence in item["evidence"]:
            evidence["source"] = {"tool": "exec_shell", "parameters": {}}
            evidence["time_range"] = {"start": "2026-01-01T00:00:00+00:00", "end": "2026-01-01T00:00:01+00:00"}
    return build_workspace({"k8s": {"candidates": enriched}})


class AdjudicationLLM:
    def __init__(self, response):
        self.response = response

    async def json(self, stage, messages, **kwargs):
        assert stage == "parallel_root_cause_adjudication"
        return self.response


def test_dual_adjudication_selects_two_different_components():
    workspace = workspace_with(
        candidate("a-service", observation="replicas: 0"),
        candidate("b-service", observation="targetPort: 9999"),
    )
    response = {
        "root_causes": [
            {"candidate_id": item["id"], "evidence_ids": [item["evidence"][0]["id"]], "reason": "direct evidence"}
            for item in workspace["candidates"]
        ]
    }
    roots, record = asyncio.run(adjudicate_root_causes(workspace, [], [], AdjudicationLLM(response)))
    assert len(roots) == 2
    assert len({root["component"]["name"] for root in roots}) == 2
    assert all(len(root["evidence"]) == 1 for root in roots)
    assert record["method"] == "evidence_aware_parallel_root_selection"


def test_dual_adjudication_allows_single_root_when_count_is_unknown():
    workspace = workspace_with(candidate("a-service"), candidate("b-service"))
    selected = workspace["candidates"][0]
    response = {"root_causes": [
        {"candidate_id": selected["id"], "evidence_ids": [], "reason": "only one supported root"},
    ]}
    roots, record = asyncio.run(adjudicate_root_causes(workspace, [], [], AdjudicationLLM(response)))
    assert len(roots) == 1
    assert roots[0]["component"]["name"] == "a-service"
    assert record["root_count_known_to_agent"] is False


@pytest.mark.parametrize("selected", [
    [],
    [
        {"candidate_id": "c1", "evidence_ids": [], "reason": "first"},
        {"candidate_id": "unknown", "evidence_ids": [], "reason": "unknown"},
    ],
])
def test_dual_adjudication_rejects_empty_output_and_unknown_candidate(selected):
    workspace = workspace_with(candidate("a-service"), candidate("b-service"))
    with pytest.raises(ValueError):
        asyncio.run(adjudicate_root_causes(
            workspace, [], [], AdjudicationLLM({"root_causes": selected}),
        ))


def test_dual_adjudication_rejects_duplicate_component():
    workspace = workspace_with(
        candidate("a-service", fault_type="Misconfiguration"),
        candidate("a-service", fault_type="Operation Error"),
        candidate("b-service"),
    )
    same_component = [
        item for item in workspace["candidates"] if item["component"]["name"] == "a-service"
    ]
    response = {"root_causes": [
        {"candidate_id": item["id"], "evidence_ids": [], "reason": "same component"}
        for item in same_component
    ]}
    with pytest.raises(ValueError, match="不同组件"):
        asyncio.run(adjudicate_root_causes(workspace, [], [], AdjudicationLLM(response)))


def test_dual_adjudication_rejects_evidence_from_another_candidate():
    workspace = workspace_with(
        candidate("a-service", observation="replicas: 0"),
        candidate("b-service", observation="targetPort: 9999"),
    )
    first, second = workspace["candidates"]
    foreign_evidence = second["evidence"][0]["id"]
    response = {"root_causes": [
        {"candidate_id": first["id"], "evidence_ids": [foreign_evidence], "reason": "invalid"},
        {"candidate_id": second["id"], "evidence_ids": [], "reason": "valid"},
    ]}
    with pytest.raises(ValueError, match="属于所选候选"):
        asyncio.run(adjudicate_root_causes(workspace, [], [], AdjudicationLLM(response)))


def root(name, fault_type="Operation Error"):
    return {
        "component": {"namespace": "ns", "kind": "Deployment", "name": name},
        "system_level": "Virtualization", "fault_type": fault_type,
    }


def test_dual_scoring_uses_order_independent_one_to_one_matching():
    truth = [root("a-service"), root("b-service", "Misconfiguration")]
    metrics = evaluate_root_causes(
        [root("b-service", "Misconfiguration"), root("a-service")], truth,
    )
    assert metrics["root_cause_precision"] == 1
    assert metrics["root_cause_recall"] == 1
    assert metrics["root_cause_f1"] == 1
    assert metrics["root_cause_exact_set"] is True
    assert metrics["component_exact_set"] is True


def test_dual_scoring_gives_half_credit_for_one_exact_root():
    truth = [root("a-service"), root("b-service", "Misconfiguration")]
    metrics = evaluate_root_causes(
        [root("a-service"), root("b-service", "Code Defect")], truth,
    )
    assert metrics["root_cause_precision"] == 0.5
    assert metrics["root_cause_recall"] == 0.5
    assert metrics["root_cause_f1"] == 0.5
    assert metrics["root_cause_exact_set"] is False
    assert metrics["component_exact_set"] is True


def test_dual_scoring_scores_one_correct_root_without_count_error():
    truth = [root("a-service"), root("b-service", "Misconfiguration")]
    metrics = evaluate_root_causes([root("a-service")], truth)
    assert metrics["root_cause_precision"] == 1
    assert metrics["root_cause_recall"] == 0.5
    assert metrics["root_cause_f1"] == pytest.approx(2 / 3)
    assert metrics["root_cause_exact_set"] is False
    assert metrics["predicted_root_cause_count"] == 1
    assert metrics["truth_root_cause_count"] == 2
    assert len(metrics["per_root_cause"]) == 2


def test_dual_scoring_penalizes_extra_unsupported_root():
    truth = [root("a-service"), root("b-service", "Misconfiguration")]
    metrics = evaluate_root_causes(
        [root("a-service"), root("b-service", "Misconfiguration"), root("c-service")], truth,
    )
    assert metrics["root_cause_precision"] == pytest.approx(2 / 3)
    assert metrics["root_cause_recall"] == 1
    assert metrics["root_cause_f1"] == 0.8
    assert metrics["root_cause_exact_set"] is False


class Backend:
    tools = [{"type": "function", "function": {"name": "exec_shell", "parameters": {"type": "object"}}}]

    def parameters_from_args(self, name, args):
        return {"command": args[0]}

    async def execute(self, name, parameters):
        return "replicas: 0\ntargetPort: 9999"


class Message:
    def __init__(self, content=None, tool_calls=None):
        self.content = content
        self.tool_calls = tool_calls

    def model_dump(self, exclude_none=True):
        return {"role": "assistant", "content": self.content, "tool_calls": self.tool_calls}


class DualDiagnosisLLM:
    def __init__(self):
        self.expert_calls = 0
        self.tasks = []

    async def json(self, stage, messages, **kwargs):
        if stage == "team_selection":
            return {"roles": ["k8s"]}
        if stage == "workspace_assessment":
            return {"scores": [
                {"candidate_id": "c1", "confidence": 0.8, "reason": "observed"},
                {"candidate_id": "c2", "confidence": 0.7, "reason": "observed"},
            ]}
        raise AssertionError(stage)

    async def complete(self, stage, messages, **kwargs):
        self.expert_calls += 1
        self.tasks.extend(item["content"] for item in messages if item["role"] == "user")
        if self.expert_calls == 1:
            call = SimpleNamespace(
                id="call1",
                function=SimpleNamespace(name="exec_shell", arguments=json.dumps({"command": "kubectl get deploy"})),
            )
            return Message(tool_calls=[call])
        return Message(content=json.dumps({"candidates": [
            candidate("a-service", observation="replicas: 0"),
            candidate("b-service", observation="targetPort: 9999"),
        ]}))


def test_dual_diagnosis_hides_count_and_uses_variable_root_fallback():
    llm = DualDiagnosisLLM()
    outcome = asyncio.run(diagnose(
        "diagnose", "ns", Backend(), [Role("k8s", "Kubernetes")], llm,
        ExperimentConfig(max_rounds=1, max_steps=2, use_memory=False, calibration=False, adjudication=False),
        root_cause_count=2,
    ))
    assert len(outcome["root_causes"]) == 1
    assert outcome["prediction"] is outcome["root_causes"][0]
    assert outcome["adjudication"]["method"] == "workspace_confidence_threshold"
    assert outcome["adjudication"]["root_count_known_to_agent"] is False
    assert any("具体数量未知" in task for task in llm.tasks)
    assert not any("恰好包含两个" in task for task in llm.tasks)
