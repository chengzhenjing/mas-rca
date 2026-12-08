import asyncio
import copy
import json
from types import SimpleNamespace

import pytest

from paper_experiments.common import ExperimentConfig, Role
from paper_experiments.core import build_workspace, diagnose
from paper_experiments.dual_evidence import verify_failed_operations
from paper_experiments.multi_root import evaluate_root_causes


def candidate(name, fault_type="Operation Error", observation="replicas: 0", system_level="Virtualization"):
    return {
        "component": {"namespace": "ns", "kind": "Deployment", "name": name},
        "system_level": system_level, "fault_type": fault_type,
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


@pytest.mark.parametrize("use_component_evidence", (True, False))
def test_direct_dual_verification_requires_evidence_from_the_selected_component(use_component_evidence):
    class ScopedBackend:
        backend = SimpleNamespace(visible_logs=("frontend",), services=("frontend", "payment"))

        async def execute_record(self, tool, parameters):
            name = parameters["service"]
            view = parameters.get("view", "trace")
            output = {"name": name, "desired_replicas": 0} if view != "trace" else {
                "traces": [{"trace_id": "trace", "events": [
                    {"event": "downstream_response", "_log_service": "frontend", "service": "frontend",
                     "peer": "payment", "status": 503},
                ]}],
            }
            return {"record_id": f"{name}:{view}", "source": {"tool": tool, "parameters": parameters},
                    "output": json.dumps(output)}

    class Verifier:
        async def json(self, stage, messages, **kwargs):
            assert stage == "dual_failed_operation_verification"
            provided = json.loads(messages[1]["content"])
            assert provided["prior_candidates"] == []
            reporter_output = provided["current_observations"][0]["output"]
            assert json.loads(reporter_output)[0]["events"][0]["_log_service"] == "frontend"
            return {"root_causes": [{
                "kind": "Deployment", "name": "payment", "system_level": "Virtualization",
                "fault_type": "Operation Error", "reason": "Payment has no desired replicas.",
                "evidence_ids": ["payment:deployment" if use_component_evidence else "frontend:deployment"],
            }]}

    verify = verify_failed_operations("report", "incident", ScopedBackend(), {"candidates": []}, Verifier())
    if not use_component_evidence:
        with pytest.raises(ValueError, match="Missing configuration evidence"):
            asyncio.run(verify)
        return
    roots, audit = asyncio.run(verify)
    assert roots[0]["component"] == {"namespace": "incident", "name": "payment", "kind": "Deployment"}
    assert roots[0]["evidence"][0]["id"] == "payment:deployment"
    assert audit["root_count_known_to_agent"] is False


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


class DualScorecardLLM(DualDiagnosisLLM):
    def __init__(self, invalid=False):
        super().__init__()
        self.invalid = invalid
        self.sweep_calls = 0

    async def complete(self, stage, messages, **kwargs):
        message = await super().complete(stage, messages, **kwargs)
        if not message.tool_calls:
            data = json.loads(message.content)
            for item in data["candidates"]:
                item["system_level_scores"] = {
                    "Hardware": 0.0, "Operating System": 0.0,
                    "Virtualization": 1.0, "Application": 0.0,
                }
                item["fault_type_scores"] = {
                    "Misconfiguration": 0.0, "Code Defect": 0.0,
                    "Authentication Issue": 0.0, "Network/Storage Issue": 0.0,
                    "Operation Error": 1.0, "Dependency Problem": 0.0,
                }
                for key in ("system_level", "fault_type", "confidence"):
                    item.pop(key)
            return Message(content=json.dumps(data))
        return message

    async def json(self, stage, messages, **kwargs):
        if stage != "dual_failed_operation_verification":
            return await super().json(stage, messages, **kwargs)
        self.sweep_calls += 1
        observations = json.loads(messages[1]["content"])["current_observations"]
        evidence_id = next(
            item["id"] for item in observations
            if item["source"]["parameters"] == {"service": "b-service", "view": "deployment"}
        )
        return {"root_causes": [{
            "kind": "Deployment", "name": "b-service",
            "system_level": "Virtualization", "fault_type": "Operation Error",
            "reason": "Its deployment has no desired replicas.",
            "evidence_ids": ["invalid-id" if self.invalid else evidence_id],
        }]}


class ScopedDualBackend(Backend):
    services = ("a-service", "b-service")
    visible_logs = ("a-service",)

    async def execute(self, name, parameters):
        if name == "inspect_call_chain":
            return '{"traces": []}'
        if name in {"inspect_config", "inspect_runtime"}:
            return '{"desired_replicas": 0}'
        return await super().execute(name, parameters)


@pytest.mark.parametrize(("options", "invalid", "expected"), [
    ({}, False, "direct_failed_operation_verification"),
    ({"dual_evidence_sweep": False}, False, "workspace_confidence_threshold"),
    ({}, True, "workspace_fallback"),
    ({"tool_optimization": False}, False, "direct_failed_operation_verification"),
])
def test_dual_full_sweep_default_opt_out_and_fallback(options, invalid, expected):
    llm = DualScorecardLLM(invalid)
    outcome = asyncio.run(diagnose(
        "diagnose", "ns", ScopedDualBackend(), [Role("k8s", "Kubernetes")], llm,
        ExperimentConfig(max_rounds=1, max_steps=2, use_memory=False, calibration=False, **options),
        root_cause_count=2,
    ))
    assert outcome["adjudication"]["method"] == expected
    assert outcome["prediction"]["component"]["name"] == (
        "b-service" if expected == "direct_failed_operation_verification" else "a-service"
    )
    assert llm.sweep_calls == (0 if options.get("dual_evidence_sweep") is False else 1)
    assert outcome["adjudication_tool_calls"] == 7 * llm.sweep_calls
    assert ("direct_verification_error" in outcome["adjudication"]) == invalid


def test_single_full_with_sweep_enabled_uses_workspace_top1():
    outcome = asyncio.run(diagnose(
        "diagnose", "ns", ScopedDualBackend(), [Role("k8s", "Kubernetes")], DualDiagnosisLLM(),
        ExperimentConfig(max_rounds=1, max_steps=2, use_memory=False, calibration=False,
                         dual_evidence_sweep=True),
        root_cause_count=1,
    ))
    assert outcome["adjudication"] == {"method": "workspace_top1"}
    assert outcome["adjudication_tool_calls"] == 0
    assert "root_causes" not in outcome


def test_dual_workspace_fallback_returns_at_most_two_roots():
    from paper_experiments.multi_root import workspace_root_causes

    workspace = workspace_with(
        candidate("a-service"), candidate("b-service"), candidate("c-service"),
    )
    for item in workspace["candidates"]:
        item["confidence"] = 0.9
    roots = workspace_root_causes(workspace, min_confidence=0.8)
    assert len(roots) == 2


def test_channel_broadcast_respects_configured_cap():
    class NoEvidenceDualDiagnosisLLM(DualDiagnosisLLM):
        async def complete(self, stage, messages, **kwargs):
            message = await super().complete(stage, messages, **kwargs)
            if not message.tool_calls:
                data = json.loads(message.content)
                for item in data["candidates"]:
                    item["evidence"] = []
                return Message(content=json.dumps(data))
            return message

    roles = [Role(f"channel_{index}", f"Channel {index}") for index in range(4)]
    outcome = asyncio.run(diagnose(
        "diagnose", "ns", Backend(), roles, NoEvidenceDualDiagnosisLLM(),
        ExperimentConfig(
            max_rounds=1, max_steps=2, max_team_size=3,
            use_memory=False, calibration=False, adjudication=False,
            channel_experts=True,
        ),
    ))

    assert outcome["team_selection"]["method"] == "channel_broadcast"
    assert outcome["team_selection"]["roles"] == ["channel_0", "channel_1", "channel_2"]
    assert outcome["team_selection"]["max_team_size"] == 3
    assert all(len(round_record["team"]) <= 3 for round_record in outcome["rounds"])
