import asyncio
import copy
import json
from types import SimpleNamespace

import pytest

from paper_experiments.common import ExperimentConfig, Role
from paper_experiments.core import build_workspace, diagnose
from paper_experiments.dual_evidence import verify_failed_operations
from paper_experiments.multi_root import adjudicate_root_causes, evaluate_root_causes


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


def decision(item, *, evidence_ids=None, reason="direct evidence"):
    return {
        "candidate_id": item["id"],
        "evidence_ids": evidence_ids or [],
        "reason": reason,
    }


class AdjudicationLLM:
    def __init__(self, response):
        self.response = response
        self.calls = []

    async def json(self, stage, messages, **kwargs):
        assert stage == "parallel_root_cause_adjudication"
        self.calls.append({"stage": stage, "messages": messages, **kwargs})
        return self.response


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


def test_dual_adjudication_selects_two_different_components():
    workspace = workspace_with(
        candidate("a-service", observation="replicas: 0"),
        candidate("b-service", observation="targetPort: 9999"),
    )
    response = {
        "root_causes": [
            decision(item, evidence_ids=[item["evidence"][0]["id"]])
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
    response = {"root_causes": [decision(selected, reason="only one supported root")]}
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
    response = {"root_causes": [decision(item, reason="same component") for item in same_component]}
    with pytest.raises(ValueError, match="不同组件"):
        asyncio.run(adjudicate_root_causes(workspace, [], [], AdjudicationLLM(response)))


def test_dual_adjudication_allows_evidence_from_another_candidate():
    workspace = workspace_with(
        candidate("a-service", observation="replicas: 0"),
        candidate("b-service", observation="targetPort: 9999"),
    )
    first, second = workspace["candidates"]
    foreign_evidence = second["evidence"][0]["id"]
    response = {"root_causes": [
        decision(first, evidence_ids=[foreign_evidence], reason="cross-candidate evidence"),
        decision(second, reason="valid"),
    ]}
    roots, record = asyncio.run(adjudicate_root_causes(workspace, [], [], AdjudicationLLM(response)))
    assert len(roots) == 2
    assert roots[0]["evidence"] == []
    assert record["root_causes"][0]["evidence_ids"] == [foreign_evidence]


def test_dual_adjudication_inherits_labels_without_final_correction():
    workspace = workspace_with(candidate(
        "post-storage", fault_type="Network/Storage Issue", system_level="Operating System",
        observation="stress-ng --vm 1 --vm-bytes 90%",
    ))
    selected = workspace["candidates"][0]
    reason = "继承该候选已经确定的直接机制与标签"
    response = {"root_causes": [decision(
        selected, evidence_ids=[selected["evidence"][0]["id"]], reason=reason,
    )]}
    llm = AdjudicationLLM(response)

    roots, record = asyncio.run(adjudicate_root_causes(workspace, [], [], llm))

    assert roots[0]["system_level"] == "Operating System"
    assert roots[0]["fault_type"] == "Network/Storage Issue"
    assert "label_changed_from_candidate" not in roots[0]
    assert roots[0]["adjudication_reason"] == reason
    assert record["label_contract"] == "inherited_candidate_labels_v1"
    assert "label_changed_from_candidate" not in record["root_causes"][0]
    system_prompt = llm.calls[0]["messages"][0]["content"]
    assert "不得在本阶段修改标签" in system_prompt
    assert "必须修正标签" not in system_prompt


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


def test_expert_combinations_preserve_complete_sets_and_provenance():
    from paper_experiments.core import aggregate_expert_combinations, build_expert_combinations

    first = candidate("a-service")
    second = candidate("b-service")
    workspace = workspace_with(first, second)
    outputs = {
        "k8s": {"candidates": [first, second]},
        "logs": {"candidates": [copy.deepcopy(first), copy.deepcopy(second)]},
    }
    round_one = build_expert_combinations(outputs, workspace, 1)
    assert [item["candidate_ids"] for item in round_one] == [["c1", "c2"], ["c1", "c2"]]
    assert all(item["selectable"] for item in round_one)
    assert all("fresh" not in item for item in round_one)

    round_two = build_expert_combinations({"k8s": {"candidates": [first]}}, workspace, 2)
    aggregated = aggregate_expert_combinations([
        {"expert_combinations": round_one},
        {"expert_combinations": round_two},
    ])
    assert len(aggregated) == 2
    assert aggregated[0]["candidate_ids"] == ["c1", "c2"]
    assert "fresh_support_count" not in aggregated[0]
    assert len(aggregated[0]["supporters"]) == 2
    assert aggregated[0]["latest_round"] == 1
    assert aggregated[1]["candidate_ids"] == ["c1"]
    assert aggregated[1]["latest_round"] == 2


def test_expert_combinations_mark_duplicate_component_set_unselectable():
    from paper_experiments.core import build_expert_combinations

    first = candidate("a-service", fault_type="Operation Error")
    alternate = candidate("a-service", fault_type="Misconfiguration")
    workspace = workspace_with(first, alternate)
    combinations = build_expert_combinations(
        {"k8s": {"candidates": [first, alternate]}}, workspace, 1,
    )
    assert set(combinations[0]["candidate_ids"]) == {"c1", "c2"}
    assert len(combinations[0]["candidate_ids"]) == 2
    assert combinations[0]["selectable"] is False


def test_combination_adjudication_select_preserves_complete_root_set():
    workspace = workspace_with(candidate("a-service"), candidate("b-service"))
    combinations = [{
        "id": "combo_1", "candidate_ids": ["c1", "c2"], "selectable": True,
        "supporters": [{"expert": "k8s", "round": 1}],
        "latest_round": 1,
    }]
    response = {
        "source_combination_id": "combo_1", "combo_action": "select",
        "root_causes": [decision(item) for item in reversed(workspace["candidates"])],
    }
    llm = AdjudicationLLM(response)
    roots, record = asyncio.run(adjudicate_root_causes(
        workspace, [], [], llm, combinations=combinations,
    ))
    assert {root["component"]["name"] for root in roots} == {"a-service", "b-service"}
    assert record["combo_action"] == "select"
    assert record["source_combination_id"] == "combo_1"
    assert record["expert_combination_count"] == 1
    payload = json.loads(llm.calls[0]["messages"][1]["content"])
    assert payload["expert_combinations"] == combinations
    assert "不是票数" in llm.calls[0]["messages"][0]["content"]


def test_combination_adjudication_rejects_incomplete_select():
    workspace = workspace_with(candidate("a-service"), candidate("b-service"))
    combinations = [{"id": "combo_1", "candidate_ids": ["c1", "c2"], "selectable": True}]
    response = {
        "source_combination_id": "combo_1", "combo_action": "select",
        "root_causes": [decision(workspace["candidates"][0])],
    }
    with pytest.raises(ValueError, match="集合一致"):
        asyncio.run(adjudicate_root_causes(
            workspace, [], [], AdjudicationLLM(response), combinations=combinations,
        ))


def test_combination_adjudication_rejects_unselectable_select():
    workspace = workspace_with(candidate("a-service"), candidate("b-service"))
    combinations = [{"id": "combo_1", "candidate_ids": ["c1", "c2"], "selectable": False}]
    response = {
        "source_combination_id": "combo_1", "combo_action": "select",
        "root_causes": [decision(item) for item in workspace["candidates"]],
    }
    with pytest.raises(ValueError, match="selectable=true"):
        asyncio.run(adjudicate_root_causes(
            workspace, [], [], AdjudicationLLM(response), combinations=combinations,
        ))


def test_combination_adjudication_repairs_without_final_label_correction():
    workspace = workspace_with(
        candidate("a-service"),
        candidate("b-service", fault_type="Misconfiguration"),
    )
    combinations = [{"id": "combo_1", "candidate_ids": ["c1"], "selectable": True}]
    response = {
        "source_combination_id": "combo_1", "combo_action": "repair",
        "root_causes": [decision(item) for item in workspace["candidates"]],
    }
    roots, record = asyncio.run(adjudicate_root_causes(
        workspace, [], [], AdjudicationLLM(response), combinations=combinations,
    ))
    assert len(roots) == 2
    assert roots[1]["fault_type"] == "Misconfiguration"
    assert "label_changed_from_candidate" not in roots[1]
    assert record["combo_action"] == "repair"


def test_combination_adjudication_synthesizes_across_combinations():
    workspace = workspace_with(candidate("a-service"), candidate("b-service"))
    combinations = [
        {"id": "combo_1", "candidate_ids": ["c1"], "selectable": True},
        {"id": "combo_2", "candidate_ids": ["c2"], "selectable": True},
    ]
    response = {
        "source_combination_id": None, "combo_action": "synthesize",
        "root_causes": [decision(item) for item in workspace["candidates"]],
    }
    roots, record = asyncio.run(adjudicate_root_causes(
        workspace, [], [], AdjudicationLLM(response), combinations=combinations,
    ))
    assert len(roots) == 2
    assert record["combo_action"] == "synthesize"
    assert record["source_combination_id"] is None


@pytest.mark.parametrize("action,source", [
    ("synthesize", "combo_1"),
    ("select", None),
    ("repair", "missing"),
    ("unknown", "combo_1"),
])
def test_combination_adjudication_rejects_invalid_action_source(action, source):
    workspace = workspace_with(candidate("a-service"))
    combinations = [{"id": "combo_1", "candidate_ids": ["c1"], "selectable": True}]
    response = {
        "source_combination_id": source, "combo_action": action,
        "root_causes": [decision(workspace["candidates"][0])],
    }
    with pytest.raises(ValueError):
        asyncio.run(adjudicate_root_causes(
            workspace, [], [], AdjudicationLLM(response), combinations=combinations,
        ))


def test_default_dual_adjudication_protocol_is_unchanged():
    workspace = workspace_with(candidate("a-service"))
    response = {"root_causes": [decision(workspace["candidates"][0])]}
    llm = AdjudicationLLM(response)
    _, record = asyncio.run(adjudicate_root_causes(workspace, [], [], llm))
    payload = json.loads(llm.calls[0]["messages"][1]["content"])
    assert set(payload) == {"workspace", "expert_scorecards", "history"}
    assert "combo_action" not in record
    assert "source_combination_id" not in record


class CombinationDiagnosisLLM(DualDiagnosisLLM):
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
        if stage == "parallel_root_cause_adjudication":
            self.adjudication_messages = messages
            return {
                "source_combination_id": "combo_1", "combo_action": "select",
                "root_causes": [
                    {"candidate_id": "c1", "evidence_ids": [], "reason": "first root"},
                    {"candidate_id": "c2", "evidence_ids": [], "reason": "second root"},
                ],
            }
        return await super().json(stage, messages, **kwargs)


def test_dual_diagnosis_integrates_combination_adjudication_without_extra_stage():
    llm = CombinationDiagnosisLLM()
    outcome = asyncio.run(diagnose(
        "diagnose", "ns", Backend(), [Role("k8s", "Kubernetes")], llm,
        ExperimentConfig(
            max_rounds=1, max_steps=2, use_memory=False, calibration=False,
            adjudication=True, combination_adjudication=True,
        ),
        root_cause_count=2,
    ))
    assert outcome["adjudication"]["combo_action"] == "select"
    assert len(outcome["root_causes"]) == 2
    assert len(outcome["rounds"][0]["expert_combinations"]) == 1
    payload = json.loads(llm.adjudication_messages[1]["content"])
    assert payload["expert_combinations"][0]["id"] == "combo_1"
    assert llm.expert_calls == 2


def test_combination_flag_does_not_change_single_fault_diagnosis():
    def run(enabled):
        return asyncio.run(diagnose(
            "diagnose", "ns", Backend(), [Role("k8s", "Kubernetes")], DualDiagnosisLLM(),
            ExperimentConfig(
                max_rounds=1, max_steps=2, use_memory=False, calibration=False,
                adjudication=False, combination_adjudication=enabled,
            ),
            root_cause_count=1,
        ))

    baseline = run(False)
    enabled = run(True)
    assert enabled["prediction"] == baseline["prediction"]
    assert enabled["adjudication"] == baseline["adjudication"]
    assert enabled["team_selection"] == baseline["team_selection"]
    assert [item["decision"] for item in enabled["rounds"]] == [item["decision"] for item in baseline["rounds"]]
    assert "root_causes" not in enabled
    assert all("expert_combinations" not in item for item in enabled["rounds"])


def test_dual_adjudication_rejects_more_than_two_roots_without_combinations():
    workspace = workspace_with(
        candidate("a-service"), candidate("b-service"), candidate("c-service"),
    )
    response = {"root_causes": [decision(item) for item in workspace["candidates"]]}
    with pytest.raises(ValueError, match="最多两个"):
        asyncio.run(adjudicate_root_causes(
            workspace, [], [], AdjudicationLLM(response),
        ))


@pytest.mark.parametrize("action", ["select", "repair", "synthesize"])
def test_combination_adjudication_rejects_more_than_two_roots_for_every_action(action):
    workspace = workspace_with(
        candidate("a-service"), candidate("b-service"), candidate("c-service"),
    )
    combinations = [{
        "id": "combo_1", "candidate_ids": ["c1", "c2", "c3"], "selectable": True,
    }]
    response = {
        "source_combination_id": None if action == "synthesize" else "combo_1",
        "combo_action": action,
        "root_causes": [decision(item) for item in workspace["candidates"]],
    }
    with pytest.raises(ValueError, match="最多两个"):
        asyncio.run(adjudicate_root_causes(
            workspace, [], [], AdjudicationLLM(response), combinations=combinations,
        ))


def test_dual_workspace_fallback_returns_at_most_two_roots():
    from paper_experiments.multi_root import workspace_root_causes

    workspace = workspace_with(
        candidate("a-service"), candidate("b-service"), candidate("c-service"),
    )
    for item in workspace["candidates"]:
        item["confidence"] = 0.9
    roots = workspace_root_causes(workspace, min_confidence=0.8)
    assert len(roots) == 2


def test_expert_combinations_mark_more_than_two_roots_unselectable():
    from paper_experiments.core import build_expert_combinations

    raw = [candidate("a-service"), candidate("b-service"), candidate("c-service")]
    workspace = workspace_with(*raw)
    combinations = build_expert_combinations({"k8s": {"candidates": raw}}, workspace, 1)
    assert len(combinations[0]["candidate_ids"]) == 3
    assert combinations[0]["selectable"] is False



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
