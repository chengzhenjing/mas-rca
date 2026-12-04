import asyncio
import json
from types import SimpleNamespace

import pytest

from paper_experiments.baselines import external_prediction
from paper_experiments.common import ExperimentConfig, Role, config_for
from paper_experiments.core import (
    MemoryStore, build_workspace, candidate_key, diagnose, ranked, select_team, stop_or_adjust,
)
from paper_experiments.runner import _cleanup, make_result, run_external_problem, write_summary


def candidate(name="user-service", confidence=0.6):
    return {
        "component": {"namespace": "ns", "kind": "Deployment", "name": name},
        "system_level": "Virtualization", "fault_type": "Operation Error",
        "confidence": confidence, "evidence": [], "gaps": [],
    }


def test_ablations_change_only_the_named_component():
    full = config_for("full", max_rounds=4, max_steps=5)
    assert config_for("no_memory", max_rounds=4, max_steps=5).use_memory is False
    no_calibration = config_for("no_calibration", max_rounds=4, max_steps=5)
    assert not no_calibration.calibration and no_calibration.use_memory
    assert not config_for("static_team", max_rounds=4, max_steps=5).dynamic_team
    assert config_for("no_adjust", max_rounds=4, max_steps=5).max_rounds == 1
    assert not config_for("no_share_evidence", max_rounds=4, max_steps=5).share_evidence
    assert config_for("threshold_stop", max_rounds=4, max_steps=5).stop_rule == "threshold"
    static_initial = config_for(
        "static_initial", max_rounds=4, max_steps=5, initial_team=("k8s",),
    )
    assert static_initial.dynamic_team and static_initial.freeze_team
    assert static_initial.initial_team == ("k8s",)
    assert full.max_rounds == 4 and full.max_steps == 5
    assert full.max_team_size == 3
    assert config_for("full", max_team_size=5).max_team_size == 5
    with pytest.raises(ValueError, match="max_team_size"):
        config_for("full", max_team_size=0)


def test_static_team_randomly_samples_three_reproducibly_without_llm():
    roles = [Role(f"role-{index}", f"Expert {index}") for index in range(6)]
    llm = FakeLLM()
    config = config_for("static_team", max_rounds=1, max_steps=2)

    first, selection = asyncio.run(select_team(
        roles, "task", [], llm, config, random_seed="0:case-a:1",
    ))
    second, _ = asyncio.run(select_team(
        roles, "task", [], llm, config, random_seed="0:case-a:1",
    ))

    assert len(first) == 3
    assert first == second
    assert len({role.id for role in first}) == 3
    assert selection == {
        "method": "static_random", "roles": [role.id for role in first],
        "random_seed": "0:case-a:1", "max_team_size": 3,
        "freeze_after_selection": True,
    }
    assert "team_selection" not in llm.stages


def test_static_team_ignores_later_team_adjustment_requests():
    item = candidate()
    item.update(id="c1", confidence=0.7, gaps=[{
        "id": "c1:g1", "missing_observation": "more", "tool": "exec_shell",
        "args": ["kubectl get pods"], "decision_impact": "discriminate", "agents": ["k8s"],
    }])

    class AdjustLLM:
        async def json(self, stage, messages, **kwargs):
            assert stage == "stop_adjust"
            return {
                "p_close": 0.9, "delta_p": 0.9, "add_roles": ["other"],
                "remove_roles": ["k8s"], "focus_gap_id": None, "focus_owner": "other",
                "reason": "request a change",
            }

    team = [Role("k8s", "Kubernetes")]
    _, next_team, focus = asyncio.run(stop_or_adjust(
        {"candidates": [item]}, team,
        [team[0], Role("other", "Other")], 1, AdjustLLM(),
        config_for("static_team", max_rounds=3), None, 0,
    ))
    assert next_team == team
    assert focus["owner"] == "k8s"


def test_static_initial_uses_paired_opening_team_without_reselection():
    llm = FakeLLM()
    outcome = asyncio.run(diagnose(
        "diagnose", "ns", Backend(), [Role("k8s", "Kubernetes"), Role("other", "Other")], llm,
        config_for(
            "static_initial", max_rounds=1, max_steps=2, initial_team=("k8s",),
        ),
    ))

    assert outcome["team_selection"] == {
        "method": "paired_full_initial", "roles": ["k8s"], "max_team_size": 3,
        "freeze_after_selection": True,
    }
    assert outcome["rounds"][0]["team"] == ["k8s"]
    assert "team_selection" not in llm.stages


def test_static_initial_ignores_later_team_adjustment_requests():
    item = candidate()
    item.update(id="c1", confidence=0.7, gaps=[{
        "id": "c1:g1", "missing_observation": "more", "tool": "exec_shell",
        "args": ["kubectl get pods"], "decision_impact": "discriminate", "agents": ["k8s"],
    }])

    class AdjustLLM:
        async def json(self, stage, messages, **kwargs):
            assert stage == "stop_adjust"
            return {
                "p_close": 0.9, "delta_p": 0.9, "add_roles": ["other"],
                "remove_roles": ["k8s"], "focus_gap_id": None, "focus_owner": "other",
                "reason": "request a change",
            }

    team = [Role("k8s", "Kubernetes")]
    decision, next_team, focus = asyncio.run(stop_or_adjust(
        {"candidates": [item]}, team,
        [team[0], Role("other", "Other")], 1, AdjustLLM(),
        config_for("static_initial", max_rounds=3, initial_team=("k8s",)), None, 0,
    ))
    assert next_team == team
    assert focus["owner"] == "k8s"
    assert decision["focus_owner"] == "k8s"
    assert decision["team_frozen"] is True
    assert decision["requested_add_roles"] == []
    assert decision["add_roles"] == [] and decision["remove_roles"] == []


def test_prometheus_cleanup_warning_does_not_invalidate_diagnosis(capsys):
    class BrokenPrometheus:
        def teardown(self):
            raise RuntimeError("PVC deletion timed out")

    _cleanup(SimpleNamespace(session=None, prometheus=BrokenPrometheus()))

    output = capsys.readouterr().out
    assert "cleanup warning" in output
    assert "PVC deletion timed out" in output


def test_workspace_merges_same_root_cause_without_vote_scoring():
    first, second = candidate(), candidate(confidence=0.9)
    workspace = build_workspace({"a": {"candidates": [first]}, "b": {"candidates": [second]}})
    assert len(workspace["candidates"]) == 1
    merged = workspace["candidates"][0]
    assert merged["confidence"] is None
    assert merged["agents"] == ["a", "b"]
    assert [score["confidence"] for score in merged["raw_scores"]] == [0.6, 0.9]


class FakeRetriever:
    def __init__(self):
        self.kwargs = None

    def score(self, **kwargs):
        self.kwargs = kwargs
        return [
            {"symptom_similarity": 0.2, "observation_ids": [], "method": "rag_semantic_v1"},
            {"symptom_similarity": 0.9, "observation_ids": ["e1"], "method": "rag_semantic_v1"},
        ]


def test_memory_retrieval_reuses_semantic_rag_and_original_tiebreak_data(tmp_path):
    retriever = FakeRetriever()
    memory = MemoryStore(tmp_path, retriever=retriever)
    services = {"svc": {"version": "v1", "change_set": []}}
    base = {
        "context": {"application": "app", "namespace": "ns"}, "services": services,
        "schema_version": 2, "observed_evidence": {},
        "ground_truth": {"system_level": "Application", "fault_type": "Code Defect", "component": None},
    }
    memory.records = [
        {"id": "old", "round_id": "old", "recorded_at": "2026-01-01T00:00:00+00:00", **base},
        {"id": "new", "round_id": "new", "recorded_at": "2026-01-02T00:00:00+00:00", **base},
        {"id": "future", "round_id": "future", "recorded_at": "2026-02-01T00:00:00+00:00", **base},
    ]
    result = memory.retrieve(
        context=base["context"], services=services, before="2026-01-03T00:00:00+00:00",
        observations={"e1": {"value": "replicas: 0"}},
    )
    assert [item["id"] for item in result] == ["new", "old"]
    assert retriever.kwargs["observations"] == {"e1": {"value": "replicas: 0"}}
    assert len(retriever.kwargs["records"]) == 2
    assert result[0]["retrieval"]["matching_versions"] == ["svc"]


class Backend:
    tools = [{"type": "function", "function": {"name": "exec_shell", "parameters": {"type": "object"}}}]

    def parameters_from_args(self, name, args):
        assert name == "exec_shell"
        return {"command": args[0]}

    async def execute(self, name, parameters):
        return "replicas: 0"


class Message:
    def __init__(self, content=None, tool_calls=None):
        self.content = content
        self.tool_calls = tool_calls

    def model_dump(self, exclude_none=True):
        return {"role": "assistant", "content": self.content, "tool_calls": self.tool_calls}


class FakeLLM:
    def __init__(self):
        self.stages = []
        self.expert_calls = 0

    async def json(self, stage, messages, **kwargs):
        self.stages.append(stage)
        if stage == "team_selection":
            return {"roles": ["k8s"]}
        if stage == "workspace_assessment":
            return {"scores": [{"candidate_id": "c1", "confidence": 0.8, "reason": "observed"}]}
        raise AssertionError(stage)

    async def complete(self, stage, messages, **kwargs):
        self.stages.append(stage)
        self.expert_calls += 1
        if self.expert_calls == 1:
            call = SimpleNamespace(
                id="call1",
                function=SimpleNamespace(name="exec_shell", arguments=json.dumps({"command": "kubectl get deploy"})),
            )
            return Message(tool_calls=[call])
        output = candidate()
        output["evidence"] = [{"source_id": "k8s:q1", "observation": "replicas: 0", "relation": "SUPPORTS"}]
        return Message(content=json.dumps({"candidates": [output]}))


def test_simulated_diagnosis_preserves_tool_grounded_candidate():
    llm = FakeLLM()
    outcome = asyncio.run(diagnose(
        "diagnose", "ns", Backend(), [Role("k8s", "Kubernetes")], llm,
        ExperimentConfig(
            max_rounds=1, max_steps=2, use_memory=False, calibration=False, adjudication=False,
        ),
    ))
    assert outcome["prediction"]["component"]["name"] == "user-service"
    assert outcome["prediction"]["confidence"] == 0.8
    assert outcome["rounds"][0]["tool_calls"] == 1
    assert "root_causes" not in outcome
    assert "memory_calibration" not in llm.stages


def test_no_history_skips_calibration_llm_call():
    llm = FakeLLM()
    outcome = asyncio.run(diagnose(
        "diagnose", "ns", Backend(), [Role("k8s", "Kubernetes")], llm,
        ExperimentConfig(
            max_rounds=1, max_steps=2, use_memory=False, calibration=True, adjudication=False,
        ),
    ))

    assert outcome["rounds"][0]["workspace"]["memory_calibration"] == {
        "method": "disabled",
        "reason": "no_history",
    }
    assert "memory_calibration" not in llm.stages


def test_delta_stops_on_first_low_gain_round_even_when_top1_changes():
    workspace = {"candidates": [candidate()]}
    workspace["candidates"][0].update(id="c1", confidence=0.7)
    previous = candidate("another-service", confidence=0.6)
    previous.update(id="c2")
    decision, _, _ = asyncio.run(stop_or_adjust(
        workspace, [Role("k8s", "Kubernetes")], [Role("k8s", "Kubernetes")], 1,
        SimpleNamespace(), ExperimentConfig(max_rounds=3, use_memory=False), previous, 0,
    ))
    assert decision["action"] == "stop"
    assert decision["same_top1"] is False
    assert decision["low_gain_streak"] == 1


def test_episode_truth_override_scores_stable_fault_deployment():
    prediction = candidate("user-service-single-replica")
    truth = {
        "component": {"namespace": "ns", "kind": "Deployment", "name": "user-service-single-replica"},
        "system_level": "Virtualization",
        "fault_type": "Operation Error",
    }
    result = make_result(
        "ours", "scale_pod_zero_social_net-analysis-1", 1, "no_memory", {},
        prediction=prediction, config=None, llm=None, tool_calls=0, rounds=1,
        truth_override=truth,
    )
    assert result["ground_truth"] == truth
    assert result["component_correct"] is True
    assert result["pair_at_1"] is True


def test_external_baselines_are_scored_with_the_same_labels(tmp_path):
    problem_id = "scale_pod_zero_social_net-analysis-1"
    raw = {
        "predicted_component": "user-service", "predicted_system_level": "Virtualization",
        "predicted_fault_type": "Operation Error", "tta_seconds": 12,
        "total_tokens": {"input": 100, "output": 20},
    }
    (tmp_path / f"{problem_id}.json").write_text(json.dumps(raw))
    result = run_external_problem("stratus", problem_id, tmp_path / "out", tmp_path, 1, "full")
    assert result["success"] and result["pair_at_1"] and result["component_correct"]
    assert result["rca_succ_stratus"] == 100
    assert result["TTA"] == 12 and result["in_tokens"] == 100


def test_summary_keeps_failed_runs_visible(tmp_path):
    rows = [
        {"method": "ours", "problem_id": "a", "success": True, "rca_succ_stratus": 100, "error": None},
        {"method": "ours", "problem_id": "b", "success": None, "error": "failed"},
    ]
    summary = write_summary(tmp_path, rows, {"method": "ours"})
    assert summary["runs"] == 2 and summary["completed"] == 1 and summary["errors"] == 1
    assert summary["success_rate"] == 1.0
    assert (tmp_path / "results.csv").exists()


def test_memory_reads_original_markdown_snapshot(tmp_path):
    record = {
        "round_id": "old-round", "recorded_at": "2026-01-01T00:00:00+00:00",
        "schema_version": 2, "context": {"application": "app", "namespace": "ns"},
        "services": {"svc": {"version": "v1", "change_set": []}},
        "observed_evidence": {"e1": {"value": "replicas: 0"}},
        "ground_truth": {"component": None, "system_level": "Application", "fault_type": "Code Defect"},
    }
    (tmp_path / "old.md").write_text(
        "# old\n\n<!-- shared-memory-record -->\n```json\n" + json.dumps(record) + "\n```\n"
    )
    memory = MemoryStore(tmp_path, retriever=FakeRetriever())
    assert memory.records[0]["id"] == "old-round"
    assert memory.latest_services(
        context=record["context"], before="2026-01-02T00:00:00+00:00",
    )["round_id"] == "old-round"
