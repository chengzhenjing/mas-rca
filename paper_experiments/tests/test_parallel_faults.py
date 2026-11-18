from unittest.mock import Mock

import pytest
import yaml

from scenario_augmentation import parallel_faults
from scenario_augmentation.parallel_faults import (
    DEFAULT_PLAN,
    ParallelFaultEpisode,
    load_episode,
    load_plan,
    verify_fault,
)


def test_parallel_plan_has_six_independent_pairs_and_valid_controls():
    plan = load_plan(DEFAULT_PLAN)
    assert len(plan["episodes"]) == 6
    with open(DEFAULT_PLAN.parent / "expanded_plan.yaml", encoding="utf-8") as handle:
        single_ids = {item["episode_id"] for item in yaml.safe_load(handle)["episodes"]}
    for row in plan["episodes"]:
        episode = load_episode(DEFAULT_PLAN, row["episode_id"])
        assert len({item["component"]["name"] for item in episode["faults"]}) == 2
        assert set(episode["single_fault_controls"]) <= single_ids
        assert isinstance(episode["seed"], int)
        wrapped = ParallelFaultEpisode(episode, registry=Mock())
        assert wrapped.root_cause_count == 2
        assert wrapped.base_id == episode["primary_problem_id"]
        assert wrapped.pair_id == episode["episode_id"]
        assert all(
            fault["component"]["namespace"] == fault["namespace"]
            for fault in wrapped.ground_truth["root_causes"]
        )


def test_parallel_episode_reuses_application_and_recovers_in_reverse(monkeypatch):
    row = load_episode(DEFAULT_PLAN, "parallel_social_node_user__port_text--r001")
    calls = []
    primary = Mock(namespace="test-social-network")
    primary.inject_fault.side_effect = lambda: calls.append("inject_node")
    primary.recover_fault.side_effect = lambda: calls.append("recover_node")
    primary.start_workload.side_effect = lambda: calls.append("workload")
    secondary = Mock(namespace="test-social-network")
    secondary.inject_fault.side_effect = lambda: calls.append("inject_port")
    secondary.recover_fault.side_effect = lambda: calls.append("recover_port")
    registry = Mock()
    registry.get_problem_instance.return_value = secondary
    monkeypatch.setattr(
        parallel_faults,
        "wait_for_faults",
        lambda problems, active: [
            {"problem_id": problem.problem_id, "passed": True}
            for problem in problems
        ],
    )

    episode = ParallelFaultEpisode(row, registry=registry)
    episode.start(primary)
    episode.finish()
    episode.abort()

    assert secondary.app is primary.app
    assert secondary.kubectl is primary.kubectl
    assert calls == [
        "inject_node", "inject_port", "workload", "recover_port", "recover_node"
    ]
    primary.start_workload.assert_called_once()
    registry.get_problem_instance.assert_called_once_with(
        "k8s_target_port-misconfig-analysis-2"
    )


def test_partial_injection_failure_recovers_first_without_workload(monkeypatch):
    row = load_episode(DEFAULT_PLAN, "parallel_social_node_user__port_text--r001")
    primary = Mock(namespace="test-social-network")
    secondary = Mock(namespace="test-social-network")
    secondary.inject_fault.side_effect = RuntimeError("injection failed")
    registry = Mock()
    registry.get_problem_instance.return_value = secondary
    monkeypatch.setattr(
        parallel_faults,
        "wait_for_faults",
        lambda problems, active: [
            {"problem_id": problem.problem_id, "passed": True}
            for problem in problems
        ],
    )

    episode = ParallelFaultEpisode(row, registry=registry)
    with pytest.raises(RuntimeError, match="injection failed"):
        episode.start(primary)

    primary.recover_fault.assert_called_once()
    secondary.recover_fault.assert_not_called()
    primary.start_workload.assert_not_called()


def test_target_port_probe_checks_active_and_recovered_states():
    problem = Mock(
        problem_id="k8s_target_port-misconfig-analysis-2",
        faulty_service="text-service",
        namespace="test-social-network",
    )
    problem.kubectl.get_service_json.return_value = {
        "spec": {"ports": [{"targetPort": 9999}]}
    }
    assert verify_fault(problem, active=True)["passed"] is True
    assert verify_fault(problem, active=False)["passed"] is False


def test_plan_rejects_same_component_pair(tmp_path):
    plan = load_plan(DEFAULT_PLAN)
    plan["episodes"][0]["faults"][1]["component"]["name"] = "user-service"
    path = tmp_path / "invalid.yaml"
    path.write_text(yaml.safe_dump(plan, allow_unicode=True), encoding="utf-8")
    with pytest.raises(ValueError, match="故障组件不同"):
        load_plan(path)


def test_target_port_json_read_failure_retries_once(monkeypatch):
    row = load_episode(DEFAULT_PLAN, "parallel_social_port_text__scale_user--r001")
    primary = Mock(namespace="test-social-network")
    primary.inject_fault.side_effect = [
        parallel_faults.json.JSONDecodeError("invalid", "", 0), None,
    ]
    secondary = Mock(namespace="test-social-network")
    registry = Mock()
    registry.get_problem_instance.return_value = secondary
    monkeypatch.setattr(
        parallel_faults,
        "wait_for_faults",
        lambda problems, active: [
            {"problem_id": problem.problem_id, "passed": True}
            for problem in problems
        ],
    )
    monkeypatch.setattr(parallel_faults.time, "sleep", lambda seconds: None)

    episode = ParallelFaultEpisode(row, registry=registry)
    episode.start(primary)
    episode.finish()

    assert primary.inject_fault.call_count == 2
    assert secondary.inject_fault.call_count == 1
    assert "inject_json_retry:k8s_target_port-misconfig-analysis-2" in episode.report["events"]
