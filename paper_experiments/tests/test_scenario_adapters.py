from collections import Counter
from copy import deepcopy
from unittest.mock import Mock

import pytest

from scenario_augmentation import workload_adapter
from scenario_augmentation.episode import Episode
from scenario_augmentation.expand_matrix import expand, load_yaml, SCRIPT_DIR
from scenario_augmentation.fault_timing_adapter import FaultTimingAdapter
from scenario_augmentation.target_topology_adapter import TargetTopologyAdapter


@pytest.fixture(scope="module")
def plan():
    matrix = load_yaml(SCRIPT_DIR / "experiment_matrix.template.yaml")
    return expand(matrix, "paired_ofat", False)


def test_all_planned_commands_resolve(plan):
    rows = plan["episodes"]
    assert Counter(row["variation"] for row in rows) == {
        "baseline": 26, "workload:steady_high": 26, "workload:burst": 26,
        "timing:delayed": 26, "timing:transient": 22,
        "target:single_replica": 2, "target:alternate_service": 8,
    }
    assert len({row["episode_id"] for row in rows}) == len(rows)
    for row in rows:
        episode = Episode(row)
        assert row["episode_id"] in row["execution"]["command"]
        component = episode.report["ground_truth"]["component"]
        expected = {k: component[k] for k in ("kind", "name")} if component else None
        assert row["ground_truth"]["component"] == expected


def test_observability_pairs_change_only_trace_availability(plan):
    groups = {}
    for row in plan["episodes"]:
        groups.setdefault(row["observability_pair_id"], []).append(row)
    assert len(groups) == 68
    for rows in groups.values():
        assert [row["repeat"] for row in rows] == [1, 2]
        full, no_trace = rows
        assert full["observability"]["name"] == "full"
        assert full["observability"]["masked_actions"] == []
        assert no_trace["observability"]["name"] == "no_trace"
        assert no_trace["observability"]["masked_actions"] == ["get_traces", "read_traces"]
        for field in ("native_problem_id", "variation", "seed", "scenario", "ground_truth"):
            assert no_trace[field] == full[field]
        assert Episode(no_trace).problem_id == Episode(full).problem_id


def test_alternate_service_uses_effective_truth(plan):
    row = next(
        r
        for r in plan["episodes"]
        if r["case_id"] == "user_unregistered_mongodb_geo"
        and r["variation"] == "target:alternate_service"
    )
    episode = Episode(row)
    assert episode.problem_id.endswith("-2")
    assert episode.report["ground_truth"]["component"]["name"] == "mongodb-rate"
    assert row["base_ground_truth"]["component"]["name"] == "mongodb-geo"


def test_burst_has_requested_time_and_peak(plan):
    row = next(r for r in plan["episodes"] if r["variation"] == "workload:burst")
    profile = row["scenario"]["workload"]
    segments = workload_adapter.phases(profile)
    assert segments[0] == workload_adapter.Phase("warmup", 10, 15)
    assert sum(s.seconds for s in segments[1:]) == 90
    assert next(s for s in segments if s.name == "peak") == workload_adapter.Phase(
        "peak", 30, 10
    )
    bad = deepcopy(profile)
    bad["parameters"]["duration_s"] = 12
    with pytest.raises(ValueError):
        workload_adapter.phases(bad)


def test_live_job_result_and_cleanup(monkeypatch, tmp_path, plan):
    profile = next(
        r for r in plan["episodes"] if r["variation"] == "workload:steady_high"
    )["scenario"]["workload"]
    core, batch = Mock(), Mock()
    monkeypatch.setattr(workload_adapter.client, "CoreV1Api", lambda: core)
    monkeypatch.setattr(workload_adapter.client, "BatchV1Api", lambda: batch)
    monkeypatch.setattr(workload_adapter, "Wrk", Mock())
    core.list_namespaced_pod.return_value.items = [Mock()]
    core.read_namespaced_pod_log.return_value = (
        "PAPER_PHASE_0\nRequests/sec: 17.4\nPAPER_PHASE_1\nRequests/sec: 18.4"
    )
    problem = Mock(
        namespace="test-social-network", payload_script=tmp_path / "payload.lua"
    )
    problem.payload_script.write_text("return")
    report = workload_adapter.run_workload(problem, profile)
    assert report["phases"][1]["requests_per_second"] == 18.4
    job = batch.create_namespaced_job.call_args.args[1]
    assert (
        "/wrk2-api/post/compose"
        in job["spec"]["template"]["spec"]["containers"][0]["args"][0]
    )
    core.read_namespaced_pod_log.return_value = ""
    with pytest.raises(RuntimeError, match="Incomplete"):
        workload_adapter.run_workload(problem, profile)
    assert (
        core.delete_namespaced_config_map.call_count
        == batch.delete_namespaced_job.call_count
        == 2
    )


def test_frontend_baseline_records_connection_refused_and_cleans_up(
    monkeypatch, tmp_path
):
    core, batch = Mock(), Mock()
    monkeypatch.setattr(workload_adapter.client, "CoreV1Api", lambda: core)
    monkeypatch.setattr(workload_adapter.client, "BatchV1Api", lambda: batch)
    monkeypatch.setattr(workload_adapter, "Wrk", Mock())
    core.list_namespaced_pod.return_value.items = [Mock()]
    core.read_namespaced_pod_log.return_value = (
        "unable to connect to 10.96.246.137:8080 Connection refused\n"
        "PAPER_WRK_EXIT_CODE=1\n"
    )
    problem = Mock(
        namespace="test-social-network",
        faulty_service="nginx-thrift",
        payload_script=tmp_path / "payload.lua",
    )
    problem.app.frontend_service = "nginx-thrift"
    problem.app.frontend_port = 8080
    problem.kubectl.get_cluster_ip.return_value = "10.96.246.137"
    problem.payload_script.write_text("return")

    report = workload_adapter.run_workload(problem, {"name": "baseline", "parameters": {}})

    assert report["expected_frontend_unavailable"] is True
    assert report["wrk_exit_code"] == 1
    assert "Connection refused" in report["wrk_log"]
    problem.start_workload.assert_not_called()
    job = batch.create_namespaced_job.call_args.args[1]
    assert job["spec"]["backoffLimit"] == 0
    assert job["spec"]["activeDeadlineSeconds"] == 70
    container = job["spec"]["template"]["spec"]["containers"][0]
    assert container["command"] == ["/bin/sh", "-c"]
    assert container["imagePullPolicy"] == "IfNotPresent"
    assert "PAPER_WRK_EXIT_CODE" in container["args"][0]
    core.delete_namespaced_config_map.assert_called_once()
    batch.delete_namespaced_job.assert_called_once()


def test_frontend_baseline_rejects_unrecognized_log_and_cleans_up(
    monkeypatch, tmp_path
):
    core, batch = Mock(), Mock()
    monkeypatch.setattr(workload_adapter.client, "CoreV1Api", lambda: core)
    monkeypatch.setattr(workload_adapter.client, "BatchV1Api", lambda: batch)
    monkeypatch.setattr(workload_adapter, "Wrk", Mock())
    core.list_namespaced_pod.return_value.items = [Mock()]
    core.read_namespaced_pod_log.return_value = (
        "/bin/sh: wrk: not found\nPAPER_WRK_EXIT_CODE=127\n"
    )
    problem = Mock(
        namespace="test-social-network",
        faulty_service="nginx-thrift",
        payload_script=tmp_path / "payload.lua",
    )
    problem.app.frontend_service = "nginx-thrift"
    problem.app.frontend_port = 8080
    problem.kubectl.get_cluster_ip.return_value = "10.96.246.137"
    problem.payload_script.write_text("return")

    with pytest.raises(RuntimeError, match="Unrecognized frontend baseline"):
        workload_adapter.run_workload(problem, {"name": "baseline", "parameters": {}})

    problem.start_workload.assert_not_called()
    core.delete_namespaced_config_map.assert_called_once()
    batch.delete_namespaced_job.assert_called_once()


def test_non_frontend_baseline_keeps_native_workload_path():
    problem = Mock()
    problem.faulty_service = "user-service"
    problem.app.frontend_service = "nginx-thrift"

    report = workload_adapter.run_workload(problem, {"name": "baseline", "parameters": {}})

    assert report == {"profile": "baseline"}
    problem.start_workload.assert_called_once_with()


def test_single_replica_has_stable_target_ground_truth(plan):
    rows = [r for r in plan["episodes"] if r["variation"] == "target:single_replica"]
    assert len(rows) == 2
    for row in rows:
        episode = Episode(row)
        adapter = TargetTopologyAdapter(row, kubectl=Mock())
        assert adapter.service == "user-service"
        assert adapter.clone_name == "user-service-single-replica"
        assert episode.ground_truth["component"] == {
            "namespace": "test-social-network",
            "kind": "Deployment",
            "name": "user-service-single-replica",
        }
        assert row["base_ground_truth"]["component"]["name"] == "user-service"


def test_single_replica_waits_for_ready_status(monkeypatch, plan):
    row = next(r for r in plan["episodes"] if r["variation"] == "target:single_replica")
    adapter = TargetTopologyAdapter(row, kubectl=Mock())
    initially_not_ready = {"spec": {"replicas": 1}, "status": {"readyReplicas": 0}}
    ready = {"spec": {"replicas": 1}, "status": {"readyReplicas": 1}}
    adapter._read = Mock(return_value=ready)
    monkeypatch.setattr("scenario_augmentation.target_topology_adapter.time.sleep", lambda _: None)

    original, ready_replicas = adapter._wait_until_ready(
        initially_not_ready, timeout_s=5, poll_interval_s=0
    )

    assert original == ready
    assert ready_replicas == 1
    adapter._read.assert_called_once_with("user-service")


def test_transient_recovery_and_early_abort():
    profile = {"name": "transient", "parameters": {"start_delay_s": 0, "duration_s": 1}}
    for abort in (True, False):
        inject, recover = Mock(), Mock()
        timing = FaultTimingAdapter(profile)
        timing.start(inject, recover)
        timing.finish(abort=abort)
        timing.finish()
        inject.assert_called_once()
        recover.assert_called_once()
        assert list(timing.events)[-2:] == ["recovery_started", "recovery_returned"]


def test_episode_baseline_calls_native_path_once(plan):
    episode = Episode(plan["episodes"][0])
    problem = Mock()
    episode.start(problem)
    episode.finish()
    episode.abort()
    problem.inject_fault.assert_called_once()
    problem.start_workload.assert_called_once()
    problem.recover_fault.assert_called_once()
