import json
import sys
from unittest.mock import Mock

from scenario_augmentation import parallel_faults
from paper_experiments.tests.test_parallel_faults import SOCIAL_IDS, parallel_plan


def _report(episode_id, *, cleanup, reset_passed=True, status="passed"):
    report = {
        "episode_id": episode_id,
        "status": status,
        "environment": {
            "application_deployed": False,
            "cleanup_after_episode": cleanup,
        },
    }
    if cleanup:
        report["post_cleanup_passed"] = True
    else:
        report["environment_reset_passed"] = reset_passed
    return report


def _run_batch(monkeypatch, tmp_path, parallel_plan, episode_ids, *, extra_args=(), reports):
    calls = []

    def fake_run_one(plan, episode_id, output_root, *, deploy_app, cleanup):
        calls.append((episode_id, deploy_app, cleanup))
        report = reports[len(calls) - 1]
        report["environment"]["application_deployed"] = deploy_app
        return report

    monkeypatch.setattr(parallel_faults, "run_one", fake_run_one)
    output_root = tmp_path / "batch"
    argv = ["parallel_faults", "--plan", str(parallel_plan)]
    for episode_id in episode_ids:
        argv.extend(["--episode-id", episode_id])
    argv.extend(["--output-root", str(output_root), *extra_args])
    monkeypatch.setattr(sys, "argv", argv)
    exit_code = parallel_faults.main()
    summary = json.loads((output_root / "summary.json").read_text(encoding="utf-8"))
    return exit_code, calls, summary


def test_reuse_batch_deploys_once_per_application(monkeypatch, tmp_path, parallel_plan):
    reports = [
        _report(episode_id, cleanup=index == 2)
        for index, episode_id in enumerate(SOCIAL_IDS)
    ]
    exit_code, calls, summary = _run_batch(
        monkeypatch, tmp_path, parallel_plan, SOCIAL_IDS, reports=reports
    )

    assert exit_code == 0
    assert calls == [
        (SOCIAL_IDS[0], True, False),
        (SOCIAL_IDS[1], False, False),
        (SOCIAL_IDS[2], False, True),
    ]
    assert summary["environment_mode"] == "reuse"
    assert summary["passed"] == 3


def test_failed_reset_forces_full_redeployment(monkeypatch, tmp_path, parallel_plan):
    reports = [
        _report(SOCIAL_IDS[0], cleanup=False, reset_passed=False, status="failed"),
        _report(SOCIAL_IDS[1], cleanup=True),
    ]
    exit_code, calls, _ = _run_batch(
        monkeypatch, tmp_path, parallel_plan, SOCIAL_IDS[:2], reports=reports
    )

    assert exit_code == 1
    assert calls == [
        (SOCIAL_IDS[0], True, False),
        (SOCIAL_IDS[1], True, True),
    ]


def test_recreate_mode_preserves_full_lifecycle(monkeypatch, tmp_path, parallel_plan):
    reports = [_report(episode_id, cleanup=True) for episode_id in SOCIAL_IDS[:2]]
    exit_code, calls, summary = _run_batch(
        monkeypatch,
        tmp_path,
        parallel_plan,
        SOCIAL_IDS[:2],
        extra_args=("--recreate-env",),
        reports=reports,
    )

    assert exit_code == 0
    assert calls == [
        (SOCIAL_IDS[0], True, True),
        (SOCIAL_IDS[1], True, True),
    ]
    assert summary["environment_mode"] == "recreate"


def test_reset_probe_requires_healthy_application_and_no_test_resources(monkeypatch):
    documents = {
        "pods": {
            "items": [
                {
                    "metadata": {"name": "user-service-1"},
                    "status": {
                        "phase": "Running",
                        "containerStatuses": [{"ready": True}],
                    },
                }
            ]
        },
        "deployments": {
            "items": [
                {
                    "metadata": {"name": "user-service", "generation": 2},
                    "spec": {"replicas": 1},
                    "status": {
                        "observedGeneration": 2,
                        "updatedReplicas": 1,
                        "readyReplicas": 1,
                        "availableReplicas": 1,
                    },
                }
            ]
        },
        "jobs": {"items": []},
        "configmaps": {"items": []},
    }
    monkeypatch.setattr(
        parallel_faults,
        "kubectl_json",
        lambda command, resource, flag, namespace: documents[resource],
    )
    state = parallel_faults.environment_reset_state("test-social-network")
    assert state["passed"] is True

    documents["deployments"]["items"][0]["status"]["readyReplicas"] = 0
    state = parallel_faults.environment_reset_state(
        "test-social-network", timeout_s=0
    )
    assert state["passed"] is False
    assert state["not_ready_deployments"] == ["user-service"]


def test_reused_episode_skips_cleanup_and_records_reset(monkeypatch, tmp_path, parallel_plan):
    row = parallel_faults.load_episode(parallel_plan, SOCIAL_IDS[0])
    episode = Mock(
        row=row,
        problem_id=row["primary_problem_id"],
        report={
            "fault_verification": [{"passed": True}],
            "recovery_verification": [{"passed": True}],
        },
    )
    orch = Mock()
    monkeypatch.setattr(parallel_faults, "ParallelFaultEpisode", lambda value: episode)
    monkeypatch.setattr(parallel_faults, "Orchestrator", lambda results_dir: orch)
    cleanup = Mock()
    monkeypatch.setattr(parallel_faults, "_cleanup", cleanup)
    monkeypatch.setattr(
        parallel_faults,
        "environment_reset_state",
        lambda namespace: {"passed": True, "pod_count": 20},
    )

    report = parallel_faults.run_one(
        parallel_plan,
        SOCIAL_IDS[0],
        tmp_path,
        deploy_app=False,
        cleanup=False,
    )

    assert orch.init_problem.call_args.kwargs["deploy_app"] is False
    cleanup.assert_not_called()
    assert report["status"] == "passed"
    assert report["environment_reset_passed"] is True
    assert report["environment"] == {
        "application_deployed": False,
        "cleanup_after_episode": False,
    }
