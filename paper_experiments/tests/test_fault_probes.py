from types import SimpleNamespace as NS
from unittest.mock import Mock

from aiopslab.generators.fault import base as fault_base
from aiopslab.generators.fault.base import FaultInjector
from scenario_augmentation import parallel_faults
from scenario_augmentation.fault_injection import call_native_fault


def _deployment(*, desired=1, observed=2, updated=1, ready=1, current=1, image=None):
    containers = [NS(name="hotel-reserv-geo", image=image)] if image else []
    return NS(
        metadata=NS(generation=2),
        spec=NS(
            replicas=desired,
            selector=NS(match_labels={"app": "user-service"}),
            template=NS(
                spec=NS(
                    node_selector={"kubernetes.io/hostname": "extra-node"},
                    containers=containers,
                )
            ),
        ),
        status=NS(
            observed_generation=observed,
            replicas=current,
            updated_replicas=updated,
            ready_replicas=ready,
        ),
    )


def _problem(problem_id, deployment, pods):
    problem = Mock(
        problem_id=problem_id,
        faulty_service="user-service",
        namespace="test-social-network",
    )
    problem.kubectl.get_deployment.return_value = deployment
    problem.kubectl.list_pods.return_value = NS(items=pods)
    return problem


def test_fast_path_disables_only_fixed_settling(monkeypatch):
    injector = FaultInjector("test")
    injector._invoke_method = Mock()
    sleep = Mock()
    monkeypatch.setattr(fault_base.time, "sleep", sleep)

    injector._inject("example", settle_seconds=0)
    sleep.assert_not_called()
    injector._inject("example")
    sleep.assert_called_once_with(6)


def test_native_fast_path_uses_zero_settle_when_supported():
    class Problem:
        def __init__(self):
            self.settle_seconds = None

        def inject_fault(self, *, settle_seconds=6):
            self.settle_seconds = settle_seconds

    problem = Problem()
    call_native_fault(problem, "inject")
    assert problem.settle_seconds == 0


def test_scale_probe_waits_for_old_pods_and_observed_generation():
    old_pod = NS(metadata=NS(name="user-service-old", labels={"app": "user-service"}))
    deployment = _deployment(desired=0, current=0, ready=0)
    problem = _problem("scale_pod_zero_social_net-analysis-1", deployment, [old_pod])

    assert parallel_faults.verify_fault(problem, active=True)["passed"] is False

    problem.kubectl.list_pods.return_value = NS(items=[])
    assert parallel_faults.verify_fault(problem, active=True)["passed"] is True

    deployment.status.observed_generation = 1
    assert parallel_faults.verify_fault(problem, active=True)["passed"] is False


def test_node_probe_requires_unschedulable_replacement_pod():
    deployment = _deployment()
    problem = _problem(
        "assign_to_non_existent_node_social_net-analysis-1", deployment, []
    )
    assert parallel_faults.verify_fault(problem, active=True)["passed"] is False

    pending = NS(
        metadata=NS(name="user-service-new", labels={"app": "user-service"}),
        status=NS(
            phase="Pending",
            conditions=[
                NS(type="PodScheduled", status="False", reason="Unschedulable")
            ],
        ),
    )
    problem.kubectl.list_pods.return_value = NS(items=[pending])
    result = parallel_faults.verify_fault(problem, active=True)
    assert result["passed"] is True
    assert result["detail"]["unschedulable_pods"] == ["user-service-new"]


def test_image_probe_requires_completed_rollout():
    deployment = _deployment(
        desired=1,
        updated=0,
        ready=0,
        image="yinfangchen/geo:app3",
    )
    problem = _problem("misconfig_app_hotel_res-analysis-1", deployment, [])
    problem.faulty_service = "geo"

    assert parallel_faults.verify_fault(problem, active=True)["passed"] is False
    deployment.status.updated_replicas = 1
    deployment.status.ready_replicas = 1
    assert parallel_faults.verify_fault(problem, active=True)["passed"] is True


def test_joint_wait_skips_converged_probes_and_preserves_result_order(monkeypatch):
    problems = [Mock(problem_id="first"), Mock(problem_id="second")]
    attempts = {"first": 0, "second": 0}

    def verify(problem, *, active):
        attempts[problem.problem_id] += 1
        required = 2 if problem.problem_id == "first" else 3
        return {
            "problem_id": problem.problem_id,
            "passed": attempts[problem.problem_id] >= required,
        }

    monkeypatch.setattr(parallel_faults, "verify_fault", verify)
    results = parallel_faults.wait_for_faults(
        problems, active=True, poll_interval_s=0
    )

    assert [item["problem_id"] for item in results] == ["first", "second"]
    assert all(item["passed"] for item in results)
    assert attempts == {"first": 2, "second": 3}
