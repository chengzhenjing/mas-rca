from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from aiopslab.generators.fault.inject_virtual import VirtualizationFaultInjector
from scenario_augmentation.dynamic_single.native.native_faults import SocialNetworkMongoAuthFault
from scenario_augmentation.dynamic_single.observations import ObservationBackend
from scenario_augmentation.parallel_faults import verify_fault
from scenario_augmentation.paired_cases.selected_single_fault import (
    PROTOCOL,
    SelectedSingleFaultEpisode,
    load_episode,
    mechanism_for,
)


PLAN = Path(__file__).resolve().parents[2] / "scenario_augmentation/paired_cases/selected_test_plan.yaml"


def test_selected_plan_loads_explicit_native_mechanisms():
    expected = {
        "rc02_scale_zero--r001": "scale_pods_to_zero",
        "rc09_port_vs_listen--r001": "misconfig_k8s",
        "rc23_auth_chain--r001": "revoke_auth",
        "rc29_node_compose--r001": "assign_to_non_existent_node",
        "rc57_port_social_graph--r001": "misconfig_k8s",
        "rc58_port_home_timeline--r001": "misconfig_k8s",
        "rc59_port_media_memcached--r001": "misconfig_k8s",
        "rc60_port_unique_id--r001": "misconfig_k8s",
        "rc61_port_media_frontend--r001": "misconfig_k8s",
        "rc62_scale_url_shorten--r001": "scale_pods_to_zero",
        "rc63_node_home_timeline--r001": "assign_to_non_existent_node",
        "rc64_node_social_graph--r001": "assign_to_non_existent_node",
        "rc65_node_user_timeline--r001": "assign_to_non_existent_node",
    }
    for episode_id, mechanism in expected.items():
        row = load_episode(PLAN, episode_id)
        episode = SelectedSingleFaultEpisode(row)
        assert episode.root_cause_count == 1
        assert episode.mechanism == mechanism
        assert episode.service == row["ground_truth"]["component"]["name"]
        assert episode.ground_truth["component"]["namespace"] == "test-social-network"


def test_selected_plan_loads_all_37_supported_cases_without_changing_truth():
    supported = []
    for row in __import__("yaml").safe_load(PLAN.read_text(encoding="utf-8"))["episodes"]:
        loaded = load_episode(PLAN, row["episode_id"])
        assert loaded["ground_truth"] == row["ground_truth"]
        assert loaded["native_fault"]["component"] == row["faults"][0]["component"]["name"]
        supported.append(row["episode_id"])
    assert len(supported) == 37


def test_unknown_native_mechanism_is_rejected_without_silent_substitution():
    with pytest.raises(ValueError, match="未定义可执行"):
        mechanism_for("rc99_unknown", "user-service")


def test_selected_ticket_uses_scoped_observations_without_relaxing_service_scope():
    row = load_episode(PLAN, "rc02_scale_zero--r001")
    backend = ObservationBackend(
        SimpleNamespace(tools=[]), "test-social-network", row["incident_ticket"],
    )
    assert backend.name == PROTOCOL
    assert backend.services == tuple(row["incident_ticket"]["services"])
    with pytest.raises(ValueError, match="incident scope"):
        backend.parameters_from_args("inspect_config", ["user-service", "service"])


def test_port_fault_preserves_and_restores_non_9090_target_port():
    injector = object.__new__(VirtualizationFaultInjector)
    injector.testbed = "test-social-network"
    injector.kubectl = Mock()
    injector._original_target_ports = {}
    service = {"spec": {"ports": [{"targetPort": 27017}]}}
    injector.kubectl.get_service_json.return_value = service

    injector.inject_misconfig_k8s(["user-mongodb"])
    assert service["spec"]["ports"][0]["targetPort"] == 9999
    assert injector._original_target_ports["user-mongodb"] == 27017

    injector.recover_misconfig_k8s(["user-mongodb"])
    assert service["spec"]["ports"][0]["targetPort"] == 27017
    problem = SimpleNamespace(
        problem_id="k8s_target_port-misconfig-analysis-2",
        faulty_service="user-mongodb", namespace="test-social-network",
        kubectl=injector.kubectl,
    )
    assert verify_fault(
        problem, active=False, recovered_target_port=27017,
    )["passed"] is True


@pytest.mark.parametrize(
    ("active", "has_read_write", "app_can_read"),
    [(True, False, False), (False, True, True)],
)
def test_social_network_auth_probe_checks_role_and_real_read(
    monkeypatch, active, has_read_write, app_can_read
):
    calls = []

    def fake_probe(problem, expression, user, password):
        calls.append((user, password, expression))
        return has_read_write if user == "root" else app_can_read

    monkeypatch.setattr(
        "scenario_augmentation.parallel_faults._mongo_probe", fake_probe
    )
    problem = SimpleNamespace(
        problem_id="revoke_auth_mongodb-analysis-1",
        faulty_service="user-mongodb",
        namespace="test-social-network",
        kubectl=Mock(),
    )
    result = verify_fault(problem, active=active)
    assert result["passed"] is True
    assert result["detail"] == {
        "has_read_write": has_read_write,
        "app_can_read": app_can_read,
        "database": "user",
        "collection": "user",
    }
    assert [call[:2] for call in calls] == [
        ("root", "root"), ("admin", "password")
    ]
    assert "getCollection('user').findOne()" in calls[1][2]


def test_social_network_auth_probe_rejects_missing_or_inconsistent_evidence(monkeypatch):
    monkeypatch.setattr(
        "scenario_augmentation.parallel_faults._mongo_probe",
        lambda problem, expression, user, password: False if user == "root" else None,
    )
    problem = SimpleNamespace(
        problem_id="revoke_auth_mongodb-analysis-1",
        faulty_service="user-mongodb",
        namespace="test-social-network",
        kubectl=Mock(),
    )
    assert verify_fault(problem, active=True)["passed"] is False


def test_auth_baseline_creates_users_after_mongodb_rollout(monkeypatch):
    injector = SocialNetworkMongoAuthFault("test-social-network")
    events = []

    def configmap_data(name):
        if name == "user-mongodb":
            return {"mongod.conf": "net:\n  tls:\n    mode: disabled\n"}
        return {
            "service-config.json": (
                '{"user-mongodb":{"addr":"user-mongodb","port":27017}}'
            )
        }

    def run_mongo(expression, user=None, password=None):
        if expression == injector.ROOT_SETUP_EXPRESSION:
            events.append(("mongo_root", user, password))
        elif expression == injector.APP_SETUP_EXPRESSION:
            events.append(("mongo_app", user, password))

    monkeypatch.setattr(injector, "_configmap_data", configmap_data)
    monkeypatch.setattr(
        injector, "_patch_configmap",
        lambda name, key, value: events.append(("patch", name)),
    )
    monkeypatch.setattr(
        injector, "_rollout", lambda name: events.append(("rollout", name))
    )
    monkeypatch.setattr(injector, "_run_mongo", run_mongo)
    monkeypatch.setattr(
        injector, "_restart_applications", lambda: events.append(("restart_apps",))
    )
    monkeypatch.setattr(
        "scenario_augmentation.dynamic_single.native.native_faults.wait_for_fault",
        lambda problem, active, timeout_s: {"passed": True},
    )

    injector._prepare_authentication()

    assert events == [
        ("patch", "user-mongodb"),
        ("patch", "user-service"),
        ("patch", "user-mention-service"),
        ("rollout", "user-mongodb"),
        ("mongo_root", None, None),
        ("mongo_app", "root", "root"),
        ("restart_apps",),
    ]


def test_auth_root_creation_retries_transient_mongodb_startup_failure(monkeypatch):
    injector = SocialNetworkMongoAuthFault("test-social-network")
    attempts = []

    def run_mongo(expression, user=None, password=None):
        attempts.append((expression, user, password))
        if len(attempts) <= 2:
            raise RuntimeError("mongodb is not ready")

    monkeypatch.setattr(injector, "_run_mongo", run_mongo)
    monkeypatch.setattr(
        "scenario_augmentation.dynamic_single.native.native_faults.time.sleep",
        lambda seconds: None,
    )

    injector._create_root_with_retry()

    assert attempts == [
        (injector.ROOT_SETUP_EXPRESSION, None, None),
        (injector.ROOT_VERIFY_EXPRESSION, "root", "root"),
        (injector.ROOT_SETUP_EXPRESSION, None, None),
    ]
