import asyncio
import json
from types import SimpleNamespace
from unittest.mock import Mock

import yaml

from paper_experiments import runner
from paper_experiments.common import ExperimentConfig
from scenario_augmentation.chaos_workflow.workflow_faults import WorkflowFaultEpisode
from scenario_augmentation.dynamic_single import build_cases
from scenario_augmentation.dynamic_single.native import native_faults
from scenario_augmentation.dynamic_single.native.native_faults import NativeMechanismEpisode


def test_dynamic_single_suites_cover_thirteen_cases_each():
    stats = build_cases.validate()
    assert stats["native"]["episodes"] == 13
    assert stats["native"]["transfers"] == {
        "component_transfer": 7, "mechanism_transfer": 6,
    }
    assert stats["chaos"]["kinds"] == {
        "networkchaos": 5, "stresschaos": 3, "timechaos": 2, "dnschaos": 3,
    }
    assert stats["chaos"]["workflow_yaml_validated"] == 13
    assert stats["manifest"]["original_base_cases"] == 13
    assert stats["manifest"]["original_episodes"] == 26
    assert stats["model_runs"] == stats["live_injections"] == 0


def test_native_episode_has_single_independent_truth_for_every_case():
    plan = yaml.safe_load(build_cases.NATIVE_PLAN.read_text(encoding="utf-8"))
    for row in plan["episodes"]:
        episode = NativeMechanismEpisode(row)
        assert episode.root_cause_count == 1
        assert "root_causes" not in episode.ground_truth
        assert episode.ground_truth["component"]["namespace"] == "test-social-network"
        assert episode.ground_truth["component"]["name"] == row["native_fault"]["component"]
        assert episode.report["dynamic_design"]["recovery"]


def test_chaos_episode_infers_single_root_and_preserves_dual_protocol():
    single_plan = yaml.safe_load(build_cases.CHAOS_PLAN.read_text(encoding="utf-8"))
    for row in single_plan["episodes"]:
        episode = WorkflowFaultEpisode(row)
        assert episode.root_cause_count == 1
        assert "root_causes" not in episode.ground_truth
        assert episode.ground_truth["system_level"] == "Operating System"
        assert episode.ground_truth["component"]["namespace"] == "test-social-network"

    dual_path = build_cases.ROOT / "scenario_augmentation/chaos_workflow/chaos_workflow_plan.yaml"
    dual_plan = yaml.safe_load(dual_path.read_text(encoding="utf-8"))
    dual = WorkflowFaultEpisode(dual_plan["episodes"][0])
    assert dual.root_cause_count == 2
    assert len(dual.ground_truth["root_causes"]) == 2


def test_native_episode_uses_parameterized_injection_and_recovery(monkeypatch):
    plan = yaml.safe_load(build_cases.NATIVE_PLAN.read_text(encoding="utf-8"))
    row = next(item for item in plan["episodes"] if item["case_id"] == "scale_compose")
    episode = NativeMechanismEpisode(row)
    injector = Mock()
    primary = Mock(namespace="test-social-network")
    primary.kubectl = Mock()
    monkeypatch.setattr(native_faults, "VirtualizationFaultInjector", lambda namespace: injector)
    probes = []

    def passed(probe, active):
        probes.append((probe.problem_id, probe.faulty_service, active))
        return {"passed": True}

    monkeypatch.setattr(native_faults, "wait_for_fault", passed)
    run_workload = Mock(return_value={"profile": "baseline"})
    monkeypatch.setattr(native_faults, "run_workload", run_workload)
    monkeypatch.setattr(native_faults.atexit, "register", lambda callback: None)
    monkeypatch.setattr(native_faults.atexit, "unregister", lambda callback: None)

    episode.start(primary)
    episode.finish()
    episode.abort()

    assert injector._inject.call_args.kwargs == {
        "fault_type": "scale_pods_to_zero",
        "microservices": ["compose-post-service"],
        "settle_seconds": 6,
    }
    assert injector._recover.call_args.kwargs == {
        "fault_type": "scale_pods_to_zero", "microservices": ["compose-post-service"],
    }
    assert probes == [
        ("scale_pod_zero_social_net-analysis-1", "compose-post-service", True),
        ("scale_pod_zero_social_net-analysis-1", "compose-post-service", False),
    ]
    assert primary.problem_id == row["primary_problem_id"]
    assert run_workload.call_args.kwargs == {"faulty_service": "compose-post-service"}


class FakeLLM:
    provider = "qwen"
    model = "fake-model"
    reasoning_effort = None

    def __init__(self):
        self.calls = []

    def totals(self):
        return {"llm_calls": 1, "in_tokens": 10, "out_tokens": 5, "reasoning_tokens": 0}


class FakeSession:
    def __init__(self, problem):
        self.problem = problem
        self.solution = None

    def start(self):
        pass

    def end(self):
        pass

    def get_duration(self):
        return 12.5

    def set_solution(self, solution):
        self.solution = solution

    def set_results(self, results):
        self.results = results

    def to_json(self):
        pass


class FakeOrchestrator:
    def __init__(self):
        self.problem = SimpleNamespace(
            namespace="test-social-network",
            app=SimpleNamespace(name="social-network"),
            eval=Mock(return_value={
                "success": False, "system_level_correct": False,
                "fault_type_correct": False, "TTA": 12.5,
            }),
        )
        self.session = FakeSession(self.problem)
        self.action_backend = SimpleNamespace(name="fake", actions={}, perform=Mock())

    def register_agent(self, agent, name):
        pass

    def init_problem(self, problem_id, **options):
        return "description", "instructions", {}


class FakeSingleEpisode:
    problem_id = "k8s_target_port-misconfig-analysis-2"
    base_id = problem_id
    pair_id = "chaos_single_netdelay_user--r001"
    root_cause_count = 1
    row = {"episode_id": pair_id, "repeat": 1}
    report = {"episode_id": pair_id}
    ground_truth = {
        "namespace": "test-social-network", "application": "Social Network",
        "component": {
            "namespace": "test-social-network", "kind": "Deployment", "name": "user-service",
        },
        "system_level": "Operating System", "fault_type": "Network/Storage Issue",
    }

    def start(self, primary):
        pass

    def finish(self):
        pass

    def abort(self):
        pass


def test_single_episode_runner_ignores_host_problem_hardcoded_scores(monkeypatch, tmp_path):
    orch = FakeOrchestrator()
    episode = FakeSingleEpisode()
    prediction = {
        "component": {"namespace": "test-social-network", "kind": "Deployment", "name": "user-service"},
        "system_level": "Operating System", "fault_type": "Network/Storage Issue",
        "confidence": 0.9, "evidence": [], "gaps": [],
    }
    monkeypatch.setattr(runner, "Orchestrator", lambda results_dir: orch)
    monkeypatch.setattr(runner, "load_roles", lambda classification: [])
    monkeypatch.setattr(runner, "_collect_services", lambda *args, **kwargs: {})
    monkeypatch.setattr(runner, "_cleanup", lambda *args, **kwargs: None)

    async def fake_diagnose(*args, **kwargs):
        assert kwargs["root_cause_count"] == 1
        return {
            "prediction": prediction, "workspace": {"candidates": [prediction]},
            "rounds": [{"tool_calls": 2}], "team_selection": {"method": "fake"},
        }

    monkeypatch.setattr(runner, "diagnose", fake_diagnose)
    result = asyncio.run(runner.run_ours_problem(
        episode.problem_id, tmp_path, FakeLLM(), ExperimentConfig(use_memory=False),
        None, "channels", 1, "no_memory", episode=episode,
    ))

    assert result["success"] is True
    assert result["system_level_correct"] is True
    assert result["fault_type_correct"] is True
    assert result["component_correct"] is True
    assert result["pair_at_1"] is True
    assert result["ground_truth"] == episode.ground_truth
    saved = json.loads((tmp_path / "result.json").read_text(encoding="utf-8"))
    assert saved["success"] is True


def test_paired_runner_uses_requested_method_arguments():
    from scenario_augmentation.dynamic_single.run_paired import method_arguments

    ours = method_arguments("ours")
    vanilla = method_arguments("vanilla_mas")
    assert ours[ours.index("--max-team-size") + 1] == "3"
    assert vanilla[vanilla.index("--max-team-size") + 1] == "4"
    for arguments in (ours, vanilla):
        assert arguments[arguments.index("--classification") + 1] == "observability"
        assert "--v2" not in arguments
    assert "--scan-rules" in ours
    assert "--scan-rules" not in vanilla


def test_paired_runner_finds_nested_episode_summary(tmp_path):
    from scenario_augmentation.dynamic_single.run_paired import latest_summary

    nested = tmp_path / "episode" / "stamp" / "summary.json"
    nested.parent.mkdir(parents=True)
    nested.write_text('{"runs": 1}', encoding="utf-8")
    assert latest_summary(tmp_path) == nested


def test_constructed_cases_have_observability_expert_demand_transfers():
    from paper_experiments.common import load_roles

    roles = {role.id for role in load_roles("observability")}
    rows = []
    for path in (build_cases.NATIVE_PLAN, build_cases.CHAOS_PLAN):
        rows.extend(yaml.safe_load(path.read_text(encoding="utf-8"))["episodes"])
    assert len(rows) == 26
    for row in rows:
        design = row["dynamic_design"]
        initial = set(design["initial_experts"])
        required = set(design["required_activations"])
        assert initial == {"logs_expert", "traces_topology_expert"}
        assert required and not initial & required
        assert initial | required <= roles
