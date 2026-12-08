import asyncio
import json
from types import SimpleNamespace
from unittest.mock import Mock

from paper_experiments import runner
from paper_experiments.common import ExperimentConfig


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
