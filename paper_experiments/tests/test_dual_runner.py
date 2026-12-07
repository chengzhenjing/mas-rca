import asyncio
import json
from types import SimpleNamespace
from unittest.mock import Mock

from paper_experiments import runner
from paper_experiments.common import ExperimentConfig


def root(name, fault_type):
    return {
        "component": {"namespace": "ns", "kind": "Deployment", "name": name},
        "system_level": "Virtualization", "fault_type": fault_type,
        "confidence": 0.8, "evidence": [], "gaps": [],
    }


class FakeLLM:
    provider = "qwen"
    model = "fake-model"
    temperature = 0.0

    def __init__(self):
        self.calls = []

    def totals(self):
        return {"llm_calls": 1, "in_tokens": 10, "out_tokens": 5, "reasoning_tokens": 0}


class FakeSession:
    def __init__(self, problem):
        self.problem = problem
        self.solution = None
        self.results = None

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


class FakeBackend:
    name = "fake"
    actions = {}

    def __init__(self):
        self.perform = Mock(side_effect=AssertionError("双故障不得调用原生 submit"))


class FakeOrchestrator:
    def __init__(self):
        self.problem = SimpleNamespace(
            namespace="ns",
            app=SimpleNamespace(name="app"),
            eval=Mock(side_effect=AssertionError("双故障不得调用原生 eval")),
        )
        self.session = FakeSession(self.problem)
        self.action_backend = FakeBackend()

    def register_agent(self, agent, name):
        pass

    def init_problem(self, problem_id, **options):
        return "description", "instructions", {}


class FakeEpisode:
    problem_id = "parallel-primary"
    base_id = "parallel-primary"
    pair_id = "parallel-pair--r001"
    root_cause_count = 2
    row = {"episode_id": "parallel-pair--r001", "repeat": 1}
    report = {"episode_id": "parallel-pair--r001"}

    def __init__(self):
        self.ground_truth = {"root_causes": [
            root("a-service", "Operation Error"),
            root("b-service", "Misconfiguration"),
        ]}
        self.finished = False

    def start(self):
        pass

    def finish(self):
        self.finished = True

    def abort(self):
        pass


def test_dual_runner_submits_two_labels_without_native_single_fault_eval(monkeypatch, tmp_path):
    orch = FakeOrchestrator()
    episode = FakeEpisode()
    roots = episode.ground_truth["root_causes"]
    monkeypatch.setattr(runner, "Orchestrator", lambda results_dir: orch)
    monkeypatch.setattr(runner, "load_roles", lambda classification: [])
    monkeypatch.setattr(runner, "_collect_services", lambda *args, **kwargs: {})
    monkeypatch.setattr(runner, "_cleanup", lambda *args, **kwargs: None)

    async def fake_diagnose(*args, **kwargs):
        assert kwargs["root_cause_count"] == 2
        return {
            "prediction": roots[0], "root_causes": roots, "workspace": {"candidates": roots},
            "rounds": [{"tool_calls": 3}], "team_selection": {"method": "fake"},
            "adjudication": {"method": "fake"},
        }

    monkeypatch.setattr(runner, "diagnose", fake_diagnose)
    result = asyncio.run(runner.run_ours_problem(
        episode.problem_id, tmp_path, FakeLLM(), ExperimentConfig(use_memory=False),
        None, "system_layer", 1, "full", episode=episode,
    ))

    assert len(result["prediction"]["root_causes"]) == 2
    assert result["success"] is True
    assert result["root_cause_exact_set"] is True
    assert result["root_cause_f1"] == 1
    assert result["rca_succ_stratus"] is None
    assert result["pair_at_1"] is None
    assert result["TTA"] == 12.5
    assert result["tool_calls"] == 3
    assert orch.session.solution == result["prediction"]
    orch.action_backend.perform.assert_not_called()
    orch.problem.eval.assert_not_called()
    assert episode.finished is True
    saved = json.loads((tmp_path / "result.json").read_text(encoding="utf-8"))
    assert saved["prediction"] == result["prediction"]
    assert saved["temperature"] == 0.0
    trace = json.loads((tmp_path / "trace.json").read_text(encoding="utf-8"))
    assert len(trace["root_causes"]) == 2
