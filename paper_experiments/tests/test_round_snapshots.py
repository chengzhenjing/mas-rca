import asyncio
import json
from types import SimpleNamespace

import pytest

import paper_experiments.common as common
import paper_experiments.runner as runner
from paper_experiments.common import ExperimentConfig, Role, TrackedLLM, config_for
from paper_experiments.core import diagnose, stop_or_adjust


NAMESPACE = "ns"
ROLE = Role("k8s", "Kubernetes")


def candidate(confidence=0.95):
    return {
        "component": {"namespace": NAMESPACE, "kind": "Deployment", "name": "user-service"},
        "system_level": "Virtualization", "fault_type": "Operation Error",
        "confidence": confidence, "evidence": [], "gaps": [],
    }


def test_force_rounds_suppresses_threshold_and_low_gain_early_stops():
    workspace = {"candidates": [{**candidate(), "id": "c1"}]}
    previous = dict(workspace["candidates"][0])
    for config in (
        ExperimentConfig(stop_rule="threshold", max_rounds=3, force_rounds=True),
        ExperimentConfig(max_rounds=3, force_rounds=True),
    ):
        decision, _, _ = asyncio.run(stop_or_adjust(
            workspace, [ROLE], [ROLE], 2, SimpleNamespace(), config, previous, 1,
        ))
        assert decision["action"] == "adjust"
        assert decision["early_stop_suppressed"] is True


def test_forced_diagnosis_saves_three_immutable_round_answers_and_callbacks():
    class RoundLLM:
        async def json(self, stage, messages, **kwargs):
            if stage == "team_selection":
                return {"roles": ["k8s"]}
            if stage == "workspace_assessment":
                return {"scores": [{"candidate_id": "c1", "confidence": 0.95, "reason": "observed"}]}
            raise AssertionError(stage)

        async def complete(self, stage, messages, **kwargs):
            return SimpleNamespace(content=json.dumps({"candidates": [candidate()]}), tool_calls=None)

    saved = []
    outcome = asyncio.run(diagnose(
        "diagnose", NAMESPACE, SimpleNamespace(tools=[]), [ROLE], RoundLLM(),
        ExperimentConfig(
            max_rounds=3, max_steps=2, use_memory=False, calibration=False,
            adjudication=False, stop_rule="threshold", force_rounds=True,
        ),
        round_callback=saved.append,
    ))
    assert len(outcome["rounds"]) == len(saved) == 3
    assert [item["round"] for item in saved] == [1, 2, 3]
    assert [item["answer"]["confidence"] for item in outcome["rounds"]] == [0.95, 0.95, 0.95]
    assert outcome["rounds"][-1]["decision"] == {
        "action": "stop", "forced": True, "reason": "round budget exhausted",
    }
    outcome["rounds"][0]["answer"]["confidence"] = 0.0
    assert saved[0]["answer"]["confidence"] == 0.95


def test_stop_adjust_failure_still_saves_the_completed_round_answer():
    class TimeoutLLM:
        async def json(self, stage, messages, **kwargs):
            if stage == "team_selection":
                return {"roles": ["k8s"]}
            if stage == "workspace_assessment":
                return {"scores": [{"candidate_id": "c1", "confidence": 0.95, "reason": "observed"}]}
            if stage == "stop_adjust":
                raise TimeoutError("synthetic decision timeout")
            raise AssertionError(stage)

        async def complete(self, stage, messages, **kwargs):
            item = candidate()
            item["gaps"] = [{
                "missing_observation": "deployment configuration", "tool": "exec_shell",
                "args": ["kubectl get deploy user-service"], "decision_impact": "confirm root cause",
            }]
            return SimpleNamespace(content=json.dumps({"candidates": [item]}), tool_calls=None)

    saved = []
    with pytest.raises(TimeoutError, match="synthetic decision timeout"):
        asyncio.run(diagnose(
            "diagnose", NAMESPACE,
            SimpleNamespace(
                tools=[{"type": "function", "function": {"name": "exec_shell"}}],
                parameters_from_args=lambda tool, args: {"command": args[0]},
            ),
            [ROLE], TimeoutLLM(),
            ExperimentConfig(
                max_rounds=3, max_steps=2, use_memory=False, calibration=False,
                adjudication=False, force_rounds=True,
            ),
            round_callback=saved.append,
        ))
    assert len(saved) == 1
    assert saved[0]["answer"]["confidence"] == 0.95
    assert saved[0]["decision"]["action"] == "error"
    assert "synthetic decision timeout" in saved[0]["decision"]["error"]


def test_failed_run_preserves_partial_round_answers(monkeypatch, tmp_path):
    class FakeOrchestrator:
        def __init__(self, results_dir):
            self.action_backend = object()
            self.session = SimpleNamespace(
                problem=SimpleNamespace(namespace=NAMESPACE, app=SimpleNamespace(name="app")),
                start=lambda: None,
            )

        def register_agent(self, agent, name):
            pass

        def init_problem(self, problem_id, **options):
            return "description", "instructions", []

    async def fail_after_one_round(*args, **kwargs):
        kwargs["round_callback"]({
            "round": 1, "team": ["k8s"], "answer": candidate(),
            "root_cause_answers": [], "decision": {"action": "adjust"}, "history_ids": [],
        })
        raise RuntimeError("synthetic round-two failure")

    llm = SimpleNamespace(provider="qwen", model="qwen3.8-flash", calls=[])
    monkeypatch.setattr(runner, "Orchestrator", FakeOrchestrator)
    monkeypatch.setattr(runner, "diagnose", fail_after_one_round)
    monkeypatch.setattr(runner, "_collect_services", lambda *args: {})
    monkeypatch.setattr(runner, "_cleanup", lambda *args, **kwargs: None)
    config = ExperimentConfig(max_rounds=3, max_steps=2, use_memory=False, force_rounds=True)
    with pytest.raises(RuntimeError, match="synthetic round-two failure"):
        asyncio.run(runner.run_ours_problem(
            "scale_pod_zero_social_net-analysis-1", tmp_path, llm, config,
            None, "system_layer", 1, "full",
        ))

    answers = json.loads((tmp_path / "round_answers.json").read_text())
    trace = json.loads((tmp_path / "trace.json").read_text())
    assert answers["complete"] is False
    assert answers["model"] == "qwen3.8-flash"
    assert len(answers["rounds"]) == 1
    assert answers["rounds"][0]["answer"]["confidence"] == 0.95
    assert "synthetic round-two failure" in answers["error"]
    assert trace["round_count"] == 1


def test_tracked_llm_model_override_does_not_change_env(monkeypatch):
    monkeypatch.setattr(common, "dotenv_values", lambda path: {
        "QWEN_API_KEY": "test-key", "QWEN_BASE_URL": "https://example.invalid/v1",
        "QWEN_MODEL": "env-model",
    })
    monkeypatch.setattr(common, "AsyncOpenAI", lambda **kwargs: object())
    llm = TrackedLLM.from_env("qwen", model="qwen3.8-max")
    assert llm.model == "qwen3.8-max"


def test_tracked_llm_environment_overrides_dotenv_credentials(monkeypatch):
    monkeypatch.setattr(common, "dotenv_values", lambda path: {
        "QWEN_API_KEY": "file-key", "QWEN_BASE_URL": "https://file.invalid/v1",
        "QWEN_MODEL": "file-model",
    })
    monkeypatch.setenv("QWEN_API_KEY", "environment-key")
    monkeypatch.setenv("QWEN_BASE_URL", "https://environment.invalid/v1")
    monkeypatch.setenv("QWEN_MODEL", "environment-model")
    captured = {}
    monkeypatch.setattr(common, "AsyncOpenAI", lambda **kwargs: captured.update(kwargs) or object())

    llm = TrackedLLM.from_env("qwen")

    assert llm.model == "environment-model"
    assert captured["api_key"] == "environment-key"
    assert captured["base_url"] == "https://environment.invalid/v1"


def test_run_batch_result_and_summary_keep_requested_model(monkeypatch, tmp_path):
    class BatchLLM:
        provider = "qwen"
        model = "qwen3.8-max"
        reasoning_effort = None

        async def close(self):
            pass

    llm = BatchLLM()

    def fake_from_env(cls, provider, reasoning_effort=None, model=None):
        assert model == "qwen3.8-max"
        return llm

    async def fake_run(problem_id, folder, llm, config, *args, **kwargs):
        return {"problem_id": problem_id, "model": llm.model, "success": True, "error": None}

    monkeypatch.setattr(runner.TrackedLLM, "from_env", classmethod(fake_from_env))
    monkeypatch.setattr(runner, "run_ours_problem", fake_run)
    _, summary = asyncio.run(runner.run_batch(
        "ours", ["scale_pod_zero_social_net-analysis-1"], model="qwen3.8-max",
        config=ExperimentConfig(max_steps=2, use_memory=False), output_root=tmp_path,
    ))
    assert summary["model"] == "qwen3.8-max"
    assert summary["rows"][0]["model"] == "qwen3.8-max"
