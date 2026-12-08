import asyncio
import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from aiopslab.orchestrator import orchestrator
from aiopslab.orchestrator.action_backend import NativeActionBackend
from paper_experiments.common import ExperimentConfig, Role
from paper_experiments.core import run_expert
from paper_experiments.runner import _cleanup


@pytest.mark.parametrize("options, expected_collector_deploys", [({}, 1), ({"deploy_prometheus": False}, 0)])
def test_orchestrator_can_skip_a_collector_unused_by_the_scenario(monkeypatch, options, expected_collector_deploys):
    prometheus = Mock()
    monkeypatch.setattr(orchestrator, "Prometheus", prometheus)
    monkeypatch.setattr(orchestrator, "Session", Mock())
    monkeypatch.setattr(orchestrator, "NativeActionBackend", Mock())
    monkeypatch.setattr(orchestrator, "config", {"storage_class": "local-path"})
    orch = orchestrator.Orchestrator.__new__(orchestrator.Orchestrator)
    orch.results_dir = None
    orch.agent_name = "baseline"
    orch.probs = Mock()
    orch.probs.get_problem_deployment.return_value = "k8s"
    problem = orch.probs.get_problem_instance.return_value
    start = Mock()

    orch.init_problem("case", start_scenario=start, **options)

    assert prometheus.return_value.deploy.call_count == expected_collector_deploys
    problem.app.deploy.assert_called_once()
    start.assert_called_once_with(problem)


def test_cleanup_does_not_recover_a_fault_before_app_deployment():
    problem = Mock()
    orch = SimpleNamespace(session=SimpleNamespace(problem=problem), native_fault_started=False)

    _cleanup(orch)

    problem.app.cleanup.assert_called_once()
    problem.recover_fault.assert_not_called()


class Actions:
    @staticmethod
    def get_logs(namespace: str, service: str):
        return "connection refused"

    @staticmethod
    def get_metrics(namespace: str, duration: int = 5):
        return "metrics_output/run1"

    @staticmethod
    def read_metrics(file_path: str):
        return "metric,value\nready,0"

    @staticmethod
    def get_traces(namespace: str, duration: int = 5):
        return "trace_output/traces_1.csv"

    @staticmethod
    def read_traces(file_path: str):
        return "trace_id,status\nabc,error"

    @staticmethod
    def exec_shell(command: str, timeout: int = 30):
        return "traces_1.csv"

    @staticmethod
    def submit(analysis: dict):
        return "submitted"


def native_backend():
    actions = {
        name: name.replace("_", " ")
        for name in (
            "get_logs", "get_metrics", "read_metrics", "get_traces",
            "read_traces", "exec_shell", "submit",
        )
    }
    problem = SimpleNamespace(
        actions=Actions(),
        get_available_actions=lambda: actions,
    )
    problem.perform_action = Mock(
        side_effect=lambda name, *args, **kwargs: getattr(problem.actions, name)(*args, **kwargs)
    )
    return NativeActionBackend(problem)


def test_native_observability_catalog_and_typed_dispatch():
    backend = native_backend()
    schemas = {item["function"]["name"]: item["function"] for item in backend.tools}
    assert set(schemas) == {
        "get_logs", "get_metrics", "read_metrics", "get_traces", "read_traces", "exec_shell"
    }
    assert schemas["get_metrics"]["parameters"]["properties"]["duration"]["type"] == "integer"
    assert schemas["get_metrics"]["parameters"]["properties"]["duration"]["default"] == 5
    assert backend.parameters_from_args("get_traces", ["test-social-network", "3"]) == {
        "namespace": "test-social-network", "duration": 3
    }
    output = asyncio.run(backend.execute("get_metrics", {"namespace": "ns", "duration": 3}))
    assert output == "metrics_output/run1"
    backend.problem.perform_action.assert_called_once_with("get_metrics", namespace="ns", duration=3)


def test_read_only_native_observations_use_worker_kubectl(monkeypatch):
    run = Mock(return_value=SimpleNamespace(stdout="pods"))
    monkeypatch.setattr("aiopslab.orchestrator.action_backend.subprocess.run", run)
    backend = native_backend()
    backend.problem.namespace = "incident"
    backend.read_only = True
    assert backend.perform("exec_shell", "kubectl -n incident get pods -o wide") == "pods"
    assert run.call_args.args[0] == [
        "kubectl", "--request-timeout=20s", "get", "pods", "-o", "wide", "-n", "incident",
    ]
    with pytest.raises(ValueError):
        backend.perform("exec_shell", "kubectl delete pods")
    with pytest.raises(ValueError):
        backend.perform("exec_shell", "kubectl get pods --server https://example.invalid")
    with pytest.raises(ValueError):
        backend.perform("get_logs", "unrelated", "pod")
    with pytest.raises(ValueError):
        backend.perform("read_traces", "/tmp/unrelated.csv")
    run.assert_called_once()
    backend.problem.perform_action.assert_not_called()


class Message:
    content = json.dumps({
        "candidates": [{
            "component": {"namespace": "ns", "kind": "Deployment", "name": "geo"},
            "system_level": "Application",
            "fault_type": "Misconfiguration",
            "confidence": 0.2,
            "evidence": [],
            "gaps": [],
        }]
    })
    tool_calls = None

    def model_dump(self, exclude_none=True):
        return {"role": "assistant", "content": self.content}


class CapturingLLM:
    messages = None

    async def complete(self, stage, messages, **kwargs):
        self.messages = messages
        return Message()


def test_expert_prompt_teaches_native_metric_and_trace_workflow():
    llm = CapturingLLM()
    result = asyncio.run(run_expert(
        Role("observability", "日志、指标和追踪"),
        "诊断事故",
        "ns",
        native_backend(),
        llm,
        ExperimentConfig(max_rounds=1, max_steps=1),
    ))
    prompt = llm.messages[0]["content"]
    assert "get_metrics(namespace, duration)" in prompt
    assert "get_traces(namespace, duration)" in prompt
    assert "read_metrics(file_path)" in prompt
    assert "read_traces(file_path)" in prompt
    assert "duration以分钟为单位" in prompt
    assert "不得猜测文件名" in prompt
    assert result["candidates"][0]["component"]["name"] == "geo"


def test_scoped_expert_prompt_routes_gaps_by_evidence_semantics():
    llm = CapturingLLM()
    asyncio.run(run_expert(
        Role("metrics_resource_expert", "资源指标"),
        "诊断事故",
        "ns",
        native_backend(),
        llm,
        ExperimentConfig(max_rounds=1, max_steps=1),
        allowed_tools={"inspect_usage"},
        gap_tool_catalog={
            "metrics_resource_expert": {"inspect_usage"},
            "config_expert": {"inspect_config"},
            "logs_expert": {"inspect_logs"},
        },
    ))
    prompt = llm.messages[0]["content"]
    assert '"inspect_config": "config_expert"' in prompt
    assert '"inspect_logs": "logs_expert"' in prompt
    assert "声明配置用inspect_config" in prompt
    assert "应用日志用inspect_logs" in prompt
    assert "不得因为提出缺口的角色只有inspect_usage" in prompt
