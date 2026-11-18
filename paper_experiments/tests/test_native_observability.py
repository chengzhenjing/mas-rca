import asyncio
import json
from types import SimpleNamespace
from unittest.mock import Mock

from aiopslab.orchestrator.action_backend import NativeActionBackend
from paper_experiments.common import ExperimentConfig, Role
from paper_experiments.core import run_expert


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
