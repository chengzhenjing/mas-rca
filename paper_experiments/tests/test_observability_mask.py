from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from aiopslab.orchestrator.action_backend import NativeActionBackend


class Actions:
    @staticmethod
    def exec_shell(command: str, timeout: int = 30):
        return command

    @staticmethod
    def get_logs(namespace: str, service: str):
        return f"{namespace}/{service}"

    @staticmethod
    def get_metrics(namespace: str, duration: int):
        return f"{namespace}/{duration}"

    @staticmethod
    def read_metrics(file_path: str):
        return file_path

    @staticmethod
    def get_traces(namespace: str, duration: int):
        return f"{namespace}/{duration}"

    @staticmethod
    def read_traces(file_path: str):
        return file_path

    @staticmethod
    def submit(analysis: dict):
        return analysis


def problem():
    available = {
        "exec_shell": "Execute shell",
        "get_logs": "Get logs",
        "get_metrics": "Get metrics",
        "read_metrics": "Read metrics",
        "get_traces": "Get traces",
        "read_traces": "Read traces",
        "submit": "Submit",
    }
    return SimpleNamespace(
        actions=Actions(),
        get_available_actions=lambda: available,
        perform_action=Mock(),
    )


def test_no_trace_hides_and_rejects_only_trace_actions():
    native = problem()
    backend = NativeActionBackend(
        native, masked_actions=["get_traces", "read_traces"],
    )

    assert backend.masked_actions == ["get_traces", "read_traces"]
    assert {tool["function"]["name"] for tool in backend.tools} == {
        "exec_shell", "get_logs", "get_metrics", "read_metrics",
    }
    with pytest.raises(ValueError, match="Unknown native action: get_traces"):
        backend.perform("get_traces", "ns", 5)
    with pytest.raises(ValueError, match="Unknown native action: read_traces"):
        backend.perform("read_traces", "traces.csv")
    native.perform_action.assert_not_called()


def test_full_observability_and_unknown_mask_validation():
    native = problem()
    backend = NativeActionBackend(native, masked_actions=[])
    assert {"get_traces", "read_traces"}.issubset(backend.actions)

    with pytest.raises(ValueError, match="unregistered"):
        NativeActionBackend(native, masked_actions=["not_registered"])
