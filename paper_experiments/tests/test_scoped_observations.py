"""Regression tests for the public/private boundary and live evidence dispatch."""

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from aiopslab.orchestrator.action_backend import NativeActionBackend
from aiopslab.orchestrator.actions.analysis import AnalysisActions
from aiopslab.utils.actions import get_actions
from paper_experiments import runner
from paper_experiments.common import config_for, vanilla_config_for
from paper_experiments.tests.test_dynamic_single import FakeLLM, FakeOrchestrator, FakeSingleEpisode
from scenario_augmentation.dynamic_single.investigations import PROTOCOL
from scenario_augmentation.dynamic_single.observations import ObservationBackend

TICKET = {
    "protocol": PROTOCOL,
    "intake": "Requests fail at the reporting service.",
    "services": ["compose-post-service", "text-service"],
    "reporting_service": "compose-post-service",
}


def native_backend():
    host = SimpleNamespace(actions=AnalysisActions(), get_available_actions=lambda: get_actions(task="analysis"))
    return NativeActionBackend(host)


def test_read_permissions_and_gap_parameter_order(tmp_path):
    backend = native_backend()
    observed = ObservationBackend(backend, "test-social-network", TICKET)
    with pytest.raises(ValueError):
        observed.parameters_from_args("inspect_config", ["other", "deployment"])
    assert observed.parameters_from_args("probe_peer", ["text-service", "dns", "compose-post-service"]) == {
        "service": "text-service", "view": "dns", "peer": "compose-post-service",
    }
    exported = tmp_path / "traces.csv"
    exported.write_text("example\n")
    backend.execute = AsyncMock(side_effect=[f"Traces data exported to: {exported}", "example"])
    async def run():
        with pytest.raises(ValueError):
            await observed.execute("read_traces", {"file_path": str(exported)})
        with pytest.raises(ValueError):
            await observed.execute("exec_shell", {"command": "anything"})
        await observed.execute("get_traces", {"namespace": "test-social-network"})
        assert await observed.execute("read_traces", {"file_path": str(exported)}) == "example"
        with pytest.raises(ValueError):
            await observed.execute("read_metrics", {"file_path": str(exported)})
    asyncio.run(run())


def test_reconciled_network_view_excludes_injector_metadata():
    observed = ObservationBackend(native_backend(), "test-social-network", TICKET)
    pod = {"metadata": {"name": "text-a"}, "spec": {"containers": [{"name": "text"}]}, "status": {"phase": "Running"}}
    observed._pods = AsyncMock(return_value=[pod])
    resource = {"metadata": {"generation": 2}, "spec": {"tcs": [{"type": "netem", "source": "private-id",
                "loss": {"loss": "40"}}]}, "status": {"observedGeneration": 1}}
    observed._kubectl = AsyncMock(return_value=json.dumps(resource))
    async def read():
        return await observed.execute("inspect_runtime", {"service": "text-service", "view": "network"})
    with pytest.raises(ValueError, match="reconciliation"):
        asyncio.run(read())
    resource["status"]["observedGeneration"] = 2
    observed._kubectl.return_value = json.dumps(resource)
    output = asyncio.run(read())
    assert "40" in output and "private-id" not in output


@pytest.mark.parametrize("method", ["ours", "vanilla_mas"])
def test_runner_uses_same_ticket_and_role_sources_for_both_methods(method, tmp_path, monkeypatch):
    orch = FakeOrchestrator()
    orch.action_backend = native_backend()
    orch.action_backend.perform = Mock()
    orch.action_backend.execute = AsyncMock(return_value='{"items": []}')
    monkeypatch.setattr(runner, "Orchestrator", lambda results_dir: orch)
    monkeypatch.setattr(runner, "_cleanup", lambda *args, **kwargs: None)
    monkeypatch.setattr(runner, "_collect_services", lambda *args, **kwargs: {})
    episode = FakeSingleEpisode()
    episode.row = {**episode.row, "incident_ticket": TICKET,
                   "dynamic_design": {"decisive_evidence": "private probe"}}
    episode.report = {"events": {"injection_started": "2026-11-28T00:00:00Z"}}
    async def diagnose(task, namespace, backend, roles, llm, config, *args, **kwargs):
        assert backend.scoped_observations and not config.broadcast_scan and not config.scan_signature_rules
        assert "报障端日志采样" in task and "instructions" not in task
        assert episode.row["dynamic_design"]["decisive_evidence"] not in task
        assert dict((r.id, r.tools) for r in roles)["config_expert"] == ("inspect_config",)
        assert config.dynamic_team == (method == "ours")
        return {"prediction": episode.ground_truth, "workspace": {}, "team_selection": {},
                "rounds": [{"tool_calls": 0}], "inter_round_context": {}, "expert_proposals": [], "votes": []}
    monkeypatch.setattr(runner, "diagnose" if method == "ours" else "diagnose_vanilla", diagnose)
    result = asyncio.run(runner.run_ours_problem(
        episode.problem_id, tmp_path, FakeLLM(), (config_for(use_memory=False, scan_rules=True) if method == "ours" else vanilla_config_for()), None, "observability", 1, "test", method=method, episode=episode))
    assert result["observation_protocol"] == PROTOCOL
    assert result["augmentation"]["opening_observation"]["status"] == "unavailable"
    assert json.loads((tmp_path / "trace.json").read_text())["observation_protocol"] == PROTOCOL


def test_cli_uses_rca60_when_no_case_plan_is_supplied(monkeypatch):
    import sys
    from paper_experiments import run

    archive = Path(__file__).resolve().parents[2] / "experiment_archive/rca60_current_60/cases.json"
    row = json.loads(archive.read_text(encoding="utf-8"))["cases"][0]
    summary = {"completed": 1, "runs": 1, "success_rate": 1., "errors": 0}
    batch = AsyncMock(return_value=("test", summary))
    monkeypatch.setattr(run, "run_batch", batch)
    monkeypatch.setattr(sys, "argv", ["run", "--method", "ours", "--episode-id", row["episode_id"]])
    asyncio.run(run.main())
    assert batch.await_args.kwargs["classification"] == "observability"
    assert batch.await_args.kwargs["episode"].row["incident_ticket"]["protocol"] == "rca60_controlled_v1"
