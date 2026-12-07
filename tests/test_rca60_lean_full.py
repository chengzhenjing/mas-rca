import asyncio
import json
from unittest.mock import AsyncMock

from paper_experiments.common import ExperimentConfig, Role
from paper_experiments.core import CachedToolBackend, stop_or_adjust


def test_compact_json_keeps_evidence_and_summarizes_truncated_outputs():
    output = json.dumps({"port": 8080, "events": ["ready"] * 80})
    backend = AsyncMock()
    backend.execute.return_value = output

    async def collect():
        optimized = CachedToolBackend(backend, 4096, compact_json=True)
        truncated = CachedToolBackend(backend, 256, compact_json=True)
        standard = CachedToolBackend(backend, 4096)
        return [await item.execute_record("inspect_runtime", {"service": "frontend"})
                for item in (optimized, truncated, standard)]

    optimized, truncated, standard = asyncio.run(collect())
    assert optimized["output"] == optimized["prompt_output"] == standard["output"] == output
    assert optimized["structured_summary"] is None
    assert truncated["structured_summary"] and truncated["output"] == output
    assert truncated["prompt_output"] != output and standard["structured_summary"]


def test_lean_full_only_stops_at_three_with_a_stable_supported_lead():
    def candidate(name, confidence):
        return {
            "id": name, "component": {"namespace": "rca60-test", "kind": "Deployment", "name": name},
            "system_level": "Application", "fault_type": "Misconfiguration", "confidence": confidence,
            "evidence": [{"id": "ev_1", "relation": "SUPPORTS"}], "gaps": [],
        }

    team = [Role("config_expert", "Inspect deployment configuration")]
    llm = AsyncMock()
    lead, second = candidate("payment", 0.90), candidate("checkout", 0.70)

    async def decide(previous, *, second_candidate=second, forced=False, round_num=3):
        workspace = {"candidates": [lead, second_candidate]}
        config = ExperimentConfig(lean_full=True, force_rounds=forced)
        return (await stop_or_adjust(workspace, team, team, round_num, llm, config, previous, 0))[0]

    early = asyncio.run(decide(lead))
    assert early["action"] == "stop" and "lead_margin" in early
    for decision in (
        asyncio.run(decide(second)), asyncio.run(decide(lead, second_candidate=candidate("checkout", 0.85))),
        asyncio.run(decide(lead, forced=True)), asyncio.run(decide(lead, round_num=2)),
    ):
        assert "lead_margin" not in decision
