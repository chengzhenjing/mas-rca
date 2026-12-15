import asyncio
from dataclasses import replace
import json
import sys
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from paper_experiments.common import ROOT, ExperimentConfig, Role, config_for
from paper_experiments.core import (
    MemoryStore, _expert_workspace_prompt, assess_workspace, build_workspace, calibrate_workspace, candidate_key, diagnose,
    ranked, select_team, stop_or_adjust,
)
from paper_experiments.runner import _cleanup, make_result, write_summary


def candidate(name="user-service", confidence=0.6):
    return {
        "component": {"namespace": "ns", "kind": "Deployment", "name": name},
        "system_level": "Virtualization", "fault_type": "Operation Error",
        "confidence": confidence, "evidence": [], "gaps": [],
    }


def test_ablations_change_only_the_named_component():
    full = config_for("full", max_rounds=4, max_steps=5)
    static_initial = config_for(
        "static_initial", max_rounds=4, max_steps=5, initial_team=("k8s",),
    )
    assert static_initial == replace(full, freeze_team=True, initial_team=("k8s",))
    assert static_initial.initial_team == ("k8s",)
    assert full.max_rounds == 4 and full.max_steps == 5
    assert full.max_team_size == 3
    assert config_for("full", max_team_size=5).max_team_size == 5
    with pytest.raises(ValueError, match="max_team_size"):
        config_for("full", max_team_size=0)


def test_static_team_randomly_samples_three_reproducibly_without_llm():
    roles = [Role(f"role-{index}", f"Expert {index}") for index in range(6)]
    llm = FakeLLM()
    config = ExperimentConfig(max_rounds=1, max_steps=2, dynamic_team=False)

    first, selection = asyncio.run(select_team(
        roles, "task", [], llm, config, random_seed="0:case-a:1",
    ))
    second, _ = asyncio.run(select_team(
        roles, "task", [], llm, config, random_seed="0:case-a:1",
    ))

    assert len(first) == 3
    assert first == second
    assert len({role.id for role in first}) == 3
    assert selection == {
        "method": "static_random", "roles": [role.id for role in first],
        "random_seed": "0:case-a:1", "max_team_size": 3,
        "freeze_after_selection": True,
    }
    assert "team_selection" not in llm.stages


def test_frozen_full_ignores_later_team_adjustment_requests():
    item = candidate()
    item.update(id="c1", confidence=0.7, gaps=[{
        "id": "c1:g1", "missing_observation": "more", "tool": "exec_shell",
        "args": ["kubectl get pods"], "decision_impact": "discriminate", "agents": ["k8s"],
    }])

    class AdjustLLM:
        async def json(self, stage, messages, **kwargs):
            assert stage == "stop_adjust"
            return {
                "p_close": 0.9, "delta_p": 0.9, "add_roles": ["other"],
                "remove_roles": ["k8s"], "focus_gap_id": None, "focus_owner": "other",
                "reason": "request a change",
            }

    team = [Role("k8s", "Kubernetes")]
    _, next_team, focus = asyncio.run(stop_or_adjust(
        {"candidates": [item]}, team,
        [team[0], Role("other", "Other")], 1, AdjustLLM(),
        config_for("static_initial", max_rounds=3), None, 0,
    ))
    assert next_team == team
    assert focus["owner"] == "k8s"


def test_static_initial_uses_paired_opening_team_without_reselection():
    llm = FakeLLM()
    outcome = asyncio.run(diagnose(
        "diagnose", "ns", Backend(), [Role("k8s", "Kubernetes"), Role("other", "Other")], llm,
        config_for(
            "static_initial", max_rounds=1, max_steps=2, initial_team=("k8s",),
        ),
    ))

    assert outcome["team_selection"] == {
        "method": "paired_full_initial", "roles": ["k8s"], "max_team_size": 3,
        "freeze_after_selection": True,
    }
    assert outcome["rounds"][0]["team"] == ["k8s"]
    assert "team_selection" not in llm.stages


def test_static_initial_ignores_later_team_adjustment_requests():
    item = candidate()
    item.update(id="c1", confidence=0.7, gaps=[{
        "id": "c1:g1", "missing_observation": "more", "tool": "exec_shell",
        "args": ["kubectl get pods"], "decision_impact": "discriminate", "agents": ["k8s"],
    }])

    class AdjustLLM:
        async def json(self, stage, messages, **kwargs):
            assert stage == "stop_adjust"
            return {
                "p_close": 0.9, "delta_p": 0.9, "add_roles": ["other"],
                "remove_roles": ["k8s"], "focus_gap_id": None, "focus_owner": "other",
                "reason": "request a change",
            }

    team = [Role("k8s", "Kubernetes")]
    decision, next_team, focus = asyncio.run(stop_or_adjust(
        {"candidates": [item]}, team,
        [team[0], Role("other", "Other")], 1, AdjustLLM(),
        config_for("static_initial", max_rounds=3, initial_team=("k8s",)), None, 0,
    ))
    assert next_team == team
    assert focus["owner"] == "k8s"
    assert decision["focus_owner"] == "k8s"
    assert decision["team_frozen"] is True
    assert decision["requested_add_roles"] == []
    assert decision["add_roles"] == [] and decision["remove_roles"] == []


def test_full_pair_cli_shares_opening_memory_and_dual_sweep(monkeypatch, tmp_path):
    from paper_experiments import run

    design = ROOT / "experiment_archive/rca60_dual_60/cases.json"
    case = json.loads(design.read_text(encoding="utf-8"))["episodes"][0]["episode_id"]
    batch = AsyncMock(return_value=(tmp_path, {"completed": 1, "runs": 1, "success_rate": 1., "errors": 0}))
    monkeypatch.setattr(run, "run_batch", batch)
    conditions = []
    for ablation in ("full", "static_initial"):
        monkeypatch.setattr(sys, "argv", [
            "run", "--method", "ours", "--episode-id", case, "--plan", str(design), "--ablation", ablation,
            "--initial-team", "logs_expert", "config_expert", "traces_topology_expert",
            "--lean-full", "--memory-snapshot", str(tmp_path), "--online-memory",
        ])
        asyncio.run(run.main())
        conditions.append(batch.await_args.kwargs)
    full, frozen = conditions
    assert frozen["config"] == replace(full["config"], freeze_team=True)
    assert full["config"].lean_full and full["config"].dual_evidence_sweep
    assert all(condition["online_memory"] and condition["memory_snapshot"] == tmp_path for condition in conditions)


@pytest.mark.parametrize("ablation", ["vanilla_calibration", "vanilla_memory"])
def test_native_additive_cli_supports_online_memory(monkeypatch, tmp_path, ablation):
    from paper_experiments import run

    batch = AsyncMock(return_value=(tmp_path, {"completed": 1, "runs": 1, "success_rate": 1., "errors": 0}))
    monkeypatch.setattr(run, "run_batch", batch)
    monkeypatch.setattr(sys, "argv", [
        "run", "--method", "vanilla_mas", "--problem", "wrong_bin_usage-analysis-1", "--ablation", ablation,
        "--max-rounds", "4", "--memory-snapshot", str(tmp_path), "--online-memory",
    ])
    asyncio.run(run.main())
    options = batch.await_args.kwargs
    assert options["episode"] is None and options["online_memory"] and options["memory_snapshot"] == tmp_path
    assert options["config"].calibration == (ablation == "vanilla_calibration")
    assert options["config"].use_memory == (ablation == "vanilla_memory")


@pytest.mark.parametrize("variant", ["full", "static_initial"])
def test_full_budget_exhaustion_is_a_failed_diagnosis(variant):
    class NoProposal:
        def __init__(self):
            self.steps = 0

        async def complete(self, stage, messages, **kwargs):
            self.steps += 1
            return Message('{"candidates": []}')

    llm = NoProposal()
    outcome = asyncio.run(diagnose(
        "diagnose", "ns", Backend(), [Role("k8s", "Kubernetes")], llm,
        config_for(variant, initial_team=("k8s",), max_steps=6),
    ))
    assert llm.steps == 6
    assert outcome["prediction"] == {} and outcome["diagnosis_abstention"] == "no_valid_proposal"
    assert outcome["rounds"][0]["team"] == ["k8s"]


def test_prometheus_cleanup_warning_does_not_invalidate_diagnosis(capsys):
    class BrokenPrometheus:
        def teardown(self):
            raise RuntimeError("PVC deletion timed out")

    _cleanup(SimpleNamespace(session=None, prometheus=BrokenPrometheus()))

    output = capsys.readouterr().out
    assert "cleanup warning" in output
    assert "PVC deletion timed out" in output


def test_workspace_merges_same_root_cause_without_vote_scoring():
    first, second = candidate(), candidate(confidence=0.9)
    workspace = build_workspace({"a": {"candidates": [first]}, "b": {"candidates": [second]}})
    assert len(workspace["candidates"]) == 1
    merged = workspace["candidates"][0]
    assert merged["confidence"] is None
    assert merged["agents"] == ["a", "b"]
    assert [score["confidence"] for score in merged["raw_scores"]] == [0.6, 0.9]


def test_lean_expert_prompt_preserves_citable_evidence_and_gap_details():
    item = candidate()
    item.update(id="c1", agents=["k8s"], raw_scores=[{"confidence": 0.6}], evidence=[{
        "id": "ev_1", "relation": "SUPPORTS", "agents": ["k8s"],
    }], gaps=[{
        "id": "c1:g1", "tool": "inspect_runtime", "args": ["user-service", "endpoints"],
        "missing_observation": "ready endpoints", "decision_impact": "distinguish pod and service failure",
        "agents": ["k8s"],
    }])
    workspace = {"candidates": [item], "evidence": [{
        "id": "ev_1", "observation": "readyReplicas: 0", "source": {"tool": "inspect_config"},
    }]}
    compact = _expert_workspace_prompt(workspace, "k8s", None, compact=True)
    assert compact["evidence"] == [["ev_1", "inspect_config", "readyReplicas: 0"]]
    carried = compact["candidates"][0]
    assert carried["evidence"] == [["ev_1", "SUPPORTS", ["k8s"]]]
    assert carried["gaps"] == [["c1:g1", "inspect_runtime", ["user-service", "endpoints"],
                                 "ready endpoints", "distinguish pod and service failure", ["k8s"]]]
    assert "raw_scores" not in carried and workspace["candidates"][0]["raw_scores"] == [{"confidence": 0.6}]


class FakeRetriever:
    def __init__(self):
        self.kwargs = None

    def score(self, **kwargs):
        self.kwargs = kwargs
        return [
            {"symptom_similarity": 0.2, "observation_ids": [], "method": "rag_semantic_v1"},
            {"symptom_similarity": 0.9, "observation_ids": ["e1"], "method": "rag_semantic_v1"},
        ]


def test_memory_retrieval_reuses_semantic_rag_and_original_tiebreak_data(tmp_path):
    retriever = FakeRetriever()
    memory = MemoryStore(tmp_path, retriever=retriever)
    services = {"svc": {"version": "v1", "change_set": []}}
    base = {
        "context": {"application": "app", "namespace": "ns"}, "services": services,
        "schema_version": 2, "observed_evidence": {},
        "ground_truth": {"system_level": "Application", "fault_type": "Code Defect", "component": None},
    }
    memory.records = [
        {"id": "old", "round_id": "old", "recorded_at": "2026-01-01T00:00:00+00:00", **base},
        {"id": "new", "round_id": "new", "recorded_at": "2026-01-02T00:00:00+00:00", **base},
        {"id": "future", "round_id": "future", "recorded_at": "2026-02-01T00:00:00+00:00", **base},
    ]
    result = memory.retrieve(
        context=base["context"], services=services, before="2026-01-03T00:00:00+00:00",
        observations={"e1": {"value": "replicas: 0"}},
    )
    assert [item["id"] for item in result] == ["new", "old"]
    assert retriever.kwargs["observations"] == {"e1": {"value": "replicas: 0"}}
    assert len(retriever.kwargs["records"]) == 2
    assert result[0]["retrieval"]["matching_versions"] == ["svc"]


class Backend:
    tools = [{"type": "function", "function": {"name": "exec_shell", "parameters": {"type": "object"}}}]

    def parameters_from_args(self, name, args):
        assert name == "exec_shell"
        return {"command": args[0]}

    async def execute(self, name, parameters):
        return "replicas: 0"


class Message:
    def __init__(self, content=None, tool_calls=None):
        self.content = content
        self.tool_calls = tool_calls

    def model_dump(self, exclude_none=True):
        return {"role": "assistant", "content": self.content, "tool_calls": self.tool_calls}


class FakeLLM:
    def __init__(self):
        self.stages = []
        self.expert_calls = 0

    async def json(self, stage, messages, **kwargs):
        self.stages.append(stage)
        if stage == "team_selection":
            return {"roles": ["k8s"]}
        if stage == "workspace_assessment":
            return {"scores": [{"candidate_id": "c1", "confidence": 0.8, "reason": "observed"}]}
        raise AssertionError(stage)

    async def complete(self, stage, messages, **kwargs):
        self.stages.append(stage)
        self.expert_calls += 1
        if self.expert_calls == 1:
            call = SimpleNamespace(
                id="call1",
                function=SimpleNamespace(name="exec_shell", arguments=json.dumps({"command": "kubectl get deploy"})),
            )
            return Message(tool_calls=[call])
        output = candidate()
        output["evidence"] = [{"source_id": "k8s:q1", "observation": "replicas: 0", "relation": "SUPPORTS"}]
        return Message(content=json.dumps({"candidates": [output]}))


def test_simulated_diagnosis_preserves_tool_grounded_candidate():
    llm = FakeLLM()
    outcome = asyncio.run(diagnose(
        "diagnose", "ns", Backend(), [Role("k8s", "Kubernetes")], llm,
        ExperimentConfig(
            max_rounds=1, max_steps=2, use_memory=False, calibration=False, adjudication=False,
        ),
    ))
    assert outcome["prediction"]["component"]["name"] == "user-service"
    assert outcome["prediction"]["confidence"] == 0.8
    assert outcome["rounds"][0]["tool_calls"] == 1
    assert "root_causes" not in outcome
    assert "memory_calibration" not in llm.stages


def test_no_history_skips_calibration_llm_call():
    llm = FakeLLM()
    outcome = asyncio.run(diagnose(
        "diagnose", "ns", Backend(), [Role("k8s", "Kubernetes")], llm,
        ExperimentConfig(
            max_rounds=1, max_steps=2, use_memory=False, calibration=True, adjudication=False,
        ),
    ))

    assert outcome["rounds"][0]["workspace"]["memory_calibration"] == {
        "method": "disabled",
        "reason": "no_history",
    }
    assert "memory_calibration" not in llm.stages


def test_port_semantics_and_history_applicability_reach_assessment_prompts():
    class PromptLLM:
        def __init__(self):
            self.system_prompts = {}

        async def json(self, stage, messages, **kwargs):
            self.system_prompts[stage] = messages[0]["content"]
            return {
                "history": [{"id": "past", "applicable": False, "reason": "different mechanism"}],
                "scores": [{"candidate_id": "c1", "confidence": 0.5, "reason": "uncertain"}],
            }

    llm = PromptLLM()
    workspace = build_workspace({"k8s": {"candidates": [candidate()]}})
    asyncio.run(assess_workspace(workspace, llm))
    asyncio.run(calibrate_workspace(workspace, [{
        "id": "past", "observed_evidence": {},
        "ground_truth": {"component": None, "system_level": "Virtualization", "fault_type": "Misconfiguration"},
    }], llm))

    for stage in ("workspace_assessment", "memory_calibration"):
        prompt = llm.system_prompts[stage]
        assert "Service.targetPort 被改错对应 Service/Virtualization" in prompt
        assert "Deployment 容器 PORT、containerPort 和探针端口共同改变对应 Deployment/Application" in prompt
        assert "上游Deployment不是Dependency Problem根因" in prompt
    assert "历史只有在变更对象、字段和故障机制一致时才适用" in llm.system_prompts["memory_calibration"]
    assert "相同的connection refused、端口不一致等表面症状" in llm.system_prompts["memory_calibration"]
    assert "不得仅依据历史类比反转当前证据支持的候选排序" in llm.system_prompts["memory_calibration"]


def test_delta_stops_on_first_low_gain_round_even_when_top1_changes():
    workspace = {"candidates": [candidate()]}
    workspace["candidates"][0].update(id="c1", confidence=0.7)
    previous = candidate("another-service", confidence=0.6)
    previous.update(id="c2")
    decision, _, _ = asyncio.run(stop_or_adjust(
        workspace, [Role("k8s", "Kubernetes")], [Role("k8s", "Kubernetes")], 1,
        SimpleNamespace(), ExperimentConfig(max_rounds=3, use_memory=False), previous, 0,
    ))
    assert decision["action"] == "stop"
    assert decision["same_top1"] is False
    assert decision["low_gain_streak"] == 1


def test_delta_defers_low_gain_stop_for_uncertain_actionable_diagnosis():
    item = candidate(confidence=0.3)
    item.update(id="c1", gaps=[{
        "id": "c1:g1", "missing_observation": "config", "tool": "inspect_config",
        "args": ["payment"], "decision_impact": "discriminate config from code", "agents": ["k8s"],
    }])

    class LowGainLLM:
        async def json(self, stage, messages, **kwargs):
            return {
                "p_close": 0.1, "delta_p": 0.05, "add_roles": [], "remove_roles": [],
                "focus_gap_id": "c1:g1", "focus_owner": "k8s", "reason": "small positive gain",
            }

    team = [Role("k8s", "Kubernetes")]
    decision, _, focus = asyncio.run(stop_or_adjust(
        {"candidates": [item]}, team, team, 1, LowGainLLM(),
        ExperimentConfig(max_rounds=3, use_memory=False), None, 0,
    ))
    assert decision["action"] == "adjust"
    assert decision["low_gain_stop_deferred"] is True
    assert decision["delta_hat"] == pytest.approx(0.005)
    assert focus["id"] == "c1:g1"


def test_delta_defers_once_after_real_team_adjustment():
    item = candidate(confidence=0.95)
    item.update(id="c1", gaps=[{
        "id": "c1:g1", "missing_observation": "config", "tool": "inspect_config",
        "args": ["payment"], "decision_impact": "discriminate config from code", "agents": ["k8s"],
    }])

    class LowGainLLM:
        async def json(self, stage, messages, **kwargs):
            return {
                "p_close": 0.1, "delta_p": 0.05, "add_roles": [], "remove_roles": [],
                "focus_gap_id": "c1:g1", "focus_owner": "k8s", "reason": "small positive gain",
            }

    team = [Role("k8s", "Kubernetes")]
    args = ({"candidates": [item]}, team, team, 2, LowGainLLM(),
            ExperimentConfig(max_rounds=4, use_memory=False), item, 0)
    decision, _, _ = asyncio.run(stop_or_adjust(*args, previous_team_adjusted=True))
    assert decision["action"] == "adjust"
    assert decision["post_adjustment_observation"] is True
    assert "post-adjustment" in decision["reason"]
    decision, _, _ = asyncio.run(stop_or_adjust(*args, previous_team_adjusted=False))
    assert decision["action"] == "stop"
    assert decision["post_adjustment_observation"] is False


def test_adjust_retains_only_config_channel_while_config_gap_is_open():
    item = candidate(confidence=0.15)
    item.update(id="c1", gaps=[{
        "id": "c1:g1", "missing_observation": "Service selector and pod labels",
        "tool": "inspect_config", "args": ["payment"],
        "decision_impact": "distinguish Service misconfiguration from runtime failure",
        "agents": ["config"],
    }, {
        "id": "c1:g2", "missing_observation": "Payment pod state",
        "tool": "inspect_runtime", "args": ["payment", "pods"],
        "decision_impact": "distinguish runtime failure from Service misconfiguration",
        "agents": ["events"],
    }])
    roles = [
        Role("config", "Declared configuration", ("inspect_config",)),
        Role("events", "Kubernetes events", ("inspect_events",)),
        Role("traces", "Call topology", ("inspect_call_chain",)),
        Role("runtime", "Runtime state", ("inspect_runtime",)),
    ]

    class ReplaceConfigLLM:
        async def json(self, stage, messages, **kwargs):
            assert "证据或缺口已指向另一个下游服务" in messages[0]["content"]
            assert "当前团队缺少配置取证能力时必须引入对应角色" in messages[0]["content"]
            return {
                "p_close": 0.5, "delta_p": 0.5, "add_roles": ["runtime"],
                "remove_roles": ["config"], "focus_gap_id": "c1:g2",
                "focus_owner": "runtime", "reason": "replace config with runtime",
            }

    decision, next_team, focus = asyncio.run(stop_or_adjust(
        {"candidates": [item]}, roles[:3], roles, 2, ReplaceConfigLLM(),
        ExperimentConfig(max_rounds=4, use_memory=False), None, 0,
    ))

    assert [role.id for role in next_team] == ["config", "events", "traces"]
    assert decision["requested_remove_roles"] == ["config"]
    assert decision["remove_roles"] == []
    assert decision["retained_config_roles"] == ["config"]
    assert decision["add_roles"] == []
    assert decision["skipped_add_roles"] == ["runtime"]
    assert decision["requested_focus_gap_id"] == "c1:g2"
    assert decision["focus_redirected"] is True
    assert decision["focus_owner_reassigned"] is True
    assert focus["id"] == "c1:g1"
    assert focus["owner"] == "config"


def test_adjust_can_replace_redundant_config_channel():
    item = candidate(confidence=0.5)
    item.update(id="c1", gaps=[{
        "id": "c1:g1", "missing_observation": "Declared Service configuration",
        "tool": "inspect_config", "args": ["payment"],
        "decision_impact": "check the remaining configuration hypothesis",
        "agents": ["config_b"],
    }])
    roles = [
        Role("config_a", "Service configuration", ("inspect_config",)),
        Role("config_b", "Deployment configuration", ("inspect_config",)),
        Role("events", "Kubernetes events", ("inspect_events",)),
        Role("runtime", "Runtime state", ("inspect_runtime",)),
    ]

    class ReplaceRedundantConfigLLM:
        async def json(self, stage, messages, **kwargs):
            return {
                "p_close": 0.5, "delta_p": 0.5, "add_roles": ["runtime"],
                "remove_roles": ["config_a"], "focus_gap_id": "c1:g1",
                "focus_owner": "config_b", "reason": "retain one complementary config channel",
            }

    decision, next_team, focus = asyncio.run(stop_or_adjust(
        {"candidates": [item]}, roles[:3], roles, 2, ReplaceRedundantConfigLLM(),
        ExperimentConfig(max_rounds=4, use_memory=False), None, 0,
    ))

    assert [role.id for role in next_team] == ["config_b", "events", "runtime"]
    assert decision["retained_config_roles"] == []
    assert decision["remove_roles"] == ["config_a"]
    assert decision["add_roles"] == ["runtime"]
    assert focus["owner"] == "config_b"


def test_episode_truth_override_scores_stable_fault_deployment():
    prediction = candidate("user-service-single-replica")
    truth = {
        "component": {"namespace": "ns", "kind": "Deployment", "name": "user-service-single-replica"},
        "system_level": "Virtualization",
        "fault_type": "Operation Error",
    }
    result = make_result(
        "ours", "scale_pod_zero_social_net-analysis-1", 1, "no_memory", {},
        prediction=prediction, config=None, llm=None, tool_calls=0, rounds=1,
        truth_override=truth,
    )
    assert result["ground_truth"] == truth
    assert result["component_correct"] is True
    assert result["pair_at_1"] is True


def test_summary_keeps_failed_runs_visible(tmp_path):
    rows = [
        {"method": "ours", "problem_id": "a", "success": True, "rca_succ_stratus": 100, "error": None},
        {"method": "ours", "problem_id": "b", "success": None, "error": "failed"},
    ]
    summary = write_summary(tmp_path, rows, {"method": "ours"})
    assert summary["runs"] == 2 and summary["completed"] == 1 and summary["errors"] == 1
    assert summary["success_rate"] == 1.0
    assert (tmp_path / "results.csv").exists()


def test_memory_reads_original_markdown_snapshot(tmp_path):
    record = {
        "round_id": "old-round", "recorded_at": "2026-01-01T00:00:00+00:00",
        "schema_version": 2, "context": {"application": "app", "namespace": "ns"},
        "services": {"svc": {"version": "v1", "change_set": []}},
        "observed_evidence": {"e1": {"value": "replicas: 0"}},
        "ground_truth": {"component": None, "system_level": "Application", "fault_type": "Code Defect"},
    }
    (tmp_path / "old.md").write_text(
        "# old\n\n<!-- shared-memory-record -->\n```json\n" + json.dumps(record) + "\n```\n"
    )
    memory = MemoryStore(tmp_path, retriever=FakeRetriever())
    assert memory.records[0]["id"] == "old-round"
    assert memory.latest_services(
        context=record["context"], before="2026-01-02T00:00:00+00:00",
    )["round_id"] == "old-round"


def test_memory_stores_bounded_summaries_and_ranks_them_for_prompts(tmp_path):
    from paper_experiments.memory_evidence import EVIDENCE_FORMAT, EVIDENCE_SUMMARY_CHARS, history_observations

    raw_log = "request completed with HTTP 200\n" * 400 + "api → database: connection refused (HTTP 503)"
    raw_config = json.dumps({"spec": {"replicas": 0, "note": "unrelated filler " * 170}})
    source = {"tool": "get_logs", "parameters": {"service": "api"}}
    seeded = {
        "id": "existing", "ground_truth": None,
        "observed_evidence": {
            "e1": {"value": raw_log, "source": source},
            "e2": {"value": raw_config, "source": {"tool": "inspect_config"}},
            "e3": {"value": raw_log, "source": source},
        },
    }
    path = tmp_path / "memory.json"
    path.write_text(json.dumps([seeded]))
    memory = MemoryStore(tmp_path)
    existing = memory.records[0]
    assert json.loads(path.read_text()) == [seeded]
    assert existing["evidence_format"] == EVIDENCE_FORMAT
    assert list(existing["observed_evidence"]) == ["e1", "e2"]
    assert "connection refused (HTTP 503)" in existing["observed_evidence"]["e1"]["value"]
    assert "spec.replicas=0" in existing["observed_evidence"]["e2"]["value"]
    ranked = {**existing, "retrieval": {"observation_ids": ["missing", "e2"]}}
    assert history_observations(ranked, limit=1) == [existing["observed_evidence"]["e2"]["value"]]

    appended = memory.record(
        "new", context={}, services={}, started_at="2026-01-01T00:00:00+00:00",
        workspace={"evidence": [{"observation": raw_log, "source": source}]},
        ground_truth=None, prediction={},
    )
    assert appended["unverified_prediction"] == {}
    saved = json.loads(path.read_text())
    assert all(len(node["value"]) <= EVIDENCE_SUMMARY_CHARS
               for row in saved for node in row["observed_evidence"].values())
    assert MemoryStore(tmp_path).records == saved
