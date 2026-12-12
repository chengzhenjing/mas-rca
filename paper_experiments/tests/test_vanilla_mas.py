import asyncio
import json

import pytest

from paper_experiments.common import ExperimentConfig, Role, vanilla_config_for
from paper_experiments.vanilla_mas import diagnose_vanilla


NAMESPACE = "ns"


def root(name="user-service"):
    return {
        "component": {"namespace": NAMESPACE, "kind": "Deployment", "name": name},
        "system_level": "Operating System",
        "fault_type": "Network/Storage Issue",
        "confidence": 0.8,
        "evidence": [],
    }


class Backend:
    tools = []


class Message:
    def __init__(self, content):
        self.content = content
        self.tool_calls = None

    def model_dump(self, exclude_none=True):
        return {"role": "assistant", "content": self.content}


def test_no_valid_proposal_after_six_steps_is_a_scored_abstention():
    class InvalidLLM:
        def __init__(self):
            self.stages = []

        async def complete(self, stage, messages, **kwargs):
            self.stages.append(stage)
            return Message('{"root_causes": []}')

    llm = InvalidLLM()
    outcome = asyncio.run(diagnose_vanilla(
        "task", NAMESPACE, Backend(), roles(), llm,
        vanilla_config_for("vanilla_dynamic_team", max_rounds=4, max_steps=6),
    ))
    assert len(llm.stages) == 18
    assert outcome["prediction"] == {} and outcome["diagnosis_abstention"] == "no_valid_proposal"
    assert outcome["rounds"][0]["phase"] == "unsubmitted_diagnosis"


def test_provider_error_is_not_a_scored_abstention():
    class UnavailableLLM:
        async def complete(self, stage, messages, **kwargs):
            raise RuntimeError("unavailable provider")

    with pytest.raises(ValueError, match="unavailable provider"):
        asyncio.run(diagnose_vanilla(
            "task", NAMESPACE, Backend(), roles(), UnavailableLLM(), vanilla_config_for("vanilla_dynamic_team"),
        ))


class IndependentLLM:
    """Return one proposal per expert, then vote for an existing whole combination."""

    def __init__(self, dual_roles=()):
        self.dual_roles = set(dual_roles)
        self.stages = []
        self.diagnosis_inputs = {}
        self.diagnosis_systems = {}

    async def complete(self, stage, messages, **kwargs):
        self.stages.append(stage)
        assert stage.startswith("vanilla_expert:")
        self.diagnosis_inputs[stage] = messages[1]["content"]
        self.diagnosis_systems[stage] = messages[0]["content"]
        role = stage.split(":")[1]
        roots = [root("a-service"), root("b-service")] if role in self.dual_roles else [root("a-service")]
        return Message(json.dumps({"root_causes": roots}))

    async def json(self, stage, messages, **kwargs):
        self.stages.append(stage)
        assert stage.startswith("vanilla_vote:")
        role = stage.split(":")[1]
        payload = json.loads(messages[1]["content"])
        want_dual = role in self.dual_roles
        combo = next(
            item for item in payload["combinations"]
            if (len(item["root_causes"]) == 2) == want_dual
        )
        return {"combination_id": combo["combination_id"], "reason": "evidence matches"}


def roles(count=6):
    return [Role(f"role{index}", f"expert {index}") for index in range(count)]


def config(team_size):
    return ExperimentConfig(
        max_rounds=1, max_steps=2, max_team_size=team_size,
        dynamic_team=False, use_memory=False, calibration=False, stop_rule="fixed",
    )


def test_random_team_size_is_configurable_and_seed_reproducible():
    for size in (3, 4, 5):
        llm = IndependentLLM()
        first = asyncio.run(diagnose_vanilla(
            "task", NAMESPACE, Backend(), roles(), llm, config(size), seed=17,
        ))
        second = asyncio.run(diagnose_vanilla(
            "task", NAMESPACE, Backend(), roles(), IndependentLLM(), config(size), seed=17,
        ))
        assert len(first["team_selection"]["roles"]) == size
        assert len(set(first["team_selection"]["roles"])) == size
        assert first["team_selection"] == second["team_selection"]
        assert first["team_selection"]["method"] == "random_without_replacement"
        assert len(first["expert_proposals"]) == size
        assert len(first["votes"]) == size
        assert [item["component"]["name"] for item in first["root_causes"]] == ["a-service"]
        assert all(stage.startswith(("vanilla_expert:", "vanilla_vote:")) for stage in llm.stages)
        assert all(
            "系统层级按根因机制所在的架构层判定" in prompt
            and "Service端口与选择器" in prompt
            and "故障类型按根因机制而非表面症状判定" in prompt
            for prompt in llm.diagnosis_systems.values()
        )


def test_complete_dual_root_combination_wins_without_cross_combination_mixing():
    llm = IndependentLLM(dual_roles={"role0", "role1", "role2"})
    outcome = asyncio.run(diagnose_vanilla(
        "task", NAMESPACE, Backend(), roles(5), llm, config(5),
        root_cause_count=2, seed=5,
    ))

    assert [item["component"]["name"] for item in outcome["root_causes"]] == [
        "a-service", "b-service",
    ]
    aggregation = outcome["workspace"]["vote_aggregation"]
    assert aggregation["method"] == "one_complete_combination_vote_per_expert"
    assert aggregation["valid_votes"] == 5
    assert aggregation["winner_vote_count"] == 3
    votes_by_size = {
        len(combo["root_causes"]): combo["vote_count"]
        for combo in outcome["workspace"]["combinations"]
    }
    assert votes_by_size == {1: 2, 2: 3}
    assert len(outcome["rounds"]) == 1
    assert outcome["rounds"][0]["root_cause_answers"] == outcome["root_causes"]
    assert all(stage.startswith(("vanilla_expert:", "vanilla_vote:")) for stage in llm.stages)


def test_team_size_cannot_exceed_expert_pool():
    with pytest.raises(ValueError, match="team size"):
        asyncio.run(diagnose_vanilla(
            "task", NAMESPACE, Backend(), roles(2), IndependentLLM(), config(3),
        ))



def test_multiple_rounds_carry_only_previous_aggregate_vote():
    llm = IndependentLLM()
    callbacks = []
    three_round_config = ExperimentConfig(
        max_rounds=3, max_steps=2, max_team_size=3,
        dynamic_team=False, use_memory=False, calibration=False, stop_rule="fixed",
    )
    outcome = asyncio.run(diagnose_vanilla(
        "task", NAMESPACE, Backend(), roles(3), llm, three_round_config,
        seed=9, round_callback=callbacks.append,
    ))
    assert len(outcome["rounds"]) == 3
    assert len(callbacks) == 3
    assert outcome["inter_round_context"] == "previous_aggregate_vote_only"
    assert outcome["rounds"][0]["previous_vote"] is None
    assert [item["decision"]["action"] for item in outcome["rounds"]] == [
        "continue", "continue", "stop",
    ]
    assert all(item["team"] == outcome["team_selection"]["roles"] for item in outcome["rounds"])
    for round_num in (2, 3):
        previous = outcome["rounds"][round_num - 1]["previous_vote"]
        assert previous["round"] == round_num - 1
        assert "evidence" not in json.dumps(previous)
        assert "winner_root_causes" in previous
        assert "combinations" in previous
    for stage, content in llm.diagnosis_inputs.items():
        if ":round1:" in stage:
            assert "上一轮投票结果" not in content
        else:
            assert "上一轮投票结果" in content
            assert "没有传递上一轮工作区、证据或对话" in content



def test_case_validation_error_is_an_incorrect_prediction():
    from paper_experiments.runner import error_result

    result = error_result("vanilla_mas", "problem", 1, "full", ValueError("invalid evidence"))
    assert result["success"] is False
    assert result["system_level_correct"] is False
    assert result["fault_type_correct"] is False
    assert result["component_correct"] is False
    assert result["root_cause_exact_set"] is False
    assert result["component_exact_set"] is False
    assert result["predicted_root_cause_count"] == 0
    assert "invalid evidence" in result["error"]


def test_nonverbatim_evidence_is_retained_with_warning():
    from paper_experiments.vanilla_mas import _validate_root

    proposed = root()
    proposed["evidence"] = [{"source_id": "role0:r1:q1", "observation": "paraphrased evidence"}]
    records = {
        "role0:r1:q1": {
            "ok": True,
            "output": "actual tool output: replicas=0",
            "source": {"tool": "exec_shell", "parameters": {"command": "kubectl get deploy"}},
        },
    }

    validated = _validate_root(proposed, NAMESPACE, records)

    assert len(validated["evidence"]) == 1
    assert validated["evidence"][0]["quote_verified"] is False
    assert "quote_warning" in validated["evidence"][0]
    assert validated["evidence_warnings"] == [{
        "source_id": "role0:r1:q1",
        "warning": "Evidence observation is not a verbatim substring of the cited tool output",
    }]


def test_unknown_evidence_source_is_still_rejected():
    from paper_experiments.vanilla_mas import _validate_root

    proposed = root()
    proposed["evidence"] = [{"source_id": "missing", "observation": "anything"}]
    with pytest.raises(ValueError, match="successful tool result"):
        _validate_root(proposed, NAMESPACE, {})


def test_additive_configs_enable_exactly_one_named_mechanism():
    expected = {
        "vanilla": (4, []),
        "vanilla_dynamic_team": (4, ["dynamic_team"]),
        "vanilla_marginal_stop": (4, ["marginal_stop"]),
        "vanilla_memory": (4, ["memory"]),
        "vanilla_calibration": (4, ["calibration"]),
    }
    for arm, (rounds, additions) in expected.items():
        config = vanilla_config_for(arm, max_steps=2)
        active = [
            name for name, enabled in (
                ("dynamic_team", config.dynamic_team),
                ("marginal_stop", config.stop_rule == "delta"),
                ("memory", config.use_memory), ("calibration", config.calibration),
            ) if enabled
        ]
        assert config.max_rounds == rounds
        assert active == additions
        assert config.share_evidence is False and config.adjudication is False
        assert config.broadcast_scan is False and config.scan_signature_rules is False
    with pytest.raises(ValueError, match="Unknown vanilla_mas"):
        vanilla_config_for("full")



def test_dynamic_team_addition_adjusts_membership_without_marginal_stop():
    class AdjustLLM(IndependentLLM):
        async def json(self, stage, messages, **kwargs):
            if stage.startswith("vanilla_adjust_team:"):
                payload = json.loads(messages[1]["content"])
                current = payload["current_team"]
                added = next(
                    item["role_id"] for item in payload["available_roles"]
                    if item["role_id"] not in current
                )
                return {"add_roles": [added], "remove_roles": [current[0]], "reason": "new channel"}
            return await super().json(stage, messages, **kwargs)

    config = vanilla_config_for("vanilla_dynamic_team", max_rounds=2, max_steps=2)
    llm = AdjustLLM()
    outcome = asyncio.run(diagnose_vanilla(
        "task", NAMESPACE, Backend(), roles(4), llm, config, seed=3,
    ))

    assert len(outcome["rounds"]) == 2
    assert outcome["active_additions"] == ["dynamic_team"]
    assert outcome["rounds"][0]["decision"]["changed"] is True
    assert outcome["rounds"][1]["team"] == outcome["rounds"][0]["decision"]["next_team"]
    assert outcome["rounds"][0]["team"] != outcome["rounds"][1]["team"]
    assert all(item["team"] == outcome["team_selection"]["roles"] for item in outcome["rounds"][:1])
    assert not any(stage.startswith("vanilla_marginal_stop:") for stage in llm.stages)
    assert not any(stage.startswith("vanilla_calibration:") for stage in llm.stages)


def test_marginal_stop_addition_stops_on_one_low_gain_round_with_fixed_team():
    class StopLLM(IndependentLLM):
        async def json(self, stage, messages, **kwargs):
            if stage.startswith("vanilla_marginal_stop:"):
                return {"p_close": 0.0, "delta_p": 0.0, "reason": "no useful observation remains"}
            return await super().json(stage, messages, **kwargs)

    llm = StopLLM()
    outcome = asyncio.run(diagnose_vanilla(
        "task", NAMESPACE, Backend(), roles(3), llm,
        vanilla_config_for("vanilla_marginal_stop", max_steps=2), seed=9,
    ))

    assert len(outcome["rounds"]) == 1
    assert outcome["active_additions"] == ["marginal_stop"]
    decision = outcome["rounds"][0]["decision"]
    assert decision["action"] == "stop" and decision["delta_hat"] == 0.0
    assert decision["same_top1"] is False
    assert decision["forced"] is False
    assert not any(stage.startswith("vanilla_adjust_team:") for stage in llm.stages)


def test_marginal_stop_defers_low_gain_while_uncertain_with_positive_value():
    class UncertainLLM(IndependentLLM):
        async def complete(self, stage, messages, **kwargs):
            self.stages.append(stage)
            item = root()
            item["confidence"] = 0.4
            return Message(json.dumps({"root_causes": [item]}))

        async def json(self, stage, messages, **kwargs):
            if stage.startswith("vanilla_marginal_stop:"):
                return {"p_close": 0.1, "delta_p": 0.01, "reason": "small positive gain"}
            return await super().json(stage, messages, **kwargs)

    outcome = asyncio.run(diagnose_vanilla(
        "task", NAMESPACE, Backend(), roles(3), UncertainLLM(),
        vanilla_config_for("vanilla_marginal_stop", max_rounds=2, max_steps=2), seed=9,
    ))
    assert len(outcome["rounds"]) == 2
    decision = outcome["rounds"][0]["decision"]
    assert decision["action"] == "continue"
    assert decision["low_gain_stop_deferred"] is True
    assert decision["confidence"] == 0.4


def test_memory_addition_retrieves_history_but_requires_current_evidence():
    class Memory:
        def __init__(self):
            self.kwargs = None

        def retrieve(self, **kwargs):
            self.kwargs = kwargs
            return [{
                "id": "past-incident", "observed_evidence": {"e1": {"value": "old observation"}},
                "ground_truth": {"system_level": "Application", "fault_type": "Code Defect"},
            }]

    memory = Memory()
    llm = IndependentLLM()
    outcome = asyncio.run(diagnose_vanilla(
        "task", NAMESPACE, Backend(), roles(3), llm,
        vanilla_config_for("vanilla_memory", max_steps=2), memory, seed=2,
    ))

    assert outcome["active_additions"] == ["memory"]
    assert outcome["rounds"][0]["history_ids"] == ["past-incident"]
    assert memory.kwargs["services"] == {}
    for content in llm.diagnosis_inputs.values():
        assert "past-incident" in content
        assert "历史根因不是本轮事实" in content
        assert "仍须通过本轮工具取证独立确认" in content
    assert not any(stage.startswith("vanilla_calibration:") for stage in llm.stages)


def test_calibration_addition_can_change_winner_without_memory_or_team_adjustment():
    class CalibrationLLM(IndependentLLM):
        async def json(self, stage, messages, **kwargs):
            if stage.startswith("vanilla_calibration:"):
                payload = json.loads(messages[1]["content"])
                return {"scores": [
                    {
                        "combination_id": item["combination_id"],
                        "confidence": 0.99 if len(item["root_causes"]) == 2 else 0.01,
                        "reason": "calibrated from current evidence",
                    }
                    for item in payload["combinations"]
                ]}
            return await super().json(stage, messages, **kwargs)

    llm = CalibrationLLM(dual_roles={"role0"})
    outcome = asyncio.run(diagnose_vanilla(
        "task", NAMESPACE, Backend(), roles(3), llm,
        vanilla_config_for("vanilla_calibration", max_steps=2), root_cause_count=2, seed=5,
    ))

    assert [item["component"]["name"] for item in outcome["root_causes"]] == ["a-service", "b-service"]
    assert outcome["active_additions"] == ["calibration"]
    aggregation = outcome["workspace"]["vote_aggregation"]
    assert aggregation["vote_winner_combination_id"] != aggregation["winner_combination_id"]
    assert aggregation["method"] == "calibrated_confidence_then_vote_tie_break"
    assert outcome["prediction"]["confidence"] == 0.99
    assert outcome["rounds"][0]["history_ids"] == []
    assert not any(stage.startswith("vanilla_adjust_team:") for stage in llm.stages)


def test_online_calibration_history_is_only_visible_to_the_calibrator():
    class Memory:
        def retrieve(self, **kwargs):
            return [{"id": "earlier-case", "ground_truth": None,
                     "unverified_prediction": {"fault_type": "Code Defect"}}]

    class CalibrationLLM(IndependentLLM):
        async def json(self, stage, messages, **kwargs):
            if stage.startswith("vanilla_calibration:"):
                payload = json.loads(messages[1]["content"])
                assert payload["prior_cases"] == [
                    {"id": "earlier-case", "observations": [],
                     "unverified_prediction": {"fault_type": "Code Defect"}},
                ]
                return {"scores": [
                    {"combination_id": item["combination_id"], "confidence": 0.6, "reason": "current evidence"}
                    for item in payload["combinations"]
                ]}
            return await super().json(stage, messages, **kwargs)

    llm = CalibrationLLM()
    outcome = asyncio.run(diagnose_vanilla(
        "task", NAMESPACE, Backend(), roles(3), llm,
        vanilla_config_for("vanilla_calibration", max_steps=2), Memory(),
        calibration_history=True,
    ))
    assert outcome["rounds"][0]["history_ids"] == ["earlier-case"]
    assert all("earlier-case" not in content for content in llm.diagnosis_inputs.values())


def test_cli_constructs_additive_vanilla_instead_of_ours(monkeypatch):
    import sys
    from unittest.mock import AsyncMock
    from paper_experiments import run

    batch = AsyncMock(return_value=("test", {
        "completed": 1, "runs": 1, "success_rate": 1.0, "errors": 0,
    }))
    monkeypatch.setattr(run, "run_batch", batch)
    monkeypatch.setattr(sys, "argv", [
        "run", "--method", "vanilla_mas", "--problem", "scale_pod_zero_social_net-analysis-1",
        "--ablation", "vanilla_dynamic_team",
    ])
    asyncio.run(run.main())

    kwargs = batch.await_args.kwargs
    assert kwargs["ablation"] == "vanilla_dynamic_team"
    assert kwargs["config"] == vanilla_config_for("vanilla_dynamic_team")


def test_vanilla_memory_batch_uses_an_isolated_snapshot(monkeypatch, tmp_path):
    from paper_experiments import runner

    class BatchLLM:
        provider = "qwen"
        model = "qwen3.7-plus"
        reasoning_effort = None

        async def close(self):
            pass

    class Retriever:
        def metadata(self):
            return {"method": "fake"}

        def close(self):
            pass

    llm = BatchLLM()
    monkeypatch.setattr(
        runner.TrackedLLM, "from_env",
        classmethod(lambda cls, provider, reasoning_effort=None, model=None: llm),
    )
    monkeypatch.setattr(
        runner.SemanticMemoryRetriever, "from_settings",
        classmethod(lambda cls, *args, **kwargs: Retriever()),
    )
    snapshot = tmp_path / "snapshot"
    snapshot.mkdir()
    (snapshot / "memory.json").write_text("[]", encoding="utf-8")
    observed = {}

    async def fake_run(problem_id, folder, llm, config, memory, *args, **kwargs):
        observed["memory"] = memory
        observed["config"] = config
        return {"method": "vanilla_mas", "problem_id": problem_id, "success": True, "error": None}

    monkeypatch.setattr(runner, "run_ours_problem", fake_run)
    asyncio.run(runner.run_batch(
        "vanilla_mas", ["scale_pod_zero_social_net-analysis-1"],
        config=vanilla_config_for("vanilla_memory"), memory_snapshot=snapshot,
        output_root=tmp_path / "out",
    ))

    assert observed["config"].use_memory is True
    assert observed["memory"] is not None
    assert observed["memory"].path != snapshot
    assert (observed["memory"].path / "memory.json").is_file()


def test_rca60_additive_matrix_has_18_independent_jobs_and_commands():
    import importlib.util

    path = __import__("pathlib").Path(__file__).parents[2] / ".parallel/run_rca60_g001_additive.py"
    spec = importlib.util.spec_from_file_location("rca60_additive_runner", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    jobs = module.jobs()
    assert len(jobs) == 18
    assert len({(job["case"], job["arm"]) for job in jobs}) == 18
    assert set(module.ARMS).isdisjoint({
        "static_team", "static_initial", "threshold_stop", "no_memory", "no_calibration",
    })
    assert "promptfix" not in str(module.OUTPUT)
    for job in jobs:
        command = module.command_for(job["case"], job["arm"])
        arm = job["arm"]
        assert command[command.index("--ablation") + 1] == arm
        assert command[command.index("--method") + 1] == ("ours" if arm == "full" else "vanilla_mas")
        assert command[command.index("--max-rounds") + 1] == "4"
        assert ("--memory-snapshot" in command) == (arm in {"full", "vanilla_memory"})
        assert ("--epsilon" in command) == (arm in {"full", "vanilla_marginal_stop"})
