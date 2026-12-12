import math

import pytest

from scripts.run_original_stop_replay import (
    DEFAULT,
    EPSILON_GRID,
    ROUND_GRID,
    command_for,
    freeze_snapshot,
    replay,
    split_llm_costs,
    validate_documents,
)


def answer(name="api"):
    return {
        "component": {"namespace": "ns", "kind": "Deployment", "name": name},
        "system_level": "Application", "fault_type": "Misconfiguration", "confidence": 0.8,
    }


def make_case(deltas=(0.01, 0.01, 0.01, 0.01)):
    rounds = []
    for index in range(5):
        decision = {} if index == 4 else {"delta_hat": deltas[index]}
        if index == 0:
            decision["streak_reset"] = "team_adjusted_observation_window"
        rounds.append({
            "round": index + 1, "answer": answer(), "confidence": 0.8,
            "delta_hat": decision.get("delta_hat"), "decision": decision,
            "joint_correct": index >= 3,
            "cost": {
                "llm_calls": 2, "failed_llm_calls": 0, "in_tokens": 100,
                "out_tokens": 20, "reasoning_tokens": 5, "llm_seconds": 1.5,
                "tool_calls": index + 1,
            },
        })
    return {
        "episode_id": "case", "setup_cost": {
            "llm_calls": 1, "failed_llm_calls": 0, "in_tokens": 50,
            "out_tokens": 10, "reasoning_tokens": 2, "llm_seconds": 0.5,
        },
        "rounds": rounds,
    }


def call(stage, prompt=10, completion=2, seconds=1):
    return {
        "stage": stage, "seconds": seconds, "error": None,
        "usage": {
            "prompt_tokens": prompt, "completion_tokens": completion,
            "completion_tokens_details": {"reasoning_tokens": 1},
        },
    }


def test_requested_grid_has_25_combinations_and_current_default():
    assert ROUND_GRID == [1, 2, 3, 4, 5]
    assert EPSILON_GRID == [0.025, 0.05, 0.075, 0.10, 0.15]
    assert len(ROUND_GRID) * len(EPSILON_GRID) == 25
    assert DEFAULT == {"max_rounds": 4, "epsilon": 0.075}


def test_one_round_baseline_and_five_round_budget_include_setup_cost():
    case = make_case()
    first = replay(case, 0.05, 1)
    assert first["stop_round"] == 1
    assert first["stop_reason"] == "round_budget"
    assert first["correct"] is False
    assert first["cost"]["tool_calls"] == 1
    assert first["cost"]["llm_calls"] == 3
    assert first["cost"]["in_tokens"] == 150
    fifth = replay(case, 0.0, 5)
    assert fifth["stop_round"] == 5
    assert fifth["correct"] is True
    assert fifth["cost"]["tool_calls"] == 15
    assert fifth["cost"]["llm_calls"] == 11
    assert fifth["cost"]["out_tokens"] == 110


def test_team_adjustment_resets_streak_for_next_round():
    # Round 1 changes the team. Round 2 is therefore the first low-gain
    # observation for the new team, and round 3 is the second.
    result = replay(make_case(), 0.05, 5)
    assert result["stop_round"] == 3
    assert result["early_stop"] is True
    assert result["correct"] is False


def test_threshold_is_strictly_less_than_epsilon():
    case = make_case(deltas=(0.1, 0.1, 0.1, 0.1))
    case["rounds"][0]["decision"].pop("streak_reset")
    assert replay(case, 0.1, 5)["stop_round"] == 5
    just_above = replay(case, math.nextafter(0.1, math.inf), 5)
    assert just_above["stop_round"] == 2


def test_llm_cost_split_separates_setup_and_assigns_each_call_once():
    calls = [call("team_selection", prompt=50)]
    for round_num in range(1, 6):
        calls.append(call(f"expert:app:round_step1", prompt=100 + round_num))
        calls.append(call("workspace_assessment", prompt=200 + round_num))
        if round_num < 5:
            calls.append(call("stop_adjust", prompt=300 + round_num))
    costs = split_llm_costs(calls)
    assert costs["setup"]["llm_calls"] == 1
    assert costs["setup"]["in_tokens"] == 50
    assert [row["llm_calls"] for row in costs["rounds"]] == [3, 3, 3, 3, 2]
    assert sum(row["llm_calls"] for row in costs["rounds"]) + costs["setup"]["llm_calls"] == len(calls)
    assert costs["rounds"][0]["in_tokens"] == 101 + 201 + 301


def test_current_native_grid_respects_deferral_and_skips_stop_cost_at_budget():
    from scripts.summarize_native_full_stop_grid import replay_current

    case = make_case()
    rounds = case["rounds"]
    for index, row in enumerate(rounds):
        row.update(label_correct=index >= 1, component_and_labels_correct=index >= 2,
                   stop_adjust_cost={"in_tokens": 15, "llm_calls": 1})
        if index < 4:
            row["decision"].update(low_gain_stop_deferred=index == 0)
    early = replay_current(case, 0.075, 4)
    assert early["stop_round"] == 2 and early["correct"] and not early["component_and_labels_correct"]
    capped = replay_current(case, 0.075, 2)
    assert capped["stop_reason"] == "round_budget"
    assert early["cost"]["in_tokens"] - capped["cost"]["in_tokens"] == 15
    assert replay_current(case, 0.01, 5)["stop_round"] == 5
    rounds[2]["answer"] = {}
    rounds[2].update(label_correct=False, component_and_labels_correct=False)
    assert replay_current(case, 0.0, 5)["stop_reason"] == "unsubmitted_diagnosis"


def test_stop_adjust_repair_shares_the_round_and_budget_cost():
    calls = [call("expert:app:round_step1"), call("stop_adjust"), call("stop_adjust:repair"),
             call("expert:other:round_step1")]
    costs = split_llm_costs(calls, round_count=2)
    assert [row["llm_calls"] for row in costs["rounds"]] == [3, 1]
    assert [row["llm_calls"] for row in costs["stop_adjust"]] == [2, 0]


def test_llm_cost_split_handles_round_without_workspace_assessment():
    calls = [call("team_selection", prompt=50)]
    for round_num in range(1, 6):
        calls.append(call("expert:app:round_step1", prompt=100 + round_num))
        if round_num != 3:
            calls.append(call("workspace_assessment", prompt=200 + round_num))
        if round_num < 5:
            calls.append(call("stop_adjust", prompt=300 + round_num))
    costs = split_llm_costs(calls)
    assert [row["llm_calls"] for row in costs["rounds"]] == [3, 3, 2, 3, 2]
    assert [row["in_tokens"] for row in costs["rounds"]] == [
        101 + 201 + 301,
        102 + 202 + 302,
        103 + 303,
        104 + 204 + 304,
        105 + 205,
    ]
    assert sum(row["llm_calls"] for row in costs["rounds"]) + costs["setup"]["llm_calls"] == len(calls)


def test_llm_cost_split_uses_repeated_first_step_as_round_boundary():
    calls = [call("team_selection", prompt=50)]
    for round_num in range(1, 6):
        calls.extend([
            call("expert:app:round_step1", prompt=round_num),
            call("expert:network:round_step1", prompt=round_num),
            call("expert:app:round_step2", prompt=round_num),
        ])
    costs = split_llm_costs(calls)
    assert [row["llm_calls"] for row in costs["rounds"]] == [3, 3, 3, 3, 3]
    assert [row["in_tokens"] for row in costs["rounds"]] == [3, 6, 9, 12, 15]
    assert sum(row["llm_calls"] for row in costs["rounds"]) + costs["setup"]["llm_calls"] == len(calls)


def test_llm_cost_split_rejects_missing_or_extra_rounds():
    with pytest.raises(ValueError, match="cover 0 rounds"):
        split_llm_costs([call("team_selection")])
    calls = [call("team_selection")]
    for _ in range(6):
        calls.extend([call("expert:app:round_step1"), call("workspace_assessment")])
    with pytest.raises(ValueError, match="more than 5 rounds"):
        split_llm_costs(calls)


def valid_documents():
    task = {"episode_id": "native--baseline--r001"}
    answer_rounds = [
        {
            "round": index, "answer": answer(),
            "decision": (
                {"action": "stop", "forced": True} if index == 5 else {"delta_hat": 0.1}
            ),
        }
        for index in range(1, 6)
    ]
    result = {
        "episode_id": task["episode_id"], "model": "qwen3.8-flash", "error": None,
        "condition": "full", "observability_condition": "full", "rounds": 5,
        "config": {
            "max_rounds": 5, "max_steps": 6, "max_team_size": 3,
            "force_rounds": True, "use_memory": True, "calibration": True,
            "stop_rule": "delta", "tau": 0.8,
        },
    }
    trace = {
        "model": "qwen3.8-flash", "error": None, "force_rounds": True, "round_count": 5,
        "rounds": [{"round": index, "tool_calls": index} for index in range(1, 6)],
    }
    answers = {
        "episode_id": task["episode_id"], "model": "qwen3.8-flash", "error": None,
        "force_rounds": True, "complete": True, "rounds": answer_rounds,
    }
    return task, result, trace, answers


def test_failed_or_incomplete_trajectory_is_rejected():
    task, result, trace, answers = valid_documents()
    validate_documents(task, result, trace, answers)
    result["error"] = "failed"
    with pytest.raises(ValueError, match="contains an error"):
        validate_documents(task, result, trace, answers)
    task, result, trace, answers = valid_documents()
    answers["rounds"] = answers["rounds"][:4]
    with pytest.raises(ValueError, match="Incomplete or misnumbered"):
        validate_documents(task, result, trace, answers)


def test_training_commands_start_empty_then_chain_previous_memory(tmp_path):
    from types import SimpleNamespace

    args = SimpleNamespace(python=tmp_path / "venv/bin/python", output_root=tmp_path / "runs")
    task = {"episode_id": "e1", "plan": tmp_path / "plan.yaml"}
    first = command_for(task, args)
    second = command_for(task, args, tmp_path / "previous-memory")
    assert first[first.index("--ablation") + 1] == "full"
    assert "--memory-snapshot" not in first
    assert second[second.index("--memory-snapshot") + 1] == str(tmp_path / "previous-memory")


def test_freeze_snapshot_requires_and_preserves_all_13_training_records(tmp_path):
    import json
    from types import SimpleNamespace
    from scripts.run_original_stop_replay import sha256

    plan = tmp_path / "plan.yaml"
    plan.write_text("episodes: []\n", encoding="utf-8")
    tasks = [
        {"episode_id": f"e{index}", "native_problem_id": f"problem-{index}"}
        for index in range(13)
    ]
    records = [
        {"id": f"problem-{index}:experience-{index + 1}", "problem_id": f"problem-{index}"}
        for index in range(13)
    ]
    memory = tmp_path / "chain" / "memory.json"
    memory.parent.mkdir()
    memory.write_text(json.dumps(records), encoding="utf-8")
    entries = {}
    for index, task in enumerate(tasks):
        entries[task["episode_id"]] = {
            "episode_id": task["episode_id"], "memory_record_id": records[index]["id"],
            "memory_record_count": index + 1, "memory_path": str(memory),
            "memory_sha256": sha256(memory), "result_path": f"result-{index}",
            "trace_sha256": f"trace-hash-{index}", "round_answers_path": f"answers-{index}",
            "round_answers_sha256": f"answers-hash-{index}",
        }
    status = {"completed": 13, "failed": 0, "pending": 0, "episodes": entries}
    args = SimpleNamespace(snapshot=tmp_path / "frozen", plan=plan)
    frozen = freeze_snapshot(tasks, status, args)
    snapshot_records = json.loads((tmp_path / "frozen" / "memory.json").read_text(encoding="utf-8"))
    assert frozen["record_count"] == 13
    assert len(snapshot_records) == 13
    assert len({row["id"] for row in snapshot_records}) == 13
    assert [row["episode_id"] for row in snapshot_records] == [row["episode_id"] for row in tasks]
    status["completed"] = 12
    with pytest.raises(ValueError, match="incomplete"):
        freeze_snapshot(tasks, status, SimpleNamespace(snapshot=tmp_path / "other", plan=plan))
