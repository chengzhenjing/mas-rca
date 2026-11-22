import math

import pytest

from paper_experiments.common import config_for
from scripts.tune_stop_hyperparameters import answer_key, replay, single_correct


def answer(name="api", fault="Misconfiguration"):
    return {
        "component": {"namespace": "ns", "kind": "Deployment", "name": name},
        "system_level": "Application", "fault_type": fault,
    }


def case(deltas=(0.1, 0.1, None), names=("api", "api", "api")):
    return {
        "rounds": [
            {"round": index + 1, "answer": answer(names[index]),
             "decision": {} if delta is None else {"delta_hat": delta}, "tool_calls": 4}
            for index, delta in enumerate(deltas)
        ],
        "correct": [False, True, True], "root_f1": [None, None, None],
    }


def test_delta_replay_uses_strict_threshold_and_streak():
    row = case()
    assert replay(row, 0.1, 3)["stop_round"] == 3
    stopped = replay(row, math.nextafter(0.1, math.inf), 3)
    assert stopped["stop_round"] == 2
    assert stopped["early_stop"] is True
    assert stopped["correct"] is True
    assert stopped["tool_calls"] == 8


def test_delta_replay_resets_streak_when_top1_changes():
    row = replay(case(names=("api", "db", "db")), 0.2, 3)
    assert row["stop_round"] == 3
    assert row["stop_reason"] == "round_budget"


def test_max_rounds_cap_overrides_saved_three_round_trajectory():
    row = replay(case(), 0.2, 1)
    assert row["stop_round"] == 1
    assert row["correct"] is False
    assert row["tool_calls"] == 4


def test_answer_identity_and_single_scoring_include_all_labels():
    truth = {
        "component": {"namespace": "NS", "kind": "Deployment", "name": "API"},
        "system_level": "application", "fault_type": "Misconfiguration",
    }
    assert single_correct(answer(), truth)
    assert not single_correct(answer(fault="Operation Error"), truth)
    assert answer_key(answer()) != answer_key(answer(fault="Operation Error"))


def test_single_scoring_treats_component_as_not_applicable_when_truth_has_none():
    truth = {"component": None, "system_level": "Application", "fault_type": "Operation Error"}
    assert single_correct(answer(fault="Operation Error"), truth)
    assert not single_correct(answer(fault="Misconfiguration"), truth)


def test_config_for_accepts_explicit_epsilon_and_validates_range():
    assert config_for(epsilon=0.125).epsilon == 0.125
    assert config_for().max_rounds == 2
    assert config_for().epsilon == 0.125
    assert config_for(max_rounds=3, epsilon=0.3).max_rounds == 3
    with pytest.raises(ValueError, match="epsilon"):
        config_for(epsilon=-0.01)
