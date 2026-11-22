import math

from scripts.tune_extended_stop_hyperparameters import FULL_GRID, ROUND_GRID
from scripts.tune_stop_hyperparameters import replay


def five_round_case(delta=0.4):
    answer = {
        "component": {"namespace": "ns", "kind": "Deployment", "name": "api"},
        "system_level": "Application", "fault_type": "Misconfiguration",
    }
    return {
        "rounds": [
            {"round": index, "answer": answer,
             "decision": {} if index == 5 else {"delta_hat": delta},
             "tool_calls": index}
            for index in range(1, 6)
        ],
        "correct": [False, False, False, True, True],
        "root_f1": [None] * 5,
    }


def test_extended_grid_covers_five_rounds_and_full_probability_range():
    assert ROUND_GRID == [1, 2, 3, 4, 5]
    assert len(FULL_GRID) == 20
    assert FULL_GRID[0] == 0 and FULL_GRID[-1] == 1
    assert all(0 <= epsilon <= 1 for epsilon in FULL_GRID)


def test_four_and_five_round_replay_uses_later_observed_rounds():
    case = five_round_case()
    assert replay(case, 0.0, 4)["stop_round"] == 4
    result = replay(case, 0.0, 5)
    assert result["stop_round"] == 5
    assert result["correct"] is True
    assert result["tool_calls"] == 15


def test_high_epsilon_still_requires_two_consecutive_low_gain_rounds():
    stopped = replay(five_round_case(), 0.5, 5)
    assert stopped["stop_round"] == 2
    strict_boundary = replay(five_round_case(delta=0.4), 0.4, 5)
    assert strict_boundary["stop_round"] == 5
    just_above = replay(five_round_case(delta=0.4), math.nextafter(0.4, math.inf), 5)
    assert just_above["stop_round"] == 2
