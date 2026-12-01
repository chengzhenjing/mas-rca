import pytest

from scripts.replay_selected37_low_gain import replay
from scripts.run_original_stop_replay import empty_cost


def answer(name):
    return {
        "component": {"namespace": "ns", "kind": "Deployment", "name": name},
        "system_level": "Virtualization",
        "fault_type": "Operation Error",
        "confidence": 0.8,
    }


def make_case(names=("api", "api", "api", "api"), deltas=(0.1, 0.1, 0.1, None), reset_first=True):
    rounds = []
    for index, (name, delta) in enumerate(zip(names, deltas), 1):
        decision = {} if delta is None else {"delta_hat": delta}
        if index == 1 and reset_first:
            decision["streak_reset"] = "team_adjusted_observation_window"
        rounds.append({
            "round": index,
            "answer": answer(name),
            "confidence": 0.8,
            "delta_hat": delta,
            "decision": decision,
            "correct": {
                "joint": index >= 3,
                "component": index >= 3,
                "system_level": index >= 3,
                "fault_type": index >= 3,
            },
            "cost": {
                **empty_cost(),
                "llm_calls": 2,
                "in_tokens": 100,
                "out_tokens": 20,
                "llm_seconds": 1.5,
                "tool_calls": index,
            },
        })
    return {
        "episode_id": "case",
        "setup_cost": {**empty_cost(), "llm_calls": 1, "in_tokens": 50, "out_tokens": 10},
        "rounds": rounds,
    }


def test_team_reset_and_top1_are_independently_replayable():
    case = make_case()
    preserved = replay(case, require_same_top=False, epsilon=0.15)
    removed = replay(
        case, require_same_top=False, epsilon=0.15, reset_on_team_adjustment=False,
    )
    assert preserved["stop_round"] == 3
    assert removed["stop_round"] == 2
    assert removed["correct"]["joint"] is False
    assert removed["cost"]["tool_calls"] == 3
    assert removed["cost"]["llm_calls"] == 5
    assert removed["cost"]["in_tokens"] == 250


def test_removing_top1_can_stop_before_answer_stabilizes():
    case = make_case(names=("api", "db", "db", "db"), reset_first=False)
    stable = replay(case, require_same_top=True, epsilon=0.15, reset_on_team_adjustment=False)
    unstable = replay(case, require_same_top=False, epsilon=0.15, reset_on_team_adjustment=False)
    assert stable["stop_round"] == 3
    assert unstable["stop_round"] == 2
    assert unstable["answer_key"][2] == "db"


def test_threshold_is_strict_and_budget_exhaustion_has_no_early_stop():
    case = make_case(deltas=(0.15, 0.15, 0.15, None), reset_first=False)
    at_threshold = replay(case, require_same_top=False, epsilon=0.15)
    assert at_threshold["stop_round"] == 4
    assert at_threshold["early_stop"] is False
    assert at_threshold["stop_reason"] == "round_budget"
    above_threshold = replay(case, require_same_top=False, epsilon=0.150001)
    assert above_threshold["stop_round"] == 2
    assert above_threshold["early_stop"] is True


def test_missing_recorded_suffix_is_rejected_instead_of_imputed():
    case = make_case(deltas=(0.2, 0.2))
    case["rounds"] = case["rounds"][:2]
    with pytest.raises(ValueError, match="without a replayed stop"):
        replay(case, require_same_top=False, epsilon=0.15, reset_on_team_adjustment=False)
