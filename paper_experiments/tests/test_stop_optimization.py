from scripts.optimize_stop_configuration import (
    config_key, equivalence_classes, pareto_mask, selection_for_indices,
)


def row(epsilon, rounds, accuracy, tools, max_rounds=3):
    return {
        "epsilon": epsilon, "max_rounds": max_rounds,
        "single_mean_rounds": rounds, "single_exact_accuracy": accuracy,
        "single_mean_tool_calls": tools,
    }


def test_pareto_analysis_removes_dominated_default():
    rows = [
        row(0.125, 2.0, 0.5, 30, max_rounds=2),
        row(0.175, 2.5, 0.5, 40),
        row(0.3, 2.3, 0.6, 35),
    ]
    assert pareto_mask(rows) == [True, False, True]


def test_pareto_analysis_retains_accuracy_budget_tradeoff():
    rows = [row(0.0, 1.0, 0.4, 20, 1), row(0.3, 2.0, 0.6, 35, 2)]
    assert pareto_mask(rows) == [True, True]


def test_one_se_selection_prefers_cheapest_plateau_and_median_epsilon():
    rows = [
        row(0.0, 2.0, 0.5, 30, 2), row(0.1, 2.0, 0.5, 30, 2),
        row(0.2, 2.0, 0.5, 30, 2), row(0.3, 2.5, 0.5, 33, 3),
    ]
    import numpy as np
    correct = np.array([[1, 0], [1, 0], [1, 0], [1, 0]])
    rounds = np.array([[2, 2], [2, 2], [2, 2], [2, 3]])
    selected = selection_for_indices(np.array([0, 1]), rows, correct, rounds)
    assert rows[selected]["epsilon"] == 0.1
    assert rows[selected]["max_rounds"] == 2


def test_equivalence_classes_use_per_case_behavior_not_aggregate_ties():
    rows = [row(0.0, 2.0, 0.5, 30, 2), row(0.1, 2.0, 0.5, 30, 2)]
    replay = {
        config_key(0.0, 2): [
            {"episode_id": "a", "stop_round": 2, "correct": True, "tool_calls": 20},
            {"episode_id": "b", "stop_round": 2, "correct": False, "tool_calls": 40},
        ],
        config_key(0.1, 2): [
            {"episode_id": "a", "stop_round": 2, "correct": False, "tool_calls": 20},
            {"episode_id": "b", "stop_round": 2, "correct": True, "tool_calls": 40},
        ],
    }
    classes, _ = equivalence_classes(replay, rows)
    assert len(classes) == 2
