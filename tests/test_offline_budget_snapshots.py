from scripts.summarize_strategy_simulation import last_available


def test_budget_counts_no_complete_snapshot_as_abstention():
    rows = [{'round': 1, 'tokens': 100, 'prediction': {'labels': 'opaque'}}]
    assert last_available(rows, 99, 'tokens') is None
    assert last_available(rows, 100, 'tokens')['round'] == 1


def test_incomplete_or_over_budget_round_does_not_replace_prior_answer():
    rows = [{'round': 1, 'tokens': 100, 'prediction': {'labels': 'opaque'}},
            {'round': 2, 'tokens': 150, 'prediction': None},
            {'round': 3, 'tokens': 250, 'prediction': {'labels': 'another'}}]
    assert last_available(rows, 200, 'tokens')['round'] == 1
    assert last_available(rows, 250, 'tokens')['round'] == 3


def test_budget_selector_has_no_success_or_ground_truth_input():
    rows = [{'round': 1, 'queries': 10, 'prediction': {'labels': 'first'}},
            {'round': 2, 'queries': 20, 'prediction': {'labels': 'second'}}]
    assert last_available(rows, 20, 'queries')['prediction']['labels'] == 'second'
