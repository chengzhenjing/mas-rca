from scenario_augmentation.dynamic_single.analyze_dynamic import SUITES
from scenario_augmentation.dynamic_single.run_paired import suite_rows


def test_original_suite_has_thirteen_full_observability_cases_only():
    rows = suite_rows("original")
    assert len(rows) == 13
    assert len({row["case_id"] for row in rows}) == 13
    assert all(row["observability"]["name"] == "full" for row in rows)
    assert all(row["repeat"] == 1 for row in rows)
    assert all(row["episode_id"].endswith("--r001") for row in rows)


def test_dynamic_analysis_includes_original_suite():
    assert "original" in SUITES
