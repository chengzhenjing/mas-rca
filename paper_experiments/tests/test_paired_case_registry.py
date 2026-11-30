from scenario_augmentation.paired_cases.build_case_registry import (
    TEST_PLAN,
    build_markdown,
    build_registry,
    load_rows,
)
from scenario_augmentation.paired_cases.case_provenance import NATIVE_SUCCESS_EPISODES


def test_selected_plan_has_thirty_seven_single_version_episodes():
    rows = load_rows(TEST_PLAN)
    by_root = {row["root_cause_id"]: row for row in rows}
    assert len(rows) == len(by_root) == 37
    assert len({row["episode_id"] for row in rows}) == 37
    assert sum(row["category"] == "cross_layer_symptom" for row in rows) == 11
    assert sum(row["category"] == "competing_hypothesis" for row in rows) == 7
    assert sum(row["category"] == "evidence_chain" for row in rows) == 19
    for root_cause_id, row in by_root.items():
        provenance = row["provenance"]
        assert row["episode_id"] == f"{root_cause_id}--r001"
        assert "version" not in row
        assert "initial_experts" not in row["dynamic_design"]
        assert provenance["benchmark_role"] == "selected_test"
        assert provenance["statistics_group"] == root_cause_id
        assert provenance["prior_result_usage"] == "provenance_only_rerun_required"
        assert provenance["old_score_reuse_allowed"] is False
        assert provenance["prior_episodes"]
        assert all(item["suite"] != "chaos" for item in provenance["prior_episodes"])


def test_registry_separates_development_test_exclusions_and_case_studies():
    registry = build_registry()
    for key in ("development_original", "native_transfer_source", "excluded_chaos_cohort"):
        assert registry[key]["cases"] == 13
        assert registry[key]["runs"] == 26
        assert len(registry[key]["items"]) == 13

    selected = registry["selected_test"]
    assert selected["root_causes"] == selected["episodes"] == 37
    assert len(selected["items"]) == 37
    assert selected["episodes_per_root_cause"] == 1
    assert selected["outcome_informed_selection"] is True
    assert selected["old_scores_are_test_results"] is False
    included_successes = {
        previous["episode_id"]
        for item in selected["items"]
        for previous in item["prior_episodes"]
        if previous["episode_id"] in NATIVE_SUCCESS_EPISODES
    }
    assert included_successes == set(NATIVE_SUCCESS_EPISODES)
    for item in selected["items"]:
        assert item["usage"] == "provenance_only_rerun_required"
        assert item["old_score_reuse_allowed"] is False
        for previous in item["prior_episodes"]:
            assert previous["suite"] != "chaos"
            assert previous["ours"] is not None
            assert previous["vanilla_mas"] is not None

    studies = registry["mechanism_case_studies"]
    assert studies["count"] == len(studies["items"]) == 5
    assert studies["include_in_aggregate_accuracy"] is False
    assert all(item["include_in_aggregate_accuracy"] is False for item in studies["items"])
    assert all(item["suite"] != "chaos" for item in studies["items"])

    all_prior_items = (
        registry["development_original"]["items"]
        + registry["native_transfer_source"]["items"]
        + registry["excluded_chaos_cohort"]["items"]
    )
    assert len(all_prior_items) == 39
    markdown = build_markdown(registry)
    assert all(item["episode_id"] in markdown for item in all_prior_items)
    assert "37 根因／37 episodes" in markdown
    assert "Direct" not in markdown
    assert "Indirect" not in markdown
