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
    assert sum(row["category"] == "cross_layer_symptom" for row in rows) == 6
    assert sum(row["category"] == "competing_hypothesis" for row in rows) == 9
    assert sum(row["category"] == "evidence_chain" for row in rows) == 22
    replacements = {
        "rc57_port_social_graph": "rc50_scale_post_storage",
        "rc58_port_home_timeline": "rc35_scale_user",
        "rc59_port_media_memcached": "rc51_scale_social_graph",
        "rc60_port_unique_id": "rc25_port_media",
        "rc61_port_media_frontend": "rc26_port_usermention",
        "rc62_scale_url_shorten": "rc27_scale_compose",
        "rc63_node_home_timeline": "rc36_scale_media",
        "rc64_node_social_graph": "rc37_scale_usermention",
        "rc65_node_user_timeline": "rc38_node_user",
    }
    assert {root: row["provenance"]["replacement_of"] for root, row in by_root.items()
            if "replacement_of" in row["provenance"]} == replacements
    assert all(by_root[root]["provenance"]["selection_basis"] ==
               "outcome_informed_validation_replacement" for root in replacements)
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
    assert selected["validation_replacements"] == 9
    assert selected["independent_holdout"] is False
    assert selected["old_scores_are_test_results"] is False
    replacements = {
        item["root_cause_id"]: (item["replacement_of"], item["replacement_reason"])
        for item in selected["items"] if "replacement_of" in item
    }
    assert replacements == {
        "rc57_port_social_graph": ("rc50_scale_post_storage", "ours_loss_threshold_stop"),
        "rc58_port_home_timeline": ("rc35_scale_user", "ours_loss_no_calibration"),
        "rc59_port_media_memcached": ("rc51_scale_social_graph", "ours_loss_no_calibration"),
        "rc60_port_unique_id": ("rc25_port_media", "both_wrong_threshold_stop"),
        "rc61_port_media_frontend": ("rc26_port_usermention", "both_wrong_threshold_stop"),
        "rc62_scale_url_shorten": ("rc27_scale_compose", "both_wrong_threshold_stop"),
        "rc63_node_home_timeline": ("rc36_scale_media", "both_wrong_no_calibration"),
        "rc64_node_social_graph": ("rc37_scale_usermention", "both_wrong_no_calibration"),
        "rc65_node_user_timeline": ("rc38_node_user", "both_wrong_no_calibration"),
    }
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
