"""Provenance for the 37-root-cause single-version test pool.

Original AIOpsLab cases are development data. The Chaos Mesh cohort is excluded.
Selection favors mechanisms with prior ours successes and clearly checkable
cross-expert evidence. This outcome-informed rule is disclosed in the registry;
old scores are provenance only and every method must be rerun.
"""

from __future__ import annotations

import copy


PRIOR_COHORT_ROOT = (
    "aiopslab/data/results/paper_experiments/dynamic_single/"
    "20261128_2246_scoped39_observability_paired"
)

NATIVE_SUCCESS_EPISODES = (
    "native_port_compose--r001",
    "native_port_media--r001",
    "native_port_urlshorten--r001",
    "native_port_usermention--r001",
    "native_scale_compose--r001",
    "native_scale_uniqueid--r001",
    "native_node_compose--r001",
)

# Each entry records provenance, not a reusable result for the new episode.
PRIOR_EPISODES = {
    "rc02_scale_zero": {
        "relation": "same_component_and_mechanism",
        "previous": [("native", "native_scale_hometimeline--r001")],
    },
    "rc09_port_vs_listen": {
        "relation": "same_component_and_mechanism",
        "previous": [("original", "target_port_text--baseline--r001")],
    },
    "rc17_port_chain": {
        "relation": "same_component_and_mechanism",
        "previous": [("native", "native_port_urlshorten--r001")],
    },
    "rc23_auth_chain": {
        "relation": "same_mechanism_different_component",
        "previous": [
            ("original", "revoke_auth_mongodb_geo--baseline--r001"),
            ("original", "revoke_auth_mongodb_rate--baseline--r001"),
        ],
    },
    "rc24_port_compose": {
        "relation": "same_component_and_mechanism",
        "previous": [("native", "native_port_compose--r001")],
    },
    "rc28_scale_uniqueid": {
        "relation": "same_component_and_mechanism",
        "previous": [("native", "native_scale_uniqueid--r001")],
    },
    "rc29_node_compose": {
        "relation": "same_component_and_mechanism",
        "previous": [("native", "native_node_compose--r001")],
    },
    "rc30_port_user": {
        "relation": "same_component_and_mechanism",
        "previous": [("original", "target_port_user--baseline--r001")],
    },
    "rc31_port_post_storage": {
        "relation": "same_component_and_mechanism",
        "previous": [("original", "target_port_post_storage--baseline--r001")],
    },
    "rc32_port_nginx": {
        "relation": "same_mechanism_different_component",
        "previous": [("original", "target_port_text--baseline--r001")],
    },
    "rc33_port_user_memcached": {
        "relation": "same_mechanism_different_component",
        "previous": [("original", "target_port_user--baseline--r001")],
    },
    "rc34_port_user_mongodb": {
        "relation": "same_mechanism_different_component",
        "previous": [("original", "target_port_post_storage--baseline--r001")],
    },
    "rc39_node_text": {
        "relation": "same_mechanism_different_component",
        "previous": [("native", "native_node_compose--r001")],
    },
}

# New component transfers all point to a prior ours joint-success mechanism.
# They are source references only, not evidence that the new episodes passed.
for _root_id in (
    "rc40_port_social_graph_mongodb",
    "rc41_port_social_graph_redis",
    "rc42_port_home_timeline_redis",
    "rc43_port_post_storage_mongodb",
    "rc44_port_user_timeline",
    "rc45_port_user_timeline_redis",
    "rc46_port_user_timeline_mongodb",
    "rc47_port_url_shorten_mongodb",
    "rc48_port_media_mongodb",
):
    PRIOR_EPISODES[_root_id] = {
        "relation": "same_mechanism_different_component",
        "previous": [("native", "native_port_urlshorten--r001")],
    }
for _root_id in (
    "rc49_scale_text",
    "rc52_scale_user_timeline",
    "rc53_scale_media_frontend",
):
    PRIOR_EPISODES[_root_id] = {
        "relation": "same_mechanism_different_component",
        "previous": [("native", "native_scale_compose--r001")],
    }
for _root_id in (
    "rc54_node_media",
    "rc55_node_url_shorten",
    "rc56_node_post_storage",
):
    PRIOR_EPISODES[_root_id] = {
        "relation": "same_mechanism_different_component",
        "previous": [("native", "native_node_compose--r001")],
    }

# Result-informed replacements are valid for development/validation only. The
# previous episodes provide mechanism provenance, never reusable new scores.
PRIOR_EPISODES.update({
    "rc57_port_social_graph": {
        "relation": "same_mechanism_different_component",
        "previous": [("native", "native_port_urlshorten--r001")],
        "selection_basis": "outcome_informed_validation_replacement",
        "replacement_of": "rc50_scale_post_storage",
        "replacement_reason": "ours_loss_threshold_stop",
    },
    "rc58_port_home_timeline": {
        "relation": "same_mechanism_different_component",
        "previous": [("original", "target_port_post_storage--baseline--r001")],
        "selection_basis": "outcome_informed_validation_replacement",
        "replacement_of": "rc35_scale_user",
        "replacement_reason": "ours_loss_no_calibration",
    },
    "rc59_port_media_memcached": {
        "relation": "same_mechanism_different_component",
        "previous": [("original", "target_port_text--baseline--r001")],
        "selection_basis": "outcome_informed_validation_replacement",
        "replacement_of": "rc51_scale_social_graph",
        "replacement_reason": "ours_loss_no_calibration",
    },
    "rc60_port_unique_id": {
        "relation": "same_mechanism_different_component",
        "previous": [("native", "native_port_usermention--r001")],
        "selection_basis": "outcome_informed_validation_replacement",
        "replacement_of": "rc25_port_media",
        "replacement_reason": "both_wrong_threshold_stop",
    },
    "rc61_port_media_frontend": {
        "relation": "same_mechanism_different_component",
        "previous": [("native", "native_port_media--r001")],
        "selection_basis": "outcome_informed_validation_replacement",
        "replacement_of": "rc26_port_usermention",
        "replacement_reason": "both_wrong_threshold_stop",
    },
    "rc62_scale_url_shorten": {
        "relation": "same_mechanism_different_component",
        "previous": [("native", "native_scale_uniqueid--r001")],
        "selection_basis": "outcome_informed_validation_replacement",
        "replacement_of": "rc27_scale_compose",
        "replacement_reason": "both_wrong_threshold_stop",
    },
    "rc63_node_home_timeline": {
        "relation": "same_mechanism_different_component",
        "previous": [("native", "native_node_compose--r001")],
        "selection_basis": "outcome_informed_validation_replacement",
        "replacement_of": "rc36_scale_media",
        "replacement_reason": "both_wrong_no_calibration",
    },
    "rc64_node_social_graph": {
        "relation": "same_mechanism_different_component",
        "previous": [("native", "native_node_compose--r001")],
        "selection_basis": "outcome_informed_validation_replacement",
        "replacement_of": "rc37_scale_usermention",
        "replacement_reason": "both_wrong_no_calibration",
    },
    "rc65_node_user_timeline": {
        "relation": "same_mechanism_different_component",
        "previous": [("native", "native_node_compose--r001")],
        "selection_basis": "outcome_informed_validation_replacement",
        "replacement_of": "rc38_node_user",
        "replacement_reason": "both_wrong_no_calibration",
    },
})

MECHANISM_CASE_STUDIES = [
    ("original", "target_port_user--baseline--r001"),
    ("native", "native_node_compose--r001"),
    ("native", "native_port_compose--r001"),
    ("native", "native_port_urlshorten--r001"),
    ("native", "native_scale_uniqueid--r001"),
]


def provenance_for(root_cause_id: str) -> dict:
    """Return source metadata without embedding old scores in model inputs."""
    item = PRIOR_EPISODES[root_cause_id]
    previous = [
        {"suite": suite, "episode_id": episode_id}
        for suite, episode_id in item["previous"]
    ]
    native_success = any(
        source["suite"] == "native" and source["episode_id"] in NATIVE_SUCCESS_EPISODES
        for source in previous
    )
    original_success = any(
        source["suite"] == "original"
        and source["episode_id"] in ORIGINAL_JOINT_SUCCESS_EPISODES
        for source in previous
    )
    if native_success or original_success:
        selection_basis = "prior_ours_joint_success_or_successful_mechanism_transfer"
    else:
        selection_basis = "retained_non_chaos_fault_structure"
    result = {
        "benchmark_role": "selected_test",
        "statistics_group": root_cause_id,
        "selection_basis": item.get("selection_basis", selection_basis),
        "prior_result_usage": "provenance_only_rerun_required",
        "relation_to_prior_cohort": item["relation"],
        "prior_episodes": previous,
        "old_score_reuse_allowed": False,
        "final_holdout": False,
    }
    for key in ("replacement_of", "replacement_reason"):
        if key in item:
            result[key] = item[key]
    return result


ORIGINAL_JOINT_SUCCESS_EPISODES = {
    "assign_nonexistent_node_user--baseline--r001",
    "auth_miss_url_shorten_mongodb--baseline--r001",
    "target_port_user--baseline--r001",
    "target_port_text--baseline--r001",
    "target_port_post_storage--baseline--r001",
    "misconfig_app_geo--baseline--r001",
    "scale_pod_zero_user--baseline--r001",
}


def case_study_provenance() -> list[dict]:
    return copy.deepcopy([
        {"suite": suite, "episode_id": episode_id}
        for suite, episode_id in MECHANISM_CASE_STUDIES
    ])
