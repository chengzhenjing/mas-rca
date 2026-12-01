from collections import Counter

import yaml

from scenario_augmentation.chaos_workflow.build_controls import (
    CONTROL_DIR,
    CONTROL_PLAN,
    DUAL_PLAN,
    EXPANDED_DIR,
    RETAINED_EPISODE_IDS,
    ROOT,
    build,
)
from scenario_augmentation.chaos_workflow.workflow_faults import WorkflowFaultEpisode


REMOVED_EPISODES = {
    "chaos_wf_partition_user__podkill_media--r001",
    "chaos_wf_delay_nginx__cpustress_user--r001",
}
CHAOS_KEYS = {
    "NetworkChaos": "networkChaos",
    "PodChaos": "podChaos",
    "StressChaos": "stressChaos",
    "DNSChaos": "dnsChaos",
    "TimeChaos": "timeChaos",
}


def load_yaml(path):
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def test_plan_has_36_balanced_cases_and_36_deduplicated_controls():
    dual = load_yaml(DUAL_PLAN)
    controls = load_yaml(CONTROL_PLAN)
    rows = dual["episodes"]
    control_rows = controls["episodes"]
    controls_by_id = {row["episode_id"]: row for row in control_rows}

    assert len(rows) == 36
    assert RETAINED_EPISODE_IDS <= {row["episode_id"] for row in rows}
    assert not REMOVED_EPISODES & {row["episode_id"] for row in rows}
    assert len(control_rows) == len(controls_by_id) == 36
    assert Counter(row["category"] for row in rows) == {
        "cross_layer_symptom": 12,
        "competing_hypothesis": 12,
        "evidence_chain": 12,
    }
    assert Counter(row["transfer_type"] for row in control_rows) == {
        "dual_fault_control": 27,
        "system_level_transfer": 9,
    }

    referenced_controls = []
    all_fault_ids = []
    for row in rows:
        assert len(row["faults"]) == len(row["templates"]) == 2
        assert len({fault["component"]["name"] for fault in row["faults"]}) == 2
        assert len(row["single_fault_controls"]) == 2
        assert len(row["observability_checks"]) == 2
        assert len(set(row["single_fault_controls"])) == 2
        assert row["observability_admission"]["status"] == "pending_live_validation"
        assert row["observability_admission"]["main_method_comparison"] is False
        checks_by_fault = {check["fault_id"]: check for check in row["observability_checks"]}
        assert set(checks_by_fault) == {fault["fault_id"] for fault in row["faults"]}

        for fault in row["faults"]:
            check = checks_by_fault[fault["fault_id"]]
            assert check["verification_status"] == "pending_live_validation"
            assert check["control_episode_id"] in row["single_fault_controls"]
            control = controls_by_id[check["control_episode_id"]]
            assert row["episode_id"] in control["control_for"]
            assert row["category"] in control["categories"]
            assert len(control["faults"]) == len(control["templates"]) == 1
            control_fault = control["faults"][0]
            assert control_fault["fault_id"] == fault["fault_id"]
            for key in ("component", "system_level", "fault_type"):
                assert control_fault[key] == fault[key]
            referenced_controls.append(control["episode_id"])
            all_fault_ids.append(fault["fault_id"])

    assert len(referenced_controls) == 72
    assert set(referenced_controls) == set(controls_by_id)
    assert len(set(all_fault_ids)) == 36


def test_all_dual_workflows_match_plan_and_target_the_declared_components():
    rows = load_yaml(DUAL_PLAN)["episodes"]
    assert len(list(EXPANDED_DIR.glob("*.yaml"))) == 30
    for row in rows:
        workflow = load_yaml(ROOT / row["workflow_yaml"])
        assert workflow["metadata"]["name"] == row["workflow_name"]
        entry = next(
            item for item in workflow["spec"]["templates"]
            if item["name"] == workflow["spec"]["entry"]
        )
        assert entry["templateType"] == "Parallel"
        assert entry["children"] == [item["name"] for item in row["templates"]]
        actual_templates = {item["name"]: item for item in workflow["spec"]["templates"]}
        for fault, template_ref in zip(row["faults"], row["templates"], strict=True):
            template = actual_templates[template_ref["name"]]
            chaos = template[CHAOS_KEYS[template["templateType"]]]
            assert chaos["selector"]["labelSelectors"]["app"] == fault["component"]["name"]
            if template["templateType"] == "PodChaos" and chaos["action"] == "container-kill":
                assert chaos["containerNames"] == [fault["component"]["name"]]


def test_27_generated_control_workflows_each_have_a_single_fault_entry():
    controls = load_yaml(CONTROL_PLAN)["episodes"]
    generated = [row for row in controls if row["transfer_type"] == "dual_fault_control"]
    assert len(generated) == 27
    expected_paths = {CONTROL_DIR / f"{row['case_id']}.yaml" for row in generated}
    assert set(CONTROL_DIR.glob("*.yaml")) == expected_paths

    for row in generated:
        workflow = load_yaml(ROOT / row["workflow_yaml"])
        assert workflow["metadata"]["name"] == row["workflow_name"]
        assert len(workflow["spec"]["templates"]) == 1
        selected = workflow["spec"]["templates"][0]
        assert workflow["spec"]["entry"] == selected["name"] == row["templates"][0]["name"]
        assert selected["templateType"] != "Parallel"
        assert "children" not in selected
        chaos = selected[CHAOS_KEYS[selected["templateType"]]]
        assert chaos["selector"]["labelSelectors"]["app"] == row["faults"][0]["component"]["name"]


def test_workflow_episode_loads_all_dual_and_single_rows_and_preserves_metadata():
    dual_rows = load_yaml(DUAL_PLAN)["episodes"]
    control_rows = load_yaml(CONTROL_PLAN)["episodes"]
    for row in dual_rows:
        episode = WorkflowFaultEpisode(row)
        assert episode.root_cause_count == 2
        assert len(episode.ground_truth["root_causes"]) == 2
        for key in (
            "category",
            "category_rationale",
            "interaction_relation",
            "observability_checks",
            "observability_admission",
        ):
            assert episode.report[key] == row[key]
    for row in control_rows:
        episode = WorkflowFaultEpisode(row)
        assert episode.root_cause_count == 1
        assert episode.ground_truth["fault_id"] == row["faults"][0]["fault_id"]
        assert len(episode.templates) == 1


def test_control_builder_is_idempotent_with_expanded_36_case_plan():
    dual, controls, workflows = build()
    assert dual == load_yaml(DUAL_PLAN)
    assert controls == load_yaml(CONTROL_PLAN)
    assert len(workflows) == 57
    assert len([path for path in workflows if EXPANDED_DIR in path.parents]) == 30
    assert len([path for path in workflows if CONTROL_DIR in path.parents]) == 27
