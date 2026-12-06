from pathlib import Path

from scenario_augmentation.rca60.case_profile import MATCHED_BRANCH, profile_episode
from scenario_augmentation.rca60.evaluation import expand_groups
from scenario_augmentation.rca60.manifests import manifest_for_episode, validate_manifest
from scenario_augmentation.rca60.runtime import EPISODE_ANNOTATION, fault_patch


def test_matched_branch_has_independent_fault_locations_and_stable_topology():
    plan = Path(__file__).resolve().parents[1] / "scenario_augmentation/rca60/generated/plan.yaml"
    source = expand_groups(plan, ["g004"])
    cases = [profile_episode(row, MATCHED_BRANCH) for row in source]

    assert [profile_episode(row, MATCHED_BRANCH) for row in source] == cases
    assert all(row["ground_truth"]["component"]["name"] == "payment" for row in source)
    assert all(row["topology"] == cases[0]["topology"] for row in cases)

    for row in cases:
        topology = row["topology"]
        affected = row["ground_truth"]["component"]["name"]
        control = topology["background_chain"][-1]
        assert affected in topology["main_chain"][2:]
        assert control not in topology["main_chain"]
        assert row["faults"][0]["component"]["name"] == affected
        assert set(row["incident_ticket"]["services"]) == set(topology["services"])
        assert all(name.startswith("svc-") for name in topology["services"] if name != "frontend")
        validate_manifest(manifest_for_episode(row), row)

        affected_kind, affected_patch = fault_patch(row)
        control_kind, control_patch = fault_patch(row, target=control)
        assert affected_kind == control_kind
        assert affected_patch["metadata"]["annotations"][EPISODE_ANNOTATION] == row["episode_id"]
        assert "annotations" not in control_patch["metadata"]
        if row["faults"][0]["mechanism"] == "service_selector":
            assert affected_patch["spec"]["selector"] == {"app": f"{affected}-missing"}
            assert control_patch["spec"]["selector"] == {"app": f"{control}-missing"}
        else:
            assert affected_patch["spec"] == control_patch["spec"]
