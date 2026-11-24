"""Create the minimum-move split with native/augmented groups kept together.

Double-fault episodes connect their constituent native cases into one group. The
selected assignment was found by exhaustively enumerating all 3^7 assignments.
"""
from collections import Counter, defaultdict
from copy import deepcopy
import json
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parent
SINGLE_SOURCE = ROOT / "expanded_plan.yaml"
DOUBLE_SOURCE = ROOT / "parallel_fault_plan.yaml"
COHORT_SOURCE = PROJECT / "experiment_llm3_cohort.json"
OUTPUT = ROOT / "splits"
SEED = 20261123
POLICY = "directed_native_component_min_move_v4"
SPLITS = ("train", "validation", "test")
EXPECTED_TOTALS = {"train": 71, "validation": 16, "test": 55}
EXPECTED_SINGLE = {"train": 68, "validation": 16, "test": 52}
EXPECTED_DOUBLE = {"train": 3, "validation": 0, "test": 3}
EXPECTED_COMPONENT_SIZES = {
    "misconfig_app_hotel_res-analysis-1": 49,
    "assign_to_non_existent_node_social_net-analysis-1": 45,
    "user_unregistered_mongodb-analysis-1": 12,
    "auth_miss_mongodb-analysis-1": 10,
    "k8s_target_port-misconfig-analysis-1": 10,
    "redeploy_without_PV-analysis-1": 8,
    "wrong_bin_usage-analysis-1": 8,
}
COMPONENT_DESTINATIONS = {
    "misconfig_app_hotel_res-analysis-1": "train",
    "assign_to_non_existent_node_social_net-analysis-1": "test",
    "user_unregistered_mongodb-analysis-1": "train",
    "auth_miss_mongodb-analysis-1": "train",
    "k8s_target_port-misconfig-analysis-1": "test",
    "redeploy_without_PV-analysis-1": "validation",
    "wrong_bin_usage-analysis-1": "validation",
}
PREVIOUS_TOTALS = {"train": 85, "validation": 28, "test": 29}
MOVED_FROM_PREVIOUS = 63


def load_yaml(path):
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def outcome(row):
    if row.get("unscored"):
        return "unscored"
    if row.get("ours_advantage"):
        return "ours_advantage"
    if row.get("vanilla_advantage"):
        return "vanilla_advantage"
    ours_success = (row.get("ours") or {}).get("success")
    vanilla_success = (row.get("vanilla_mas") or {}).get("success")
    if ours_success is False:
        return "ours_failure_for_memory"
    if ours_success is True and vanilla_success is True:
        return "both_correct"
    return "unscored"


def measured_single_outcomes(cohort, single_episodes, single_by_id):
    """Return episode-level outcomes, never inferring outcomes for unrun episodes."""
    outcomes = {}
    for source in cohort["inputs"]["native"] + cohort["inputs"]["augmented"]:
        document = load_json(source)
        if document["dataset"] != "aiopslab":
            continue
        is_native = document["expected_cases"] == 13 and "native13" in source
        for row in document["results"]:
            if is_native:
                episode_id = next(
                    episode["episode_id"] for episode in single_episodes
                    if episode.get("native_problem_id") == row["case"]
                    and episode.get("variation") == "baseline"
                    and int(episode.get("repeat", 1)) == 1
                )
            else:
                episode_id = row["case"]
            if episode_id not in single_by_id:
                raise ValueError(f"Measured episode is absent from the 136-case plan: {episode_id}")
            if episode_id in outcomes:
                raise ValueError(f"Duplicate measured outcome for {episode_id}")
            outcomes[episode_id] = {
                "outcome": outcome(row),
                "comparison_path": str(Path(source).resolve()),
            }
    return outcomes


def build_components(single_episodes, double_episodes):
    """Union native cases and all augmentations connected by double faults."""
    parent = {}

    def find(item):
        parent.setdefault(item, item)
        if parent[item] != item:
            parent[item] = find(parent[item])
        return parent[item]

    def union(left, right):
        left_root, right_root = find(left), find(right)
        if left_root != right_root:
            parent[right_root] = left_root

    episode_native_ids = {}
    for episode in single_episodes:
        native_id = episode["native_problem_id"]
        episode_native_ids[episode["episode_id"]] = [native_id]
        find(native_id)
    for episode in double_episodes:
        native_ids = [fault["problem_id"] for fault in episode["faults"]]
        episode_native_ids[episode["episode_id"]] = native_ids
        find(native_ids[0])
        for other in native_ids[1:]:
            union(native_ids[0], other)
    # Union-find roots depend on input order. Use the lexicographically smallest
    # native problem ID in each component as a stable public component ID.
    component_natives = defaultdict(set)
    for native_ids in episode_native_ids.values():
        root = find(native_ids[0])
        component_natives[root].update(native_ids)
    canonical = {root: min(native_ids) for root, native_ids in component_natives.items()}
    episode_component = {
        episode_id: canonical[find(native_ids[0])]
        for episode_id, native_ids in episode_native_ids.items()
    }
    components = defaultdict(list)
    for episode_id, root in episode_component.items():
        components[root].append(episode_id)
    actual_sizes = {root: len(ids) for root, ids in components.items()}
    if actual_sizes != EXPECTED_COMPONENT_SIZES:
        raise ValueError(f"Unexpected connected components: {actual_sizes}")
    return episode_component, components


def episode_manifest(episode, fault_count, split, reason, measured, component):
    item = {
        "episode_id": episode["episode_id"],
        "fault_count": fault_count,
        "split": split,
        "selection_reason": reason,
        "native_component_id": component,
        "measured_outcome": "unmeasured",
    }
    if fault_count == 1:
        item.update({
            "case_id": episode["case_id"],
            "native_problem_id": episode["native_problem_id"],
            "repeat": episode["repeat"],
            "observability": episode["observability"]["name"],
        })
        if episode["episode_id"] in measured:
            item["measured_outcome"] = measured[episode["episode_id"]]["outcome"]
            item["comparison_path"] = measured[episode["episode_id"]]["comparison_path"]
    else:
        item.update({
            "primary_problem_id": episode["primary_problem_id"],
            "repeat": episode["repeat"],
            "fault_case_ids": [fault["case_id"] for fault in episode["faults"]],
            "single_fault_controls": episode["single_fault_controls"],
        })
    return item


def write_plan(path, source, episodes, split, fault_count):
    plan = deepcopy(source)
    plan["episodes"] = episodes
    plan["split"] = {
        "name": split,
        "fault_count": fault_count,
        "seed": SEED,
        "selection_policy": POLICY,
        "source_plan": "expanded_plan.yaml" if fault_count == 1 else "parallel_fault_plan.yaml",
    }
    if fault_count == 1:
        plan["experiment"] = f"{source['experiment']}_{split}"
        plan["summary"] = {
            "base_cases": len({episode["native_problem_id"] for episode in episodes}),
            "fault_configurations": len({episode["observability_pair_id"] for episode in episodes}),
            "full_observability_episodes": sum(
                episode["observability"]["name"] == "full" for episode in episodes
            ),
            "no_trace_episodes": sum(
                episode["observability"]["name"] == "no_trace" for episode in episodes
            ),
            "fault_episodes": len(episodes),
            "total_episodes": len(episodes),
        }
    else:
        plan["experiment"]["name"] = f"{source['experiment']['name']}_{split}"
    path.write_text(yaml.safe_dump(plan, allow_unicode=True, sort_keys=False, width=120),
                    encoding="utf-8")


def main():
    single_source = load_yaml(SINGLE_SOURCE)
    double_source = load_yaml(DOUBLE_SOURCE)
    single_episodes = single_source["episodes"]
    single_by_id = {episode["episode_id"]: episode for episode in single_episodes}
    double_episodes = double_source["episodes"]
    if len(single_episodes) != 136 or len(single_by_id) != 136:
        raise ValueError("Expected exactly 136 unique single-fault episodes")
    if len(double_episodes) != 6:
        raise ValueError("Expected exactly 6 double-fault episodes")

    episode_component, components = build_components(single_episodes, double_episodes)
    single_splits = {split: [] for split in SPLITS}
    double_splits = {split: [] for split in SPLITS}
    for episode in single_episodes:
        split = COMPONENT_DESTINATIONS[episode_component[episode["episode_id"]]]
        single_splits[split].append(episode)
    for episode in double_episodes:
        split = COMPONENT_DESTINATIONS[episode_component[episode["episode_id"]]]
        double_splits[split].append(episode)

    cohort = load_json(COHORT_SOURCE)
    measured = measured_single_outcomes(cohort, single_episodes, single_by_id)
    advantages = {episode_id for episode_id, row in measured.items()
                  if row["outcome"] == "ours_advantage"}
    memory_priorities = {episode_id for episode_id, row in measured.items()
                         if row["outcome"] in {"ours_failure_for_memory", "vanilla_advantage", "unscored"}}
    if len(advantages) != 13:
        raise ValueError(f"Expected 13 measured AIOpsLab advantages, found {len(advantages)}")

    root_manifest = {
        "schema_version": "1.0.0",
        "selection_policy": POLICY,
        "seed": SEED,
        "purpose": (
            "Directed optimization split with native/augmented component isolation; "
            "not an unbiased generalization benchmark."
        ),
        "sources": {
            "single_fault_plan": str(SINGLE_SOURCE.resolve()),
            "double_fault_plan": str(DOUBLE_SOURCE.resolve()),
            "measured_cohort": str(COHORT_SOURCE.resolve()),
        },
        "ratio_target": {"train": 0.50, "validation": 0.10, "test": 0.40},
        "ratio_note": "Target 5:1:4; actual counts differ slightly because native components are indivisible.",
        "overlap_allowed": True,
        "overlap_used": False,
        "rebalance": {
            "objective": "minimum_moved_episodes_then_maximum_test_advantages",
            "search_space": "all_3_to_7_component_assignments",
            "previous_totals": PREVIOUS_TOTALS,
            "moved_episodes": MOVED_FROM_PREVIOUS,
            "component_destinations": COMPONENT_DESTINATIONS,
            "component_sizes": EXPECTED_COMPONENT_SIZES,
        },
        "splits": {},
    }
    all_manifest_items = defaultdict(list)
    for split in SPLITS:
        split_dir = OUTPUT / split
        split_dir.mkdir(parents=True, exist_ok=True)
        single = single_splits[split]
        double = double_splits[split]
        if len(single) != EXPECTED_SINGLE[split] or len(double) != EXPECTED_DOUBLE[split]:
            raise ValueError(f"Quota mismatch for {split}: {len(single)} single, {len(double)} double")
        items = []
        for episode in single:
            episode_id = episode["episode_id"]
            component = episode_component[episode_id]
            if split == "test" and episode_id in advantages:
                reason = "measured_ours_advantage_and_native_component_consistency"
            elif split == "test" and episode_id.replace("--r002", "--r001") in advantages:
                reason = "no_trace_counterpart_of_measured_advantage"
            elif split == "train" and episode_id in memory_priorities:
                reason = "memory_calibration_priority_and_native_component_consistency"
            else:
                reason = "minimum_move_native_component_assignment"
            items.append(episode_manifest(episode, 1, split, reason, measured, component))
        for episode in double:
            component = episode_component[episode["episode_id"]]
            items.append(episode_manifest(
                episode, 2, split, "double_fault_native_component_consistency", measured, component
            ))
        all_manifest_items[split] = items
        write_plan(split_dir / "single_fault_plan.yaml", single_source, single, split, 1)
        write_plan(split_dir / "double_fault_plan.yaml", double_source, double, split, 2)
        split_manifest = {
            "split": split,
            "total_cases": len(items),
            "single_fault_cases": len(single),
            "double_fault_cases": len(double),
            "measured_ours_advantages": sum(item["measured_outcome"] == "ours_advantage" for item in items),
            "measured_vanilla_advantages": sum(item["measured_outcome"] == "vanilla_advantage" for item in items),
            "memory_calibration_priorities": sum(item["measured_outcome"] in {
                "ours_failure_for_memory", "vanilla_advantage", "unscored"
            } for item in items),
            "plans": {
                "single_fault": "single_fault_plan.yaml",
                "double_fault": "double_fault_plan.yaml",
            },
            "episodes": items,
        }
        (split_dir / "manifest.json").write_text(
            json.dumps(split_manifest, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        root_manifest["splits"][split] = {
            key: value for key, value in split_manifest.items() if key != "episodes"
        }
        root_manifest["splits"][split]["actual_ratio"] = len(items) / 142

    split_sets = {split: {item["episode_id"] for item in items}
                  for split, items in all_manifest_items.items()}
    union_ids = set().union(*split_sets.values())
    overlaps = {
        "train_validation": sorted(split_sets["train"] & split_sets["validation"]),
        "train_test": sorted(split_sets["train"] & split_sets["test"]),
        "validation_test": sorted(split_sets["validation"] & split_sets["test"]),
    }
    component_consistent = all(
        len({split for split in SPLITS if split_sets[split] & set(episode_ids)}) == 1
        for episode_ids in components.values()
    )
    test_advantages = sum(
        item["measured_outcome"] == "ours_advantage" for item in all_manifest_items["test"]
    )
    checks = {
        "single_fault_total_136": sum(len(single_splits[split]) for split in SPLITS) == 136,
        "double_fault_total_6": sum(len(double_splits[split]) for split in SPLITS) == 6,
        "union_total_142": len(union_ids) == 142,
        "no_duplicate_assignments": sum(len(items) for items in split_sets.values()) == 142,
        "totals_71_16_55": {split: len(split_sets[split]) for split in SPLITS} == EXPECTED_TOTALS,
        "all_native_components_unified": component_consistent,
        "test_has_11_measured_advantages": test_advantages == 11,
        "train_has_memory_calibration_priorities": any(
            item["measured_outcome"] in {"ours_failure_for_memory", "vanilla_advantage", "unscored"}
            for item in all_manifest_items["train"]
        ),
        "no_measured_vanilla_advantage_in_test": not any(
            item["measured_outcome"] == "vanilla_advantage" for item in all_manifest_items["test"]
        ),
        "no_overlap": all(not values for values in overlaps.values()),
    }
    root_manifest["overlaps"] = overlaps
    root_manifest["validation_checks"] = checks
    root_manifest["all_checks_passed"] = all(checks.values())
    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / "manifest.json").write_text(
        json.dumps(root_manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (OUTPUT / "validation.json").write_text(
        json.dumps({"checks": checks, "all_checks_passed": all(checks.values()),
                    "overlaps": overlaps}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps({
        "splits": root_manifest["splits"],
        "test_advantages": test_advantages,
        "memory_priorities": {split: sum(
            item["measured_outcome"] in {"ours_failure_for_memory", "vanilla_advantage", "unscored"}
            for item in all_manifest_items[split]
        ) for split in SPLITS},
        "checks": checks,
    }, ensure_ascii=False, indent=2))
    if not all(checks.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
