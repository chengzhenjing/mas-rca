"""Independently load split episodes and verify native-component isolation."""
from collections import defaultdict
import json
from pathlib import Path

import yaml

from scenario_augmentation.episode import Episode
from scenario_augmentation.parallel_faults import ParallelFaultEpisode
from scenario_augmentation.parallel_faults import load_episode as load_parallel_episode
from scenario_augmentation.target_topology_adapter import load_episode as load_single_episode


ROOT = Path(__file__).resolve().parent
SPLITS = ROOT / "splits"
EXPECTED = {"train": (68, 3), "validation": (16, 0), "test": (52, 3)}


def load_yaml(path):
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def episode_map(path):
    return {row["episode_id"]: row for row in load_yaml(path)["episodes"]}


def native_component_splits(source_single, source_double, seen):
    """Return each double-fault-connected native component's split membership."""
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

    episode_natives = {}
    for episode_id, row in source_single.items():
        native_id = row["native_problem_id"]
        find(native_id)
        episode_natives[episode_id] = [native_id]
    for episode_id, row in source_double.items():
        native_ids = [fault["problem_id"] for fault in row["faults"]]
        find(native_ids[0])
        for other in native_ids[1:]:
            union(native_ids[0], other)
        episode_natives[episode_id] = native_ids

    component_memberships = defaultdict(set)
    component_sizes = defaultdict(int)
    for episode_id, native_ids in episode_natives.items():
        root = find(native_ids[0])
        component_memberships[root].add(seen[episode_id])
        component_sizes[root] += 1
    assert sorted(component_sizes.values()) == [8, 8, 10, 10, 12, 45, 49]
    return component_memberships


def main():
    source_single = episode_map(ROOT / "expanded_plan.yaml")
    source_double = episode_map(ROOT / "parallel_fault_plan.yaml")
    seen = {}
    loaded_single = 0
    loaded_double = 0
    unchanged = True
    split_counts = {}
    for split, (single_count, double_count) in EXPECTED.items():
        directory = SPLITS / split
        single_path = directory / "single_fault_plan.yaml"
        double_path = directory / "double_fault_plan.yaml"
        single = episode_map(single_path)
        double = episode_map(double_path)
        assert len(single) == single_count, (split, len(single))
        assert len(double) == double_count, (split, len(double))
        manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
        manifest_ids = {row["episode_id"] for row in manifest["episodes"]}
        assert len(manifest["episodes"]) == len(manifest_ids)
        assert manifest_ids == set(single) | set(double)
        assert manifest["total_cases"] == single_count + double_count
        for episode_id, row in single.items():
            assert episode_id not in seen, f"Duplicate episode: {episode_id}"
            seen[episode_id] = split
            unchanged = unchanged and row == source_single[episode_id]
            loaded_row = load_single_episode(single_path, episode_id)
            Episode(loaded_row)
            loaded_single += 1
        for episode_id, row in double.items():
            assert episode_id not in seen, f"Duplicate episode: {episode_id}"
            seen[episode_id] = split
            unchanged = unchanged and row == source_double[episode_id]
            loaded_row = load_parallel_episode(double_path, episode_id)
            ParallelFaultEpisode(loaded_row)
            loaded_double += 1
        split_counts[split] = {
            "single": single_count,
            "double": double_count,
            "total": single_count + double_count,
            "measured_ours_advantages": manifest["measured_ours_advantages"],
            "memory_calibration_priorities": manifest["memory_calibration_priorities"],
        }
    component_memberships = native_component_splits(source_single, source_double, seen)
    unified_components = sum(len(memberships) == 1 for memberships in component_memberships.values())
    checks = {
        "all_136_single_episodes_loaded": loaded_single == 136,
        "all_6_double_episodes_loaded": loaded_double == 6,
        "exact_source_union": set(seen) == set(source_single) | set(source_double),
        "all_episode_definitions_unchanged": unchanged,
        "all_7_native_components_unified": unified_components == 7,
        "test_has_11_measured_advantages": split_counts["test"]["measured_ours_advantages"] == 11,
        "train_has_3_memory_priorities": split_counts["train"]["memory_calibration_priorities"] == 3,
    }
    payload = {
        "split_counts": split_counts,
        "loaded_single_episodes": loaded_single,
        "loaded_double_episodes": loaded_double,
        "native_components": unified_components,
        "checks": checks,
        "all_checks_passed": all(checks.values()),
    }
    output = SPLITS / "loader_validation.json"
    output.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    if not payload["all_checks_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
