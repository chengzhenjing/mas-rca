"""Independently load and validate every generated split episode."""
import json
from pathlib import Path

import yaml

from scenario_augmentation.episode import Episode
from scenario_augmentation.parallel_faults import ParallelFaultEpisode
from scenario_augmentation.parallel_faults import load_episode as load_parallel_episode
from scenario_augmentation.target_topology_adapter import load_episode as load_single_episode


ROOT = Path(__file__).resolve().parent
SPLITS = ROOT / "splits"
EXPECTED = {"train": (81, 4), "validation": (27, 1), "test": (28, 1)}


def load_yaml(path):
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def episode_map(path):
    return {row["episode_id"]: row for row in load_yaml(path)["episodes"]}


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
    checks = {
        "all_136_single_episodes_loaded": loaded_single == 136,
        "all_6_double_episodes_loaded": loaded_double == 6,
        "exact_source_union": set(seen) == set(source_single) | set(source_double),
        "all_episode_definitions_unchanged": unchanged,
        "test_has_13_measured_advantages": split_counts["test"]["measured_ours_advantages"] == 13,
        "train_has_7_memory_priorities": split_counts["train"]["memory_calibration_priorities"] == 7,
    }
    payload = {
        "split_counts": split_counts,
        "loaded_single_episodes": loaded_single,
        "loaded_double_episodes": loaded_double,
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
