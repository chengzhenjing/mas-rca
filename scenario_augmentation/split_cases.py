"""Split 136 single-fault and 6 double-fault episodes into directed 60/20/20 plans."""
from collections import defaultdict
from copy import deepcopy
import hashlib
import json
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parent
SINGLE_SOURCE = ROOT / "expanded_plan.yaml"
DOUBLE_SOURCE = ROOT / "parallel_fault_plan.yaml"
COHORT_SOURCE = PROJECT / "experiment_llm3_cohort.json"
OUTPUT = ROOT / "splits"
SEED = 20261120
QUOTAS = {"train": 85, "validation": 28, "test": 29}
SINGLE_QUOTAS = {"train": 81, "validation": 27, "test": 28}
DOUBLE_QUOTAS = {"train": 4, "validation": 1, "test": 1}
DOUBLE_TEST = "parallel_social_node_user__port_text--r001"
DOUBLE_VALIDATION = "parallel_hotel_misconfig_geo__revoke_rate--r001"
TEST_QUOTA_FILLERS = {
    "revoke_auth_mongodb_geo--baseline--r001",
    "revoke_auth_mongodb_geo--baseline--r002",
}
TRAIN_FORCED_EPISODES = {
    "assign_nonexistent_node_user--workload-burst--r001",
    "assign_nonexistent_node_user--workload-burst--r002",
}


def load_yaml(path):
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def stable_key(value):
    return hashlib.sha256(f"{SEED}:{value}".encode("utf-8")).hexdigest()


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


def measured_single_outcomes(cohort):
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
                    episode["episode_id"] for episode in SINGLE_EPISODES
                    if episode.get("native_problem_id") == row["case"]
                    and episode.get("variation") == "baseline"
                    and int(episode.get("repeat", 1)) == 1
                )
            else:
                episode_id = row["case"]
            if episode_id not in SINGLE_BY_ID:
                raise ValueError(f"Measured episode is absent from the 136-case plan: {episode_id}")
            if episode_id in outcomes:
                raise ValueError(f"Duplicate measured outcome for {episode_id}")
            outcomes[episode_id] = {
                "outcome": outcome(row),
                "comparison_path": str(Path(source).resolve()),
            }
    return outcomes


def stratified_validation(candidates, count):
    """Round-robin across fault case IDs with deterministic within-case ordering."""
    groups = defaultdict(list)
    for episode in candidates:
        groups[episode["case_id"]].append(episode)
    for case_id, episodes in groups.items():
        episodes.sort(key=lambda episode: stable_key(episode["episode_id"]))
    ordered_groups = [groups[case_id] for case_id in sorted(groups, key=stable_key)]
    selected = []
    while len(selected) < count:
        progressed = False
        for episodes in ordered_groups:
            if episodes and len(selected) < count:
                selected.append(episodes.pop(0))
                progressed = True
        if not progressed:
            break
    if len(selected) != count:
        raise ValueError(f"Could only select {len(selected)} validation episodes, expected {count}")
    return selected


def episode_manifest(episode, fault_count, split, reason, measured):
    item = {
        "episode_id": episode["episode_id"],
        "fault_count": fault_count,
        "split": split,
        "selection_reason": reason,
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
        "selection_policy": "directed_60_20_20_v3",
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
    global SINGLE_EPISODES, SINGLE_BY_ID
    single_source = load_yaml(SINGLE_SOURCE)
    double_source = load_yaml(DOUBLE_SOURCE)
    SINGLE_EPISODES = single_source["episodes"]
    SINGLE_BY_ID = {episode["episode_id"]: episode for episode in SINGLE_EPISODES}
    double_episodes = double_source["episodes"]
    if len(SINGLE_EPISODES) != 136 or len(SINGLE_BY_ID) != 136:
        raise ValueError("Expected exactly 136 unique single-fault episodes")
    if len(double_episodes) != 6:
        raise ValueError("Expected exactly 6 double-fault episodes")

    cohort = load_json(COHORT_SOURCE)
    measured = measured_single_outcomes(cohort)
    advantages = {episode_id for episode_id, row in measured.items()
                  if row["outcome"] == "ours_advantage"}
    memory_priorities = {episode_id for episode_id, row in measured.items()
                         if row["outcome"] in {"ours_failure_for_memory", "vanilla_advantage", "unscored"}}
    if len(advantages) != 13:
        raise ValueError(f"Expected 13 measured AIOpsLab advantages, found {len(advantages)}")

    test_ids = set(advantages)
    # Keep both observability conditions of every measured advantage together in test.
    for episode_id in sorted(advantages):
        counterpart = episode_id.replace("--r001", "--r002")
        if counterpart not in SINGLE_BY_ID:
            raise ValueError(f"Missing no-trace counterpart: {counterpart}")
        test_ids.add(counterpart)
    if len(test_ids) != 26:
        raise ValueError(f"Expected 13 full/no-trace advantage pairs, found {len(test_ids)} episodes")
    if not TEST_QUOTA_FILLERS <= set(SINGLE_BY_ID) or TEST_QUOTA_FILLERS & test_ids:
        raise ValueError("Invalid test quota fillers")
    test_ids.update(TEST_QUOTA_FILLERS)
    if len(test_ids) != SINGLE_QUOTAS["test"]:
        raise ValueError(f"Directed test quota mismatch: {len(test_ids)}")

    if not TRAIN_FORCED_EPISODES <= set(SINGLE_BY_ID) or TRAIN_FORCED_EPISODES & test_ids:
        raise ValueError("Invalid forced training episodes")
    train_ids = (set(memory_priorities) | TRAIN_FORCED_EPISODES) - test_ids
    remaining = [episode for episode in SINGLE_EPISODES
                 if episode["episode_id"] not in test_ids | train_ids]
    validation = stratified_validation(remaining, SINGLE_QUOTAS["validation"])
    validation_ids = {episode["episode_id"] for episode in validation}
    train_ids.update(
        episode["episode_id"] for episode in remaining
        if episode["episode_id"] not in validation_ids
    )
    single_splits = {
        "train": [episode for episode in SINGLE_EPISODES if episode["episode_id"] in train_ids],
        "validation": [episode for episode in SINGLE_EPISODES if episode["episode_id"] in validation_ids],
        "test": [episode for episode in SINGLE_EPISODES if episode["episode_id"] in test_ids],
    }

    double_splits = {"train": [], "validation": [], "test": []}
    for episode in double_episodes:
        if episode["episode_id"] == DOUBLE_TEST:
            split = "test"
        elif episode["episode_id"] == DOUBLE_VALIDATION:
            split = "validation"
        else:
            split = "train"
        double_splits[split].append(episode)

    root_manifest = {
        "schema_version": "1.0.0",
        "selection_policy": "directed_60_20_20_v3",
        "seed": SEED,
        "purpose": "Directed optimization split; not an unbiased generalization benchmark.",
        "sources": {
            "single_fault_plan": str(SINGLE_SOURCE.resolve()),
            "double_fault_plan": str(DOUBLE_SOURCE.resolve()),
            "measured_cohort": str(COHORT_SOURCE.resolve()),
        },
        "ratio_target": {"train": 0.60, "validation": 0.20, "test": 0.20},
        "overlap_allowed": True,
        "overlap_used": False,
        "splits": {},
    }
    all_manifest_items = defaultdict(list)
    for split in ("train", "validation", "test"):
        split_dir = OUTPUT / split
        split_dir.mkdir(parents=True, exist_ok=True)
        single = single_splits[split]
        double = double_splits[split]
        if len(single) != SINGLE_QUOTAS[split] or len(double) != DOUBLE_QUOTAS[split]:
            raise ValueError(f"Quota mismatch for {split}: {len(single)} single, {len(double)} double")
        items = []
        for episode in single:
            episode_id = episode["episode_id"]
            if episode_id in advantages:
                reason = "measured_ours_advantage"
            elif episode_id in TEST_QUOTA_FILLERS:
                reason = "user_requested_revoke_geo_full_and_no_trace"
            elif episode_id in test_ids and episode_id not in advantages:
                reason = "no_trace_counterpart_of_measured_advantage"
            elif episode_id in TRAIN_FORCED_EPISODES:
                reason = "user_requested_return_to_train"
            elif episode_id in memory_priorities:
                reason = "memory_calibration_priority"
            elif split == "validation":
                reason = "deterministic_stratified_validation"
            else:
                reason = "deterministic_remainder"
            items.append(episode_manifest(episode, 1, split, reason, measured))
        for episode in double:
            reason = ("double_fault_with_advantage_mechanisms" if split == "test"
                      else "deterministic_double_fault_allocation")
            items.append(episode_manifest(episode, 2, split, reason, measured))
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
    union = set().union(*split_sets.values())
    overlaps = {
        "train_validation": sorted(split_sets["train"] & split_sets["validation"]),
        "train_test": sorted(split_sets["train"] & split_sets["test"]),
        "validation_test": sorted(split_sets["validation"] & split_sets["test"]),
    }
    checks = {
        "single_fault_total_136": sum(len(single_splits[split]) for split in single_splits) == 136,
        "double_fault_total_6": sum(len(double_splits[split]) for split in double_splits) == 6,
        "union_total_142": len(union) == 142,
        "no_duplicate_assignments": sum(len(items) for items in split_sets.values()) == 142,
        "quotas_85_28_29": {split: len(split_sets[split]) for split in split_sets} == QUOTAS,
        "all_13_measured_advantages_in_test": advantages <= split_sets["test"],
        "all_13_no_trace_counterparts_in_test": {
            episode_id.replace("--r001", "--r002") for episode_id in advantages
        } <= split_sets["test"],
        "test_manifest_has_13_measured_advantages": sum(
            item["measured_outcome"] == "ours_advantage" for item in all_manifest_items["test"]
        ) == 13,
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
    print(json.dumps({"splits": root_manifest["splits"], "checks": checks}, ensure_ascii=False, indent=2))
    if not all(checks.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
