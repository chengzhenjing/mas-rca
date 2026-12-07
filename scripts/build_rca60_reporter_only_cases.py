"""Build the independent 60-case reporter-only RCA60 cohort."""

from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scenario_augmentation.rca60.case_profile import MATCHED_BRANCH, profile_episode
from scenario_augmentation.rca60.design import DEFAULT_OUTPUT, EXPECTED_GROUPS, SUPPORTED_MECHANISMS
from scenario_augmentation.rca60.evaluation import expand_groups

SEED = "rca60-reporter-only-60-v1"
PLAN = DEFAULT_OUTPUT / "plan.yaml"
PREVIOUS = ROOT / "scenario_augmentation/rca60/case_sets/matched_branch_60"
SNAPSHOT = ROOT / "memory_snapshots/rca60_mechanism_archive_v1"
OUTPUT = ROOT / "experiment_archive/rca60_reporter_only_60"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, content):
    path.write_text(json.dumps(content, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def mechanism(episode):
    return episode["faults"][0]["mechanism"]


def choose_groups(groups, rng):
    # The API mismatch has the fewest eligible topologies. Retain every one.
    rare = [group for group, cases in groups.items() if "api_contract_v1_v2" in map(mechanism, cases)]
    others = [group for group in groups if group not in rare]
    candidates = ([*rare, *rng.sample(others, 20 - len(rare))] for _ in range(5000))

    def balance(group_ids):
        cases = [row for group in group_ids for row in groups[group]]
        counts = Counter(map(mechanism, cases))
        # Balance the common fault mechanisms and retain a range of path lengths.
        lengths = Counter(len(groups[group][0]["topology"]["main_chain"]) for group in group_ids)
        return (
            len(counts),
            min(counts[key] for key in SUPPORTED_MECHANISMS if key != "api_contract_v1_v2"),
            -sum((count - 9.5) ** 2 for key, count in counts.items() if key != "api_contract_v1_v2"),
            len(lengths),
            -sum(count ** 2 for count in lengths.values()),
        )

    return max(candidates, key=balance)


def batch_groups(selected, groups, rng):
    def layout():
        order = rng.sample(selected, len(selected))
        return [order[i:i + 2] for i in range(0, len(order), 2)]

    def balance(batches):
        coverage = [len({mechanism(row) for group in batch for row in groups[group]}) for batch in batches]
        levels = [len({row["ground_truth"]["system_level"] for group in batch for row in groups[group]})
                  for batch in batches]
        rare_batches = sum(any(mechanism(row) == "api_contract_v1_v2" for group in batch for row in groups[group])
                           for batch in batches)
        return (min(coverage), sum(coverage), sum(levels), rare_batches)

    return max((layout() for _ in range(5000)), key=balance)


def build():
    previous = read_json(PREVIOUS / "design.json")
    frozen = read_json(SNAPSHOT / "manifest.json")
    excluded = set(previous["development_groups"] + previous["confirmation_groups"] + frozen["source_groups"])
    source = expand_groups(PLAN, [group for group in EXPECTED_GROUPS if group not in excluded])
    grouped = {row["group_id"]: [] for row in source if len(row["topology"]["main_chain"]) >= 3}
    for row in source:
        if row["group_id"] in grouped:
            grouped[row["group_id"]].append(profile_episode(row, MATCHED_BRANCH))
    eligible = {group: cases for group, cases in grouped.items() if len(cases) == 3}
    rng = random.Random(SEED)
    batches = batch_groups(choose_groups(eligible, rng), eligible, rng)
    selected = [group for batch in batches for group in batch]
    episodes = [row for group in selected for row in eligible[group]]
    if len({row["episode_id"] for row in episodes}) != 60 or set(map(mechanism, episodes)) != set(SUPPORTED_MECHANISMS):
        raise ValueError("The cohort must include 60 unique cases and all supported mechanisms")
    design = {
        "schema_version": 1,
        "plan_sha256": hashlib.sha256(PLAN.read_bytes()).hexdigest(),
        "case_profile": MATCHED_BRANCH,
        "observation_scope": "reporter_only",
        "seed": SEED,
        "selection_rule": "Use eligible RCA180 topology groups disjoint from the prior study and frozen memory. "
                          "Retain all three supported incidents per group and balance mechanism coverage. "
                          "Keep the optional background healthy throughout each episode.",
        "development_groups": [],
        "confirmation_groups": selected,
        "confirmation_batches": batches,
    }
    cases = []
    for row in episodes:
        name = mechanism(row)
        fault_status = {"business_http_500": 500, "api_contract_v1_v2": 422}.get(name, 503)
        cases.append({
            "episode_id": row["episode_id"], "group_id": row["group_id"], "mechanism": name,
            "ground_truth": row["ground_truth"], "required_path": row["topology"]["main_chain"],
            "non_blocking_path": row["topology"]["background_chain"],
            "visible_application_logs": [row["incident_ticket"]["reporting_service"]],
            "entry_statuses_expected": [200, fault_status, 200], "non_blocking_statuses_expected": [200, 200, 200],
        })
    manifest = {
        "schema_version": 1,
        "mechanism_counts": dict(sorted(Counter(map(mechanism, episodes)).items())),
        "fault_type_counts": dict(sorted(Counter(row["ground_truth"]["fault_type"] for row in episodes).items())),
        "system_level_counts": dict(sorted(Counter(row["ground_truth"]["system_level"] for row in episodes).items())),
        "excluded_prior_study_groups": sorted(previous["development_groups"] + previous["confirmation_groups"]),
        "excluded_memory_groups": sorted(frozen["source_groups"]),
        "frozen_memory_sha256": hashlib.sha256((SNAPSHOT / "memory.json").read_bytes()).hexdigest(),
        "batches": [[row["episode_id"] for group in batch for row in eligible[group]] for batch in batches],
        "cases": cases,
    }
    return design, manifest


if __name__ == "__main__":
    design, cases = build()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    write_json(OUTPUT / "design.json", design)
    write_json(OUTPUT / "cases.json", cases)
    print(json.dumps({key: cases[key] for key in ("mechanism_counts", "fault_type_counts", "system_level_counts")}, indent=2))
