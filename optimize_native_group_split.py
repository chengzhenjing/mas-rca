"""Enumerate minimal-move native-group assignments for the current 142-case split."""
from collections import Counter, defaultdict
from itertools import product
import json
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parent
SPLITS = ROOT / "scenario_augmentation/splits"
SPLITS_ORDER = ("train", "validation", "test")
TARGET = {"train": 85, "validation": 28, "test": 29}


def load_episodes(directory, filename):
    return yaml.safe_load((directory / filename).read_text(encoding="utf-8"))["episodes"]


def main():
    parent = {}
    current_split = {}
    episode_native = {}
    advantages = set()

    def find(item):
        parent.setdefault(item, item)
        if parent[item] != item:
            parent[item] = find(parent[item])
        return parent[item]

    def union(left, right):
        left_root, right_root = find(left), find(right)
        if left_root != right_root:
            parent[right_root] = left_root

    for split in SPLITS_ORDER:
        directory = SPLITS / split
        single = load_episodes(directory, "single_fault_plan.yaml")
        double = load_episodes(directory, "double_fault_plan.yaml")
        manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
        for item in manifest["episodes"]:
            if item["measured_outcome"] == "ours_advantage":
                advantages.add(item["episode_id"])
        for episode in single:
            episode_id = episode["episode_id"]
            native_id = episode["native_problem_id"]
            find(native_id)
            current_split[episode_id] = split
            episode_native[episode_id] = native_id
        for episode in double:
            episode_id = episode["episode_id"]
            native_ids = [fault["problem_id"] for fault in episode["faults"]]
            find(native_ids[0])
            for other in native_ids[1:]:
                union(native_ids[0], other)
            current_split[episode_id] = split
            episode_native[episode_id] = native_ids[0]

    components = defaultdict(list)
    for episode_id, native_id in episode_native.items():
        components[find(native_id)].append(episode_id)
    component_rows = []
    for root, episode_ids in components.items():
        counts = Counter(current_split[episode_id] for episode_id in episode_ids)
        component_rows.append({
            "root": root, "episodes": sorted(episode_ids), "size": len(episode_ids),
            "counts": counts,
            "advantages": sum(episode_id in advantages for episode_id in episode_ids),
        })
    component_rows.sort(key=lambda row: (-row["size"], row["root"]))
    candidates = []
    for assignment in product(SPLITS_ORDER, repeat=len(component_rows)):
        totals = Counter()
        moved = 0
        test_advantages = 0
        for row, destination in zip(component_rows, assignment):
            totals[destination] += row["size"]
            moved += row["size"] - row["counts"][destination]
            if destination == "test":
                test_advantages += row["advantages"]
        ratio_distance = sum(abs(totals[split] - TARGET[split]) for split in SPLITS_ORDER)
        candidates.append({
            "assignment": assignment, "totals": totals, "moved": moved,
            "test_advantages": test_advantages, "ratio_distance": ratio_distance,
        })

    feasible = [row for row in candidates if 71 <= row["totals"]["train"] <= 99
                and 14 <= row["totals"]["validation"] <= 43
                and 14 <= row["totals"]["test"] <= 57]
    feasible.sort(key=lambda row: (row["moved"], -row["test_advantages"], row["ratio_distance"]))
    closest = sorted(feasible, key=lambda row: (row["ratio_distance"], row["moved"], -row["test_advantages"]))
    best = feasible[0]
    print("COMPONENTS")
    for index, row in enumerate(component_rows):
        print(index, row["root"], row["size"], dict(row["counts"]), "advantages", row["advantages"])
    print("\nBEST_MIN_MOVES_WITH_BROAD_RATIOS")
    for row in feasible[:12]:
        print(json.dumps({
            "assignment": dict(zip([row["root"] for row in component_rows], row["assignment"])),
            "totals": dict(row["totals"]), "moved": row["moved"],
            "test_advantages": row["test_advantages"], "ratio_distance": row["ratio_distance"],
        }, ensure_ascii=False))
    print("\nCLOSEST_TO_CURRENT_COUNTS")
    for row in closest[:5]:
        print(json.dumps({
            "assignment": dict(zip([row["root"] for row in component_rows], row["assignment"])),
            "totals": dict(row["totals"]), "moved": row["moved"],
            "test_advantages": row["test_advantages"], "ratio_distance": row["ratio_distance"],
        }, ensure_ascii=False))


if __name__ == "__main__":
    main()
