"""Check whether each native case and all its single-fault variants share one split."""
from collections import Counter, defaultdict
from pathlib import Path
import json

import yaml


ROOT = Path(__file__).resolve().parent
SPLITS = ROOT / "scenario_augmentation/splits"
SPLIT_ORDER = (("train", "训练集"), ("validation", "验证集"), ("test", "测试集"))
groups = defaultdict(Counter)
episodes = defaultdict(list)
double_rows = []
for split, split_cn in SPLIT_ORDER:
    directory = SPLITS / split
    single = yaml.safe_load((directory / "single_fault_plan.yaml").read_text(encoding="utf-8"))["episodes"]
    double = yaml.safe_load((directory / "double_fault_plan.yaml").read_text(encoding="utf-8"))["episodes"]
    for episode in single:
        native_id = episode["native_problem_id"]
        groups[native_id][split_cn] += 1
        episodes[native_id].append((split_cn, episode["episode_id"]))
    for episode in double:
        double_rows.append({
            "episode_id": episode["episode_id"], "split": split_cn,
            "native_problem_ids": sorted({fault["problem_id"] for fault in episode["faults"]}),
        })
rows = []
for native_id in sorted(groups):
    counts = groups[native_id]
    present = [split for _, split in SPLIT_ORDER if counts[split]]
    rows.append({
        "native_problem_id": native_id,
        "train": counts["训练集"], "validation": counts["验证集"], "test": counts["测试集"],
        "total": sum(counts.values()), "splits": present, "unified": len(present) == 1,
    })
payload = {
    "single_fault_native_groups": len(rows),
    "unified_groups": sum(row["unified"] for row in rows),
    "mixed_groups": sum(not row["unified"] for row in rows),
    "all_single_fault_episodes_grouped_together": all(row["unified"] for row in rows),
    "rows": rows,
    "double_fault_cases": double_rows,
}
print(json.dumps(payload, ensure_ascii=False, indent=2))
