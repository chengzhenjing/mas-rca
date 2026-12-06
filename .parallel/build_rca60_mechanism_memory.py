#!/usr/bin/env python3
"""Freeze verified historical observations from groups outside the new RCA60 study."""

from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path

from run_rca60_mechanism_study import DESIGN, PLAN, ROOT
from scenario_augmentation.rca60.design import SUPPORTED_MECHANISMS
from scenario_augmentation.rca60.evaluation import expand_groups
from summarize_rca60_g001_additive import evaluate

PILOT = ROOT / "memory_snapshots/qwen3.7-plus_rca60_g001_forced3_temp0_v1"
SNAPSHOT = ROOT / "memory_snapshots/rca60_mechanism_archive_v1"
SOURCES = {
    "g001": PILOT / "status.json",
    "g002": ROOT / ".parallel/rca60_development_full_gapfix_temp0_v2/status.json",
    "g041": ROOT / ".parallel/rca60_validation_qwen37plus_temp0_additive_v1/status.json",
}


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def collect(episode, status_path):
    case = episode["episode_id"]
    status = load(status_path)
    row = status["episodes"][case] if status_path.parent == PILOT else status["runs"][f"{case}:full"]
    if row["status"] != "completed":
        raise ValueError(f"Historical run incomplete: {case}")
    result_path = Path(row["result_path"])
    result = load(result_path)
    augmentation = result["augmentation"]
    truth = episode["ground_truth"]
    if not all((
        result["episode_id"] == case, result["error"] is None,
        augmentation["baseline_verification"]["passed"] is True,
        augmentation["injection"]["injected"]["passed"] is True,
        augmentation["recovery"]["passed"] is True,
        evaluate(result["ground_truth"], truth)["pair_at_1"],
    )):
        raise ValueError(f"Unverified historical fault or recovery: {case}")

    repeats = result_path.parent
    memory_path = repeats.parents[1] / "_memory" / repeats.parent.name / repeats.name / "memory.json"
    matching = [record for record in load(memory_path) if record["id"] == result["memory_record"]]
    if len(matching) != 1:
        raise ValueError(f"Historical observation record is missing or ambiguous: {case}")
    record = matching[0]
    if (record["schema_version"] != 2 or record["context"]["namespace"] != episode["namespace"]
            or not record["observed_evidence"] or not evaluate(record["ground_truth"], truth)["pair_at_1"]):
        raise ValueError(f"Invalid observation record: {case}")
    unique_id = f"rca60-mechanism-archive:{case}"
    return {**record, "id": unique_id, "round_id": unique_id, "episode_id": case}, {
        "episode_id": case, "group": episode["group_id"], "mechanism": episode["faults"][0]["mechanism"],
        "observation_model": result["model"], "source_result": str(result_path),
        "source_sha256": digest(result_path), "source_memory_sha256": digest(memory_path),
    }


def main():
    design = load(DESIGN)
    if digest(PLAN) != design["plan_sha256"]:
        raise ValueError("The historical and evaluation cases must share the locked source plan")
    evaluation_groups = set(design["development_groups"]) | set(design["confirmation_groups"])
    if evaluation_groups.intersection(SOURCES):
        raise ValueError("Historical memory may not include study groups")
    history = expand_groups(PLAN, SOURCES)
    if len(history) != len(SOURCES) * 3:
        raise ValueError("Historical groups must include each of their three registered incidents")
    records, sources = zip(*(collect(episode, SOURCES[episode["group_id"]]) for episode in history))
    coverage = Counter(item["mechanism"] for item in sources)
    if set(coverage) != set(SUPPORTED_MECHANISMS):
        raise ValueError("The historical archive must cover all implemented mechanisms")
    files = {
        "memory.json": records,
        "manifest.json": {
            "schema_version": 1, "complete": True, "source_groups": list(SOURCES),
            "source_episodes": [item["episode_id"] for item in sources],
            "record_count": len(records), "excluded_study_groups": sorted(evaluation_groups),
            "plan_sha256": digest(PLAN), "mechanism_coverage": dict(coverage), "sources": sources,
        },
    }
    SNAPSHOT.mkdir(parents=True, exist_ok=True)
    for name, value in files.items():
        path = SNAPSHOT / name
        content = json.dumps(value, ensure_ascii=False, indent=2) + "\n"
        if path.exists():
            if path.read_text(encoding="utf-8") != content:
                raise ValueError(f"An existing frozen archive differs at {path}")
        else:
            with path.open("x", encoding="utf-8") as handle:
                handle.write(content)
    print(json.dumps({"record_count": len(records), "coverage": dict(coverage), "snapshot": str(SNAPSHOT)}))


if __name__ == "__main__":
    main()
