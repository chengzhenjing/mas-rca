#!/usr/bin/env python3
"""Verify model-specific training snapshots and every persisted three-round source."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from build_model_memory_snapshots import DEFAULT_MODELS, DEFAULT_SNAPSHOTS, TRAIN, load_json, sha256, training_tasks


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def verify_model(model: str, snapshot_root: Path) -> dict:
    snapshot = snapshot_root / f"{model}_train85_v1"
    memory_path = snapshot / "memory.json"
    manifest_path = snapshot / "manifest.json"
    status_path = snapshot / "status.json"
    records = load_json(memory_path)
    manifest = load_json(manifest_path)
    status = load_json(status_path)
    expected = training_tasks(model)
    expected_ids = {task["episode_id"] for task in expected}
    require(manifest["model"] == model and manifest["complete"] is True, f"{model}: incomplete manifest")
    require(manifest["record_count"] == len(records) == 85, f"{model}: expected 85 records")
    require(status["completed"] == 85 and status["failed"] == 0 and status["pending"] == 0,
            f"{model}: status is not 85/0/0")
    require(len(manifest["episodes"]) == 85 and len(status["episodes"]) == 85,
            f"{model}: expected 85 manifest/status entries")
    require({entry["episode_id"] for entry in manifest["episodes"]} == expected_ids,
            f"{model}: manifest episode set differs from training split")
    require({record["episode_id"] for record in records} == expected_ids,
            f"{model}: memory episode set differs from training split")
    require(len({record["id"] for record in records}) == 85, f"{model}: duplicate memory IDs")
    for plan in manifest["training_plans"]:
        require(sha256(Path(plan["path"])) == plan["sha256"], f"{model}: training plan hash changed")
    require({Path(plan["path"]).name for plan in manifest["training_plans"]}
            == {"single_fault_plan.yaml", "double_fault_plan.yaml"}, f"{model}: wrong training plans")

    by_episode = {record["episode_id"]: record for record in records}
    checked_rounds = 0
    for entry in manifest["episodes"]:
        episode_id = entry["episode_id"]
        require(entry["status"] == "completed" and entry["round_answer_count"] == 3,
                f"{model}/{episode_id}: not a completed three-round entry")
        paths = {
            "result": Path(entry["result_path"]), "trace": Path(entry["trace_path"]),
            "answers": Path(entry["round_answers_path"]), "memory": Path(entry["source_memory_path"]),
        }
        for key, path in paths.items():
            require(path.is_file(), f"{model}/{episode_id}: missing {key}")
            require(sha256(path) == entry[{
                "result": "result_sha256", "trace": "trace_sha256",
                "answers": "round_answers_sha256", "memory": "source_memory_sha256",
            }[key]], f"{model}/{episode_id}: {key} hash mismatch")
        result = load_json(paths["result"])
        trace = load_json(paths["trace"])
        answers = load_json(paths["answers"])
        source_records = load_json(paths["memory"])
        require(result.get("error") is None and result.get("episode_id") == episode_id,
                f"{model}/{episode_id}: invalid result")
        require(result.get("model") == trace.get("model") == answers.get("model") == model,
                f"{model}/{episode_id}: model mismatch")
        require(result.get("rounds") == trace.get("round_count") == len(trace.get("rounds", [])) == 3,
                f"{model}/{episode_id}: trace does not have three rounds")
        require((result.get("config") or {}).get("force_rounds") is True
                and trace.get("force_rounds") is True and answers.get("force_rounds") is True,
                f"{model}/{episode_id}: force_rounds missing")
        require(answers.get("complete") is True and answers.get("error") is None,
                f"{model}/{episode_id}: incomplete answers")
        answer_rounds = answers.get("rounds", [])
        require([item.get("round") for item in answer_rounds] == [1, 2, 3],
                f"{model}/{episode_id}: answer rounds are not 1, 2, 3")
        for index, answer in enumerate(answer_rounds):
            require(isinstance(answer.get("answer"), dict), f"{model}/{episode_id}: missing round answer")
            require(isinstance(answer.get("root_cause_answers"), list),
                    f"{model}/{episode_id}: missing root-cause answer list")
            require(trace["rounds"][index].get("answer") == answer["answer"],
                    f"{model}/{episode_id}: trace/answer mismatch at round {index + 1}")
            require(trace["rounds"][index].get("root_cause_answers") == answer["root_cause_answers"],
                    f"{model}/{episode_id}: root-cause answer mismatch at round {index + 1}")
        checked_rounds += len(answer_rounds)
        require(len(source_records) == 1 and source_records[0].get("schema_version") == 2,
                f"{model}/{episode_id}: source memory is not one schema-2 record")
        record = by_episode[episode_id]
        require(record["model"] == model and record["round_answer_count"] == 3,
                f"{model}/{episode_id}: snapshot metadata mismatch")
        require(record["source_round_id"] == source_records[0]["round_id"] == result.get("memory_record"),
                f"{model}/{episode_id}: source round identity mismatch")
        require(record["source_result_path"] == entry["result_path"]
                and record["source_trace_sha256"] == entry["trace_sha256"]
                and record["source_round_answers_sha256"] == entry["round_answers_sha256"],
                f"{model}/{episode_id}: provenance mismatch")
    return {
        "model": model, "snapshot": str(snapshot.resolve()), "memory_records": len(records),
        "completed_episodes": status["completed"], "failed_episodes": status["failed"],
        "round_answer_files": len(manifest["episodes"]), "saved_round_answers": checked_rounds,
        "hashes_verified": True, "model_consistent": True, "three_rounds_verified": True,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", choices=DEFAULT_MODELS, default=DEFAULT_MODELS)
    parser.add_argument("--snapshot-root", type=Path, default=DEFAULT_SNAPSHOTS)
    args = parser.parse_args()
    reports = [verify_model(model, args.snapshot_root) for model in args.models]
    print(json.dumps({"all_checks_passed": True, "snapshots": reports}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
