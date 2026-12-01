import json
from types import SimpleNamespace

import pytest

from scripts.evaluate_original13_frozen_memory import (
    arm_metrics,
    artifact_paths,
    command_for,
    memory_usage,
    shard_tasks,
    test_tasks as load_test_tasks,
    verify_snapshot,
)


def test_selected_test_plan_has_exactly_37_independent_single_faults():
    tasks = load_test_tasks()
    assert len(tasks) == 37
    assert len({row["episode_id"] for row in tasks}) == 37
    assert {row["category"] for row in tasks} == {"cross_layer_symptom", "competing_hypothesis", "evidence_chain"}


def test_two_shards_cover_each_episode_exactly_once():
    tasks = load_test_tasks()
    first = shard_tasks(tasks, 2, 0)
    second = shard_tasks(tasks, 2, 1)
    assert len(first) == 19 and len(second) == 18
    assert first[0]["episode_id"] == tasks[0]["episode_id"]
    assert second[0]["episode_id"] == tasks[1]["episode_id"]
    assert {row["episode_id"] for row in first}.isdisjoint(row["episode_id"] for row in second)
    assert {row["episode_id"] for row in first + second} == {row["episode_id"] for row in tasks}
    assert shard_tasks(tasks, 37, 0)[0]["episode_id"] == "rc02_scale_zero--r001"
    with pytest.raises(ValueError, match="shard-index"):
        shard_tasks(tasks, 2, 2)


def test_artifact_paths_support_selected_episode_directory_layout(tmp_path):
    task = {"episode_id": "rc34_port_user_mongodb--r001", "repeat": 1}
    repeat = (
        tmp_path / task["episode_id"] / "frozen_memory" / task["episode_id"]
        / "20261130_211147" / "k8s_target_port-misconfig-analysis-2" / "repeat1"
    )
    repeat.mkdir(parents=True)
    result = repeat / "result.json"
    result.write_text("{}", encoding="utf-8")
    paths = artifact_paths(task, "frozen_memory", tmp_path)
    assert paths["result"] == result
    assert paths["trace"] == repeat / "trace.json"
    assert paths["memory"] == repeat.parent.parent / "_memory" / repeat.parent.name / "repeat1" / "memory.json"


def test_artifact_paths_use_latest_timestamp_after_overwrite_retry(tmp_path):
    task = {"episode_id": "rc53_scale_media_frontend--r001", "repeat": 1}
    arm_root = tmp_path / task["episode_id"] / "vanilla_mas" / task["episode_id"]
    results = []
    for timestamp in ("20261201_062214", "20261201_093703"):
        repeat = arm_root / timestamp / "k8s_target_port-misconfig-analysis-2" / "repeat1"
        repeat.mkdir(parents=True)
        result = repeat / "result.json"
        result.write_text("{}", encoding="utf-8")
        results.append(result)
    paths = artifact_paths(task, "vanilla_mas", tmp_path)
    assert paths["result"] == results[1]


def test_only_frozen_memory_arm_is_enabled(tmp_path):
    args = SimpleNamespace(
        python=tmp_path / "venv/bin/python", output_root=tmp_path / "out",
        snapshot=tmp_path / "snapshot", max_rounds=4, epsilon=0.075,
    )
    task = {"episode_id": "rc01--r001", "plan": tmp_path / "plan.yaml"}
    command = command_for(task, "frozen_memory", args)
    assert command[command.index("--memory-snapshot") + 1] == str(args.snapshot)
    assert command[command.index("--ablation") + 1] == "full"
    assert command[command.index("--max-rounds") + 1] == "4"
    assert command[command.index("--epsilon") + 1] == "0.075"
    assert "--force-rounds" not in command
    with pytest.raises(ValueError, match="Only the frozen_memory arm"):
        command_for(task, "no_memory", args)


def test_memory_usage_tracks_applicable_history_and_training_sources():
    trace = {"rounds": [
        {
            "history_ids": ["h1", "h2"],
            "workspace": {"memory_calibration": {"history": [
                {"id": "h1", "applicable": True}, {"id": "h2", "applicable": False},
            ]}},
        },
        {
            "history_ids": ["h1"],
            "workspace": {"memory_calibration": {
                "method": "assessment_fallback", "history": [],
            }},
        },
    ]}
    usage = memory_usage(trace, {"h1": "train-1", "h2": "train-2"})
    assert usage["retrieval_events"] == 3
    assert usage["unique_history_ids"] == ["h1", "h2"]
    assert usage["unique_training_episode_ids"] == ["train-1", "train-2"]
    assert usage["applicable_history_ids"] == ["h1"]
    assert usage["any_applicable_history"] is True
    assert usage["calibration_fallbacks"] == 1


def test_arm_accuracy_counts_failures_in_fixed_37_case_denominator():
    entries = [
        {"episode_id": "a", "status": "completed", "joint_correct": True,
         "system_level_correct": True, "fault_type_correct": True, "component_correct": True,
         "rounds": 2, "tool_calls": 4, "in_tokens": 100, "out_tokens": 20, "llm_seconds": 5},
        {"episode_id": "b", "status": "failed", "joint_correct": False},
    ]
    metrics = arm_metrics(entries)
    assert metrics["valid"] == 1 and metrics["failed"] == 1
    assert metrics["correct"] == 1
    assert metrics["accuracy_over_37"] == 1 / 37
    assert metrics["incorrect_or_failed_episodes"] == ["b"]


def test_snapshot_verification_rejects_incomplete_or_nonsequential_memory(tmp_path):
    snapshot = tmp_path / "snapshot"
    snapshot.mkdir()
    records = [{"id": f"h{index}", "episode_id": f"e{index}"} for index in range(13)]
    (snapshot / "memory.json").write_text(json.dumps(records), encoding="utf-8")
    manifest = {
        "complete": True, "record_count": 13,
        "training_protocol": "sequential_append_only_from_empty",
    }
    (snapshot / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    verified = verify_snapshot(snapshot)
    assert verified["record_count"] == 13
    manifest["complete"] = False
    (snapshot / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="exactly 13 complete"):
        verify_snapshot(snapshot)
