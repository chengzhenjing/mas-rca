import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest


ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location(
    "memory_snapshot_builder", ROOT / "scripts" / "build_model_memory_snapshots.py",
)
builder = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(builder)


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def fake_completed_case(tmp_path):
    task = {
        "model": "qwen3.8-flash", "episode_id": "misconfig_app_geo--baseline--r001",
        "repeat": 1, "fault_count": 1,
    }
    run_root = tmp_path / task["model"] / task["episode_id"] / "20261120_000000"
    problem_id = "misconfig_app_hotel_res-analysis-1"
    folder = run_root / problem_id / "repeat1"
    answer = {"component": {"name": "geo"}, "confidence": 0.8}
    rounds = [{
        "round": number, "team": ["app_service"], "answer": answer,
        "root_cause_answers": [], "decision": {}, "history_ids": [],
    } for number in (1, 2, 3)]
    write(folder / "result.json", {
        "error": None, "model": task["model"], "episode_id": task["episode_id"],
        "rounds": 3, "config": {"force_rounds": True}, "memory_record": "source-round",
    })
    write(folder / "trace.json", {
        "model": task["model"], "force_rounds": True, "round_count": 3, "rounds": rounds,
    })
    write(folder / "round_answers.json", {
        "model": task["model"], "episode_id": task["episode_id"], "force_rounds": True,
        "complete": True, "rounds": rounds,
    })
    write(run_root / "_memory" / problem_id / "repeat1" / "memory.json", [{
        "schema_version": 2, "id": "source-round", "round_id": "source-round",
    }])
    return task, SimpleNamespace(output_root=tmp_path), folder


def test_builder_discovers_and_validates_real_runner_layout(tmp_path):
    task, args, folder = fake_completed_case(tmp_path)
    entry = builder.collect_valid_artifacts(task, args)
    assert entry["status"] == "completed"
    assert entry["round_answer_count"] == 3
    assert Path(entry["result_path"]) == folder / "result.json"
    assert len(entry["trace_sha256"]) == 64


def test_builder_rejects_incomplete_round_answers(tmp_path):
    task, args, folder = fake_completed_case(tmp_path)
    path = folder / "round_answers.json"
    answers = json.loads(path.read_text())
    answers["rounds"] = answers["rounds"][:2]
    write(path, answers)
    with pytest.raises(ValueError, match="numbered 1, 2, 3"):
        builder.collect_valid_artifacts(task, args)


def test_training_plan_creates_85_unique_jobs_per_model(tmp_path, monkeypatch):
    monkeypatch.setattr(builder, "TRAIN", tmp_path)
    for fault, count in (("single", 81), ("double", 4)):
        write(tmp_path / f"{fault}_fault_plan.yaml", {
            "episodes": [
                {"episode_id": f"{fault}-{index:03d}", "repeat": 1}
                for index in range(count)
            ],
        })

    tasks = builder.training_tasks("qwen3.8-max")
    assert len(tasks) == 85
    assert len({task["episode_id"] for task in tasks}) == 85
    assert sum(task["fault_count"] == 1 for task in tasks) == 81
    assert sum(task["fault_count"] == 2 for task in tasks) == 4
