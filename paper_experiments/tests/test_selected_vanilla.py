import json
from types import SimpleNamespace

from scripts.evaluate_selected_vanilla import command_for, failed_episode_ids
from scripts.evaluate_original13_frozen_memory import shard_tasks, test_tasks as load_selected_tasks


def test_vanilla_command_is_independent_four_expert_four_round_baseline(tmp_path):
    args = SimpleNamespace(python=tmp_path / "venv/bin/python", output_root=tmp_path / "out")
    task = {"episode_id": "rc02_scale_zero--r001", "plan": tmp_path / "plan.yaml"}
    command = command_for(task, args)
    assert command[command.index("--method") + 1] == "vanilla_mas"
    assert command[command.index("--max-team-size") + 1] == "4"
    assert command[command.index("--max-rounds") + 1] == "4"
    assert command[command.index("--classification") + 1] == "observability"
    assert "--memory-snapshot" not in command
    assert "--epsilon" not in command


def test_vanilla_two_shards_cover_37_cases_without_overlap():
    tasks = load_selected_tasks()
    first = shard_tasks(tasks, 2, 0)
    second = shard_tasks(tasks, 2, 1)
    assert len(first) == 19 and len(second) == 18
    assert {row["episode_id"] for row in first}.isdisjoint(row["episode_id"] for row in second)
    assert len({row["episode_id"] for row in first + second}) == 37


def test_final_retry_selects_only_failed_cases(tmp_path):
    path = tmp_path / "status.json"
    path.write_text(json.dumps({"runs": {
        "a|vanilla_mas": {"episode_id": "a", "status": "completed"},
        "b|vanilla_mas": {"episode_id": "b", "status": "failed"},
        "c|vanilla_mas": {"episode_id": "c", "status": "running"},
    }}), encoding="utf-8")
    assert failed_episode_ids(path) == {"b"}
