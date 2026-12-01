from pathlib import Path
from types import SimpleNamespace

from scripts.run_selected_replacement_ablations import (
    ARMS,
    EPSILON,
    MAX_ROUNDS,
    MODEL,
    TAU,
    build_jobs,
    command_for,
    replacement_tasks,
    shard_jobs,
)


def test_replacement_jobs_cover_nine_cases_and_three_online_arms():
    tasks = replacement_tasks()
    assert len(tasks) == 9
    assert {task["root_cause_id"] for task in tasks} == {
        f"rc{number}_{suffix}" for number, suffix in (
            (57, "port_social_graph"),
            (58, "port_home_timeline"),
            (59, "port_media_memcached"),
            (60, "port_unique_id"),
            (61, "port_media_frontend"),
            (62, "scale_url_shorten"),
            (63, "node_home_timeline"),
            (64, "node_social_graph"),
            (65, "node_user_timeline"),
        )
    }
    jobs = build_jobs(tasks)
    assert len(jobs) == 27
    assert len({(job["episode_id"], job["arm"]) for job in jobs}) == 27
    assert set(ARMS) == {"full", "threshold_stop", "no_calibration"}


def test_four_way_sharding_is_complete_and_disjoint():
    jobs = build_jobs(replacement_tasks())
    shards = [shard_jobs(jobs, 4, index) for index in range(4)]
    assert [len(shard) for shard in shards] == [7, 7, 7, 6]
    flattened = [job for shard in shards for job in shard]
    assert {
        (job["episode_id"], job["arm"]) for job in flattened
    } == {(job["episode_id"], job["arm"]) for job in jobs}


def test_commands_share_frozen_memory_and_preserve_ablation_semantics(tmp_path):
    job = build_jobs(replacement_tasks())[0]
    args = SimpleNamespace(
        python=Path("venv/bin/python"), snapshot=Path("memory_snapshots/frozen"),
        output_root=tmp_path,
    )
    for arm in ARMS:
        command = command_for({**job, "arm": arm}, args)
        assert command[command.index("--model") + 1] == MODEL
        assert command[command.index("--ablation") + 1] == arm
        assert command[command.index("--memory-snapshot") + 1] == str(args.snapshot)
        assert command[command.index("--max-rounds") + 1] == str(MAX_ROUNDS)
        assert command[command.index("--epsilon") + 1] == str(EPSILON)
        assert "--force-rounds" not in command
    assert MAX_ROUNDS == 4 and EPSILON == 0.15 and TAU == 0.8
