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


def test_replacement_jobs_cover_nine_cases_and_five_paired_arms():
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
    assert len(jobs) == 45
    assert len({(job["episode_id"], job["arm"]) for job in jobs}) == 45
    assert set(ARMS) == {
        "full", "threshold_stop", "no_calibration", "static_initial", "vanilla_mas",
    }


def test_sharding_is_complete_disjoint_and_keeps_each_episode_together():
    jobs = build_jobs(replacement_tasks())
    shards = [shard_jobs(jobs, 4, index) for index in range(4)]
    assert [len(shard) for shard in shards] == [15, 10, 10, 10]
    flattened = [job for shard in shards for job in shard]
    assert {
        (job["episode_id"], job["arm"]) for job in flattened
    } == {(job["episode_id"], job["arm"]) for job in jobs}
    for shard in shards:
        for episode_id in {job["episode_id"] for job in shard}:
            assert len([job for job in shard if job["episode_id"] == episode_id]) == 5
    one_worker = shard_jobs(jobs, 1, 0)
    first_episode = one_worker[0]["episode_id"]
    arms = [job["arm"] for job in one_worker if job["episode_id"] == first_episode]
    assert arms.index("full") < arms.index("static_initial")


def test_commands_share_controls_and_static_inherits_the_paired_opening_team(tmp_path):
    job = build_jobs(replacement_tasks())[0]
    args = SimpleNamespace(
        python=Path("venv/bin/python"), snapshot=Path("memory_snapshots/frozen"),
        output_root=tmp_path,
    )
    for arm in ARMS:
        command = command_for({**job, "arm": arm, "initial_team": ["k8s", "app"]}, args)
        assert command[command.index("--model") + 1] == MODEL
        assert command[command.index("--max-rounds") + 1] == str(MAX_ROUNDS)
        assert "--force-rounds" not in command
        if arm == "vanilla_mas":
            assert command[command.index("--method") + 1] == "vanilla_mas"
            assert command[command.index("--ablation") + 1] == "full"
            assert command[command.index("--max-team-size") + 1] == "4"
            assert "--memory-snapshot" not in command and "--epsilon" not in command
        else:
            assert command[command.index("--method") + 1] == "ours"
            assert command[command.index("--ablation") + 1] == arm
            assert command[command.index("--memory-snapshot") + 1] == str(args.snapshot)
            assert command[command.index("--max-team-size") + 1] == "3"
            assert command[command.index("--epsilon") + 1] == str(EPSILON)
        if arm == "static_initial":
            assert command[command.index("--initial-team") + 1:] == ["k8s", "app"]
        else:
            assert "--initial-team" not in command
    assert MAX_ROUNDS == 4 and EPSILON == 0.15 and TAU == 0.8
