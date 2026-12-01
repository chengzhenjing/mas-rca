import json

from scripts.run_original_stop_replay import sha256
from scripts.summarize_selected37_evidencefix import offline_row, status_rows


def replay_fixture():
    rounds = []
    for number, joint in ((1, False), (2, True)):
        rounds.append({
            "round": number,
            "correct": {
                "joint": joint, "component": True,
                "system_level": joint, "fault_type": joint,
            },
            "cost": {
                "tool_calls": 10, "llm_calls": 5, "in_tokens": 100,
                "out_tokens": 20, "llm_seconds": 2.5,
            },
        })
    return {
        "cases": [{
            "episode_id": "case--r001", "setup_cost": {
                "tool_calls": 0, "llm_calls": 1, "in_tokens": 50,
                "out_tokens": 10, "llm_seconds": 1.0,
            },
            "rounds": rounds,
        }],
        "threshold_stop": {"per_case": [{
            "episode_id": "case--r001", "threshold_stop_round": 1,
        }]},
        "no_calibration": {"per_case": [{
            "episode_id": "case--r001", "stop_round": 2,
            "correct": rounds[1]["correct"],
        }]},
    }


def test_offline_rows_use_saved_stop_round_and_cumulative_cost():
    task = {"episode_id": "case--r001", "repeat": 1, "root_cause_id": "case"}
    threshold = offline_row(task, "threshold_stop", replay_fixture())
    assert threshold["joint_correct"] is False
    assert threshold["rounds"] == 1
    assert threshold["tool_calls"] == 10
    assert threshold["llm_calls"] == 6
    assert threshold["in_tokens"] == 150

    no_calibration = offline_row(task, "no_calibration", replay_fixture())
    assert no_calibration["joint_correct"] is True
    assert no_calibration["rounds"] == 2
    assert no_calibration["tool_calls"] == 20
    assert no_calibration["llm_calls"] == 11
    assert no_calibration["in_tokens"] == 250
    assert no_calibration["origin"] == "retained_offline_replay_zero_new_model_calls"


def test_status_rows_prefer_one_completed_run_and_verify_artifact_hashes(tmp_path):
    result = tmp_path / "result.json"
    trace = tmp_path / "trace.json"
    result.write_text("{}", encoding="utf-8")
    trace.write_text("{}", encoding="utf-8")
    row = {
        "episode_id": "case--r001", "arm": "full", "status": "completed",
        "result_path": str(result), "trace_path": str(trace),
        "result_sha256": sha256(result), "trace_sha256": sha256(trace),
    }
    status = tmp_path / "worker" / "status.json"
    status.parent.mkdir()
    status.write_text(json.dumps({
        "mode": "mode", "runs": {
            "failed": {"episode_id": "case--r001", "arm": "full", "status": "failed"},
            "completed": row,
        },
    }), encoding="utf-8")

    rows = status_rows(tmp_path, "mode")
    assert rows[("case--r001", "full")]["status"] == "completed"
    trace.write_text('{"changed": true}', encoding="utf-8")
    try:
        status_rows(tmp_path, "mode")
    except ValueError as exc:
        assert "Trace hash mismatch" in str(exc)
    else:
        raise AssertionError("Changed trace must fail hash validation")
