import importlib.util
import json
from pathlib import Path
import sys


def test_online_case_scheduling_keeps_arms_separate_and_resumes_from_last_success(monkeypatch, tmp_path):
    path = Path(__file__).resolve().parents[1] / ".parallel" / "run_rca60_g001_additive.py"
    spec = importlib.util.spec_from_file_location("rca60_online_runner", path)
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)

    arms = ("vanilla_memory", "vanilla_calibration")
    monkeypatch.setattr(sys, "argv", [str(path)])
    monkeypatch.setattr(runner, "WORK", tmp_path)
    monkeypatch.setattr(runner, "STATUS", tmp_path / "status.json")
    monkeypatch.setattr(runner, "CASES", ("a", "b", "c"))
    monkeypatch.setattr(runner, "ARMS", arms)
    monkeypatch.setattr(runner, "CLUSTERS", (("one", tmp_path / "one"), ("two", tmp_path / "two")))
    monkeypatch.setattr(runner, "jobs", lambda: [
        {"case": case, "arm": arm} for case in ("c", "b", "a") for arm in arms
    ])
    monkeypatch.setattr(runner, "PREDECESSORS", {
        f"{case}:{arm}": f"{prev}:{arm}" for arm in arms for prev, case in (("a", "b"), ("b", "c"))
    })
    calls = {arm: [] for arm in arms}

    def execute(job, cluster, kubeconfig, earliest_start):
        case, arm = job["case"], job["arm"]
        calls[arm].append(case)
        predecessor = {"a": None, "b": "a", "c": "b"}[case]
        expected = {"output_path": f"{arm}/{predecessor}"} if predecessor else None
        assert job.get("memory_input") == expected
        if arm == "vanilla_memory" and calls[arm] == ["a", "b"]:
            return {"status": "failed"}
        return {"status": "completed", "online_memory": {"output_path": f"{arm}/{case}"}}

    monkeypatch.setattr(runner, "execute", execute)
    assert runner.main() == 1
    assert calls == {"vanilla_memory": ["a", "b"], "vanilla_calibration": ["a", "b", "c"]}
    assert runner.main() == 0
    assert calls == {"vanilla_memory": ["a", "b", "b", "c"], "vanilla_calibration": ["a", "b", "c"]}


def test_certified_full_ranking_skips_pending_jobs(monkeypatch, tmp_path):
    path = Path(__file__).resolve().parents[1] / ".parallel" / "run_rca60_g001_additive.py"
    spec = importlib.util.spec_from_file_location("rca60_certified_runner", path)
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    monkeypatch.setattr(sys, "argv", [str(path)])
    monkeypatch.setattr(runner, "WORK", tmp_path)
    monkeypatch.setattr(runner, "STATUS", tmp_path / "status.json")
    monkeypatch.setattr(runner, "CASES", ("a", "b"))
    monkeypatch.setattr(runner, "ARMS", ("full",))
    def unexpected(*args):
        raise AssertionError("No extra jobs should be started after certification")
    monkeypatch.setattr(runner, "execute", unexpected)
    proof = tmp_path / "incremental_review.json"
    proof.write_text(json.dumps({
        "revised_full_run": runner.RUN_NAME, "expected_runs": 14, "eligible_for_early_conclusion": True,
        "vs_full": {str(index): {"final_margin_min": 1} for index in range(6)},
    }))
    monkeypatch.setenv("RCA60_EARLY_DECISION_REPORT", str(proof))
    assert runner.main() == 0
    assert json.loads(runner.STATUS.read_text())["runs"] == {}


def test_worker_drain_finishes_active_job_and_resumes_pending_jobs(monkeypatch, tmp_path):
    path = Path(__file__).resolve().parents[1] / ".parallel" / "run_rca60_g001_additive.py"
    spec = importlib.util.spec_from_file_location("rca60_draining_runner", path)
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    drain = tmp_path / "drain"
    monkeypatch.setattr(sys, "argv", [str(path)])
    monkeypatch.setattr(runner, "WORK", tmp_path)
    monkeypatch.setattr(runner, "STATUS", tmp_path / "status.json")
    monkeypatch.setattr(runner, "CASES", ("a", "b", "c"))
    monkeypatch.setattr(runner, "ARMS", ("full",))
    monkeypatch.setattr(runner, "CLUSTERS", (("one", tmp_path / "one"),))
    monkeypatch.setenv("RCA60_DRAIN_FILE", str(drain))
    calls = []

    def execute(job, cluster, kubeconfig, earliest_start):
        calls.append(job["case"])
        if job["case"] == "a":
            drain.touch()
        return {"status": "completed"}

    monkeypatch.setattr(runner, "execute", execute)
    assert runner.main() == 0
    assert calls == ["a"]
    drain.unlink()
    assert runner.main() == 0
    assert calls == ["a", "b", "c"]
