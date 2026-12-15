#!/usr/bin/env python3
"""Run a paired six-arm study on the 13 original AIOpsLab RCA cases."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import fcntl
from hashlib import sha256
import json
import os
from pathlib import Path
import random
from statistics import mean
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from paper_experiments.common import (
    GROUND_TRUTH, ground_truth_for, load_roles, paired_initial_team, retryable_provider_failures,
)

NAME = "native13_observability_guarded_v1"
MODEL = "qwen3.8-flash"
CLASSIFICATION = "observability"
EPSILON = 0.125
SEED = 20261214
ARMS = {
    "fixed3": "vanilla",
    "fixed4": "vanilla",
    "dynamic": "vanilla_dynamic_team",
    "marginal": "vanilla_marginal_stop",
    "calibration": "vanilla_calibration",
    "memory": "vanilla_memory",
}
ONLINE = {"calibration", "memory"}
WORK = ROOT / ".parallel" / NAME
SNAPSHOT = WORK / "frozen_empty"
SOURCE_FILES = (
    "paper_experiments/analysis_ground_truth.json",
    "paper_experiments/catalogs/observability.yaml",
    "paper_experiments/common.py",
    "paper_experiments/core.py",
    "paper_experiments/memory_evidence.py",
    "paper_experiments/runner.py",
    "paper_experiments/run.py",
    "paper_experiments/vanilla_mas.py",
    ".parallel/run_rca60_g001_additive.py",
    ".parallel/run_native_ablation_retest.py",
)


def read(path):
    return json.loads(Path(path).read_bytes())


def write(path, value):
    temporary = path.with_suffix(".pending")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def design():
    rng = random.Random(SEED)
    case_order = sorted(GROUND_TRUTH)
    assert len(case_order) == 13
    rng.shuffle(case_order)
    roles = load_roles(CLASSIFICATION)
    role_ids = {role.id for role in roles}
    additions = Counter()
    openings = {}
    for case in sorted(case_order):
        team = [role.id for role in paired_initial_team(roles, f"0:{case}:1", 3)]
        fourth = min(role_ids.difference(team),
                     key=lambda role: (additions[role], sha256(f"{case}:{role}".encode()).hexdigest()))
        additions.update([fourth])
        openings[case] = [*team, fourth]
    by_namespace, jobs = defaultdict(list), []
    for case in case_order:
        by_namespace[GROUND_TRUTH[case]["namespace"]].append(case)
        arms = list(ARMS)
        rng.shuffle(arms)
        jobs.extend({"case": case, "arm": arm, "environment": {"AIOPSLAB_DIAGNOSTIC_READ_ONLY": "1"}}
                    for arm in arms)
    blocks = [rows[index::2] for rows in by_namespace.values() for index in range(2)]
    predecessors = {
        f"{case}:{arm}": f"{previous}:{arm}"
        for arm in sorted(ONLINE) for block in blocks for previous, case in zip(block, block[1:])
    }
    return {
        "seed": SEED, "case_order": case_order, "model": MODEL, "temperature": 0,
        "classification": CLASSIFICATION, "max_steps": 6, "max_rounds": 4,
        "marginal_epsilon": EPSILON, "memory_blocks": blocks, "openings": openings,
        "memory_predecessors": predecessors, "jobs": jobs,
        "seed_sha256": sha256(b"[]\n").hexdigest(),
        "source_sha256": {name: sha256((ROOT / name).read_bytes()).hexdigest() for name in SOURCE_FILES},
    }


def verify(protocol):
    ledger = WORK / "status.json"
    runs = read(ledger)["runs"] if ledger.is_file() else {}
    prior = protocol["memory_predecessors"]
    rows, problems, accepted = [], {}, set()
    outstanding = [
        (case, arm) for arm in ARMS for block in protocol["memory_blocks"] for case in block
    ]
    for case, arm in outstanding:
        key = f"{case}:{arm}"
        row = runs.get(key)
        if not row:
            continue
        if row["status"] != "completed":
            problems[key] = row.get("error")
            continue
        result = read(row["result_path"])
        trace = read(row["trace_path"])
        expected_roster = protocol["openings"][case][:(4 if arm == "fixed4" else 3)]
        config = result["config"]
        expected_stop = "delta" if arm == "marginal" else "fixed"
        assert result["problem_id"] == case and result["method"] == "vanilla_mas"
        assert result["model"] == MODEL and result["temperature"] == 0 and result["native_guarded_ablations"]
        assert config["initial_team"] == expected_roster and config["max_team_size"] == len(expected_roster)
        assert config["max_rounds"] == 4 and config["max_steps"] == 6 and config["stop_rule"] == expected_stop
        assert config["dynamic_team"] == (arm == "dynamic") and config["use_memory"] == (arm == "memory")
        assert config["calibration"] == (arm == "calibration")
        assert not retryable_provider_failures(trace)
        rounds = trace["rounds"]
        assert len(rounds) == result["rounds"] and rounds[0]["team"] == expected_roster
        if arm == "dynamic":
            assert all(len(current["team"]) == 3 for current in rounds)
            assert all(len(set(previous["team"]) - set(current["team"])) <= 1
                       for previous, current in zip(rounds, rounds[1:]))
        else:
            assert all(current["team"] == expected_roster for current in rounds)
        if arm == "marginal":
            assert config["epsilon"] == EPSILON and (len(rounds) >= 2 or result.get("diagnosis_abstention"))
        else:
            assert len(rounds) == 4 or result.get("diagnosis_abstention")
        if arm in ONLINE:
            lineage = row["online_memory"]
            previous = prior.get(key)
            assert previous is None or previous in accepted
            expected = runs[previous]["online_memory"]["output_sha256"] if previous else protocol["seed_sha256"]
            assert lineage["input_sha256"] == expected and lineage["output_count"] == lineage["input_count"] + 1
            records = read(Path(lineage["output_path"]) / "memory.json")
            assert len(records) == lineage["output_count"] and records[-1]["problem_id"] == case
            assert all(not item.get("ground_truth") for item in records)
        truth = ground_truth_for(case)
        prediction = result["prediction"]
        exact = all(str(prediction.get(field, "")).strip().casefold() == str(truth[field]).strip().casefold()
                    for field in ("system_level", "fault_type"))
        rows.append({
            "case": case, "arm": arm, "exact": exact, "rounds": len(rounds), "seconds": result["TTA"],
            "tokens": result["in_tokens"] + result["out_tokens"], "abstention": result.get("diagnosis_abstention"),
            "prediction": {field: prediction.get(field) for field in ("system_level", "fault_type")},
        })
        accepted.add(key)
    metrics = {}
    for arm in ARMS:
        group = [row for row in rows if row["arm"] == arm]
        metrics[arm] = {"verified": len(group), "correct": sum(row["exact"] for row in group)}
        if group:
            metrics[arm].update({f"mean_{field}": mean(row[field] for row in group)
                                 for field in ("seconds", "tokens", "rounds")})
    report = {"verified": len(rows), "planned": len(protocol["jobs"]), "metrics": metrics,
              "problems": problems, "cases": rows}
    write(WORK / "verified.json", report)
    return report


def check_workers(workers, retiring):
    for proc in Path("/proc").iterdir():
        if not proc.name.isdecimal():
            continue
        try:
            args = (proc / "cmdline").read_bytes().split(b"\0")
            if b"paper_experiments.run" in args:
                env = (proc / "environ").read_bytes().split(b"\0")
                active = [value.split(b"=", 1)[1].decode() for value in env if value.startswith(b"AIOPSLAB_CLUSTER=")]
                conflicts = [worker for worker in active if worker in workers and retiring.get(worker) != int(proc.name)]
                if conflicts:
                    raise RuntimeError(f"Study worker already running another diagnosis: {active}")
        except OSError:
            continue


def dispatch(workers, protocol, drain_receipt):
    retiring = {}
    if drain_receipt:
        retiring = {item["cluster"]: item["pid"] for item in read(drain_receipt)["in_flight"]}
        check_workers(workers, retiring)
    else:
        check_workers(workers, {})
    os.environ.update(RCA60_RUN_NAME=NAME, RCA60_MODEL=MODEL, RCA60_LLM_TEMPERATURE="0",
                      RCA60_CASES=",".join(protocol["case_order"]), RCA60_EPSILON=str(EPSILON),
                      RCA60_MEMORY_SNAPSHOT=str(SNAPSHOT), RCA60_WORKER_PORT_OFFSET="1640",
                      RCA60_WORKER_START_STAGGER_SECONDS="8")
    import run_rca60_g001_additive as runner

    runner.CLUSTERS = tuple((name, ROOT / ".parallel" / f"{name}.kubeconfig") for name in workers)
    assert all(path.is_file() for _, path in runner.CLUSTERS)
    runner.ARMS = tuple(ARMS)
    runner.PREDECESSORS = protocol["memory_predecessors"]
    runner.RETRY_ON_FAILURE_ARMS = set(ARMS)
    runner.CHECK_PROVIDER_FAILURES = True
    runner.jobs = lambda: [{**job} for job in protocol["jobs"]]
    if retiring:
        execute = runner.execute
        retiring_root = drain_receipt.resolve().parents[2]

        def execute_after_cleanup(job, cluster, kubeconfig, earliest_start):
            if pid := retiring.get(cluster):
                process = Path(f"/proc/{pid}")
                while (process / "cwd").resolve() == retiring_root:
                    time.sleep(5)
            return execute(job, cluster, kubeconfig, earliest_start)

        runner.execute = execute_after_cleanup

    def command_for(case, arm):
        team = protocol["openings"][case][:(4 if arm == "fixed4" else 3)]
        command = [str(runner.PYTHON), "-m", "paper_experiments.run", "--method", "vanilla_mas",
                   "--provider", "qwen", "--model", MODEL, "--problem", case, "--repeats", "1",
                   "--ablation", ARMS[arm], "--classification", CLASSIFICATION,
                   "--max-rounds", "4", "--max-steps", "6", "--max-team-size", str(len(team)),
                   "--output-root", str(runner.OUTPUT / arm), "--native-guarded-ablations",
                   "--initial-team", *team]
        if arm == "marginal":
            command.extend(("--epsilon", str(EPSILON)))
        if arm in ONLINE:
            command.extend(("--memory-snapshot", str(SNAPSHOT), "--online-memory"))
        return command

    runner.command_for = command_for
    runner.result_for = lambda case, arm: max((runner.OUTPUT / arm).glob(f"*/{case}/repeat1/result.json"),
                                               key=lambda path: path.stat().st_mtime_ns, default=None)
    sys.argv[1:] = []
    for _ in range(3):
        runner.main()
        report = verify(protocol)
        if report["verified"] == report["planned"]:
            return 0
    return 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clusters", default=",".join(f"aiops-{letter}" for letter in "bcdefghijklm"))
    parser.add_argument("--drain-receipt", type=Path, help="Wait for prior diagnoses on their assigned workers")
    preview = parser.add_mutually_exclusive_group()
    preview.add_argument("--prepare-only", action="store_true")
    preview.add_argument("--report", action="store_true")
    args = parser.parse_args()
    workers = args.clusters.split(",")
    if len(workers) != len(set(workers)) or any(name not in {f"aiops-{c}" for c in "bcdefghijklmnopqrstu"} for name in workers):
        parser.error("Choose distinct study clusters")
    protocol = design()
    if args.report:
        assert read(WORK / "protocol.json") == protocol
        print(json.dumps(verify(protocol), ensure_ascii=False))
        return 0
    WORK.mkdir(parents=True, exist_ok=True)
    with (WORK / "launcher.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        record = WORK / "protocol.json"
        if record.is_file():
            assert read(record) == protocol, "Run already locked to different settings"
        else:
            write(record, protocol)
        SNAPSHOT.mkdir(exist_ok=True)
        seed = SNAPSHOT / "memory.json"
        if not seed.is_file():
            seed.write_bytes(b"[]\n")
        assert sha256(seed.read_bytes()).hexdigest() == protocol["seed_sha256"]
        print(f"{len(protocol['jobs'])} native runs with {len(protocol['memory_blocks'])} paired memory blocks", flush=True)
        return 0 if args.prepare_only else dispatch(workers, protocol, args.drain_receipt)


if __name__ == "__main__":
    raise SystemExit(main())
