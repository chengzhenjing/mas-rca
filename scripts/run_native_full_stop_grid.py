#!/usr/bin/env python3
"""Collect isolated native Full trajectories for a stopping-parameter grid."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / ".parallel")]

from paper_experiments.common import GROUND_TRUTH, load_roles, paired_initial_team
from run_team_comparison import MODEL, SOURCE_FILES

NAME = "native_full_stop_grid_v1"
TAXONOMY_NAME = "native_full_stop_grid_taxonomies_v1"
CLASSIFICATIONS = ("system_layer", "fault_type", "observability")
SEED = 20261210
ROUND_GRID = [1, 2, 3, 4, 5]
EPSILON_GRID = [0.0, 0.025, 0.05, 0.075, 0.10, 0.125, 0.15, 0.175, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clusters", default=",".join(f"aiops-{x}" for x in "bcdefghi"))
    parser.add_argument("--all-classifications", action="store_true",
                        help="Collect new trajectories for all three expert classifications")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    cases = sorted(GROUND_TRUTH)
    assert len(cases) == 13
    empty = ROOT / ".parallel/team_comparison_inputs/empty_memory"
    name = TAXONOMY_NAME if args.all_classifications else NAME
    classifications = CLASSIFICATIONS if args.all_classifications else ("observability",)
    os.environ.update(RCA60_RUN_NAME=name, RCA60_CASES=",".join(cases), RCA60_MODEL=MODEL,
                      RCA60_LLM_TEMPERATURE="0", RCA60_EPSILON="1", RCA60_MEMORY_SNAPSHOT=str(empty),
                      RCA60_WORKER_START_STAGGER_SECONDS="15", RCA60_WORKER_PORT_OFFSET="32")
    import run_rca60_g001_additive as runner

    cluster_names = args.clusters.split(",")
    if len(set(cluster_names)) != len(cluster_names) or any(x not in {f"aiops-{c}" for c in "bcdefghijklmnopqrst"} for x in cluster_names):
        parser.error("Use distinct study worker clusters aiops-b through aiops-t")
    runner.CLUSTERS = tuple((name, ROOT / ".parallel" / f"{name}.kubeconfig") for name in cluster_names)
    arm_classifications = {classification: classification for classification in classifications} if args.all_classifications else {
        "full_paired": "observability",
    }
    pools = {classification: load_roles(classification) for classification in classifications}
    opening = {classification: {
        case: [role.id for role in paired_initial_team(pool, f"0:{case}:1", 3)] for case in cases
    } for classification, pool in pools.items()}
    order = [(case, arm) for case in cases for arm in arm_classifications]
    random.Random(SEED).shuffle(order)
    runner.jobs = lambda: [{"case": case, "arm": arm, "cohort": "native",
                            "environment": {"AIOPSLAB_DIAGNOSTIC_READ_ONLY": "1"}} for case, arm in order]
    runner.ARMS = tuple(arm_classifications)
    runner.RETRY_ON_FAILURE_ARMS = set(arm_classifications)
    runner.command_for = lambda case, arm: [
        str(runner.PYTHON), "-m", "paper_experiments.run", "--method", "ours", "--provider", "qwen",
        "--model", MODEL, "--problem", case, "--classification", arm_classifications[arm], "--ablation", "full",
        "--max-team-size", "3", "--max-rounds", "5", "--max-steps", "6", "--epsilon", "1", "--force-rounds",
        "--initial-team", *opening[arm_classifications[arm]][case],
        "--repeats", "1", "--memory-snapshot", str(empty), "--online-memory", "--output-root", str(runner.OUTPUT / arm),
    ]
    runner.result_for = lambda case, arm: max(
        (runner.OUTPUT / arm).glob(f"*/{case}/repeat1/result.json"), key=lambda path: path.stat().st_mtime, default=None,
    )
    if not args.dry_run:
        assert all(path.is_file() for _, path in runner.CLUSTERS)
        assert (empty / "memory.json").read_bytes() == b"[]\n"
        protocol = {"model": MODEL, "temperature": 0, "seed": SEED, "jobs": runner.jobs(),
                    "opening_teams": opening if args.all_classifications else opening["observability"],
                    "rounds": ROUND_GRID, "epsilons": EPSILON_GRID, "collection_epsilon": 1,
                    "empty_memory_sha256": sha(empty / "memory.json"),
                    "source_sha256": {name: sha(ROOT / name) for name in SOURCE_FILES}}
        if args.all_classifications:
            protocol["classifications"] = list(classifications)
            for path in ("paper_experiments/catalogs/default.yaml", "paper_experiments/catalogs/fault_type.yaml",
                         ".parallel/run_rca60_g001_additive.py", "scripts/run_native_full_stop_grid.py"):
                protocol["source_sha256"][path] = sha(ROOT / path)
        runner.WORK.mkdir(parents=True, exist_ok=True)
        lock = runner.WORK / "protocol.json"
        if lock.exists():
            assert json.loads(lock.read_text()) == protocol, "Existing grid has different locked inputs"
        else:
            lock.write_text(json.dumps(protocol, indent=2) + "\n")
    sys.argv[1:] = ["--dry-run"] if args.dry_run else []
    return runner.main()


if __name__ == "__main__":
    raise SystemExit(main())
