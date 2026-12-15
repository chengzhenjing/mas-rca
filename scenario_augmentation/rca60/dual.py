"""Freeze a paired RCA60 cohort with two independent failed frontend operations."""

from __future__ import annotations

import argparse
from collections import Counter
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
import random

import yaml

from .case_profile import MATCHED_BRANCH
from .design import APPLICATION, DEFAULT_OUTPUT, PROTOCOL, SUPPORTED_MECHANISMS, ground_truth_for

ROOT = Path(__file__).resolve().parents[2]
DUAL_MODE = "rca60_independent_dual_v1"
DEFAULT_DUAL_PLAN = ROOT / "experiment_archive/rca60_dual_60/cases.json"
SINGLE_CASES = ROOT / "experiment_archive/rca60_current_60/cases.json"
SOURCE_PLAN = DEFAULT_OUTPUT / "plan.yaml"
SEED = "rca60-dual-balanced-v1"
FAILURE_HTTP = {"business_http_500": 500, "api_contract_v1_v2": 422}
INTAKE = (
    "frontend 的聚合业务请求出现异常，响应包含各子操作状态。请查找造成业务操作失败的根因组件。"
    "整体 HTTP 状态只反映主操作，其他操作须逐项核实。"
)


def fault_http(mechanism: str) -> int:
    if mechanism not in SUPPORTED_MECHANISMS:
        raise ValueError(f"Unknown RCA60 mechanism: {mechanism}")
    return FAILURE_HTTP.get(mechanism, 503)


def _balanced_pairs(rng: random.Random) -> list[tuple[str, str]]:
    mechanisms = list(SUPPORTED_MECHANISMS)
    pairs = list(combinations(mechanisms, 2))
    rng.shuffle(mechanisms)
    omitted = {frozenset(mechanisms[i:i + 2]) for i in range(0, 6, 2)}
    result = [*pairs, *pairs, *(pair for pair in pairs if frozenset(pair) not in omitted)]
    rng.shuffle(result)
    while any(len(set(result[i:i + 3])) != 3 for i in range(0, len(result), 3)):
        rng.shuffle(result)
    return result


def _make_episode(source: dict, group: str, slot: int, pair: tuple[str, str], rng: random.Random) -> dict:
    src = source["topology"]
    namespace = f"rca60-{group}"
    case = "rcad-" + sha256(f"{SEED}:{group}:{slot}:{':'.join(pair)}".encode()).hexdigest()[:10]

    def branch(name: str, length: int) -> list[str]:
        return ["frontend", *[
            "svc-" + sha256(f"{SEED}:{group}:{name}:{index}".encode()).hexdigest()[:8]
            for index in range(length)
        ]]

    primary = branch("primary", len(src["main_chain"]) - 1)
    secondary = branch("secondary", min(4, max(2, len(src["independent_branches"]) + 1)))
    background = branch("background", max(2, len(src["background_chain"])))
    paths = [primary, secondary, background]
    services = sorted({name for path in paths for name in path})
    faults = []
    assigned = list(pair)
    rng.shuffle(assigned)
    for index, (mechanism, path) in enumerate(zip(assigned, paths[:2], strict=True), 1):
        truth = ground_truth_for(mechanism, namespace)
        truth["component"]["name"] = rng.choice(path[2:])
        faults.append({"fault_id": f"{case}:{index}", "mechanism": mechanism, "namespace": namespace, **truth})

    return {
        "episode_id": case, "problem_id": f"rca60-{case}-analysis", "group_id": group,
        "source_group_id": source["group_id"], "execution_mode": DUAL_MODE, "split": "confirmation",
        "repeat": 1, "seed": rng.randrange(2**31), "application": APPLICATION, "namespace": namespace,
        "case_profile": MATCHED_BRANCH, "observation_scope": "reporter_only",
        "topology": {"main_chain": primary, "independent_branches": [secondary[1]],
                     "background_chain": background[1:], "services": services,
                     "edges": [[a, b] for path in paths for a, b in zip(path, path[1:])]},
        "operation_paths": {"primary": primary, "secondary": secondary, "background": background},
        "visible_application_logs": ["frontend"],
        "workload": source["workload"], "faults": faults, "ground_truth": {"root_causes": faults},
        "incident_ticket": {"protocol": PROTOCOL, "intake": INTAKE, "reporting_service": "frontend",
                            "services": services},
        "competing_hypotheses": [],
        "dynamic_design": {"evidence_scope": "Only reporter application logs and same-log call observations."},
        "provenance": {"source_group_id": source["group_id"], "selection_seed": SEED},
    }


def build_plan(source_plan: Path = SOURCE_PLAN, single_cases: Path = SINGLE_CASES) -> dict:
    source_bytes = source_plan.read_bytes()
    sources = yaml.safe_load(source_bytes)["episodes"]
    single = json.loads(single_cases.read_text(encoding="utf-8"))
    excluded = {case["group_id"] for case in single["cases"]} | set(single["excluded_memory_groups"])
    eligible = [source for source in sources if source["group_id"] not in excluded
                and len(source["topology"]["main_chain"]) >= 3]
    rng = random.Random(SEED)
    groups = rng.sample(eligible, 20)
    pairs = _balanced_pairs(rng)
    episodes = [
        _make_episode(src, f"d{index + 1:03d}", slot, pairs[3 * index + slot], rng)
        for index, src in enumerate(groups) for slot in range(3)
    ]
    batch_order = [row["episode_id"] for row in episodes]
    memory_blocks = [batch_order[i:i + 6] for i in range(0, len(batch_order), 6)]
    for block in memory_blocks:
        rng.shuffle(block)
    result = {"mode": DUAL_MODE, "case_profile": MATCHED_BRANCH, "seed": SEED,
              "model": "qwen3.8-flash", "temperature": 0,
              "source_sha256": sha256(source_bytes).hexdigest(), "excluded_source_groups": sorted(excluded),
              "frozen_memory_sha256": single["frozen_memory_sha256"], "memory_blocks": memory_blocks,
              "mechanism_counts": dict(sorted(Counter(
                  fault["mechanism"] for row in episodes for fault in row["faults"]
              ).items())),
              "episodes": episodes}
    validate_plan(result)
    return result


def validate_plan(plan: dict) -> None:
    rows = plan.get("episodes", [])
    case_ids = [row["episode_id"] for row in rows]
    if plan.get("mode") != DUAL_MODE or len(case_ids) != 60 or len(set(case_ids)) != 60:
        raise ValueError("Expected sixty unique dual-fault RCA60 cases")
    blocks = [case for block in plan["memory_blocks"] for case in block]
    if len(blocks) != len(case_ids) or set(blocks) != set(case_ids):
        raise ValueError("Memory batches must partition the cases")
    group_pairs = Counter((row["group_id"], frozenset(f["mechanism"] for f in row["faults"])) for row in rows)
    if any(count != 1 for count in group_pairs.values()):
        raise ValueError("Each topology group requires distinct mechanism pairs")
    for row in rows:
        faults = row["faults"]
        paths = row["operation_paths"]
        names = [set(paths[key][1:]) for key in ("primary", "secondary", "background")]
        if (len(faults) != 2 or len({f["mechanism"] for f in faults}) != 2
                or any(path[0] != "frontend" or len(path) < 3 for path in paths.values())
                or any(a & b for a, b in combinations(names, 2))
                or any(f["component"]["name"] not in branch for f, branch in zip(faults, names[:2], strict=True))
                or row["ground_truth"]["root_causes"] != faults
                or row["source_group_id"] in plan["excluded_source_groups"]):
            raise ValueError(f"Invalid independent branch design for {row['episode_id']}")
        for fault in faults:
            fault_http(fault["mechanism"])
        if (background := row.get("background_fault")) is not None:
            mechanism = background.get("mechanism")
            target = background.get("component", {}).get("name")
            if mechanism not in {f["mechanism"] for f in faults} or target not in names[2]:
                raise ValueError(f"Invalid unscored background fault for {row['episode_id']}")
            expected = ground_truth_for(mechanism, row["namespace"])
            expected["component"]["name"] = target
            if background != {"mechanism": mechanism, **expected}:
                raise ValueError(f"Invalid unscored background fault for {row['episode_id']}")


def load_dual_episode(plan_path: Path, episode_id: str) -> dict:
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    validate_plan(plan)
    for row in plan["episodes"]:
        if row["episode_id"] == episode_id:
            return row
    raise ValueError(f"Missing RCA60 dual episode: {episode_id}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_DUAL_PLAN)
    args = parser.parse_args()
    plan = build_plan()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(plan, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
