"""Run and score paired telemetry-gap or matched-branch variants of four RCA60 cases."""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / ".parallel"))

from summarize_rca60_mechanism_study import aggregate, cohort, evaluate_run, read_json
from audit_rca60_reporter_only_traces import NATIVE_OBSERVATIONS, tool_outputs
from scenario_augmentation.rca60.observations import TELEMETRY_GAP_ENV_FIELDS


ARMS = ("full", "vanilla_dynamic_team")
MECHANISMS = ("business_http_500", "api_contract_v1_v2", "process_listen_port", "service_selector")
BASE = ROOT / ".parallel" / "rca60_reporter_only_60_v1"
GAP_NAME = "rca60_telemetry_gap_4_v1"
MATCHED_NAME = "rca60_matched_branch_4_v1"


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def audit_trace(path, telemetry_gap):
    counts = Counter()
    for tool, _, record in tool_outputs(read_json(path)):
        output = record.get("output", "")
        if tool in NATIVE_OBSERVATIONS:
            raise ValueError(f"Unscoped telemetry in {path}")
        if not telemetry_gap:
            if tool in {"inspect_logs", "inspect_call_chain", "inspect_config", "inspect_runtime"}:
                counts[tool] += 1
            continue
        if tool in {"inspect_logs", "inspect_call_chain"}:
            if not output.startswith("[ERROR]"):
                raise ValueError(f"Exposed {tool} in {path}")
            counts[tool] += 1
        if tool != "inspect_config" or output.startswith("[ERROR]"):
            continue
        config = json.loads(output)
        env = {entry["name"] for item in config.get("containers", []) for entry in item["env"]}
        if env & TELEMETRY_GAP_ENV_FIELDS or (config["kind"] == "Service" and "selector" in config):
            raise ValueError(f"Exposed configuration in {path}")
        counts[tool] += 1
    return counts


def prepare(matched_branch=False):
    locked = read_json(BASE / "cohort.json")
    summary = read_json(BASE / "paired_summary.json")
    original = read_json(BASE / "status.json")
    design_path = ROOT / locked["design_path"]
    episodes = {row["episode_id"]: row for row in cohort(locked["split"], design_path)}
    rows = {(r["case"], r["arm"]): r for r in summary["rows"]}
    if (sha256(design_path) != locked["design_sha256"] or len(rows) != 420 or summary["problems"]
            or set(summary["all_arms_paired_cases"]) != set(episodes) or not all(r["valid"] for r in rows.values())):
        raise ValueError("The source comparison must be the complete locked 60-case run")
    selected = []
    for mechanism in MECHANISMS:
        eligible = [
            episodes[block[-1]] for block in locked["memory_blocks"]
            if episodes[block[-1]]["faults"][0]["mechanism"] == mechanism
            and all(rows[block[-1], arm]["pair_at_1"] for arm in ARMS)
        ]
        def depth(episode):
            target = episode["ground_truth"]["component"]["name"]
            return episode["topology"]["main_chain"].index(target)
        chosen = min(eligible, key=lambda row: (-depth(row), row["episode_id"]))
        case = chosen["episode_id"]
        full = original["runs"][f"{case}:full"]
        snapshot = Path(full["command"][full["command"].index("--memory-snapshot") + 1])
        digest = full["online_memory"]["input_sha256"]
        if sha256(snapshot / "memory.json") != digest:
            raise ValueError(f"Original Full memory input changed for {case}")
        entry = {"case": case, "group": chosen["group_id"], "mechanism": mechanism,
                 "fault_depth": depth(chosen), "full_memory_input_sha256": digest}
        if matched_branch:
            main = chosen["topology"]["main_chain"]
            side = chosen["topology"]["background_chain"]
            if not side or set(main) & set(side):
                raise ValueError(f"{case} requires disjoint main and background chains")
            symptom = {"business_http_500": 500, "api_contract_v1_v2": 422}.get(mechanism, 503)
            entry.update(required_chain=main, background_chain=["frontend", *side],
                         required_fault=chosen["ground_truth"]["component"]["name"], background_fault=side[-1],
                         entry_statuses=[200, symptom, 200], background_statuses=[symptom] * 3)
        selected.append(entry)
    design = {
        "source_run": BASE.name, "source_cohort_sha256": sha256(BASE / "cohort.json"),
        "source_summary_sha256": sha256(BASE / "paired_summary.json"),
        "model": locked["model"], "temperature": original["temperature"], "arms": list(ARMS),
        "selection": "Jointly solved memory-block tails, one per mechanism, with deepest fault first and case ID as tiebreak.",
        "observation_scope": "telemetry_gap_v1",
        "hidden_evidence": ["all application logs", "all derived call chains",
                            "Service selectors", *sorted(TELEMETRY_GAP_ENV_FIELDS)],
        "observation_code_sha256": sha256(ROOT / "scenario_augmentation/rca60/observations.py"),
        "cases": selected,
    }
    if matched_branch:
        design.update(observation_scope="scoped_all_services", background="matched_fault",
                      opening_trace_followup=False, hidden_evidence=[])
        design["runtime_code_sha256"] = sha256(ROOT / "scenario_augmentation/rca60/runtime.py")
    return design, episodes, rows, original


def score(work, design, episodes, rows, original):
    state = read_json(work / "status.json")
    telemetry_gap = design["observation_scope"] == "telemetry_gap_v1"
    expected = {(x["case"], arm) for x in design["cases"] for arm in ARMS}
    if set(state["runs"]) != {f"{case}:{arm}" for case, arm in expected}:
        raise ValueError("The stress-test matrix is incomplete")
    reruns, audit = {}, Counter()
    for case, arm in sorted(expected):
        run = state["runs"][f"{case}:{arm}"]
        if run["status"] != "completed":
            raise ValueError(f"Run failed: {case}:{arm}")
        scored = evaluate_run(run, episodes[case], arm, design["model"],
                              fixed4_additive=True, observation_scope=design["observation_scope"])
        if not scored["valid"] or scored["initial_team"] != rows[case, arm]["initial_team"]:
            raise ValueError(f"Verification failed for {case}:{arm}: {scored['checks']}")
        if arm == "full" and run["online_memory"]["input_sha256"] != original["runs"][f"{case}:full"]["online_memory"]["input_sha256"]:
            raise ValueError(f"Full used a different memory input for {case}")
        raw = read_json(Path(run["result_path"]))
        if any(scored[k] <= 0 for k in ("TTA", "tokens", "rounds")):
            raise ValueError(f"Missing metrics for {case}:{arm}")
        audit.update(audit_trace(Path(run["trace_path"]), telemetry_gap))
        if not telemetry_gap:
            aug = raw["augmentation"]
            probes = [phase["entry_probe"] for phase in (
                aug["baseline_verification"], aug["injection"]["injected"], aug["recovery"]["verification"],
            )]
            plan = next(item for item in design["cases"] if item["case"] == case)
            if ([p["status"] for p in probes] != plan["entry_statuses"]
                    or [p["negative_control"]["statuses"] for p in probes] != [[v] for v in plan["background_statuses"]]
                    or any(p["negative_control"]["service"] != plan["background_chain"][1] for p in probes)):
                raise ValueError(f"Branch probe mismatch for {case}:{arm}")
            scored["branch_probes"] = probes
        scored["prediction"] = {key: raw["prediction"][key] for key in ("component", "system_level", "fault_type")}
        reruns[case, arm] = scored

    mixed = rows | reruns
    fields = ("pair_at_1", "component_correct", "system_level_correct", "fault_type_correct",
              "TTA", "tokens", "rounds")
    result = {
        "design": design,
        "evidence_scope_audit": {"runs": len(reruns), "checked_tool_responses": dict(audit)},
        "cases": [
            {**case, "ground_truth": episodes[case["case"]]["ground_truth"],
             "methods": {arm: {
                 "before": {k: rows[case["case"], arm][k] for k in fields},
                 "after": {k: reruns[case["case"], arm][k]
                           for k in (*fields, "prediction", *(() if telemetry_gap else ("branch_probes",)))},
             } for arm in ARMS}}
            for case in design["cases"]
        ],
        "hard_4": {arm: aggregate([r for (_, a), r in reruns.items() if a == arm]) for arm in ARMS},
        "original_4": {arm: aggregate([rows[case, a] for case, a in reruns if a == arm]) for arm in ARMS},
        "original_60": {arm: aggregate([r for (_, a), r in rows.items() if a == arm]) for arm in ARMS},
        "mixed_60": {arm: aggregate([r for (_, a), r in mixed.items() if a == arm])
                     for arm in dict.fromkeys(a for _, a in rows)},
        "hard_pair_counts": dict(Counter(
            ("both_correct" if reruns[case, ARMS[0]]["pair_at_1"] and reruns[case, ARMS[1]]["pair_at_1"]
             else "full_only" if reruns[case, ARMS[0]]["pair_at_1"]
             else "dynamic_only" if reruns[case, ARMS[1]]["pair_at_1"]
             else "both_wrong")
            for case in dict.fromkeys(case for case, _ in reruns)
        )),
    }
    write_json(work / "summary.json", result)
    print(json.dumps({k: result[k] for k in ("hard_4", "mixed_60", "hard_pair_counts")}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--matched-branch", action="store_true")
    parser.add_argument("--clusters", default="aiops-b,aiops-c,aiops-d,aiops-e,aiops-f,aiops-g,aiops-h,aiops-i")
    args = parser.parse_args()
    name = MATCHED_NAME if args.matched_branch else GAP_NAME
    work = ROOT / ".parallel" / name
    design, episodes, rows, original = prepare(args.matched_branch)
    lock = work / "selection.json"
    if lock.exists() and read_json(lock) != design:
        raise ValueError("The stress-test design differs from the locked selection")
    if args.report:
        if not lock.exists():
            raise ValueError("Missing locked selection")
        score(work, design, episodes, rows, original)
        return 0

    os.environ.update(
        RCA60_RUN_NAME=name, RCA60_CASES=",".join(row["case"] for row in design["cases"]),
        RCA60_MODEL=design["model"], RCA60_LLM_TEMPERATURE=str(design["temperature"]),
        RCA60_EPSILON=str(original["epsilon"]), RCA60_MEMORY_SNAPSHOT=original["memory_snapshot"],
        RCA60_CASE_PROFILE="matched_branch_v1", RCA60_REPORTER_LOGS_ONLY=str(int(not args.matched_branch)),
        RCA60_BACKGROUND_NEGATIVE_CONTROL="0", RCA60_HEALTHY_BACKGROUND=str(int(not args.matched_branch)),
        RCA60_OPENING_TRACE_FOLLOWUP="0", RCA60_TELEMETRY_GAP=str(int(not args.matched_branch)),
        RCA60_STOP_ON_CERTIFIED_RANKING="0",
    )
    import run_rca60_g001_additive as runner

    runner.ARMS = ARMS
    runner.CLUSTERS = tuple((name, ROOT / ".parallel" / f"{name}.kubeconfig") for name in args.clusters.split(","))
    if len(runner.CLUSTERS) != 8 or len(dict(runner.CLUSTERS)) != 8 or not all(p.is_file() for _, p in runner.CLUSTERS):
        raise ValueError("Use eight distinct configured test clusters")

    def command_for(case, arm):
        command = original["runs"][f"{case}:{arm}"]["command"].copy()
        command[command.index("--output-root") + 1] = str(runner.OUTPUT / arm)
        return command

    runner.command_for = command_for
    if not lock.exists():
        write_json(lock, design)
    sys.argv = [sys.argv[0], *(["--dry-run"] if args.dry_run else [])]
    return runner.main()


if __name__ == "__main__":
    raise SystemExit(main())
