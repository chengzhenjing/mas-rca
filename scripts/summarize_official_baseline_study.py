"""Verify and summarize the official AIOpsLab baseline study."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
from statistics import mean
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / ".parallel")]

from audit_rca60_reporter_only_traces import audit
from paper_experiments.common import GROUND_TRUTH, ground_truth_for
from paper_experiments.multi_root import evaluate_root_causes
from paper_experiments.official_clients import REVISION, SOURCE_SHA256
from run_official_baseline_study import DESIGN, MODEL
from scenario_augmentation.rca60.dual import fault_http
from summarize_rca60_g001_additive import evaluate, same

MANIFESTS = {
    "single": ROOT / "experiment_archive/rca60_current_60/cases.json",
    "dual": ROOT / "experiment_archive/rca60_dual_60/cases.json",
}
OFFICIAL = ("flash", "react")
NATIVE = ("native_full", "native_fixed4")


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def valid_probes(case, report, panel):
    initial = report["baseline_verification"]
    injection = report["injection"]
    recovery = report["recovery"]
    phases = [initial, injection["injected"], recovery["verification"]]
    if not recovery["passed"] or not all(phase["passed"] for phase in phases):
        return False
    if panel == "single":
        probes = [phase["entry_probe"] for phase in phases]
        return (
            [p["status"] for p in probes] == case["entry_statuses_expected"]
            and [p["negative_control"]["statuses"] for p in probes]
            == [[code] for code in case["non_blocking_statuses_expected"]]
        )
    a, b = [fault_http(fault["mechanism"]) for fault in case["faults"]]
    background = case.get("background_fault")
    bg = fault_http(background["mechanism"]) if background else 200
    phases = [initial, injection["primary_only"], injection["injected"],
              recovery["secondary_only"], recovery["verification"]]
    expected = [(200, 200, 200), (a, 200, bg), (a, b, bg), (200, b, bg), (200, 200, 200)]
    if background:
        phases.append(injection["background_only"])
        expected.append((200, 200, bg))
    return all(
        phase["passed"] and phase["operation_statuses"] == {"primary": left, "secondary": right, "background": side}
        for phase, (left, right, side) in zip(phases, expected, strict=True)
    )


def checked_result(job, run, cases, protocol):
    result = read(run["result_path"])
    trace = read(run["trace_path"])
    case, arm, panel = (job[k] for k in ("case", "arm", "cohort"))
    method = {"native_full": "ours", "native_fixed4": "vanilla_mas"}.get(arm, arm)
    if result["error"] is not None or result["method"] != method:
        raise ValueError("Run method or error field does not match")
    calls = trace["llm_calls"]
    if (result["model"] != protocol["model"] or result["temperature"] != protocol["temperature"]
            or not calls or any(call["temperature"] != protocol["temperature"] for call in calls)):
        raise ValueError("Model or call temperature differs")
    if arm in OFFICIAL:
        steps = result["agent_steps"]
        stages = Counter(call["stage"] for call in calls)
        if (result["official_client"] != {"revision": REVISION, "source_sha256": SOURCE_SHA256[arm]}
                or not 1 <= steps <= result["max_steps"] == 30
                or stages[arm] != steps or (arm == "flash" and stages["flash_hindsight"] != steps)):
            raise ValueError("Official client or action sequence differs")
    if panel == "native":
        truth = ground_truth_for(case)
        if result["problem_id"] != case or not evaluate(result["ground_truth"], truth)["pair_at_1"]:
            raise ValueError("Native case identity or ground truth differs")
        if arm in NATIVE:
            config = result["config"]
            rounds = trace["rounds"]
            expected_rounds = len(rounds) == 4 if arm == "native_fixed4" else 1 <= len(rounds) <= 4
            if (config["max_team_size"] != 3 or config["max_rounds"] != 4 or not expected_rounds
                    or config["dynamic_team"] != (arm == "native_full")
                    or config["use_memory"] != (arm == "native_full")
                    or any(round_row.get("history_ids") for round_row in rounds)
                    or (arm == "native_fixed4" and (
                        len(rounds[0]["team"]) != 3 or not all(row["team"] == rounds[0]["team"] for row in rounds)
                    ))):
                raise ValueError("Native team or memory protocol differs")
        exact = all(same(result["prediction"].get(key), truth[key]) for key in ("system_level", "fault_type"))
        root_f1 = None
    else:
        expected = cases[panel][case]
        truth = expected["ground_truth"]
        if result["episode_id"] != case or not valid_probes(expected, result["augmentation"], panel):
            raise ValueError("Case identity or fault/recovery probes differ")
        if panel == "single":
            if not evaluate(result["ground_truth"], truth)["pair_at_1"]:
                raise ValueError("Single-fault ground truth differs")
            exact = evaluate(result["prediction"], truth)["pair_at_1"]
            root_f1 = None
        else:
            if not evaluate_root_causes(result["ground_truth"]["root_causes"], truth["root_causes"])["root_cause_exact_set"]:
                raise ValueError("Dual-fault ground truth differs")
            scores = evaluate_root_causes(result["prediction"].get("root_causes", []), truth["root_causes"])
            exact, root_f1 = scores["root_cause_exact_set"], scores["root_cause_f1"]
    if not math.isfinite(result["TTA"]) or result["TTA"] <= 0:
        raise ValueError("Missing positive diagnosis time")
    tokens = result["in_tokens"] + result["out_tokens"]
    if tokens <= 0:
        raise ValueError("Missing token usage")
    return {
        "cohort": panel, "case": case, "arm": arm, "exact": exact,
        "seconds": result["TTA"], "tokens": tokens, "agent_steps": result.get("agent_steps"),
        "rounds": result["rounds"], "root_f1": root_f1,
        "prometheus_deployed": result.get("prometheus_deployed", True) if panel in MANIFESTS else None,
    }


def summarize(work, native_work=None):
    protocol = read(work / "protocol.json")
    design_hashes = {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                     for path in (DESIGN, MANIFESTS["dual"])}
    if (protocol["official_revision"] != REVISION or protocol["source_sha256"] != SOURCE_SHA256
            or protocol["model"] != MODEL or protocol["temperature"] != 0
            or protocol["design_sha256"] != design_hashes):
        raise ValueError("Locked protocol differs from the verified study inputs")
    status = read(work / "status.json")["runs"]
    expected = {f"{row['case']}:{row['arm']}": row for row in protocol["jobs"]}
    if native_work:
        if read(native_work / "protocol.json") != protocol:
            raise ValueError("Native shard has a different locked protocol")
        native_runs = read(native_work / "status.json")["runs"]
        if any(expected[key]["cohort"] != "native" for key in native_runs):
            raise ValueError("Native shard contains a nonnative case")
        status.update(native_runs)
    cases = {
        panel: {row["episode_id"]: row for row in read(path)["cases" if panel == "single" else "episodes"]}
        for panel, path in MANIFESTS.items()
    }
    case_keys = {**{key: "single" for key in cases["single"]},
                 **{key: "dual" for key in cases["dual"]}, **dict.fromkeys(GROUND_TRUTH, "native")}
    canonical = {(case, arm, panel) for case, panel in case_keys.items()
                 for arm in ((*OFFICIAL, *NATIVE) if panel == "native" else OFFICIAL)}
    if len(expected) != 292 or {(v["case"], v["arm"], v["cohort"]) for v in expected.values()} != canonical:
        raise ValueError("The study does not match the three frozen cohorts")
    rows, problems = [], {}
    for key, run in status.items():
        if run["status"] != "completed":
            problems[key] = run.get("error", run["status"])
            continue
        try:
            rows.append(checked_result(expected[key], run, cases, protocol))
        except (KeyError, OSError, ValueError, TypeError, IndexError) as exc:
            problems[key] = f"Invalid result: {exc}"
    evidence_audit = {}
    for panel, manifest in MANIFESTS.items():
        clean = {f"{r['case']}:{r['arm']}": status[f"{r['case']}:{r['arm']}"]
                 for r in rows if r["cohort"] == panel}
        with TemporaryDirectory() as temp:
            directory = Path(temp)
            (directory / "status.json").write_text(json.dumps({"runs": clean}))
            (directory / "cohort.json").write_text(json.dumps({
                "cases": list(cases[panel]), "case_manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
            }))
            evidence_audit[panel] = audit(directory, manifest)
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["cohort"], row["arm"]].append(row)
    per_cohort = defaultdict(dict)
    for (panel, arm), group in grouped.items():
        n = len(group)
        values = {"cases": n, "correct": sum(r["exact"] for r in group), "rate": mean(r["exact"] for r in group)}
        for key in ("seconds", "tokens", "agent_steps", "rounds", "root_f1"):
            available = [r[key] for r in group if r[key] is not None]
            if available:
                values[f"mean_{key}"] = mean(available)
        per_cohort[panel][arm] = values
    return {
        "planned_runs": len(expected), "verified_runs": len(rows), "problems": problems,
        "complete": len(rows) == len(expected) and not problems and not any(
            group["violations"] for group in evidence_audit.values()
        ),
        "model": protocol["model"], "temperature": protocol["temperature"],
        "official_revision": protocol["official_revision"], "source_sha256": protocol["source_sha256"],
        "design_sha256": design_hashes,
        "evidence_audit": evidence_audit, "per_cohort": per_cohort, "cases": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("--native-work", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = summarize(args.work, args.native_work)
    if args.output:
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: v for key, v in report.items() if key != "cases"}, ensure_ascii=False))
    return 0 if report["complete"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
