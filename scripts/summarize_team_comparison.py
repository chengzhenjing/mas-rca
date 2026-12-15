"""Verify the controlled team comparison and summarize paired case outcomes."""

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
from paper_experiments.common import config_for, ground_truth_for, load_roles, paired_initial_team, vanilla_config_for
from paper_experiments.multi_root import evaluate_root_causes
from paper_experiments.static_mas import MABC_ROLES
from run_team_comparison import MODEL, NATIVE_ADDITIONS, NATIVE_ONLINE, PAIRED, SOURCE_FILES, jobs_for_study, read, sha256
from summarize_official_baseline_study import MANIFESTS, evaluate, same, valid_probes


def verify_memory(result, status, protocol, case, arm, panel):
    lineage = result["online_memory"]
    if panel != "native":
        if prior := protocol.get("memory_predecessors", {}).get(f"{case}:{arm}"):
            expected = status[prior]["online_memory"]["output_sha256"]
        else:
            expected = protocol["full_inputs"][case]["sha256"]
    elif arm in NATIVE_ONLINE and (index := protocol["native_order"].index(case)):
        prior = protocol["native_order"][index - 1]
        expected = status[f"{prior}:{arm}"]["online_memory"]["output_sha256"]
    else:
        expected = protocol["native_empty_sha256"]
    output = Path(lineage["output_path"]) / "memory.json"
    records = read(output)
    last = records[-1]
    if (lineage["input_sha256"] != expected or sha256(output) != lineage["output_sha256"]
            or len(records) != lineage["input_count"] + 1 or len(records) != lineage["output_count"]
            or last["problem_id"] != result["problem_id"] or last["ground_truth"] is not None
            or "unverified_prediction" not in last):
        raise ValueError("Memory input, output or unlabelled append differs from the locked lineage")
    if panel == "native" and arm in NATIVE_ONLINE:
        index = protocol["native_order"].index(case)
        if ([r["problem_id"] for r in records] != protocol["native_order"][:index + 1]
                or any(r["ground_truth"] is not None for r in records)):
            raise ValueError("Native memory includes a case or label outside its preceding diagnosis chain")
    return expected


def checked_row(job, run, status, protocol, manifests):
    case, arm, panel = (job[name] for name in ("case", "arm", "cohort"))
    result_path = Path(run["result_path"])
    result, trace = read(result_path), read(Path(run["trace_path"]))
    method, condition = ("ours", "static_initial" if arm == "full_frozen_team" else "full") if arm in PAIRED else (
        ("mabc_style", "full") if arm == "mabc_style" else ("vanilla_mas", arm)
    )
    rounds, calls, config = (trace["rounds"], trace["llm_calls"], result["config"])
    abstention = result.get("diagnosis_abstention")
    if (result["method"] != method or result["condition"] != condition or result["error"]
            or result["model"] != protocol["model"] or result["temperature"] != 0 or trace["model"] != protocol["model"]
            or not calls or any(call["temperature"] != 0 for call in calls)
            or not 1 <= result["rounds"] == len(rounds) <= config["max_rounds"] or config["max_steps"] != 6):
        raise ValueError("Method, model, or round and step budget differs")
    if abstention and (abstention not in {"no_valid_proposal", "no_valid_vote"} or result["success"]
                       or result["prediction"] != ({"root_causes": []} if panel == "dual" else {})
                       or rounds[-1]["phase"] != "unsubmitted_diagnosis"):
        raise ValueError("Invalid no-submission status")
    opening = rounds[0]["team"]
    if arm == "mabc_style":
        roles = tuple(MABC_ROLES)
        stages = [call["stage"].split(":") for call in calls]
        experts = tuple(dict.fromkeys(stage[1] for stage in stages if stage[0] == "mabc_expert"))
        votes = {stage[1] for stage in stages if stage[0] == "mabc_vote"}
        expected_votes = set() if abstention == "no_valid_proposal" else set(roles)
        if (tuple(opening) != roles or experts != roles or votes != expected_votes
                or config["max_rounds"] != 1 or config["max_team_size"] != 7
                or any(config[field] for field in ("dynamic_team", "use_memory", "calibration", "adjudication"))
                or (not abstention and trace["mabc_style"]["aggregation"]["method"]
                    != "mabc_agent_chain_one_complete_combination_vote_per_role")):
            raise ValueError("mABC-style role sequence, Agent Chain vote or budget differs")
    elif arm in PAIRED:
        expected_opening = ([role.id for role in paired_initial_team(load_roles("observability"), f"0:{case}:1", 3)]
                            if panel == "native" else protocol["full_inputs"][case]["roster"])
        expected_config = config_for(condition, epsilon=protocol.get("epsilon", 0.075),
                                     max_rounds=protocol.get("full_max_rounds", 4),
                                     lean_full=panel != "native", dual_evidence_sweep=panel == "dual").to_dict()
        expected_config["initial_team"] = expected_opening
        if opening != expected_opening or config != expected_config or (config["freeze_team"] and any(
            row["team"] != opening for row in rounds
        )):
            raise ValueError("Paired Full opening roster, freeze switch or shared config differs")
        if panel == "native" and any(row.get("history_ids") for row in rounds):
            raise ValueError("Native Full retrieved history from its empty input")
    elif arm in NATIVE_ADDITIONS:
        expected_config = vanilla_config_for(arm, max_rounds=4).to_dict()
        expected_opening = [role.id for role in paired_initial_team(load_roles("observability"), f"0:{case}:1", 3)]
        if (config != expected_config or opening != expected_opening
                or (arm != "vanilla_marginal_stop" and not abstention and len(rounds) != 4)
                or (arm != "vanilla_dynamic_team" and any(row["team"] != opening for row in rounds))):
            raise ValueError("The native comparison did not enable exactly the named addition")

    memory = verify_memory(result, status, protocol, case, arm, panel) if arm in (*PAIRED, *NATIVE_ONLINE) else None
    root_f1 = None
    if panel == "native":
        truth = ground_truth_for(case)
        if result["problem_id"] != case or not evaluate(result["ground_truth"], truth)["pair_at_1"]:
            raise ValueError("Native case identity or reference labels differ")
        correct = all(same(result["prediction"].get(key), truth[key]) for key in ("system_level", "fault_type"))
    else:
        expected = manifests[panel][case]
        truth = expected["ground_truth"]
        if (result["episode_id"] != case or not valid_probes(expected, result["augmentation"], panel)
                or result["observation_protocol"] != "rca60_controlled_v1"):
            raise ValueError("Case identity, observation protocol or fault/recovery probes differ")
        if panel == "single":
            if not evaluate(result["ground_truth"], truth)["pair_at_1"]:
                raise ValueError("Single-fault reference labels differ")
            correct = evaluate(result["prediction"], truth)["pair_at_1"]
        else:
            if not evaluate_root_causes(result["ground_truth"]["root_causes"], truth["root_causes"])["root_cause_exact_set"]:
                raise ValueError("Dual-fault reference labels differ")
            score = evaluate_root_causes(result["prediction"]["root_causes"], truth["root_causes"])
            correct, root_f1 = (score[key] for key in ("root_cause_exact_set", "root_cause_f1"))
    tokens = result["in_tokens"] + result["out_tokens"]
    if not math.isfinite(result["TTA"]) or result["TTA"] <= 0 or tokens <= 0:
        raise ValueError("Missing positive diagnosis time or token usage")
    summary = read(result_path.parents[2] / "summary.json")
    if arm in PAIRED and (classification := protocol.get("classification")) and summary.get("classification") != classification:
        raise ValueError("The diagnosis used a different expert taxonomy")
    retrieval = summary["memory_retrieval"]
    embedding_tokens = retrieval["embedding_tokens"] if retrieval else 0
    if summary["runs"] != 1 or type(embedding_tokens) is not int or embedding_tokens < 0:
        raise ValueError("Embedding usage must belong to exactly one valid run")
    return {"cohort": panel, "case": case, "arm": arm, "exact": correct, "root_f1": root_f1,
            "seconds": result["TTA"], "tokens": tokens, "embedding_tokens": embedding_tokens,
            "rounds": len(rounds), "tool_calls": result["tool_calls"],
            "diagnosis_abstention": abstention,
            "opening_team": opening, "teams": [row["team"] for row in rounds], "memory_input_sha256": memory,
            "history_hits": sum(len(row.get("history_ids", [])) for row in rounds)}


def summarize(augmented: Path, native: Path) -> dict:
    protocol = read(augmented / "protocol.json")
    if read(native / "protocol.json") != protocol:
        raise ValueError("Run shards do not share a locked protocol")
    _, canonical, native_order = jobs_for_study()
    if (protocol["jobs"] != canonical or protocol["native_order"] != native_order or protocol["model"] != MODEL
            or protocol["temperature"] != 0 or len(protocol["full_inputs"]) != 120
            or protocol["source_sha256"] != {path: sha256(ROOT / path) for path in SOURCE_FILES}
            or any(sha256(ROOT / path) != digest for path, digest in protocol["design_sha256"].items())):
        raise ValueError("The locked source, inputs or design differ from the current study")
    manifests = {panel: {item["episode_id"]: item for item in read(path)["cases" if panel == "single" else "episodes"]}
                 for panel, path in MANIFESTS.items()}
    expected = {f"{job['case']}:{job['arm']}": job for job in canonical}
    status = {}
    for work, is_native in ((augmented, False), (native, True)):
        shard = read(work / "status.json")["runs"]
        if any((expected[key]["cohort"] == "native") != is_native for key in shard):
            raise ValueError("Found a case logged in the wrong shard")
        status.update(shard)
    rows, problems = {}, {}
    for key, run in status.items():
        if run["status"] != "completed":
            problems[key] = run.get("error")
            continue
        try:
            rows[key] = checked_row(expected[key], run, status, protocol, manifests)
        except (IndexError, KeyError, OSError, TypeError, ValueError) as exc:
            problems[key] = f"Invalid result: {exc}"

    paired = defaultdict(Counter)
    for case, (panel, _) in protocol["cases"].items():
        dynamic, frozen = (rows.get(f"{case}:{arm}") for arm in PAIRED)
        if dynamic is None or frozen is None:
            continue
        if (dynamic["opening_team"], dynamic["memory_input_sha256"]) != (frozen["opening_team"], frozen["memory_input_sha256"]):
            problems[f"{case}:pair"] = "Opening roster or memory input differs"
            continue
        paired[panel]["pairs"] += 1
        paired[panel]["full_only" if dynamic["exact"] > frozen["exact"] else
                      "frozen_only" if frozen["exact"] > dynamic["exact"] else
                      "both_correct" if dynamic["exact"] else "both_incorrect"] += 1
        paired[panel]["full_changed_team"] += len({tuple(x) for x in dynamic["teams"]}) > 1

    evidence = {}
    for panel, manifest in MANIFESTS.items():
        with TemporaryDirectory() as folder:
            path = Path(folder)
            (path / "status.json").write_text(json.dumps({"runs": {key: status[key] for key, v in rows.items() if v["cohort"] == panel}}))
            (path / "cohort.json").write_text(json.dumps({"cases": list(manifests[panel]), "case_manifest_sha256": sha256(manifest)}))
            evidence[panel] = audit(path, manifest)
    groups = defaultdict(list)
    for row in rows.values():
        groups[row["cohort"], row["arm"]].append(row)
    metrics = defaultdict(dict)
    bounds = defaultdict(dict)
    cohort_size = Counter(panel for panel, _ in protocol["cases"].values())
    for (panel, arm), group in groups.items():
        metrics[panel][arm] = {"cases": len(group), "correct": sum(row["exact"] for row in group),
                               "accuracy": mean(row["exact"] for row in group),
                               "unsubmitted": sum(row["diagnosis_abstention"] is not None for row in group)}
        for key in ("seconds", "tokens", "embedding_tokens", "rounds", "tool_calls", "root_f1", "history_hits"):
            values = [row[key] for row in group if row[key] is not None]
            if values:
                metrics[panel][arm][f"mean_{key}"] = mean(values)
        correct = metrics[panel][arm]["correct"]
        bounds[panel][arm] = {
            "observed": len(group), "planned": cohort_size[panel],
            "min_correct": correct, "max_correct": correct + cohort_size[panel] - len(group),
        }
    margins = defaultdict(dict)
    for panel in cohort_size:
        keys = [case for case, (cohort, _) in protocol["cases"].items() if cohort == panel]
        for control in ("full_frozen_team", "mabc_style"):
            lo = hi = complete_pairs = 0
            for case in keys:
                full, other = (rows.get(f"{case}:{arm}") for arm in ("full_paired", control))
                full_min, full_max = (int(full["exact"]),) * 2 if full else (0, 1)
                other_min, other_max = (int(other["exact"]),) * 2 if other else (0, 1)
                lo += full_min - other_max
                hi += full_max - other_min
                complete_pairs += full is not None and other is not None
            margins[panel][control] = {"pairs": complete_pairs, "min_full_advantage": lo, "max_full_advantage": hi}
    return {"planned_runs": len(expected), "verified_runs": len(rows),
            "complete": len(rows) == len(expected) and not problems and not any(x["violations"] for x in evidence.values()),
            "model": MODEL, "source_sha256": protocol["source_sha256"], "design_sha256": protocol["design_sha256"],
            "native_order": native_order, "paired": paired, "per_cohort": metrics, "evidence_audit": evidence,
            "accuracy_bounds": bounds, "full_advantage_bounds": margins,
            "problems": problems, "cases": list(rows.values())}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("augmented", type=Path)
    parser.add_argument("native", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = summarize(args.augmented, args.native)
    if args.output:
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items() if key != "cases"}, ensure_ascii=False))
    return 0 if report["complete"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
