#!/usr/bin/env python3
"""Audit paired stress runs and report the predeclared accuracy checks."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from random import Random
from statistics import mean
from tempfile import TemporaryDirectory

from summarize_team_comparison import checked_row, read, sha256, verify_memory, audit
from summarize_official_baseline_study import checked_result
from paper_experiments.common import load_roles, retryable_provider_failures, vanilla_config_for
from paper_experiments.core import MemoryStore
from scenario_augmentation.rca60.observations import scoped_roles
from run_rca60_background_stress import (
    ARMS, DEFAULT_OUTPUT, FIXED_CONTROL, FIXED_FOUR_EXPERTS,
    MODEL, ONLINE_ARMS, PAIRED, ROOT,
)

METHOD_LABELS = {
    FIXED_CONTROL: "三专家固定四轮",
    FIXED_FOUR_EXPERTS: "四专家固定四轮",
    "vanilla_dynamic_team": "+ 动态团队",
    "vanilla_marginal_stop": "+ 边际停止",
    "vanilla_calibration": "+ 置信度校准",
    "vanilla_memory": "+ 共享记忆",
    "full_paired": "**Full**",
    "full_frozen_team": "Full 冻结团队",
    "mabc_style": "mABC-style",
    "flash": "官方 FLASH",
    "react": "官方 ReAct",
}


def summarize(work, *, expected_model=MODEL, strict_provider=False):
    protocol = read(work / "protocol.json")
    classification = protocol.get("classification", "observability")
    if (protocol["model"] != expected_model or protocol["temperature"] != 0
            or classification not in ("observability", "fault_type", "system_layer")
            or protocol.get("full_max_rounds", 4) not in range(1, 6)
            or set(protocol["marginal_epsilon"]) != {"single", "dual"}
            or any(not 0 <= value <= 1 for value in (protocol["epsilon"], *protocol["marginal_epsilon"].values()))
            or any(sha256(ROOT / name) != digest
                   for key in ("design_sha256", "code_sha256") for name, digest in protocol[key].items())):
        raise ValueError("The deployed code or case manifests differ from the locked run")
    names = protocol.get("case_manifests", {
        panel: str((DEFAULT_OUTPUT / f"{panel}_cases.json").relative_to(ROOT)) for panel in ("single", "dual")
    })
    if set(names) != {"single", "dual"} or any(name not in protocol["design_sha256"] for name in names.values()):
        raise ValueError("Both case manifests must belong to the locked design")
    paths = {panel: ROOT / name for panel, name in names.items()}
    manifests = {panel: {row["episode_id"]: row for row in read(path)["cases" if panel == "single" else "episodes"]}
                 for panel, path in paths.items()}
    pool = {role.id for role in scoped_roles(load_roles(classification))}
    expected = {f"{job['case']}:{job['arm']}": job for job in protocol["jobs"]}
    counts = Counter((job["cohort"], job["arm"]) for job in expected.values())
    predecessors = protocol.get("memory_predecessors", {})
    status = read(work / "status.json")["runs"]
    rows, problems, retryable = {}, {}, {}
    for key, run in status.items():
        job = expected[key]
        case, arm, panel = (job[k] for k in ("case", "arm", "cohort"))
        if arm in PAIRED and job["epsilon"] != protocol["epsilon"]:
            raise ValueError("Paired Full jobs must use the locked threshold")
        if arm == "vanilla_marginal_stop" and job["epsilon"] != protocol["marginal_epsilon"][panel]:
            raise ValueError("Marginal-stop jobs must use the locked cohort threshold")
        if run["status"] != "completed":
            problems[key] = run.get("error")
            if failures := run.get("provider_failures"):
                retryable[key] = failures
            continue
        try:
            if (strict_provider or counts[panel, arm] == 60) and read(Path(run["result_path"])).get("failed_llm_calls"):
                if failures := retryable_provider_failures(read(Path(run["trace_path"]))):
                    retryable[key] = failures
                    problems[key] = f"Provider request failed after retries: {'; '.join(failures)}"
                    continue
            if arm in {*PAIRED, "mabc_style"}:
                row = checked_row(job, run, status, protocol, manifests)
            elif arm in {"flash", "react"}:
                row = checked_result(job, run, manifests, protocol)
            else:
                result = read(Path(run["result_path"]))
                fixed_team = arm in {FIXED_CONTROL, FIXED_FOUR_EXPERTS}
                baseline = "vanilla" if fixed_team else arm
                roster = list(protocol["full_inputs"][case]["roster"])
                if arm == FIXED_FOUR_EXPERTS:
                    roster.append(Random(f"{protocol['seed']}:{case}").choice(sorted(pool - set(roster))))
                expected_config = vanilla_config_for(
                    baseline, max_rounds=4, max_team_size=len(roster), epsilon=job.get("epsilon", 0.075),
                ).to_dict()
                if fixed_team:
                    expected_config["initial_team"] = roster
                if result["condition"] != baseline or result["config"] != expected_config:
                    raise ValueError("Unexpected additive configuration or diagnosis budget")
                if read(Path(run["result_path"]).parents[2] / "summary.json").get("classification") != classification:
                    raise ValueError("The diagnosis used a different expert taxonomy")
                rounds = read(Path(run["trace_path"]))["rounds"]
                if (rounds[0]["team"] != roster or not 1 <= result["rounds"] == len(rounds) <= 4
                        or (arm != "vanilla_dynamic_team" and any(item["team"] != roster for item in rounds))
                        or (arm != "vanilla_marginal_stop" and not result.get("diagnosis_abstention") and len(rounds) != 4)):
                    raise ValueError("The additive team or round trace differs from the locked comparison")
                if arm in ONLINE_ARMS:
                    verify_memory(result, status, protocol, case, arm, panel)
                row = checked_result({**job, "arm": "vanilla_mas"}, run, manifests, protocol)
                row["arm"] = arm
            if arm in (*PAIRED, *ONLINE_ARMS):
                prior = predecessors.get(key)
                input_path = (status[prior]["online_memory"]["output_path"] if prior
                              else protocol["full_inputs"][case]["snapshot"])
                output_path = Path(run["online_memory"]["output_path"]) / "memory.json"
                # The runtime normalizes older evidence summaries on first load.
                if read(output_path)[:-1] != MemoryStore(input_path).records:
                    raise ValueError("Online memory altered preceding records after normalization")
            rows[key] = row
        except (IndexError, KeyError, OSError, TypeError, ValueError) as exc:
            problems[key] = f"Invalid result: {exc}"

    evidence = {}
    for panel, path in paths.items():
        with TemporaryDirectory() as directory:
            audit_dir = Path(directory)
            (audit_dir / "status.json").write_text(json.dumps({"runs": {key: status[key] for key, row in rows.items()
                                                                      if row["cohort"] == panel}}))
            (audit_dir / "cohort.json").write_text(json.dumps({"cases": list(manifests[panel]), "case_manifest_sha256": sha256(path)}))
            evidence[panel] = audit(audit_dir, path)
    for result in evidence.values():
        for key, tool, violation in result["violations"]:
            rows.pop(key, None)
            problems[key] = f"Invalid observation scope: {tool}: {violation}"
    while affected := {key: prior for key, prior in predecessors.items() if key in rows and prior not in rows}:
        for key, prior in affected.items():
            del rows[key]
            problems[key] = f"Memory input depends on an unaudited predecessor: {prior}"
            if prior in retryable:
                retryable[key] = [f"Memory input depends on {prior}"]
    return build_report(protocol, manifests, rows, problems, retryable, evidence)


def build_report(protocol, manifests, rows, problems, retryable, evidence):
    expected = {f"{job['case']}:{job['arm']}": job for job in protocol["jobs"]}
    counts = Counter((job["cohort"], job["arm"]) for job in expected.values())
    groups = defaultdict(list)
    for row in rows.values():
        groups[row["cohort"], row["arm"]].append(row)
    metrics = defaultdict(dict)
    for (panel, arm), group in groups.items():
        stats = {"cases": len(group), "correct": sum(row["exact"] for row in group), "accuracy": mean(row["exact"] for row in group)}
        for field in ("seconds", "tokens", "rounds", "root_f1", "agent_steps", "embedding_tokens"):
            values = [row[field] for row in group if row.get(field) is not None]
            if values:
                stats[f"mean_{field}"] = mean(values)
        metrics[panel][arm] = stats
    complete = len(rows) == len(expected) and not problems and not any(r["violations"] for r in evidence.values())
    bounds = defaultdict(dict)
    for (panel, arm), planned in counts.items():
        if planned == 60:
            group = groups[panel, arm]
            correct = sum(row["exact"] for row in group)
            bounds[panel][arm] = {"min_correct": correct, "max_correct": correct + planned - len(group)}
    single_margin = None
    if all(counts["single", arm] == 60 for arm in ("full_paired", "mabc_style")):
        pairs = [(rows.get(f"{case}:full_paired"), rows.get(f"{case}:mabc_style")) for case in manifests["single"]]
        single_margin = {
            "min_full_minus_mabc": sum((int(a["exact"]) if a else 0) - (int(b["exact"]) if b else 1) for a, b in pairs),
            "max_full_minus_mabc": sum((int(a["exact"]) if a else 1) - (int(b["exact"]) if b else 0) for a, b in pairs),
        }
    rejections = [
        {"cohort": panel, "arm": arm, "certified_min_correct": interval["min_correct"]}
        for panel, results in bounds.items() for arm, interval in results.items()
        if interval["min_correct"] > 48
    ]
    if single_margin is not None and single_margin["max_full_minus_mabc"] <= 0:
        rejections.append({"cohort": "single", "max_full_minus_mabc": single_margin["max_full_minus_mabc"]})
    elif single_margin is not None and bounds["single"]["mabc_style"]["min_correct"] >= 48:
        rejections.append({"cohort": "single", "max_full_correct_under_cap": 48,
                           "min_mabc_correct": bounds["single"]["mabc_style"]["min_correct"]})
    cohort_full_matrix = {}
    for panel, cases in manifests.items():
        required = {f"{case}:{arm}" for case in cases for arm in ARMS}
        planned = {key for key, job in expected.items() if job["cohort"] == panel}
        verified = {key for key, row in rows.items() if row["cohort"] == panel}
        cohort_full_matrix[panel] = len(cases) == 60 and required == planned == verified
    full_matrix = complete and all(cohort_full_matrix.values())
    targets = None
    if full_matrix:
        targets = {
            "single_full_above_mabc": metrics["single"]["full_paired"]["correct"] > metrics["single"]["mabc_style"]["correct"],
            "every_method_at_most_80_percent": all(v["correct"] <= 48 for panel in metrics.values() for v in panel.values()),
        }
    return {"model": protocol["model"], "planned_runs": len(expected), "verified_runs": len(rows),
            "complete": complete, "full_matrix": full_matrix,
            "cohort_full_matrix": cohort_full_matrix,
            "certified_rejections": rejections,
            "targets": targets, "accuracy_bounds": bounds, "single_margin_bounds": single_margin,
            "per_cohort": metrics, "cases": list(rows.values()), "evidence": evidence, "problems": problems,
            "retryable_provider_failures": retryable}


def markdown_summary(report):
    lines = [f"模型 `{report['model']}`"]
    for panel, name in (("single", "单故障"), ("dual", "双故障")):
        lines.extend(["", f"### {name} 60 例", ""])
        if not report["cohort_full_matrix"][panel]:
            lines.extend(["评测进行中，表中仅统计已核验案例。", ""])
        lines.extend([
            "| 方法 | 正确数 / 核验数 | 成功率 | 平均诊断时间（分钟） | 平均诊断 Token | 平均轮数或步数 |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ])
        stats = report["per_cohort"].get(panel, {})
        for arm, label in METHOD_LABELS.items():
            if arm not in stats:
                lines.append(f"| {label} | — | — | — | — | — |")
                continue
            data = stats[arm]
            if "mean_rounds" in data:
                rounds = f"{data['mean_rounds']:.2f} 轮"
            elif "mean_agent_steps" in data:
                rounds = f"{data['mean_agent_steps']:.2f} 步"
            else:
                rounds = "—"
            lines.append(
                f"| {label} | {data['correct']}/{data['cases']} | {data['accuracy']:.1%} | "
                f"{data['mean_seconds'] / 60:.2f} | {data['mean_tokens']:,.0f} | {rounds} |"
            )
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--format", choices=("json", "markdown"), default="json")
    args = parser.parse_args()
    report = summarize(args.work, expected_model=args.model)
    if args.output:
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if args.format == "markdown":
        print(markdown_summary(report))
    else:
        keys = ("model", "planned_runs", "verified_runs", "complete", "cohort_full_matrix", "targets", "per_cohort", "problems")
        print(json.dumps({key: report[key] for key in keys}, ensure_ascii=False, indent=2))
    return 0 if report["complete"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
