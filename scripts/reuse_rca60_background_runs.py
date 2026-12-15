#!/usr/bin/env python3
"""Seed a prepared RCA60 run with verified diagnoses from unchanged cases."""

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

from summarize_rca60_background_stress import ROOT, read, sha256, summarize


LAUNCHER = ".parallel/run_rca60_background_stress.py"
TELEMETRY_CODE = "scenario_augmentation/rca60/observations.py"
# This exact upgrade adds the routes_visible mode and preserves modes 0 and 1.
ROUTE_OBSERVATION_UPGRADE = (
    "a6044d299010d67f2e1ad9c03aab6625098f8a32ffcc5118cc28aefe5eb47bd5",
    "43b328fd31d5b15d2e4e65e72ea6d0949a5c748a2bbf35cd921fafe8313b513f",
)
LEGACY_MANIFESTS = {
    panel: f"experiment_archive/rca60_matched_background_120/{panel}_cases.json"
    for panel in ("single", "dual")
}
RUN_SETTINGS = {"model": None, "temperature": None, "seed": None, "epsilon": None,
                "marginal_epsilon": None, "classification": "observability", "full_max_rounds": 4}


def run_key(row):
    return f"{row['case']}:{row['arm']}"


def design(root, protocol):
    names = protocol.get("case_manifests", LEGACY_MANIFESTS)
    rows = {}
    for panel, name in names.items():
        field = "cases" if panel == "single" else "episodes"
        rows[panel] = {row["episode_id"]: row for row in read(root / name)[field]}
    fixed = {name: digest for name, digest in protocol["design_sha256"].items() if name not in names.values()}
    return rows, fixed


def audited_snapshot(root, work, staging, model):
    for name in ("protocol.json", "status.json"):
        shutil.copyfile(work / name, staging / name)
    path = staging / "audit.json"
    script = """
import inspect
import json
from pathlib import Path
import sys
sys.path.insert(0, "scripts")
from summarize_rca60_background_stress import summarize
work, output, model = sys.argv[1:]
parameters = inspect.signature(summarize).parameters
options = {"expected_model": model} if "expected_model" in parameters else {}
if "strict_provider" in parameters:
    options["strict_provider"] = True
report = summarize(Path(work), **options)
Path(output).write_text(json.dumps(report), encoding="utf-8")
"""
    subprocess.run([str(root / "venv/bin/python"), "-c", script, str(staging), str(path), model],
                   cwd=root, check=True)
    report = read(path)
    if "retryable_provider_failures" not in report:
        raise ValueError(f"{work} was audited without checking provider failures")
    return report


def reusable(source, target, source_design, target_design, verified, *, allow_legacy_telemetry=False):
    for key, default in RUN_SETTINGS.items():
        if source.get(key, default) != target.get(key, default):
            raise ValueError(f"The locked runs differ in {key}")
    source_rows, source_fixed = source_design
    target_rows, target_fixed = target_design
    if source_fixed != target_fixed:
        raise ValueError("The shared topology design differs")
    old_code = {key: value for key, value in source["code_sha256"].items() if key != LAUNCHER}
    new_code = {key: value for key, value in target["code_sha256"].items() if key != LAUNCHER}
    legacy_telemetry = False
    if allow_legacy_telemetry:
        legacy_telemetry = (old_code.get(TELEMETRY_CODE), new_code.get(TELEMETRY_CODE)) == ROUTE_OBSERVATION_UPGRADE
    if legacy_telemetry:
        old_code[TELEMETRY_CODE] = new_code[TELEMETRY_CODE]
    if old_code != new_code:
        raise ValueError("The diagnostic source code differs")

    old_jobs = {run_key(job): job for job in source["jobs"]}
    new_jobs = {run_key(job): job for job in target["jobs"]}
    old_predecessors = source["memory_predecessors"]
    new_predecessors = target["memory_predecessors"]
    kept = set()
    for key in verified:
        old = old_jobs[key]
        if legacy_telemetry and old.get("environment", {}).get("RCA60_TELEMETRY_GAP") not in {"0", "1"}:
            continue
        case, panel = old["case"], old["cohort"]
        if (old == new_jobs.get(key)
                and source_rows[panel][case] == target_rows[panel].get(case)
                and source["full_inputs"].get(case) == target["full_inputs"].get(case)
                and old_predecessors.get(key) == new_predecessors.get(key)):
            kept.add(key)
    while affected := {key for key in kept if key in new_predecessors and new_predecessors[key] not in kept}:
        kept.difference_update(affected)
    return kept


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", type=Path, help="A new run locked with --prepare-only")
    parser.add_argument("sources", nargs="+", type=Path, help="Run directories under their original runtime .parallel directories")
    parser.add_argument("--allow-legacy-telemetry", action="store_true",
                        help="Accept unchanged telemetry modes across the reviewed routes_visible upgrade")
    args = parser.parse_args()
    target = args.target.resolve()
    if target.parent != ROOT / ".parallel" or (target / "status.json").exists():
        parser.error("Use a prepared target in the current runtime without an existing ledger")
    protocol = read(target / "protocol.json")
    target_design = design(ROOT, protocol)
    ledgers, evidence = {}, []
    for path in args.sources:
        source = path.resolve()
        root = source.parents[1]
        if source == target or source.parent.name != ".parallel":
            parser.error("Each source must identify a separate original run")
        with TemporaryDirectory() as temporary:
            staging = Path(temporary)
            report = audited_snapshot(root, source, staging, protocol["model"])
            previous = read(staging / "protocol.json")
            status = read(staging / "status.json")["runs"]
            verified = {run_key(row) for row in report["cases"]}
            keys = reusable(previous, protocol, design(root, previous), target_design, verified,
                            allow_legacy_telemetry=args.allow_legacy_telemetry)
            for key in keys:
                if key in ledgers and ledgers[key] != status[key]:
                    raise ValueError(f"Multiple different results would be imported for {key}")
                ledgers[key] = status[key]
            evidence.append({"source": str(source), "protocol_sha256": sha256(staging / "protocol.json"),
                             "ledger_sha256": sha256(staging / "status.json"), "reused": sorted(keys)})
    if not ledgers:
        raise ValueError("No audited runs match the new protocol")

    snapshots = {row["snapshot"] for row in protocol["full_inputs"].values()}
    if len(snapshots) != 1:
        raise ValueError("The prepared protocol must use one frozen snapshot")
    timestamp = datetime.now(timezone.utc).isoformat()
    with TemporaryDirectory(dir=target) as temporary:
        staged = Path(temporary)
        shutil.copyfile(target / "protocol.json", staged / "protocol.json")
        ledger = staged / "status.json"
        payload = {"started_at": timestamp, "updated_at": timestamp, "mode": "vanilla_plus_one",
                   "model": protocol["model"], "temperature": protocol["temperature"],
                   "classification": protocol.get("classification", "observability"), "epsilon": protocol["epsilon"],
                   "case_ids": sorted({job["case"] for job in protocol["jobs"]}), "memory_snapshot": snapshots.pop(),
                   "expected_runs": len(protocol["jobs"]), "runs": dict(sorted(ledgers.items()))}
        ledger.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        audited = summarize(staged, expected_model=protocol["model"], strict_provider=True)
        if audited["problems"] or {run_key(row) for row in audited["cases"]} != ledgers.keys():
            raise ValueError(f"Imported rows failed the target audit: {audited['problems']}")
        proof = staged / "reuse.json"
        proof.write_text(json.dumps({"target_protocol_sha256": sha256(staged / "protocol.json"),
                                     "allow_legacy_telemetry": args.allow_legacy_telemetry,
                                     "sources": evidence}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        proof.replace(target / "reuse.json")
        (target / "status.json").hardlink_to(ledger)
    print(f"Imported {len(ledgers)} verified jobs", dict(Counter(row["cohort"] for row in audited["cases"])))


if __name__ == "__main__":
    main()
