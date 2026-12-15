#!/usr/bin/env python3
"""Audit the RCA60 matrix when mABC-style uses a separate frozen runtime."""

import argparse
from collections import Counter
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from reuse_rca60_background_runs import RUN_SETTINGS, audited_snapshot, design, run_key
from summarize_rca60_background_stress import build_report, markdown_summary, read, sha256


def summarize_split(primary, mabc):
    primary, mabc = primary.resolve(), mabc.resolve()
    if primary == mabc or any(work.parent.name != ".parallel" for work in (primary, mabc)):
        raise ValueError("Provide two separate locked run directories")
    model = read(primary / "protocol.json")["model"]
    with TemporaryDirectory() as directory:
        audits, protocols, designs, provenance = [], [], [], []
        for index, work in enumerate((primary, mabc)):
            snapshot = Path(directory) / str(index)
            snapshot.mkdir()
            root = work.parents[1]
            audits.append(audited_snapshot(root, work, snapshot, model))
            protocol = read(snapshot / "protocol.json")
            protocols.append(protocol)
            designs.append(design(root, protocol))
            provenance.append({"work": str(work), "protocol_sha256": sha256(snapshot / "protocol.json"),
                               "ledger_sha256": sha256(snapshot / "status.json")})

    main_protocol, mabc_protocol = protocols
    for name, default in RUN_SETTINGS.items():
        if main_protocol.get(name, default) != mabc_protocol.get(name, default):
            raise ValueError(f"The locked runs differ in {name}")
    if designs[0] != designs[1]:
        raise ValueError("The runs use different case manifests or topology")
    # Preserve metadata such as the frozen memory block order too.
    if main_protocol["design_sha256"] != mabc_protocol["design_sha256"]:
        raise ValueError("The runs use different design hashes")
    main_jobs = {run_key(job): job for job in main_protocol["jobs"]}
    mabc_jobs = {key: job for key, job in main_jobs.items() if job["arm"] == "mabc_style"}
    if not mabc_jobs or {run_key(job): job for job in mabc_protocol["jobs"]} != mabc_jobs:
        raise ValueError("The secondary run must match the complete mABC-style job list")

    main_report, mabc_report = audits
    combined = {}
    for field, left, right in (
        ("rows", {run_key(row): row for row in main_report["cases"]},
         {run_key(row): row for row in mabc_report["cases"]}),
        ("problems", main_report["problems"], mabc_report["problems"]),
        ("retryable", main_report["retryable_provider_failures"], mabc_report["retryable_provider_failures"]),
    ):
        if not left.keys() <= main_jobs.keys() - mabc_jobs.keys() or not right.keys() <= mabc_jobs.keys():
            raise ValueError(f"Unexpected method coverage in audited {field}")
        combined[field] = {**left, **right}

    evidence = {}
    for panel in designs[0][0]:
        left, right = (report["evidence"][panel] for report in audits)
        evidence[panel] = {
            "counts": dict(Counter(left["counts"]) + Counter(right["counts"])),
            "violations": left["violations"] + right["violations"],
        }
    report = build_report(main_protocol, designs[0][0], evidence=evidence, **combined)
    report["split_audit_sources"] = provenance
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("primary", type=Path)
    parser.add_argument("mabc", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--format", choices=("json", "markdown"), default="json")
    args = parser.parse_args()
    report = summarize_split(args.primary, args.mabc)
    if args.output:
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if args.format == "markdown":
        print(markdown_summary(report))
    else:
        print(json.dumps({key: report[key] for key in ("planned_runs", "verified_runs", "targets",
                          "certified_rejections", "full_matrix")}, ensure_ascii=False, indent=2))
    return 0 if report["complete"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
