"""Freeze a balanced matched-background stress version of both 60-case cohorts."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import random
from tempfile import TemporaryDirectory

from .design import ground_truth_for
from .dual import DEFAULT_DUAL_PLAN, ROOT, SINGLE_CASES, fault_http, validate_plan

SEED = "rca60-matched-background-20261212-v1"
DEFAULT_OUTPUT = ROOT / "experiment_archive/rca60_matched_background_120"
TREATED_COUNT = 48


def select_cases(rows, mechanisms, seed, mandatory=()):
    groups = defaultdict(list)
    for row in rows:
        groups[row["group_id"]].append(row["episode_id"])
    if len(groups) != 20 or any(len(ids) != 3 for ids in groups.values()):
        raise ValueError("Expected twenty topology groups with three cases each")
    if not set(mandatory) <= mechanisms.keys():
        raise ValueError("Mandatory controls must belong to the locked cohort")
    mandatory = set(mandatory)
    rng = random.Random(seed)
    total = Counter(item for values in mechanisms.values() for item in values)

    def imbalance(selected):
        counts = Counter(item for key in selected for item in mechanisms[key])
        differences = [abs(len(rows) * counts[item] - TREATED_COUNT * total[item]) for item in total]
        return max(differences), sum(x * x for x in differences)

    candidates = []
    eligible = [group for group, ids in sorted(groups.items()) if not set(ids) <= mandatory]
    for _ in range(1024):
        partial = set(rng.sample(eligible, len(rows) - TREATED_COUNT))
        excluded = {rng.choice(sorted(set(groups[group]) - mandatory)) for group in sorted(partial)}
        candidates.append(set(mechanisms) - excluded)
    return min(candidates, key=imbalance)


def build(
    single_path=SINGLE_CASES, dual_path=DEFAULT_DUAL_PLAN, *, match_all_single=False, match_all_dual=False,
):
    single_raw, dual_raw = single_path.read_bytes(), dual_path.read_bytes()
    single, dual = json.loads(single_raw), json.loads(dual_raw)
    rows = single["cases"]
    previous = {r["episode_id"] for r in rows if r["non_blocking_statuses_expected"][1] != 200}
    selected = select_cases(rows, {r["episode_id"]: (r["mechanism"],) for r in rows}, SEED + ":single", previous)
    for row in rows:
        matched = match_all_single or row["episode_id"] in selected
        row["matched_background"] = matched
        if matched:
            row["non_blocking_statuses_expected"] = [fault_http(row["mechanism"])] * 3

    rows = dual["episodes"]
    mechanisms = {r["episode_id"]: tuple(f["mechanism"] for f in r["faults"]) for r in rows}
    selected = select_cases(rows, mechanisms, SEED + ":dual")
    ordered = sorted(rows, key=lambda r: hashlib.sha256(f"{SEED}:{r['episode_id']}".encode()).digest())
    treated_dual = [row for row in ordered if row["episode_id"] in selected]
    if match_all_dual:
        # Assign the original background faults first so the extension preserves them.
        treated_dual.extend(row for row in ordered if row["episode_id"] not in selected)
    background_counts = Counter()
    for row in treated_dual:
        mechanism = min(mechanisms[row["episode_id"]], key=background_counts.__getitem__)
        background_counts[mechanism] += 1
        fault = ground_truth_for(mechanism, row["namespace"])
        fault["component"]["name"] = row["operation_paths"]["background"][-1]
        row["background_fault"] = {"mechanism": mechanism, **fault}

    for data, raw in ((single, single_raw), (dual, dual_raw)):
        data["stress_design"] = {
            "seed": SEED, "archived_parent_sha256": hashlib.sha256(raw).hexdigest(),
            "matched_background_cases": TREATED_COUNT,
            "selection": "Seeded by topology, balanced by mechanism; no model outcomes used.",
        }
    for panel, enabled, data, count in (
        ("single", match_all_single, single, len(single["cases"])),
        ("dual", match_all_dual, dual, len(treated_dual)),
    ):
        if enabled:
            data["stress_design"].update(
                matched_background_cases=count,
                extension=f"Preserve the original matched cases and add matching backgrounds to the remaining {panel} cases.",
            )
    validate_plan(dual)
    return single, dual


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--match-all-single", action="store_true", help="Add matching backgrounds to the remaining single cases")
    parser.add_argument("--match-all-dual", action="store_true", help="Add matching backgrounds to the remaining dual cases")
    args = parser.parse_args()
    out = args.output or DEFAULT_OUTPUT
    if args.output is None and (args.match_all_single or args.match_all_dual):
        scope = "both" if args.match_all_single and args.match_all_dual else "single" if args.match_all_single else "dual"
        out = out.with_name(f"rca60_matched_background_{scope}_all_120")
    out.mkdir(parents=True, exist_ok=True)
    single, dual = build(match_all_single=args.match_all_single, match_all_dual=args.match_all_dual)
    payloads = {
        out / name: json.dumps(data, ensure_ascii=False, indent=2) + "\n"
        for name, data in (("single_cases.json", single), ("dual_cases.json", dual))
    }
    for path, payload in payloads.items():
        if path.exists() and path.read_text(encoding="utf-8") != payload:
            raise ValueError(f"Use a new output directory for a different frozen design: {path}")
    with TemporaryDirectory(dir=out) as staging:
        for path, payload in payloads.items():
            staged = Path(staging) / path.name
            staged.write_text(payload, encoding="utf-8")
            try:
                path.hardlink_to(staged)
            except FileExistsError:
                if path.read_text(encoding="utf-8") != payload:
                    raise ValueError(f"Use a new output directory for a different frozen design: {path}") from None


if __name__ == "__main__":
    main()
