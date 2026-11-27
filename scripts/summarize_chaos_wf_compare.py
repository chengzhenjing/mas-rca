#!/usr/bin/env python3
"""Summarize the eight-case four-method Chaos Workflow comparison."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
METHODS = ("ours", "vanilla_mas", "trioxpert_style", "mabc_style")


def mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def latest_result(root: Path, episode_id: str, method: str) -> Path | None:
    candidates = list((root / episode_id).glob("*/k8s_target_port-misconfig-analysis-2/repeat1/result.json"))
    candidates = [path for path in candidates if path.is_file()]
    for path in sorted(candidates, key=lambda item: item.stat().st_mtime, reverse=True):
        try:
            result = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if result.get("episode_id") == episode_id and result.get("method") == method:
            return path
    return None


def summarize(root: Path, plan_path: Path) -> dict:
    plan = yaml.safe_load(plan_path.read_text(encoding="utf-8"))
    episode_ids = [row["episode_id"] for row in plan["episodes"]]
    expected_per_method = len(episode_ids)
    expected_runs = expected_per_method * len(METHODS)
    rows: list[dict] = []
    missing: list[dict] = []
    for episode_id in episode_ids:
        for method in METHODS:
            path = latest_result(root, episode_id, method)
            if path is None:
                missing.append({"episode_id": episode_id, "method": method})
                continue
            result = json.loads(path.read_text(encoding="utf-8"))
            per_root = result.get("per_root_cause") or []
            triggers = result.get("scan_followup_triggers") or []
            rows.append({
                "episode_id": episode_id,
                "method": method,
                "environment_valid": result.get("error") is None and result.get("success") is not None,
                "error": result.get("error"),
                "success": result.get("success"),
                "root_cause_f1": result.get("root_cause_f1"),
                "component_set_f1": result.get("component_set_f1"),
                "predicted_root_cause_count": result.get("predicted_root_cause_count"),
                "exact_root_causes_found": sum(item.get("exact_match") is True for item in per_root),
                "components_found": sum(item.get("component_correct") is True for item in per_root),
                "rounds": result.get("rounds"),
                "TTA": result.get("TTA"),
                "llm_calls": result.get("llm_calls"),
                "in_tokens": result.get("in_tokens"),
                "out_tokens": result.get("out_tokens"),
                "scan_rules_enabled": (result.get("config") or {}).get("scan_signature_rules"),
                "scan_followup_trigger_count": len(triggers),
                "scan_followup_triggers": triggers,
                "result_path": str(path.resolve()),
            })

    methods = {}
    for method in METHODS:
        all_rows = [row for row in rows if row["method"] == method]
        valid = [row for row in all_rows if row["environment_valid"]]
        methods[method] = {
            "completed": len(all_rows),
            "valid": len(valid),
            "invalid_or_missing": expected_per_method - len(valid),
            "exact_set_correct": sum(row["success"] is True for row in valid),
            "exact_set_accuracy": mean([float(row["success"] is True) for row in valid]),
            "mean_root_cause_f1": mean([row["root_cause_f1"] for row in valid]),
            "mean_component_set_f1": mean([row["component_set_f1"] for row in valid]),
            "predicted_root_cause_count_distribution": dict(sorted(Counter(
                row["predicted_root_cause_count"] for row in valid
            ).items())),
            "components_found_distribution": dict(sorted(Counter(
                row["components_found"] for row in valid
            ).items())),
            "mean_TTA": mean([row["TTA"] for row in valid if row["TTA"] is not None]),
            "mean_llm_calls": mean([row["llm_calls"] for row in valid if row["llm_calls"] is not None]),
            "total_in_tokens": sum(row["in_tokens"] or 0 for row in valid),
            "total_out_tokens": sum(row["out_tokens"] or 0 for row in valid),
            "scan_rules_enabled_all": all(row["scan_rules_enabled"] is True for row in valid) if method == "ours" else all(row["scan_rules_enabled"] is False for row in valid),
            "scan_followup_trigger_total": sum(row["scan_followup_trigger_count"] for row in valid),
        }
    return {
        "complete": not missing and len(rows) == expected_runs,
        "expected_runs": expected_runs,
        "completed_runs": len(rows),
        "missing": missing,
        "methods": methods,
        "per_case": rows,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT / "aiopslab/data/results/paper_experiments/chaos_wf_compare")
    parser.add_argument("--plan", type=Path, default=ROOT / "scenario_augmentation/chaos_workflow/chaos_workflow_plan.yaml")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    summary = summarize(args.root, args.plan)
    output = args.output or args.root / "compare_summary.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0 if summary["complete"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
