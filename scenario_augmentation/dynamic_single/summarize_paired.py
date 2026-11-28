#!/usr/bin/env python3
"""Recover real per-run summaries and aggregate a paired experiment batch."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
from typing import Any


METRICS = (
    "success_rate", "rca_succ_stratus_mean", "component_accuracy",
    "pair_at_1_mean", "avg_rounds", "avg_tool_calls",
)


def latest_summary(batch_root: Path, record: dict[str, Any]) -> Path | None:
    output = batch_root / record["output_root"]
    candidates = sorted(output.rglob("summary.json"), key=lambda path: path.stat().st_mtime)
    return candidates[-1] if candidates else None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-root", type=Path, required=True)
    args = parser.parse_args()
    root = args.batch_root.resolve()
    state = json.loads((root / "run_state.json").read_text(encoding="utf-8"))
    records = []
    groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for old in state["records"]:
        record = {key: old.get(key) for key in ("suite", "episode_id", "method", "returncode")}
        path = latest_summary(root, old)
        summary = json.loads(path.read_text(encoding="utf-8")) if path else None
        record["summary"] = str(path.relative_to(root)) if path else None
        record["status"] = (
            "completed" if summary and summary.get("errors") == 0
            else "failed" if summary or old.get("returncode") else "missing"
        )
        record["error"] = summary["rows"][0].get("error") if summary and summary.get("rows") else None
        record["metrics"] = {key: summary.get(key) for key in METRICS} if summary else None
        records.append(record)
        if summary:
            groups[(old["suite"], old["method"])].append(summary)

    aggregated = {}
    for (suite, method), summaries in sorted(groups.items()):
        entry = {"runs": len(summaries)}
        for key in METRICS:
            values = [item[key] for item in summaries if item.get(key) is not None]
            entry[key] = round(sum(values) / len(values), 4) if values else None
        entry["errors"] = sum(item.get("errors", 0) for item in summaries)
        aggregated[f"{suite}/{method}"] = entry
    result = {
        "batch_status": state["status"],
        "reported_runs": len(state["records"]),
        "total_runs": state["total_runs"],
        "current": state.get("current"),
        "completed": sum(item["status"] == "completed" for item in records),
        "failed": sum(item["status"] == "failed" for item in records),
        "missing": sum(item["status"] == "missing" for item in records),
        "aggregate": aggregated,
        "records": records,
    }
    (root / "progress_summary.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8",
    )
    print(json.dumps({key: value for key, value in result.items() if key != "records"}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
