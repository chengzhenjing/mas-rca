"""Check that completed RCA60 model calls respected each case's log scope."""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re


MASK_REJECTION = "application logs are unavailable under the observation scope"
NATIVE_OBSERVATIONS = {"exec_shell", "get_logs", "get_traces", "read_traces", "get_metrics", "read_metrics"}
# JSON strings cannot contain raw control characters. A trimmed response can
# split a service name across the multiline truncation marker.
TRACE_ORIGIN = re.compile(r'"_log_service"\s*:\s*"([^"\\\x00-\x1f]+)"')
NONEMPTY_TRACE = re.compile(r'"trace_count"\s*:\s*[1-9]')


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def tool_outputs(trace):
    for record in trace.get("official_observations", []):
        source = record["source"]
        yield source["tool"], source["parameters"].get("service"), record
    for record in trace.get("mabc_style", {}).get("tool_records", {}).values():
        source = record["source"]
        yield source["tool"], source["parameters"].get("service"), record
    seen = set()
    for call in trace["llm_calls"]:
        for message in call["messages"]:
            content = message.get("content")
            if (call.get("stage") == "dual_failed_operation_verification" and message.get("role") == "user"
                    and isinstance(content, str)):
                for record in json.loads(content)["current_observations"]:
                    source = record["source"]
                    yield source["tool"], source["parameters"]["service"], record
                continue
            if message.get("role") != "tool" or not isinstance(content, str) or content in seen:
                continue
            seen.add(content)
            try:
                record = json.loads(content)
            except ValueError:
                continue
            if isinstance(record, dict):
                source = record.get("source") or record
                yield source.get("tool"), source.get("parameters", {}).get("service"), record


def audit(work, manifest):
    design = read_json(manifest)
    cases = design["episodes"] if design.get("mode") == "rca60_independent_dual_v1" else design["cases"]
    visibility = {
        case["episode_id"]: set(case["visible_application_logs"])
        for case in cases
    }
    state = read_json(work / "status.json")
    cohort = read_json(work / "cohort.json")
    if set(cohort["cases"]) != set(visibility) or len(visibility) != len(cases):
        raise ValueError("The run must match the cases in the manifest")
    if digest := cohort.get("case_manifest_sha256"):
        if hashlib.sha256(manifest.read_bytes()).hexdigest() != digest:
            raise ValueError("The manifest differs from the locked case scopes")
    elif cohort.get("observation_scope") != "reporter_only":
        raise ValueError("The run must declare its case observation scopes")

    counts, violations = Counter(), []
    for key, run in state["runs"].items():
        if run["status"] != "completed":
            continue
        visible = visibility[run["case"]]
        trace = read_json(Path(run["trace_path"]))
        counts["runs"] += 1
        for tool, target, record in tool_outputs(trace):
            output = record.get("output", "")
            if tool in NATIVE_OBSERVATIONS:
                violations.append((key, tool, "unscoped observation"))
            elif tool == "inspect_logs" and target not in visible:
                if target is None and record.get("ok") is False and output.startswith("[ERROR]"):
                    counts["invalid_log_requests"] += 1
                    continue
                counts["masked_log_attempts"] += 1
                if MASK_REJECTION not in output or record.get("ok") is not False:
                    violations.append((key, tool, "missing mask rejection"))
            elif tool == "inspect_call_chain":
                counts["trace_queries"] += 1
                # Tool output may be trimmed before delivery to the model.
                origins = TRACE_ORIGIN.findall(output)
                counts["trace_log_origins"] += len(origins)
                if set(origins) - visible or (target not in visible and NONEMPTY_TRACE.search(output)):
                    violations.append((key, tool, "out-of-scope trace evidence"))
    return {"counts": dict(counts), "violations": violations}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("cases", type=Path)
    args = parser.parse_args()
    report = audit(args.work, args.cases)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 1 if report["violations"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
