"""Bound historical evidence to extractive summaries of observed facts."""

from __future__ import annotations

from collections import Counter
import json
import re


EVIDENCE_FORMAT = "extractive_summary_v1"
EVIDENCE_SUMMARY_CHARS = 480
_ANSI_ESCAPE = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")
_FAULT_SIGNAL = re.compile(
    r"\b(?:error|exception|fatal|failed|failure|unavailable|timeout|timed out|denied|refused|"
    r"not found|forbidden|oomkilled|crashloopbackoff|imagepullbackoff|unhealthy|unbound|"
    r"[45]\d\d)\b|错误|失败|超时|拒绝",
    re.IGNORECASE,
)
_STATE_SIGNAL = re.compile(
    r"replicas|endpoint|targetport|containerport|selector|reason|status|readiness|liveness|"
    r"phase|evict|persistentvolume|throttl|restart|memory|cpu|latency|connection",
    re.IGNORECASE,
)


def _clean(text: str) -> str:
    return " ".join(_ANSI_ESCAPE.sub("", text).split())


def _excerpt(text: str, limit: int = 146) -> str:
    if len(text) <= limit:
        return text
    match = _FAULT_SIGNAL.search(text) or _STATE_SIGNAL.search(text)
    start = max(0, (match.start() if match else 0) - 32)
    prefix = "…" if start else ""
    return prefix + text[start:start + limit - len(prefix) - 1] + "…"


def summarize_observation(value, source: dict, structure_tool_output) -> str:
    """Keep concrete state or error excerpts without inferring a root cause."""
    raw = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
    brief = _clean(raw)
    if len(brief) <= EVIDENCE_SUMMARY_CHARS:
        return brief

    structured = structure_tool_output(source.get("tool", ""), source.get("parameters") or {}, raw) or {}
    kind = structured.get("type")
    if kind == "json":
        items = [f"{field['path']}={json.dumps(field['value'], ensure_ascii=False)}"
                 for field in structured["fields"]]
    elif kind == "metrics":
        items = [f"{row['cmdb_id']}/{row['kpi_name']} first={row['first']} last={row['last']} "
                 f"min={row['min']} max={row['max']} (n={row['count']})" for row in structured["groups"]]
    elif kind == "traces":
        edges = sorted(structured["call_edges"], key=lambda row: (row["error_count"], row["max_duration"]), reverse=True)
        items = [f"{row['parent']} → {row['service_name']}/{row['operation_name']} response={row['response']} "
                 f"errors={row['error_count']}/{row['count']} max_duration={row['max_duration']}" for row in edges]
        items.extend(f"{row['service_name']}/{row['operation_name']} errors={row['error_count']}/{row['count']} "
                     f"max_duration={row['max_duration']}" for row in structured["roots"])
    else:
        items = raw.splitlines()

    counts = Counter(line for item in items if (line := _clean(item)))
    ranked = sorted(counts, key=lambda line: (bool(_FAULT_SIGNAL.search(line)), bool(_STATE_SIGNAL.search(line)),
                                              counts[line]), reverse=True)
    excerpts = [_excerpt(line) for line in ranked[:3]]
    if kind in {"logs", "metrics", "traces"}:
        count_key = {"logs": "line_count", "metrics": "row_count", "traces": "span_count"}[kind]
        excerpts.insert(0, f"{kind}: {structured[count_key]}")
    return " | ".join(excerpts) if excerpts else _excerpt(brief)


def compact_memory_record(record: dict, structure_tool_output) -> dict:
    if record.get("evidence_format") == EVIDENCE_FORMAT:
        return record
    summaries = {}
    seen = set()
    for evidence_id, node in record.get("observed_evidence", {}).items():
        source = node.get("source") or {}
        summary = summarize_observation(node["value"], source, structure_tool_output)
        identity = (summary, json.dumps(source, ensure_ascii=False, sort_keys=True))
        if not summary or identity in seen:
            continue
        seen.add(identity)
        summaries[evidence_id] = {"value": summary, **({"source": source} if source else {})}
    return {**record, "evidence_format": EVIDENCE_FORMAT, "observed_evidence": summaries}


def history_observations(record: dict, limit: int = 5) -> list[str]:
    """Choose the most relevant stored summaries for this query."""
    evidence = record.get("observed_evidence", {})
    relevant = (record.get("retrieval") or {}).get("observation_ids", [])
    order = dict.fromkeys([*relevant, *evidence])
    return [evidence[key]["value"] for key in order if key in evidence][:limit]
