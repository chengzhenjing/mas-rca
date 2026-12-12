#!/usr/bin/env python3
"""Derive a frozen memory snapshot with extractive evidence summaries."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from paper_experiments.core import structure_tool_output
from paper_experiments.memory_evidence import EVIDENCE_FORMAT, compact_memory_record


def evidence_size(records: list) -> dict:
    values = [node["value"] for record in records for node in record.get("observed_evidence", {}).values()]
    return {"observations": len(values), "characters": sum(len(str(value)) for value in values)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="A snapshot directory or its memory.json")
    parser.add_argument("destination", type=Path, help="New snapshot directory")
    args = parser.parse_args()
    source = args.source / "memory.json" if args.source.is_dir() else args.source
    destination = args.destination
    if destination.exists():
        parser.error("The destination snapshot must be a new directory")

    raw = source.read_bytes()
    records = json.loads(raw)
    if not isinstance(records, list):
        parser.error("The input memory must contain an array of records")
    compact = [compact_memory_record(record, structure_tool_output) for record in records]
    payload = (json.dumps(compact, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    manifest = {
        "evidence_format": EVIDENCE_FORMAT, "record_count": len(records),
        "source_sha256": hashlib.sha256(raw).hexdigest(), "memory_sha256": hashlib.sha256(payload).hexdigest(),
        "source_evidence": evidence_size(records), "summary_evidence": evidence_size(compact),
    }
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as temporary:
        staged = Path(temporary) / "snapshot"
        staged.mkdir()
        (staged / "memory.json").write_bytes(payload)
        (staged / "evidence_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        staged.rename(destination)
    print(json.dumps({"destination": str(destination), **manifest}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
