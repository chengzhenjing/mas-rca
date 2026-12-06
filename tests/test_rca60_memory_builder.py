from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "build_rca60_pilot_memory.py"
SPEC = importlib.util.spec_from_file_location("rca60_memory_builder", SCRIPT)
assert SPEC and SPEC.loader
BUILDER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(BUILDER)


class RCA60MemoryBuilderTest(unittest.TestCase):
    def test_only_three_pilot_cases_are_eligible(self):
        self.assertEqual(BUILDER.PILOT_CASES, ("rca-463931", "rca-471820", "rca-898939"))
        self.assertEqual(len(BUILDER.EVALUATION_CASES), 24)
        self.assertFalse(set(BUILDER.PILOT_CASES) & BUILDER.EVALUATION_CASES)

    def test_commands_force_three_temperature_controlled_training_rounds(self):
        args = SimpleNamespace(python=ROOT / "venv/bin/python", model="qwen3.7-plus", max_steps=6,
                               output_root=ROOT / "results/test-memory")
        command = BUILDER.command_for("rca-463931", args)
        self.assertIn("--force-rounds", command)
        self.assertEqual(command[command.index("--max-rounds") + 1], "3")
        self.assertEqual(command[command.index("--model") + 1], "qwen3.7-plus")
        with self.assertRaises(ValueError):
            BUILDER.command_for("rca-356514", args)

    def test_collect_and_freeze_validate_provenance(self):
        case = "rca-463931"
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            output = base / "outputs"
            folder = output / case / "run" / f"rca60-{case}-analysis" / "repeat1"
            folder.mkdir(parents=True)
            result = {
                "error": None, "model": "qwen3.7-plus", "episode_id": case,
                "temperature": 0, "rounds": 3, "config": {"force_rounds": True},
                "memory_record": "source-record",
            }
            trace = {
                "model": "qwen3.7-plus", "round_count": 3, "rounds": [{}, {}, {}],
                "force_rounds": True, "llm_calls": [{"temperature": 0}],
            }
            answers = {
                "model": "qwen3.7-plus", "episode_id": case, "complete": True,
                "force_rounds": True, "rounds": [{"round": 1}, {"round": 2}, {"round": 3}],
            }
            (folder / "result.json").write_text(json.dumps(result), encoding="utf-8")
            (folder / "trace.json").write_text(json.dumps(trace), encoding="utf-8")
            (folder / "round_answers.json").write_text(json.dumps(answers), encoding="utf-8")
            memory = folder.parents[1] / "_memory" / folder.parent.name / "repeat1" / "memory.json"
            memory.parent.mkdir(parents=True)
            memory.write_text(json.dumps([{
                "id": "source-record", "round_id": "source-record", "schema_version": 2,
                "context": {}, "services": {}, "recorded_at": "2026-01-01T00:00:00+00:00",
                "ground_truth": {"component": {"name": "payment"}},
            }]), encoding="utf-8")
            args = SimpleNamespace(model="qwen3.7-plus", output_root=output, snapshot=base / "snapshot")
            entry = BUILDER.collect(case, args)
            status = {"episodes": {case: entry}}
            BUILDER.freeze_snapshot(args, status)
            records = BUILDER.load(args.snapshot / "memory.json")
            manifest = BUILDER.load(args.snapshot / "manifest.json")
            self.assertEqual(len(records), 1)
            self.assertEqual(records[0]["episode_id"], case)
            self.assertFalse(manifest["complete"])
            self.assertEqual(manifest["source_episodes"], list(BUILDER.PILOT_CASES))
            self.assertEqual(manifest["record_count"], 1)
            self.assertIn("rca-356514", manifest["excluded_evaluation_episodes"])


if __name__ == "__main__":
    unittest.main()
