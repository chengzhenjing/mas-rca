from __future__ import annotations

import importlib.util
from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / ".parallel" / "collect_rca60_g001_additive_remote.py"
SPEC = importlib.util.spec_from_file_location("rca60_collector", SCRIPT)
assert SPEC and SPEC.loader
COLLECTOR = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(COLLECTOR)


class RCA60CollectorTest(unittest.TestCase):
    def test_process_belongs_to_its_own_project_root(self):
        own = ["python", "-m", "paper_experiments.run", "--output-root",
               str(ROOT / "results" / "run" / "full")]
        other = ["python", "-m", "paper_experiments.run", "--output-root",
                 str(ROOT.parent / "AIOpsLab_v2" / "results" / "run" / "full")]
        self.assertTrue(COLLECTOR.belongs_to_this_project(own))
        self.assertFalse(COLLECTOR.belongs_to_this_project(other))
        self.assertFalse(COLLECTOR.belongs_to_this_project(["python", "-m", "paper_experiments.run"]))


if __name__ == "__main__":
    unittest.main()
