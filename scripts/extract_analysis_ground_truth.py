"""Derive the expected (system_level, fault_type) of every AIOpsLab analysis problem.

Each problem's native eval() is called with all 24 label pairs; the pair it marks
success=True is its ground truth. Nothing is parsed from source code, so the table
always agrees with AIOpsLab's own scoring.

Usage:
    python scripts/extract_analysis_ground_truth.py
Writes aiopslab/multi_agent/analysis_ground_truth.json.
"""

import contextlib
import io
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from aiopslab.multi_agent.diagnosis import FAULT_TYPES, SYSTEM_LEVELS
from aiopslab.orchestrator.problems.registry import ProblemRegistry

OUTPUT = Path(__file__).resolve().parent.parent / 'aiopslab/multi_agent/analysis_ground_truth.json'


def expected_labels(problem) -> list[dict]:
    matches = []
    for level in SYSTEM_LEVELS:
        for fault in FAULT_TYPES:
            problem.results = {}
            with contextlib.redirect_stdout(io.StringIO()):
                results = problem.eval({'system_level': level, 'fault_type': fault}, [], 0.0)
            if results.get('success'):
                matches.append({'system_level': level, 'fault_type': fault})
    return matches


def main():
    registry = ProblemRegistry()
    table = {}
    for pid in sorted(registry.get_problem_ids(task_type='analysis')):
        try:
            problem = registry.get_problem_instance(pid)
            matches = expected_labels(problem)
            if len(matches) != 1:
                raise ValueError(f'native eval accepts {len(matches)} label pairs: {matches}')
            app = problem.app
            table[pid] = {**matches[0],
                          'namespace': problem.namespace,
                          'application': getattr(app, 'name', None),
                          'faulty_service': getattr(problem, 'faulty_service', None)}
            print(f"{pid}: {matches[0]['system_level']} + {matches[0]['fault_type']} "
                  f"({table[pid]['faulty_service']} @ {problem.namespace})")
        except Exception as exc:
            table[pid] = {'error': f'{type(exc).__name__}: {exc}'}
            print(f'{pid}: FAILED {exc}')
    OUTPUT.write_text(json.dumps(table, ensure_ascii=False, indent=2))
    print(f'\nWrote {len(table)} problems to {OUTPUT}')


if __name__ == '__main__':
    main()
