"""Frozen mechanism-oriented development and validation splits for RCA60 controls.

The split is selected before running these groups. Each group contributes all three
competing faults with one shared topology; g001 is reserved for pilot analysis and
training-memory construction, not for reporting development or validation gains.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable

import yaml

from .design import DEFAULT_OUTPUT, control_episodes, validate_dataset

PILOT_GROUPS = ("g001",)
DEVELOPMENT_GROUPS = ("g002", "g012", "g016", "g019")
VALIDATION_GROUPS = ("g006", "g027", "g041", "g055")


def expand_groups(plan_path: Path, groups: Iterable[str]) -> list[dict[str, Any]]:
    """Expand every registered competitor while preserving source-row order."""
    plan = yaml.safe_load(plan_path.read_text(encoding="utf-8"))
    validate_dataset(plan)
    by_group = {row["group_id"]: row for row in plan["episodes"]}
    selected = list(groups)
    if len(selected) != len(set(selected)):
        raise ValueError("Evaluation groups must be unique")
    unknown = [group for group in selected if group not in by_group]
    if unknown:
        raise ValueError(f"Unknown RCA60 groups: {unknown}")
    return [
        episode
        for group in selected
        for episode in [by_group[group], *control_episodes(by_group[group])]
    ]


def frozen_evaluation_cases(plan_path: Path = DEFAULT_OUTPUT / "plan.yaml") -> dict[str, list[dict[str, Any]]]:
    """Return the predeclared 12-case development and 12-case validation sets."""
    return {
        "development": expand_groups(plan_path, DEVELOPMENT_GROUPS),
        "validation": expand_groups(plan_path, VALIDATION_GROUPS),
    }
