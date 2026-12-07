"""Experiment-runner lifecycle for one independent RCA60 episode."""

from __future__ import annotations

import atexit
import copy
from datetime import datetime, timezone
from typing import Any

from .case_profile import active_profile, profile_episode
from .design import PROTOCOL
from .dual import DUAL_MODE
from .dual_runtime import RCA60DualRuntime
from .runtime import RCA60Runtime


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class RCA60Episode:
    def __init__(self, row: dict[str, Any]):
        dual = row.get("execution_mode") == DUAL_MODE
        if not dual:
            row = profile_episode(row, active_profile())
        self.root_cause_count = 2 if dual else 1
        if ((row.get("incident_ticket") or {}).get("protocol") != PROTOCOL
                or len(row.get("faults", [])) != self.root_cause_count):
            raise ValueError("RCA60 episode does not match its declared protocol and root count")
        self.row = row
        self.problem_id = row["problem_id"]
        self.base_id = self.problem_id
        self.pair_id = row["group_id"]
        self.masked_actions = []
        self.ground_truth = copy.deepcopy(row["ground_truth"])
        self.ground_truth["application"] = row["application"]
        self.report = {
            "episode_id": row["episode_id"],
            "group_id": row["group_id"],
            "mode": row.get("execution_mode", "rca60_first_row_per_group"),
            "repeat": row["repeat"],
            "seed": row["seed"],
            "split": row["split"],
            "ground_truth": copy.deepcopy(self.ground_truth),
            "competing_hypotheses": copy.deepcopy(row["competing_hypotheses"]),
            "provenance": copy.deepcopy(row["provenance"]),
            "dynamic_design": copy.deepcopy(row["dynamic_design"]),
            "case_profile": row.get("case_profile"),
            "events": {},
        }
        self.runtime: RCA60Runtime | RCA60DualRuntime | None = None
        self._started = False
        self._finished = False
        self.exit_callback = self.abort

    def start(self, primary: Any) -> None:
        self.runtime = primary.app.runtime
        if self.runtime.episode_id != self.row["episode_id"]:
            raise ValueError("RCA60 problem 与 episode 不一致")
        if self.runtime.row["ground_truth"] != self.row["ground_truth"]:
            raise ValueError("RCA60 runtime ground truth does not match the episode profile")
        atexit.register(self.exit_callback)
        self.report["baseline_verification"] = copy.deepcopy(primary.app.baseline_verification)
        self.report["events"]["injection_started"] = utc_now()
        try:
            result = self.runtime.inject()
            self._started = True
            self.report["injection"] = result
            self.report["events"]["injection_returned"] = utc_now()
            self.report["workload"] = {
                "implementation": row_workload(self.row),
                "status": "continuous_before_during_and_after_fault",
            }
        except Exception:
            self.abort()
            raise

    def finish(self, *, abort: bool = False) -> None:
        if self._finished or not self._started or self.runtime is None:
            return
        self.report["events"]["recovery_started"] = utc_now()
        result = self.runtime.recover()
        self.report["recovery"] = result
        self.report["events"]["recovery_returned"] = utc_now()
        self._finished = True
        try:
            atexit.unregister(self.exit_callback)
        except Exception:
            pass

    def abort(self) -> None:
        self.finish(abort=True)


def row_workload(row: dict[str, Any]) -> str:
    return row["workload"]["implementation"]
