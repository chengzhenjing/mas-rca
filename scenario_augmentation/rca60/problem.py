"""AIOpsLab application and analysis problem bindings for generated RCA60 rows."""

from __future__ import annotations

from typing import Any

import yaml

from aiopslab.orchestrator.tasks.analysis import AnalysisTask
from aiopslab.session import SessionItem

from .case_profile import active_profile, profile_episode
from .design import DEFAULT_OUTPUT, control_episodes
from .dual import DUAL_MODE
from .dual_runtime import RCA60DualRuntime
from .runtime import RCA60Runtime


class RCA60Application:
    def __init__(self, row: dict[str, Any]):
        self.row = row
        self.name = row["application"]
        self.namespace = row["namespace"]
        self.helm_configs = {}
        self.frontend_service = "frontend"
        self.frontend_port = 8080
        self.runtime = RCA60DualRuntime(row) if row.get("execution_mode") == DUAL_MODE else RCA60Runtime(row)
        self.baseline_verification = None

    def get_app_summary(self) -> str:
        topology = self.row["topology"]
        if self.runtime.negative_control_service or self.runtime.matched_branch:
            return (
                f"Service Name: {self.name}\nNamespace: {self.namespace}\n"
                f"Service inventory: {', '.join(sorted(topology['services']))}.\n"
                "Supported Operations:\n  - inspect scoped logs, call chains, configuration and runtime state"
            )
        return (
            f"Service Name: {self.name}\nNamespace: {self.namespace}\n"
            f"Description: Controlled RCA chain; main chain {' → '.join(topology['main_chain'])}; "
            f"independent branches={len(topology['independent_branches'])}; "
            f"background hops={len(topology['background_chain'])}.\n"
            "Supported Operations:\n  - inspect scoped logs, call chains, configuration and runtime state"
        )

    def delete(self) -> None:
        self.runtime.delete()

    def deploy(self) -> None:
        self.baseline_verification = self.runtime.deploy()

    def cleanup(self) -> None:
        self.delete()


class RCA60Analysis(AnalysisTask):
    def __init__(self, row: dict[str, Any]):
        dual = row.get("execution_mode") == DUAL_MODE
        if not dual:
            row = profile_episode(row, active_profile())
        self.row = row
        self.app = RCA60Application(row)
        super().__init__(self.app)
        self.namespace = row["namespace"]
        self.truth = row["ground_truth"]
        if dual:
            self.task_desc = "Diagnose the failed business operations using live evidence.\n\n{app_summary}"
            self.instructions = "Distinguish independent direct causes from failures propagated by other components."

    def start_workload(self) -> dict[str, str]:
        return {"status": "continuous", "generator": "load-generator"}

    def inject_fault(self) -> None:
        self.app.runtime.inject()

    def recover_fault(self) -> None:
        self.app.runtime.recover()

    def eval(self, soln: Any, trace: list[SessionItem], duration: float):
        if "root_causes" in self.truth:
            from paper_experiments.multi_root import evaluate_root_causes

            predictions = soln.get("root_causes", []) if isinstance(soln, dict) else []
            scored = evaluate_root_causes(predictions, self.truth["root_causes"])
            self.results.update(scored, success=scored["root_cause_exact_set"])
            return super().eval(soln, trace, duration)
        valid = isinstance(soln, dict)
        level = valid and str(soln.get("system_level", "")).strip().casefold() == self.truth["system_level"].casefold()
        fault = valid and str(soln.get("fault_type", "")).strip().casefold() == self.truth["fault_type"].casefold()
        self.results["system_level_correct"] = level
        self.results["fault_type_correct"] = fault
        self.results["success"] = bool(level and fault)
        return super().eval(soln, trace, duration)


def problem_registrations() -> dict[str, Any]:
    plan = yaml.safe_load((DEFAULT_OUTPUT / "plan.yaml").read_text(encoding="utf-8"))
    registrations = {}
    for base in plan["episodes"]:
        for row in [base, *control_episodes(base)]:
            # Default argument binds this row rather than the loop's final row.
            registrations[row["problem_id"]] = lambda row=row: RCA60Analysis(row)
    return registrations
