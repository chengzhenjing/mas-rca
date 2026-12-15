"""Deploy and independently verify both RCA60 faults in the same diagnosis window."""

from __future__ import annotations

import json
import time

from .dual import fault_http
from .runtime import BASE_PORT, EPISODE_ANNOTATION, RCA60Runtime, fault_patch


class RCA60DualRuntime:
    def __init__(self, row: dict, *, executor=None, timeout_seconds: float = 120, poll_seconds: float = 2):
        self.row = row
        self.episode_id = row["episode_id"]
        background = row.get("background_fault")
        self._background = {2} if background else set()
        faults = [*row["faults"], background] if background else row["faults"]
        self.members = [
            RCA60Runtime({**row, "faults": [fault], "ground_truth": fault}, executor=executor)
            for fault in faults
        ]
        self.primary = self.members[0]
        self.primary.healthy_background = True
        self.matched_branch = True
        self.negative_control_service = self.primary.negative_control_service
        self.timeout_seconds = timeout_seconds
        self.poll_seconds = poll_seconds
        self._active: set[int] = set()
        self._baseline_specs: list[dict] = []

    def verify(self, phase: str, active: set[int]) -> dict:
        checks = [
            member.structural_checks() if index in active
            else {"no_active_episode": member.active_episode() is None}
            for index, member in enumerate(self.members)
        ]
        probe = self.primary.probe()
        children = (probe.get("body") or {}).get("side", [])
        paths = self.row["operation_paths"]

        def side_status(branch, kind):
            peer = f"http://{paths[branch][1]}:{BASE_PORT}/work"
            values = [item.get("status") for item in children if item.get("kind") == kind and item.get("peer") == peer]
            return values[0] if len(values) == 1 else None

        statuses = {
            "primary": probe.get("status"),
            "secondary": side_status("secondary", "independent"),
            "background": side_status("background", "background"),
        }
        expected = {
            **{path: fault_http(self.members[index].mechanism) if index in active else 200
               for index, path in enumerate(("primary", "secondary"))},
            "background": fault_http(self.members[2].mechanism) if 2 in active else 200,
        }
        return {
            "phase": phase, "passed": statuses == expected and all(all(item.values()) for item in checks),
            "fault_checks": checks, "operation_statuses": statuses, "expected_statuses": expected,
            "trace_id": probe.get("trace_id"),
        }

    def _wait(self, phase: str, active: set[int]) -> dict:
        deadline = time.monotonic() + self.timeout_seconds
        while True:
            try:
                latest = self.verify(phase, active)
            except RuntimeError as exc:
                latest = {"phase": phase, "passed": False, "error": str(exc)}
            if latest["passed"]:
                return latest
            if time.monotonic() >= deadline:
                raise RuntimeError(f"RCA60 dual {phase} verification timed out: {latest}")
            time.sleep(self.poll_seconds)

    def deploy(self) -> dict:
        for member in self.members:
            member._assert_inactive(missing_ok=True)
        self.primary._apply_manifest()
        self.primary._wait_for_baseline_resources()
        return self._wait("baseline", set())

    def _inject(self, index: int) -> None:
        member = self.members[index]
        kind, patch = fault_patch(member.row)
        member._patch_fault(kind, member.target, patch)
        self._active.add(index)

    def _restore(self, index: int) -> None:
        member = self.members[index]
        patch = [
            {"op": "replace", "path": "/spec", "value": self._baseline_specs[index]},
            {"op": "remove", "path": "/metadata/annotations/" + EPISODE_ANNOTATION.replace("/", "~1")},
        ]
        member._run("patch", member.kind, member.target, "-n", member.namespace, "--type", "json",
                    "--patch", json.dumps(patch, ensure_ascii=False))
        self._active.remove(index)

    def inject(self) -> dict:
        for member in self.members:
            member._assert_inactive()
        baseline = self._wait("baseline", set())
        self._baseline_specs = [member._resource()["spec"] for member in self.members]
        background_check = {}
        try:
            if self._background:
                self._inject(2)
                background_check["background_only"] = self._wait("background_only", self._background)
            self._inject(0)
            first_only = self._wait("primary_only", {0} | self._background)
            self._inject(1)
            both = self._wait("both", {0, 1} | self._background)
        except Exception:
            for index in sorted(self._active, reverse=True):
                self._restore(index)
            raise
        return {"episode_id": self.episode_id, "baseline": baseline, **background_check,
                "primary_only": first_only, "injected": both}

    def recover(self) -> dict:
        secondary_only = None
        try:
            if self._active == {0, 1} | self._background:
                self._restore(0)
                secondary_only = self._wait("secondary_only", {1} | self._background)
        finally:
            for index in sorted(self._active, reverse=True):
                self._restore(index)
        recovered = self._wait("recovered", set())
        return {"episode_id": self.episode_id, "passed": recovered["passed"], "verification": recovered,
                "secondary_only": secondary_only}

    def delete(self) -> dict:
        return self.primary.delete()
