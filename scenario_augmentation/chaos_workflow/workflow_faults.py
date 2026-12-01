"""Chaos Mesh Workflow 双故障 episode：与 ParallelFaultEpisode 同一接口。

faults 不是原生 Problem 注入器，而是一个 Workflow YAML 里的两个并行 Chaos 模板；
注入 = kubectl apply，恢复 = kubectl delete workflow，验证 = 各模板派生资源的
AllInjected 条件 + 恢复后应用 pod 全部就绪。
"""

from __future__ import annotations

import atexit
import copy
import json
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from scenario_augmentation.workload_adapter import run_workload

ROOT = Path(__file__).resolve().parents[2]
CHAOS_KINDS = ("networkchaos", "podchaos", "stresschaos", "dnschaos", "timechaos")


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _kubectl(args: list[str], check: bool = True) -> subprocess.CompletedProcess:
    return subprocess.run(["kubectl", *args], capture_output=True, text=True, check=check)


class WorkflowFaultEpisode:
    def __init__(self, row: dict[str, Any]):
        self.row = row
        self.problem_id = row["primary_problem_id"]
        self.base_id = self.problem_id
        self.pair_id = row["episode_id"]
        self.root_cause_count = len(row["faults"])
        if self.root_cause_count not in {1, 2}:
            raise ValueError("Chaos Workflow episode 只支持一个或两个根因")
        if self.root_cause_count == 1:
            self.ground_truth = copy.deepcopy(row["faults"][0])
            truth_faults = [self.ground_truth]
        else:
            self.ground_truth = {"root_causes": copy.deepcopy(row["faults"])}
            truth_faults = self.ground_truth["root_causes"]
        for fault in truth_faults:
            fault["component"].setdefault("namespace", fault["namespace"])
        self.workflow_yaml = ROOT / row["workflow_yaml"]
        self.workflow_name = row["workflow_name"]
        self.namespace = row["faults"][0]["namespace"]
        self.templates = row["templates"]  # [{"name": ..., "kind": networkchaos|podchaos|stresschaos}]
        self.report: dict[str, Any] = {
            "episode_id": row["episode_id"], "mode": "chaos_workflow_parallel",
            "repeat": row["repeat"], "seed": row["seed"],
            "root_causes": copy.deepcopy(row["faults"]),
            "ground_truth": copy.deepcopy(self.ground_truth),
            "single_fault_controls": copy.deepcopy(row.get("single_fault_controls", [])),
            "events": {},
        }
        for key in (
            "category", "category_rationale", "interaction_relation",
            "observability_checks", "observability_admission",
        ):
            if key in row:
                self.report[key] = copy.deepcopy(row[key])
        self._finished = False
        self.exit_callback = self.abort

    def _chaos_resources(self) -> list[dict]:
        items = []
        for kind in CHAOS_KINDS:
            result = _kubectl(["get", kind, "-n", self.namespace, "-o", "json"], check=False)
            if result.returncode == 0 and result.stdout.strip():
                items.extend(json.loads(result.stdout).get("items", []))
        return items

    def _resource_for(self, template: dict) -> dict | None:
        for item in self._chaos_resources():
            name = item["metadata"]["name"]
            if name.startswith(template["name"] + "-") and item["kind"].lower() == template["kind"]:
                return item
        return None

    @staticmethod
    def _all_injected(item: dict) -> bool:
        # AllRecovered 也算已触发：pod-kill 等一次性故障注入后立即恢复，
        # 只能恢复已经注入过的东西。
        conditions = item.get("status", {}).get("conditions", [])
        return any(
            c.get("type") in {"AllInjected", "AllRecovered"} and c.get("status") == "True"
            for c in conditions
        )

    def _wait_injection(self, timeout: int = 240) -> list[dict]:
        deadline = time.time() + timeout
        while time.time() < deadline:
            records = []
            for template in self.templates:
                item = self._resource_for(template)
                records.append({
                    "template": template["name"],
                    "resource": item["metadata"]["name"] if item else None,
                    "injected": bool(item and self._all_injected(item)),
                })
            if all(record["injected"] for record in records):
                return records
            time.sleep(5)
        raise RuntimeError(f"Chaos Workflow 故障未全部注入：{records}")

    def _wait_recovery(self, timeout: int = 240) -> dict:
        deadline = time.time() + timeout
        while time.time() < deadline:
            if not self._chaos_resources():
                pods = _kubectl(["get", "pods", "-n", self.namespace, "--no-headers"], check=False).stdout
                not_ready = [
                    line.split()[0] for line in pods.splitlines()
                    if line.split()[1] != "1/1" and line.split()[2] not in {"Completed", "Succeeded"}
                ]
                if not not_ready:
                    return {"passed": True}
            time.sleep(5)
        return {"passed": False, "not_ready": not_ready}

    def start(self, primary: Any) -> None:
        primary.problem_id = self.problem_id
        atexit.register(self.exit_callback)
        try:
            self.report["events"]["injection_started"] = utc_now()
            _kubectl(["apply", "-f", str(self.workflow_yaml)])
            self.report["fault_verification"] = self._wait_injection()
            self.report["events"]["injection_verified"] = utc_now()
            self.report["events"]["workload_started"] = utc_now()
            self.report["workload"] = run_workload(primary, self.row["workload"])
            self.report["events"]["workload_returned"] = utc_now()
        except Exception:
            self.finish(abort=True)
            raise

    def finish(self, *, abort: bool = False) -> None:
        if self._finished:
            return
        self._finished = True
        self.report["events"]["recovery_started"] = utc_now()
        _kubectl(["delete", "workflow", self.workflow_name, "-n", self.namespace, "--ignore-not-found"])
        self.report["recovery_verification"] = self._wait_recovery()
        try:
            atexit.unregister(self.exit_callback)
        except Exception:
            pass
        if not self.report["recovery_verification"].get("passed"):
            raise RuntimeError(f"Chaos Workflow 故障未全部恢复：{self.report['recovery_verification']}")

    def abort(self) -> None:
        self.finish(abort=True)
