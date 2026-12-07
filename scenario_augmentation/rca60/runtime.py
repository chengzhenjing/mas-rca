"""Deploy, inject, actively verify, and recover one independent RCA60 episode.

This CLI changes cluster state only when an explicit action is supplied. It never
falls back to a Social Network fault or silently substitutes an unimplemented mechanism.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Protocol

import yaml

from .case_profile import MATCHED_BRANCH, active_profile, profile_episode
from .design import DEFAULT_OUTPUT, SUPPORTED_MECHANISMS, load_episode
from .manifests import manifest_for_episode

EPISODE_ANNOTATION = "rca60.aiopslab.io/episode"
FAULT_PORT = 18080
BASE_PORT = 8080


class Completed(Protocol):
    args: Any
    returncode: int
    stdout: str
    stderr: str


class Executor(Protocol):
    def run(self, args: list[str], *, check: bool = True) -> Completed: ...


class SubprocessExecutor:
    def run(self, args: list[str], *, check: bool = True) -> subprocess.CompletedProcess[str]:
        result = subprocess.run(args, text=True, capture_output=True, check=False)
        if check and result.returncode:
            raise RuntimeError(
                f"命令失败（{result.returncode}）：{' '.join(args)}\n{result.stderr.strip() or result.stdout.strip()}"
            )
        return result


def _env_patch(name: str, value: str) -> dict[str, Any]:
    return {"name": name, "value": value}


def fault_patch(row: dict[str, Any], *, target: str | None = None) -> tuple[str, dict[str, Any]]:
    """Return the single resource patch for one of the seven selected mechanisms."""
    mechanism = row["faults"][0]["mechanism"]
    if mechanism not in SUPPORTED_MECHANISMS:
        raise ValueError(f"RCA60 未实现故障机制，拒绝替换执行：{mechanism}")
    service_name = target or row["ground_truth"]["component"]["name"]
    metadata = {} if target else {"annotations": {EPISODE_ANNOTATION: row["episode_id"]}}
    if mechanism == "service_target_port":
        return "service", {"metadata": metadata, "spec": {"ports": [{"name": "http", "port": BASE_PORT, "targetPort": FAULT_PORT, "protocol": "TCP"}]}}
    if mechanism == "service_selector":
        return "service", {"metadata": metadata, "spec": {"selector": {"app": f"{service_name}-missing"}}}
    if mechanism == "scale_to_zero":
        return "deployment", {"metadata": metadata, "spec": {"replicas": 0}}
    env_name, env_value = {
        "readiness_probe_failure": ("RCA_FORCE_NOT_READY", "1"),
        "business_http_500": ("RCA_BUSINESS_ERROR", "500"),
        "api_contract_v1_v2": ("RCA_ACCEPT_VERSION", "v2"),
        "process_listen_port": ("PORT", str(FAULT_PORT)),
    }.get(mechanism, (None, None))
    if env_name is None:
        raise ValueError(f"没有故障补丁：{mechanism}")
    container: dict[str, Any] = {"name": "chain", "env": [_env_patch(env_name, env_value)]}
    if mechanism == "process_listen_port":
        # Move both probes with the process so the Pod remains Ready while Service/8080 fails.
        container.update({
            # Strategic-merge patches key container ports by containerPort.  Keep
            # a distinct name because the baseline 8080 port is already "http";
            # reusing that name for the appended 18080 port is invalid in K8s.
            "ports": [{"name": "http-fault", "containerPort": FAULT_PORT, "protocol": "TCP"}],
            "readinessProbe": {"httpGet": {"path": "/ready", "port": FAULT_PORT}},
            "livenessProbe": {"httpGet": {"path": "/healthz", "port": FAULT_PORT}},
        })
    return "deployment", {
        "metadata": metadata,
        "spec": {"template": {"spec": {"containers": [container]}}},
    }


class RCA60Runtime:
    def __init__(
        self,
        row: dict[str, Any],
        *,
        executor: Executor | None = None,
        manifest_path: Path | None = None,
        poll_seconds: float = 2,
        timeout_seconds: float = 120,
    ):
        if len(row.get("faults", [])) != 1 or row["faults"][0]["mechanism"] not in SUPPORTED_MECHANISMS:
            raise ValueError("RCA60 runtime 只接受一个已实现的故障")
        if row["namespace"] != f"rca60-{row['group_id']}":
            raise ValueError("RCA60 每组必须使用独立命名空间")
        self.row = row
        self.episode_id = row["episode_id"]
        self.namespace = row["namespace"]
        self.mechanism = row["faults"][0]["mechanism"]
        self.kind = row["ground_truth"]["component"]["kind"].lower()
        self.target = row["ground_truth"]["component"]["name"]
        self.executor = executor or SubprocessExecutor()
        self.manifest_path = manifest_path or DEFAULT_OUTPUT / "manifests" / f"{row['group_id']}.yaml"
        self.poll_seconds = poll_seconds
        self.timeout_seconds = timeout_seconds
        self.negative_control_service = None
        self.matched_branch = row.get("case_profile") == MATCHED_BRANCH
        self.healthy_background = self.matched_branch and os.environ.get("RCA60_HEALTHY_BACKGROUND") == "1"
        if self.matched_branch:
            self.negative_control_service = row["topology"]["background_chain"][0]
        if os.environ.get("RCA60_BACKGROUND_NEGATIVE_CONTROL") == "1":
            background = row["topology"]["background_chain"]
            if not background or background[0] in row["topology"]["main_chain"]:
                raise ValueError("The background negative control requires a separate background branch")
            self.negative_control_service = background[0]
        self._injected = False

    def _run(self, *args: str, check: bool = True) -> Completed:
        return self.executor.run(["kubectl", "--request-timeout=30s", *args], check=check)

    def _resource(self, kind: str | None = None, *, missing_ok: bool = False) -> dict[str, Any] | None:
        kind = kind or self.kind
        result = self._run("get", kind, self.target, "-n", self.namespace, "-o", "json", check=False)
        if result.returncode:
            message = f"{result.stderr}\n{result.stdout}"
            if missing_ok and ("notfound" in message.lower().replace(" ", "") or "not found" in message.lower()):
                return None
            raise RuntimeError(f"读取 {kind}/{self.target} 失败：{message.strip()}")
        return json.loads(result.stdout)

    def _pods(self) -> list[dict[str, Any]]:
        result = self._run("get", "pods", "-l", f"app={self.target}", "-n", self.namespace, "-o", "json")
        return json.loads(result.stdout).get("items", [])

    def _endpoints(self) -> dict[str, Any]:
        result = self._run("get", "endpoints", self.target, "-n", self.namespace, "-o", "json")
        return json.loads(result.stdout)

    def active_episode(self, *, missing_ok: bool = False) -> str | None:
        active = set()
        for kind in ("service", "deployment"):
            resource = self._resource(kind, missing_ok=missing_ok)
            if resource is not None:
                active.add((resource.get("metadata", {}).get("annotations") or {}).get(EPISODE_ANNOTATION))
        active.discard(None)
        if len(active) > 1:
            raise RuntimeError(f"{self.namespace} 存在冲突的活动 episode 标记：{sorted(active)}")
        return next(iter(active), None)

    def _assert_inactive(self, *, missing_ok: bool = False) -> None:
        active = self.active_episode(missing_ok=missing_ok)
        if active:
            raise RuntimeError(f"{self.namespace} 已有活动 episode {active}，拒绝覆盖")

    @staticmethod
    def _ready(pod: dict[str, Any]) -> bool:
        statuses = pod.get("status", {}).get("containerStatuses", []) or []
        return pod.get("status", {}).get("phase") == "Running" and bool(statuses) and all(item.get("ready") for item in statuses)

    @staticmethod
    def _endpoint_state(endpoints: dict[str, Any]) -> tuple[list, list, list[int]]:
        subsets = endpoints.get("subsets", []) or []
        ready = [address for subset in subsets for address in subset.get("addresses", []) or []]
        not_ready = [address for subset in subsets for address in subset.get("notReadyAddresses", []) or []]
        ports = [port.get("port") for subset in subsets for port in subset.get("ports", []) or []]
        return ready, not_ready, ports

    @staticmethod
    def _container(resource: dict[str, Any]) -> dict[str, Any]:
        containers = resource.get("spec", {}).get("template", {}).get("spec", {}).get("containers", []) or []
        return next((item for item in containers if item.get("name") == "chain"), {})

    @staticmethod
    def _env(container: dict[str, Any], name: str) -> str | None:
        return next((item.get("value") for item in container.get("env", []) or [] if item.get("name") == name), None)

    def probe(self) -> dict[str, Any]:
        result = self._run(
            "exec", "deployment/load-generator", "-n", self.namespace, "--",
            "python", "/app/server.py", "--probe", f"http://frontend:{BASE_PORT}/work",
            check=False,
        )
        lines = [line for line in result.stdout.splitlines() if line.strip()]
        payload = None
        for line in reversed(lines):
            try:
                candidate = json.loads(line)
            except json.JSONDecodeError:
                continue
            if candidate.get("probe") == "frontend_business":
                payload = candidate
                break
        if payload is None:
            raise RuntimeError(f"入口探针没有返回结构化结果：{result.stdout[-1000:]} {result.stderr[-1000:]}")
        return payload

    def structural_checks(self) -> dict[str, bool]:
        resource = self._resource()
        pods = self._pods()
        ready_addresses, not_ready_addresses, endpoint_ports = self._endpoint_state(self._endpoints())
        ready_pods = [pod for pod in pods if self._ready(pod)]
        active_ok = self.active_episode() == self.episode_id
        mechanism = self.mechanism
        if self.kind == "service":
            service = resource
            deployment = self._resource("deployment")
        else:
            deployment = resource
            service = self._resource("service")
        container = self._container(deployment)
        env = lambda name: self._env(container, name)
        ports = [item.get("containerPort") for item in container.get("ports", []) or []]
        target_port = (service.get("spec", {}).get("ports", []) or [{}])[0].get("targetPort")
        checks = {"episode_annotation": active_ok}
        if mechanism == "service_target_port":
            checks.update(target_port_fault=target_port == FAULT_PORT, pod_ready=bool(ready_pods), process_port_unchanged=env("PORT") == str(BASE_PORT), endpoint_port_fault=FAULT_PORT in endpoint_ports)
        elif mechanism == "service_selector":
            checks.update(selector_fault=service.get("spec", {}).get("selector", {}).get("app") == f"{self.target}-missing", pod_ready=bool(ready_pods), no_ready_endpoint=not ready_addresses)
        elif mechanism == "scale_to_zero":
            checks.update(replicas_zero=deployment.get("spec", {}).get("replicas") == 0, no_pod=not pods, no_ready_endpoint=not ready_addresses)
        elif mechanism == "readiness_probe_failure":
            checks.update(readiness_forced=env("RCA_FORCE_NOT_READY") == "1", pod_present=bool(pods), no_ready_pod=not ready_pods, no_ready_endpoint=not ready_addresses, unready_endpoint=bool(not_ready_addresses))
        elif mechanism == "business_http_500":
            checks.update(http_500_enabled=env("RCA_BUSINESS_ERROR") == "500", pod_ready=bool(ready_pods), ready_endpoint=bool(ready_addresses), target_port_normal=target_port == BASE_PORT)
        elif mechanism == "process_listen_port":
            checks.update(process_port_fault=env("PORT") == str(FAULT_PORT), container_port_fault=FAULT_PORT in ports, readiness_port_fault=container.get("readinessProbe", {}).get("httpGet", {}).get("port") == FAULT_PORT, liveness_port_fault=container.get("livenessProbe", {}).get("httpGet", {}).get("port") == FAULT_PORT, pod_ready=bool(ready_pods), service_port_normal=target_port == BASE_PORT, endpoint_port_normal=BASE_PORT in endpoint_ports)
        elif mechanism == "api_contract_v1_v2":
            checks.update(v2_only=env("RCA_ACCEPT_VERSION") == "v2", pod_ready=bool(ready_pods), ready_endpoint=bool(ready_addresses), target_port_normal=target_port == BASE_PORT)
        return checks

    def verify(self, phase: str) -> dict[str, Any]:
        if phase not in {"baseline", "injected", "recovered"}:
            raise ValueError("验证阶段必须是 baseline、injected 或 recovered")
        if phase == "injected":
            checks = self.structural_checks()
        else:
            active = self.active_episode()
            checks = {"no_active_episode": active is None}
        probe = self.probe()
        matched_status = {"business_http_500": 500, "api_contract_v1_v2": 422}.get(self.mechanism, 503)
        expected_statuses = ({matched_status} if self.matched_branch else {500, 503, 422}) if phase == "injected" else {200}
        checks["entry_probe_expected_status"] = probe.get("status") in expected_statuses
        entry = {"trace_id": probe.get("trace_id"), "status": probe.get("status")}
        if self.negative_control_service:
            peer = f"http://{self.negative_control_service}:{BASE_PORT}/work"
            background = [item.get("status") for item in (probe.get("body") or {}).get("side", [])
                          if item.get("kind") == "background" and item.get("peer") == peer]
            expected_background = 200 if self.healthy_background else matched_status if self.matched_branch else 500
            checks["negative_control_is_observable"] = background == [expected_background]
            entry["negative_control"] = {"service": self.negative_control_service, "statuses": background}
        return {
            "episode_id": self.episode_id,
            "phase": phase,
            "passed": all(checks.values()),
            "checks": checks,
            "entry_probe": entry,
        }

    def wait_verified(self, phase: str) -> dict[str, Any]:
        deadline = time.monotonic() + self.timeout_seconds
        latest = None
        while True:
            latest = self.verify(phase)
            if latest["passed"]:
                return latest
            if time.monotonic() >= deadline:
                raise RuntimeError(f"RCA60 {phase} 验证超时：{json.dumps(latest, ensure_ascii=False)}")
            time.sleep(self.poll_seconds)

    def _apply_manifest(self) -> None:
        if self.matched_branch:
            with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", suffix=".yaml") as handle:
                yaml.safe_dump_all(manifest_for_episode(self.row), handle, sort_keys=False)
                handle.flush()
                self._run("apply", "-f", handle.name)
            return
        if self.negative_control_service is None:
            self._run("apply", "-f", str(self.manifest_path))
            return
        manifests = list(yaml.safe_load_all(self.manifest_path.read_text(encoding="utf-8")))
        controls = [item for item in manifests if item and item.get("kind") == "Deployment"
                    and item.get("metadata", {}).get("name") == self.negative_control_service]
        if len(controls) != 1:
            raise ValueError("The background negative control must identify one deployment")
        variables = self._container(controls[0]).get("env", [])
        error = [item for item in variables if item.get("name") == "RCA_BUSINESS_ERROR"]
        if len(error) != 1:
            raise ValueError("The background negative control must expose one business error setting")
        error[0]["value"] = "500"
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", suffix=".yaml") as handle:
            yaml.safe_dump_all(manifests, handle, sort_keys=False)
            handle.flush()
            self._run("apply", "-f", handle.name)

    def _wait_for_baseline_resources(self) -> None:
        self._run("wait", "--for=condition=Available", "deployments", "--all", "-n", self.namespace, "--timeout=180s")
        if self.matched_branch and not self.healthy_background:
            target = self.row["topology"]["background_chain"][-1]
            kind, patch = fault_patch(self.row, target=target)
            self._patch_fault(kind, target, patch)

    def _patch_fault(self, kind: str, target: str, patch: dict) -> None:
        self._run("patch", kind, target, "-n", self.namespace, "--type", "strategic", "--patch", json.dumps(patch, ensure_ascii=False))

    def deploy(self) -> dict[str, Any]:
        self._assert_inactive(missing_ok=True)
        self._apply_manifest()
        self._wait_for_baseline_resources()
        return self.wait_verified("baseline")

    def inject(self) -> dict[str, Any]:
        self._assert_inactive()
        baseline = self.wait_verified("baseline")
        kind, patch = fault_patch(self.row)
        self._patch_fault(kind, self.target, patch)
        self._injected = True
        try:
            verification = self.wait_verified("injected")
        except Exception:
            self.recover()
            raise
        return {"episode_id": self.episode_id, "mechanism": self.mechanism, "baseline": baseline, "injected": verification}

    def recover(self) -> dict[str, Any]:
        active = self.active_episode()
        if active is not None and active != self.episode_id:
            raise RuntimeError(f"拒绝恢复其他 episode：{active}")
        if active is None and not self._injected:
            return {"episode_id": self.episode_id, "status": "already_recovered", "passed": True}
        self._apply_manifest()
        for kind in ("service", "deployment"):
            self._run("annotate", kind, self.target, "-n", self.namespace, f"{EPISODE_ANNOTATION}-", "--overwrite")
        self._wait_for_baseline_resources()
        verification = self.wait_verified("recovered")
        self._injected = False
        return {"episode_id": self.episode_id, "status": "recovered", "verification": verification, "passed": verification["passed"]}

    def delete(self) -> dict[str, Any]:
        self._run("delete", "namespace", self.namespace, "--ignore-not-found", "--wait=true", "--timeout=300s")
        return {"episode_id": self.episode_id, "namespace": self.namespace, "deleted": True}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=DEFAULT_OUTPUT / "plan.yaml")
    parser.add_argument("--episode-id", required=True)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--deploy", action="store_true")
    action.add_argument("--inject", action="store_true")
    action.add_argument("--verify", choices=["baseline", "injected", "recovered"])
    action.add_argument("--recover", action="store_true")
    action.add_argument("--delete", action="store_true")
    args = parser.parse_args()
    try:
        row = profile_episode(load_episode(args.plan, args.episode_id), active_profile())
        runtime = RCA60Runtime(row)
        if args.deploy:
            result = runtime.deploy()
        elif args.inject:
            result = runtime.inject()
        elif args.verify:
            result = runtime.verify(args.verify)
        elif args.recover:
            result = runtime.recover()
        else:
            result = runtime.delete()
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0 if result.get("passed", True) else 1
    except (OSError, ValueError, RuntimeError, json.JSONDecodeError) as exc:
        parser.exit(1, f"RCA60 执行失败：{exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
