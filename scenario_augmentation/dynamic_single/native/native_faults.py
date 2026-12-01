"""原生注入器的单故障组件/机制转移 episode。

只复用 AIOpsLab 已存在且可恢复的 VirtualizationFaultInjector 机制；
宿主 Problem 仅负责部署应用、提供任务描述和负载，真值由 episode 覆盖。
"""

from __future__ import annotations

import atexit
import copy
import json
import shlex
import time
from datetime import datetime, timezone
from types import SimpleNamespace
from typing import Any

import yaml

from aiopslab.generators.fault.inject_virtual import VirtualizationFaultInjector
from scenario_augmentation.parallel_faults import _last_boolean, _mongo_probe, wait_for_fault
from scenario_augmentation.workload_adapter import run_workload


MECHANISM_PROBLEMS = {
    "misconfig_k8s": "k8s_target_port-misconfig-analysis-2",
    "scale_pods_to_zero": "scale_pod_zero_social_net-analysis-1",
    "assign_to_non_existent_node": "assign_to_non_existent_node_social_net-analysis-1",
    "revoke_auth": "revoke_auth_mongodb-analysis-1",
}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class SocialNetworkMongoAuthFault:
    """Prepare MongoDB authentication, then revoke the application's user DB role."""

    APPLICATION_SERVICES = ("user-service", "user-mention-service")
    # With authorization enabled, the localhost exception permits createUser but
    # not the getUser lookup that would otherwise make this expression idempotent.
    ROOT_SETUP_EXPRESSION = (
        "db.getSiblingDB('admin').createUser("
        "{user:'root',pwd:'root',roles:[{role:'root',db:'admin'}]}); print(true);"
    )
    ROOT_VERIFY_EXPRESSION = "print(db.getUser('root') != null);"
    APP_SETUP_EXPRESSION = (
        "var a=db.getSiblingDB('admin'); "
        "if (a.getUser('admin') == null) {"
        "a.createUser({user:'admin',pwd:'password',roles:[{role:'readWrite',db:'user'}]});"
        "} else {"
        "a.updateUser('admin',{pwd:'password',roles:[{role:'readWrite',db:'user'}]});"
        "} "
        "var u=a.getUser('admin'); "
        "print(u != null && u.roles.some(function(r) {"
        "return r.role === 'readWrite' && r.db === 'user';"
        "}));"
    )
    REVOKE_EXPRESSION = (
        "var a=db.getSiblingDB('admin'); a.updateUser('admin',{roles:[]}); "
        "var u=a.getUser('admin'); print(u != null && u.roles.length === 0);"
    )
    RESTORE_EXPRESSION = (
        "var a=db.getSiblingDB('admin'); "
        "a.updateUser('admin',{roles:[{role:'readWrite',db:'user'}]}); "
        "var u=a.getUser('admin'); print(u != null && u.roles.some(function(r) {"
        "return r.role === 'readWrite' && r.db === 'user';"
        "}));"
    )

    def __init__(self, namespace: str):
        self.namespace = namespace
        self.kubectl = None
        self.baseline_verification: dict[str, Any] | None = None

    def _problem(self) -> SimpleNamespace:
        return SimpleNamespace(
            problem_id=MECHANISM_PROBLEMS["revoke_auth"],
            faulty_service="user-mongodb",
            namespace=self.namespace,
            kubectl=self.kubectl,
        )

    def _run_mongo(self, expression: str, user: str | None = None, password: str | None = None) -> None:
        pods = self.kubectl.list_pods(self.namespace).items
        pod = next(
            (item for item in pods if item.metadata.name.startswith("user-mongodb-")), None
        )
        if pod is None:
            raise RuntimeError("未找到 Social Network user-mongodb Pod")
        credentials = f" -u {user} -p {password}" if user is not None else ""
        command = (
            f"kubectl exec {pod.metadata.name} -n {self.namespace} -- "
            f"mongo admin{credentials} --authenticationDatabase admin "
            f"--quiet --eval {shlex.quote(expression)} 2>&1"
        )
        output = self.kubectl.exec_command(command, check=True)
        if _last_boolean(output) is not True:
            raise RuntimeError(f"MongoDB 权限操作未确认成功：{output.strip()}")

    def _configmap_data(self, name: str) -> dict[str, str]:
        output = self.kubectl.exec_command(
            f"kubectl get configmap {name} -n {self.namespace} -o json", check=True
        )
        return json.loads(output).get("data") or {}

    def _patch_configmap(self, name: str, key: str, value: str) -> None:
        patch = json.dumps({"data": {key: value}}, ensure_ascii=False)
        self.kubectl.exec_command(
            f"kubectl patch configmap {name} -n {self.namespace} "
            f"--type merge -p {shlex.quote(patch)}",
            check=True,
        )

    def _rollout(self, deployment: str) -> None:
        self.kubectl.exec_command(
            f"kubectl rollout restart deployment {deployment} -n {self.namespace}", check=True
        )
        self.kubectl.exec_command(
            f"kubectl rollout status deployment {deployment} -n {self.namespace} --timeout=180s",
            check=True,
        )

    def _restart_applications(self) -> None:
        for service in self.APPLICATION_SERVICES:
            self.kubectl.exec_command(
                f"kubectl rollout restart deployment {service} -n {self.namespace}", check=True
            )
        for service in self.APPLICATION_SERVICES:
            self.kubectl.exec_command(
                f"kubectl rollout status deployment {service} -n {self.namespace} --timeout=180s",
                check=True,
            )

    def _create_root_with_retry(self, timeout_s: float = 90) -> None:
        deadline = time.monotonic() + timeout_s
        while True:
            try:
                self._run_mongo(self.ROOT_SETUP_EXPRESSION)
                return
            except RuntimeError:
                # A prior attempt may have created root before its output was lost.
                # Authenticated verification makes that case safe to retry.
                try:
                    self._run_mongo(self.ROOT_VERIFY_EXPRESSION, "root", "root")
                    return
                except RuntimeError:
                    if time.monotonic() >= deadline:
                        raise
                    time.sleep(2)

    def _prepare_authentication(self) -> None:
        mongo_data = self._configmap_data("user-mongodb")
        mongo_config = yaml.safe_load(mongo_data["mongod.conf"]) or {}
        if not isinstance(mongo_config, dict):
            raise ValueError("user-mongodb 的 mongod.conf 不是 YAML 对象")
        security = mongo_config.setdefault("security", {})
        if not isinstance(security, dict):
            raise ValueError("user-mongodb 的 security 配置不是 YAML 对象")
        security["authorization"] = "enabled"
        self._patch_configmap(
            "user-mongodb", "mongod.conf", yaml.safe_dump(mongo_config, sort_keys=False)
        )
        for service in self.APPLICATION_SERVICES:
            data = self._configmap_data(service)
            config = json.loads(data["service-config.json"])
            config["user-mongodb"]["addr"] = "admin:password@user-mongodb"
            self._patch_configmap(
                service, "service-config.json", json.dumps(config, ensure_ascii=False, indent=2)
            )
        self._rollout("user-mongodb")
        # The new Pod has a fresh data directory. Create root through the localhost
        # exception, then authenticate as root to create the application account.
        self._create_root_with_retry()
        self._run_mongo(self.APP_SETUP_EXPRESSION, "root", "root")
        self._restart_applications()
        self.baseline_verification = wait_for_fault(
            self._problem(), active=False, timeout_s=180
        )
        if not self.baseline_verification["passed"]:
            raise RuntimeError(f"MongoDB 认证基线不健康：{self.baseline_verification}")

    def _inject(
        self, *, fault_type: str, microservices: list[str], settle_seconds: float = 6
    ) -> None:
        if fault_type != "revoke_auth" or microservices != ["user-mongodb"]:
            raise ValueError("SocialNetworkMongoAuthFault 仅支持 user-mongodb/revoke_auth")
        self._prepare_authentication()
        self._run_mongo(self.REVOKE_EXPRESSION, "root", "root")
        # Reconnect both clients so an existing connection pool cannot mask the role change.
        self._restart_applications()
        time.sleep(max(0, settle_seconds))

    def _recover(self, *, fault_type: str, microservices: list[str]) -> None:
        if fault_type != "revoke_auth" or microservices != ["user-mongodb"]:
            raise ValueError("SocialNetworkMongoAuthFault 仅支持 user-mongodb/revoke_auth")
        self._run_mongo(self.RESTORE_EXPRESSION, "root", "root")
        self._restart_applications()


class NativeMechanismEpisode:
    """Run one parameterized native fault with independent ground truth."""

    def __init__(self, row: dict[str, Any]):
        self.row = row
        self.problem_id = row["primary_problem_id"]
        self.base_id = self.problem_id
        self.pair_id = row["episode_id"]
        if len(row.get("faults", [])) != 1:
            raise ValueError("原生机制转移 episode 必须恰好包含一个根因")
        mechanism = row["native_fault"]["mechanism"]
        if mechanism not in MECHANISM_PROBLEMS:
            raise ValueError(f"不支持的原生故障机制：{mechanism}")
        self.mechanism = mechanism
        self.service = row["native_fault"]["component"]
        self.namespace = row["faults"][0]["namespace"]
        if self.service != row["faults"][0]["component"]["name"]:
            raise ValueError("native_fault.component 与真值组件不一致")
        self.root_cause_count = 1
        self.ground_truth = copy.deepcopy(row["faults"][0])
        self.ground_truth["component"].setdefault("namespace", self.namespace)
        self.ground_truth["application"] = row["application"]
        self.report: dict[str, Any] = {
            "episode_id": row["episode_id"],
            "mode": "native_mechanism_single",
            "transfer_type": row["transfer_type"],
            "repeat": row["repeat"],
            "seed": row["seed"],
            "root_causes": copy.deepcopy(row["faults"]),
            "ground_truth": copy.deepcopy(self.ground_truth),
            "native_fault": copy.deepcopy(row["native_fault"]),
            "dynamic_design": copy.deepcopy(row["dynamic_design"]),
            "events": {},
        }
        self._injector = None
        self._injected = False
        self._finished = False
        self.exit_callback = self.abort

    def _probe(self, primary: Any) -> SimpleNamespace:
        return SimpleNamespace(
            problem_id=MECHANISM_PROBLEMS[self.mechanism],
            faulty_service=self.service,
            namespace=self.namespace,
            kubectl=primary.kubectl,
        )

    def start(self, primary: Any) -> None:
        primary.problem_id = self.problem_id
        self._injector = (
            SocialNetworkMongoAuthFault(namespace=self.namespace)
            if self.mechanism == "revoke_auth"
            else VirtualizationFaultInjector(namespace=self.namespace)
        )
        # Reuse the host problem's client so fake clients and real configuration agree.
        self._injector.kubectl = primary.kubectl
        atexit.register(self.exit_callback)
        try:
            self.report["events"]["injection_started"] = utc_now()
            self._injector._inject(
                fault_type=self.mechanism,
                microservices=[self.service],
                settle_seconds=self.row["native_fault"].get("settle_seconds", 6),
            )
            self._injected = True
            if self.mechanism == "revoke_auth":
                self.report["auth_baseline_verification"] = copy.deepcopy(
                    self._injector.baseline_verification
                )
            self.report["events"]["injection_returned"] = utc_now()
            self.report["fault_verification"] = wait_for_fault(
                self._probe(primary), active=True,
            )
            if not self.report["fault_verification"]["passed"]:
                raise RuntimeError(f"原生故障未生效：{self.report['fault_verification']}")
            self.report["events"]["workload_started"] = utc_now()
            self.report["workload"] = run_workload(
                primary, self.row["workload"], faulty_service=self.service
            )
            self.report["events"]["workload_returned"] = utc_now()
        except Exception:
            self.finish(abort=True)
            raise

    def finish(self, *, abort: bool = False) -> None:
        if self._finished:
            return
        self._finished = True
        if not self._injected:
            return
        self.report["events"]["recovery_started"] = utc_now()
        self._injector._recover(
            fault_type=self.mechanism,
            microservices=[self.service],
        )
        self.report["events"]["recovery_returned"] = utc_now()
        # The injector owns a client equivalent to the host client. The verification
        # probe is rebound here by start() and retained for recovery verification.
        recovery_options = {}
        if self.mechanism == "misconfig_k8s":
            original_port = self._injector._original_target_ports[self.service]
            self.report["native_fault"]["original_target_port"] = original_port
            recovery_options["recovered_target_port"] = original_port
        self.report["recovery_verification"] = wait_for_fault(
            self._probe(self._injector), active=False, **recovery_options,
        )
        try:
            atexit.unregister(self.exit_callback)
        except Exception:
            pass
        if not self.report["recovery_verification"]["passed"]:
            raise RuntimeError(f"原生故障未恢复：{self.report['recovery_verification']}")

    def abort(self) -> None:
        self.finish(abort=True)
