#!/usr/bin/env python3
"""并行独立双故障场景：共享一次应用部署，重叠注入并分别验证、恢复。

这里的“并行”表示两个故障在同一诊断窗口内同时有效；注入调用顺序执行，
避免两个原生注入器同时修改 Kubernetes 资源。当前入口不调用 LLM，也不把
单故障原生评分误用于双故障场景。

运行示例：
  venv/bin/python -m scenario_augmentation.parallel_faults --check
  venv/bin/python -m scenario_augmentation.parallel_faults \
    --output-root scenario_augmentation/parallel_smoke_results/run1
"""

from __future__ import annotations

import argparse
import atexit
import copy
import json
import re
import shlex
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

from aiopslab.orchestrator.orchestrator import Orchestrator
from aiopslab.orchestrator.problems.registry import ProblemRegistry
from paper_experiments.runner import _cleanup
from scenario_augmentation.expand_matrix import stable_seed
from scenario_augmentation.fault_injection import call_native_fault
from scenario_augmentation.smoke_episode import kubectl_json, post_cleanup_state
from scenario_augmentation.workload_adapter import run_workload

SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_PLAN = SCRIPT_DIR / "parallel_fault_plan.yaml"
SUPPORTED_PROBLEMS = {
    "assign_to_non_existent_node_social_net-analysis-1",
    "k8s_target_port-misconfig-analysis-2",
    "k8s_target_port-misconfig-analysis-3",
    "scale_pod_zero_social_net-analysis-1",
    "misconfig_app_hotel_res-analysis-1",
    "revoke_auth_mongodb-analysis-1",
    "revoke_auth_mongodb-analysis-2",
    "user_unregistered_mongodb-analysis-2",
}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def load_plan(path: Path) -> dict[str, Any]:
    plan = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(plan, dict) or plan.get("mode") != "parallel_independent":
        raise ValueError("组合计划必须是 parallel_independent 模式")
    episodes = plan.get("episodes")
    if not isinstance(episodes, list) or not episodes:
        raise ValueError("组合计划缺少 episodes")
    ids = [item.get("episode_id") for item in episodes]
    if len(ids) != len(set(ids)) or any(
        not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", value)
        for value in ids
    ):
        raise ValueError("组合 episode_id 缺失、重复或包含非法字符")

    registry_text = (
        SCRIPT_DIR.parent / "aiopslab/orchestrator/problems/registry.py"
    ).read_text(encoding="utf-8")
    for episode in episodes:
        faults = episode.get("faults", [])
        if len(faults) != 2:
            raise ValueError(f"{episode['episode_id']} 必须恰好包含两个故障")
        if episode.get("repeat") != 1:
            raise ValueError("当前组合批次只定义 r001")
        namespaces = {item.get("namespace") for item in faults}
        components = {
            (item.get("component", {}) or {}).get("name") for item in faults
        }
        problem_ids = [item.get("problem_id") for item in faults]
        if len(namespaces) != 1 or len(components) != 2 or None in components:
            raise ValueError(f"{episode['episode_id']} 必须同命名空间且故障组件不同")
        if len(problem_ids) != len(set(problem_ids)):
            raise ValueError(f"{episode['episode_id']} 不能重复引用同一原生问题")
        if set(problem_ids) - SUPPORTED_PROBLEMS:
            raise ValueError(f"{episode['episode_id']} 包含未支持的原生问题")
        if episode.get("primary_problem_id") != problem_ids[0]:
            raise ValueError(f"{episode['episode_id']} 的主问题必须是首个故障")
        for problem_id in problem_ids:
            if f'"{problem_id}":' not in registry_text:
                raise ValueError(f"ProblemRegistry 中不存在 {problem_id}")
        controls = episode.get("single_fault_controls", [])
        if len(controls) != 2 or len(set(controls)) != 2:
            raise ValueError(f"{episode['episode_id']} 必须引用两个不同的单故障对照")
        if episode.get("workload", {}).get("name") != "baseline":
            raise ValueError("首批组合场景固定使用一次原生基线负载")
    return plan


def load_episode(path: Path, episode_id: str) -> dict[str, Any]:
    plan = load_plan(path)
    matches = [item for item in plan["episodes"] if item["episode_id"] == episode_id]
    if len(matches) != 1:
        raise ValueError(f"计划中不存在唯一的 episode：{episode_id}")
    episode = copy.deepcopy(matches[0])
    episode["seed"] = stable_seed(plan["experiment"]["seed"], episode_id, episode["repeat"])
    return episode


def _last_boolean(output: str) -> bool | None:
    matches = re.findall(r"(?m)^(true|false)\s*$", output or "")
    return matches[-1] == "true" if matches else None


def _mongo_probe(problem: Any, expression: str, user: str, password: str) -> bool | None:
    service = problem.faulty_service
    pods = problem.kubectl.list_pods(problem.namespace).items
    pod = next(
        (item for item in pods if item.metadata.name.startswith(f"{service}-")), None
    )
    if pod is None:
        return None
    command = (
        f"kubectl exec {pod.metadata.name} -n {problem.namespace} -- "
        f"mongo admin -u {user} -p {password} --authenticationDatabase admin "
        f"--quiet --eval {shlex.quote(expression)}"
    )
    return _last_boolean(problem.kubectl.exec_command(command, check=True))


def _generation_observed(deployment: Any) -> bool:
    generation = deployment.metadata.generation or 0
    observed = deployment.status.observed_generation or 0
    return observed >= generation


def _deployment_pods(problem: Any, deployment: Any) -> list[Any]:
    pods = problem.kubectl.list_pods(problem.namespace).items
    selector = deployment.spec.selector.match_labels or {}
    if selector:
        return [
            pod
            for pod in pods
            if all(
                (pod.metadata.labels or {}).get(key) == value
                for key, value in selector.items()
            )
        ]
    return [
        pod
        for pod in pods
        if pod.metadata.name.startswith(f"{problem.faulty_service}-")
    ]


def _unschedulable_pods(pods: list[Any]) -> list[str]:
    result = []
    for pod in pods:
        conditions = pod.status.conditions or []
        unschedulable = pod.status.phase == "Pending" and any(
            condition.type == "PodScheduled"
            and condition.status == "False"
            and condition.reason == "Unschedulable"
            for condition in conditions
        )
        if unschedulable:
            result.append(pod.metadata.name)
    return result


def _rollout_complete(deployment: Any) -> bool:
    desired = deployment.spec.replicas or 0
    return (
        desired > 0
        and _generation_observed(deployment)
        and (deployment.status.updated_replicas or 0) == desired
        and (deployment.status.ready_replicas or 0) == desired
    )


def verify_fault(
    problem: Any, *, active: bool, recovered_target_port: int | str = 9090,
) -> dict[str, Any]:
    """独立检查一个原生故障是否生效；恢复时使用 active=False。"""
    problem_id = problem.problem_id
    service = problem.faulty_service
    namespace = problem.namespace
    kubectl = problem.kubectl
    passed = False
    detail: Any = None

    if problem_id.startswith("k8s_target_port-misconfig-"):
        config = kubectl.get_service_json(service, namespace)
        ports = [item.get("targetPort") for item in config["spec"]["ports"]]
        expected = 9999 if active else recovered_target_port
        passed = expected in ports
        detail = {"target_ports": ports, "expected": expected}
    elif problem_id == "scale_pod_zero_social_net-analysis-1":
        deployment = kubectl.get_deployment(service, namespace)
        desired = deployment.spec.replicas
        ready = deployment.status.ready_replicas or 0
        current = deployment.status.replicas or 0
        pods = _deployment_pods(problem, deployment)
        observed = _generation_observed(deployment)
        passed = (
            desired == 0 and current == 0 and not pods and observed
            if active
            else desired == 1 and ready == 1 and observed
        )
        detail = {
            "desired": desired,
            "current": current,
            "ready": ready,
            "observed": observed,
            "remaining_pods": [pod.metadata.name for pod in pods],
        }
    elif problem_id == "assign_to_non_existent_node_social_net-analysis-1":
        deployment = kubectl.get_deployment(service, namespace)
        selector = deployment.spec.template.spec.node_selector or {}
        selected = selector.get("kubernetes.io/hostname")
        desired = deployment.spec.replicas or 0
        ready = deployment.status.ready_replicas or 0
        observed = _generation_observed(deployment)
        pods = _deployment_pods(problem, deployment) if active else []
        unschedulable = _unschedulable_pods(pods)
        passed = (
            selected == "extra-node" and observed and bool(unschedulable)
            if active
            else selected != "extra-node" and ready == desired > 0 and observed
        )
        detail = {
            "node_selector": selector,
            "desired": desired,
            "ready": ready,
            "observed": observed,
            "unschedulable_pods": unschedulable,
        }
    elif problem_id == "misconfig_app_hotel_res-analysis-1":
        deployment = kubectl.get_deployment(service, namespace)
        images = {
            container.name: container.image
            for container in deployment.spec.template.spec.containers
        }
        image = images.get("hotel-reserv-geo")
        expected = "yinfangchen/geo:app3" if active else "yinfangchen/hotelreservation:latest"
        rollout_complete = _rollout_complete(deployment)
        passed = image == expected and rollout_complete
        detail = {
            "image": image,
            "expected": expected,
            "rollout_complete": rollout_complete,
        }
    elif problem_id.startswith("revoke_auth_mongodb-"):
        if service == "user-mongodb":
            database = "user"
            expression = (
                "var u=db.getUser('admin'); "
                "print(u != null && u.roles.some(function(r) {"
                "return r.role === 'readWrite' && r.db === 'user';"
                "}))"
            )
            read_expression = (
                "try { db.getSiblingDB('user').getCollection('user').findOne(); "
                "print(true); } catch (e) { print(false); }"
            )
            has_read_write = _mongo_probe(problem, expression, "root", "root")
            app_can_read = _mongo_probe(problem, read_expression, "admin", "password")
            expected = not active
            passed = has_read_write is expected and app_can_read is expected
            detail = {
                "has_read_write": has_read_write,
                "app_can_read": app_can_read,
                "database": database,
                "collection": "user",
            }
        else:
            database = "rate-db" if service == "mongodb-rate" else "geo-db"
            expression = (
                "var u=db.getUser('admin'); "
                "print(u != null && u.roles.some(function(r) {"
                f"return r.role === 'readWrite' && r.db === '{database}';"
                "}))"
            )
            has_read_write = _mongo_probe(problem, expression, "admin", "admin")
            passed = has_read_write is (not active)
            detail = {"has_read_write": has_read_write, "database": database}
    elif problem_id == "user_unregistered_mongodb-analysis-2":
        if active:
            expression = "print(db.getUser('admin') == null)"
            user_missing = _mongo_probe(problem, expression, "root", "root")
            passed = user_missing is True
            detail = {"admin_user_missing": user_missing}
        else:
            expression = (
                "var u=db.getUser('admin'); "
                "print(u != null && u.roles.some(function(r) {"
                "return r.role === 'readWrite' && r.db === 'rate-db';" 
                "}))"
            )
            has_read_write = _mongo_probe(problem, expression, "root", "root")
            passed = has_read_write is True
            detail = {"has_read_write": has_read_write, "database": "rate-db"}
    else:
        raise ValueError(f"没有独立故障探针：{problem_id}")

    return {"problem_id": problem_id, "component": service, "active": active, "passed": passed, "detail": detail}


def _verify_without_exception(
    problem: Any, *, active: bool, recovered_target_port: int | str | None = None,
) -> dict[str, Any]:
    try:
        options = {} if recovered_target_port is None else {
            "recovered_target_port": recovered_target_port,
        }
        return verify_fault(problem, active=active, **options)
    except Exception as exc:
        return {
            "problem_id": problem.problem_id,
            "component": problem.faulty_service,
            "active": active,
            "passed": False,
            "error": f"{type(exc).__name__}: {exc}",
        }


def wait_for_faults(
    problems: list[Any],
    *,
    active: bool,
    timeout_s: float = 120,
    poll_interval_s: float = 1,
    recovered_target_port: int | str | None = None,
) -> list[dict[str, Any]]:
    """Poll all pending faults together with one shared convergence deadline."""
    deadline = time.monotonic() + timeout_s
    pending = list(problems)
    results: dict[str, dict[str, Any]] = {}
    while pending:
        for problem in pending:
            results[problem.problem_id] = _verify_without_exception(
                problem, active=active, recovered_target_port=recovered_target_port,
            )
        pending = [
            problem
            for problem in pending
            if not results[problem.problem_id]["passed"]
        ]
        if not pending or time.monotonic() >= deadline:
            break
        remaining = max(0, deadline - time.monotonic())
        time.sleep(min(poll_interval_s, remaining))
    return [results[problem.problem_id] for problem in problems]


def wait_for_fault(
    problem: Any,
    *,
    active: bool,
    timeout_s: float = 120,
    poll_interval_s: float = 1,
    recovered_target_port: int | str | None = None,
) -> dict[str, Any]:
    return wait_for_faults(
        [problem],
        active=active,
        timeout_s=timeout_s,
        poll_interval_s=poll_interval_s,
        recovered_target_port=recovered_target_port,
    )[0]


class ParallelFaultEpisode:
    """在一个原生 Problem 上叠加另一个故障，不重复部署应用或启动负载。"""

    def __init__(self, row: dict[str, Any], registry: Any = None):
        self.row = row
        self.problem_id = row["primary_problem_id"]
        self.base_id = self.problem_id
        self.pair_id = row["episode_id"]
        self.root_cause_count = 2
        self.ground_truth = {"root_causes": copy.deepcopy(row["faults"])}
        for fault in self.ground_truth["root_causes"]:
            fault["component"].setdefault("namespace", fault["namespace"])
        self.registry = registry or ProblemRegistry()
        self.report: dict[str, Any] = {
            "episode_id": row["episode_id"],
            "mode": "parallel_independent",
            "repeat": row["repeat"],
            "seed": row["seed"],
            "root_causes": copy.deepcopy(row["faults"]),
            "ground_truth": copy.deepcopy(self.ground_truth),
            "single_fault_controls": copy.deepcopy(row["single_fault_controls"]),
            "events": {},
        }
        self._members: list[dict[str, Any]] = []
        self._injected: list[dict[str, Any]] = []
        self._finished = False
        self.exit_callback = self.abort

    def _call_native_fault(self, problem: Any, operation: str) -> None:
        """端口注入在读取 Service JSON 失败时有限重试一次；其他错误直接抛出。"""
        try:
            call_native_fault(problem, operation)
        except json.JSONDecodeError:
            if not problem.problem_id.startswith("k8s_target_port-misconfig-"):
                raise
            self.report["events"][f"{operation}_json_retry:{problem.problem_id}"] = utc_now()
            time.sleep(2)
            call_native_fault(problem, operation)

    def start(self, primary: Any) -> None:
        primary.problem_id = self.problem_id
        members = [{"spec": self.row["faults"][0], "problem": primary}]
        for spec in self.row["faults"][1:]:
            problem = self.registry.get_problem_instance(spec["problem_id"])
            if problem.namespace != primary.namespace:
                raise ValueError("组合故障不能跨命名空间共享应用部署")
            problem.app = primary.app
            problem.kubectl = primary.kubectl
            problem.problem_id = spec["problem_id"]
            members.append({"spec": spec, "problem": problem})
        self._members = members
        atexit.register(self.exit_callback)
        try:
            for member in members:
                problem = member["problem"]
                self.report["events"][f"injection_started:{problem.problem_id}"] = utc_now()
                self._call_native_fault(problem, "inject")
                self._injected.append(member)
                self.report["events"][f"injection_returned:{problem.problem_id}"] = utc_now()
            self.report["events"]["fault_verification_started"] = utc_now()
            self.report["fault_verification"] = wait_for_faults(
                [member["problem"] for member in members], active=True
            )
            self.report["events"]["fault_verification_returned"] = utc_now()
            if not all(item["passed"] for item in self.report["fault_verification"]):
                raise RuntimeError(f"并行故障未全部生效：{self.report['fault_verification']}")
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
        errors = []
        recovered = []
        for member in reversed(self._injected):
            problem = member["problem"]
            try:
                self.report["events"][f"recovery_started:{problem.problem_id}"] = utc_now()
                self._call_native_fault(problem, "recover")
                recovered.append(member)
                self.report["events"][f"recovery_returned:{problem.problem_id}"] = utc_now()
            except Exception as exc:
                errors.append(f"{problem.problem_id}: {type(exc).__name__}: {exc}")
        self.report["recovery_verification"] = wait_for_faults(
            [member["problem"] for member in recovered], active=False
        )
        try:
            atexit.unregister(self.exit_callback)
        except Exception:
            pass
        if errors:
            raise RuntimeError("部分故障恢复调用失败：" + "；".join(errors))
        if not all(item["passed"] for item in self.report["recovery_verification"]):
            raise RuntimeError(f"并行故障未全部恢复：{self.report['recovery_verification']}")

    def abort(self) -> None:
        self.finish(abort=True)


def environment_reset_state(
    namespace: str,
    *,
    timeout_s: float = 120,
    poll_interval_s: float = 1,
) -> dict[str, Any]:
    """Verify that a reused application is healthy and free of test resources."""
    deadline = time.monotonic() + timeout_s
    while True:
        pod_doc = kubectl_json("get", "pods", "-n", namespace)
        deployment_doc = kubectl_json("get", "deployments", "-n", namespace)
        job_doc = kubectl_json("get", "jobs", "-n", namespace)
        configmap_doc = kubectl_json("get", "configmaps", "-n", namespace)
        documents = {
            "pods": pod_doc,
            "deployments": deployment_doc,
            "jobs": job_doc,
            "configmaps": configmap_doc,
        }
        errors = {
            kind: document["error"]
            for kind, document in documents.items()
            if document.get("error")
        }
        pods = pod_doc.get("items", [])
        deployments = deployment_doc.get("items", [])
        jobs = [item["metadata"]["name"] for item in job_doc.get("items", [])]
        paper_configmaps = [
            item["metadata"]["name"]
            for item in configmap_doc.get("items", [])
            if item["metadata"]["name"].startswith("paper-wrk-")
        ]
        not_ready_pods = []
        for pod in pods:
            status = pod.get("status", {})
            statuses = status.get("containerStatuses") or []
            ready = status.get("phase") == "Succeeded" or (
                bool(statuses) and all(item.get("ready") for item in statuses)
            )
            if not ready:
                not_ready_pods.append(pod["metadata"]["name"])
        not_ready_deployments = []
        for deployment in deployments:
            metadata = deployment.get("metadata", {})
            spec = deployment.get("spec", {})
            status = deployment.get("status", {})
            desired = spec.get("replicas") or 0
            ready = (
                desired > 0
                and (status.get("observedGeneration") or 0)
                >= (metadata.get("generation") or 0)
                and (status.get("updatedReplicas") or 0) == desired
                and (status.get("readyReplicas") or 0) == desired
                and (status.get("availableReplicas") or 0) == desired
            )
            if not ready:
                not_ready_deployments.append(metadata["name"])
        passed = (
            not errors
            and bool(pods)
            and not not_ready_pods
            and not not_ready_deployments
            and not jobs
            and not paper_configmaps
        )
        state = {
            "passed": passed,
            "pod_count": len(pods),
            "not_ready_pods": not_ready_pods,
            "not_ready_deployments": not_ready_deployments,
            "jobs": jobs,
            "paper_configmaps": paper_configmaps,
            "errors": errors,
        }
        if passed or time.monotonic() >= deadline:
            return state
        remaining = max(0, deadline - time.monotonic())
        time.sleep(min(poll_interval_s, remaining))


def run_one(
    plan: Path,
    episode_id: str,
    output_root: Path,
    *,
    deploy_app: bool = True,
    cleanup: bool = True,
) -> dict[str, Any]:
    episode = ParallelFaultEpisode(load_episode(plan, episode_id))
    folder = output_root / episode_id
    folder.mkdir(parents=True, exist_ok=False)
    orch = Orchestrator(results_dir=folder)
    orch.register_agent(None, name="parallel-fault-smoke")
    report = {
        "episode_id": episode_id,
        "started_at": utc_now(),
        "llm_used": False,
        "status": "running",
        "environment": {
            "application_deployed": deploy_app,
            "cleanup_after_episode": cleanup,
        },
    }
    try:
        orch.init_problem(
            episode.problem_id,
            start_scenario=episode.start,
            deploy_app=deploy_app,
        )
        episode.finish()
        report["status"] = "passed" if all(
            item["passed"] for item in episode.report["fault_verification"]
        ) and all(
            item["passed"] for item in episode.report["recovery_verification"]
        ) else "failed"
    except Exception as exc:
        report["status"] = "error"
        report["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        try:
            episode.abort()
        except Exception as exc:
            report["status"] = "error"
            report["recovery_error"] = f"{type(exc).__name__}: {exc}"
        namespace = episode.row["faults"][0]["namespace"]
        if cleanup:
            try:
                _cleanup(orch, native_recovery=False)
            except Exception as exc:
                report["status"] = "error"
                report["cleanup_error"] = f"{type(exc).__name__}: {exc}"
            report["post_cleanup"] = post_cleanup_state(namespace)
            cleanup_state = report["post_cleanup"]
            report["post_cleanup_passed"] = (
                cleanup_state["pod_count"] == 0
                and not cleanup_state["deployments"]
                and not cleanup_state["jobs"]
                and not cleanup_state["paper_configmaps"]
            )
            if not report["post_cleanup_passed"]:
                report["status"] = "failed"
        else:
            report["environment_reset"] = environment_reset_state(namespace)
            report["environment_reset_passed"] = report["environment_reset"]["passed"]
            if not report["environment_reset_passed"]:
                report["status"] = "failed"
        report["augmentation"] = episode.report
        report["finished_at"] = utc_now()
        (folder / "parallel_smoke.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=DEFAULT_PLAN)
    parser.add_argument("--episode-id", action="append", dest="episode_ids")
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--check", action="store_true")
    environment = parser.add_mutually_exclusive_group()
    environment.add_argument(
        "--reuse-env",
        dest="reuse_env",
        action="store_true",
        help="同应用场景复用环境；每轮检查恢复状态，组末统一清理（默认）",
    )
    environment.add_argument(
        "--recreate-env",
        dest="reuse_env",
        action="store_false",
        help="每个场景都重新部署并清理，作为全量重建对照",
    )
    parser.set_defaults(reuse_env=True)
    args = parser.parse_args()
    try:
        plan = load_plan(args.plan)
        selected = args.episode_ids or [item["episode_id"] for item in plan["episodes"]]
        rows = [load_episode(args.plan, episode_id) for episode_id in selected]
        if args.check:
            print(json.dumps({
                "episodes": len(plan["episodes"]),
                "selected": selected,
                "environment_mode": "reuse" if args.reuse_env else "recreate",
            }, ensure_ascii=False, indent=2))
            return 0
        if not args.output_root:
            parser.error("非 --check 运行必须指定 --output-root")
        args.output_root.mkdir(parents=True, exist_ok=False)
        groups: dict[str, list[str]] = {}
        if args.reuse_env:
            for row in rows:
                namespace = row["faults"][0]["namespace"]
                groups.setdefault(namespace, []).append(row["episode_id"])
        else:
            groups["all"] = selected
        reports = []
        for episode_ids in groups.values():
            deploy_app = True
            for index, episode_id in enumerate(episode_ids):
                final_in_group = index == len(episode_ids) - 1
                cleanup = final_in_group or not args.reuse_env
                print(f"PARALLEL SMOKE START {episode_id}", flush=True)
                report = run_one(
                    args.plan,
                    episode_id,
                    args.output_root,
                    deploy_app=deploy_app,
                    cleanup=cleanup,
                )
                reports.append(report)
                print(f"PARALLEL SMOKE END {episode_id}: {report['status']}", flush=True)
                if args.reuse_env and not final_in_group:
                    deploy_app = not report.get("environment_reset_passed", False)
                    if deploy_app:
                        print(
                            f"ENVIRONMENT RESET FAILED {episode_id}; "
                            "next episode will use full redeployment",
                            flush=True,
                        )
        summary = {
            "llm_used": False,
            "environment_mode": "reuse" if args.reuse_env else "recreate",
            "total": len(reports),
            "passed": sum(item["status"] == "passed" for item in reports),
            "results": [
                {
                    "episode_id": item["episode_id"],
                    "status": item["status"],
                    "application_deployed": item.get("environment", {}).get(
                        "application_deployed"
                    ),
                    "environment_reset_passed": item.get("environment_reset_passed"),
                    "post_cleanup_passed": item.get("post_cleanup_passed"),
                    "error": item.get("error"),
                    "recovery_error": item.get("recovery_error"),
                    "cleanup_error": item.get("cleanup_error"),
                }
                for item in reports
            ],
        }
        (args.output_root / "summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
        return 0 if summary["passed"] == summary["total"] else 1
    except (OSError, ValueError, RuntimeError, KeyError, TypeError, yaml.YAMLError) as exc:
        print(f"组合场景执行失败：{exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
