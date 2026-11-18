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
from scenario_augmentation.smoke_episode import post_cleanup_state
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
    return _last_boolean(problem.kubectl.exec_command(command))


def verify_fault(problem: Any, *, active: bool) -> dict[str, Any]:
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
        expected = 9999 if active else 9090
        passed = expected in ports
        detail = {"target_ports": ports, "expected": expected}
    elif problem_id == "scale_pod_zero_social_net-analysis-1":
        deployment = kubectl.get_deployment(service, namespace)
        desired = deployment.spec.replicas
        ready = deployment.status.ready_replicas or 0
        passed = desired == 0 if active else desired == 1 and ready == 1
        detail = {"desired": desired, "ready": ready}
    elif problem_id == "assign_to_non_existent_node_social_net-analysis-1":
        deployment = kubectl.get_deployment(service, namespace)
        selector = deployment.spec.template.spec.node_selector or {}
        selected = selector.get("kubernetes.io/hostname")
        desired = deployment.spec.replicas or 0
        ready = deployment.status.ready_replicas or 0
        passed = selected == "extra-node" if active else selected != "extra-node" and ready == desired > 0
        detail = {"node_selector": selector, "desired": desired, "ready": ready}
    elif problem_id == "misconfig_app_hotel_res-analysis-1":
        deployment = kubectl.get_deployment(service, namespace)
        images = {
            container.name: container.image
            for container in deployment.spec.template.spec.containers
        }
        image = images.get("hotel-reserv-geo")
        expected = "yinfangchen/geo:app3" if active else "yinfangchen/hotelreservation:latest"
        passed = image == expected
        detail = {"image": image, "expected": expected}
    elif problem_id.startswith("revoke_auth_mongodb-"):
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


def wait_for_fault(problem: Any, *, active: bool, timeout_s: int = 120) -> dict[str, Any]:
    deadline = time.monotonic() + timeout_s
    while True:
        try:
            result = verify_fault(problem, active=active)
        except Exception as exc:
            result = {
                "problem_id": problem.problem_id,
                "component": problem.faulty_service,
                "active": active,
                "passed": False,
                "error": f"{type(exc).__name__}: {exc}",
            }
        if result["passed"] or time.monotonic() >= deadline:
            return result
        time.sleep(2)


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
            getattr(problem, f"{operation}_fault")()
        except json.JSONDecodeError:
            if not problem.problem_id.startswith("k8s_target_port-misconfig-"):
                raise
            self.report["events"][f"{operation}_json_retry:{problem.problem_id}"] = utc_now()
            time.sleep(2)
            getattr(problem, f"{operation}_fault")()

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
            self.report["fault_verification"] = [
                wait_for_fault(member["problem"], active=True) for member in members
            ]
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
        self.report["recovery_verification"] = [
            wait_for_fault(member["problem"], active=False) for member in recovered
        ]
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


def run_one(plan: Path, episode_id: str, output_root: Path) -> dict[str, Any]:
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
    }
    try:
        orch.init_problem(episode.problem_id, start_scenario=episode.start)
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
        try:
            _cleanup(orch, native_recovery=False)
        except Exception as exc:
            report["status"] = "error"
            report["cleanup_error"] = f"{type(exc).__name__}: {exc}"
        report["post_cleanup"] = post_cleanup_state(episode.row["faults"][0]["namespace"])
        cleanup = report["post_cleanup"]
        report["post_cleanup_passed"] = (
            cleanup["pod_count"] == 0
            and not cleanup["deployments"]
            and not cleanup["jobs"]
            and not cleanup["paper_configmaps"]
        )
        if not report["post_cleanup_passed"]:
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
    args = parser.parse_args()
    try:
        plan = load_plan(args.plan)
        selected = args.episode_ids or [item["episode_id"] for item in plan["episodes"]]
        for episode_id in selected:
            load_episode(args.plan, episode_id)
        if args.check:
            print(json.dumps({"episodes": len(plan["episodes"]), "selected": selected}, ensure_ascii=False, indent=2))
            return 0
        if not args.output_root:
            parser.error("非 --check 运行必须指定 --output-root")
        args.output_root.mkdir(parents=True, exist_ok=False)
        reports = []
        for episode_id in selected:
            print(f"PARALLEL SMOKE START {episode_id}", flush=True)
            report = run_one(args.plan, episode_id, args.output_root)
            reports.append(report)
            print(f"PARALLEL SMOKE END {episode_id}: {report['status']}", flush=True)
        summary = {
            "llm_used": False,
            "total": len(reports),
            "passed": sum(item["status"] == "passed" for item in reports),
            "results": [
                {
                    "episode_id": item["episode_id"],
                    "status": item["status"],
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
