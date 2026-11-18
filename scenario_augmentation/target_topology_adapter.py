#!/usr/bin/env python3
"""执行 single_replica 错误节点指派场景，并提供验证与恢复。

该适配器只支持 variation=target:single_replica，且原生故障必须是
assign_to_non_existent_node。其他目标变体不会被静默降级执行。

示例（会修改集群，需显式选择操作）：
  venv/bin/python -m scenario_augmentation.target_topology_adapter \
    --episode-id assign_nonexistent_node_user--target-single_replica--r001 --inject
  venv/bin/python -m scenario_augmentation.target_topology_adapter \
    --episode-id assign_nonexistent_node_user--target-single_replica--r001 --verify
  venv/bin/python -m scenario_augmentation.target_topology_adapter \
    --episode-id assign_nonexistent_node_user--target-single_replica--r001 --recover
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import re
import sys
import time
from pathlib import Path
from typing import Any

import yaml
from kubernetes.client.rest import ApiException

from .targets import single_replica_name

SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_PLAN = SCRIPT_DIR / "expanded_plan.yaml"
FAULT_TYPE = "assign_to_non_existent_node"
NON_EXISTENT_NODE = "extra-node"
ORIGINAL_REPLICAS_ANNOTATION = "aiopslab.io/single-replica-original-replicas"
EPISODE_ANNOTATION = "aiopslab.io/single-replica-episode"
ORIGINAL_DEPLOYMENT_ANNOTATION = "aiopslab.io/single-replica-original-deployment"
EPISODE_LABEL = "aiopslab.io/episode"


def load_episode(plan_path: Path, episode_id: str) -> dict[str, Any]:
    plan = yaml.safe_load(plan_path.read_text(encoding="utf-8"))
    matches = [item for item in plan.get("episodes", []) if item.get("episode_id") == episode_id]
    if len(matches) != 1:
        raise ValueError(f"计划中存在 {len(matches)} 个名为 {episode_id} 的 episode")
    return matches[0]


def _as_dict(api: Any, value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return copy.deepcopy(value)
    return api.api_client.sanitize_for_serialization(value)


class TargetTopologyAdapter:
    """把 single_replica 场景转换为部分副本故障，不改变原 Deployment 的 Pod 模板。"""

    def __init__(self, episode: dict[str, Any], kubectl: Any = None):
        self.episode = episode
        self._validate_episode()
        if kubectl is None:
            from aiopslab.service.kubectl import KubeCtl

            kubectl = KubeCtl()
        self.kubectl = kubectl
        self.apps = kubectl.apps_v1_api
        self.core = kubectl.core_v1_api
        self.namespace = episode["ground_truth"]["namespace"]
        self.service = episode["base_ground_truth"]["component"]["name"]
        self.episode_id = episode["episode_id"]
        self.episode_hash = hashlib.sha256(self.episode_id.encode("utf-8")).hexdigest()[:10]
        self.clone_name = single_replica_name(self.service)

    def _validate_episode(self) -> None:
        target = self.episode.get("scenario", {}).get("target", {})
        parameters = target.get("parameters", {})
        truth = self.episode.get("ground_truth") or {}
        component = truth.get("component") or {}
        base_component = (self.episode.get("base_ground_truth") or {}).get("component") or {}
        valid = (
            self.episode.get("native_problem_id") == "assign_to_non_existent_node_social_net-analysis-1"
            and truth.get("namespace") == "test-social-network"
            and target.get("name") == "single_replica"
            and parameters.get("selection") == "native_target"
            and parameters.get("replica_scope") == "single"
            and base_component == {"kind": "Deployment", "name": "user-service"}
            and component.get("kind") == "Deployment"
            and component.get("name") == single_replica_name("user-service")
        )
        if not valid:
            raise ValueError("该适配器只支持 native_target 的 target:single_replica Deployment 场景")

    def _read(self, name: str) -> dict[str, Any]:
        return _as_dict(self.apps, self.apps.read_namespaced_deployment(name, self.namespace))

    def _exists(self, name: str) -> bool:
        try:
            self.apps.read_namespaced_deployment(name, self.namespace)
            return True
        except ApiException as exc:
            if exc.status == 404:
                return False
            raise

    def _build_clone(
        self, original: dict[str, Any], original_replicas: int
    ) -> dict[str, Any]:
        clone = copy.deepcopy(original)
        metadata = clone.setdefault("metadata", {})
        for field in (
            "resourceVersion", "uid", "generation", "creationTimestamp", "managedFields", "selfLink"
        ):
            metadata.pop(field, None)
        clone.pop("status", None)
        metadata["name"] = self.clone_name
        metadata["namespace"] = self.namespace
        metadata.setdefault("labels", {})[EPISODE_LABEL] = self.episode_hash
        metadata.setdefault("annotations", {}).update(
            {
                ORIGINAL_REPLICAS_ANNOTATION: str(original_replicas),
                EPISODE_ANNOTATION: self.episode_id,
                ORIGINAL_DEPLOYMENT_ANNOTATION: self.service,
            }
        )

        spec = clone.setdefault("spec", {})
        spec["replicas"] = 1
        selector = spec.setdefault("selector", {}).setdefault("matchLabels", {})
        selector[EPISODE_LABEL] = self.episode_hash
        template = spec.setdefault("template", {})
        template_metadata = template.setdefault("metadata", {})
        template_metadata.pop("creationTimestamp", None)
        template_metadata.setdefault("labels", {})[EPISODE_LABEL] = self.episode_hash
        pod_spec = template.setdefault("spec", {})
        pod_spec.pop("nodeName", None)
        pod_spec.setdefault("nodeSelector", {})["kubernetes.io/hostname"] = NON_EXISTENT_NODE
        clone["apiVersion"] = "apps/v1"
        clone["kind"] = "Deployment"
        return clone

    def _wait_until_ready(
        self,
        original: dict[str, Any],
        timeout_s: int = 120,
        poll_interval_s: float = 2,
    ) -> tuple[dict[str, Any], int]:
        """等待 Deployment 状态同步到全部副本就绪，避免 Helm 返回后的短暂竞态。"""
        desired = int(original.get("spec", {}).get("replicas", 1))
        ready = int(original.get("status", {}).get("readyReplicas", 0) or 0)
        deadline = time.monotonic() + timeout_s
        while ready != desired and time.monotonic() < deadline:
            time.sleep(poll_interval_s)
            original = self._read(self.service)
            ready = int(original.get("status", {}).get("readyReplicas", 0) or 0)
        return original, ready

    def inject(self) -> dict[str, Any]:
        original = self._read(self.service)
        annotations = original.get("metadata", {}).get("annotations", {}) or {}
        if ORIGINAL_REPLICAS_ANNOTATION in annotations:
            raise RuntimeError("原 Deployment 存在未清理的单副本适配器状态，请先恢复")
        if self._exists(self.clone_name):
            raise RuntimeError(f"故障 Deployment {self.clone_name} 已存在，请先恢复")

        original_replicas = int(original.get("spec", {}).get("replicas", 1))
        if original_replicas < 1:
            raise RuntimeError(f"目标 Deployment 副本数无效：{original_replicas}")
        original, ready_replicas = self._wait_until_ready(original)
        if ready_replicas != original_replicas:
            raise RuntimeError(
                f"目标 Deployment 等待就绪超时：期望 {original_replicas}，就绪 {ready_replicas}"
            )

        # 原副本数为 1 时保留一个正常副本并新增一个故障副本；否则缩减一个正常副本。
        normal_replicas = max(1, original_replicas - 1)
        clone = self._build_clone(original, original_replicas)
        try:
            self.apps.create_namespaced_deployment(self.namespace, clone)
            self.apps.patch_namespaced_deployment(
                self.service,
                self.namespace,
                {
                    "metadata": {
                        "annotations": {
                            ORIGINAL_REPLICAS_ANNOTATION: str(original_replicas),
                            EPISODE_ANNOTATION: self.episode_id,
                        }
                    },
                    "spec": {"replicas": normal_replicas},
                },
            )
        except Exception as exc:
            try:
                self.recover(original_replicas=original_replicas)
            except Exception as rollback_exc:
                raise RuntimeError(f"注入失败且恢复失败：{exc}；恢复错误：{rollback_exc}") from exc
            raise RuntimeError(f"注入失败，已尝试恢复：{exc}") from exc

        return {
            "episode_id": self.episode_id,
            "namespace": self.namespace,
            "original_deployment": self.service,
            "fault_deployment": self.clone_name,
            "original_replicas": original_replicas,
            "normal_replicas": normal_replicas,
            "fault_replicas": 1,
            "node_selector": {"kubernetes.io/hostname": NON_EXISTENT_NODE},
        }

    def verify(self) -> dict[str, Any]:
        original = self._read(self.service)
        clone = self._read(self.clone_name)
        desired_normal = int(original.get("spec", {}).get("replicas", 0))
        ready_normal = int(original.get("status", {}).get("readyReplicas", 0) or 0)
        selector = clone.get("spec", {}).get("template", {}).get("spec", {}).get("nodeSelector", {})
        pod_list = self.core.list_namespaced_pod(
            self.namespace, label_selector=f"{EPISODE_LABEL}={self.episode_hash}"
        )
        pods = [_as_dict(self.core, pod) for pod in pod_list.items]
        unschedulable = []
        for pod in pods:
            conditions = pod.get("status", {}).get("conditions", []) or []
            condition_hit = any(
                item.get("type") == "PodScheduled"
                and item.get("status") == "False"
                and item.get("reason") == "Unschedulable"
                for item in conditions
            )
            unschedulable.append(
                pod.get("status", {}).get("phase") == "Pending" and condition_hit
            )

        checks = {
            "clone_has_one_replica": clone.get("spec", {}).get("replicas") == 1,
            "clone_targets_nonexistent_node": selector.get("kubernetes.io/hostname")
            == NON_EXISTENT_NODE,
            "normal_replicas_ready": ready_normal == desired_normal,
            "fault_pod_exists": len(pods) == 1,
            "fault_pod_unschedulable": len(pods) == 1 and all(unschedulable),
        }
        return {"episode_id": self.episode_id, "passed": all(checks.values()), "checks": checks}

    def recover(self, original_replicas: int | None = None) -> dict[str, Any]:
        original = self._read(self.service)
        annotations = original.get("metadata", {}).get("annotations", {}) or {}
        saved = annotations.get(ORIGINAL_REPLICAS_ANNOTATION)
        if original_replicas is None:
            if saved is None:
                if not self._exists(self.clone_name):
                    return {"episode_id": self.episode_id, "status": "already_recovered"}
                raise RuntimeError("故障 Deployment 存在，但找不到原副本数，拒绝自动恢复")
            original_replicas = int(saved)

        if self._exists(self.clone_name):
            self.apps.delete_namespaced_deployment(self.clone_name, self.namespace)
        self.apps.patch_namespaced_deployment(
            self.service,
            self.namespace,
            {
                "metadata": {
                    "annotations": {
                        ORIGINAL_REPLICAS_ANNOTATION: None,
                        EPISODE_ANNOTATION: None,
                    }
                },
                "spec": {"replicas": original_replicas},
            },
        )
        return {
            "episode_id": self.episode_id,
            "status": "recovered",
            "deleted_fault_deployment": self.clone_name,
            "restored_replicas": original_replicas,
        }

    def wait_for_recovery(self, timeout_s: int = 120, poll_interval_s: float = 2) -> bool:
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            if not self._exists(self.clone_name):
                original = self._read(self.service)
                desired = int(original.get("spec", {}).get("replicas", 0))
                ready = int(original.get("status", {}).get("readyReplicas", 0) or 0)
                if desired > 0 and ready == desired:
                    return True
            time.sleep(poll_interval_s)
        return False


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=DEFAULT_PLAN)
    parser.add_argument("--episode-id", required=True)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--inject", action="store_true")
    action.add_argument("--verify", action="store_true")
    action.add_argument("--recover", action="store_true")
    parser.add_argument("--wait-after-recover", action="store_true")
    args = parser.parse_args()

    try:
        episode = load_episode(args.plan, args.episode_id)
        adapter = TargetTopologyAdapter(episode)
        if args.inject:
            result = adapter.inject()
        elif args.verify:
            result = adapter.verify()
        else:
            result = adapter.recover()
            if args.wait_after_recover:
                result["ready"] = adapter.wait_for_recovery()
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0 if result.get("passed", True) and result.get("ready", True) else 1
    except (OSError, ValueError, RuntimeError, ApiException) as exc:
        print(f"适配器执行失败：{exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
