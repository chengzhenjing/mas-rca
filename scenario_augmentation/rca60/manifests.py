"""Deterministic Kubernetes manifests for the isolated RCA60 control groups."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

DEFAULT_IMAGE = "rca60-chain:local"
PORT = 8080


def _metadata(name: str, namespace: str, group_id: str) -> dict[str, Any]:
    return {
        "name": name,
        "namespace": namespace,
        "labels": {"app": name, "rca60.aiopslab.io/group": group_id},
    }


def _service(name: str, namespace: str, group_id: str) -> dict[str, Any]:
    return {
        "apiVersion": "v1",
        "kind": "Service",
        "metadata": _metadata(name, namespace, group_id),
        "spec": {
            "selector": {"app": name},
            "ports": [{"name": "http", "port": PORT, "targetPort": PORT, "protocol": "TCP"}],
        },
    }


def _deployment(
    name: str,
    namespace: str,
    group_id: str,
    topology: dict[str, Any],
    image: str,
) -> dict[str, Any]:
    edges = topology["edges"]
    next_hops = [right for left, right in edges if left == name]
    if name == "frontend":
        main_next = topology["main_chain"][1]
        independent = topology["independent_branches"]
        background = topology["background_chain"][:1]
    else:
        main_next = next_hops[0] if next_hops else None
        independent = []
        background = []
    env = [
        {"name": "SERVICE_NAME", "value": name},
        {"name": "PORT", "value": str(PORT)},
        {"name": "MAIN_NEXT", "value": f"http://{main_next}:{PORT}/work" if main_next else ""},
        {"name": "INDEPENDENT_NEXTS", "value": ",".join(f"http://{item}:{PORT}/work" for item in independent)},
        {"name": "BACKGROUND_NEXT", "value": f"http://{background[0]}:{PORT}/work" if background else ""},
        {"name": "RCA_FORCE_NOT_READY", "value": "0"},
        {"name": "RCA_BUSINESS_ERROR", "value": "0"},
        {"name": "RCA_ACCEPT_VERSION", "value": "v1"},
        {"name": "RCA_LOAD_TARGET", "value": ""},
        {"name": "RCA_LOAD_INTERVAL_MS", "value": "100"},
    ]
    return {
        "apiVersion": "apps/v1",
        "kind": "Deployment",
        "metadata": _metadata(name, namespace, group_id),
        "spec": {
            "replicas": 1,
            "revisionHistoryLimit": 2,
            "strategy": {"type": "Recreate"},
            "selector": {"matchLabels": {"app": name}},
            "template": {
                "metadata": {
                    "labels": {"app": name, "rca60.aiopslab.io/group": group_id},
                    "annotations": {
                        "prometheus.io/scrape": "true",
                        "prometheus.io/path": "/metrics",
                        "prometheus.io/port": str(PORT),
                    },
                },
                "spec": {
                    "containers": [{
                        "name": "chain",
                        "image": image,
                        "imagePullPolicy": "IfNotPresent",
                        "ports": [{"name": "http", "containerPort": PORT, "protocol": "TCP"}],
                        "env": env,
                        "resources": {
                            "requests": {"cpu": "10m", "memory": "24Mi"},
                            "limits": {"cpu": "200m", "memory": "96Mi"},
                        },
                        "readinessProbe": {
                            "httpGet": {"path": "/ready", "port": PORT},
                            "initialDelaySeconds": 1,
                            "periodSeconds": 1,
                            "timeoutSeconds": 1,
                            "failureThreshold": 3,
                        },
                        "livenessProbe": {
                            "httpGet": {"path": "/healthz", "port": PORT},
                            "initialDelaySeconds": 1,
                            "periodSeconds": 5,
                            "timeoutSeconds": 1,
                            "failureThreshold": 3,
                        },
                    }],
                },
            },
        },
    }


def _load_generator(namespace: str, group_id: str, image: str) -> dict[str, Any]:
    deployment = _deployment(
        "load-generator", namespace, group_id,
        {"edges": [], "main_chain": ["load-generator"], "independent_branches": [], "background_chain": []},
        image,
    )
    env = deployment["spec"]["template"]["spec"]["containers"][0]["env"]
    for item in env:
        if item["name"] == "RCA_LOAD_TARGET":
            item["value"] = f"http://frontend:{PORT}/work"
    return deployment


def manifest_for_episode(row: dict[str, Any], image: str = DEFAULT_IMAGE) -> list[dict[str, Any]]:
    namespace = row["namespace"]
    group_id = row["group_id"]
    resources: list[dict[str, Any]] = [{
        "apiVersion": "v1",
        "kind": "Namespace",
        "metadata": {
            "name": namespace,
            "labels": {"rca60.aiopslab.io/group": group_id, "app.kubernetes.io/name": "rca60"},
        },
    }]
    for service in row["topology"]["services"]:
        resources.append(_deployment(service, namespace, group_id, row["topology"], image))
        resources.append(_service(service, namespace, group_id))
    resources.append(_load_generator(namespace, group_id, image))
    return resources


def dump_manifests(plan: dict[str, Any], output: Path, image: str = DEFAULT_IMAGE) -> None:
    manifests = output / "manifests"
    manifests.mkdir(parents=True, exist_ok=True)
    for row in plan["episodes"]:
        resources = manifest_for_episode(row, image)
        text = yaml.safe_dump_all(resources, allow_unicode=True, sort_keys=False, width=120)
        (manifests / f"{row['group_id']}.yaml").write_text(text, encoding="utf-8")


def validate_manifest(resources: list[dict[str, Any]], row: dict[str, Any]) -> None:
    deployments = {item["metadata"]["name"]: item for item in resources if item["kind"] == "Deployment"}
    services = {item["metadata"]["name"]: item for item in resources if item["kind"] == "Service"}
    expected = set(row["topology"]["services"])
    if set(services) != expected or set(deployments) != expected | {"load-generator"}:
        raise ValueError(f"{row['group_id']} manifest 组件集合与拓扑不一致")
    for name in expected:
        deployment = deployments[name]
        service = services[name]
        if deployment["metadata"]["namespace"] != row["namespace"] or service["metadata"]["namespace"] != row["namespace"]:
            raise ValueError(f"{row['group_id']} 命名空间不一致")
        if deployment["spec"]["strategy"]["type"] != "Recreate":
            raise ValueError(f"{row['group_id']} 必须使用 Recreate 保证就绪故障生效")
        if service["spec"]["selector"] != {"app": name}:
            raise ValueError(f"{row['group_id']} Service selector 基线错误")
        labels = deployment["spec"]["template"]["metadata"]["labels"]
        if service["spec"]["selector"].items() > labels.items():
            raise ValueError(f"{row['group_id']} Service 无法选中 Pod")
        if service["spec"]["ports"][0]["targetPort"] != PORT:
            raise ValueError(f"{row['group_id']} Service targetPort 基线错误")
    if deployments["load-generator"]["spec"]["template"]["spec"]["containers"][0]["env"][-2]["value"] != f"http://frontend:{PORT}/work":
        raise ValueError(f"{row['group_id']} 负载入口错误")
