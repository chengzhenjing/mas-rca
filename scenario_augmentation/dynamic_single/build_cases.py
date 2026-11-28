#!/usr/bin/env python3
"""Generate and statically validate the two new 13-case single-fault suites."""

from __future__ import annotations

from collections import Counter
import copy
import json
from pathlib import Path
from typing import Any

import yaml

if __package__:
    from .investigations import PROTOCOL, investigation
else:
    from investigations import PROTOCOL, investigation


ROOT = Path(__file__).resolve().parents[2]
SUITE_ROOT = ROOT / "scenario_augmentation/dynamic_single"
NATIVE_DIR = SUITE_ROOT / "native"
CHAOS_DIR = SUITE_ROOT / "chaos"
NATIVE_PLAN = NATIVE_DIR / "native_mechanism_plan.yaml"
CHAOS_PLAN = CHAOS_DIR / "chaos_single_plan.yaml"
MANIFEST = SUITE_ROOT / "dataset.yaml"
NAMESPACE = "test-social-network"
SEED = 20261127
WORKLOAD = {
    "name": "baseline",
    "implementation": "native",
    "parameters": {
        "generator": "wrk", "rate": 10, "dist": "exp", "connections": 2,
        "threads": 2, "duration_s": "native",
    },
}
PRIMARY = "k8s_target_port-misconfig-analysis-2"
OBSERVABILITY_ROLES = {
    "metrics_resource_expert", "logs_expert", "traces_topology_expert",
    "config_expert", "runtime_state_expert", "k8s_events_expert",
}


def investigation_fields(case_id: str, mechanism: str) -> tuple[dict, dict]:
    public, design = investigation(case_id, mechanism)
    initial = ["logs_expert", "traces_topology_expert"]
    design.update(initial_experts=initial, required_activations=[
        role for role in design["cross_check_roles"] if role not in initial
    ])
    return public, design


MECHANISMS = {
    "misconfig_k8s": {
        "component_kind": "Service",
        "system_level": "Virtualization",
        "fault_type": "Misconfiguration",
        "gap": "service_endpoint_port_mismatch",
        "evidence": "Service targetPort=9999、容器实际监听端口=9090、Endpoints 指向异常组件",
        "recovery": "VirtualizationFaultInjector.recover_misconfig_k8s，将 targetPort 恢复为 9090",
    },
    "scale_pods_to_zero": {
        "component_kind": "Deployment",
        "system_level": "Virtualization",
        "fault_type": "Operation Error",
        "gap": "deployment_replica_zero",
        "evidence": "Deployment desired replicas=0、current replicas=0，且无对应可用 Pod",
        "recovery": "VirtualizationFaultInjector.recover_scale_pods_to_zero，将副本恢复为 1 并等待就绪",
    },
    "assign_to_non_existent_node": {
        "component_kind": "Deployment",
        "system_level": "Virtualization",
        "fault_type": "Dependency Problem",
        "gap": "pending_unschedulable_nodeselector",
        "evidence": "Pod Pending/FailedScheduling，Deployment nodeSelector 指向不存在的 extra-node",
        "recovery": "移除 extra-node nodeSelector、重建 Deployment 并等待副本就绪",
    },
}

# Seven component transfers followed by three paired mechanism transfers.
NATIVE_CASES = [
    ("port_compose", "component_transfer", "misconfig_k8s", "compose-post-service"),
    ("port_hometimeline", "component_transfer", "misconfig_k8s", "home-timeline-service"),
    ("port_uniqueid", "component_transfer", "misconfig_k8s", "unique-id-service"),
    ("port_urlshorten", "component_transfer", "misconfig_k8s", "url-shorten-service"),
    ("port_media", "component_transfer", "misconfig_k8s", "media-service"),
    ("port_socialgraph", "component_transfer", "misconfig_k8s", "social-graph-service"),
    ("port_usermention", "component_transfer", "misconfig_k8s", "user-mention-service"),
    ("scale_compose", "mechanism_transfer", "scale_pods_to_zero", "compose-post-service"),
    ("scale_hometimeline", "mechanism_transfer", "scale_pods_to_zero", "home-timeline-service"),
    ("scale_uniqueid", "mechanism_transfer", "scale_pods_to_zero", "unique-id-service"),
    ("node_compose", "mechanism_transfer", "assign_to_non_existent_node", "compose-post-service"),
    ("node_hometimeline", "mechanism_transfer", "assign_to_non_existent_node", "home-timeline-service"),
    ("node_uniqueid", "mechanism_transfer", "assign_to_non_existent_node", "unique-id-service"),
]

# id, kind, action, component, mechanism parameters, evidence, DNS patterns/target.
CHAOS_CASES = [
    ("netdelay_user", "networkchaos", "delay", "user-service",
     {"delay": {"latency": "100ms", "jitter": "10ms"}},
     "user-service Pod 的 tc/netem 存在 100ms 延迟规则，Pod 与 Deployment 配置无异常", None),
    ("netloss_hometimeline", "networkchaos", "loss", "home-timeline-service",
     {"loss": {"loss": "40"}},
     "home-timeline-service Pod 的 netem 丢包率为 40%，排除应用代码与编排配置", None),
    ("partition_compose_text", "networkchaos", "partition", "compose-post-service",
     {"direction": "to", "target": {"mode": "all", "selector": {
         "namespaces": [NAMESPACE], "labelSelectors": {"app": "text-service"},
     }}},
     "compose-post-service 到 text-service 的单向网络分区生效，双方 Kubernetes 对象配置正常", None),
    ("corrupt_text", "networkchaos", "corrupt", "text-service",
     {"corrupt": {"corrupt": "30"}},
     "text-service Pod 的 netem 报文损坏率为 30%，错误来自网络机制而非业务二进制", None),
    ("duplicate_redis", "networkchaos", "duplicate", "home-timeline-redis",
     {"duplicate": {"duplicate": "30"}},
     "home-timeline-redis Pod 的 netem 报文重复率为 30%，Redis 进程与编排对象保持运行", None),
    ("cpustress_user", "stresschaos", "cpu", "user-service",
     {"stressors": {"cpu": {"workers": 2, "load": 90}}},
     "user-service 容器内 stress-ng CPU workers=2/load=90，资源压力来自 OS 层操作", None),
    ("memstress_poststorage", "stresschaos", "memory", "post-storage-service",
     {"stressors": {"memory": {"workers": 1, "size": "128MB"}}},
     "post-storage-service 容器内 memory workers=1/size=128MB，区别于副本或端口配置", None),
    ("cpustress_compose", "stresschaos", "cpu", "compose-post-service",
     {"stressors": {"cpu": {"workers": 1, "load": 80}}},
     "compose-post-service 容器内 stress-ng CPU workers=1/load=80，Pod 配置未改变", None),
    ("timeskew_user_plus", "timechaos", "time_offset", "user-service",
     {"timeOffset": "1h"},
     "user-service 容器时钟偏移 +1h，应用日志时间异常但控制面对象不是根因", None),
    ("timeskew_uniqueid_minus", "timechaos", "time_offset", "unique-id-service",
     {"timeOffset": "-30m"},
     "unique-id-service 容器时钟偏移 -30m，需与 Virtualization 层配置变更区分", None),
    ("dns_compose_text", "dnschaos", "error", "compose-post-service",
     {"patterns": ["text-service*"]},
     "compose-post-service 对 text-service* 的 DNS 查询被注入 error，网络命名空间机制已生效", None),
    ("dns_user_mongo", "dnschaos", "error", "user-service",
     {"patterns": ["user-mongodb*"]},
     "user-service 对 user-mongodb* 的 DNS 查询失败，MongoDB 本身不是被注入组件", None),
    ("dns_hometimeline_redis", "dnschaos", "error", "home-timeline-service",
     {"patterns": ["home-timeline-redis*"]},
     "home-timeline-service 对 home-timeline-redis* 的 DNS 查询失败，Redis 仅表现为下游症状", None),
]

KIND_TEMPLATE = {
    "networkchaos": ("NetworkChaos", "networkChaos"),
    "stresschaos": ("StressChaos", "stressChaos"),
    "dnschaos": ("DNSChaos", "dnsChaos"),
    "timechaos": ("TimeChaos", "timeChaos"),
}


def native_episodes() -> list[dict[str, Any]]:
    rows = []
    for index, (case_id, transfer, mechanism, component) in enumerate(NATIVE_CASES, 1):
        meta = MECHANISMS[mechanism]
        public, design = investigation_fields(case_id, mechanism)
        rows.append({
            "episode_id": f"native_{case_id}--r001",
            "case_id": case_id,
            "repeat": 1,
            "seed": SEED + index,
            "primary_problem_id": PRIMARY,
            "application": "Social Network",
            "transfer_type": transfer,
            "native_fault": {
                "mechanism": mechanism, "component": component, "settle_seconds": 6,
            },
            "workload": copy.deepcopy(WORKLOAD),
            "faults": [{
                "fault_id": case_id,
                "namespace": NAMESPACE,
                "component": {"kind": meta["component_kind"], "name": component},
                "system_level": meta["system_level"],
                "fault_type": meta["fault_type"],
            }],
            "incident_ticket": public,
            "dynamic_design": {
                **design,
                "trigger_gap": meta["gap"],
                "decisive_evidence": meta["evidence"],
                "recovery": meta["recovery"],
            },
        })
    return rows


def workflow_document(case: tuple) -> tuple[str, str, dict[str, Any]]:
    case_id, kind, action, component, parameters, _, _ = case
    workflow_name = f"single-{case_id.replace('_', '-')}"
    template_name = f"fault-{case_id.replace('_', '-')}"
    template_type, config_key = KIND_TEMPLATE[kind]
    config = {
        "action": action,
        "mode": "all",
        "selector": {
            "namespaces": [NAMESPACE], "labelSelectors": {"app": component},
        },
        **copy.deepcopy(parameters),
    }
    if kind == "stresschaos":
        config.pop("action")
    if kind == "timechaos":
        config.pop("action")
    document = {
        "apiVersion": "chaos-mesh.org/v1alpha1",
        "kind": "Workflow",
        "metadata": {"name": workflow_name, "namespace": NAMESPACE},
        "spec": {
            "entry": "single-fault",
            "templates": [
                {
                    "name": "single-fault", "templateType": "Parallel",
                    "deadline": "900s", "children": [template_name],
                },
                {
                    "name": template_name, "templateType": template_type,
                    "deadline": "900s", config_key: config,
                },
            ],
        },
    }
    return workflow_name, template_name, document


def chaos_episodes() -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    rows = []
    documents = {}
    for index, case in enumerate(CHAOS_CASES, 1):
        case_id, kind, action, component, _, evidence, _ = case
        public, design = investigation_fields(case_id, action)
        workflow_name, template_name, document = workflow_document(case)
        filename = f"{case_id}.yaml"
        documents[filename] = document
        rows.append({
            "episode_id": f"chaos_single_{case_id}--r001",
            "case_id": case_id,
            "repeat": 1,
            "seed": SEED + 100 + index,
            "primary_problem_id": PRIMARY,
            "application": "Social Network",
            "transfer_type": "system_level_transfer",
            "workflow_yaml": f"scenario_augmentation/dynamic_single/chaos/{filename}",
            "workflow_name": workflow_name,
            "templates": [{"name": template_name, "kind": kind}],
            "workload": copy.deepcopy(WORKLOAD),
            "single_fault_controls": [],
            "faults": [{
                "fault_id": case_id,
                "namespace": NAMESPACE,
                "component": {"kind": "Deployment", "name": component},
                "system_level": "Operating System",
                "fault_type": (
                    "Network/Storage Issue" if kind in {"networkchaos", "dnschaos"}
                    else "Operation Error"
                ),
            }],
            "incident_ticket": public,
            "dynamic_design": {
                **design,
                "trigger_gap": f"{kind}_{action}_os_mechanism_disambiguation",
                "decisive_evidence": evidence,
                "symptom_layer": "Application",
                "root_cause_layer": "Operating System",
                "layer_discriminator": (
                    "Chaos CR 只是控制面入口；必须确认 Pod 网络命名空间或容器内的实际机制，"
                    "不得把 NetworkChaos/StressChaos/TimeChaos/DNSChaos 名称直接当成 Virtualization 根因"
                ),
                "recovery": f"kubectl delete workflow {workflow_name} -n {NAMESPACE}，并等待应用 Pod 就绪",
            },
        })
    return rows, documents


def write_yaml(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        yaml.safe_dump(value, allow_unicode=True, sort_keys=False, width=120),
        encoding="utf-8",
    )


def generate() -> None:
    native = {
        "schema_version": "1.0.0",
        "mode": "native_mechanism_single",
        "experiment": {
            "name": "native_component_and_mechanism_transfer",
            "seed": SEED,
            "description": "13 个新单故障：7 个组件转移、6 个机制转移；不复用原始 13 例的组件/机制组合。",
        },
        "execution": {
            "command_template": (
                "venv/bin/python -m paper_experiments.run --method ours "
                "--plan scenario_augmentation/dynamic_single/native/native_mechanism_plan.yaml "
                "--episode-id {episode_id} --ablation no_memory --classification observability --max-team-size 3 --max-rounds 4"
            ),
            "auto_execute": False,
        },
        "episodes": native_episodes(),
    }
    chaos_rows, documents = chaos_episodes()
    chaos = {
        "schema_version": "1.0.0",
        "mode": "chaos_workflow_single",
        "experiment": {
            "name": "chaos_system_level_transfer",
            "seed": SEED,
            "description": "13 个 Chaos Mesh Workflow 单根因层级转移案例。",
        },
        "execution": {
            "command_template": (
                "venv/bin/python -m paper_experiments.run --method ours "
                "--plan scenario_augmentation/dynamic_single/chaos/chaos_single_plan.yaml "
                "--episode-id {episode_id} --ablation no_memory --classification observability --max-team-size 3 --max-rounds 4"
            ),
            "auto_execute": False,
        },
        "episodes": chaos_rows,
    }
    write_yaml(NATIVE_PLAN, native)
    write_yaml(CHAOS_PLAN, chaos)
    for filename, document in documents.items():
        write_yaml(CHAOS_DIR / filename, document)
    write_yaml(MANIFEST, {
        "schema_version": "1.0.0",
        "name": "dynamic_single_fault_suites",
        "auto_execute": False,
        "datasets": {
            "original_aiopslab": {
                "path": "scenario_augmentation/native_only_plan.yaml",
                "base_cases": 13, "episodes": 26, "status": "retained_unchanged",
            },
            "native_component_mechanism_transfer": {
                "path": "scenario_augmentation/dynamic_single/native/native_mechanism_plan.yaml",
                "episodes": 13, "observation_protocol": PROTOCOL, "status": "new",
            },
            "chaos_system_level_transfer": {
                "path": "scenario_augmentation/dynamic_single/chaos/chaos_single_plan.yaml",
                "episodes": 13, "observation_protocol": PROTOCOL, "status": "new",
            },
        },
        "excluded": {
            "legacy_augmentation": "scenario_augmentation/expanded_plan.yaml",
            "legacy_dual_fault": "scenario_augmentation/chaos_workflow/chaos_workflow_plan.yaml",
            "policy": "旧结果仅保留为历史记录，不属于这三套单故障数据集。",
        },
    })


def load_yaml(path: Path) -> dict[str, Any]:
    value = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"{path} 必须是 YAML mapping")
    return value


def validate_common(rows: list[dict[str, Any]], expected_mode: str) -> None:
    if len(rows) != 13:
        raise ValueError(f"{expected_mode} 必须有 13 例，实际为 {len(rows)}")
    ids = [row["episode_id"] for row in rows]
    if len(ids) != len(set(ids)):
        raise ValueError(f"{expected_mode} 存在重复 episode_id")
    for row in rows:
        if len(row.get("faults", [])) != 1:
            raise ValueError(f"{row['episode_id']} 必须恰好一个根因")
        if row["repeat"] != 1 or row["workload"] != WORKLOAD:
            raise ValueError(f"{row['episode_id']} 的轮次或负载不符合单故障基线")
        design = row.get("dynamic_design", {})
        required = {
            "initial_experts", "required_activations", "trigger_gap",
            "decisive_evidence", "recovery",
        }
        if required - design.keys():
            raise ValueError(f"{row['episode_id']} 缺少动态设计字段 {sorted(required - design.keys())}")
        initial = set(design["initial_experts"])
        activations = set(design["required_activations"])
        if initial != {"logs_expert", "traces_topology_expert"}:
            raise ValueError(f"{row['episode_id']} 必须以日志/追踪专家作为初始观测面")
        if not activations or initial & activations:
            raise ValueError(f"{row['episode_id']} 必须包含初始团队之外的补证专家")
        if (initial | activations) - OBSERVABILITY_ROLES:
            raise ValueError(f"{row['episode_id']} 包含未知 observability 专家")
        ticket = row["incident_ticket"]
        if (ticket["protocol"] != PROTOCOL or len(set(ticket["services"])) < 3
                or ticket["reporting_service"] not in ticket["services"]):
            raise ValueError(f"{row['case_id']} lacks a scoped investigation with alternatives")
        if len(set(design["competing_hypotheses"])) != 2 or len(set(design["cross_check_roles"])) < 2:
            raise ValueError(f"{row['case_id']} lacks a differential or independent evidence sources")
        fault = row["faults"][0]
        if fault["component"]["name"] not in ticket["services"]:
            raise ValueError(f"{row['case_id']} root cause is outside the investigation scope")
        if fault["namespace"] != NAMESPACE:
            raise ValueError(f"{row['episode_id']} 命名空间错误")
        if fault["component"].get("namespace", NAMESPACE) != fault["namespace"]:
            raise ValueError(f"{row['episode_id']} 组件命名空间不一致")


def validate_native() -> dict[str, Any]:
    plan = load_yaml(NATIVE_PLAN)
    if plan.get("mode") != "native_mechanism_single":
        raise ValueError("原生计划 mode 错误")
    rows = plan["episodes"]
    validate_common(rows, "native_mechanism_single")
    combinations = set()
    for row in rows:
        fault = row["faults"][0]
        native = row["native_fault"]
        mechanism = native["mechanism"]
        if mechanism not in MECHANISMS:
            raise ValueError(f"{row['episode_id']} 使用未知机制 {mechanism}")
        meta = MECHANISMS[mechanism]
        if native["component"] != fault["component"]["name"]:
            raise ValueError(f"{row['episode_id']} 注入组件与真值不一致")
        for key, expected in (
            ("kind", meta["component_kind"]),
            ("system_level", meta["system_level"]),
            ("fault_type", meta["fault_type"]),
        ):
            actual = fault["component"]["kind"] if key == "kind" else fault[key]
            if actual != expected:
                raise ValueError(f"{row['episode_id']} 的 {key} 真值错误")
        combination = (mechanism, native["component"])
        if combination in combinations:
            raise ValueError(f"重复的原生组件/机制组合：{combination}")
        combinations.add(combination)
    original_pairs = {
        ("misconfig_k8s", "user-service"),
        ("misconfig_k8s", "text-service"),
        ("misconfig_k8s", "post-storage-service"),
        ("scale_pods_to_zero", "user-service"),
        ("assign_to_non_existent_node", "user-service"),
    }
    if combinations & original_pairs:
        raise ValueError("新原生集不得重复原始组件/机制组合")
    mechanisms = Counter(row["native_fault"]["mechanism"] for row in rows)
    transfers = Counter(row["transfer_type"] for row in rows)
    if mechanisms != Counter({"misconfig_k8s": 7, "scale_pods_to_zero": 3, "assign_to_non_existent_node": 3}):
        raise ValueError(f"原生机制覆盖错误：{mechanisms}")
    if transfers != Counter({"component_transfer": 7, "mechanism_transfer": 6}):
        raise ValueError(f"原生转移类型覆盖错误：{transfers}")
    return {"episodes": len(rows), "mechanisms": dict(mechanisms), "transfers": dict(transfers)}


def validate_chaos() -> dict[str, Any]:
    plan = load_yaml(CHAOS_PLAN)
    if plan.get("mode") != "chaos_workflow_single":
        raise ValueError("Chaos 计划 mode 错误")
    rows = plan["episodes"]
    validate_common(rows, "chaos_workflow_single")
    kinds = Counter(row["templates"][0]["kind"] for row in rows)
    if kinds != Counter({"networkchaos": 5, "stresschaos": 3, "timechaos": 2, "dnschaos": 3}):
        raise ValueError(f"Chaos 类型覆盖错误：{kinds}")
    if len({row["workflow_name"] for row in rows}) != 13:
        raise ValueError("Workflow 名称必须唯一")
    if len({row["templates"][0]["name"] for row in rows}) != 13:
        raise ValueError("故障模板名称必须唯一")
    actions = Counter()
    for row in rows:
        if len(row["templates"]) != 1:
            raise ValueError(f"{row['episode_id']} 必须恰好一个故障模板")
        template_ref = row["templates"][0]
        kind = template_ref["kind"]
        if kind not in KIND_TEMPLATE:
            raise ValueError(f"{row['episode_id']} 使用未知 Chaos 类型")
        workflow_path = ROOT / row["workflow_yaml"]
        document = load_yaml(workflow_path)
        if document.get("kind") != "Workflow" or document.get("apiVersion") != "chaos-mesh.org/v1alpha1":
            raise ValueError(f"{workflow_path} 不是 Chaos Mesh Workflow")
        if document["metadata"] != {"name": row["workflow_name"], "namespace": NAMESPACE}:
            raise ValueError(f"{row['episode_id']} Workflow 元数据不一致")
        templates = {item["name"]: item for item in document["spec"]["templates"]}
        entry = templates.get(document["spec"]["entry"])
        if not entry or entry["children"] != [template_ref["name"]]:
            raise ValueError(f"{row['episode_id']} Workflow 入口未指向唯一故障模板")
        template = templates.get(template_ref["name"])
        template_type, config_key = KIND_TEMPLATE[kind]
        if not template or template["templateType"] != template_type:
            raise ValueError(f"{row['episode_id']} 模板类型不一致")
        config = template[config_key]
        fault = row["faults"][0]
        component = fault["component"]["name"]
        if config["selector"] != {
            "namespaces": [NAMESPACE], "labelSelectors": {"app": component},
        }:
            raise ValueError(f"{row['episode_id']} selector 与真值组件不一致")
        expected_type = "Network/Storage Issue" if kind in {"networkchaos", "dnschaos"} else "Operation Error"
        if fault["system_level"] != "Operating System" or fault["fault_type"] != expected_type:
            raise ValueError(f"{row['episode_id']} 的层级真值未按实际 OS 机制标注")
        action = "time_offset" if kind == "timechaos" else next(iter(config["stressors"])) if kind == "stresschaos" else config["action"]
        actions[(kind, action)] += 1
    expected_actions = {
        ("networkchaos", "delay"), ("networkchaos", "loss"),
        ("networkchaos", "partition"), ("networkchaos", "corrupt"),
        ("networkchaos", "duplicate"), ("stresschaos", "cpu"),
        ("stresschaos", "memory"), ("timechaos", "time_offset"), ("dnschaos", "error"),
    }
    if set(actions) != expected_actions:
        raise ValueError(f"Chaos 动作覆盖错误：{sorted(actions)}")
    if actions[("stresschaos", "cpu")] != 2 or actions[("stresschaos", "memory")] != 1:
        raise ValueError("StressChaos 必须包含 2 个 CPU 和 1 个内存案例")
    return {"episodes": len(rows), "kinds": dict(kinds), "workflow_yaml_validated": 13}


def validate_manifest() -> dict[str, Any]:
    manifest = load_yaml(MANIFEST)
    if manifest.get("auto_execute") is not False:
        raise ValueError("数据集清单不得自动触发模型实验")
    original_path = ROOT / manifest["datasets"]["original_aiopslab"]["path"]
    original = load_yaml(original_path)
    if original["summary"]["base_cases"] != 13 or len(original["episodes"]) != 26:
        raise ValueError("原始 AIOpsLab 数据集应为 13 个案例、26 个双观测 episode")
    return {
        "datasets": 3, "original_base_cases": 13,
        "original_episodes": 26, "legacy_excluded": True,
    }


def validate() -> dict[str, Any]:
    return {
        "native": validate_native(),
        "chaos": validate_chaos(),
        "manifest": validate_manifest(),
        "model_runs": 0,
        "live_injections": 0,
    }


def main() -> None:
    generate()
    print(json.dumps(validate(), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
