#!/usr/bin/env python3
"""Build 36 categorized dual-fault cases and deduplicated single-fault controls."""

from __future__ import annotations

import copy
from collections import Counter
from pathlib import Path
from typing import Any

import yaml


ROOT = Path(__file__).resolve().parents[2]
DUAL_DIR = ROOT / "scenario_augmentation/chaos_workflow"
DUAL_PLAN = DUAL_DIR / "chaos_workflow_plan.yaml"
CONTROL_PLAN = DUAL_DIR / "single_fault_controls_plan.yaml"
CONTROL_DIR = DUAL_DIR / "controls"
EXPANDED_DIR = DUAL_DIR / "expanded"
EXISTING_SINGLE_PLAN = ROOT / "scenario_augmentation/dynamic_single/chaos/chaos_single_plan.yaml"

FAULT_ID_ALIASES = {
    "stress_compose": "cpustress_compose",
    "dns_compose": "dns_compose_text",
    "timeskew_user": "timeskew_user_plus",
}

# C duplicates the independent network + PodChaos structure of A/H; G has a
# high masking risk because ingress-wide delay can hide the local CPU fault.
RETAINED_EPISODE_IDS = {
    "chaos_wf_netdelay_user__podfailure_text--r001",
    "chaos_wf_stress_compose__netloss_hometimeline--r001",
    "chaos_wf_dns_compose__memstress_poststorage--r001",
    "chaos_wf_corrupt_text__containerkill_urlshorten--r001",
    "chaos_wf_duplicate_redis__timeskew_user--r001",
    "chaos_wf_partition_hometimeline__podfailure_uniqueid--r001",
}

CASE_DESIGNS = {
    "chaos_wf_netdelay_user__podfailure_text--r001": {
        "category": "cross_layer_symptom",
        "category_rationale": "应用延迟与文本服务不可用分别指向 Pod 网络命名空间和编排层 Pod 失效。",
        "interaction_relation": "independent_cross_path",
    },
    "chaos_wf_stress_compose__netloss_hometimeline--r001": {
        "category": "competing_hypothesis",
        "category_rationale": "延迟、超时和重试同时支持 CPU 饱和与网络丢包，需要分别取得进程和网络规则证据。",
        "interaction_relation": "independent_cross_path",
    },
    "chaos_wf_dns_compose__memstress_poststorage--r001": {
        "category": "competing_hypothesis",
        "category_rationale": "发帖失败可能来自名称解析或存储内存压力，必须区分错误签名与资源证据。",
        "interaction_relation": "shared_publish_path",
    },
    "chaos_wf_corrupt_text__containerkill_urlshorten--r001": {
        "category": "evidence_chain",
        "category_rationale": "同一文本处理链上需要分别核对报文损坏规则和缩链容器终止事件。",
        "interaction_relation": "shared_text_path",
    },
    "chaos_wf_duplicate_redis__timeskew_user--r001": {
        "category": "evidence_chain",
        "category_rationale": "需要分别沿 Redis 报文路径和用户进程时钟来源闭合两条独立证据链。",
        "interaction_relation": "independent_cross_path",
    },
    "chaos_wf_partition_hometimeline__podfailure_uniqueid--r001": {
        "category": "cross_layer_symptom",
        "category_rationale": "时间线网络分区与 ID 服务 Pod 失效分别需要网络运行时和编排事件证据。",
        "interaction_relation": "independent_cross_path",
    },
}

# Checks are admission requirements, not claims that a live cluster has passed them.
CHECKS = {
    "netdelay_user": ("用户服务调用延迟上升，目标 Pod 仍为 Running。", "user-service Pod 的 tc/netem 延迟规则生效，且 Deployment 配置无异常。", ["traces_topology_expert", "runtime_state_expert"]),
    "podfailure_text": ("text-service 后端不可用，Pod 进入 Failed／Unavailable。", "text-service 的 PodChaos pod-failure 已生效，并有对应 Pod 状态或事件。", ["k8s_events_expert", "runtime_state_expert"]),
    "cpustress_compose": ("compose-post-service 延迟升高且 CPU 采样显著上升。", "compose-post-service 容器存在额外 stress-ng 负载，区别于下游网络故障。", ["metrics_resource_expert", "runtime_state_expert"]),
    "netloss_hometimeline": ("home-timeline-service 调用出现超时或重试。", "目标 Pod 的 netem 丢包规则生效，并与相邻健康服务形成对照。", ["logs_expert", "runtime_state_expert"]),
    "dns_compose_text": ("compose-post-service 日志出现 text-service 名称解析失败。", "调用方 Pod 内解析失败且 DNSChaos 规则生效，目标 Endpoints 可作正常性对照。", ["logs_expert", "runtime_state_expert"]),
    "memstress_poststorage": ("post-storage-service 内存占用升高并伴随处理异常。", "目标容器存在额外内存施压进程及 RSS 增长，区别于数据库连接错误。", ["metrics_resource_expert", "runtime_state_expert"]),
    "corrupt_text": ("文本处理出现错误响应或传输异常。", "text-service Pod 的 netem 报文损坏规则生效，业务进程仍存活。", ["logs_expert", "runtime_state_expert"]),
    "containerkill_urlshorten": ("url-shorten-service 请求失败并伴随容器终止或重启。", "缩链容器终止事件与 PodChaos container-kill 对应，区别于文本报文损坏。", ["k8s_events_expert", "runtime_state_expert"]),
    "duplicate_redis": ("home-timeline-redis 路径出现重复响应、重试或重复报文。", "Redis 目标 Pod 的报文重复规则生效，并排除应用层单纯重试。", ["traces_topology_expert", "runtime_state_expert"]),
    "timeskew_user_plus": ("用户服务日志内嵌时间与采集时间或参考容器墙钟不一致。", "user-service 应用进程时钟相对参考时钟偏移；新 exec 的时钟不能单独作为证据。", ["logs_expert", "runtime_state_expert"]),
    "partition_hometimeline": ("home-timeline-service 到 Redis 的有向路径不可达。", "调用方与对照方探测及两端过滤规则一致，排除 Redis 全局失效。", ["traces_topology_expert", "runtime_state_expert"]),
    "podfailure_uniqueid": ("unique-id-service 无可用后端，Pod 进入 Failed／Unavailable。", "unique-id-service 的 PodChaos pod-failure 已生效，并有对应状态或事件。", ["k8s_events_expert", "runtime_state_expert"]),
}

TICKET_SCOPES = {
    "netdelay_user": "user",
    "podfailure_text": "text",
    "cpustress_compose": "publish",
    "netloss_hometimeline": "timeline",
    "dns_compose_text": "publish",
    "memstress_poststorage": "timeline",
    "corrupt_text": "text",
    "containerkill_urlshorten": "text",
    "duplicate_redis": "timeline",
    "timeskew_user_plus": "user",
    "partition_hometimeline": "timeline",
    "podfailure_uniqueid": "publish",
}

# new fault id -> (base fault id, target component, ticket scope)
FAULT_VARIANTS = {
    "netdelay_text": ("netdelay_user", "text-service", "text"),
    "netdelay_compose": ("netdelay_user", "compose-post-service", "publish"),
    "podfailure_media": ("podfailure_text", "media-frontend", "publish"),
    "podfailure_user": ("podfailure_text", "user-service", "user"),
    "cpustress_user": ("cpustress_compose", "user-service", "user"),
    "cpustress_hometimeline": ("cpustress_compose", "home-timeline-service", "timeline"),
    "netloss_text": ("netloss_hometimeline", "text-service", "text"),
    "netloss_user": ("netloss_hometimeline", "user-service", "user"),
    "dns_user": ("dns_compose_text", "user-service", "user"),
    "dns_hometimeline": ("dns_compose_text", "home-timeline-service", "timeline"),
    "memstress_text": ("memstress_poststorage", "text-service", "text"),
    "memstress_user": ("memstress_poststorage", "user-service", "user"),
    "corrupt_compose": ("corrupt_text", "compose-post-service", "publish"),
    "corrupt_urlshorten": ("corrupt_text", "url-shorten-service", "text"),
    "containerkill_text": ("containerkill_urlshorten", "text-service", "text"),
    "containerkill_usermention": ("containerkill_urlshorten", "user-mention-service", "text"),
    "duplicate_usermemcached": ("duplicate_redis", "user-memcached", "user"),
    "duplicate_poststorage": ("duplicate_redis", "post-storage-service", "timeline"),
    "timeskew_compose": ("timeskew_user_plus", "compose-post-service", "publish"),
    "timeskew_poststorage": ("timeskew_user_plus", "post-storage-service", "timeline"),
    "partition_compose_user": ("partition_hometimeline", "compose-post-service", "user"),
    "partition_socialgraph_redis": ("partition_hometimeline", "social-graph-service", "timeline"),
    "podfailure_urlshorten": ("podfailure_uniqueid", "url-shorten-service", "text"),
    "podfailure_socialgraph": ("podfailure_uniqueid", "social-graph-service", "timeline"),
}

PARTITION_TARGETS = {
    "partition_compose_user": "user-service",
    "partition_socialgraph_redis": "social-graph-redis",
}
DNS_PATTERNS = {
    "dns_user": ["user-mongodb*", "user-memcached*"],
    "dns_hometimeline": ["home-timeline-redis*"],
}

# Ten new scenarios per category. Root mechanisms may repeat, but targets and
# pairings change; every pair must contain two different components.
EXPANDED_PAIRS = [
    *[
        ("cross_layer_symptom", left, right, scope)
        for left, right, scope in [
            ("netdelay_text", "podfailure_media", "text"),
            ("netdelay_compose", "podfailure_user", "publish"),
            ("netloss_text", "podfailure_urlshorten", "text"),
            ("netloss_user", "podfailure_socialgraph", "user"),
            ("partition_compose_user", "podfailure_media", "publish"),
            ("partition_socialgraph_redis", "podfailure_urlshorten", "text"),
            ("corrupt_compose", "containerkill_text", "text"),
            ("corrupt_urlshorten", "containerkill_usermention", "text"),
            ("duplicate_usermemcached", "podfailure_user", "user"),
            ("duplicate_poststorage", "podfailure_socialgraph", "timeline"),
        ]
    ],
    *[
        ("competing_hypothesis", left, right, scope)
        for left, right, scope in [
            ("cpustress_user", "netloss_text", "text"),
            ("cpustress_hometimeline", "netdelay_user", "timeline"),
            ("dns_user", "memstress_text", "user"),
            ("dns_hometimeline", "memstress_poststorage", "timeline"),
            ("memstress_text", "corrupt_urlshorten", "text"),
            ("memstress_user", "netdelay_compose", "publish"),
            ("cpustress_compose", "netloss_text", "publish"),
            ("cpustress_user", "dns_hometimeline", "publish"),
            ("dns_compose_text", "memstress_user", "publish"),
            ("cpustress_hometimeline", "netloss_user", "timeline"),
        ]
    ],
    *[
        ("evidence_chain", left, right, scope)
        for left, right, scope in [
            ("timeskew_compose", "duplicate_redis", "publish"),
            ("timeskew_poststorage", "duplicate_usermemcached", "timeline"),
            ("corrupt_compose", "timeskew_user_plus", "publish"),
            ("corrupt_urlshorten", "timeskew_compose", "text"),
            ("duplicate_poststorage", "containerkill_usermention", "text"),
            ("duplicate_usermemcached", "timeskew_poststorage", "user"),
            ("partition_compose_user", "timeskew_user_plus", "user"),
            ("partition_socialgraph_redis", "containerkill_urlshorten", "text"),
            ("netdelay_text", "timeskew_poststorage", "text"),
            ("netdelay_compose", "duplicate_redis", "publish"),
        ]
    ],
]

TICKETS = {
    "publish": ("调查发帖请求从入口到并行 RPC 的处理过程。", ["nginx-thrift", "compose-post-service", "text-service", "unique-id-service", "user-service", "media-service"]),
    "timeline": ("调查首页时间线的读写链路及其依赖。", ["nginx-thrift", "home-timeline-service", "home-timeline-redis", "social-graph-service", "post-storage-service"]),
    "text": ("调查发帖文本、链接和提及信息的处理链路。", ["compose-post-service", "text-service", "url-shorten-service", "user-mention-service"]),
    "user": ("调查发帖时用户信息查询经过的调用方、服务与存储。", ["compose-post-service", "user-service", "user-mongodb", "user-memcached"]),
}


def _public_ticket(scope: str, components: list[str] | None = None) -> dict[str, Any]:
    intake, services = TICKETS[scope]
    visible_services = set(services) | set(components or [])
    return {
        "protocol": "scoped_observability_v2",
        "intake": intake,
        "reporting_service": services[0],
        "services": sorted(visible_services),
    }


def _load_yaml(path: Path) -> dict[str, Any]:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def _base_roots(retained: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    roots = {}
    for row in retained:
        workflow = _load_yaml(ROOT / row["workflow_yaml"])
        for fault, template_ref in zip(row["faults"], row["templates"], strict=True):
            fault = copy.deepcopy(fault)
            fault["fault_id"] = FAULT_ID_ALIASES.get(fault["fault_id"], fault["fault_id"])
            fault_id = fault["fault_id"]
            actual = next(
                copy.deepcopy(item) for item in workflow["spec"]["templates"]
                if item["name"] == template_ref["name"]
            )
            signature, decisive, roles = CHECKS[fault_id]
            roots[fault_id] = {
                "fault": fault,
                "template_ref": copy.deepcopy(template_ref),
                "template": actual,
                "scope": TICKET_SCOPES[fault_id],
                "checks": (signature, decisive, roles),
            }
    return roots


def _variant_checks(base_id: str, component: str, template: dict[str, Any], roles: list[str]) -> tuple[str, str, list[str]]:
    template_type = template["templateType"]
    if template_type == "NetworkChaos":
        chaos = template["networkChaos"]
        action = chaos["action"]
        symptoms = {
            "delay": "调用延迟上升且 Pod 仍为 Running",
            "loss": "调用出现超时、丢包或重试",
            "corrupt": "传输异常或错误响应且业务进程仍存活",
            "duplicate": "路径出现重复报文、重复响应或重试",
            "partition": "有向调用路径不可达而相邻路径可作对照",
        }
        return (
            f"{component} {symptoms[action]}。",
            f"{component} 目标 Pod 的 NetworkChaos {action} 运行时规则与症状一致，并有健康路径对照。",
            roles,
        )
    if template_type == "PodChaos":
        action = template["podChaos"]["action"]
        symptom = "容器终止或重启" if action == "container-kill" else "Pod 进入 Failed／Unavailable"
        return (
            f"{component} 请求失败并伴随{symptom}。",
            f"{component} 的 PodChaos {action} 与对应 Pod 状态、容器事件或重启记录一致。",
            roles,
        )
    if template_type == "StressChaos":
        stressors = template["stressChaos"]["stressors"]
        resource = "CPU" if "cpu" in stressors else "内存"
        return (
            f"{component} 处理延迟或异常并伴随{resource}占用上升。",
            f"{component} 容器存在额外 stress-ng {resource}负载，并与相邻健康容器形成对照。",
            roles,
        )
    if template_type == "DNSChaos":
        return (
            f"{component} 的依赖调用出现名称解析失败。",
            f"{component} 调用方 Pod 内目标名称解析失败且 DNSChaos 规则生效，目标 Endpoints 可作对照。",
            roles,
        )
    if template_type == "TimeChaos":
        return (
            f"{component} 日志内嵌时间与采集时间或参考容器墙钟不一致。",
            f"{component} 应用进程时钟相对参考时钟偏移；新 exec 的时钟不能单独作为证据。",
            roles,
        )
    raise ValueError(f"不支持的 Chaos 模板：{template_type}")


def _materialize_variants(roots: dict[str, dict[str, Any]]) -> None:
    for fault_id, (base_id, component, scope) in FAULT_VARIANTS.items():
        base = roots[base_id]
        fault = copy.deepcopy(base["fault"])
        fault["fault_id"] = fault_id
        fault["component"]["name"] = component
        template_ref = copy.deepcopy(base["template_ref"])
        template_ref["name"] = fault_id.replace("_", "-")
        template = copy.deepcopy(base["template"])
        template["name"] = template_ref["name"]
        template_type = template["templateType"]
        chaos_key = {
            "NetworkChaos": "networkChaos",
            "PodChaos": "podChaos",
            "StressChaos": "stressChaos",
            "DNSChaos": "dnsChaos",
            "TimeChaos": "timeChaos",
        }[template_type]
        chaos = template[chaos_key]
        chaos["selector"]["labelSelectors"]["app"] = component
        if fault_id in PARTITION_TARGETS:
            chaos["target"]["selector"]["labelSelectors"]["app"] = PARTITION_TARGETS[fault_id]
        if fault_id in DNS_PATTERNS:
            chaos["patterns"] = copy.deepcopy(DNS_PATTERNS[fault_id])
        if template_type == "PodChaos" and chaos.get("action") == "container-kill":
            chaos["containerNames"] = [component]
        roles = base["checks"][2]
        roots[fault_id] = {
            "fault": fault,
            "template_ref": template_ref,
            "template": template,
            "scope": scope,
            "checks": _variant_checks(base_id, component, template, roles),
        }


def _parallel_workflow(index: int, pair_roots: list[dict[str, Any]]) -> dict[str, Any]:
    namespace = pair_roots[0]["fault"]["namespace"]
    children = [root["template_ref"]["name"] for root in pair_roots]
    return {
        "apiVersion": "chaos-mesh.org/v1alpha1",
        "kind": "Workflow",
        "metadata": {"name": f"expanded-case-{index:02d}", "namespace": namespace},
        "spec": {
            "entry": "parallel-faults",
            "templates": [
                {
                    "name": "parallel-faults",
                    "templateType": "Parallel",
                    "deadline": "900s",
                    "children": children,
                },
                *[copy.deepcopy(root["template"]) for root in pair_roots],
            ],
        },
    }


def _category_design(category: str, pair_roots: list[dict[str, Any]]) -> dict[str, str]:
    first, second = (root["fault"] for root in pair_roots)
    names = f"{first['component']['name']} 与 {second['component']['name']}"
    if category == "cross_layer_symptom":
        rationale = (
            f"{names} 分别落在 {first['system_level']} 与 {second['system_level']}，"
            "应用症状需要由运行时机制与编排事件分层解释。"
        )
        relation = "cross_layer_independent"
    elif category == "competing_hypothesis":
        rationale = (
            f"{names} 的故障均可造成延迟、超时或请求失败，必须分别取得资源、网络或解析机制证据，"
            "避免单一症状吞并另一根因。"
        )
        relation = "shared_symptom_space"
    else:
        rationale = (
            f"仅有入口错误不足以闭合诊断，需要沿 {names} 的调用与状态路径分别取得独立证据。"
        )
        relation = "independent_evidence_chains"
    return {"category": category, "category_rationale": rationale, "interaction_relation": relation}


def _expanded_rows(
    retained: list[dict[str, Any]],
    roots: dict[str, dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[Path, dict[str, Any]]]:
    rows = []
    workflows = {}
    workload = copy.deepcopy(retained[0]["workload"])
    primary_problem_id = retained[0]["primary_problem_id"]
    for index, (category, left, right, scope) in enumerate(EXPANDED_PAIRS, start=1):
        pair_roots = [roots[left], roots[right]]
        components = [root["fault"]["component"]["name"] for root in pair_roots]
        assert len(set(components)) == 2
        workflow = _parallel_workflow(index, pair_roots)
        workflow_yaml = f"scenario_augmentation/chaos_workflow/expanded/case_{index:02d}_{left}__{right}.yaml"
        workflows[ROOT / workflow_yaml] = workflow
        row = {
            "episode_id": f"chaos_wf_exp{index:02d}_{left}__{right}--r001",
            "case_id": f"expanded_{index:02d}",
            "repeat": 1,
            "seed": 20261400 + index,
            "primary_problem_id": primary_problem_id,
            "application": "Social Network",
            "transfer_type": "chaos_workflow_expansion",
            "workflow_yaml": workflow_yaml,
            "workflow_name": workflow["metadata"]["name"],
            "templates": [copy.deepcopy(root["template_ref"]) for root in pair_roots],
            "workload": copy.deepcopy(workload),
            "single_fault_controls": [],
            "faults": [copy.deepcopy(root["fault"]) for root in pair_roots],
            "incident_ticket": _public_ticket(scope, components),
            **_category_design(category, pair_roots),
        }
        rows.append(row)
    return rows, workflows


def _control_design(root: dict[str, Any]) -> dict[str, Any]:
    signature, decisive, roles = root["checks"]
    return {
        "competing_hypotheses": [decisive, "应用进程、配置或另一组合故障导致的相似症状"],
        "cross_check_roles": roles,
        "cross_check": signature,
        "decisive_evidence": decisive,
        "recovery": "删除对应单故障 Workflow，并等待应用 Pod 全部就绪。",
    }


def _new_control_workflow(dual_workflow: dict[str, Any], template_name: str, workflow_name: str) -> dict[str, Any]:
    templates = dual_workflow["spec"]["templates"]
    selected = next(copy.deepcopy(item) for item in templates if item["name"] == template_name)
    return {
        "apiVersion": dual_workflow["apiVersion"],
        "kind": "Workflow",
        "metadata": {"name": workflow_name, "namespace": dual_workflow["metadata"]["namespace"]},
        "spec": {"entry": template_name, "templates": [selected]},
    }


def build() -> tuple[dict[str, Any], dict[str, Any], dict[Path, dict[str, Any]]]:
    dual = _load_yaml(DUAL_PLAN)
    existing_plan = _load_yaml(EXISTING_SINGLE_PLAN)
    existing = {row["faults"][0]["fault_id"]: row for row in existing_plan["episodes"]}

    # Always rebuild from the six curated seeds, making repeated runs idempotent.
    retained = [row for row in dual["episodes"] if row["episode_id"] in RETAINED_EPISODE_IDS]
    assert len(retained) == len(RETAINED_EPISODE_IDS)
    assert {row["episode_id"] for row in retained} == RETAINED_EPISODE_IDS
    for row in retained:
        row.update(CASE_DESIGNS[row["episode_id"]])
        for fault in row["faults"]:
            fault["fault_id"] = FAULT_ID_ALIASES.get(fault["fault_id"], fault["fault_id"])

    roots = _base_roots(retained)
    _materialize_variants(roots)
    expanded, workflows = _expanded_rows(retained, roots)
    dual["episodes"] = retained + expanded
    assert len(dual["episodes"]) == 36
    assert Counter(row["category"] for row in dual["episodes"]) == {
        "cross_layer_symptom": 12,
        "competing_hypothesis": 12,
        "evidence_chain": 12,
    }

    controls: dict[str, dict[str, Any]] = {}
    controls_by_fault: dict[str, dict[str, Any]] = {}
    for row in dual["episodes"]:
        control_ids = []
        checks = []
        dual_workflow = workflows.get(ROOT / row["workflow_yaml"])
        if dual_workflow is None:
            dual_workflow = _load_yaml(ROOT / row["workflow_yaml"])
        for fault, template in zip(row["faults"], row["templates"], strict=True):
            fault_id = fault["fault_id"]
            root = roots[fault_id]
            signature, decisive, roles = root["checks"]
            if fault_id in controls_by_fault:
                control = controls_by_fault[fault_id]
            else:
                if fault_id in existing:
                    control = copy.deepcopy(existing[fault_id])
                else:
                    control_id = f"chaos_control_{fault_id}--r001"
                    workflow_name = f"control-{fault_id.replace('_', '-')}"
                    workflow_yaml = f"scenario_augmentation/chaos_workflow/controls/{fault_id}.yaml"
                    control = {
                        "episode_id": control_id,
                        "case_id": fault_id,
                        "repeat": 1,
                        "seed": 20261300 + len(controls),
                        "primary_problem_id": row["primary_problem_id"],
                        "application": "Social Network",
                        "transfer_type": "dual_fault_control",
                        "workflow_yaml": workflow_yaml,
                        "workflow_name": workflow_name,
                        "templates": [copy.deepcopy(template)],
                        "workload": copy.deepcopy(row["workload"]),
                        "single_fault_controls": [],
                        "faults": [copy.deepcopy(fault)],
                        "incident_ticket": _public_ticket(root["scope"], [fault["component"]["name"]]),
                        "dynamic_design": _control_design(root),
                    }
                    workflows[ROOT / workflow_yaml] = _new_control_workflow(
                        dual_workflow, template["name"], workflow_name,
                    )
                control["control_for"] = []
                control["categories"] = []
                control.pop("category", None)
                controls_by_fault[fault_id] = control
                controls[control["episode_id"]] = control
            if row["episode_id"] not in control["control_for"]:
                control["control_for"].append(row["episode_id"])
            if row["category"] not in control["categories"]:
                control["categories"].append(row["category"])
                control["categories"].sort()
            control_id = control["episode_id"]
            control_ids.append(control_id)
            checks.append({
                "fault_id": fault_id,
                "control_episode_id": control_id,
                "observable_signature": signature,
                "decisive_evidence": decisive,
                "required_roles": roles,
                "verification_status": "pending_live_validation",
            })
        assert len(control_ids) == len(set(control_ids)) == 2
        row["single_fault_controls"] = control_ids
        row["observability_checks"] = checks
        row["observability_admission"] = {
            "required": True,
            "status": "pending_live_validation",
            "rule": "两个故障必须分别在组合运行和对应单故障对照中取得决定性证据；共享根因复用同一对照。",
            "main_method_comparison": False,
        }

    generated_controls = [
        row for row in controls.values() if row["transfer_type"] == "dual_fault_control"
    ]
    assert len(controls) == 36
    assert len(generated_controls) == 27
    assert len(workflows) == 57  # 30 dual workflows + 27 single-fault controls
    control_plan = {
        "schema_version": "1.0.0",
        "mode": "chaos_workflow_single_controls",
        "experiment": {
            "name": "chaos_workflow_36_deduplicated_single_fault_controls",
            "seed": 20261300,
            "description": "36个双故障案例涉及36个不同根因；9个对照复用现有定义，27个由Workflow模板生成。仅用于可观察性与交互校验，不作为主对比方法。",
        },
        "execution": {
            "command_template": "venv/bin/python -m paper_experiments.run --method {method} --plan scenario_augmentation/chaos_workflow/single_fault_controls_plan.yaml --episode-id {episode_id} --ablation no_memory --classification observability --max-team-size 3 --max-rounds 4",
            "auto_execute": False,
        },
        "episodes": list(controls.values()),
    }
    dual["experiment"]["description"] = "36个Chaos Mesh Workflow并行双故障：跨层症状、竞争假设、证据链各12例；涉及36个根因并附去重单故障对照。"
    return dual, control_plan, workflows


def main() -> int:
    dual, controls, workflows = build()
    DUAL_PLAN.write_text(yaml.safe_dump(dual, allow_unicode=True, sort_keys=False), encoding="utf-8")
    CONTROL_PLAN.write_text(yaml.safe_dump(controls, allow_unicode=True, sort_keys=False), encoding="utf-8")
    CONTROL_DIR.mkdir(parents=True, exist_ok=True)
    EXPANDED_DIR.mkdir(parents=True, exist_ok=True)
    for path, workflow in workflows.items():
        path.write_text(yaml.safe_dump(workflow, allow_unicode=True, sort_keys=False), encoding="utf-8")
    print(f"Updated {DUAL_PLAN}: 36 categorized dual cases")
    print(f"Wrote {CONTROL_PLAN}: 36 deduplicated controls")
    print("Wrote 30 expanded dual workflows and 27 control workflows; reused 9 existing controls")
    print("Live observability and recovery checks remain pending")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
