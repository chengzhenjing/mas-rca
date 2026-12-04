"""Parse RCA180 and build the independent, first-row-per-group RCA60 dataset."""

from __future__ import annotations

import copy
import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

import yaml

PACKAGE_DIR = Path(__file__).resolve().parent
WORKSPACE_DIR = PACKAGE_DIR.parents[2]
DEFAULT_SOURCE = WORKSPACE_DIR / "RCA180_简明案例设计.md"
DEFAULT_OUTPUT = PACKAGE_DIR / "generated"
PROTOCOL = "rca60_controlled_v1"
MODE = "rca60_first_row_per_group"
SCHEMA_VERSION = "1.0.0"
APPLICATION = "RCA60 Synthetic Chain"
ALERT = "frontend 的业务请求失败"
EXPECTED_GROUPS = tuple(f"g{number:03d}" for number in range(1, 61))

SPLITS = {
    "## 训练集（108 例）": "train",
    "## 验证集（24 例）": "validation",
    "## 测试集 · 组合泛化（24 例）": "combinatorial_generalization",
    "## 测试集 · 新机制（24 例）": "novel_mechanism",
}
FAULT_DESIGNS = {
    "readiness_probe_failure": "让 payment 进程继续运行，但就绪检查失败，Service 无就绪端点。",
    "business_http_500": "让 payment 收到请求后在业务处理阶段返回 HTTP 500。",
    "service_target_port": "改错 Service/payment 的目标端口，Pod 就绪且继续监听正常端口。",
    "service_selector": "改错 Service/payment 的选择器，使其找不到仍然就绪的 payment Pod。",
    "process_listen_port": "改错 payment 进程的监听端口，Service 继续指向原端口，Pod 保持就绪。",
    "scale_to_zero": "将 Deployment/payment 缩容到 0，目标 Pod 消失。",
}
MECHANISM_BY_DESIGN = {text: key for key, text in FAULT_DESIGNS.items()}
SUPPORTED_MECHANISMS = (*FAULT_DESIGNS, "api_contract_v1_v2")
SYSTEM_LEVELS = {
    # These two mechanisms change application env vars, not Kubernetes probe or
    # business-handler definitions. The Deployment is only the delivery vehicle.
    "readiness_probe_failure": "Application",
    "business_http_500": "Application",
    "service_target_port": "Virtualization",
    "service_selector": "Virtualization",
    "process_listen_port": "Application",
    "scale_to_zero": "Virtualization",
    "api_contract_v1_v2": "Application",
    # Delay rows may be registered as competitors, but are not generated episodes.
    # Chaos Mesh is the injector; tc/netem applies the fault in the Pod network NS.
    "edge_delay": "Operating System",
}
FAULT_TYPES = {
    "readiness_probe_failure": "Misconfiguration",
    "business_http_500": "Misconfiguration",
    "service_target_port": "Misconfiguration",
    "service_selector": "Misconfiguration",
    "process_listen_port": "Misconfiguration",
    "scale_to_zero": "Operation Error",
    "api_contract_v1_v2": "Misconfiguration",
    "edge_delay": "Network/Storage Issue",
}
EVIDENCE_CHAINS = {
    "readiness_probe_failure": [
        "frontend 日志定位 payment 依赖失败",
        "对照 payment Pod 运行状态与 Ready 状态",
        "检查 Service/payment 就绪及未就绪 Endpoints",
        "核对 Deployment/payment readinessProbe 与故障环境变量",
    ],
    "business_http_500": [
        "按 trace ID 定位 frontend → payment 的 HTTP 500",
        "确认 payment Pod  Ready、端口监听和 Endpoints 正常",
        "读取 payment 业务处理阶段错误日志",
        "排除 Service 映射、缩容与契约不匹配",
    ],
    "service_target_port": [
        "按 trace ID 定位 payment 连接失败",
        "确认 payment Pod Ready 且进程仍监听 8080",
        "对照 Service.targetPort、Endpoints 端口和实际监听端口",
        "排除 selector、缩容和业务 HTTP 错误",
    ],
    "service_selector": [
        "按 trace ID 定位 payment 无可用后端",
        "确认 payment Pod Ready 且应用标签保持不变",
        "对照 Service.selector 与 Pod labels",
        "检查 Endpoints 为空并排除缩容及端口错误",
    ],
    "process_listen_port": [
        "按 trace ID 定位 payment 连接失败",
        "确认 payment Pod Ready 且 Service 配置未变化",
        "读取容器实际监听端口",
        "对照 Service.targetPort 与实际监听端口",
    ],
    "scale_to_zero": [
        "按 trace ID 定位 payment 无可用后端",
        "检查 payment Pod 是否不存在",
        "对照 Deployment 期望副本、当前副本和 Endpoints",
        "检查缩放事件并排除 selector 与进程故障",
    ],
    "api_contract_v1_v2": [
        "按 trace ID 定位调用方到 payment 的 HTTP 422",
        "确认 payment Pod、Service、Endpoints 和监听端口正常",
        "对照调用方 v1 请求头与 payment 接受版本",
        "排除业务 HTTP 500 和连接类故障",
    ],
}


def mechanism_for(design: str) -> str:
    if design in MECHANISM_BY_DESIGN:
        return MECHANISM_BY_DESIGN[design]
    if re.fullmatch(r"(frontend|tier-[123]) 仍发 v1，payment 改为只接受 v2，返回 HTTP 422。", design):
        return "api_contract_v1_v2"
    if design.startswith("用 Chaos Mesh 延迟 "):
        return "edge_delay"
    raise ValueError(f"未登记的故障设计：{design}")


def component_for(mechanism: str) -> dict[str, str]:
    kind = "Service" if mechanism in {"service_target_port", "service_selector"} else "Deployment"
    return {"kind": kind, "name": "payment"}


def ground_truth_for(mechanism: str, namespace: str) -> dict[str, Any]:
    if mechanism not in SYSTEM_LEVELS:
        raise ValueError(f"未登记的故障机制：{mechanism}")
    return {
        "component": {"namespace": namespace, **component_for(mechanism)},
        "system_level": SYSTEM_LEVELS[mechanism],
        "fault_type": FAULT_TYPES[mechanism],
    }


def parse_design(source: Path) -> list[dict[str, Any]]:
    """Read all 180 source rows, retaining source order and exact design text."""
    lines = source.read_text(encoding="utf-8").splitlines()
    split = None
    rows: list[dict[str, Any]] = []
    for line_number, line in enumerate(lines, start=1):
        if line in SPLITS:
            split = SPLITS[line]
            continue
        if line.startswith("## "):
            split = None
        if not line.startswith("| rca-"):
            continue
        if split is None:
            raise ValueError(f"第 {line_number} 行案例没有所属划分")
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        if len(cells) != 5:
            raise ValueError(f"第 {line_number} 行应有 5 列，实际为 {len(cells)}")
        case_id, group_id, chain_text, shape, fault_design = cells
        if not re.fullmatch(r"rca-\d{6}", case_id) or group_id not in EXPECTED_GROUPS:
            raise ValueError(f"第 {line_number} 行案例或对照组 ID 无效")
        match = re.fullmatch(r"([0-3]) / ([0-2])", shape)
        if not match:
            raise ValueError(f"第 {line_number} 行拓扑形状无效：{shape}")
        chain = [part.strip() for part in chain_text.split("→")]
        if chain[0] != "frontend" or "payment" not in chain:
            raise ValueError(f"第 {line_number} 行主链无效：{chain_text}")
        expected_tiers = [f"tier-{number}" for number in range(1, len(chain))]
        if chain[1:-1] not in ([],) and chain[1:chain.index("payment")] != expected_tiers[:chain.index("payment") - 1]:
            raise ValueError(f"第 {line_number} 行 tier 命名不连续：{chain_text}")
        if any(name not in {"frontend", "payment", "ledger", "tier-1", "tier-2", "tier-3"} for name in chain):
            raise ValueError(f"第 {line_number} 行包含未知主链组件")
        if len(set(chain)) != len(chain) or ("ledger" in chain and chain[-1] != "ledger"):
            raise ValueError(f"第 {line_number} 行主链重复或 ledger 位置错误")
        mechanism = mechanism_for(fault_design)
        rows.append({
            "case_id": case_id,
            "group_id": group_id,
            "split": split,
            "main_chain": chain,
            "main_chain_text": chain_text,
            "independent_branch_count": int(match.group(1)),
            "background_hop_count": int(match.group(2)),
            "fault_design": fault_design,
            "mechanism": mechanism,
            "source_line": line_number,
        })
    if len(rows) != 180 or len({row["case_id"] for row in rows}) != 180:
        raise ValueError("RCA180 源表必须恰好包含 180 个唯一案例")
    groups = Counter(row["group_id"] for row in rows)
    if set(groups) != set(EXPECTED_GROUPS) or set(groups.values()) != {3}:
        raise ValueError("RCA180 必须包含 g001～g060，且每组恰好 3 例")
    return rows


def topology_for(row: dict[str, Any]) -> dict[str, Any]:
    branches = [f"branch-{number}" for number in range(1, row["independent_branch_count"] + 1)]
    background = [f"background-{number}" for number in range(1, row["background_hop_count"] + 1)]
    edges = [[left, right] for left, right in zip(row["main_chain"], row["main_chain"][1:])]
    edges.extend([["frontend", branch] for branch in branches])
    edges.extend([["frontend", background[0]]] if background else [])
    edges.extend([[left, right] for left, right in zip(background, background[1:])])
    services = list(dict.fromkeys([*row["main_chain"], *branches, *background]))
    return {
        "main_chain": copy.deepcopy(row["main_chain"]),
        "independent_branches": branches,
        "background_chain": background,
        "edges": edges,
        "services": services,
        "payment_position": row["main_chain"].index("payment"),
        "has_ledger": "ledger" in row["main_chain"],
    }


def _competitor(row: dict[str, Any], namespace: str) -> dict[str, Any]:
    return {
        "case_id": row["case_id"],
        "mechanism": row["mechanism"],
        "fault_design": row["fault_design"],
        "source_line": row["source_line"],
        "ground_truth": ground_truth_for(row["mechanism"], namespace),
        "episode_generated": False,
    }


def build_dataset(rows: list[dict[str, Any]], source: Path) -> dict[str, Any]:
    by_group: dict[str, list[dict[str, Any]]] = {group: [] for group in EXPECTED_GROUPS}
    for row in rows:
        by_group[row["group_id"]].append(row)
    episodes = []
    for group_id in EXPECTED_GROUPS:
        group_rows = by_group[group_id]
        selected = group_rows[0]  # Deliberately source-table order, not case-ID order.
        namespace = f"rca60-{group_id}"
        mechanism = selected["mechanism"]
        if mechanism not in SUPPORTED_MECHANISMS:
            raise ValueError(f"{selected['case_id']} 的首行机制尚未实现：{mechanism}")
        truth = ground_truth_for(mechanism, namespace)
        topology = topology_for(selected)
        fault = {
            "fault_id": selected["case_id"],
            "mechanism": mechanism,
            "design": selected["fault_design"],
            "namespace": namespace,
            "component": copy.deepcopy(truth["component"]),
            "system_level": truth["system_level"],
            "fault_type": truth["fault_type"],
        }
        episodes.append({
            "episode_id": selected["case_id"],
            "root_cause_id": selected["case_id"],
            "problem_id": f"rca60-{selected['case_id']}-analysis",
            "group_id": group_id,
            "category": "controlled_competing_root_causes",
            "split": selected["split"],
            "repeat": 1,
            "seed": 20261200 + int(group_id[1:]),
            "application": APPLICATION,
            "namespace": namespace,
            "topology": topology,
            "workload": {
                "name": "shared_frontend_business_requests",
                "implementation": "rca60_continuous_load_generator",
                "entry": "http://frontend:8080/work",
                "rate_per_second": 10,
                "request_timeout_seconds": 2,
                "trace_header": "X-Trace-Id",
                "api_version_header": "X-API-Version: v1",
            },
            "faults": [fault],
            "incident_ticket": {
                "protocol": PROTOCOL,
                "intake": ALERT,
                "reporting_service": "frontend",
                "services": sorted(topology["services"]),
            },
            "competing_hypotheses": [
                _competitor(row, namespace) for row in group_rows[1:]
            ],
            "dynamic_design": {
                "initial_ambiguity": "同一对照组共享入口告警、拓扑和健康旁支；首证据不能直接使用根因标签。",
                "competing_case_ids": [row["case_id"] for row in group_rows[1:]],
                "evidence_chain": EVIDENCE_CHAINS[mechanism],
                "discriminating_views": [
                    "call_chain", "logs", "config", "pods", "endpoints", "listeners", "events",
                ],
                "answer_migration_potential": "连接类、业务类、控制器类及配置类解释需由互补证据逐层排除。",
            },
            "provenance": {
                "source_file": source.name,
                "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
                "source_line": selected["source_line"],
                "source_group_row": 1,
                "selection_rule": "每组严格选择源表第 1 行；不按案例 ID 排序",
                "source_split": selected["split"],
                "group_case_ids_in_source_order": [row["case_id"] for row in group_rows],
                "competitors_registered_not_generated": True,
            },
            "ground_truth": truth,
        })
    return {
        "schema_version": SCHEMA_VERSION,
        "mode": MODE,
        "experiment": {
            "name": "RCA60_first_row_per_control_group",
            "episode_count": 60,
            "control_group_count": 60,
            "selected_fault_mechanisms": list(SUPPORTED_MECHANISMS),
            "unimplemented_source_mechanisms": ["edge_delay"],
            "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
            "source_file": source.name,
            "old_37_case_dependency": False,
        },
        "execution": {
            "generate": "venv/bin/python -m scenario_augmentation.rca60.generate",
            "validate": "venv/bin/python -m scenario_augmentation.rca60.generate --check",
            "image_build": "docker build -t rca60-chain:local scenario_augmentation/rca60/app",
            "kind_image_load": "kind load docker-image rca60-chain:local --name kind",
            "runtime_command": (
                "venv/bin/python -m scenario_augmentation.rca60.runtime "
                "--episode-id {episode_id} {--deploy|--inject|--recover|--delete}"
            ),
            "episode_command": (
                "venv/bin/python -m paper_experiments.run --method {method} "
                "--plan scenario_augmentation/rca60/generated/plan.yaml "
                "--episode-id {episode_id} --ablation no_memory "
                "--classification observability --max-team-size 3 --max-rounds 4"
            ),
            "auto_execute": False,
        },
        "episodes": episodes,
    }


def validate_dataset(plan: dict[str, Any], rows: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    episodes = plan.get("episodes")
    if plan.get("mode") != MODE or not isinstance(episodes, list) or len(episodes) != 60:
        raise ValueError("RCA60 计划必须恰好包含 60 个 episode")
    if len({row.get("episode_id") for row in episodes}) != 60:
        raise ValueError("RCA60 episode_id 必须唯一")
    if len({row.get("namespace") for row in episodes}) != 60:
        raise ValueError("RCA60 每个对照组必须使用独立命名空间")
    if Counter(row.get("group_id") for row in episodes) != Counter(EXPECTED_GROUPS):
        raise ValueError("RCA60 必须覆盖 g001～g060，每组一个 episode")
    expected_splits = {
        "train": 36, "validation": 8,
        "combinatorial_generalization": 8, "novel_mechanism": 8,
    }
    if Counter(row.get("split") for row in episodes) != Counter(expected_splits):
        raise ValueError("RCA60 原集合划分必须保持 36／8／8／8")
    for row in episodes:
        if len(row.get("faults", [])) != 1 or len(row.get("competing_hypotheses", [])) != 2:
            raise ValueError(f"{row.get('episode_id')} 必须为单故障且登记两个竞争解释")
        if row["incident_ticket"].get("protocol") != PROTOCOL:
            raise ValueError(f"{row['episode_id']} 协议错误")
        if row["incident_ticket"].get("intake") != ALERT:
            raise ValueError(f"{row['episode_id']} 入口告警必须统一")
        fault = row["faults"][0]
        expected_truth = ground_truth_for(fault["mechanism"], row["namespace"])
        if (row["ground_truth"] != expected_truth
                or any(fault[key] != expected_truth[key] for key in ("component", "system_level", "fault_type"))):
            raise ValueError(f"{row['episode_id']} 真值、故障与机制标签映射不一致")
        for item in row["competing_hypotheses"]:
            expected = ground_truth_for(item["mechanism"], row["namespace"])
            if item["ground_truth"] != expected:
                raise ValueError(f"{row['episode_id']} 的竞争案例 {item['case_id']} 标签与机制不一致")
        if any(item.get("episode_generated") for item in row["competing_hypotheses"]):
            raise ValueError(f"{row['episode_id']} 不得把竞争解释登记为已生成 episode")
        if row["provenance"].get("source_group_row") != 1:
            raise ValueError(f"{row['episode_id']} 不是组内源表首行")
        if row["faults"][0]["mechanism"] not in SUPPORTED_MECHANISMS:
            raise ValueError(f"{row['episode_id']} 包含未实现机制")
        mechanisms_in_group = {
            row["faults"][0]["mechanism"],
            *(item["mechanism"] for item in row["competing_hypotheses"]),
        }
        if len(mechanisms_in_group) != 3:
            raise ValueError(f"{row['group_id']} 必须提供三种不同的竞争机制")
        design = row.get("dynamic_design", {})
        if len(design.get("evidence_chain", [])) < 4 or not {
            "call_chain", "logs", "config", "pods", "endpoints",
        }.issubset(design.get("discriminating_views", [])):
            raise ValueError(f"{row['episode_id']} 缺少分阶段互补判别证据设计")
    if rows is not None:
        first_by_group = {}
        for source_row in rows:
            first_by_group.setdefault(source_row["group_id"], source_row)
        for row in episodes:
            source_row = first_by_group[row["group_id"]]
            expected = (source_row["case_id"], source_row["fault_design"], source_row["main_chain"])
            actual = (row["episode_id"], row["faults"][0]["design"], row["topology"]["main_chain"])
            if actual != expected or row["split"] != source_row["split"]:
                raise ValueError(f"{row['group_id']} 未忠实保留源表首行")
    mechanisms = Counter(row["faults"][0]["mechanism"] for row in episodes)
    return {
        "episodes": len(episodes),
        "groups": len(EXPECTED_GROUPS),
        "splits": dict(sorted(Counter(row["split"] for row in episodes).items())),
        "mechanisms": dict(sorted(mechanisms.items())),
        "competing_hypotheses_registered": sum(len(row["competing_hypotheses"]) for row in episodes),
        "competing_episodes_generated": 0,
        "control_groups_with_three_distinct_mechanisms": len(episodes),
        "independent_namespaces": len({row["namespace"] for row in episodes}),
        "dynamic_evidence_design_validated": True,
        "real_cluster_injection_validation": "not_run",
    }


def dump_generated(plan: dict[str, Any], output: Path) -> None:
    output.mkdir(parents=True, exist_ok=True)
    (output / "plan.yaml").write_text(
        yaml.safe_dump(plan, allow_unicode=True, sort_keys=False, width=120), encoding="utf-8"
    )
    episodes_dir = output / "episodes"
    episodes_dir.mkdir(exist_ok=True)
    for row in plan["episodes"]:
        (episodes_dir / f"{row['episode_id']}.yaml").write_text(
            yaml.safe_dump(row, allow_unicode=True, sort_keys=False, width=120), encoding="utf-8"
        )
    registry = {
        "mode": MODE,
        "source_sha256": plan["experiment"]["source_sha256"],
        "groups": [
            {
                "group_id": row["group_id"],
                "namespace": row["namespace"],
                "split": row["split"],
                "selected_case_id": row["episode_id"],
                "selected_mechanism": row["faults"][0]["mechanism"],
                "competing_case_ids": [item["case_id"] for item in row["competing_hypotheses"]],
                "manifest": f"manifests/{row['group_id']}.yaml",
            }
            for row in plan["episodes"]
        ],
    }
    (output / "registry.json").write_text(
        json.dumps(registry, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    summary = validate_dataset(plan)
    (output / "validation.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def control_episode(base: dict[str, Any], case_id: str) -> dict[str, Any]:
    """Expand one registered competitor on demand without changing RCA60."""
    selected = next((item for item in base["competing_hypotheses"] if item["case_id"] == case_id), None)
    if selected is None:
        raise ValueError(f"{base['episode_id']} 中没有竞争案例 {case_id}")
    mechanism = selected["mechanism"]
    if mechanism not in SUPPORTED_MECHANISMS:
        raise ValueError(f"{case_id} 的机制尚未实现：{mechanism}")
    row = copy.deepcopy(base)
    truth = copy.deepcopy(selected["ground_truth"])
    original_fault = base["faults"][0]
    base_competitor = {
        "case_id": base["episode_id"],
        "mechanism": original_fault["mechanism"],
        "fault_design": original_fault["design"],
        "source_line": base["provenance"]["source_line"],
        "ground_truth": copy.deepcopy(base["ground_truth"]),
        "episode_generated": True,
    }
    other_competitors = [
        copy.deepcopy(item) for item in base["competing_hypotheses"] if item["case_id"] != case_id
    ]
    row.update({
        "episode_id": case_id,
        "root_cause_id": case_id,
        "problem_id": f"rca60-{case_id}-analysis",
        "execution_mode": "rca60_control_competitor",
        "faults": [{
            "fault_id": case_id,
            "mechanism": mechanism,
            "design": selected["fault_design"],
            "namespace": base["namespace"],
            "component": copy.deepcopy(truth["component"]),
            "system_level": truth["system_level"],
            "fault_type": truth["fault_type"],
        }],
        "competing_hypotheses": [base_competitor, *other_competitors],
        "ground_truth": truth,
    })
    row["dynamic_design"].update({
        "competing_case_ids": [base["episode_id"], *(item["case_id"] for item in other_competitors)],
        "evidence_chain": copy.deepcopy(EVIDENCE_CHAINS[mechanism]),
    })
    row["provenance"].update({
        "source_line": selected["source_line"],
        "source_group_row": base["provenance"]["group_case_ids_in_source_order"].index(case_id) + 1,
        "selection_rule": "按需展开同组竞争解释；RCA60 主数据集仍只包含源表首行",
    })
    return row


def control_episodes(base: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        control_episode(base, item["case_id"])
        for item in base["competing_hypotheses"]
        if item["mechanism"] in SUPPORTED_MECHANISMS
    ]


def load_episode(plan_path: Path, episode_id: str) -> dict[str, Any]:
    plan = yaml.safe_load(plan_path.read_text(encoding="utf-8"))
    if not isinstance(plan, dict) or plan.get("mode") != MODE:
        raise ValueError("计划必须是独立的 rca60_first_row_per_group 模式")
    validate_dataset(plan)
    matches = [row for row in plan.get("episodes", []) if row.get("episode_id") == episode_id]
    if not matches:
        matches = [
            control
            for row in plan["episodes"]
            for control in control_episodes(row)
            if control["episode_id"] == episode_id
        ]
    if len(matches) != 1:
        raise ValueError(f"计划中存在 {len(matches)} 个名为 {episode_id} 的 episode")
    return copy.deepcopy(matches[0])
