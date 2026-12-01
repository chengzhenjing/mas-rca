"""Execute the selected single-fault plan through the native mechanism adapter."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml

from scenario_augmentation.dynamic_single.native.native_faults import NativeMechanismEpisode


HOST_PROBLEM = "k8s_target_port-misconfig-analysis-2"
PROTOCOL = "selected_single_fault_test_v1"


def mechanism_for(root_cause_id: str, component: str) -> str:
    """Map only explicitly named, executable native mechanisms."""
    if "_port_" in root_cause_id:
        return "misconfig_k8s"
    if "_scale_" in root_cause_id:
        return "scale_pods_to_zero"
    if "_node_" in root_cause_id:
        return "assign_to_non_existent_node"
    if root_cause_id == "rc23_auth_chain":
        return "revoke_auth"
    raise ValueError(f"未定义可执行的原生故障机制：{root_cause_id} ({component})")


def load_episode(plan_path: Path, episode_id: str) -> dict[str, Any]:
    plan = yaml.safe_load(plan_path.read_text(encoding="utf-8"))
    if not isinstance(plan, dict) or plan.get("mode") != "selected_single_fault_test":
        raise ValueError("单故障测试计划必须是 selected_single_fault_test 模式")
    matches = [item for item in plan.get("episodes", []) if item.get("episode_id") == episode_id]
    if len(matches) != 1:
        raise ValueError(f"计划中存在 {len(matches)} 个名为 {episode_id} 的 episode")
    row = copy.deepcopy(matches[0])
    if len(row.get("faults") or []) != 1:
        raise ValueError(f"{episode_id} 必须恰好包含一个故障")
    if (row.get("incident_ticket") or {}).get("protocol") != PROTOCOL:
        raise ValueError(f"{episode_id} 的 incident_ticket 协议不匹配")
    fault = row["faults"][0]
    component = (fault.get("component") or {}).get("name")
    if not component or component != (row.get("ground_truth") or {}).get("component", {}).get("name"):
        raise ValueError(f"{episode_id} 的故障组件与真值不一致")
    mechanism = mechanism_for(row["root_cause_id"], component)
    row.update({
        "primary_problem_id": HOST_PROBLEM,
        "transfer_type": "selected_single_fault_test",
        "native_fault": {
            "mechanism": mechanism,
            "component": component,
            "settle_seconds": 6,
        },
    })
    return row


class SelectedSingleFaultEpisode(NativeMechanismEpisode):
    """A selected test episode with explicit, non-silent mechanism validation."""

    def __init__(self, row: dict[str, Any]):
        if "native_fault" not in row:
            raise ValueError("请通过 selected_single_fault.load_episode 加载测试案例")
        super().__init__(row)
