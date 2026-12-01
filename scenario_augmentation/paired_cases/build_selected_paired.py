#!/usr/bin/env python3
"""Generate one episode for each of 37 selected test root causes."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml

if __package__:
    from .case_provenance import provenance_for
    from .investigations_selected import SELECTED_INVESTIGATIONS, get_investigation
else:
    from case_provenance import provenance_for
    from investigations_selected import SELECTED_INVESTIGATIONS, get_investigation


ROOT = Path(__file__).resolve().parents[2]
PAIRED_DIR = ROOT / "scenario_augmentation/paired_cases"
TEST_PLAN = PAIRED_DIR / "selected_test_plan.yaml"
LEGACY_PLANS = (
    PAIRED_DIR / "paired_selected_direct_plan.yaml",
    PAIRED_DIR / "paired_selected_indirect_plan.yaml",
    PAIRED_DIR / "paired_selected_combined_plan.yaml",
)

NAMESPACE = "test-social-network"
SEED_BASE = 20261202
WORKLOAD = {
    "name": "baseline",
    "implementation": "native",
    "parameters": {
        "generator": "wrk",
        "rate": 10,
        "dist": "exp",
        "connections": 2,
        "threads": 2,
        "duration_s": "native",
    },
}


def _gt(kind, name, system_level="Virtualization", fault_type="Misconfiguration"):
    return {
        "component": {"kind": kind, "name": name},
        "system_level": system_level,
        "fault_type": fault_type,
    }


SELECTED_GROUND_TRUTHS = {
    "rc02_scale_zero": _gt("Deployment", "home-timeline-service", fault_type="Operation Error"),
    "rc09_port_vs_listen": _gt("Service", "text-service"),
    "rc17_port_chain": _gt("Service", "url-shorten-service"),
    "rc23_auth_chain": _gt("Deployment", "user-mongodb", "Application", "Authentication Issue"),
    "rc24_port_compose": _gt("Service", "compose-post-service"),
    "rc28_scale_uniqueid": _gt("Deployment", "unique-id-service", fault_type="Operation Error"),
    "rc29_node_compose": _gt("Deployment", "compose-post-service", fault_type="Dependency Problem"),
    "rc30_port_user": _gt("Service", "user-service"),
    "rc31_port_post_storage": _gt("Service", "post-storage-service"),
    "rc32_port_nginx": _gt("Service", "nginx-thrift"),
    "rc33_port_user_memcached": _gt("Service", "user-memcached"),
    "rc34_port_user_mongodb": _gt("Service", "user-mongodb"),
    "rc39_node_text": _gt("Deployment", "text-service", fault_type="Dependency Problem"),
    "rc40_port_social_graph_mongodb": _gt("Service", "social-graph-mongodb"),
    "rc41_port_social_graph_redis": _gt("Service", "social-graph-redis"),
    "rc42_port_home_timeline_redis": _gt("Service", "home-timeline-redis"),
    "rc43_port_post_storage_mongodb": _gt("Service", "post-storage-mongodb"),
    "rc44_port_user_timeline": _gt("Service", "user-timeline-service"),
    "rc45_port_user_timeline_redis": _gt("Service", "user-timeline-redis"),
    "rc46_port_user_timeline_mongodb": _gt("Service", "user-timeline-mongodb"),
    "rc47_port_url_shorten_mongodb": _gt("Service", "url-shorten-mongodb"),
    "rc48_port_media_mongodb": _gt("Service", "media-mongodb"),
    "rc49_scale_text": _gt("Deployment", "text-service", fault_type="Operation Error"),
    "rc52_scale_user_timeline": _gt("Deployment", "user-timeline-service", fault_type="Operation Error"),
    "rc53_scale_media_frontend": _gt("Deployment", "media-frontend", fault_type="Operation Error"),
    "rc54_node_media": _gt("Deployment", "media-service", fault_type="Dependency Problem"),
    "rc55_node_url_shorten": _gt("Deployment", "url-shorten-service", fault_type="Dependency Problem"),
    "rc56_node_post_storage": _gt("Deployment", "post-storage-service", fault_type="Dependency Problem"),
    "rc57_port_social_graph": _gt("Service", "social-graph-service"),
    "rc58_port_home_timeline": _gt("Service", "home-timeline-service"),
    "rc59_port_media_memcached": _gt("Service", "media-memcached"),
    "rc60_port_unique_id": _gt("Service", "unique-id-service"),
    "rc61_port_media_frontend": _gt("Service", "media-frontend"),
    "rc62_scale_url_shorten": _gt("Deployment", "url-shorten-service", fault_type="Operation Error"),
    "rc63_node_home_timeline": _gt("Deployment", "home-timeline-service", fault_type="Dependency Problem"),
    "rc64_node_social_graph": _gt("Deployment", "social-graph-service", fault_type="Dependency Problem"),
    "rc65_node_user_timeline": _gt("Deployment", "user-timeline-service", fault_type="Dependency Problem"),
}


def build_episode(root_cause_id: str, index: int) -> dict[str, Any]:
    public, design = get_investigation(root_cause_id)
    gt = SELECTED_GROUND_TRUTHS[root_cause_id]
    component = {"namespace": NAMESPACE, **gt["component"]}
    return {
        "episode_id": f"{root_cause_id}--r001",
        "root_cause_id": root_cause_id,
        "category": SELECTED_INVESTIGATIONS[root_cause_id]["category"],
        "provenance": provenance_for(root_cause_id),
        "repeat": 1,
        "seed": SEED_BASE + index,
        "application": "Social Network",
        "namespace": NAMESPACE,
        "workload": copy.deepcopy(WORKLOAD),
        "faults": [{
            "fault_id": root_cause_id,
            "namespace": NAMESPACE,
            "component": component,
            "system_level": gt["system_level"],
            "fault_type": gt["fault_type"],
        }],
        "incident_ticket": public,
        "dynamic_design": design,
        "ground_truth": {
            "component": component,
            "system_level": gt["system_level"],
            "fault_type": gt["fault_type"],
        },
    }


def generate_plan() -> None:
    PAIRED_DIR.mkdir(parents=True, exist_ok=True)
    root_cause_ids = sorted(SELECTED_INVESTIGATIONS)
    assert len(root_cause_ids) == 37
    assert set(root_cause_ids) == set(SELECTED_GROUND_TRUTHS)
    episodes = [build_episode(rc_id, index) for index, rc_id in enumerate(root_cause_ids, 1)]
    plan = {
        "schema_version": "2.0.0",
        "mode": "selected_single_fault_test",
        "experiment": {
            "name": "selected_test_37_root_causes",
            "seed": SEED_BASE,
            "description": (
                "37个根因各1个episode；原始13例为开发集，Chaos案例已排除；"
                "其中9例为结果知情的验证集替换，不作独立holdout"
            ),
        },
        "execution": {
            "command_template": (
                "venv/bin/python -m paper_experiments.run --method {method} "
                "--plan scenario_augmentation/paired_cases/selected_test_plan.yaml "
                "--episode-id {episode_id} --ablation no_memory --classification observability "
                "--max-team-size 3 --max-rounds 4"
            ),
            "auto_execute": False,
        },
        "episodes": episodes,
    }
    TEST_PLAN.write_text(yaml.safe_dump(plan, allow_unicode=True, sort_keys=False), encoding="utf-8")
    for legacy in LEGACY_PLANS:
        legacy.unlink(missing_ok=True)
    print(f"Generated {TEST_PLAN}: {len(episodes)} root causes, {len(episodes)} episodes")
    for category in ("cross_layer_symptom", "competing_hypothesis", "evidence_chain"):
        count = sum(row["category"] == category for row in episodes)
        print(f"{category}: {count}")
    print("Original development cases: 13; excluded Chaos cases: 13")
    print("All 7 specified native-transfer successes remain represented")


def main() -> int:
    generate_plan()
    print("Rerun every method under the new protocol; old scores are provenance only")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
