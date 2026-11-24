"""Write all 142 split episodes with native/augmented type and augmentation details."""
from collections import Counter
import json
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parent
SPLITS = ROOT / "scenario_augmentation/splits"
OUTPUT = ROOT / "aiopslab_case_splits_ground_truth.md"
SPLITS_ORDER = (("train", "训练集"), ("validation", "验证集"), ("test", "测试集"))


def load_yaml(path):
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def component_name(truth):
    component = truth.get("component")
    return f"{component['kind']}/{component['name']}" if component else "null"


def no_trace_suffix(episode):
    observability = episode["observability"]
    if observability["name"] != "no_trace":
        return ""
    masked = "、".join(f"`{action}`" for action in observability["masked_actions"])
    return f"；观测增强：no_trace，屏蔽 {masked}"


def single_augmentation(episode):
    """Return (native/augmented label, exact augmentation description)."""
    variation = episode["variation"]
    observability = episode["observability"]["name"]
    if variation == "baseline" and observability == "full":
        return "原生", "—（原生故障、原生负载、完整观测）"
    scenario = episode["scenario"]
    if variation == "baseline":
        description = "故障、目标与负载保持原生"
    elif variation == "target:single_replica":
        before = component_name(episode["base_ground_truth"])
        after = component_name(episode["ground_truth"])
        description = f"目标拓扑增强：改为单副本目标，`{before}` → `{after}`"
    elif variation == "target:alternate_service":
        before = component_name(episode["base_ground_truth"])
        after = component_name(episode["ground_truth"])
        description = f"目标替换增强：改用拓扑等价服务，`{before}` → `{after}`"
    elif variation == "workload:steady_high":
        parameters = scenario["workload"]["parameters"]
        description = (
            f"负载增强：steady_high，rate={parameters['rate']}，"
            f"持续 {parameters['duration_s']} s，预热 {parameters['warmup_s']} s（原生 rate=10）"
        )
    elif variation == "workload:burst":
        parameters = scenario["workload"]["parameters"]
        description = (
            f"负载增强：burst，{parameters['background_rate']} → {parameters['peak_rate']} req/s；"
            f"{parameters['ramp_up_s']} s 升压＋{parameters['hold_s']} s 保持＋"
            f"{parameters['ramp_down_s']} s 降压，总时长 {parameters['duration_s']} s"
        )
    elif variation == "timing:delayed":
        parameters = scenario["timing"]["parameters"]
        description = f"时序增强：故障延迟 {parameters['start_delay_s']} s 注入，随后持续有效"
    elif variation == "timing:transient":
        parameters = scenario["timing"]["parameters"]
        description = (
            f"时序增强：延迟 {parameters['start_delay_s']} s 注入，"
            f"仅持续 {parameters['duration_s']} s 后恢复"
        )
    else:
        raise ValueError(f"Unknown augmentation variation: {variation}")
    return "增强", description + no_trace_suffix(episode)


def double_augmentation(episode):
    cases = " ＋ ".join(f"`{fault['case_id']}`" for fault in episode["faults"])
    return "增强", f"双故障组合：{cases}；同一诊断窗口同时有效，共享原生部署与基线负载，完整观测"


def main():
    lines = [
        "# AIOpsLab 案例划分与增强方式",
        "",
        "共 **142 个 episode**。`baseline/r001/full` 标为**原生**；其余故障变体、`no_trace` 变体及双故障组合标为**增强**。",
        "",
        "目标划分比例为 **5:1:4（训练／验证／测试）**。因原生案例、增强变体及双故障连通组均不可拆分，实际数量为 **71／16／55**，即 **50.00%／11.27%／38.73%**。",
        "",
    ]
    seen = set()
    summary = {}
    sections = []
    for split, title in SPLITS_ORDER:
        directory = SPLITS / split
        manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
        single = {row["episode_id"]: row for row in load_yaml(directory / "single_fault_plan.yaml")["episodes"]}
        double = {row["episode_id"]: row for row in load_yaml(directory / "double_fault_plan.yaml")["episodes"]}
        expected = len(manifest["episodes"])
        assert expected == len(single) + len(double) == manifest["total_cases"]
        lines_section = [
            f"## {title}（{expected} 个）",
            "",
            "| 序号 | Episode ID | 原生／增强 | 观测条件 | 增强方式 |",
            "|---:|---|---|---|---|",
        ]
        counts = Counter()
        for index, item in enumerate(manifest["episodes"], 1):
            episode_id = item["episode_id"]
            assert episode_id not in seen, episode_id
            seen.add(episode_id)
            if item["fault_count"] == 1:
                episode = single[episode_id]
                kind, description = single_augmentation(episode)
                observability = episode["observability"]["name"]
                counts["单故障"] += 1
            else:
                episode = double[episode_id]
                kind, description = double_augmentation(episode)
                observability = "full"
                counts["双故障"] += 1
            assert kind in {"原生", "增强"} and description
            counts[kind] += 1
            lines_section.append(f"| {index} | `{episode_id}` | {kind} | {observability} | {description} |")
        lines_section.append("")
        sections.append(lines_section)
        summary[title] = counts

    lines.extend([
        "| 集合 | 原生 | 增强 | 单故障 | 双故障 | 合计 |",
        "|---|---:|---:|---:|---:|---:|",
    ])
    for _, title in SPLITS_ORDER:
        counts = summary[title]
        expected = counts["单故障"] + counts["双故障"]
        lines.append(
            f"| {title} | {counts['原生']} | {counts['增强']} | {counts['单故障']} | "
            f"{counts['双故障']} | {expected} |"
        )
    totals = sum(summary.values(), Counter())
    assert totals["原生"] == 13 and totals["增强"] == 129
    assert totals["单故障"] == 136 and totals["双故障"] == 6
    lines.extend([
        f"| **总计** | **{totals['原生']}** | **{totals['增强']}** | "
        f"**{totals['单故障']}** | **{totals['双故障']}** | **142** |",
        "",
    ])
    for section in sections:
        lines.extend(section)
    assert len(seen) == 142
    OUTPUT.write_text("\n".join(lines), encoding="utf-8")
    print(f"Created {OUTPUT}")
    print(json.dumps({title: dict(counts) for title, counts in summary.items()}, ensure_ascii=False))
    print(f"Validated {len(seen)} unique episodes: native=13, augmented=129")


if __name__ == "__main__":
    main()
