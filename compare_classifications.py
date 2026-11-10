#!/usr/bin/env python3
"""对比不同智能体划分方式的实验脚本

使用方法:
    python compare_classifications.py --problem-id <problem_id>

示例:
    python compare_classifications.py --problem-id pod_failure_hotel_res-detection-1
"""

import argparse
import asyncio
import json
from datetime import datetime
from pathlib import Path

from aiopslab.multi_agent.experts import CLASSIFICATIONS, load_expert_pool
from aiopslab.multi_agent.team_selection import select_initial_team
from aiopslab.orchestrator import Orchestrator


async def run_diagnosis_with_classification(problem_id: str, classification: str, output_dir: Path):
    """使用指定的划分方式运行诊断"""

    print(f"\n{'='*80}")
    print(f"运行诊断 - 划分方式: {classification}")
    print(f"{'='*80}\n")

    # 创建输出目录
    class_dir = output_dir / classification
    class_dir.mkdir(parents=True, exist_ok=True)

    # 加载专家池
    pool = load_expert_pool(classification=classification)
    print(f"专家池: {pool.classification}")
    print(f"可用角色 ({len(pool.roles)}个): {[r.id for r in pool.roles]}\n")

    # 保存专家池配置
    with open(class_dir / "expert_pool.json", "w", encoding="utf-8") as f:
        json.dump({
            "classification": pool.classification,
            "roles": [{"id": r.id, "description": r.description, "kind": r.kind}
                     for r in pool.roles]
        }, f, ensure_ascii=False, indent=2)

    # TODO: 在这里集成你的多智能体诊断逻辑
    # 示例框架:
    # from aiopslab.multi_agent.diagnosis import run_multi_agent_diagnosis
    # result = await run_multi_agent_diagnosis(
    #     problem=problem,
    #     expert_pool=pool,
    #     max_rounds=3
    # )

    print(f"✓ 结果已保存到: {class_dir}")

    return {
        "classification": classification,
        "pool_size": len(pool.roles),
        "status": "completed"
    }


async def compare_all_classifications(problem_id: str, output_dir: Path):
    """对比所有划分方式"""

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    exp_dir = output_dir / f"comparison_{timestamp}"
    exp_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n实验输出目录: {exp_dir}")
    print(f"问题ID: {problem_id}")
    print(f"\n可用的划分方式: {list(CLASSIFICATIONS.keys())}")

    results = {}

    # 依次测试每种划分方式
    for class_name in CLASSIFICATIONS.keys():
        try:
            result = await run_diagnosis_with_classification(
                problem_id=problem_id,
                classification=class_name,
                output_dir=exp_dir
            )
            results[class_name] = result
        except Exception as e:
            print(f"✗ 错误: {class_name} 失败 - {e}")
            results[class_name] = {"status": "failed", "error": str(e)}

    # 保存对比结果
    summary_path = exp_dir / "summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump({
            "problem_id": problem_id,
            "timestamp": timestamp,
            "results": results
        }, f, ensure_ascii=False, indent=2)

    print(f"\n{'='*80}")
    print("实验完成!")
    print(f"{'='*80}")
    print(f"\n结果摘要已保存到: {summary_path}")

    # 打印结果统计
    print("\n结果统计:")
    for class_name, result in results.items():
        status = result.get("status", "unknown")
        if status == "completed":
            print(f"  ✓ {class_name}: 成功 (专家池大小: {result['pool_size']})")
        else:
            print(f"  ✗ {class_name}: {status}")

    return results


def main():
    parser = argparse.ArgumentParser(
        description="对比不同智能体划分方式的诊断性能",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  # 对比所有划分方式
  python compare_classifications.py --problem-id pod_failure_hotel_res-detection-1

  # 只测试特定划分方式
  python compare_classifications.py --problem-id pod_failure_hotel_res-detection-1 --classification fault_type

  # 指定输出目录
  python compare_classifications.py --problem-id pod_failure_hotel_res-detection-1 --output-dir ./results
        """
    )

    parser.add_argument(
        "--problem-id",
        required=True,
        help="故障场景ID (例如: pod_failure_hotel_res-detection-1)"
    )

    parser.add_argument(
        "--classification",
        choices=list(CLASSIFICATIONS.keys()),
        help="只测试指定的划分方式 (默认测试所有)"
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("./comparison_results"),
        help="输出目录 (默认: ./comparison_results)"
    )

    args = parser.parse_args()

    # 运行对比实验
    if args.classification:
        # 只测试一种划分方式
        asyncio.run(run_diagnosis_with_classification(
            problem_id=args.problem_id,
            classification=args.classification,
            output_dir=args.output_dir
        ))
    else:
        # 测试所有划分方式
        asyncio.run(compare_all_classifications(
            problem_id=args.problem_id,
            output_dir=args.output_dir
        ))


if __name__ == "__main__":
    main()
