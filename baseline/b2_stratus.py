"""Baseline 2 — STRATUS（外部多智能体基线）

论文: "STRATUS: Hierarchical Multi-Agent Framework for Cloud Incident Root Cause Analysis"
公开评测配置覆盖本仓库的全部 13 个 analysis 任务，可直接用于横向对比。

本脚本作用:
  1. 记录 STRATUS 的运行方式和参数配置（见 SETUP 注释）
  2. 提供结果适配器: 将 STRATUS 的输出文件转换为与本仓库 result.md 相同的格式，
     保存到 diagnosis_runs/b2_stratus/<timestamp>/ 以便统一对比。

═══ STRATUS 运行方式 ═══════════════════════════════════════════════════════
# 1. 克隆 STRATUS 仓库（需申请访问权限或等待公开）
#    git clone https://github.com/<stratus-repo>

# 2. 在本仓库的 AIOpsLab 环境中启动 AIOpsLab service
#    SERVICE_HOST=0.0.0.0 SERVICE_PORT=1818 python service.py

# 3. 在 STRATUS 仓库中执行 13 个 analysis 任务
#    python run.py --tasks analysis --aiopslab-url http://localhost:1818

# 4. 将 STRATUS 输出目录路径传给本脚本做结果转换
#    python baseline/b2_stratus.py --results-dir /path/to/stratus/outputs
════════════════════════════════════════════════════════════════════════════

用法:
  python baseline/b2_stratus.py --results-dir /path/to/stratus/results
  python baseline/b2_stratus.py --dry-run       # 只打印 13 个任务列表，不做任何转换
"""

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

sys.path.insert(0, str(Path(__file__).parent.parent))

from aiopslab.paths import RESULTS_DIR
from run_diagnosis import GROUND_TRUTH

# STRATUS 对应本仓库的全部 13 个 analysis 问题
STRATUS_PROBLEMS = sorted(GROUND_TRUTH.keys())


def _adapt_stratus_result(stratus_result: dict, problem_id: str) -> dict:
    """将 STRATUS 单个任务结果转换为本仓库的统一格式。

    STRATUS 输出格式（示例）:
    {
        "problem_id": "...",
        "predicted_component": "user-service",
        "predicted_fault_type": "Misconfiguration",
        "predicted_system_level": "Application",
        "success": true/false,
        "tta_seconds": 123.4,
        "agent_calls": 5,
        "total_tokens": {"input": 10000, "output": 2000}
    }
    """
    gt = GROUND_TRUTH.get(problem_id, {})
    gt_component = gt.get('component', '')
    gt_level = gt.get('system_level', '')
    gt_fault = gt.get('fault_type', '')

    pred_component = stratus_result.get('predicted_component', '')
    pred_level = stratus_result.get('predicted_system_level', '')
    pred_fault = stratus_result.get('predicted_fault_type', '')

    level_hit = pred_level == gt_level
    fault_hit = pred_fault == gt_fault
    comp_hit = pred_component in gt_component or gt_component in pred_component

    # Stratus RCA 得分（与 run_diagnosis.py 中 rca_succ_stratus 计算逻辑一致）
    score = sum([level_hit, fault_hit, comp_hit]) / 3 * 100

    return {
        'baseline': 'b2_stratus',
        'problem_id': problem_id,
        'ground_truth': {'component': gt_component, 'system_level': gt_level, 'fault_type': gt_fault},
        'prediction': {'component': pred_component, 'system_level': pred_level, 'fault_type': pred_fault},
        'level_hit': level_hit,
        'fault_hit': fault_hit,
        'component_hit': comp_hit,
        'rca_succ_stratus': score,
        'success': stratus_result.get('success', False),
        'tta_seconds': stratus_result.get('tta_seconds'),
        'agent_calls': stratus_result.get('agent_calls'),
        'tokens': stratus_result.get('total_tokens', {}),
        'raw': stratus_result,
    }


def convert_results(results_dir: Path, output_root: Path):
    """遍历 STRATUS 输出目录，逐个转换并写入 output_root。"""
    output_root.mkdir(parents=True, exist_ok=True)
    rows = []
    for problem_id in STRATUS_PROBLEMS:
        # STRATUS 通常每个任务输出一个 JSON 文件，文件名为 problem_id.json
        candidates = [
            results_dir / f'{problem_id}.json',
            results_dir / problem_id / 'result.json',
        ]
        src = next((p for p in candidates if p.exists()), None)
        if src is None:
            print(f'[B2 STRATUS] {problem_id}: result file not found, skipping', flush=True)
            rows.append({'problem_id': problem_id, 'error': 'result file not found'})
            continue

        raw = json.loads(src.read_text(encoding='utf-8'))
        adapted = _adapt_stratus_result(raw, problem_id)

        dest = output_root / problem_id
        dest.mkdir(parents=True, exist_ok=True)
        (dest / 'result.json').write_text(json.dumps(adapted, indent=2, ensure_ascii=False))

        rows.append({
            'problem_id': problem_id,
            'success': adapted['success'],
            'rca_succ_stratus': adapted['rca_succ_stratus'],
            'tta_seconds': adapted['tta_seconds'],
        })
        print(f'[B2 STRATUS] {problem_id}: stratus_score={adapted["rca_succ_stratus"]:.1f} '
              f'success={adapted["success"]}', flush=True)

    summary = {
        'baseline': 'b2_stratus',
        'problems': len(rows),
        'completed': sum(1 for r in rows if 'error' not in r),
        'success_rate': sum(1 for r in rows if r.get('success')) / len(rows) if rows else 0,
        'avg_stratus_score': (sum(r.get('rca_succ_stratus', 0) for r in rows if 'error' not in r)
                              / max(1, sum(1 for r in rows if 'error' not in r))),
        'rows': rows,
    }
    (output_root / 'batch_summary.json').write_text(
        json.dumps(summary, indent=2, ensure_ascii=False))
    print(f'\n[B2 STRATUS] Done: {summary["completed"]}/{summary["problems"]} '
          f'success_rate={summary["success_rate"]:.2f} '
          f'avg_stratus={summary["avg_stratus_score"]:.1f} → {output_root}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--results-dir', type=Path,
                        help='STRATUS 输出目录（包含各问题结果 JSON）')
    parser.add_argument('--dry-run', action='store_true',
                        help='仅打印 13 个任务列表，不做结果转换')
    args = parser.parse_args()

    if args.dry_run:
        print('[B2 STRATUS] 13 个 analysis 任务:')
        for pid in STRATUS_PROBLEMS:
            gt = GROUND_TRUTH[pid]
            print(f'  {pid}')
            print(f'    ground truth: {gt.get("component")} · '
                  f'{gt.get("system_level")} + {gt.get("fault_type")}')
        return

    if not args.results_dir:
        parser.error('--results-dir 是必需的（除非使用 --dry-run）')
    if not args.results_dir.exists():
        parser.error(f'目录不存在: {args.results_dir}')

    stamp = datetime.now(ZoneInfo('Asia/Shanghai')).strftime('%Y%m%d_%H%M%S')
    output_root = RESULTS_DIR / 'diagnosis_runs' / 'b2_stratus' / stamp
    convert_results(args.results_dir, output_root)


if __name__ == '__main__':
    main()
