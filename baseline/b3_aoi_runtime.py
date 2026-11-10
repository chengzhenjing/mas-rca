"""Baseline 3 — AOI Runtime（外部多智能体基线）

论文: "AOI: An Automated Operational Intelligence Framework for Cloud Incident Management"
对照维度: 多轮诊断和上下文管理。采用未经任务专项训练的 Runtime 版本。

本脚本作用:
  1. 记录 AOI Runtime 的运行方式和参数配置（见 SETUP 注释）
  2. 提供结果适配器: 将 AOI Runtime 的输出文件转换为与本仓库 result.md 相同的格式，
     保存到 diagnosis_runs/b3_aoi_runtime/<timestamp>/ 以便统一对比。

═══ AOI Runtime 运行方式 ══════════════════════════════════════════════════
# 1. 克隆 AOI 仓库
#    git clone https://github.com/<aoi-repo>

# 2. 在本仓库的 AIOpsLab 环境中启动 AIOpsLab service
#    SERVICE_HOST=0.0.0.0 SERVICE_PORT=1818 python service.py

# 3. 配置 AOI Runtime（使用 Runtime 版本，不加载任务专项微调权重）
#    cp config.example.yaml config.yaml
#    # 编辑 config.yaml: 设置 aiopslab_url, model, use_finetuned=false

# 4. 运行 13 个 analysis 任务
#    python run_aoi.py --mode runtime --tasks analysis --config config.yaml

# 5. 将 AOI 输出目录路径传给本脚本做结果转换
#    python baseline/b3_aoi_runtime.py --results-dir /path/to/aoi/outputs
════════════════════════════════════════════════════════════════════════════

用法:
  python baseline/b3_aoi_runtime.py --results-dir /path/to/aoi/results
  python baseline/b3_aoi_runtime.py --dry-run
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

AOI_PROBLEMS = sorted(GROUND_TRUTH.keys())


def _adapt_aoi_result(aoi_result: dict, problem_id: str) -> dict:
    """将 AOI Runtime 单个任务结果转换为本仓库的统一格式。

    AOI Runtime 输出格式（示例）:
    {
        "task_id": "...",
        "root_cause": {
            "component": "user-service",
            "fault_type": "Misconfiguration",
            "system_level": "Application"
        },
        "success": true/false,
        "duration": 150.2,
        "rounds": 3,
        "token_usage": {"prompt_tokens": 8000, "completion_tokens": 1500}
    }
    """
    gt = GROUND_TRUTH.get(problem_id, {})
    gt_component = gt.get('component', '')
    gt_level = gt.get('system_level', '')
    gt_fault = gt.get('fault_type', '')

    rc = aoi_result.get('root_cause', {})
    pred_component = rc.get('component', '')
    pred_level = rc.get('system_level', '')
    pred_fault = rc.get('fault_type', '')

    level_hit = pred_level == gt_level
    fault_hit = pred_fault == gt_fault
    comp_hit = pred_component in gt_component or gt_component in pred_component
    score = sum([level_hit, fault_hit, comp_hit]) / 3 * 100

    tokens = aoi_result.get('token_usage', {})
    return {
        'baseline': 'b3_aoi_runtime',
        'problem_id': problem_id,
        'ground_truth': {'component': gt_component, 'system_level': gt_level, 'fault_type': gt_fault},
        'prediction': {'component': pred_component, 'system_level': pred_level, 'fault_type': pred_fault},
        'level_hit': level_hit,
        'fault_hit': fault_hit,
        'component_hit': comp_hit,
        'rca_succ_stratus': score,
        'success': aoi_result.get('success', False),
        'tta_seconds': aoi_result.get('duration'),
        'rounds': aoi_result.get('rounds'),
        'tokens': {
            'input': tokens.get('prompt_tokens', 0),
            'output': tokens.get('completion_tokens', 0),
        },
        'raw': aoi_result,
    }


def convert_results(results_dir: Path, output_root: Path):
    output_root.mkdir(parents=True, exist_ok=True)
    rows = []
    for problem_id in AOI_PROBLEMS:
        candidates = [
            results_dir / f'{problem_id}.json',
            results_dir / problem_id / 'result.json',
            results_dir / problem_id / 'output.json',
        ]
        src = next((p for p in candidates if p.exists()), None)
        if src is None:
            print(f'[B3 AOI] {problem_id}: result file not found, skipping', flush=True)
            rows.append({'problem_id': problem_id, 'error': 'result file not found'})
            continue

        raw = json.loads(src.read_text(encoding='utf-8'))
        adapted = _adapt_aoi_result(raw, problem_id)

        dest = output_root / problem_id
        dest.mkdir(parents=True, exist_ok=True)
        (dest / 'result.json').write_text(json.dumps(adapted, indent=2, ensure_ascii=False))

        rows.append({
            'problem_id': problem_id,
            'success': adapted['success'],
            'rca_succ_stratus': adapted['rca_succ_stratus'],
            'tta_seconds': adapted['tta_seconds'],
            'rounds': adapted['rounds'],
        })
        print(f'[B3 AOI] {problem_id}: stratus_score={adapted["rca_succ_stratus"]:.1f} '
              f'success={adapted["success"]} rounds={adapted["rounds"]}', flush=True)

    summary = {
        'baseline': 'b3_aoi_runtime',
        'problems': len(rows),
        'completed': sum(1 for r in rows if 'error' not in r),
        'success_rate': sum(1 for r in rows if r.get('success')) / len(rows) if rows else 0,
        'avg_stratus_score': (sum(r.get('rca_succ_stratus', 0) for r in rows if 'error' not in r)
                              / max(1, sum(1 for r in rows if 'error' not in r))),
        'rows': rows,
    }
    (output_root / 'batch_summary.json').write_text(
        json.dumps(summary, indent=2, ensure_ascii=False))
    print(f'\n[B3 AOI] Done: {summary["completed"]}/{summary["problems"]} '
          f'success_rate={summary["success_rate"]:.2f} '
          f'avg_stratus={summary["avg_stratus_score"]:.1f} → {output_root}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--results-dir', type=Path,
                        help='AOI Runtime 输出目录（包含各问题结果 JSON）')
    parser.add_argument('--dry-run', action='store_true',
                        help='仅打印 13 个任务列表，不做结果转换')
    args = parser.parse_args()

    if args.dry_run:
        print('[B3 AOI Runtime] 13 个 analysis 任务:')
        for pid in AOI_PROBLEMS:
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
    output_root = RESULTS_DIR / 'diagnosis_runs' / 'b3_aoi_runtime' / stamp
    convert_results(args.results_dir, output_root)


if __name__ == '__main__':
    main()
