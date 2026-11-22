"""Convert STRATUS predictions into per-case and batch joint RCA accuracy.

Author repository: https://github.com/xlab-uiuc/stratus
Usage: python baseline/b2_stratus.py --results-dir /path/to/results
"""

import argparse
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

sys.path.insert(0, str(Path(__file__).parent.parent))

from aiopslab.paths import RESULTS_DIR
from baseline.external_rca import adapt_result, convert_batch
from paper_experiments.common import GROUND_TRUTH

STRATUS_PROBLEMS = sorted(GROUND_TRUTH)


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
    result = adapt_result("stratus", "b2_stratus", stratus_result, problem_id)
    raw = result["raw"]
    return {
        **result,
        "tta_seconds": raw.get("tta_seconds"),
        "agent_calls": raw.get("agent_calls"),
        "tokens": raw.get("total_tokens") or {},
    }


def convert_results(results_dir: Path, output_root: Path):
    convert_batch(results_dir, output_root, STRATUS_PROBLEMS, "b2_stratus",
                  _adapt_stratus_result, ("result.json",))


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
            print(f'    ground truth: {gt.get("faulty_service")} · '
                  f'{gt.get("system_level")} + {gt.get("fault_type")}')
        return

    if not args.results_dir:
        parser.error('--results-dir 是必需的（除非使用 --dry-run）')
    if not args.results_dir.is_dir():
        parser.error(f'目录不存在: {args.results_dir}')

    stamp = datetime.now(ZoneInfo('Asia/Shanghai')).strftime('%Y%m%d_%H%M%S_%f')
    output_root = RESULTS_DIR / 'diagnosis_runs' / 'b2_stratus' / stamp
    convert_results(args.results_dir, output_root)


if __name__ == '__main__':
    main()
