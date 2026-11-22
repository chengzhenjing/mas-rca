"""Convert AOI Runtime predictions into per-case and batch joint RCA accuracy.

Author repository: https://github.com/OpenEdgeHQ/aoi
Usage: python baseline/b3_aoi_runtime.py --results-dir /path/to/results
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

AOI_PROBLEMS = sorted(GROUND_TRUTH)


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
    result = adapt_result("aoi", "b3_aoi_runtime", aoi_result, problem_id)
    raw = result["raw"]
    tokens = raw.get("token_usage") or {}
    return {
        **result,
        "tta_seconds": raw.get("duration"),
        "rounds": raw.get("rounds"),
        "tokens": {"input": tokens.get("prompt_tokens", 0), "output": tokens.get("completion_tokens", 0)},
    }


def convert_results(results_dir: Path, output_root: Path):
    convert_batch(results_dir, output_root, AOI_PROBLEMS, "b3_aoi_runtime",
                  _adapt_aoi_result, ("result.json", "output.json"))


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
            print(f'    ground truth: {gt.get("faulty_service")} · '
                  f'{gt.get("system_level")} + {gt.get("fault_type")}')
        return

    if not args.results_dir:
        parser.error('--results-dir 是必需的（除非使用 --dry-run）')
    if not args.results_dir.is_dir():
        parser.error(f'目录不存在: {args.results_dir}')

    stamp = datetime.now(ZoneInfo('Asia/Shanghai')).strftime('%Y%m%d_%H%M%S_%f')
    output_root = RESULTS_DIR / 'diagnosis_runs' / 'b3_aoi_runtime' / stamp
    convert_results(args.results_dir, output_root)


if __name__ == '__main__':
    main()
