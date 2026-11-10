"""Baseline 0 — 消融基线：全部专家 + 所有特性关闭

等价于执行:
  python run_diagnosis.py --team static --no-calibration --no-memory --classification <scheme>

关闭的特性:
  - 共享记忆 (--no-memory)   : 无历史经验，团队选择和校准均使用冷启动先验
  - 置信度校准 (--no-calibration): 评估置信度即为最终置信度
  - 动态团队调整             : 固定使用专家池全部角色，不做 LLM 选择和 Stop/Adjust 招募

输出目录: aiopslab/data/results/diagnosis_runs/b0_ablation/<classification>/<timestamp>/

用法:
  source venv/bin/activate
  python baseline/b0_ablation_all_experts.py --problem k8s_target_port-misconfig-analysis-1
  python baseline/b0_ablation_all_experts.py --problem k8s_target_port-misconfig-analysis-1 --classification fault_type
  python baseline/b0_ablation_all_experts.py --problems all --max-rounds 3
"""

import argparse
import asyncio
import json
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

sys.path.insert(0, str(Path(__file__).parent.parent))

from run_diagnosis import main as _run_diagnosis_main, GROUND_TRUTH, DEFAULT_CLASSIFICATION
from aiopslab.multi_agent.experts import CLASSIFICATIONS
from aiopslab.multi_agent.stop_adjust import TAU
from aiopslab.paths import RESULTS_DIR


async def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument('--problem', help='单个 analysis 问题 ID')
    target.add_argument('--problems', help='逗号分隔的问题 ID，或 "all"')
    parser.add_argument('--provider', choices=['qwen', 'deepseek'], default='qwen')
    parser.add_argument('--max-rounds', type=int, default=5, choices=range(1, 6), metavar='{1..5}')
    parser.add_argument('--classification', choices=list(CLASSIFICATIONS.keys()),
                        default=DEFAULT_CLASSIFICATION,
                        help=f'专家划分方式，默认 {DEFAULT_CLASSIFICATION}')
    args = parser.parse_args()

    ids = ([args.problem] if args.problem
           else sorted(GROUND_TRUTH) if args.problems == 'all'
           else args.problems.split(','))
    unknown = [p for p in ids if p not in GROUND_TRUTH]
    if unknown:
        parser.error(f'不是合法的 analysis 问题: {unknown}')

    stamp = datetime.now(ZoneInfo('Asia/Shanghai')).strftime('%Y%m%d_%H%M%S')
    output_root = RESULTS_DIR / 'diagnosis_runs' / 'b0_ablation' / args.classification / stamp

    print(f'[B0 Ablation] classification={args.classification} provider={args.provider} '
          f'max_rounds={args.max_rounds}', flush=True)
    print(f'  features OFF: memory / calibration / dynamic-team (all experts, every round)', flush=True)
    print(f'  output: {output_root}', flush=True)

    await _run_diagnosis_main(
        provider=args.provider,
        problem_ids=ids,
        max_rounds=args.max_rounds,
        memory_path=None,
        team_mode='static',      # 全部专家，不做 LLM 选择和招募
        calibrate=False,         # 不做记忆校准
        stop_rule='delta',
        tau=TAU,
        use_memory=False,        # 不读写共享记忆
        recruit_targeted=False,
        share_evidence=True,
        classification=args.classification,
        output_root=output_root,
    )


if __name__ == '__main__':
    asyncio.run(main())
