"""Baseline 4 — AIOpsLab FLASH（工作流基线）

论文: "FLASH: Flow-based Language Agent for SRE Hindsight" (AIOpsLab 官方基线)
官方实现: clients/flash.py（使用 GPTClient，此处改为 GenericOpenAIClient 以支持 qwen/deepseek）

策略: 在每一步工具调用后，HindsightBuilder 子智能体生成一条回顾建议（hindsight），
      主智能体将该建议拼入下一步的输入，以模拟有回顾增强的单智能体诊断工作流。
      对照维度: 每步生成回顾建议的诊断策略 vs 多智能体并行专家。

输出目录: aiopslab/data/results/diagnosis_runs/b4_flash/<timestamp>/

用法:
  source venv/bin/activate
  python baseline/b4_flash.py --problem k8s_target_port-misconfig-analysis-1
  python baseline/b4_flash.py --problems all --max-steps 20
  python baseline/b4_flash.py --problem k8s_target_port-misconfig-analysis-1 --provider deepseek
"""

import argparse
import asyncio
import atexit
import json
import sys
import time
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

sys.path.insert(0, str(Path(__file__).parent.parent))

from dotenv import dotenv_values
from openai import OpenAI

from aiopslab.orchestrator import Orchestrator
from aiopslab.orchestrator.orchestrator import exit_cleanup_fault
from aiopslab.paths import BASE_PARENT_DIR, RESULTS_DIR
from run_diagnosis import GROUND_TRUTH

MAX_TOKENS = 120_000   # 上下文截断阈值（字符数近似）
HINDSIGHT_HISTORY = 5  # HindsightBuilder 只看最近 N 条消息


def _trim(history: list[dict], max_chars: int = MAX_TOKENS) -> list[dict]:
    total, trimmed = 0, []
    for msg in reversed(history):
        total += len(msg.get('content', ''))
        if total > max_chars and trimmed:
            break
        trimmed.insert(0, msg)
    return trimmed


class FlashAgent:
    """FLASH 单智能体：每步调用 HindsightBuilder，将回顾建议拼入下一步输入。"""

    def __init__(self, model: str, api_key: str, base_url: str):
        self.model = model
        self.client = OpenAI(api_key=api_key, base_url=base_url)
        self.history: list[dict] = []
        self._calls: list[dict] = []

    def init_context(self, problem_desc: str, instructions: str, apis: dict[str, str]):
        def _filter(pred):
            return {k: v for k, v in apis.items() if pred(k)}

        shell_api = _filter(lambda k: 'exec_shell' in k)
        submit_api = _filter(lambda k: 'submit' in k)
        telemetry_apis = _filter(lambda k: 'exec_shell' not in k and 'submit' not in k)
        stringify = lambda d: '\n\n'.join(f'{k}\n{v}' for k, v in d.items())

        system_msg = (
            f'Problem Description: {problem_desc}\n\n'
            f'Available Telemetry APIs:\n{stringify(telemetry_apis)}\n\n'
            f'Shell API:\n{stringify(shell_api)}\n\n'
            f'Submit API:\n{stringify(submit_api)}'
        )
        self.history = [
            {'role': 'system', 'content': system_msg},
            {'role': 'user', 'content': instructions},
        ]

    def _llm(self, messages: list[dict], max_tokens: int = 2048) -> str:
        t0 = time.monotonic()
        resp = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            max_tokens=max_tokens,
            temperature=0.2,
            timeout=120,
        )
        self._calls.append({
            'seconds': time.monotonic() - t0,
            'finish_reason': resp.choices[0].finish_reason,
            'usage': resp.usage.model_dump() if resp.usage else {},
        })
        return resp.choices[0].message.content or ''

    def _build_hindsight(self, observation: str) -> str:
        """HindsightBuilder: 根据近期历史生成回顾建议。"""
        recent = self.history[-HINDSIGHT_HISTORY:]
        summary = '\n'.join(
            f'{m["role"]}: {m["content"][:300]}' for m in recent
        )
        prompt = (
            f'You are a helpful assistant determining the next best action.\n\n'
            f'Recent history:\n{summary}\n\n'
            f'Latest environment output:\n{observation[:1000]}\n\n'
            f'1. Should the next action be a submit operation?\n'
            f'2. If not, suggest additional diagnostic steps.\n\n'
            f'Thought: Identify whether submitting is the right next step.\n'
            f'Solution: Provide reasoning and next steps.'
        )
        return self._llm([{'role': 'user', 'content': prompt}], max_tokens=512)

    async def get_action(self, observation: str) -> str:
        # 生成回顾建议
        hindsight = self._build_hindsight(observation)
        combined = (
            f'{observation}\n\nHindsight from Flash agent:\n{hindsight[:1000]}'
            if hindsight else observation
        )
        self.history.append({'role': 'user', 'content': combined})
        payload = _trim(self.history)
        content = self._llm(payload, max_tokens=4096)
        self.history = payload + [{'role': 'assistant', 'content': content}]
        return content


async def run_problem(problem_id: str, *, agent: FlashAgent, max_steps: int,
                      output_root: Path) -> dict:
    folder = output_root / problem_id
    folder.mkdir(parents=True, exist_ok=True)

    orch = Orchestrator(results_dir=folder)
    orch.register_agent(agent, name='flash-baseline')
    t0 = time.monotonic()
    error = None
    try:
        problem_desc, instructions, apis = orch.init_problem(problem_id)
        agent.init_context(problem_desc, instructions, apis)
        await orch.start_problem(max_steps=max_steps)
    except Exception as exc:
        error = f'{type(exc).__name__}: {exc}'
        print(f'[B4 FLASH] {problem_id} ERROR: {error}', flush=True)
    finally:
        try:
            if orch.session and orch.session.problem:
                orch.session.problem.recover_fault()
                atexit.unregister(exit_cleanup_fault)
                orch.session.problem.app.cleanup()
        except Exception as exc:
            print(f'[warn] cleanup failed: {exc}', flush=True)
        if hasattr(orch, 'prometheus'):
            orch.prometheus.teardown()

    results = orch.session.results if orch.session else {}
    metadata = {
        'baseline': 'b4_flash',
        'problem_id': problem_id,
        'model': agent.model,
        'action_backend': 'aiopslab_native',
        'max_steps': max_steps,
        'tta_seconds': time.monotonic() - t0,
        'model_calls': len(agent._calls),
        'calls': agent._calls,
        'results': results,
        'error': error,
    }
    (folder / 'run_metadata.json').write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False))

    succ = results.get('success', False)
    stratus = results.get('rca_succ_stratus', 0.0)
    print(f'[B4 FLASH] {problem_id}: success={succ} stratus={stratus} '
          f'calls={len(agent._calls)} tta={metadata["tta_seconds"]:.0f}s', flush=True)
    return metadata


async def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument('--problem', help='单个 analysis 问题 ID')
    target.add_argument('--problems', help='逗号分隔的问题 ID，或 "all"')
    parser.add_argument('--provider', choices=['qwen', 'deepseek'], default='qwen')
    parser.add_argument('--max-steps', type=int, default=20)
    args = parser.parse_args()

    ids = ([args.problem] if args.problem
           else sorted(GROUND_TRUTH) if args.problems == 'all'
           else args.problems.split(','))
    unknown = [p for p in ids if p not in GROUND_TRUTH]
    if unknown:
        parser.error(f'不是合法的 analysis 问题: {unknown}')

    settings = dotenv_values(BASE_PARENT_DIR / '.env')
    prefix = args.provider.upper()
    api_key = settings[f'{prefix}_API_KEY']
    base_url = settings[f'{prefix}_BASE_URL']
    model = settings[f'{prefix}_MODEL']

    stamp = datetime.now(ZoneInfo('Asia/Shanghai')).strftime('%Y%m%d_%H%M%S')
    output_root = RESULTS_DIR / 'diagnosis_runs' / 'b4_flash' / stamp
    output_root.mkdir(parents=True, exist_ok=True)

    print(f'[B4 FLASH] model={model} max_steps={args.max_steps} problems={ids}', flush=True)
    print(f'  output: {output_root}', flush=True)

    rows = []
    for pid in ids:
        agent = FlashAgent(model=model, api_key=api_key, base_url=base_url)
        try:
            meta = await run_problem(pid, agent=agent, max_steps=args.max_steps,
                                     output_root=output_root)
            rows.append({'problem_id': pid, 'success': meta['results'].get('success'),
                         'stratus': meta['results'].get('rca_succ_stratus', 0.0),
                         'tta': meta['tta_seconds'], 'calls': meta['model_calls'],
                         'error': meta['error']})
        except Exception as exc:
            print(f'{pid} FAILED: {exc}', flush=True)
            rows.append({'problem_id': pid, 'error': str(exc)})

    summary = {
        'baseline': 'b4_flash', 'model': model, 'max_steps': args.max_steps,
        'problems': len(rows),
        'completed': sum(1 for r in rows if not r.get('error')),
        'success_rate': sum(1 for r in rows if r.get('success')) / len(rows) if rows else 0,
        'rows': rows,
    }
    (output_root / 'batch_summary.json').write_text(
        json.dumps(summary, indent=2, ensure_ascii=False))
    print(f'\nDone: {summary["completed"]}/{summary["problems"]} completed, '
          f'success_rate={summary["success_rate"]:.2f} → {output_root}', flush=True)


if __name__ == '__main__':
    asyncio.run(main())
