"""Baseline 1 — AIOpsLab ReAct (单智能体)

论文: Yao et al., "ReAct: Synergizing Reasoning and Acting in Language Models", arXiv 2210.03629
官方实现: clients/react.py (使用 GPTClient，此处改为 GenericOpenAIClient 以支持 qwen/deepseek)

策略: 单个智能体逐步交替输出 Thought / Action，对照多智能体并行诊断的效率和准确率。

输出目录: aiopslab/data/results/diagnosis_runs/b1_react/<timestamp>/

用法:
  source venv/bin/activate
  python baseline/b1_react.py --problem k8s_target_port-misconfig-analysis-1
  python baseline/b1_react.py --problems all --max-steps 20
  python baseline/b1_react.py --problem k8s_target_port-misconfig-analysis-1 --provider deepseek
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
from clients.utils.templates import DOCS
from run_diagnosis import GROUND_TRUTH

RESP_INSTR = """DO NOT REPEAT ACTIONS! Respond with:
Thought: <your thought on the previous output>
Action: <your action>
"""


class ReActAgent:
    """ReAct 单智能体，使用 GenericOpenAIClient 以支持 qwen/deepseek。"""

    MAX_TOKENS = 120_000  # 上下文截断阈值（字符数近似）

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

        system_msg = DOCS.format(
            prob_desc=problem_desc,
            telemetry_apis=stringify(telemetry_apis),
            shell_api=stringify(shell_api),
            submit_api=stringify(submit_api),
        )
        self.history = [
            {'role': 'system', 'content': system_msg},
            {'role': 'user', 'content': instructions},
        ]

    async def get_action(self, observation: str) -> str:
        self.history.append({'role': 'user', 'content': observation + '\n\n' + RESP_INSTR})
        payload = self._trim(self.history)
        t0 = time.monotonic()
        resp = self.client.chat.completions.create(
            model=self.model,
            messages=payload,
            max_tokens=4096,
            temperature=0.2,
            timeout=120,
        )
        self._calls.append({
            'seconds': time.monotonic() - t0,
            'finish_reason': resp.choices[0].finish_reason,
            'usage': resp.usage.model_dump() if resp.usage else {},
        })
        content = resp.choices[0].message.content or ''
        self.history.append({'role': 'assistant', 'content': content})
        return content

    def _trim(self, history: list[dict]) -> list[dict]:
        """简单字符数截断：保留最新若干条，直到总长度不超过阈值。"""
        total, trimmed = 0, []
        for msg in reversed(history):
            total += len(msg.get('content', ''))
            if total > self.MAX_TOKENS and trimmed:
                break
            trimmed.insert(0, msg)
        return trimmed


async def run_problem(problem_id: str, *, agent: ReActAgent, max_steps: int,
                      output_root: Path) -> dict:
    folder = output_root / problem_id
    folder.mkdir(parents=True, exist_ok=True)

    orch = Orchestrator(results_dir=folder)
    orch.register_agent(agent, name='react-baseline')
    t0 = time.monotonic()
    error = None
    try:
        problem_desc, instructions, apis = orch.init_problem(problem_id)
        agent.init_context(problem_desc, instructions, apis)
        await orch.start_problem(max_steps=max_steps)
    except Exception as exc:
        error = f'{type(exc).__name__}: {exc}'
        print(f'[B1 ReAct] {problem_id} ERROR: {error}', flush=True)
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
        'baseline': 'b1_react',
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
    print(f'[B1 ReAct] {problem_id}: success={succ} stratus={stratus} '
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
    output_root = RESULTS_DIR / 'diagnosis_runs' / 'b1_react' / stamp
    output_root.mkdir(parents=True, exist_ok=True)

    print(f'[B1 ReAct] model={model} max_steps={args.max_steps} problems={ids}', flush=True)
    print(f'  output: {output_root}', flush=True)

    rows = []
    for pid in ids:
        agent = ReActAgent(model=model, api_key=api_key, base_url=base_url)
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
        'baseline': 'b1_react', 'model': model, 'max_steps': args.max_steps,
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
