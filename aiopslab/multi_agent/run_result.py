"""Per-incident result in AIOpsLab's native format, plus the fields needed to compare with Stratus.

problem.eval() (native) supplies success / system_level_correct / fault_type_correct / TTA.
Native steps / in_tokens / out_tokens are computed from an agent<->env chat trace that this
multi-agent system does not produce, so they are replaced with API-reported usage and the
definitions are written next to them. Cost is not computed; prices are applied later.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from itertools import zip_longest
from pathlib import Path

from .experts import TeamConfig
from .shared_memory import component_matches

_ROUND = re.compile(r'round(\d+)')

METRIC_DEFINITIONS = {
    'success': 'AIOpsLab native: system_level and fault_type of the submitted top-1 both correct',
    'TTA': 'AIOpsLab native: seconds from diagnosis start to the final round end',
    'steps': 'kubectl queries issued by all experts in all rounds (native: agent actions)',
    'in_tokens': 'API-reported prompt tokens of every LLM call (native: tiktoken over env messages)',
    'out_tokens': 'API-reported completion tokens of every LLM call, reasoning tokens included',
    'rca_succ_stratus': 'Stratus partial credit: (system_level_correct + fault_type_correct) / 2 * 100',
    'component_correct': 'top-1 component namespace/name equals the faulty service; null when unknown',
}


@dataclass
class RoundResult:
    """Everything one diagnosis round produced."""
    round_num: int
    team: TeamConfig
    workspace: dict
    errors: dict = field(default_factory=dict)   # role_id -> error info
    queries: int = 0                              # kubectl queries by all experts
    seconds: float = 0.0

    @property
    def ranked(self) -> list[dict]:
        # Same tie-break as shared_memory.external_confirmation.
        return sorted(self.workspace.get('candidates', {}).values(),
                      key=lambda c: (-(c.get('confidence') or 0), c['id']))

    @property
    def top1(self) -> dict | None:
        ranked = self.ranked
        return ranked[0] if ranked else None

    @property
    def scored(self) -> bool:
        candidates = self.workspace.get('candidates', {})
        return (bool(candidates) and not self.workspace.get('assessment_error')
                and all(c.get('confidence') is not None for c in candidates.values()))


def stage_round(stage: str) -> int | None:
    match = _ROUND.search(stage)
    return int(match.group(1)) if match else None


def usage_totals(records: list[dict]) -> dict:
    return {'llm_calls': len(records),
            'failed_llm_calls': sum(bool(r['error']) for r in records),
            'prompt_tokens': sum(r['prompt_tokens'] for r in records),
            'completion_tokens': sum(r['completion_tokens'] for r in records),
            'reasoning_tokens': sum(r['reasoning_tokens'] for r in records),
            'llm_seconds': round(sum(r['seconds'] for r in records), 1)}


def labels_correct(candidate: dict | None, truth: dict) -> tuple[bool, bool]:
    """Case-insensitive, as AIOpsLab's analysis eval compares labels."""
    if candidate is None:
        return False, False
    same = lambda a, b: a.strip().casefold() == b.strip().casefold()
    return (same(candidate['system_level'], truth['system_level']),
            same(candidate['fault_type'], truth['fault_type']))


def _brief(candidate: dict) -> dict:
    return {k: candidate.get(k) for k in ('component', 'system_level', 'fault_type', 'confidence')}


def extra_results(native: dict, *, truth: dict, rounds: list[RoundResult], decisions: list, usage: list[dict],
                  provider: str, model: str, max_rounds: int) -> dict:
    """Fields merged into the native results dict (overriding native steps/in_tokens/out_tokens)."""
    final = next((r for r in reversed(rounds) if r.scored), None)
    top = final.top1 if final else None
    totals = usage_totals(usage)
    per_round = []
    for result, decision in zip_longest(rounds, decisions):
        if result is None:
            continue
        r_top = result.top1 if result.scored else None
        sl, ft = labels_correct(r_top, truth)
        entry = {'round': result.round_num, 'team': result.team.ids, 'failed_roles': list(result.errors),
                 'candidates': len(result.workspace.get('candidates', {})),
                 'top1': _brief(r_top) if r_top else None,
                 'system_level_correct': sl, 'fault_type_correct': ft,
                 'open_gaps': len(result.workspace.get('gaps', [])),
                 'queries': result.queries, 'seconds': round(result.seconds, 1),
                 'assessment_error': result.workspace.get('assessment_error'),
                 'calibration_error': result.workspace.get('calibration_error'),
                 **usage_totals([u for u in usage if stage_round(u['stage']) == result.round_num])}
        if decision is not None:
            entry['stop_adjust'] = {
                'action': decision.action, 'forced': decision.forced, 'delta_hat': decision.delta_hat,
                'added': [a.role_id for a in decision.adjust_actions if a.op == 'add'],
                'removed': [a.role_id for a in decision.adjust_actions if a.op == 'remove'],
                'reasoning': decision.reasoning}
        per_round.append(entry)
    by_stage: dict[str, list] = {}
    for record in usage:
        by_stage.setdefault(record['stage'], []).append(record)
    last = decisions[-1] if decisions else None
    sl, ft = bool(native.get('system_level_correct')), bool(native.get('fault_type_correct'))
    return {
        'in_tokens': totals['prompt_tokens'],
        'out_tokens': totals['completion_tokens'],
        'steps': sum(r.queries for r in rounds),
        'reasoning_tokens': totals['reasoning_tokens'],
        'llm_calls': totals['llm_calls'],
        'failed_llm_calls': totals['failed_llm_calls'],
        'llm_seconds': totals['llm_seconds'],
        'rca_succ_stratus': (sl + ft) / 2 * 100,
        'component_correct': component_matches(top['component'], truth['component']) if top else False,
        'submitted': {'system_level': top['system_level'], 'fault_type': top['fault_type']} if top else None,
        'top_3_candidates': [_brief(c) for c in final.ranked[:3]] if final else [],
        'ground_truth': truth,
        'rounds': len(rounds),
        'max_rounds': max_rounds,
        'final_round': final.round_num if final else None,
        'stop': None if last is None else {'action': last.action, 'forced': last.forced,
                                           'delta_hat': last.delta_hat, 'reasoning': last.reasoning,
                                           'error': last.error},
        'per_round': per_round,
        'token_usage_by_stage': {stage: usage_totals(records) for stage, records in by_stage.items()},
        'provider': provider,
        'model': model,
        'metric_definitions': METRIC_DEFINITIONS,
    }


# ---------------------------------------------------------------------- markdown

def _mark(value) -> str:
    return '—' if value is None else ('✓' if value is True else '✗' if value is False else str(value))


def _label(c: dict | None) -> str:
    if not c:
        return '—'
    comp = c.get('component') or {}
    return f"{comp.get('kind') or '?'}/{comp.get('name') or '?'} · {c['system_level']} + {c['fault_type']}"


def write_result_md(folder: Path, problem_id: str, results: dict) -> None:
    truth = results['ground_truth']
    lines = [f'# {problem_id}', '',
             '| 指标 | 值 |', '|---|---|',
             f"| success (AIOpsLab) | {_mark(results.get('success'))} |",
             f"| system_level_correct | {_mark(results.get('system_level_correct'))} |",
             f"| fault_type_correct | {_mark(results.get('fault_type_correct'))} |",
             f"| rca_succ_stratus | {results['rca_succ_stratus']} |",
             f"| component_correct | {_mark(results['component_correct'])} |",
             f"| TTA (s) | {round(results.get('TTA') or 0, 1)} |",
             f"| steps (kubectl 查询) | {results['steps']} |",
             f"| rounds | {results['rounds']} / {results['max_rounds']} |",
             f"| in / out / reasoning tokens | {results['in_tokens']} / {results['out_tokens']} / {results['reasoning_tokens']} |",
             f"| LLM calls (failed) | {results['llm_calls']} ({results['failed_llm_calls']}) |", '',
             f"**Ground truth**：{_label(truth)}", '',
             f"**提交答案**：{_label({**results['top_3_candidates'][0]}) if results['top_3_candidates'] else '—'}"
             f"（第 {results['final_round']} 轮）", '',
             '## Top-3 候选', '', '| # | 候选 | 置信度 |', '|---|---|---|']
    lines += [f"| {i} | {_label(c)} | {c['confidence']} |" for i, c in enumerate(results['top_3_candidates'], 1)]
    lines += ['', '## 每轮', '',
              '| 轮 | 团队 | 失败角色 | top-1 | 层级/类型 | 开放缺口 | 查询 | tokens in/out/reasoning | 耗时 s | Stop/Adjust |',
              '|---|---|---|---|---|---|---|---|---|---|']
    for r in results['per_round']:
        sa = r.get('stop_adjust') or {}
        decision = f"{sa.get('action')} Δ̂={sa.get('delta_hat')}" if sa else '—'
        if sa.get('added') or sa.get('removed'):
            decision += f"；+{sa.get('added')} −{sa.get('removed')}"
        lines.append(f"| {r['round']} | {', '.join(r['team'])} | {', '.join(r['failed_roles']) or '—'} | "
                     f"{_label(r['top1'])} | {_mark(r['system_level_correct'])}/{_mark(r['fault_type_correct'])} | "
                     f"{r['open_gaps']} | {r['queries']} | {r['prompt_tokens']}/{r['completion_tokens']}/{r['reasoning_tokens']} | "
                     f"{r['seconds']} | {decision} |")
    stop = results.get('stop') or {}
    lines += ['', f"**结束原因**：{stop.get('reasoning') or '—'}", '',
              '完整过程见 [trace/index.md](trace/index.md)。', '']
    (folder / 'result.md').write_text('\n'.join(lines), encoding='utf-8')


# ---------------------------------------------------------------------- batch

_ROW_KEYS = ('success', 'system_level_correct', 'fault_type_correct', 'rca_succ_stratus', 'component_correct',
             'TTA', 'steps', 'rounds', 'in_tokens', 'out_tokens', 'reasoning_tokens', 'llm_calls')


def batch_row(problem_id: str, results: dict | None = None, error: str | None = None) -> dict:
    row = {'problem_id': problem_id, 'error': error}
    row.update({k: (results or {}).get(k) for k in _ROW_KEYS})
    return row


def write_batch_summary(root: Path, rows: list[dict], config: dict) -> dict:
    done = [r for r in rows if not r['error']]
    mean = lambda key: round(sum(float(r[key] or 0) for r in done) / len(done), 2) if done else None
    total = lambda key: sum(r[key] or 0 for r in done)
    summary = {**config, 'problems': len(rows), 'completed': len(done), 'errors': len(rows) - len(done),
               'success_rate': mean('success'), 'rca_succ_stratus_mean': mean('rca_succ_stratus'),
               'avg_TTA': mean('TTA'), 'avg_steps': mean('steps'), 'avg_rounds': mean('rounds'),
               'total_in_tokens': total('in_tokens'), 'total_out_tokens': total('out_tokens'),
               'total_reasoning_tokens': total('reasoning_tokens'),
               'avg_in_tokens': mean('in_tokens'), 'avg_out_tokens': mean('out_tokens'),
               'rows': rows, 'metric_definitions': METRIC_DEFINITIONS}
    (root / 'batch_summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    lines = ['# Batch summary', '',
             f"模型 `{config.get('model')}` · 最多 {config.get('max_rounds')} 轮 · "
             f"{len(done)}/{len(rows)} 题完成", '',
             '| 指标 | 值 |', '|---|---|',
             f"| Success rate (AIOpsLab) | {summary['success_rate']} |",
             f"| RCA Succ. 均值 (Stratus) | {summary['rca_succ_stratus_mean']} |",
             f"| 平均 TTA (s) | {summary['avg_TTA']} |",
             f"| 平均 steps | {summary['avg_steps']} |",
             f"| 平均轮数 | {summary['avg_rounds']} |",
             f"| 总 tokens in / out / reasoning | {summary['total_in_tokens']} / {summary['total_out_tokens']} / "
             f"{summary['total_reasoning_tokens']} |", '',
             '| 题目 | success | 层级 | 类型 | Stratus | 组件 | TTA s | steps | 轮 | in | out | reasoning | 错误 |',
             '|---|---|---|---|---|---|---|---|---|---|---|---|---|']
    for r in rows:
        link = f"[{r['problem_id']}]({r['problem_id']}/result.md)"
        lines.append(f"| {link} | {_mark(r['success'])} | {_mark(r['system_level_correct'])} | "
                     f"{_mark(r['fault_type_correct'])} | {_mark(r['rca_succ_stratus'])} | {_mark(r['component_correct'])} | "
                     f"{round(r['TTA'], 1) if r['TTA'] is not None else '—'} | {_mark(r['steps'])} | {_mark(r['rounds'])} | "
                     f"{_mark(r['in_tokens'])} | {_mark(r['out_tokens'])} | {_mark(r['reasoning_tokens'])} | "
                     f"{(r['error'] or '').replace('|', '/')[:120]} |")
    (root / 'batch_summary.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    return summary
