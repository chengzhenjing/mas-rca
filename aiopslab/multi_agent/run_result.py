"""Per-incident result in AIOpsLab's native format, plus the fields needed to compare with Stratus.

problem.eval() (native) supplies success / system_level_correct / fault_type_correct / TTA.
Native steps / in_tokens / out_tokens are computed from an agent<->env chat trace that this
multi-agent system does not produce, so they are replaced with API-reported usage and the
definitions are written next to them. Cost is not computed; prices are applied later.
"""

from __future__ import annotations

import json
import re
import shlex
from dataclasses import dataclass, field
from html import escape
from itertools import zip_longest
from pathlib import Path

from .experts import TeamConfig
from .shared_memory import component_matches

_ROUND = re.compile(r'round(\d+)')

METRIC_DEFINITIONS = {
    'success': 'AIOpsLab native: system_level and fault_type of the submitted top-1 both correct',
    'TTA': 'AIOpsLab native: seconds from diagnosis session start to end',
    'steps': 'Recorded expert tool invocations, including failed attempts and excluding gap probes (native: agent actions)',
    'in_tokens': 'API-reported prompt tokens of traced diagnosis calls (native: tiktoken over env messages)',
    'out_tokens': 'API-reported completion tokens of traced diagnosis calls, reasoning tokens included',
    'llm_calls': 'Traced model client calls during diagnosis, including application-level retries',
    'failed_llm_calls': 'Traced model client calls that raised an exception after any SDK retries',
    'expert_output_validation_failures': 'Expert-round submissions rejected during diagnosis output parsing or validation',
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
    started_at: str | None = None                 # ISO time the round began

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
                 'expert_output_validation_failures': sum(
                     error.get('stage') == 'output_validation' for error in result.errors.values()),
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
                'reasoning': decision.reasoning, 'delta_detail': decision.delta_detail,
                'gaps': decision.gaps, 'error': decision.error}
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
        'expert_output_validation_failures': sum(r['expert_output_validation_failures'] for r in per_round),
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
    labels = f"{c['system_level']} + {c['fault_type']}"
    comp = c.get('component')
    return f"{comp['kind']}/{comp['name']} · {labels}" if comp else labels


def prepare_report_data(folder: Path, results: dict) -> dict:
    """Extract the run summary and bounded evidence excerpts for the report."""
    per_round = []
    for r in results['per_round']:
        ws_path = folder / f"round{r['round']}_workspace_final.json"
        ws = json.loads(ws_path.read_text(encoding='utf-8')) if ws_path.exists() else {}

        # Evidence: observed only, up to 8
        observed = [e for e in ws.get('evidence', {}).values() if e['kind'] == 'observed'][:8]
        evidence = []
        for e in observed:
            src = e.get('source_ref') or {}
            val = e.get('value')
            if isinstance(val, dict):
                val = val.get('message') or val.get('reason') or val
            obs = str(val)
            evidence.append({
                'id': e['id'][-8:],
                'source_kind': src.get('kind'),
                'source_detail': src.get('reason') or src.get('metric_name') or src.get('type'),
                'observation': obs[:200],
                'cited_by_candidates': len(e.get('reports', []))
            })

        # Gaps: up to 5
        gaps = []
        for g in ws.get('gaps', [])[:5]:
            ben = g.get('beneficiary') or {}
            gaps.append({
                'candidate_id': g.get('candidate_id', '')[-8:],
                'beneficiary': ben.get('candidate'),
                'direction': ben.get('direction'),
                'missing_observation': g.get('missing_observation', ''),
                'kubectl_query': shlex.join(g.get('args', [])),
                'expected_benefit': ben.get('reason', ''),
                'compare_with': g.get('compare_with'),
            })

        per_round.append({
            'round': r['round'],
            'team': r['team'],
            'failed_roles': r['failed_roles'],
            'top1': r['top1'],
            'system_level_correct': r['system_level_correct'],
            'fault_type_correct': r['fault_type_correct'],
            'candidates_count': r['candidates'],
            'open_gaps_count': r['open_gaps'],
            'queries': r['queries'],
            'seconds': r['seconds'],
            'tokens': {'in': r['prompt_tokens'], 'out': r['completion_tokens'], 'reasoning': r['reasoning_tokens']},
            'llm_calls': r['llm_calls'],
            'failed_llm_calls': r.get('failed_llm_calls'),
            'expert_output_validation_failures': r.get('expert_output_validation_failures'),
            'evidence': evidence,
            'gaps': gaps,
            'stop_adjust': r.get('stop_adjust'),
        })

    return {
        'problem_id': folder.parent.name,
        'repeat': folder.name,
        'metrics': {
            'success': results.get('success'),
            'system_level_correct': results.get('system_level_correct'),
            'fault_type_correct': results.get('fault_type_correct'),
            'rca_succ_stratus': results['rca_succ_stratus'],
            'component_correct': results['component_correct'],
            'TTA': round(results['TTA'], 1) if results.get('TTA') is not None else None,
            'steps': results['steps'],
            'rounds': f"{results['rounds']} / {results['max_rounds']}",
            'tokens': f"{results['in_tokens']} in / {results['out_tokens']} out / {results['reasoning_tokens']} reasoning",
            'llm_calls': results['llm_calls'],
            'failed_llm_calls': results.get('failed_llm_calls'),
            'expert_output_validation_failures': results.get('expert_output_validation_failures'),
        },
        'ground_truth': {
            'component': results['ground_truth'].get('component'),
            'system_level': results['ground_truth']['system_level'],
            'fault_type': results['ground_truth']['fault_type'],
        },
        'submission': results.get('submitted'),
        'final_round': results.get('final_round'),
        'top3_candidates': results['top_3_candidates'][:3],
        'per_round': per_round,
        'stop_reason': (results.get('stop') or {}).get('reasoning'),
    }


def _table(headers, rows) -> list[str]:
    def line(values):
        cells = [' '.join(escape(_mark(value), quote=False).splitlines()).replace('|', '&#124;')
                 for value in values]
        return '| ' + ' | '.join(cells) + ' |'

    return [line(headers), line(['---'] * len(headers)), *(line(row) for row in rows)]


def write_result_md(folder: Path, results: dict) -> None:
    """Render a diagnosis report directly from saved results and round workspaces."""
    data = prepare_report_data(folder, results)
    metrics = data['metrics']
    lines = [f"# RCA 诊断报告 · {data['problem_id']} · {data['repeat']}", '', '## 诊断指标', '']
    lines.extend(_table(('指标', '值'), (
        ('AIOpsLab 成功', metrics['success']),
        ('故障层级命中', metrics['system_level_correct']),
        ('故障类型命中', metrics['fault_type_correct']),
        ('组件命中', metrics['component_correct']),
        ('Stratus RCA 得分', metrics['rca_succ_stratus']),
        ('TTA（秒）', metrics['TTA']),
        ('专家查询数', metrics['steps']),
        ('轮数 / 上限', metrics['rounds']),
        ('模型调用数', metrics['llm_calls']),
        ('模型 API 失败数', metrics['failed_llm_calls']),
        ('专家输出校验失败数', metrics['expert_output_validation_failures']),
        ('Tokens（输入 / 输出 / 推理）', metrics['tokens']),
    )))
    lines.extend(['', 'API 失败按诊断阶段抛出异常的模型客户端调用计数。输出校验失败按提交被拒绝的专家轮次计数。'
                  '专家查询数包含失败的工具调用，另行执行的缺口探测单独记录。'
                  '输出 tokens 已含推理 tokens。— 表示缺少记录或该项不适用。', '', '## 诊断结论', ''])
    truth = data['ground_truth']
    submission = data['submission']
    lines.extend(_table(('项目', '结果'), (
        ('Ground truth', _label(truth)),
        ('命名空间', (truth['component'] or {}).get('namespace')),
        ('提交标签', f"{submission['system_level']} + {submission['fault_type']}" if submission else None),
        ('提交来源轮次', data['final_round']),
    )))
    if adapter := results.get('label_adapter'):
        lines.extend(['', '### 最终标签适配', ''])
        lines.extend(_table(('项目', '结果'), (
            ('适配前提交', _label(results.get('submitted_before_adapter'))),
            ('适配前命中', results.get('success_before_adapter')),
            ('适配后提交', _label(submission)),
            ('适配策略', adapter.get('profile')),
            ('适配状态', adapter.get('status')),
            ('触发机制', ', '.join(sorted({m['mechanism'] for m in adapter.get('matches', [])})) or None),
        )))
        lines.extend(['', '仅适配最终提交标签；下方候选、置信度与逐轮正确性均为适配前记录。',
                      '[适配证据与规则](label_adapter.json)'])
    lines.extend(['', '### Top-3 候选', ''])
    lines.extend(_table(('排名', '候选', '置信度'),
                        ((i, _label(c), c['confidence']) for i, c in enumerate(data['top3_candidates'], 1))))

    lines.extend(['', '## 逐轮详情'])
    for r in data['per_round']:
        n = r['round']
        tokens = r['tokens']
        lines.extend(['', f'### 第 {n} 轮', ''])
        lines.extend(_table(('指标', '值'), (
            ('团队', ', '.join(r['team'])),
            ('失败专家', ', '.join(r['failed_roles']) or None),
            ('Top-1', _label(r['top1'])),
            ('Top-1 置信度', (r['top1'] or {}).get('confidence')),
            ('故障层级命中', r['system_level_correct']),
            ('故障类型命中', r['fault_type_correct']),
            ('候选 / 开放缺口', f"{r['candidates_count']} / {r['open_gaps_count']}"),
            ('专家查询 / 耗时（秒）', f"{r['queries']} / {r['seconds']:.1f}"),
            ('模型调用数', r['llm_calls']),
            ('模型 API 失败数', r['failed_llm_calls']),
            ('专家输出校验失败数', r['expert_output_validation_failures']),
            ('Tokens（输入 / 输出 / 推理）', f"{tokens['in']} / {tokens['out']} / {tokens['reasoning']}"),
        )))
        lines.extend(['', '#### 证据摘录（最多 8 条）', ''])
        if r['evidence']:
            lines.extend(_table(('证据 ID 后缀', '来源', '观测', '引用次数'),
                                ((e['id'], e['source_detail'] or e['source_kind'], e['observation'],
                                  e['cited_by_candidates']) for e in r['evidence'])))
        else:
            lines.append('无证据摘录。')
        lines.extend(['', '#### 开放缺口（最多 5 条）', ''])
        if r['gaps']:
            gap_rows = []
            for g in r['gaps']:
                comparison = g['compare_with']
                gap_rows.append((g['candidate_id'], g['missing_observation'], g['kubectl_query'],
                                 ' / '.join(v for v in (g['beneficiary'], g['direction']) if v),
                                 g['expected_benefit'], _label(comparison) if comparison else None))
            lines.extend(_table(('候选 ID 后缀', '缺失观测', 'kubectl 参数', '受益方向', '预期影响', '对照标签'),
                                gap_rows))
        else:
            lines.append('无缺口摘录。')
        if decision := r['stop_adjust']:
            detail = decision.get('delta_detail') or {}
            lines.extend(['', '#### Stop/Adjust', ''])
            rows = [('动作', decision['action']), ('达到轮次上限', decision['forced']),
                    ('Δ̂', decision['delta_hat']), ('理由', decision['reasoning']),
                    ('新增专家', ', '.join(decision['added']) or None),
                    ('移除专家', ', '.join(decision['removed']) or None)]
            rows.extend((key, detail[key]) for key in
                        ('epsilon', 'lambda', 'p_close', 'delta_p', 'expected_gain', 'actual_gain',
                         'same_top1', 'low_gain_streak', 'required_low_gain_rounds', 'tau')
                        if key in detail)
            if gap := detail.get('g_star'):
                rows.append(('用于估计收益的缺口', gap['missing_observation']))
            if estimate := detail.get('gain_estimate'):
                rows.extend([('增益估计方式', estimate.get('method')),
                             ('增益估计依据', estimate.get('reason')),
                             ('使用先验', estimate.get('prior_used'))])
            if basis := detail.get('p_close_basis'):
                rows.append(('使用先验（决策记录）', basis.get('prior_used')))
            lines.extend(_table(('项目', '值'), rows))

    lines.extend(['', '## 停止原因', '', _mark(data['stop_reason']), '', '[完整运行轨迹](trace/index.md)'])
    (folder / 'result.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')


# ---------------------------------------------------------------------- batch

_ROW_KEYS = ('success', 'system_level_correct', 'fault_type_correct', 'rca_succ_stratus', 'component_correct',
             'TTA', 'steps', 'rounds', 'in_tokens', 'out_tokens', 'reasoning_tokens', 'llm_calls',
             'failed_llm_calls', 'expert_output_validation_failures', 'success_before_adapter',
             'submitted_before_adapter', 'submitted')


def batch_row(problem_id: str, results: dict | None = None, error: str | None = None,
              repeat: int = 1, condition: str | None = None) -> dict:
    row = {'problem_id': problem_id, 'repeat': repeat, 'condition': condition, 'error': error}
    row.update({k: (results or {}).get(k) for k in _ROW_KEYS})
    return row


def write_batch_summary(root: Path, rows: list[dict], config: dict) -> dict:
    done = [r for r in rows if not r['error']]
    mean = lambda key: round(sum(float(r[key] or 0) for r in done) / len(done), 2) if done else None
    total = lambda key: sum(r[key] or 0 for r in done)
    call_totals = {f'total_{key}': total(key) if all(r.get(key) is not None for r in done) else None
                   for key in ('llm_calls', 'failed_llm_calls', 'expert_output_validation_failures')}
    summary = {**config, 'problems': len(rows), 'completed': len(done), 'errors': len(rows) - len(done),
               'success_rate': mean('success'), 'rca_succ_stratus_mean': mean('rca_succ_stratus'),
               'avg_TTA': mean('TTA'), 'avg_steps': mean('steps'), 'avg_rounds': mean('rounds'),
               'total_in_tokens': total('in_tokens'), 'total_out_tokens': total('out_tokens'),
               'total_reasoning_tokens': total('reasoning_tokens'),
               **call_totals,
               'avg_in_tokens': mean('in_tokens'), 'avg_out_tokens': mean('out_tokens'),
               'rows': rows, 'metric_definitions': METRIC_DEFINITIONS}
    (root / 'batch_summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    lines = ['# Batch summary', '',
             f"模型 `{config.get('model')}` · 最多 {config.get('max_rounds')} 轮 · 团队 {config.get('team_mode', 'dynamic')} · "
             f"校准 {'开' if config.get('calibration', True) else '关'} · "
             f"停止 {'Δ̂' if config.get('stop_rule', 'delta') == 'delta' else 'τ=' + str(config.get('tau'))} · "
             f"共享记忆 {'开' if config.get('shared_memory', True) else '关'} · "
             f"Targeted专家 {'开' if config.get('recruit_targeted', False) else '关'} · "
             f"证据池共享 {'开' if config.get('share_evidence', False) else '关'} · "
             f"{len(done)}/{len(rows)} 题完成", '',
             '| 指标 | 值 |', '|---|---|',
             f"| Success rate (AIOpsLab) | {summary['success_rate']} |",
             f"| RCA Succ. 均值 (Stratus) | {summary['rca_succ_stratus_mean']} |",
             f"| 平均 TTA (s) | {summary['avg_TTA']} |",
             f"| 平均 steps | {summary['avg_steps']} |",
             f"| 平均轮数 | {summary['avg_rounds']} |",
             f"| 模型调用数 | {_mark(summary['total_llm_calls'])} |",
             f"| 模型 API 失败数 | {_mark(summary['total_failed_llm_calls'])} |",
             f"| 专家输出校验失败数 | {_mark(summary['total_expert_output_validation_failures'])} |",
             f"| 总 tokens in / out / reasoning | {summary['total_in_tokens']} / {summary['total_out_tokens']} / "
             f"{summary['total_reasoning_tokens']} |", '',
             '以上调用和失败数汇总已完成的题目。— 表示缺少记录或该项不适用。', '']
    headers = ('题目', 'success', '层级', '类型', 'Stratus', '组件', 'TTA s', 'steps', '轮',
               'in', 'out', 'reasoning', '模型调用', 'API 失败', '专家输出校验失败', '题目错误')
    cells = []
    for r in rows:
        link = f"[{r['problem_id']} rep{r.get('repeat', 1)}]({r['problem_id']}/repeat{r.get('repeat', 1)}/result.md)"
        tta = round(r['TTA'], 1) if r['TTA'] is not None else None
        cells.append((link, r['success'], r['system_level_correct'], r['fault_type_correct'], r['rca_succ_stratus'],
                      r['component_correct'], tta, r['steps'], r['rounds'], r['in_tokens'], r['out_tokens'],
                      r['reasoning_tokens'], r.get('llm_calls'), r.get('failed_llm_calls'),
                      r.get('expert_output_validation_failures'), (r['error'] or '')[:120]))
    lines.extend(_table(headers, cells))
    (root / 'batch_summary.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    return summary
