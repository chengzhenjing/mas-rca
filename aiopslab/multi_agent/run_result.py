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


def prepare_report_data(folder: Path, results: dict) -> dict:
    """Extract structured data for LLM to write result.md."""
    per_round = []
    for r in results['per_round']:
        ws_path = folder / f"round{r['round']}_workspace_final.json"
        ws = json.loads(ws_path.read_text()) if ws_path.exists() else {}

        # Evidence: observed only, up to 8
        observed = [e for e in ws.get('evidence', {}).values() if e['kind'] == 'observed'][:8]
        evidence = []
        for e in observed:
            src = e.get('source_ref', {})
            val = e.get('value', {})
            # value can be str, int, dict; extract message safely
            if isinstance(val, dict):
                obs = val.get('message') or str(val)
            else:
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
            ben = g.get('beneficiary', {})
            gaps.append({
                'candidate_id': g.get('candidate_id', '')[-8:],
                'beneficiary': ben.get('candidate'),
                'direction': ben.get('direction'),
                'missing_observation': g.get('missing_observation', ''),
                'kubectl_query': ' '.join(g.get('args', [])[:8]),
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
            'evidence': evidence,
            'gaps': gaps,
            'stop_adjust': r.get('stop_adjust'),
        })

    return {
        'problem_id': folder.name.split('/')[-1],
        'metrics': {
            'success': results.get('success'),
            'system_level_correct': results.get('system_level_correct'),
            'fault_type_correct': results.get('fault_type_correct'),
            'rca_succ_stratus': results['rca_succ_stratus'],
            'component_correct': results['component_correct'],
            'TTA': round(results.get('TTA') or 0, 1),
            'steps': results['steps'],
            'rounds': f"{results['rounds']} / {results['max_rounds']}",
            'tokens': f"{results['in_tokens']} in / {results['out_tokens']} out / {results['reasoning_tokens']} reasoning",
            'llm_calls': f"{results['llm_calls']} ({results['failed_llm_calls']} failed)",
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


async def write_result_md(folder: Path, problem_id: str, results: dict, llm_call) -> None:
    """Generate result.md via LLM from structured data."""
    data = prepare_report_data(folder, results)
    prompt = f"""你是一个 RCA 诊断报告生成器。根据以下 JSON 数据，生成一份清晰的 markdown 报告（中文）。

**数据**：
```json
{json.dumps(data, ensure_ascii=False, indent=2)}
```

**要求**：
1. 开头用表格列出关键指标（success, system_level_correct, fault_type_correct, rca_succ_stratus, component_correct, TTA, steps, rounds, tokens, llm_calls）
2. 说明 ground truth 和提交答案
3. 列出 Top-3 候选（表格：# | 候选组件 | 层级+类型 | 置信度）
4. **每轮详情**（每轮一个 ### 小节）：
   - 团队、Top-1、候选数、缺口数、查询数、耗时、tokens
   - **合并后证据**（表格：ID后8位 | 来源 | 观测内容 | 引用次数），说明哪些证据最关键
   - **开放缺口**（有序列表，每个缺口包括：候选、方向、缺失观测、kubectl查询、预期收益、对照标签）
   - **Stop/Adjust 决策**：
     - action / forced / Δ̂
     - 如果有 delta_detail：展开边际收益计算（g_star 是哪个缺口、p_close 及依据、delta_p、expected_gain；若有 p_cal_prev 则还要 actual_gain 和最终 Δ̂ 公式）
     - reasoning（决策理由）
     - 团队调整（added / removed）
5. 结尾：停止原因，并指向 trace/index.md

**输出纯 markdown，不要```markdown包裹，不要额外解释。**
"""

    messages = [{'role': 'user', 'content': prompt}]
    # Call without JSON mode (report is markdown)
    md_content = await llm_call(messages, 'generate_result_md')
    # Strip markdown fence if LLM added it
    md_content = md_content.strip()
    if md_content.startswith('```markdown'):
        md_content = md_content[len('```markdown'):].strip()
    if md_content.startswith('```'):
        md_content = md_content[3:].strip()
    if md_content.endswith('```'):
        md_content = md_content[:-3].strip()

    (folder / 'result.md').write_text(md_content, encoding='utf-8')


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
