"""Offline Full/B0 strategy tests on recorded prefixes, without model/cluster calls.

Policies never receive ground truth. Earlier stopping reuses only an observed
prefix; alternative final rankings do NOT simulate changed future trajectories.
"""
import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from aiopslab.diagnosis_label_adapter import (adapt_labels, load_policy, valid_labels,
                                             observations_from_tool_results, POLICY_PATH)

SESSION = re.compile(r'[0-9a-f-]{36}_[0-9.]+\.json')
EARLY_POLICIES = ('first_scored', 'first_supported_rule', 'two_supported_mechanisms',
                  'two_stable_submissions', 'pre_calibration_supported_rule')
RANK_POLICIES = ('assessed_final', 'expert_plurality_final', 'raw_support_sum_final')


def identity(candidate):
    if not candidate: return None
    c = candidate['component']
    return (c.get('namespace'), c.get('kind'), c['name'], candidate['system_level'], candidate['fault_type'])


def ranked_top(workspace):
    # Match the saved runner's scored predicate: calibration failure keeps the
    # previous assessed workspace; it does not invalidate those existing scores.
    if not workspace or workspace.get('assessment_error'):
        return None
    cs = list(workspace.get('candidates', {}).values())
    if not cs or any(not isinstance(c.get('confidence'), (int, float)) for c in cs): return None
    return min(cs, key=lambda c: (-c['confidence'], c['id']))


def expert_choice(outputs, method):
    """One top vote per expert, or summed raw support; lexical tie breaking."""
    scores = defaultdict(float); candidates = {}; supporters = defaultdict(list)
    for role, output in sorted(outputs.items()):
        cs = output.get('candidates', [])
        if method == 'plurality' and cs:
            cs = [min(cs, key=lambda c: (-c['raw_confidence'], repr(identity(c['root_cause']))))]
        for c in cs:
            root = c['root_cause']; key = repr(identity(root))
            candidates[key] = root
            scores[key] += 1 if method == 'plurality' else c['raw_confidence']
            supporters[key].append(role)
    if not scores: return None
    key = min(scores, key=lambda k: (-scores[k], k))
    return {**candidates[key], 'selection_score': scores[key], 'supporters': supporters[key]}


def select_early(snapshots, policy):
    """Additional early stop; if not triggered, retain recorded termination."""
    previous = None; streak = 0
    for s in snapshots:
        phase = 'assessed' if policy == 'pre_calibration_supported_rule' else 'final'
        prediction = s.get(phase)
        if not prediction:
            previous = None; streak = 0; continue
        if policy == 'first_scored': return s, phase
        matched = prediction['adapter']['status'] == 'matched'
        if policy in {'first_supported_rule', 'pre_calibration_supported_rule'}:
            if matched: return s, phase
            continue
        if policy == 'two_supported_mechanisms':
            signature = tuple(sorted((m['mechanism'], m['component']['namespace'], m['component']['name'])
                                     for m in prediction['adapter']['matches'])) if matched else None
        elif policy == 'two_stable_submissions':
            signature = identity({**prediction['candidate'], **prediction['labels']})
        else:
            raise ValueError(policy)
        streak = streak + 1 if signature is not None and signature == previous else (1 if signature else 0)
        previous = signature
        if streak >= 2: return s, phase
    return None, None


def prefix_cost(stage_usage, round_number, phase):
    """Actual API usage before the selected boundary; parallel latency not summed."""
    totals = Counter()
    for stage, usage in stage_usage.items():
        m = re.search(r'round(\d+)', stage)
        if m:
            n = int(m[1])
            if n > round_number: continue
            if n == round_number:
                if stage.startswith('stop_adjust') or stage.startswith('gap_gain'): continue
                if phase == 'assessed' and 'memory_calibration' in stage: continue
        elif stage != 'team_selection':
            raise ValueError(f'Unordered stage cannot be costed: {stage}')
        for field in ('prompt_tokens', 'completion_tokens', 'llm_calls'):
            totals[field] += usage.get(field, 0)
    return dict(totals)


class Inputs:
    def __init__(self): self.hashes = {}

    def read(self, path):
        path = Path(path); data = path.read_bytes()
        self.hashes[str(path.resolve())] = hashlib.sha256(data).hexdigest()
        return json.loads(data)


def predict(candidate, observations, policy):
    if not candidate: return None
    labels = {k: candidate[k] for k in ['system_level', 'fault_type']}
    audit = adapt_labels(labels, observations, component=candidate['component'], profile='core', policy=policy)
    return {'candidate': candidate, 'raw_labels': labels, 'labels': audit['adapted'],
            'adapter': {k: audit[k] for k in ['status', 'matches', 'changed', 'fact_count']}}


def score(labels, truth):
    return bool(valid_labels(labels) and all(labels[k].casefold() == truth[k].casefold()
                                           for k in ['system_level', 'fault_type']))


def outcome(prediction, truth, costs, *, round_number, selection, triggered=False, estimated_tta=None):
    return {'selection': selection, 'round': round_number, 'triggered': triggered,
            'raw_labels': prediction['raw_labels'] if prediction else None,
            'labels': prediction['labels'] if prediction else None,
            'component': prediction['candidate']['component'] if prediction else None,
            'raw_success': score(prediction['raw_labels'], truth) if prediction else False,
            'success': score(prediction['labels'], truth) if prediction else False,
            'cost': costs, 'total_tokens': costs['prompt_tokens'] + costs['completion_tokens'],
            'estimated_tta': estimated_tta,
            'adapter_status': prediction['adapter']['status'] if prediction else None,
            'mechanisms': sorted({m['mechanism'] for m in prediction['adapter']['matches']}) if prediction else []}


def analyze_case(folder, inputs, policy):
    sessions = sorted(p for p in folder.glob('*.json') if SESSION.fullmatch(p.name))
    if len(sessions) != 1: raise ValueError(f'Ambiguous session: {folder}')
    session = inputs.read(sessions[0]); results = session['results']
    snapshots = []
    for row in results['per_round']:
        n = row['round']
        ws = inputs.read(folder / f'round{n}_workspace_final.json')
        assessed = inputs.read(folder / f'round{n}_workspace_after_assessment.json')
        outputs = inputs.read(folder / f'round{n}_expert_outputs.json')
        tools_path = folder / f'round{n}_tool_results.json'
        tools = inputs.read(tools_path)
        observations = observations_from_tool_results(tools, str(tools_path.resolve()))
        metadata = inputs.read(folder / f'round{n}_metadata.json')
        errors = inputs.read(folder / f'round{n}_errors.json')
        candidates = {'final': ranked_top(ws), 'assessed': ranked_top(assessed),
                      'plurality': expert_choice(outputs, 'plurality'),
                      'raw_sum': expert_choice(outputs, 'raw_sum')}
        predictions = {name: predict(c, observations, policy) for name, c in candidates.items()}
        snapshots.append({'round': n, 'metadata': metadata, 'seconds': row['seconds'],
                          'queries': row['queries'], **predictions,
                          'expert_errors': errors,
                          'workspace_path': str((folder / f'round{n}_workspace_final.json').resolve())})
    # Policy inputs above do not include the oracle. Evaluate predictions below.
    truth = results['ground_truth']; final_n = results['final_round']
    final = next(s for s in snapshots if s['round'] == final_n)
    total_cost = {'prompt_tokens': results['in_tokens'], 'completion_tokens': results['out_tokens'],
                  'llm_calls': results['llm_calls'], 'queries': results['steps']}
    assert sum(v['prompt_tokens'] for v in results['token_usage_by_stage'].values()) == results['in_tokens']
    assert sum(v['completion_tokens'] for v in results['token_usage_by_stage'].values()) == results['out_tokens']
    assert score(final['final']['raw_labels'], truth) == bool(results['success'])
    strategies = {'adapter_final': outcome(final['final'], truth, total_cost, round_number=final_n,
                                           selection='recorded termination', estimated_tta=results['TTA'])}
    for name in EARLY_POLICIES:
        chosen, phase = select_early(snapshots, name)
        if chosen is None:
            strategies[name] = {**strategies['adapter_final'], 'selection': 'recorded termination; early condition not met'}
            continue
        n = chosen['round']; costs = prefix_cost(results['token_usage_by_stage'], n, phase)
        costs['queries'] = sum(s['queries'] for s in snapshots if s['round'] <= n)
        # Per-round elapsed seconds are recorded before Stop/Adjust. This is a
        # prefix elapsed-time estimate, not a rerun or sum of parallel call time.
        tta = None
        if phase == 'final':
            start = datetime.fromisoformat(chosen['metadata']['started_at'].replace('Z', '+00:00')).timestamp()
            tta = start + chosen['seconds'] - session['start_time']
            if not -0.1 <= tta <= results['TTA'] + 1: raise ValueError('Invalid prefix clock')
        strategies[name] = outcome(chosen[phase], truth, costs, round_number=n,
                                   selection=phase, triggered=True, estimated_tta=tta)
    for name, phase in [('assessed_final', 'assessed'), ('expert_plurality_final', 'plurality'),
                        ('raw_support_sum_final', 'raw_sum')]:
        strategies[name] = outcome(final[phase], truth, total_cost, round_number=final_n,
                                   selection='frozen final-round ranking only')
    phases = []
    for s in snapshots:
        a, b = s['assessed'], s['final']
        phases.append({'round': s['round'], 'assessed': a['raw_labels'] if a else None,
                       'final': b['raw_labels'] if b else None,
                       'assessed_success': score(a['raw_labels'], truth) if a else False,
                       'final_success': score(b['raw_labels'], truth) if b else False,
                       'assessed_adapted_success': score(a['labels'], truth) if a else False,
                       'final_adapted_success': score(b['labels'], truth) if b else False,
                       'validation_failed_roles': [role for role, e in s['expert_errors'].items()
                                                   if e.get('stage') == 'output_validation']})
    return {'source': str(sessions[0].resolve()), 'native_success': bool(results['success']),
            'original_rounds': results['rounds'], 'original_TTA': results['TTA'],
            'strategies': strategies, 'phase_comparison': phases,
            'snapshots': snapshots, 'ground_truth': truth}


def aggregate(cases, subset):
    cases = [c for c in cases if c['problem_id'] in subset]
    names = list(cases[0]['strategies']) if cases else []
    result = {}
    for name in names:
        rows = [c['strategies'][name] for c in cases]
        result[name] = {'n': len(rows), 'successes': sum(r['success'] for r in rows),
                        'raw_successes': sum(r['raw_success'] for r in rows),
                        'total_tokens': sum(r['total_tokens'] for r in rows),
                        'llm_calls': sum(r['cost']['llm_calls'] for r in rows),
                        'queries': sum(r['cost']['queries'] for r in rows),
                        'mean_round': sum(r['round'] for r in rows) / len(rows),
                        'triggered': sum(r['triggered'] for r in rows),
                        'mean_estimated_tta': (sum(r['estimated_tta'] for r in rows) / len(rows)
                                               if all(r['estimated_tta'] is not None for r in rows) else None)}
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('comparison', type=Path); p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    if args.output.exists(): raise FileExistsError(args.output)
    inputs = Inputs(); comparison = inputs.read(args.comparison); policy = load_policy()
    inputs.read(POLICY_PATH)
    for path in [Path(__file__), ROOT / 'aiopslab/diagnosis_label_adapter.py']:
        inputs.hashes[str(path.resolve())] = hashlib.sha256(path.read_bytes()).hexdigest()
    cases = []
    for group in ['Full', 'B0']:
        for pid, row in comparison['groups'][group]['rows'].items():
            data = analyze_case(Path(row['source']).parent, inputs, policy)
            cases.append({'group': group, 'problem_id': pid, **data})
    ids = {c['problem_id'] for c in cases}; seen = set(comparison['protocol']['snapshot_build_cases'])
    invalid = {v['problem_id'] for v in comparison['protocol'].get('observed_fault_validity_issues', [])}
    subsets = {'all_13': ids, 'non_snapshot_excluding_observed_invalid': ids - seen - invalid}
    summary = {g: {name: aggregate([c for c in cases if c['group'] == g], subset)
                    for name, subset in subsets.items()} for g in ['Full', 'B0']}
    unchanged = {path: hashlib.sha256(Path(path).read_bytes()).hexdigest() == sha for path, sha in inputs.hashes.items()}
    if not all(unchanged.values()): raise RuntimeError('Inputs changed')
    data = {'generated_at': datetime.now(timezone.utc).isoformat(),
            'scope': 'Fixed observed trajectories; no new model or cluster calls; development-set simulation',
            'rules': {'early_stopping': 'Additional stop on an observed prefix; otherwise retain original termination',
                      'ranking': 'Replace final selection only, retaining original queries and costs',
                      'memory': 'Assessed vs calibrated final selection; NOT a full no-memory rerun',
                      'cost': 'Exact recorded token/call prefix; elapsed-time prefixes are estimates, not reruns',
                      'unobserved': 'No simulation of retained experts, new recruitment, or unexecuted diagnostic queries'},
            'policy': policy, 'summary': summary, 'cases': cases,
            'input_sha256': inputs.hashes, 'inputs_unchanged': unchanged}
    args.output.mkdir(parents=True)
    (args.output / 'simulation.json').write_text(json.dumps(data, ensure_ascii=False, indent=2))
    lines = ['# Full / B0 离线策略模拟', '', data['scope'], '',
             '标签适配器对两组相同应用。停止策略仅截取已有轨迹；排序策略只更换最终选择。', '',
             '| 策略 | Full命中 | B0命中 | Full总tokens/百万 | B0总tokens/百万 | Full/B0查询数 |',
             '|---|---:|---:|---:|---:|---:|']
    for name in summary['Full']['all_13']:
        a = summary['Full']['all_13'][name]; b = summary['B0']['all_13'][name]
        lines.append(f"| {name} | {a['successes']}/{a['n']} | {b['successes']}/{b['n']} | {a['total_tokens']/1e6:.3f} | {b['total_tokens']/1e6:.3f} | {a['queries']}/{b['queries']} |")
    lines += ['', '## 逐题', '', '| 条件/案例 | 原终止+适配 | 首次规则证据停止 | 两轮机制一致 | 两轮提交一致 | 重评后即停 | 取消末轮校准 | 专家多数 | 原始支持总分 |',
              '|---|---|---|---|---|---|---|---|---|']
    for c in cases:
        values = []
        for name in ['adapter_final', 'first_supported_rule', 'two_supported_mechanisms',
                     'two_stable_submissions', 'pre_calibration_supported_rule',
                     'assessed_final', 'expert_plurality_final', 'raw_support_sum_final']:
            r = c['strategies'][name]; values.append(('✓' if r['success'] else '×') + f" r{r['round']}")
        lines.append(f"| {c['group']}/{c['problem_id']} | " + ' | '.join(values) + ' |')
    lines += ['', '## 限制', '', '- 规则与策略在已知开发案例上评估；不同版本、执行时间和原始预算差异仍存在。',
              '- 改变最终排序不等价于改变整个诊断过程；不能声称关闭记忆后的完整系统表现。',
              '- 保留被剪专家、新增查询的结果未知；不编造它们的准确率和时间。',
              '- token前缀用已有API统计求和；估计墙钟时间不把并行模型耗时直接相加。',
              '- 成功标准仍是原生两个标签；规则适配有开发集约定，不能代替机制泛化验证。',
              '- 原始输入哈希逐个核查一致；simulation.json保存逐轮候选、策略选择和成本。', '']
    (args.output / 'simulation.md').write_text('\n'.join(lines))
    print(json.dumps({'report': str((args.output / 'simulation.md').resolve()), 'summary': summary}, ensure_ascii=False, indent=2))


if __name__ == '__main__': main()
