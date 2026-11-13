"""Project observed Full initial teams onto B0's recorded first-round expert pool.

Both sides use identical recorded expert responses, deterministic aggregation,
and label adaptation. This is a team-selection proxy, not a full-system rerun.
Also audits mechanically recoverable rejected outputs, without inventing queries.
"""
import argparse
import copy
from datetime import datetime
import hashlib
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.simulate_full_b0 import Inputs, expert_choice, predict, score, SESSION
from aiopslab.diagnosis_label_adapter import load_policy, observations_from_tool_results, POLICY_PATH
from aiopslab.multi_agent.diagnosis import _parse_candidate


def read_text(inputs, path):
    path = Path(path); data = path.read_bytes()
    inputs.hashes[str(path.resolve())] = hashlib.sha256(data).hexdigest()
    return data.decode()


def last_content(trace):
    last = re.split(r'^## LLM call \d+\s*$', trace, flags=re.M)[-1]
    out = re.search(r'^### 输出 \(finish_reason=[^\n]+\)\s*\n', last, re.M)
    if not out: return None, 'no_final_response'
    text = last[out.end():]
    if text.lstrip().startswith('<details>'):
        if '</details>' not in text: return None, 'truncated_reasoning_container'
        text = text.split('</details>', 1)[1]
    fence = re.search(r'(?ms)^(`{3,4})(?:json)?\n(.*?)^\1[ \t]*(?:\n|$)', text)
    if not fence: return None, 'no_content_fence'
    content = fence[2]
    if '… [截断，原长' in content: return None, 'truncated_content'
    return content.strip(), None


def recover_content(content, tool_results, namespace, since):
    """Only remove syntax debris, redundant self-comparisons, or narrative keys.

    Candidate labels, confidences and evidence quotations are never changed.
    Each retained candidate must pass the production validator independently.
    """
    text = content.strip()
    if text.startswith('```'):
        text = re.sub(r'^```(?:json)?\s*\n?', '', text)
        text = re.sub(r'\n?```\s*$', '', text)
    try:
        obj, end = json.JSONDecoder().raw_decode(text)
    except ValueError as e: return [], {'status': 'unparseable_json', 'reason': str(e)}
    tail = text[end:].strip()
    if tail and re.search(r'[\[{]', tail):
        return [], {'status': 'ambiguous_trailing_object'}
    if not isinstance(obj, dict) or not isinstance(obj.get('candidates'), list):
        return [], {'status': 'no_candidate_array'}
    kept = []; changes = []; rejected = []
    for i, item in enumerate(obj['candidates']):
        c = copy.deepcopy(item)
        if not isinstance(c, dict): continue
        for k in ['reason', 'rationale', 'explanation']:
            if k in c: c.pop(k); changes.append({'candidate': i, 'removed_key': k})
        root = c.get('root_cause', {})
        for j, gap in enumerate(c.get('evidence_gaps', []) or []):
            other = gap.get('compare_with') if isinstance(gap, dict) else None
            if isinstance(other, dict) and all(other.get(k) == root.get(k) for k in ['system_level', 'fault_type']):
                gap.pop('compare_with'); changes.append({'candidate': i, 'gap': j, 'removed_self_comparison': True})
        try:
            result = _parse_candidate(c, tool_results, namespace, since)
            kept.append(result._asdict())
        except (ValueError, KeyError, TypeError) as e:
            rejected.append({'candidate': i, 'reason': str(e)})
    return kept, {'status': 'recovered' if kept else 'no_valid_candidates', 'changes': changes,
                  'rejected': rejected, 'trailing_text_removed': bool(tail)}


def recover_round(folder, n, tools, metadata, errors, inputs):
    result = {}; audit = []
    for role, error in errors.items():
        if error.get('stage') != 'output_validation': continue
        path = folder / 'trace' / f'round{n}_expert_{role}.md'
        entry = {'role': role, 'round': n, 'original_error': error.get('message'), 'trace': str(path.resolve()),
                 'queries_already_spent': len(tools.get(role, {}))}
        if not path.exists(): entry['status'] = 'trace_missing'; audit.append(entry); continue
        raw, problem = last_content(read_text(inputs, path))
        if problem: entry['status'] = problem; audit.append(entry); continue
        namespace = metadata['context']['namespace']
        # Use observed deployment scope, not evaluator labels or the oracle.
        scope = inputs.read(folder / 'deployment_scope.json')
        since = datetime.fromisoformat(scope['started_at'].replace('Z', '+00:00'))
        candidates, details = recover_content(raw, tools.get(role, {}), namespace, since)
        entry.update(details); entry['recovered_candidates'] = len(candidates)
        entry['candidate_labels'] = [{**c['root_cause'], 'raw_confidence': c['raw_confidence']} for c in candidates]
        if candidates: result[role] = {'candidates': candidates}
        audit.append(entry)
    return result, audit


def project_pool(outputs, tools, selected_roles, method, policy):
    # No evidence from unselected experts is made available to the predictor.
    selected = {r: v for r, v in outputs.items() if r in selected_roles}
    selected_tools = {r: v for r, v in tools.items() if r in selected_roles}
    candidate = expert_choice(selected, method)
    return predict(candidate, observations_from_tool_results(selected_tools), policy)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('comparison', type=Path); p.add_argument('--output', type=Path, required=True)
    args = p.parse_args(); args.output.mkdir(parents=True, exist_ok=True)
    if (args.output / 'team_pool.json').exists(): raise FileExistsError('Existing team-pool report')
    inputs = Inputs(); comp = inputs.read(args.comparison); policy = load_policy(); inputs.read(POLICY_PATH)
    for path in [Path(__file__), ROOT / 'scripts/simulate_full_b0.py',
                 ROOT / 'aiopslab/diagnosis_label_adapter.py', ROOT / 'aiopslab/multi_agent/diagnosis.py']:
        inputs.hashes[str(path.resolve())] = hashlib.sha256(path.read_bytes()).hexdigest()
    rows = []; recovery = []; pool_data = {}
    for group in ['Full', 'B0']:
        for pid, row in comp['groups'][group]['rows'].items():
            folder = Path(row['source']).parent
            session = inputs.read(next(p for p in folder.glob('*.json') if SESSION.fullmatch(p.name)))
            result = session['results']; repaired = {}; round_data = {}
            for rr in result['per_round']:
                n = rr['round']; tools = inputs.read(folder / f'round{n}_tool_results.json')
                meta = inputs.read(folder / f'round{n}_metadata.json'); errs = inputs.read(folder / f'round{n}_errors.json')
                outputs = inputs.read(folder / f'round{n}_expert_outputs.json')
                fixed, audit = recover_round(folder, n, tools, meta, errs, inputs)
                repaired[n] = fixed
                recovery += [{'group': group, 'problem_id': pid, **entry} for entry in audit]
                round_data[n] = {'outputs': outputs, 'tools': tools, 'metadata': meta}
            pool_data[(group, pid)] = {'result': result, 'rounds': round_data, 'repaired': repaired}
    for pid in comp['groups']['B0']['rows']:
        b = pool_data['B0', pid]; f = pool_data['Full', pid]
        first = b['rounds'][1]; all_roles = first['metadata']['team']; full_roles = f['rounds'][1]['metadata']['team']
        if set(full_roles) - set(all_roles): raise ValueError('Full roles outside recorded pool')
        costs = b['result']['token_usage_by_stage']; selection = f['result']['token_usage_by_stage'].get('team_selection', {})
        for repaired in [False, True]:
            outputs = {**first['outputs'], **(b['repaired'][1] if repaired else {})}
            for method in ['plurality', 'raw_sum']:
                for selector, roles in [('static_all', all_roles), ('observed_full_initial', full_roles)]:
                    pred = project_pool(outputs, first['tools'], roles, method, policy)
                    # Score only after selection, aggregation, and adaptation.
                    truth = b['result']['ground_truth']
                    token_cost = sum(costs.get(f'round1_expert_{r}', {}).get('prompt_tokens', 0) +
                                     costs.get(f'round1_expert_{r}', {}).get('completion_tokens', 0) for r in roles)
                    if selector == 'observed_full_initial':
                        token_cost += selection.get('prompt_tokens', 0) + selection.get('completion_tokens', 0)
                    rows.append({'problem_id': pid, 'recovered_outputs': repaired, 'aggregation': method,
                                 'selector': selector, 'roles': roles,
                                 'success': score(pred['labels'], truth) if pred else False,
                                 'raw_success': score(pred['raw_labels'], truth) if pred else False,
                                 'prediction': pred, 'total_tokens': token_cost,
                                 'queries': sum(len(first['tools'].get(r, {})) for r in roles),
                                 'planning_tokens_included': selector == 'observed_full_initial'})
    # Frozen final-round aggregation with salvaged candidates; no future team
    # behavior or new workspace reassessment is invented.
    final_repairs = []
    for (group, pid), case in pool_data.items():
        n = case['result']['final_round']; rd = case['rounds'][n]
        for method in ['plurality', 'raw_sum']:
            for repaired in [False, True]:
                outputs = {**rd['outputs'], **(case['repaired'][n] if repaired else {})}
                pred = project_pool(outputs, rd['tools'], rd['metadata']['team'], method, policy)
                final_repairs.append({'group': group, 'problem_id': pid, 'method': method, 'repaired': repaired,
                                      'success': score(pred['labels'], case['result']['ground_truth']) if pred else False,
                                      'raw_success': score(pred['raw_labels'], case['result']['ground_truth']) if pred else False})
    summary = []
    for repaired in [False, True]:
        for method in ['plurality', 'raw_sum']:
            for selector in ['static_all', 'observed_full_initial']:
                selected = [r for r in rows if r['recovered_outputs'] == repaired and r['aggregation'] == method and r['selector'] == selector]
                summary.append({'repaired': repaired, 'aggregation': method, 'selector': selector,
                                'n': len(selected), 'successes': sum(r['success'] for r in selected),
                                'raw_successes': sum(r['raw_success'] for r in selected),
                                'total_tokens': sum(r['total_tokens'] for r in selected),
                                'queries': sum(r['queries'] for r in selected)})
    recovery_summary = {}
    for group in ['Full', 'B0']:
        rr = [r for r in recovery if r['group'] == group]
        recovery_summary[group] = {'failed_expert_rounds': len(rr),
                                   'recovered_expert_rounds': sum(r['status'] == 'recovered' for r in rr),
                                   'recovered_candidates': sum(r.get('recovered_candidates', 0) for r in rr),
                                   'queries_in_rejected_expert_rounds': sum(r['queries_already_spent'] for r in rr),
                                   'status_counts': dict(__import__('collections').Counter(r['status'] for r in rr))}
    input_unchanged = {p: hashlib.sha256(Path(p).read_bytes()).hexdigest() == sha for p, sha in inputs.hashes.items()}
    if not all(input_unchanged.values()): raise RuntimeError('Inputs changed')
    data = {'scope': 'Common B0 first-round recorded expert pool; observed Full initial role subset projected into it',
            'limitations': ['Not a complete Full/B0 rerun; aggregation fixed identically to isolate expert subset.',
                           'Full initial selection came from a different run/version; this is a selection proxy.',
                           'Both variants use the SAME B0 expert outputs and only selected-role evidence.',
                           'Planning token cost included for observed Full selection; no wall-clock claim.',
                           'Output recovery uses no new model calls and cannot recover truncated/unobserved content.',
                           'No prediction of queries from experts that would have been retained in future rounds.'],
            'summary': summary, 'recovery_summary': recovery_summary, 'rows': rows,
            'recovery': recovery, 'final_repair_ranking': final_repairs,
            'input_sha256': inputs.hashes, 'inputs_unchanged': input_unchanged}
    (args.output / 'team_pool.json').write_text(json.dumps(data, ensure_ascii=False, indent=2))
    lines = ['# 同一专家输出池中的选人模拟', '', data['scope'], '',
             '| 输出恢复 | 聚合 | 选人 | 命中 | 原生标签命中 | 总tokens/百万 | 查询数 |',
             '|---|---|---|---:|---:|---:|---:|']
    for s in summary:
        lines.append(f"| {s['repaired']} | {s['aggregation']} | {s['selector']} | {s['successes']}/{s['n']} | {s['raw_successes']} | {s['total_tokens']/1e6:.3f} | {s['queries']} |")
    lines += ['', '## 格式恢复审计', '', '```json', json.dumps(recovery_summary, ensure_ascii=False, indent=2), '```', '',
              *['- ' + x for x in data['limitations']], '']
    (args.output / 'team_pool.md').write_text('\n'.join(lines))
    print(json.dumps({'summary': summary, 'recovery_summary': recovery_summary,
                      'final_ranking': {g: {f'{method}/{repaired}': sum(r['success'] for r in final_repairs if r['group'] == g and r['method'] == method and r['repaired'] == repaired)
                       for method in ['plurality', 'raw_sum'] for repaired in [False, True]} for g in ['Full', 'B0']}}, ensure_ascii=False, indent=2))


if __name__ == '__main__': main()
