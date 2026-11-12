"""Replay deterministic label policies on recorded observations, with no model calls.

Native submissions and scores remain unchanged. Strict adapted scoring requires
an originally accepted label submission; trace coverage is reported separately.
This policy was designed using these cases and is a development-set analysis.
"""
import argparse
import ast
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from aiopslab.diagnosis_label_adapter import (Observation, adapt_labels, load_policy,
                                             valid_labels, POLICY_PATH, observations_from_tool_results)

SESSION_RE = re.compile(r'[0-9a-f-]{36}_[0-9.]+\.json')


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_session(folder):
    paths = sorted(p for p in folder.glob('*.json') if SESSION_RE.fullmatch(p.name))
    if len(paths) != 1:
        raise ValueError(f'Expected exactly one native session in {folder}, found {len(paths)}')
    return paths[0], json.loads(paths[0].read_text())


def parse_action(text):
    """Parse literals, never execute model-provided code."""
    blocks = re.findall(r'```(?:python)?\s*\n?(.*?)```', text, re.S)
    choices = blocks or [text]
    for block in choices:
        m = re.search(r'\b(exec_shell|get_logs|submit)\s*\(', block)
        if not m: continue
        try:
            tree = ast.parse(block[m.start():].strip())
            if len(tree.body) != 1 or not isinstance(tree.body[0], ast.Expr): continue
            call = tree.body[0].value
            if not isinstance(call, ast.Call) or not isinstance(call.func, ast.Name): continue
            return call.func.id, [ast.literal_eval(a) for a in call.args]
        except (SyntaxError, ValueError, TypeError):
            continue
    return None, []


def is_mutating(command):
    # Conservative cutoff: once the agent changes the environment, do not mix
    # subsequent repaired-state observations into its pre-repair diagnosis.
    return bool(re.search(r'\bkubectl\b.*?\b(?:apply|patch|replace|create|delete|scale|set|rollout|edit)\b', command)
                or re.search(r'\b(?:dropUser|revokeRolesFromUser|createUser|updateUser)\s*\(', command)
                or re.search(r'\b(?:helm\s+(?:upgrade|install|uninstall)|curl\s+.*-X\s+(?:POST|DELETE|PUT))\b', command))


def native_inputs(session, source):
    observations = []; submitted = None; accepted = False; cutoff = None
    trace = session.get('trace', [])
    for i, item in enumerate(trace):
        if item.get('role') != 'assistant': continue
        name, args = parse_action(str(item.get('content', '')))
        response = trace[i + 1] if i + 1 < len(trace) else {}
        env = str(response.get('content', '')) if response.get('role') == 'env' else ''
        if name == 'submit':
            # Native accepted submits return 1. Invalid format/text is not rescued.
            if args and valid_labels(args[0]) and env.strip() == '1':
                submitted = {k: args[0][k] for k in ['system_level', 'fault_type']}; accepted = True
                break
        if cutoff is not None: continue
        if name == 'exec_shell' and args and isinstance(args[0], str):
            if is_mutating(args[0]): cutoff = i; continue
            command = args[0]
        elif name == 'get_logs' and len(args) >= 2 and all(isinstance(a, str) for a in args[:2]):
            command = f'kubectl logs deployment/{args[1]} -n {args[0]}'
        else:
            continue
        if env and not env.lstrip().startswith(('Error', '[ERROR]')):
            observations.append(Observation(f'trace:{i + 1}', command, env,
                                            f'{source}#trace/{i + 1}'))
    return {'original': submitted, 'accepted': accepted, 'observations': observations,
            'component': None, 'mutation_cutoff_trace_index': cutoff,
            'evidence_scope': 'accepted tool observations before first mutation and accepted submit'}


def multi_agent_inputs(folder, session, source):
    result = session['results']; n = result.get('final_round')
    if n is None:
        return native_inputs(session, source), []
    workspace_path = folder / f'round{n}_workspace_final.json'
    tools_path = folder / f'round{n}_tool_results.json'
    workspace = json.loads(workspace_path.read_text())
    candidates = sorted(workspace.get('candidates', {}).values(),
                        key=lambda c: (-c['confidence'], c['id']))
    top = candidates[0] if candidates else None
    observations = observations_from_tool_results(json.loads(tools_path.read_text()), str(tools_path))
    original = result.get('submitted')
    return {'original': original, 'accepted': valid_labels(original),
            'observations': observations, 'component': top['component'] if top else None,
            'submitted_round': n, 'mutation_cutoff_trace_index': None,
            'evidence_scope': 'successful reads in final scored round; scoped to original top1 component'}, [workspace_path, tools_path]


def matches(labels, truth):
    return valid_labels(labels) and all(labels[k].casefold() == truth[k].casefold()
                                        for k in ['system_level', 'fault_type'])


def summarize(rows, case_ids):
    selected = [r for r in rows if r['problem_id'] in case_ids]
    n = len(selected)
    return {'n': n, 'native_successes': sum(r['native_success'] for r in selected),
            'accepted_submissions': sum(r['accepted_submission'] for r in selected),
            **{profile: {'adapted_successes': sum(r['replay'][profile]['strict_success'] for r in selected),
                         'changed': sum(r['replay'][profile]['changed'] for r in selected),
                         'fixed': sum(not r['native_success'] and r['replay'][profile]['strict_success'] for r in selected),
                         'regressed': sum(r['native_success'] and not r['replay'][profile]['strict_success'] for r in selected),
                         'conflicts': sum(r['replay'][profile]['status'] == 'conflict' for r in selected),
                         'trace_only_matches_without_submission': sum(not r['accepted_submission'] and
                             r['replay'][profile]['trace_proposal_matches_truth'] for r in selected)}
               for profile in ['core', 'compat']}}


def replay(comparison_path, output, groups=('Full',)):
    comparison_path = Path(comparison_path).resolve(); output = Path(output).resolve()
    if output.exists(): raise FileExistsError(f'Refusing to overwrite replay output: {output}')
    comparison = json.loads(comparison_path.read_text()); policy = load_policy()
    source_hashes = {str(p): digest(p) for p in [comparison_path, POLICY_PATH,
                     Path(__file__).resolve(), ROOT / 'aiopslab/diagnosis_label_adapter.py']}
    rows = []; truths = {}
    # Oracles are loaded only into the evaluator. They are never passed to the
    # fact extractor or adapter. They are not matched against case names.
    for pid, row in comparison['groups']['Full']['rows'].items():
        path, session = read_session(Path(row['source']).parent)
        source_hashes[str(path)] = digest(path)
        truths[pid] = session['results']['ground_truth']
    for group, details in comparison['groups'].items():
        for pid, native_row in details['rows'].items():
            folder = Path(native_row['source']).parent
            source, session = read_session(folder)
            paths = [source]
            if group in {'Full', 'B0'}:
                inp, extra = multi_agent_inputs(folder, session, source); paths += extra
            else:
                inp = native_inputs(session, source)
            for p in paths: source_hashes[str(p)] = digest(p)
            row = {'group': group, 'problem_id': pid, 'source': str(source),
                   'native_success': bool(native_row['success']),
                   'original': inp['original'], 'accepted_submission': inp['accepted'],
                   'original_component': inp['component'],
                   'mutation_cutoff_trace_index': inp.get('mutation_cutoff_trace_index'),
                   'evidence_scope': inp['evidence_scope'], 'observation_count': len(inp['observations']),
                   'observations': [o.__dict__ for o in inp['observations']], 'replay': {}}
            # Verify original parsing against existing evaluator before adapting.
            if matches(inp['original'], truths[pid]) != row['native_success']:
                raise ValueError(f'Original submission parse disagrees with native score: {group}/{pid}')
            for profile in ['core', 'compat']:
                if group in groups:
                    adapted = adapt_labels(inp['original'], inp['observations'],
                                           component=inp['component'], profile=profile, policy=policy)
                else:
                    adapted = {'policy_version': policy['version'], 'profile': profile,
                               'original': inp['original'], 'adapted': inp['original'], 'proposal': None,
                               'changed': False, 'status': 'disabled_baseline_retained',
                               'matches': [], 'fact_count': 0, 'facts': []}
                adapted['strict_success'] = bool(inp['accepted'] and matches(adapted['adapted'], truths[pid]))
                adapted['trace_proposal_matches_truth'] = bool(matches(adapted['proposal'], truths[pid]))
                row['replay'][profile] = adapted
            # Ground truth is attached only AFTER prediction for audit/scoring.
            row['ground_truth'] = truths[pid]
            rows.append(row)
    all_ids = set(truths)
    seen = set(comparison.get('protocol', {}).get('snapshot_build_cases', []))
    invalid = {x['problem_id'] for x in comparison.get('protocol', {}).get('observed_fault_validity_issues', [])}
    subsets = {'all_13': all_ids, 'non_snapshot': all_ids - seen,
               'non_snapshot_excluding_observed_invalid': all_ids - seen - invalid}
    summary = {g: {name: summarize([r for r in rows if r['group'] == g], ids)
                   for name, ids in subsets.items()} for g in comparison['groups']}
    unchanged = {p: digest(p) == sha for p, sha in source_hashes.items()}
    if not all(unchanged.values()): raise RuntimeError('Input files changed during replay')
    output.mkdir(parents=True)
    report = {'generated_at': datetime.now(timezone.utc).isoformat(), 'policy': policy,
              'adapted_groups': list(groups),
              'scope': 'Development-set post-hoc evidence/label adapter replay, not a live rerun or held-out validation',
              'limitations': ['No model/cluster calls; only recorded observations are used.',
                 'Mechanisms are extracted post-hoc from existing tools, not newly emitted by frozen agents.',
                 'Full/B0 use the final scored round and original top1 component; native agents lack structured components.',
                 'Native evidence is cut off at first mutation; unsupported compound shell outputs are ignored.',
                 'Parsers may have different coverage across logging formats; no claim of causal accuracy improvement.',
                 'Submission failures remain failures; trace-only proposals are reported separately.',
                 'Compatibility rules were developed on these cases, including nonstandard benchmark labels.',
                 'Only selected groups receive adaptation; frozen-baseline comparisons are asymmetric.',
                 'Invalid-case exclusion is a sensitivity analysis, not uniform prospective validation.',
                 'TTA and original token costs are not recomputed by offline label replay.'],
              'source_sha256': source_hashes, 'inputs_unchanged': unchanged,
              'summary': summary, 'rows': rows}
    (output / 'replay.json').write_text(json.dumps(report, ensure_ascii=False, indent=2))
    lines = ['# 标签适配离线回放', '', report['scope'], '',
             '未调用模型或集群。原始结果保留；严格适配分数要求原运行已成功提交标签。', '',
             '本次应用适配的条件：' + ', '.join(groups) + '；其他条件保留原始结果。这是非对称开发集分析。', '',
             '| 条件 | 原始 | Core适配 | Compat适配 | Core修复/退化 | Compat修复/退化 |',
             '|---|---:|---:|---:|---:|---:|']
    for g, ss in summary.items():
        s = ss['all_13']; a = s['core']; b = s['compat']; n = s['n']
        lines.append(f"| {g} | {s['native_successes']}/{n} | {a['adapted_successes']}/{n} | {b['adapted_successes']}/{n} | {a['fixed']}/{a['regressed']} | {b['fixed']}/{b['regressed']} |")
    lines += ['', 'Core只含端口错配、缩容至零、节点依赖不存在；Compat另含应用数据库端口、用户缺失和错误二进制的基准类型约定。', '',
              '| 条件/案例 | 原始标签 | Core标签 | Compat标签 | 命中机制 / 状态 |', '|---|---|---|---|---|']
    def pair(x): return (x['system_level'] + ' / ' + x['fault_type']) if valid_labels(x) else '未成功提交'
    for r in rows:
        a = r['replay']['core']; b = r['replay']['compat']
        mechanisms = ', '.join(sorted({p['mechanism'] for p in b['matches']})) or b['status']
        lines.append(f"| {r['group']}/{r['problem_id']} | {pair(r['original'])} | {pair(a['adapted'])} | {pair(b['adapted'])} | {mechanisms} |")
    lines += ['', '## 子集结果', '', '| 条件/子集 | 样本数 | 原始命中 | Core命中 | Compat命中 |', '|---|---:|---:|---:|---:|']
    for g, subsets_ in summary.items():
        for name, s in subsets_.items():
            lines.append(f"| {g}/{name} | {s['n']} | {s['native_successes']} | {s['core']['adapted_successes']} | {s['compat']['adapted_successes']} |")
    lines += ['', '## 限制与审计', '', *['- ' + s for s in report['limitations']], '',
              '- 全部输入SHA256已记录，回放前后检查均一致。',
              '- replay.json包含逐题证据原文、来源、抽取事实、规则命中、冲突及评分；不能将本结果当作已重跑准确率。', '']
    (output / 'replay.md').write_text('\n'.join(lines))
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('comparison', type=Path)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--groups', nargs='+', choices=['Full', 'B0', 'B1', 'B4'], default=['Full'],
                   help='groups receiving adaptation; defaults to Full only, other baselines stay frozen')
    args = p.parse_args()
    report = replay(args.comparison, args.output, groups=args.groups)
    print(json.dumps({'output': str(args.output.resolve()), 'summary': report['summary']}, ensure_ascii=False, indent=2))


if __name__ == '__main__': main()
