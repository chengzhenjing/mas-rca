"""Explore label stabilization on frozen Full/B0 trajectories, without inference.

Selectors receive predictions and expert outputs, never ground truth. This is a
selection-only counterfactual: future queries, teams, and costs stay recorded.
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.simulate_full_b0 import identity, predict, score, prefix_cost
from scripts.summarize_strategy_simulation import last_available
from aiopslab.diagnosis_label_adapter import observations_from_tool_results

POLICIES = ('recorded', 'two_confirmations', 'temporal_majority',
            'expert_plurality', 'expert_support_sum', 'within_component_support_sum')


def update_sequence(predictions, policy):
    """Causal temporal smoothing of already selected candidates; no truth input."""
    answer = None; pending = None; streak = 0; history = Counter(); latest = {}
    outputs = []
    for p in predictions:
        if not p:
            pending = None; streak = 0; outputs.append(answer); continue
        key = identity({**p['candidate'], **p['labels']})
        if policy == 'two_confirmations':
            if answer is None:
                answer = p
            else:
                old = identity({**answer['candidate'], **answer['labels']})
                if key == old:
                    answer = p; pending = None; streak = 0
                else:
                    streak = streak + 1 if key == pending else 1
                    pending = key
                    if streak >= 2:
                        answer = p; pending = None; streak = 0
        elif policy == 'temporal_majority':
            history[key] += 1; latest[key] = p
            # Ties keep the current answer; initial observation initializes it.
            if answer is None: answer = p
            old = identity({**answer['candidate'], **answer['labels']})
            best = max(history.values())
            if history[old] == best: answer = latest[old]
            else:
                winners = [k for k, v in history.items() if v == best]
                answer = latest[min(winners, key=repr)]
        else:
            raise ValueError(policy)
        outputs.append(answer)
    return outputs


def within_component(outputs, original):
    """Keep the selected component/layer; aggregate existing expert label support.

    raw_confidence is an uncalibrated support score, not a posterior probability.
    Duplicate labels from one expert contribute at most their maximum score.
    No matching support or ties retain the recorded original candidate.
    """
    if not original: return None
    def component_key(c):
        x = c['component']
        return (x.get('namespace'), x.get('kind'), x['name'], c['system_level'])
    scope = component_key(original['candidate']); totals = defaultdict(float); candidates = {}
    for output in outputs.values():
        per_expert = {}
        for c in output.get('candidates', []):
            root = c['root_cause']
            if component_key(root) != scope: continue
            key = root['fault_type']; candidates[key] = root
            per_expert[key] = max(per_expert.get(key, 0), c['raw_confidence'])
        for key, v in per_expert.items(): totals[key] += v
    if not totals: return original['candidate']
    best = max(totals.values()); winners = [k for k, v in totals.items() if abs(v-best) < 1e-9]
    if len(winners) != 1: return original['candidate']
    return {**candidates[winners[0]], 'selection_score': best}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('simulation', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    data = json.loads(args.simulation.read_text()); records = []; costs = {}; hashes = {}
    def read(path):
        path = Path(path); raw = path.read_bytes()
        hashes[str(path.resolve())] = hashlib.sha256(raw).hexdigest()
        return json.loads(raw)
    for c in data['cases']:
        native = read(c['source'])['results']; costs[(c['group'], c['problem_id'])] = native['in_tokens'] + native['out_tokens']
        temporal = {p: update_sequence([s['final'] for s in c['snapshots']], p)
                    for p in ('two_confirmations', 'temporal_majority')}
        for i, s in enumerate(c['snapshots']):
            folder = Path(s['workspace_path']).parent
            outputs = read(folder / f"round{s['round']}_expert_outputs.json")
            tools_path = folder / f"round{s['round']}_tool_results.json"
            obs = observations_from_tool_results(read(tools_path), str(tools_path.resolve()))
            root = within_component(outputs, s['final'])
            scoped = predict(root, obs, data['policy'])
            predictions = {'recorded': s['final'], 'expert_plurality': s['plurality'],
                           'expert_support_sum': s['raw_sum'], 'within_component_support_sum': scoped,
                           **{p: temporal[p][i] for p in temporal}}
            cost = prefix_cost(native['token_usage_by_stage'], s['round'], 'final')
            for p, prediction in predictions.items():
                records.append({'group': c['group'], 'case': c['problem_id'], 'round': s['round'],
                                'policy': p, 'tokens': cost['prompt_tokens'] + cost['completion_tokens'],
                                # Do not manufacture a scored boundary at a failed round.
                                'prediction': prediction if s['final'] else None,
                                'truth': c['ground_truth']})
    curves = []
    for budget in (None, 4_000_000, 2_000_000, 1_000_000, 500_000):
        for group in ('Full', 'B0'):
            cases = [c for c in data['cases'] if c['group'] == group]
            for policy in POLICIES:
                rows = []
                for c in cases:
                    rs = [r for r in records if r['group'] == group and r['case'] == c['problem_id'] and r['policy'] == policy]
                    # Strip truth before the selector sees the records.
                    selection = [{'round': r['round'], 'tokens': r['tokens'], 'prediction': r['prediction']} for r in rs]
                    picked = last_available(selection, float('inf') if budget is None else budget, 'tokens')
                    success = bool(picked and score(picked['prediction']['labels'], c['ground_truth']))
                    rows.append({'case': c['problem_id'], 'round': picked['round'] if picked else None,
                                 'success': success, 'available': picked is not None})
                curves.append({'group': group, 'policy': policy, 'budget_per_case': budget,
                               'successes': sum(r['success'] for r in rows),
                               'available': sum(r['available'] for r in rows), 'n': len(rows), 'rows': rows})
    hotel = [r for r in records if r['case'] == 'misconfig_app_hotel_res-analysis-1']
    compact = [{k: v for k, v in r.items() if k not in ('prediction', 'truth')} |
               {'labels': r['prediction']['labels'] if r['prediction'] else None,
                'success': bool(r['prediction'] and score(r['prediction']['labels'], r['truth']))} for r in hotel]
    hashes[str(args.simulation.resolve())] = hashlib.sha256(args.simulation.read_bytes()).hexdigest()
    for path in (Path(__file__), ROOT / 'scripts/simulate_full_b0.py', ROOT / 'scripts/summarize_strategy_simulation.py',
                 ROOT / 'aiopslab/diagnosis_label_adapter.py'):
        hashes[str(path.resolve())] = hashlib.sha256(path.read_bytes()).hexdigest()
    assert all(hashlib.sha256(Path(f).read_bytes()).hexdigest() == h for f, h in hashes.items())
    result = {'scope': 'Frozen selection-only offline experiment; no live queries, inference, or policy changes',
              'policy': data['policy'], 'curves': curves, 'hotel_rounds': compact,
              'inputs_unchanged': True, 'input_sha256': hashes}
    (args.output / 'results.json').write_text(json.dumps(result, ensure_ascii=False, indent=2))
    names = {'recorded': '原评审/校准选择', 'two_confirmations': '连续两轮确认才切换',
             'temporal_majority': '跨轮已选候选多数', 'expert_plurality': '当前轮专家首选多数（原脚本词典序平票）',
             'expert_support_sum': '当前轮专家支持总分',
             'within_component_support_sum': '固定原组件与层级，仅按专家支持总分选类型'}
    def find(g, p, b):
        return next(r for r in curves if r['group'] == g and r['policy'] == p and r['budget_per_case'] == b)
    lines = ['# 酒店案例的标签稳定性：离线检验', '',
             '沿用三规则v2适配，读取同批Full/B0的26条既有轨迹。未使用酒店题号或标准答案作选择条件，也未恢复已删除的端点特殊映射。策略只改变已有候选的选择，后续查询、选人、原始成本固定；结果不等同于修改生产聚合器后的重跑。', '',
             '## 不限额外预算的13题结果', '', '| 策略 | Full命中 | B0命中 |', '|---|---:|---:|']
    for p in POLICIES:
        lines.append(f'| {names[p]} | {find("Full",p,None)["successes"]}/13 | {find("B0",p,None)["successes"]}/13 |')
    lines += ['', '## 酒店各轮输出', '', '| 组别与轮次 | 原选择 | 两轮确认 | 跨轮多数 | 专家首选多数 | 支持总分 | 固定组件后的支持总分 |', '|---|---|---|---|---|---|---|']
    for group in ('Full', 'B0'):
        for n in sorted({r['round'] for r in compact if r['group'] == group}):
            vals = []
            for p in POLICIES:
                r = next(r for r in compact if r['group'] == group and r['round'] == n and r['policy'] == p)
                vals.append(r['labels']['fault_type'] if r['labels'] else '无有效快照')
            lines.append('| ' + ' | '.join([f'{group} r{n}', *vals]) + ' |')
    lines += ['', 'Full原始评审四轮均为Code Defect；B0原始选择为Code Defect→Misconfiguration→Code Defect→Code Defect→Misconfiguration。Full该例没有实际记忆调分记录，重评前后首选一致。时序防抖无法凭空纠正稳定的错误；首轮锁定还可能阻止后续正确结果出现。', '',
              '专家支持总分直接复用原始raw_confidence，各专家对同一根因的支持相加，分数不是归一化概率。固定组件版本保留原首选的namespace/kind/name与system_level，仅在相同范围的已有fault_type中选择；同一专家同标签至多贡献一次，平票或缺支持保留原候选。它无需端口或应用类别的专用规则，但相关证据可能在多个专家间重复，不能把专家数量当作独立证据数量。', '',
              '## 固定组件的支持聚合：预算结果', '', '| 每题预算 | Full命中/13 | B0命中/13 |', '|---|---:|---:|']
    for b in (None,4_000_000,2_000_000,1_000_000,500_000):
        lines.append(f'| {"无额外上限" if b is None else str(b//10000)+"万"} | {find("Full","within_component_support_sum",b)["successes"]}/13 | {find("B0","within_component_support_sum",b)["successes"]}/13 |')
    lines += ['', '成本沿用完整评审后的原前缀，没有把投票计算声称为已经节省评审调用。真实执行若更早停止、跳过重评或改变后续团队，必须重新运行才可验证。', '',
              '## 实现优先级', '',
              '1. 先分离故障机制与标签：固定已证实的组件和可观察故障事实，单独记录标签候选及其来源；标签有分歧时不要自动重开所有基础排查。',
              '2. 优先试验固定组件范围的专家支持聚合，保留原评审意见用于证据审查；对推翻专家支持的评审要求指明区分两标签的新证据。不要根据当前单例调权重或阈值。',
              '3. 如果仍有标签切换，再加两轮确认或新证据触发的切换条件；这类方法控制振荡，不保证正确。',
              '4. 把“端点错误已确认”和“错误值来自env/挂载配置/镜像内置值/拼接逻辑”分别记录。证据不足时保留标签不确定性，针对配置来源发起一次辨别性查询；现有日志不能模拟新查询的效果。', '',
              '上述13题已用于观察与策略设计，因此只有开发集探索结果。应冻结策略、对Full/B0对称应用，再在独立案例上检查错误锁定、相关专家重复支持以及召回损失。生产选择逻辑未修改。', '',
              f'复现：`venv/bin/python scripts/simulate_label_stability.py "{args.simulation.resolve()}" --output NEW_OUTPUT`', '']
    (args.output / 'report.md').write_text('\n'.join(lines))
    print(json.dumps({'report': str((args.output/'report.md').resolve()),
                      'summary': [{k:v for k,v in r.items() if k!='rows'} for r in curves if r['budget_per_case'] is None]}, ensure_ascii=False, indent=2))


if __name__ == '__main__': main()
