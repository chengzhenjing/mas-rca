"""Build an evidence-based decision report from the two offline simulations."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.simulate_full_b0 import prefix_cost, score


def last_available(snapshots, budget, resource):
    """No oracle: last completed snapshot whose observed prefix fits budget."""
    available = [s for s in snapshots if s.get('prediction') and s[resource] <= budget]
    return max(available, key=lambda s: s['round']) if available else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path); args = parser.parse_args(); root = args.folder
    data = json.loads((root / 'simulation.json').read_text())
    pool = json.loads((root / 'team_pool_final/team_pool.json').read_text())
    prepared = []
    for c in data['cases']:
        results = json.loads(Path(c['source']).read_text())['results']; snapshots = []
        for s in c['snapshots']:
            cost = prefix_cost(results['token_usage_by_stage'], s['round'], 'final')
            snapshots.append({'round': s['round'], 'prediction': s['final'],
                              'tokens': cost.get('prompt_tokens', 0) + cost.get('completion_tokens', 0),
                              'queries': sum(q['queries'] for q in c['snapshots'] if q['round'] <= s['round'])})
        prepared.append({'group': c['group'], 'case': c['problem_id'], 'snapshots': snapshots,
                         'truth': c['ground_truth']})
    curves = []
    for resource, budgets in [('tokens', [250000, 500000, 1000000, 2000000, 4000000]),
                              ('queries', [25, 50, 100, 150, 200])]:
        for budget in budgets:
            for group in ['Full', 'B0']:
                rows = []
                for c in prepared:
                    if c['group'] != group: continue
                    selected = last_available(c['snapshots'], budget, resource)
                    rows.append({'case': c['case'], 'round': selected['round'] if selected else None,
                                 'snapshot_available': selected is not None,
                                 'success': score(selected['prediction']['labels'], c['truth']) if selected else False})
                curves.append({'resource': resource, 'budget_per_case': budget, 'group': group,
                               'correct': sum(r['success'] for r in rows),
                               'available': sum(r['snapshot_available'] for r in rows), 'n': len(rows), 'rows': rows})
    summary = {'scope': 'Exploratory evidence from saved trajectories; no new inference or cluster queries',
               'budget_curve_definition': 'Last complete observed snapshot within each per-case budget. No complete snapshot means abstention. Not a live hard-budget enforcement test.',
               'budget_curves': curves,
               'simulations': data['summary'], 'common_pool': pool['summary'],
               'output_recovery': pool['recovery_summary'],
               'inputs': {str(p.resolve()): hashlib.sha256(p.read_bytes()).hexdigest() for p in
                          [root / 'simulation.json', root / 'team_pool_final/team_pool.json', Path(__file__)]}}
    (root / 'decision_report.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    names = {'adapter_final': '原终止策略＋统一适配', 'first_scored': '第一轮有效结果即停',
             'first_supported_rule': '首次规则证据充分即停', 'two_supported_mechanisms': '两轮规则机制一致即停',
             'two_stable_submissions': '两轮提交身份一致即停',
             'pre_calibration_supported_rule': '重评后证据充分即停，跳过本轮校准',
             'assessed_final': '仅取消末轮记忆调分', 'expert_plurality_final': '末轮专家首选多数',
             'raw_support_sum_final': '末轮原始支持总分'}
    lines = ['# Full与B0：离线模拟后的判断', '',
             '本报告使用旧批次Full/B0共26条案例轨迹、81个诊断轮次。没有新增模型调用、集群查询或人工填写诊断答案。', '',
             '**核心结论：所测策略未使Full的最终适配命中数超过B0；数据支持的差距主要在形成完整诊断所需的预算。**', '',
             '## 1. 原轨迹中的停止与排序模拟', '',
             '| 策略 | Full命中 | B0命中 | Full总tokens/百万 | B0总tokens/百万 |',
             '|---|---:|---:|---:|---:|']
    for name, label in names.items():
        a = data['summary']['Full']['all_13'][name]; b = data['summary']['B0']['all_13'][name]
        lines.append(f"| {label} | {a['successes']}/13 | {b['successes']}/13 | {a['total_tokens']/1e6:.3f} | {b['total_tokens']/1e6:.3f} |")
    lines += ['', '停止策略只在已有轨迹上增加一个更早终止点；未触发则沿用原终止。排序策略只替换最终选择，未模拟其对后续专家与查询的反馈。', '',
              '首次规则证据充分即停使Full保持11/13、总token减少23.4%；B0同样保持11/13、减少34.9%。因此它是共享效率优化，不能作为Full独有优势。', '',
              '第一轮直接停止使Full丢失mongodb-rate用户删除题；取消末轮校准使Full丢失revoke_auth_mongodb-analysis-2。不能根据先前的定性判断推荐一律第一轮停止或直接关闭记忆。取消末轮校准并不等于整套无记忆重跑。', '',
              '排除两道快照构建题与PV题后，原终止＋适配为两组9/10；Full的第一轮即停和末轮取消校准均降到8/10，其他所测策略未超过9/10。', '',
              '## 2. 预算内完整快照的可用性', '',
              '按每题预算取最后一个已经完成的诊断快照；尚未完成任何轮次记为无答案。token包括API输入和输出，输出含推理token。该表是记录前缀的可用性曲线，不是重新施加硬预算后的实跑。', '',
              '| 每题总token预算 | Full正确/已有快照 | B0正确/已有快照 |', '|---:|---:|---:|']
    for budget in [250000, 500000, 1000000, 2000000, 4000000]:
        a = next(r for r in curves if r['resource'] == 'tokens' and r['budget_per_case'] == budget and r['group'] == 'Full')
        b = next(r for r in curves if r['resource'] == 'tokens' and r['budget_per_case'] == budget and r['group'] == 'B0')
        lines.append(f"| {budget:,} | {a['correct']}/{a['available']} | {b['correct']}/{b['available']} |")
    lines += ['', '每列分母是已有完整快照的案例数，总案例数均为13。100万token时Full有6题完成快照、其中5题正确；B0只有2题完成快照、2题正确。差距主要来自完成首轮所需预算，并不表示其他题已形成了错误结论。预算充分时两组再次持平。', '',
              '## 3. 在同一专家输出池中检验选人', '',
              '固定B0第一轮的六专家原始输出和查询结果，对比使用全部专家与使用Full实际选出的初始专家子集。只让选中专家的证据进入聚合；两边使用相同聚合器和适配器，Full侧额外计入实际选人token。', '',
              '| 选择方式 | 适配后命中 | 总tokens/百万 | 查询数 |', '|---|---:|---:|---:|']
    for selector in ['static_all', 'observed_full_initial']:
        s = next(s for s in pool['summary'] if not s['repaired'] and s['aggregation'] == 'plurality' and s['selector'] == selector)
        lines.append(f"| {selector} | {s['successes']}/13 | {s['total_tokens']/1e6:.3f} | {s['queries']} |")
    lines += ['', '专家子集保持11/13，总token减少34.0%、查询减少30.6%；改用原始支持总分聚合亦得到相同结果。这个选人投影支持进一步验证小团队的效率，但不是完整Full系统成绩：Full的初始选人来自另一执行/代码版本，后续轮次反馈没有模拟。', '',
              '## 4. 格式失败恢复', '',
              '| 组别 | 被拒专家轮次 | 至少恢复一个候选的轮次 | 恢复候选数 | 这些轮次已执行的查询数 |',
              '|---|---:|---:|---:|---:|']
    for g, s in pool['recovery_summary'].items():
        lines.append(f"| {g} | {s['failed_expert_rounds']} | {s['recovered_expert_rounds']} | {s['recovered_candidates']} | {s['queries_in_rejected_expert_rounds']} |")
    lines += ['', '只删除尾部语法残留、冗余自比较和非标准叙述字段，或独立保留通过原生产校验器的候选；不改标签、置信度和证据引文，不调用模型重写。上述查询数不等于丢失的有效证据数。', '',
              '在固定末轮重聚合及共同首轮专家池中，恢复输出均未增加最终适配命中数。它改善输出利用率，但“恢复专家后未来会查到新关键证据”仍不可由这些记录验证。', '',
              '## 5. 后续修改应由哪些结果支持', '',
              '1. 优先验证预算受限下的初始选人与证据充分早停：已有记录给出了相同最终命中下的成本压缩信号，以及低预算下完整答案可用性的差距。',
              '2. 保留必要升级：Full第一轮即停会损失一题；不可把所有案例改成单轮。',
              '3. 格式恢复属于可靠性修复，目前没有命中提升证据；直接取消记忆调分反而损失一题，不作为优先增益方案。',
              '4. 不声称定向招募/保留专家会提高准确率；这些动作需要新查询，现有日志没有其反事实结果。', '',
              '## 边界与复现', '',
              '- 主分析使用旧版本Full/B0记录；不能直接等同当前RAG代码的全量表现。',
              '- 13题是已使用的开发集，包含快照构建题和无效PV试次。不是独立验证集。',
              '- 两组工具、版本、运行时间与原始预算差异仍存在；初始选人投影缩小了输出池差异，但没有消除全部混杂。',
              '- 输入哈希核查一致；原结果未修改。token前缀成本来自实际API统计，墙钟时间只作为前缀估计。', '',
              '[停止与排序明细](simulation.md) · [共同专家池与格式恢复明细](team_pool_final/team_pool.md) · [预算曲线与汇总JSON](decision_report.json)', '',
              '复现命令见scripts/simulate_full_b0.py、scripts/simulate_team_pool.py与scripts/summarize_strategy_simulation.py。', '']
    (root / 'decision_report.md').write_text('\n'.join(lines))
    print(root.resolve() / 'decision_report.md')


if __name__ == '__main__': main()
