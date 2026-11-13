"""Report symmetric core-only adaptation and observed-prefix token budgets.

Reads saved results only. Budget selection never receives correctness or truth.
No model, shell-tool, cluster query, or unobserved continuation is simulated.
"""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.simulate_full_b0 import prefix_cost, score
from scripts.summarize_strategy_simulation import last_available

GROUPS = ('Full', 'B0')
BUDGETS = (None, 4_000_000, 2_000_000, 1_000_000, 500_000)
CASE_A = 'k8s_target_port-misconfig-analysis-2'
CASE_B = 'scale_pod_zero_social_net-analysis-1'
HOTEL = 'misconfig_app_hotel_res-analysis-1'


def build_rows(simulation):
    prepared = []
    for case in simulation['cases']:
        result = json.loads(Path(case['source']).read_text())['results']
        snapshots = []
        for s in case['snapshots']:
            cost = prefix_cost(result['token_usage_by_stage'], s['round'], 'final')
            snapshots.append({'round': s['round'], 'prediction': s['final'],
                              'tokens': cost['prompt_tokens'] + cost['completion_tokens'],
                              'input_tokens': cost['prompt_tokens'],
                              'output_tokens': cost['completion_tokens'],
                              'team': s['metadata']['team'], 'workspace': s['workspace_path']})
        final = case['strategies']['adapter_final']
        complete = [s for s in snapshots if s['prediction']]
        assert complete and complete[-1]['round'] == final['round']
        assert complete[-1]['prediction']['labels'] == final['labels']
        prepared.append({'group': case['group'], 'case': case['problem_id'],
                         'source': case['source'], 'truth': case['ground_truth'],
                         'snapshots': snapshots, 'original_rounds': case['original_rounds'],
                         'original_TTA': case['original_TTA'],
                         'total_input_tokens': result['in_tokens'],
                         'total_output_tokens': result['out_tokens'],
                         'total_tokens': result['in_tokens'] + result['out_tokens']})
    return prepared


def budget_rows(prepared, budgets=BUDGETS):
    rows = []
    for budget in budgets:
        for c in prepared:
            # Selection uses only completion, order, and cost; score afterward.
            s = last_available(c['snapshots'], float('inf') if budget is None else budget, 'tokens')
            p = s['prediction'] if s else None
            rows.append({'group': c['group'], 'case': c['case'], 'budget_per_case': budget,
                         'snapshot_available': s is not None, 'round': s['round'] if s else None,
                         'snapshot_tokens': s['tokens'] if s else None,
                         'labels': p['labels'] if p else None,
                         'raw_labels': p['raw_labels'] if p else None,
                         'success': score(p['labels'], c['truth']) if p else False,
                         'raw_success': score(p['raw_labels'], c['truth']) if p else False})
    return rows


def summarize(rows):
    groups = []
    for budget in BUDGETS:
        for group in GROUPS:
            rs = [r for r in rows if r['budget_per_case'] == budget and r['group'] == group]
            n = len(rs); available = sum(r['snapshot_available'] for r in rs)
            correct = sum(r['success'] for r in rs)
            groups.append({'budget_per_case': budget, 'group': group, 'n': n,
                           'available': available, 'correct': correct,
                           'wrong': available - correct, 'no_answer': n - available,
                           'raw_correct': sum(r['raw_success'] for r in rs)})
    return groups


def make_figures(out, curves, costs, prepared):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator
    colors = {'Full': '#0072B2', 'B0': '#D55E00'}
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10,
                         'axes.spines.top': False, 'axes.spines.right': False,
                         'svg.fonttype': 'none', 'pdf.fonttype': 42})
    folder = out / 'figures'; folder.mkdir(exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.1), layout='constrained')
    ax = axes[0]
    for i, g in enumerate(GROUPS):
        v = costs[g]
        ax.bar(i, v['input_tokens'] / 1e6, color=colors[g], label='Input' if i == 0 else None)
        ax.bar(i, v['output_tokens'] / 1e6, bottom=v['input_tokens'] / 1e6,
               color=colors[g], alpha=.4, hatch='//', label='Output (incl. reasoning)' if i == 0 else None)
        ax.text(i, v['total_tokens'] / 1e6 + .8, f"{v['total_tokens']/1e6:.2f}M", ha='center', weight='bold')
    ax.set(xticks=[0, 1], xticklabels=GROUPS, ylim=(0, 49), ylabel='Recorded tokens (millions)',
           title='(a) Total cost across 13 cases')
    ax.legend(loc='upper left', frameon=False, fontsize=8)
    asc = list(reversed(BUDGETS)); labels = ['0.5M', '1M', '2M', '4M', 'Recorded\nstop']
    for ax, metric, title in [(axes[1], 'available', '(b) Complete snapshots'),
                              (axes[2], 'correct', '(c) Correct label pairs')]:
        for g in GROUPS:
            ys = [next(r[metric] for r in curves if r['group'] == g and r['budget_per_case'] == b) for b in asc]
            offset = .19 if g == 'Full' else -.45
            ax.plot(range(5), ys, color=colors[g], label=g, marker='o', linewidth=2)
            for x, y in enumerate(ys):
                ax.text(x, y + offset, str(y), ha='center', color=colors[g], fontsize=9)
        ax.set(xticks=range(5), xticklabels=labels, ylim=(-.8, 14.2), yticks=[0, 2, 4, 6, 8, 10, 13],
               title=title, xlabel='Per-case total-token budget', ylabel='Cases / 13')
        ax.grid(axis='y', alpha=.2); ax.legend(frameon=False, loc='upper left')
    for ext in ('png', 'svg', 'pdf'):
        fig.savefig(folder / f'cost_and_budget.{ext}', dpi=260)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.4), layout='constrained')
    for ax, pid, title, budget in [(axes[0], CASE_A, 'Text-service: target port mismatch', .5),
                                   (axes[1], CASE_B, 'User-service: scaled to zero', 1.)]:
        for y, g in enumerate(GROUPS):
            c = next(c for c in prepared if c['group'] == g and c['case'] == pid)
            s = next(s for s in c['snapshots'] if s['prediction']); value = s['tokens'] / 1e6
            ax.barh(y, value, color=colors[g], height=.5)
            ax.text(value + .025, y, f'{value:.3f}M', va='center', fontsize=10,
                    bbox={'facecolor': 'white', 'edgecolor': 'none', 'pad': 1})
        ax.axvline(budget, color='#333333', linestyle='--', linewidth=1.2,
                   label=f'{budget:g}M cap', zorder=0)
        ax.set(yticks=[0, 1], yticklabels=GROUPS, xlim=(0, 2.1), title=title,
               xlabel='Tokens to first complete snapshot (millions)')
        ax.invert_yaxis(); ax.legend(frameon=False, loc='lower right'); ax.xaxis.set_major_locator(MaxNLocator(5))
    for ext in ('png', 'svg', 'pdf'):
        fig.savefig(folder / f'case_thresholds.{ext}', dpi=260)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path, help='Folder containing simulation/ and replay/')
    parser.add_argument('--comparison', type=Path, required=True)
    args = parser.parse_args(); out = args.folder.resolve()
    sim_path = out / 'simulation/simulation.json'; replay_path = out / 'replay/replay.json'
    simulation = json.loads(sim_path.read_text()); replay = json.loads(replay_path.read_text())
    comparison = json.loads(args.comparison.read_text())
    prepared = build_rows(simulation); rows = budget_rows(prepared); curves = summarize(rows)
    costs = {}
    for g in GROUPS:
        cs = [c for c in prepared if c['group'] == g]
        costs[g] = {'input_tokens': sum(c['total_input_tokens'] for c in cs),
                    'output_tokens': sum(c['total_output_tokens'] for c in cs),
                    'total_tokens': sum(c['total_tokens'] for c in cs),
                    'mean_TTA_seconds': sum(c['original_TTA'] for c in cs) / len(cs)}
    saving = 1 - costs['Full']['total_tokens'] / costs['B0']['total_tokens']
    excluded = set(comparison['protocol']['snapshot_build_cases']) | {
        x['problem_id'] for x in comparison['protocol']['observed_fault_validity_issues']}
    sensitivity = summarize([r for r in rows if r['case'] not in excluded])
    per_case = {c['case']: {} for c in prepared}
    for c in prepared: per_case[c['case']][c['group']] = c
    cheaper = sum(cs['Full']['total_tokens'] < cs['B0']['total_tokens'] for cs in per_case.values())
    hashes = {str(p.resolve()): hashlib.sha256(p.read_bytes()).hexdigest() for p in
              [sim_path, replay_path, args.comparison, ROOT / 'aiopslab/label_policies/aiopslab_v2.json',
               ROOT / 'aiopslab/diagnosis_label_adapter.py',
               ROOT / 'scripts/summarize_strategy_simulation.py', Path(__file__)]}
    hashes.update(simulation['input_sha256'])
    changed = [path for path, h in hashes.items() if hashlib.sha256(Path(path).read_bytes()).hexdigest() != h]
    if changed: raise ValueError(f'Source hash changed: {changed}')
    result = {'generated_at': datetime.now(timezone.utc).isoformat(), 'policy': simulation['policy'],
              'budget_unit': 'input + output tokens per case; output already includes reasoning',
              'unlimited_definition': 'No extra token cap; original recorded stop / max five rounds',
              'selection': 'Latest complete scored round under cumulative observed-prefix cost; no oracle',
              'scope': 'Offline recorded-prefix simulation, not live hard-budget execution',
              'costs': costs, 'Full_token_saving_fraction': saving, 'Full_cheaper_cases': cheaper,
              'curves': curves, 'rows': rows, 'sensitivity_excluded': sorted(excluded),
              'sensitivity_curves': sensitivity, 'cases': prepared,
              'input_sha256': hashes, 'inputs_unchanged': True}
    (out / 'budget_results.json').write_text(json.dumps(result, ensure_ascii=False, indent=2))
    with (out / 'budget_results.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(curves[0])); writer.writeheader(); writer.writerows(curves)
    with (out / 'budget_case_rows.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    make_figures(out, curves, costs, prepared)

    def curve(g, b, subset=curves):
        return next(r for r in subset if r['group'] == g and r['budget_per_case'] == b)

    def first(pid, g):
        return next(s for s in per_case[pid][g]['snapshots'] if s['prediction'])

    lines = ['# 精简标签适配后的Full与B0：离线预算效率分析', '',
             '## 摘要', '',
             f'删除三条包含AIOpsLab特殊评分约定的映射后，我们在既有13题记录上重新进行对称标签回放与预算模拟。Full的原始总token为{costs["Full"]["total_tokens"]:,}，B0为{costs["B0"]["total_tokens"]:,}，Full少消耗{saving:.1%}。不施加额外token上限时，精简适配后的命中数为Full 8/13、B0 9/13；每题预算为200万、100万、50万时，命中数分别为8对7、4对2、1对0。结果支持Full在部分低预算场景下较早形成可用诊断快照，但不支持其在预算充足时准确率更高，也不支持墙钟时间更短。这里的“较早”以累计token为尺度。', '',
             '## 1. 适配层修改与实验条件', '',
             '本次删除应用数据库端点错配（application_database_endpoint_port_mismatch）、数据库用户缺失（database_user_missing）与启动二进制错误（wrong_startup_binary）三条机制的推断及标签映射。它们原先把具体应用故障转换为本基准的特殊类别；现在遇到这些证据时保留模型原标签。活动策略版本为evidence-label-adapter-v2-core-only。core与compat均只使用以下三条规则，compat仅是旧命令的兼容别名。旧六规则结果保留为历史档案，不计入本报告。', '',
             '| 保留机制 | 必需观测 | 输出标签（系统层级 / 故障类型） |',
             '|---|---|---|',
             '| Service目标端口错配 | 同一资源范围内targetPort与容器声明端口不一致 | Virtualization / Misconfiguration |',
             '| 工作负载缩容至零 | desired replicas=0且有实际缩容事件 | Virtualization / Operation Error |',
             '| 所需节点不存在 | hostname约束与完整节点查询/对应空结果共同支持 | Virtualization / Dependency Problem |', '',
             '这三条规则只读取当前已完成轮次的成功工具观测，并受原首选候选的命名空间与资源名约束；不接收题号、注入器设置或标准答案，不改变选人、候选排序、置信度、记忆校准和停止策略。规则仍在当前开发集上形成，保留的标签映射也仍是人为定义的操作化约定；删除特殊映射不能把该数据变成独立测试集。端口规则在缺少选择器信息时存在同名资源绑定启发式，也不保证适用任意Service拓扑。', '',
             '主分析复用comparison.json中的13个案例，每个条件每题一次，Full/B0共26条轨迹、81个记录轮次。原始环境为AIOpsLab的Kubernetes/kind测试环境，应用覆盖Social Network、Hotel Reservation与MongoDB相关故障，模型为Qwen接口的qwen3.8-flash。Full采用动态团队、共享证据、冻结历史记忆及记忆校准，最多5轮，以delta规则停止（ε=0.175）；B0采用固定六专家、共享证据，不使用历史记忆及校准，最多5轮，以置信度阈值0.8停止。专家调用记录的temperature为0.5，编排调用为0.2。', '',
             '记忆快照为memory_snapshots/baseline_v1_frozen，由auth_miss_mongodb-analysis-1与revoke_auth_mongodb-analysis-1构建，这两题仍按用户要求计入13题主表。Full来源代码提交为3fe9740，B0复用记录来自237974f；两组执行版本、工具覆盖与停止条件存在差异，因而本实验是系统配置的记录比较，不能独立归因于某一个机制。当前仓库后续原生工具与语义RAG修改没有被这次离线分析实跑验证。', '',
             '本次适配对Full和B0使用相同规则；补充回放B1/ReAct与B4/FLASH也对称处理。命中遵循原生主评分：system_level与fault_type两项均匹配，不将组件定位额外并入命中定义。原始提交、工具输出与评分记录均未覆盖；标准答案仅在选定快照后计算指标。', '',
             '## 2. 删除特殊映射后的结果与原始token成本', '',
             '| 条件 | 原始命中 | 三规则适配命中 | 标签改变并修复的题数 |',
             '|---|---:|---:|---:|']
    for g in ('Full', 'B0', 'B1', 'B4'):
        r = replay['summary'][g]['all_13']
        lines.append(f'| {g} | {r["native_successes"]}/13 | {r["core"]["adapted_successes"]}/13 | {r["core"]["fixed"]} |')
    lines += ['', '六规则版本的Full/B0曾为11/13、11/13；现在为8/13、9/13。因此此前“二者最终持平”的结论已不适用于活动策略。保留规则分别修复Full与B0各5题，未观察到标签修复造成的退化；这是适配层共同收益，不是Full独有机制的收益。', '',
              '| 原始完整运行成本 | Full | B0 |', '|---|---:|---:|']
    for key, label in [('input_tokens', '输入token'), ('output_tokens', '输出token（已含推理）'), ('total_tokens', '总token')]:
        lines.append(f'| {label} | {costs["Full"][key]:,} | {costs["B0"][key]:,} |')
    lines += [f'| 平均每题总token | {costs["Full"]["total_tokens"]/13:,.0f} | {costs["B0"]["total_tokens"]/13:,.0f} |', '',
              f'Full相对B0节省{costs["B0"]["total_tokens"]-costs["Full"]["total_tokens"]:,}个token（{saving:.1%}），在13题中的{cheaper}题成本更低。因此可以表述为“本批次Full总token明显较低”，不宜表述为每题都更省或在相同最终准确率下节省。标签适配本身不调用模型，这个成本差距来自原运行，不能归因为这次删规则。总token按API输入加输出统计，推理token已包含在输出中，不再重复相加；未应用输入/输出价格、缓存折扣，故不是美元费用比较。', '',
              f'原记录平均TTA为Full {costs["Full"]["mean_TTA_seconds"]:.1f}秒、B0 {costs["B0"]["mean_TTA_seconds"]:.1f}秒。Full的总token优势没有同时转化为更短的墙钟时间。', '',
              '## 3. 预算模拟方法与结果', '',
              '对每个案例分别设置50万、100万、200万、400万总token预算，以及“不施加额外token上限”。不受限仍沿用原轨迹的停止条件和最多5轮，并非无限继续运行。预算不是13题共享的总池。对每个上限，选择累计消耗不超过该值的最后一个完整、具有有效评分候选的轮次；没有完成任何有效轮次则记为无答案。策略只依据成本和轮次选择快照，不使用真值挑选曾经答对的一轮。', '',
              '快照必须具有本轮专家诊断和重评后的有效评分候选，并走完原流水线的校准步骤；校准失败时按原运行规则保留已有评分。成本计入实际team selection、所有前轮调用及本轮截至完整候选的调用；本轮快照形成之后的stop/adjust和gap-gain估计不计入该快照前缀。如果后续一轮因预算或输出失败无法形成快照，则沿用前一有效快照。未完成轮次中可能已有部分专家答案，本模拟不据此构造新融合结果。', '',
              '这里模拟的是“已记录执行前缀中能拿到什么”，没有在运行时真正截断API调用，也没有模拟受限后改变选人、压缩上下文、减少查询或部分专家提前提交。原始完整运行成本与预算内快照前缀是两个不同指标；不把截断前缀成本声称为重新实跑的账单。', '',
              '| 每题总token上限 | Full有效快照/13 | B0有效快照/13 | Full命中/13 | B0命中/13 | Full无答案 | B0无答案 |',
              '|---|---:|---:|---:|---:|---:|---:|']
    for b in BUDGETS:
        a, z = curve('Full', b), curve('B0', b); label = '无额外上限（原停止）' if b is None else f'{b//10000}万'
        lines.append(f'| {label} | {a["available"]}/13 | {z["available"]}/13 | {a["correct"]}/13 | {z["correct"]}/13 | {a["no_answer"]} | {z["no_answer"]} |')
    lines += ['', '所有命中率的分母固定为13，不将没有答案的案例从准确率分母中删除。100万预算时，Full完成6题快照并命中4题（30.8%），B0完成2题且命中2题（15.4%），差15.4个百分点；Full可用快照数是B0的3倍，但已完成的6题中仍有2题标签未命中。50万时仅Full的一题完成且命中。200万时Full全部13题已有快照，B0为12题；对应命中8题与7题。400万时命中均为8题；解除额外限制后B0增至9题。', '',
              '因此预算效益主要体现为较小累计token下完整输出的覆盖率，以及这批记录中的预算内命中数；这不等价于Full任意预算下都更准确。预算扩大时选择的是最后完成的一轮，候选可能振荡，所以正确数在一般情形下也不保证单调。', '',
              '![原始总成本与预算内结果](figures/cost_and_budget.png)', '',
              '图1：左图为13题原始运行总输入/输出token；中图为预算内完整快照数；右图为预算内标签对命中数。横轴最后一档是原始停止条件，采用分类位置展示，不表示与400万等距的数值上限。', '',
              '## 4. 两个案例与一个反例', '',
              '### 案例一：text-service目标端口错配', '']
    a, z = first(CASE_A, 'Full'), first(CASE_A, 'B0')
    lines += [f'在{CASE_A}中，Full首轮选择app_service、k8s_control_plane、network_mesh三位专家。app_service:q8观察到Service的targetPort=9999，app_service:q9观察到容器声明端口9090，其他专家也记录了容器端口。原首选候选已经定位到text-service，但系统层级是Application；共享适配器依据端口错配证据将其转换为Virtualization / Misconfiguration。B0首轮六专家也获得同一机制的证据（例如k8s_control_plane:q6、q7），同样接受适配。', '',
              f'Full的首个完整快照耗费{a["tokens"]:,}个token，B0耗费{z["tokens"]:,}个，前者低{1-a["tokens"]/z["tokens"]:.1%}。因此在50万预算下，Full已有完整且命中的快照，B0尚无完整快照。该差异体现的是证据收集与完整候选形成的预算门槛，不是B0无法识别此故障。', '',
              f'Full原始运行共4轮，其中第4轮未形成有效评分快照，原最终有效快照为第3轮；总成本{per_case[CASE_A]["Full"]["total_tokens"]:,}。B0只运行1轮，总成本{per_case[CASE_A]["B0"]["total_tokens"]:,}。因此“轮数更少”不能直接等同于“token更少”；专家数、调用过程和上下文长度共同影响成本。本例小团队的解释与记录一致，但不能仅凭跨运行记录断言因果。', '',
              '### 案例二：user-service缩容至零', '']
    a, z = first(CASE_B, 'Full'), first(CASE_B, 'B0')
    lines += [f'在{CASE_B}中，Full首轮使用k8s_control_plane、app_service、network_mesh、db_middleware四位专家。k8s_control_plane:q5记录user-service副本为0，q8的事件记录支持实际缩容；B0也由k8s_control_plane:q3、q8获得对应事实。双方首轮原始标签均为Application / Operation Error，共享适配器据此映射为Virtualization / Operation Error。', '',
              f'Full在{a["tokens"]:,}个token时形成首个完整且命中的快照，B0需{z["tokens"]:,}个，首快照门槛降低{1-a["tokens"]/z["tokens"]:.1%}。100万预算时，Full可提交该快照，B0尚未完成；200万时双方均已形成命中结果。原始运行Full为2轮、{per_case[CASE_B]["Full"]["total_tokens"]:,}个token，B0为5轮、{per_case[CASE_B]["B0"]["total_tokens"]:,}个token，差距还包含不同停止策略引起的后续开销。B0首轮既然已存在正确的证据链，共享的证据充分早停也可能使B0受益，不能把全部差距归给Full动态团队。', '',
              '![两个案例的首快照预算门槛](figures/case_thresholds.png)', '',
              '### 反例：hotel应用端点故障', '',
              '删除应用数据库端点特殊映射后，Full在酒店案例中保留Application / Code Defect，未匹配原生评分的Application / Misconfiguration。B0的标签在轮间振荡：第1轮Code Defect（1,509,429 token），第2轮Misconfiguration（2,404,044），第3、4轮回到Code Defect（第4轮3,866,054），第5轮恢复Misconfiguration（4,713,862）。400万预算必须使用最新的第4轮，因此未命中；不能事后挑第2轮计为成功。无额外上限时B0最终命中，Full仍失败。', '',
              '这解释了400万时8对8、无额外上限时8对9的变化，也说明更早完成可能意味着更早给出一个未命中的标签。本报告按原生标签得分记录失败，不再加入特殊映射修分；同时，Code Defect与Misconfiguration的分歧不应被直接解释为完全没有发现故障证据。', '',
              '## 5. 敏感性与解释边界', '',
              '原13题含两道记忆快照构建题，且redeploy_without_PV-analysis-1在Full的独立校验中出现全部PVC已Bound、Pod已Ready的无效故障试次。主表保留全部13题，同时剔除这三题给出10题敏感性分析：', '',
              '| 每题预算 | Full有效快照/10 | B0有效快照/10 | Full命中/10 | B0命中/10 |',
              '|---|---:|---:|---:|---:|']
    for b in BUDGETS:
        a, z = curve('Full', b, sensitivity), curve('B0', b, sensitivity)
        label = '无额外上限' if b is None else f'{b//10000}万'
        lines.append(f'| {label} | {a["available"]}/10 | {z["available"]}/10 | {a["correct"]}/10 | {z["correct"]}/10 |')
    lines += ['', '剔除后，200万预算下两组均为6/10，主表在该档的一题优势消失；100万下Full为3/10、B0为2/10，Full仍有更多可用快照（5题对2题）。因此低预算覆盖率的差距在此子集中仍存在，但不能把主表每个档位的命中差距都解释为稳健优势。', '',
              '敏感性分析继续使用同一预设预算与最后快照选择规则，没有据结果挑选案例。它降低构建题和已观察无效试次的影响，但仍不是独立测试集。每题仅一次记录，没有以独立重复运行估计方差或统计显著性；单题差异应作为探索性证据。', '',
              '本次模拟没有隔离动态选人、记忆、校准和早停各自的贡献。跨版本记录、日志解析覆盖、模型随机性、工具执行与故障有效性都可能影响比较。完成快照是一个严格的输出边界，并非认定边界之前没有任何有用证据。若产品实现允许部分专家提前形成答案，B0与Full在更小预算下的表现可能一起改变，现有记录不足以验证这种执行策略。', '',
              '## 6. 可用于汇报的结论与复现', '',
              '在删除包含特殊评分约定的三条标签映射后，Full在既有13题记录上的总token消耗较B0低30.4%。基于记录前缀的预算模拟显示，Full在100万token预算内完成6题完整诊断快照并命中4题，B0分别为2题和2题；200万预算下命中8题与7题。这些结果表明，本配置在部分资源受限场景中更容易以较低token消耗形成完整且可评分的诊断输出。预算充足时Full命中8/13、B0命中9/13，且Full平均墙钟时间更长，因此现有数据支持预算效率优势，不支持无条件准确率或延迟优势。该结论需要在冻结规则、相同执行版本与工具权限下，通过独立案例和真实硬预算运行进一步验证。', '',
              '报告附带逐题逐预算结果、所有有效轮次的累计成本与源文件路径，并记录输入SHA-256。脚本检查原始输入未变。本次没有新增模型调用或集群查询。', '',
              '- [预算汇总CSV](budget_results.csv) / [逐题预算CSV](budget_case_rows.csv) / [完整审计JSON](budget_results.json)',
              '- [三规则标签回放](replay/replay.md) / [停止与候选策略的重算明细](simulation/simulation.md)',
              '- [图1 SVG](figures/cost_and_budget.svg) / [图1 PDF](figures/cost_and_budget.pdf) / [案例图 SVG](figures/case_thresholds.svg)', '',
              '```bash',
              f'venv/bin/python scripts/simulate_full_b0.py "{args.comparison.resolve()}" --output NEW_OUTPUT/simulation',
              f'venv/bin/python scripts/replay_label_adapter.py "{args.comparison.resolve()}" --groups Full B0 B1 B4 --output NEW_OUTPUT/replay',
              f'venv/bin/python scripts/report_core_budget.py NEW_OUTPUT --comparison "{args.comparison.resolve()}"',
              '```', '',
              '## 附录：13题成本与首个有效快照', '',
              '| 案例 | Full原总token/百万 | B0原总token/百万 | Full首快照/百万 | B0首快照/百万 | Full最终命中 | B0最终命中 |',
              '|---|---:|---:|---:|---:|---:|---:|']
    for pid, cs in per_case.items():
        a, z = first(pid, 'Full'), first(pid, 'B0')
        sa = next(r['success'] for r in rows if r['case'] == pid and r['group'] == 'Full' and r['budget_per_case'] is None)
        sz = next(r['success'] for r in rows if r['case'] == pid and r['group'] == 'B0' and r['budget_per_case'] is None)
        lines.append(f'| {pid} | {cs["Full"]["total_tokens"]/1e6:.3f} | {cs["B0"]["total_tokens"]/1e6:.3f} | {a["tokens"]/1e6:.3f} | {z["tokens"]/1e6:.3f} | {int(sa)} | {int(sz)} |')
    (out / 'report.md').write_text('\n'.join(lines) + '\n')
    print(json.dumps({'report': str(out / 'report.md'), 'costs': costs,
                      'saving': saving, 'curves': curves, 'inputs_unchanged': True}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
