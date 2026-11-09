"""Stop/Adjust decision module for multi-round diagnosis.

Decision rule (paper spec, stop_rule='delta'):
  STOP  iff  Δ̂(r) < ε  or  r == R_max
  ADJUST otherwise
Baseline (stop_rule='threshold'):
  STOP  iff  p_top1(r) ≥ τ  or  r == R_max   (Δ̂ is still computed, for audit only)
  FAIL  when the workspace has no scored candidates (assessment/calibration failed),
        since Δ̂ cannot be computed from unscored state

Δ̂(r) — expected confidence gain from one more round:
  r == 1:  Δ̂ = P_close(g*) × Δp̄(g*)
  r >= 2:  Δ̂ = λ·(p_cal^r - p_cal^{r-1}) + (1-λ)·P_close(g*)·Δp̄(g*)

ADJUST steps:
  1. Detect G1 (same component, competing causes) and G3 (missing signal type).
  2. Recruit ≤2 roles for those gaps (G1 first). A gap is covered either by a pool
     role not yet in the team whose responsibility includes it, or by a new targeted
     query role; new targeted roles are also added to the expert pool for later reuse.
     The choice is made by an LLM when llm_call is given, otherwise by fixed rules.
  3. Prune: remove roles that reported no signals or whose every candidate is
     contradicted; keep roles with at least one observation still in the graph.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Literal

from openai import AsyncOpenAI

from .experts.pool import ExpertPool, ExpertRole, load_expert_pool
from .experts.team import TeamConfig


# ---------------------------------------------------------------------------
# Tuneable constants
# ---------------------------------------------------------------------------

EPSILON: float = 0.05      # stop threshold for Δ̂
TAU: float = 0.8           # top-1 confidence threshold for the stop_rule='threshold' baseline
STOP_RULES = ('delta', 'threshold')
LAMBDA: float  = 0.5       # blend weight for actual vs expected improvement
MAX_NEW_ROLES: int = 2     # max roles recruited per ADJUST round

# Cold-start priors (used when no relevant experiences exist)
_PRIOR_P_CLOSE: float = 0.40
_PRIOR_DELTA_P: float = 0.15

# system_level of the top-1 candidate → signal types its diagnosis needs (G3)
_REQUIRED_SIGNALS: dict[str, set[str]] = {
    'Hardware':         {'node_state', 'node_metrics'},
    'Operating System': {'node_state', 'node_metrics', 'system_logs'},
    'Virtualization':   {'scale_state', 'replica_events'},
    'Application':      {'app_logs', 'app_config'},
}

_SIGNAL_NAMES: dict[str, str] = {
    'node_state':     'Node 状态',
    'node_metrics':   'Node 资源指标',
    'system_logs':    '系统组件日志',
    'scale_state':    '副本数与控制器状态',
    'replica_events': '副本/控制器事件',
    'app_logs':       '应用日志',
    'app_config':     '应用配置（ConfigMap/Secret/Service）',
}

# Rule fallback: which default-catalog role is responsible for a signal type
_SIGNAL_OWNER: dict[str, str] = {
    'node_state':     'infra_host',
    'node_metrics':   'infra_host',
    'system_logs':    'infra_host',
    'scale_state':    'k8s_control_plane',
    'replica_events': 'k8s_control_plane',
    'app_logs':       'app_service',
    'app_config':     'app_service',
}


# ---------------------------------------------------------------------------
# Input / output dataclasses
# ---------------------------------------------------------------------------

@dataclass
class StopAdjustInput:
    """One-round snapshot passed into assess_stop_adjust.

    workspace        Final workspace (after calibrate_workspace or assess_workspace).
    team             Team that produced this workspace.
    round_num        1-based index of the round just completed.
    max_rounds       Hard budget ceiling; forces STOP when reached.
    pool             Expert pool to recruit from (default: YAML catalog).
    p_cal_prev       Top-1 confidence from the previous round (None for r==1).
    experiences      Records from SharedMemory.query(); used to estimate P_close / Δp̄.
    errors           {role_id: error_info} for roles that failed completely this round.
    adjust_team      False keeps the team fixed on ADJUST (static-team ablation): no recruiting or pruning.
    stop_rule        'delta' (marginal gain Δ̂ < ε) or 'threshold' (top-1 confidence ≥ tau).
    recruit_targeted False disables targeted role generation; only recruit from existing pool roles.
    llm_client       OpenAI-compatible client for LLM-based gap closure estimation.
    llm_model        Model name for gap closure estimation.
    """
    workspace:        dict
    team:             TeamConfig
    round_num:        int
    max_rounds:       int
    pool:             ExpertPool | None   = None
    p_cal_prev:       float | None        = None
    experiences:      list[dict]          = field(default_factory=list)
    errors:           dict[str, dict]     = field(default_factory=dict)
    epsilon:          float               = EPSILON
    lambda_blend:     float               = LAMBDA
    adjust_team:      bool                = True
    stop_rule:        str                 = 'delta'
    tau:              float               = TAU
    recruit_targeted: bool                = False
    llm_client:       AsyncOpenAI | None  = None
    llm_model:        str                 = 'gpt-4o-mini'

    def __post_init__(self):
        if self.stop_rule not in STOP_RULES:
            raise ValueError(f'Unknown stop rule: {self.stop_rule!r}')


@dataclass
class AdjustAction:
    """Single role-level change for the next team.

    op       'add' | 'keep' | 'remove'
    role_id  target role identifier
    reason   explanation derived from gap / evidence analysis
    role     required when op='add'
    source   for op='add': 'pool' (existing pool role) or 'targeted' (newly generated)
    gap_id   for op='add': the G1/G3 gap this role is recruited for
    """
    op:      Literal['add', 'keep', 'remove']
    role_id: str
    reason:  str
    role:    ExpertRole | None = None
    source:  Literal['pool', 'targeted'] | None = None
    gap_id:  str | None = None

    def __post_init__(self):
        if self.op not in {'add', 'keep', 'remove'}:
            raise ValueError(f'Unknown op: {self.op!r}')
        if self.op == 'add' and (self.role is None or self.source not in {'pool', 'targeted'}):
            raise ValueError("op='add' requires a role object and source 'pool' or 'targeted'")


@dataclass
class StopAdjustDecision:
    """Output of one Stop/Adjust pass.

    action         'stop' | 'adjust' | 'fail'
    forced         True when budget exhausted (suspect stop)
    top1_candidate Top-1 candidate dict (stop only)
    evidence_ids   Supporting evidence IDs for top-1 (stop only)
    provenance     Free-text root-cause summary (stop only)
    gaps           Detected G1/G3 gaps (adjust only)
    adjust_actions Ordered role changes (adjust only)
    next_team      New TeamConfig after applying actions (adjust only)
    next_pool      Pool extended with newly generated targeted roles (adjust only)
    recruitment    Audit of how roles were chosen ('llm' or 'rules', errors if any)
    delta_hat      Δ̂(r) that triggered this decision
    reasoning      Human-readable explanation
    error          Why the round's workspace is unusable (fail only)
    """
    action:         Literal['stop', 'adjust', 'fail']
    forced:         bool               = False
    top1_candidate: dict | None        = None
    evidence_ids:   list[str]          = field(default_factory=list)
    provenance:     str                = ''
    gaps:           list[dict]         = field(default_factory=list)
    adjust_actions: list[AdjustAction] = field(default_factory=list)
    next_team:      TeamConfig | None  = None
    next_pool:      ExpertPool | None  = None
    recruitment:    dict               = field(default_factory=dict)
    delta_hat:      float | None       = None
    reasoning:      str                = ''
    error:          dict | None        = None
    delta_detail:   dict               = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Workspace helpers (format produced by evidence_workspace.build_workspace)
# ---------------------------------------------------------------------------

def _sorted_candidates(workspace: dict) -> list[dict]:
    return sorted(workspace.get('candidates', {}).values(),
                  key=lambda c: (-(c.get('confidence') or 0), c['id']))


def _top1_confidence(workspace: dict) -> float | None:
    cands = _sorted_candidates(workspace)
    return cands[0].get('confidence') if cands else None


def _component_key(candidate: dict) -> tuple:
    comp = candidate['component']
    return comp['namespace'], comp['kind'], comp['name']


def _label(candidate: dict) -> str:
    comp = candidate['component']
    return f"{comp['kind']}/{comp['name']} · {candidate['system_level']} + {candidate['fault_type']}"


def _report_args(node: dict) -> list[list[str]]:
    return [r['source'].get('args', []) for r in node.get('reports', []) if isinstance(r.get('source'), dict)]


def _referenced_evidence(workspace: dict) -> set[str]:
    """Observed evidence still linked to some candidate (assessment or relation)."""
    ids = set()
    for cand in workspace.get('candidates', {}).values():
        assessment = cand.get('assessment') or {}
        ids.update(assessment.get('supporting_evidence_ids', []))
        ids.update(assessment.get('contradicting_evidence_ids', []))
    ids.update(e['target'] for e in workspace.get('relations', []) if e['type'] in {'SUPPORTS', 'CONTRADICTS'})
    return ids


# ---------------------------------------------------------------------------
# Expected gain: Δ̂(r)
# ---------------------------------------------------------------------------

def _highest_weight_gap(workspace: dict) -> dict | None:
    """g*: the open gap most likely to change the top-1 decision.

    Score: on a top-2 candidate (+2), compares against an alternative (+1),
    closing it would REFUTE a top-2 candidate (+1).
    """
    top2_ids = {c['id'] for c in _sorted_candidates(workspace)[:2]}
    best, best_score = None, -1
    for gap in workspace.get('gaps', []):
        score = 2 * (gap.get('candidate_id') in top2_ids) + bool(gap.get('compare_with'))
        score += (gap.get('beneficiary') or {}).get('direction') == 'REFUTE'
        if score > best_score:
            best, best_score = gap, score
    return best


async def _estimate_gap_stats(g_star: dict, experiences: list[dict],
                               client: AsyncOpenAI | None = None,
                               model: str = 'gpt-4o-mini') -> tuple[float, float]:
    """Estimate (P_close, Δp̄) for g* from SharedMemory experiences.

    Computes the fraction of historical gaps (across all retrieved experiences) that were
    eventually closed, as evidenced by their missing_observation appearing in observed_evidence.
    Uses LLM to judge whether a gap was closed by the evidence when client is provided,
    otherwise falls back to keyword matching.
    """
    if not experiences:
        return _PRIOR_P_CLOSE, _PRIOR_DELTA_P

    import sys
    print(f'[DEBUG] _estimate_gap_stats: client={client is not None}, model={model}', file=sys.stderr)

    closed, total = 0, 0
    for exp in experiences:
        gaps = exp.get('gaps', [])
        if not gaps:
            continue
        obs_evidence = exp.get('observed_evidence', {})

        for gap in gaps:
            missing = gap.get('missing_observation', '').strip()
            if not missing:
                continue
            total += 1
            gap_closed = False

            if client is not None:
                # Use LLM to judge gap closure
                evidence_summary = []
                for eid, evidence in list(obs_evidence.items())[:20]:  # Limit to first 20 to fit context
                    source_ref = evidence.get('source_ref', {})
                    query = source_ref.get('query', {})
                    value = evidence.get('value', '')

                    query_str = ''
                    if isinstance(query, dict):
                        verb = query.get('verb', '')
                        resource = query.get('resource', '')
                        name = query.get('name', '')
                        ns = query.get('namespace', '')
                        query_str = f"{verb} {resource} {name} -n {ns}".strip()

                    evidence_summary.append(f"- Query: `{query_str}`\n  Result: {str(value)[:200]}")

                evidence_text = '\n'.join(evidence_summary) if evidence_summary else '(无证据)'

                prompt = f"""你是一个 Kubernetes 故障诊断专家。请判断以下"缺失的观测"是否被"已收集的证据"所覆盖。

缺失的观测（Gap）:
{missing}

已收集的证据（Observed Evidence）:
{evidence_text}

判断标准：
- 如果证据中的某个查询直接回答了缺失观测的问题，则认为 Gap 被闭合
- 如果证据中的查询结果包含了缺失观测所需的信息，则认为 Gap 被闭合
- 注意：查询的资源类型、名称等关键信息必须匹配

请只回答 "YES" 或 "NO"。"""

                try:
                    response = await client.chat.completions.create(
                        model=model,
                        messages=[{'role': 'user', 'content': prompt}],
                        temperature=0,
                        max_tokens=10
                    )
                    answer = response.choices[0].message.content.strip().upper()
                    gap_closed = 'YES' in answer
                except Exception:
                    # Fallback to keyword matching on error
                    gap_closed = _keyword_match_gap(missing, obs_evidence)
            else:
                # Fallback: keyword matching
                gap_closed = _keyword_match_gap(missing, obs_evidence)

            if gap_closed:
                closed += 1

    if total == 0:
        return _PRIOR_P_CLOSE, _PRIOR_DELTA_P

    p_close = max(0.1, min(0.9, closed / total))
    return p_close, _PRIOR_DELTA_P


def _keyword_match_gap(missing: str, obs_evidence: dict) -> bool:
    """Fallback keyword-based gap closure detection."""
    import re
    missing_terms = set(re.findall(r'[a-z0-9_-]+', missing.lower()))

    for eid, evidence in obs_evidence.items():
        source_ref = evidence.get('source_ref', {}) if isinstance(evidence, dict) else {}
        query = source_ref.get('query', {}) if isinstance(source_ref, dict) else {}
        query_parts = []
        if isinstance(query, dict):
            verb = query.get('verb', '')
            resource = query.get('resource', '')
            name = query.get('name', '')
            if verb: query_parts.append(verb)
            if resource: query_parts.append(resource)
            if isinstance(name, list):
                query_parts.extend(name)
            elif name:
                query_parts.append(name)

        if query_parts:
            query_text = ' '.join(str(p) for p in query_parts).lower()
            query_terms = set(re.findall(r'[a-z0-9_-]+', query_text))
            key_terms = {t for t in missing_terms if len(t) > 2}
            if key_terms and len(key_terms & query_terms) / len(key_terms) >= 0.4:
                return True

        val = evidence.get('value', '') if isinstance(evidence, dict) else ''
        if isinstance(val, str) and val:
            val_terms = set(re.findall(r'[a-z0-9_-]+', val.lower()))
            key_terms = {t for t in missing_terms if len(t) > 2}
            if key_terms and len(key_terms & val_terms) / len(key_terms) >= 0.4:
                return True

    return False


async def delta_hat_breakdown(inp: StopAdjustInput) -> dict:
    """Every term of Δ̂(r), for audit; compute_delta_hat returns its 'delta_hat'."""
    g_star = _highest_weight_gap(inp.workspace)
    detail = {'round': inp.round_num, 'epsilon': inp.epsilon, 'lambda': inp.lambda_blend,
              'g_star': None if g_star is None else {k: g_star.get(k) for k in
                                                     ('id', 'candidate_id', 'missing_observation', 'compare_with', 'beneficiary')}}
    if g_star is None:
        return {**detail, 'delta_hat': 0.0, 'note': 'no open gap'}
    p_close, delta_p = await _estimate_gap_stats(g_star, inp.experiences, inp.llm_client, inp.llm_model)
    target = (g_star.get('compare_with') or {}).get('fault_type')
    truths = [e['ground_truth'].get('fault_type') for e in inp.experiences if e.get('ground_truth')]
    expected_gain = p_close * delta_p
    detail.update(p_close=p_close, delta_p=delta_p, expected_gain=expected_gain,
                  p_close_basis={'compare_fault_type': target, 'experience_fault_types': truths,
                                 'prior_used': not target or not truths})
    if inp.round_num == 1:
        return {**detail, 'delta_hat': expected_gain}
    p_now, p_prev = _top1_confidence(inp.workspace), inp.p_cal_prev
    actual_gain = 0.0 if p_now is None or p_prev is None else max(0.0, p_now - p_prev)
    value = inp.lambda_blend * actual_gain + (1 - inp.lambda_blend) * expected_gain
    return {**detail, 'p_cal_now': p_now, 'p_cal_prev': p_prev, 'actual_gain': actual_gain, 'delta_hat': value}


async def compute_delta_hat(inp: StopAdjustInput) -> float:
    breakdown = await delta_hat_breakdown(inp)
    return breakdown['delta_hat']


# ---------------------------------------------------------------------------
# Gap detection (G1, G3)
# ---------------------------------------------------------------------------

def detect_g1_gaps(workspace: dict) -> list[dict]:
    """Components with ≥2 competing (system_level, fault_type) hypotheses, strongest first."""
    by_comp: dict[tuple, list[dict]] = {}
    for cand in _sorted_candidates(workspace):
        by_comp.setdefault(_component_key(cand), []).append(cand)
    open_gaps = workspace.get('gaps', [])
    result = []
    for cands in by_comp.values():
        if len(cands) < 2:
            continue
        ids = {c['id'] for c in cands}
        result.append({
            'type': 'G1',
            'component': cands[0]['component'],
            'hypotheses': [{'candidate_id': c['id'], 'system_level': c['system_level'],
                            'fault_type': c['fault_type'], 'confidence': c.get('confidence')} for c in cands],
            # Unclosed workspace gaps on these candidates tell a role what to query.
            'open_gaps': [{'missing_observation': g['missing_observation'], 'args': g.get('args', [])}
                          for g in open_gaps if g['candidate_id'] in ids][:5],
        })
    result.sort(key=lambda g: -(g['hypotheses'][0]['confidence'] or 0))
    for i, gap in enumerate(result, 1):
        gap['gap_id'] = f'G1-{i}'
    return result


def _signal_type(args: list[str]) -> str | None:
    if not args:
        return None
    verb = args[0]
    resource = (args[1] if len(args) > 1 else '').split('/')[0].lower()
    namespace = args[args.index('-n') + 1] if '-n' in args[:-1] else None
    if verb == 'top' and resource.startswith(('node', 'no')):
        return 'node_metrics'
    if verb == 'logs':
        return 'system_logs' if namespace == 'kube-system' else 'app_logs'
    if resource.startswith(('node', 'no')) and not resource.startswith('ns'):
        return 'node_state'
    if resource.startswith(('event', 'ev')):
        return 'replica_events'
    if resource.startswith(('deploy', 'replicaset', 'rs', 'statefulset', 'sts', 'hpa', 'horizontalpodautoscaler')):
        return 'scale_state'
    if resource.startswith(('configmap', 'cm', 'secret', 'service', 'svc', 'endpoints', 'ep')):
        return 'app_config'
    return None


def signal_types_present(workspace: dict) -> dict[str, set[str]]:
    """{signal_type: {evidence_id, ...}} over every observed evidence node (∪E_i)."""
    present: dict[str, set[str]] = {s: set() for s in _SIGNAL_NAMES}
    for eid, node in workspace.get('evidence', {}).items():
        if node.get('kind') != 'observed':
            continue
        for args in _report_args(node):
            signal = _signal_type(args)
            if signal:
                present[signal].add(eid)
    return present


def detect_g3_gaps(workspace: dict) -> list[dict]:
    """Signal types the top-1 candidate's layer requires but no agent observed."""
    cands = _sorted_candidates(workspace)
    if not cands:
        return []
    top = cands[0]
    present = signal_types_present(workspace)
    missing = sorted(s for s in _REQUIRED_SIGNALS.get(top['system_level'], set()) if not present[s])
    if not missing:
        return []
    return [{'type': 'G3', 'gap_id': 'G3-1', 'candidate_id': top['id'], 'component': top['component'],
             'system_level': top['system_level'], 'fault_type': top['fault_type'],
             'missing_signals': missing}]


def _describe_gap(gap: dict) -> str:
    comp = gap['component']
    if gap['type'] == 'G1':
        hyps = '、'.join(f"{h['system_level']}+{h['fault_type']}" for h in gap['hypotheses'])
        return f"{comp['kind']}/{comp['name']} 上存在竞争假设：{hyps}"
    return (f"top-1 候选 {comp['kind']}/{comp['name']}（{gap['system_level']}）缺少信号："
            + '、'.join(_SIGNAL_NAMES[s] for s in gap['missing_signals']))


# ---------------------------------------------------------------------------
# Targeted role generation
# ---------------------------------------------------------------------------

def _targeted_id(gap_type: str, key: object) -> str:
    """Stable, colon-free ID (role IDs prefix evidence source IDs as '<role>:q<n>')."""
    digest = hashlib.sha256(json.dumps(key, ensure_ascii=False, sort_keys=True).encode()).hexdigest()[:8]
    return f'targeted_{gap_type.lower()}_{digest}'


def _make_g1_role(g1: dict) -> ExpertRole:
    comp = g1['component']
    labels = sorted((h['system_level'], h['fault_type']) for h in g1['hypotheses'])
    queries = '；'.join(g['missing_observation'] for g in g1['open_gaps'][:3])
    description = (
        f"定向查询角色：区分 {comp['kind']}/{comp['name']} 上的竞争假设 "
        f"{'、'.join(f'{sl}+{ft}' for sl, ft in labels)}。"
        '只取能让这些假设出现不同预期观测的证据（配置与模板差异、控制器状态、事件时间线）。'
        + (f'优先补齐：{queries}' if queries else '')
    )
    return ExpertRole(id=_targeted_id('G1', [comp, labels]), description=description, kind='targeted')


def _make_g3_role(g3: dict, signals: list[str] | None = None) -> ExpertRole:
    comp = g3['component']
    signals = signals or g3['missing_signals']
    description = (
        f"定向查询角色：为 {comp['kind']}/{comp['name']}（{g3['system_level']}+{g3['fault_type']}）"
        f"补齐当前团队完全缺失的信号：{'、'.join(_SIGNAL_NAMES[s] for s in signals)}。"
        '只做这些信号的取证，判断它们支持还是反驳该候选。'
    )
    return ExpertRole(id=_targeted_id('G3', [comp, g3['system_level'], sorted(signals)]),
                      description=description, kind='targeted')


# ---------------------------------------------------------------------------
# Recruitment: pool role or new targeted role per gap
# ---------------------------------------------------------------------------

def _recruit_by_rules(gaps: list[dict], team: TeamConfig, pool: ExpertPool, budget: int,
                      recruit_targeted: bool = False) -> list[AdjustAction]:
    actions: list[AdjustAction] = []
    taken = set(team.ids)

    def add(role: ExpertRole, source: str, gap: dict, reason: str):
        actions.append(AdjustAction('add', role.id, reason, role=role, source=source, gap_id=gap['gap_id']))
        taken.add(role.id)

    for gap in gaps:
        if len(actions) >= budget:
            break
        if gap['type'] == 'G1':
            if not recruit_targeted:
                continue  # G1 gaps require targeted roles; skip when disabled
            role = _make_g1_role(gap)
            if role.id in taken:
                continue
            # A targeted role generated earlier for the same gap is reused from the pool.
            source = 'pool' if role.id in pool else 'targeted'
            add(pool.get_role(role.id) if source == 'pool' else role, source, gap, _describe_gap(gap))
            continue
        uncovered = []
        for signal in gap['missing_signals']:
            owner = _SIGNAL_OWNER.get(signal)
            if owner and owner in pool and owner not in taken and len(actions) < budget:
                add(pool.get_role(owner), 'pool', gap, f'{_describe_gap(gap)}；{owner} 负责{_SIGNAL_NAMES[signal]}')
            elif not owner or owner not in taken:
                uncovered.append(signal)
        if uncovered and len(actions) < budget and recruit_targeted:
            role = _make_g3_role(gap, uncovered)
            if role.id not in taken:
                source = 'pool' if role.id in pool else 'targeted'
                add(pool.get_role(role.id) if source == 'pool' else role, source, gap, _describe_gap(gap))
    return actions


def _validate_recruits(data, gaps: list[dict], team: TeamConfig, pool: ExpertPool, budget: int,
                       *, recruit_targeted: bool) -> list[AdjustAction]:
    if not isinstance(data, dict) or set(data) != {'recruits'} or not isinstance(data['recruits'], list):
        raise ValueError('Recruitment requires only a recruits array')
    if len(data['recruits']) > budget:
        raise ValueError(f'At most {budget} roles may be recruited')
    by_id = {g['gap_id']: g for g in gaps}
    taken, actions = set(team.ids), []
    for item in data['recruits']:
        if not isinstance(item, dict) or not {'gap_id', 'source', 'reason'} <= set(item):
            raise ValueError('Each recruit needs gap_id, source and reason')
        gap = by_id.get(item['gap_id'])
        if gap is None:
            raise ValueError(f"Unknown gap_id: {item['gap_id']!r}")
        if not isinstance(item['reason'], str) or not item['reason'].strip():
            raise ValueError('Each recruit needs a reason')
        if item['source'] == 'pool':
            if set(item) != {'gap_id', 'source', 'role_id', 'reason'}:
                raise ValueError("source='pool' requires role_id")
            if item['role_id'] not in pool:
                raise ValueError(f"role_id not in pool: {item['role_id']!r}")
            role = pool.get_role(item['role_id'])
        elif item['source'] == 'targeted':
            if not recruit_targeted:
                raise ValueError('Targeted role generation is disabled')
            if set(item) != {'gap_id', 'source', 'description', 'reason'}:
                raise ValueError("source='targeted' requires description")
            if not isinstance(item['description'], str) or not item['description'].strip():
                raise ValueError('Targeted role needs a description')
            role = ExpertRole(id=_targeted_id(gap['type'], [gap['component'], item['description'].strip()]),
                              description=item['description'].strip(), kind='targeted')
        else:
            raise ValueError("source must be 'pool' or 'targeted'")
        if role.id in taken:
            raise ValueError(f'Role already in the next team: {role.id}')
        taken.add(role.id)
        actions.append(AdjustAction('add', role.id, item['reason'], role=role,
                                    source=item['source'], gap_id=gap['gap_id']))
    return actions


async def _recruit_by_llm(gaps, team, pool, budget, llm_call, recruit_targeted: bool = False) -> list[AdjustAction]:
    candidates = [r for r in pool.roles if r.id not in team.ids]

    # Filter gaps based on recruit_targeted flag (same as rules recruitment)
    filtered_gaps = []
    for gap in gaps:
        if gap['type'] == 'G1' and not recruit_targeted:
            continue  # Skip G1 gaps when targeted recruitment is disabled
        filtered_gaps.append(gap)

    # If no gaps remain after filtering, return empty list
    if not filtered_gaps:
        return []

    payload = {
        'budget': budget,
        'gaps': [{'gap_id': g['gap_id'], 'type': g['type'], 'summary': _describe_gap(g),
                  **({'open_gaps': g['open_gaps']} if g['type'] == 'G1' else
                     {'missing_signals': [_SIGNAL_NAMES[s] for s in g['missing_signals']]})} for g in filtered_gaps],
        'current_team': [{'role_id': r.id, 'description': r.description} for r in team.roles],
        'available_pool_roles': [{'role_id': r.id, 'kind': r.kind, 'description': r.description}
                                 for r in candidates],
    }

    targeted_instruction = (
        '没有合适的池内角色时，可用 source="targeted" 新建定向查询角色，'
        '用 description 说明负责的组件、要区分的假设或要补齐的信号，以及优先执行的只读查询方向。'
        if recruit_targeted
        else '只允许使用 source="pool" 从 available_pool_roles 中招募现有角色。'
    )

    messages = [{'role': 'system', 'content':
        '你是诊断团队的调整者。上一轮诊断后仍有未解决的结构性缺口：G1 表示同一组件上存在竞争的根因假设，'
        'G3 表示 top-1 候选所需的某类信号没有任何专家取到。为这些缺口招募下一轮的新角色。'
        f'最多招募 {budget} 个角色，G1 优先于 G3；当前团队已有的角色不能重复招募。'
        '若 available_pool_roles 中某个角色的职责范围明确覆盖该缺口（包括以前生成的 kind=targeted 角色），'
        '用 source="pool" 并给出其 role_id。'
        f'{targeted_instruction}'
        '不要为了凑数招募与缺口无关的角色；某缺口已能由现有团队覆盖时可以不招募。'
        '只返回 JSON，例如 {"recruits":[{"gap_id":"G3-1","source":"pool","role_id":"池中角色ID","reason":"简短理由"}]}。'},
        {'role': 'user', 'content': json.dumps(payload, ensure_ascii=False)}]
    return _validate_recruits(json.loads(await llm_call(messages)), filtered_gaps, team, pool, budget,
                              recruit_targeted=recruit_targeted)


# ---------------------------------------------------------------------------
# Prune logic
# ---------------------------------------------------------------------------

def _prune_actions(team: TeamConfig, workspace: dict, errors: dict[str, dict]) -> list[AdjustAction]:
    """remove: no signals, or every voted candidate contradicted; keep: an observation still in the graph."""
    reported: dict[str, set[str]] = {}
    for eid, node in workspace.get('evidence', {}).items():
        if node.get('kind') == 'observed':
            for report in node.get('reports', []):
                reported.setdefault(report['agent_id'], set()).add(eid)
    voted: dict[str, set[str]] = {}
    for vote in workspace.get('votes', []):
        voted.setdefault(vote['source'], set()).add(vote['target'])
    referenced = _referenced_evidence(workspace)
    candidates = workspace.get('candidates', {})

    def contradicted(cid: str) -> bool:
        cand = candidates.get(cid)
        if cand is None:
            return True
        assessment = cand.get('assessment') or {}
        return cand.get('confidence') == 0 or (
            bool(assessment.get('contradicting_evidence_ids')) and not assessment.get('supporting_evidence_ids'))

    actions = []
    for role in team.roles:
        signals = reported.get(role.id, set())
        if not signals:
            why = f"执行失败：{errors[role.id].get('message', '')[:120]}" if role.id in errors else '未报告任何信号'
            actions.append(AdjustAction('remove', role.id, why))
        elif voted.get(role.id) and all(contradicted(cid) for cid in voted[role.id]):
            actions.append(AdjustAction('remove', role.id, '其提出的所有候选均被反驳'))
        elif signals & referenced:
            actions.append(AdjustAction('keep', role.id, f'{len(signals & referenced)} 条观测仍在证据图中'))
        else:
            actions.append(AdjustAction('remove', role.id, '其观测均未被任何候选引用'))
    return actions


def apply_adjustments(team: TeamConfig, actions: list[AdjustAction]) -> TeamConfig:
    roles = list(team.roles)
    for action in actions:
        if action.op == 'add' and action.role_id not in {r.id for r in roles}:
            roles.append(action.role)
        elif action.op == 'remove':
            roles = [r for r in roles if r.id != action.role_id]
    return TeamConfig.from_roles(roles)


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def _workspace_error(workspace: dict) -> dict | None:
    for key in ('assessment_error', 'calibration_error'):
        if workspace.get(key):
            return {'stage': key, **workspace[key]}
    cands = workspace.get('candidates', {})
    if not cands:
        return {'stage': 'workspace', 'message': 'No candidates'}
    unscored = [cid for cid, c in cands.items() if c.get('confidence') is None]
    if unscored:
        return {'stage': 'workspace', 'message': f'{len(unscored)} candidates have no confidence'}
    return None


def _stop(inp: StopAdjustInput, delta: float, forced: bool, why: str) -> StopAdjustDecision:
    cands = _sorted_candidates(inp.workspace)
    if not cands:
        return StopAdjustDecision('stop', forced=forced, delta_hat=delta, reasoning=why + '，但无候选')
    top = cands[0]
    evidence_ids = list((top.get('assessment') or {}).get('supporting_evidence_ids', []))
    provenance = f"根因：{_label(top)}；置信度 {top.get('confidence') or 0:.2f}；支持证据 {len(evidence_ids)} 条"
    return StopAdjustDecision('stop', forced=forced, top1_candidate=top, evidence_ids=evidence_ids,
                              provenance=provenance, delta_hat=delta, reasoning=why + '，输出 top-1')


async def assess_stop_adjust(inp: StopAdjustInput, llm_call=None) -> StopAdjustDecision:
    """llm_call(messages) -> JSON text chooses recruits; without it (or if it fails) rules are used."""
    error = _workspace_error(inp.workspace)
    if error is not None:
        return StopAdjustDecision('fail', error=error,
                                  reasoning=f"本轮 workspace 不可用（{error['stage']}），无法计算 Δ̂")
    detail = await delta_hat_breakdown(inp)
    delta = detail['delta_hat']
    forced = inp.round_num >= inp.max_rounds
    if inp.stop_rule == 'threshold':
        p_top = _top1_confidence(inp.workspace) or 0.0
        detail = {**detail, 'stop_rule': 'threshold', 'tau': inp.tau, 'p_top1': p_top}
        done = p_top >= inp.tau
        why = f"p_top1={p_top:.3f}{' ≥' if done else ' <'} τ={inp.tau:.3f}"
    else:
        detail = {**detail, 'stop_rule': 'delta'}
        done = delta < inp.epsilon
        why = f"Δ̂={delta:.3f}{' <' if done else ' ≥'} ε={inp.epsilon:.3f}"
    if done or forced:
        decision = _stop(inp, delta, forced, why if done else why + ' (达到轮次上限)')
        decision.delta_detail = detail
        return decision

    if not inp.adjust_team:
        return StopAdjustDecision('adjust', next_team=inp.team, recruitment={'method': 'static', 'added': []},
                                  delta_hat=delta, delta_detail=detail,
                                  reasoning=f"{why}，继续下一轮；静态团队，不调整角色")

    pool = inp.pool or load_expert_pool()
    gaps = detect_g1_gaps(inp.workspace) + detect_g3_gaps(inp.workspace)
    prune = _prune_actions(inp.team, inp.workspace, inp.errors)
    recruitment: dict = {'method': 'none'}
    recruits: list[AdjustAction] = []
    if gaps:
        recruitment = {'method': 'rules'}
        if llm_call is not None:
            try:
                recruits = await _recruit_by_llm(gaps, inp.team, pool, MAX_NEW_ROLES, llm_call, recruit_targeted=inp.recruit_targeted)
                recruitment = {'method': 'llm'}
            except Exception as exc:  # record and fall back so the round can still proceed
                recruitment = {'method': 'rules', 'llm_error': {'type': type(exc).__name__, 'message': str(exc)}}
        if recruitment['method'] == 'rules':
            recruits = _recruit_by_rules(gaps, inp.team, pool, MAX_NEW_ROLES, recruit_targeted=inp.recruit_targeted)
    recruitment['added'] = [{'role_id': a.role_id, 'source': a.source, 'gap_id': a.gap_id} for a in recruits]

    actions = recruits + prune
    next_team = apply_adjustments(inp.team, actions)
    if not len(next_team):
        # Never leave an empty team: fall back to keeping the current one.
        actions = recruits + [AdjustAction('keep', r.id, '避免空团队') for r in inp.team.roles]
        next_team = apply_adjustments(inp.team, actions)
    next_pool = pool.add(*(a.role for a in recruits if a.source == 'targeted'))

    removed = [a.role_id for a in prune if a.op == 'remove']
    reasoning = (f"{why}，继续调整；"
                 f"G1×{sum(g['type'] == 'G1' for g in gaps)} G3×{sum(g['type'] == 'G3' for g in gaps)}；"
                 f"新增 {[a.role_id for a in recruits]}；移除 {removed}")
    return StopAdjustDecision('adjust', gaps=gaps, adjust_actions=actions, next_team=next_team,
                              next_pool=next_pool, recruitment=recruitment, delta_hat=delta, delta_detail=detail,
                              reasoning=reasoning)
