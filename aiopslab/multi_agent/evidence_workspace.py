"""Merge expert JSON and optionally assess shared evidence through an injected LLM call."""

import hashlib
import copy
import json
import math
import re
from datetime import datetime

# Reason recorded on gaps closed by rule because they cannot change the top-1 ranking.
LOW_IMPACT_REASON = '低影响缺口，不影响top-1排序'


def _id(prefix, value):
    text = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'))
    return prefix + ':' + hashlib.sha256(text.encode()).hexdigest()[:24]


def _text(value):
    return re.sub(r'\s+', ' ', value).strip()


def _check_window(window):
    if not isinstance(window, dict) or set(window) != {'start', 'end'}:
        raise ValueError('Missing observation time range')
    start, end = [datetime.fromisoformat(window[k].replace('Z', '+00:00')) for k in ('start', 'end')]
    if start.tzinfo is None or end.tzinfo is None or start > end:
        raise ValueError('Invalid observation time range')


def _key(root):
    component = root['component']
    if not isinstance(component, dict) or set(component) != {'namespace', 'kind', 'name'}:
        raise ValueError('component requires namespace, kind, name')
    values = [component['kind'], component['name'], root['system_level'], root['fault_type']]
    if any(not isinstance(v, str) or not v.strip() for v in values):
        raise ValueError('Component and candidate labels must be nonempty strings')
    if not re.fullmatch(r'[A-Z][A-Za-z0-9]*', component['kind']) or any(c.isspace() for c in component['name']):
        raise ValueError('Use canonical API Kind and a resource name without whitespace')
    if component['namespace'] is not None and (not isinstance(component['namespace'], str)
                                              or not component['namespace'].strip()):
        raise ValueError('Invalid component namespace')
    return (component['namespace'], *values)


def build_workspace(expert_outputs):
    """Input: {agent_id: {candidates: [...], scope?: {...}, error?: {...}}}, or its JSON string.

    Stable IDs support rebuilding the same deployment over multiple rounds. This function never
    executes tools or silently repairs model output. Probe metadata must come from the tool layer.
    """
    if isinstance(expert_outputs, str):
        expert_outputs = json.loads(expert_outputs)
    if not isinstance(expert_outputs, dict):
        raise ValueError('Expected expert JSON keyed by agent ID')
    expert_outputs = copy.deepcopy(expert_outputs)
    scopes = {json.dumps(v['scope'], sort_keys=True) for v in expert_outputs.values()
              if isinstance(v, dict) and v.get('scope') is not None}
    if len(scopes) > 1:
        raise ValueError('Cannot merge different deployment scopes')
    scope = json.loads(next(iter(scopes))) if scopes else None
    candidates, evidence, relations, votes = {}, {}, {}, []
    errors, excluded_evidence, excluded_gaps, closed_gaps = [], [], [], []
    proposed = []

    def edge(candidate_id, evidence_id, relation, origin):
        key = (candidate_id, evidence_id, relation)
        item = relations.setdefault(key, {'source': candidate_id, 'target': evidence_id,
                                          'type': relation, 'asserted_by': []})
        if origin not in item['asserted_by']:
            item['asserted_by'].append(origin)

    for agent, output in expert_outputs.items():
        if not isinstance(agent, str):
            raise ValueError('Agent IDs must be strings')
        if not isinstance(output, dict) or not isinstance(output.get('candidates'), list):
            errors.append({'agent_id': agent, 'reason': 'Missing candidate array', 'output': output})
            continue
        if output.get('error'):
            errors.append({'agent_id': agent, 'error': output['error']})
        seen = set()
        for index, candidate in enumerate(output['candidates']):
            origin = {'agent_id': agent, 'candidate_index': index}
            try:
                root = candidate['root_cause']
                key = _key(root)
                if scope is not None and key[0] not in (None, scope['namespace']):
                    raise ValueError('Candidate is outside the deployment namespace')
                probability = candidate['raw_confidence']
                if type(probability) not in (int, float) or not math.isfinite(probability) or not 0 <= probability <= 1:
                    raise ValueError('Invalid raw confidence')
                if key in seen:
                    raise ValueError('Duplicate candidate from the same agent')
                if not isinstance(candidate['evidence'], list) or not isinstance(candidate['evidence_gaps'], list):
                    raise ValueError('Evidence and gaps must be arrays')
            except (KeyError, TypeError, ValueError) as exc:
                errors.append({**origin, 'reason': str(exc)})
                continue
            seen.add(key)
            cid = _id('candidate', [scope, key])
            candidates.setdefault(cid, {'id': cid, 'component': root['component'],
                                        'system_level': root['system_level'], 'fault_type': root['fault_type'],
                                        'gap_ids': [], 'confidence': None})
            votes.append({'source': agent, 'target': cid, 'type': 'VOTES', 'raw_confidence': probability,
                          'candidate_index': index})
            for fact in candidate['evidence']:
                try:
                    quote = fact['observation']
                    relation = {'SUPPORTS': 'SUPPORTS', 'REFUTES': 'CONTRADICTS'}[fact['relation']]
                    if not isinstance(quote, str) or not quote.strip():
                        raise ValueError('Empty observation')
                    if not isinstance(fact.get('source'), dict) or not isinstance(fact.get('time_range'), dict):
                        raise ValueError('Missing tool provenance or time range')
                    _check_window(fact['time_range'])
                    if fact.get('scope') is not None and scope is not None and fact['scope'] != scope:
                        raise ValueError('Observation belongs to another deployment')
                    ref = fact.get('source_ref') or {'kind': 'query_excerpt', 'source': fact['source'],
                                                   'excerpt': _text(quote)}
                    window = fact.get('observed_time_range', fact['time_range'])
                    if window is None:
                        if ref.get('kind') != 'snapshot_field' or not ref.get('uid') or not ref.get('resource_version'):
                            raise ValueError('Timeless observations need a versioned resource snapshot')
                    else:
                        _check_window(window)
                    value = fact.get('value', _text(quote))
                    eid = _id('evidence', [fact.get('scope', scope), ref, window, value])
                    node = evidence.setdefault(eid, {'id': eid, 'kind': 'observed', 'source_ref': ref,
                                                     'verification': 'tool_metadata' if fact.get('observation_id') else 'provided_provenance',
                                                     'time_range': window, 'value': value,
                                                     'scope': fact.get('scope', scope), 'reports': [], 'coverage': []})
                    report = {**origin, 'source_id': fact.get('source_id'), 'observation': quote,
                              'observation_id': fact.get('observation_id'),
                              'source': fact['source'], 'collected_time_range': fact['time_range']}
                    if report not in node['reports']:
                        node['reports'].append(report)
                    coverage = fact.get('coverage')
                    if coverage and coverage not in node['coverage']:
                        node['coverage'].append(coverage)
                    edge(cid, eid, relation, {**origin, 'source_id': fact.get('source_id')})
                except (KeyError, TypeError, ValueError, AttributeError) as exc:
                    excluded_evidence.append({**origin, 'reason': str(exc), 'evidence': fact})
            for gap in candidate['evidence_gaps']:
                proposed.append((cid, key, origin, gap))

    gaps = {}
    for cid, key, origin, gap in proposed:
        try:
            if not isinstance(gap, dict) or not all(k in gap for k in ('missing_observation', 'tool', 'args', 'decision_impact')):
                raise ValueError('Malformed gap')
            if any(not isinstance(gap[k], str) or not gap[k].strip() for k in ('missing_observation', 'decision_impact')):
                raise ValueError('Gap needs missing observation and decision impact')
            if re.search(r'注入(?:的)?(?:目标|对象)|故障注入配置|标准答案|ground[ _-]?truth|'
                         r'injection[ _-]?target|faulty_service|expected_(?:system_level|fault_type)',
                         gap['missing_observation'] + ' ' + ' '.join(gap['args']), re.I):
                raise ValueError('Forbidden experiment control information')
            execution = gap.get('execution') or {}
            if execution.get('tool') != gap['tool'] or execution.get('args') != gap['args']:
                raise ValueError('Missing or mismatched tool execution check')
            comparison = gap.get('compare_with')
            if comparison is not None:
                if not isinstance(comparison, dict) or set(comparison) != {'system_level', 'fault_type'}:
                    raise ValueError('Malformed compare_with')
                other_key = (*key[:3], comparison['system_level'], comparison['fault_type'])
                if other_key == key:
                    raise ValueError('Cannot compare a candidate with itself')
            # Match only explicit complete observations, never a partial excerpt of a broad query.
            matches = [eid for eid, node in evidence.items() if node['kind'] == 'observed'
                       and node['scope'] == execution.get('scope', scope)
                       and any(c.get('complete') and c.get('request_key') == execution.get('request_key')
                               and c.get('request_key') for c in node['coverage'])]
            if matches and len({_id('value', evidence[eid]['value']) for eid in matches}) == 1:
                closed_gaps.append({**origin, 'candidate_id': cid, 'gap': gap, 'evidence_ids': matches,
                                    'reason': 'Already available in shared evidence'})
                continue
            if execution.get('status') != 'available':
                raise ValueError(execution.get('reason') or 'Gap data access is not verified')
            request = {'tool': gap['tool'], 'args': gap['args'], 'request_key': execution.get('request_key')}
            request_identity = {'tool': gap['tool'], 'request_key': request['request_key']} if request['request_key'] else request
            gid = _id('gap', [cid, request_identity, _text(gap['missing_observation']), comparison])
            item = gaps.setdefault(gid, {'id': gid, 'candidate_id': cid,
                                         'missing_observation': gap['missing_observation'], **request,
                                         'priority': 'normal', 'proposals': []})
            proposal = {**origin, 'decision_impact': gap['decision_impact'],
                       'execution': {k: v for k, v in execution.items() if k != 'output'}}
            # Preserve beneficiary if present
            if 'beneficiary' in gap:
                proposal['beneficiary'] = gap['beneficiary']
            item['proposals'].append(proposal)
            # Set beneficiary at gap level if all proposals agree
            if 'beneficiary' in gap and 'beneficiary' not in item:
                item['beneficiary'] = gap['beneficiary']
            elif 'beneficiary' in gap and 'beneficiary' in item:
                # Multiple proposals: keep if they agree, otherwise mark as conflicting
                if item['beneficiary'] != gap['beneficiary']:
                    item['beneficiary'] = {'candidate': 'conflicting', 'direction': 'conflicting',
                                          'reason': 'Multiple experts provided different beneficiaries'}
            if comparison:
                item['compare_with'] = comparison
            if gid not in candidates[cid]['gap_ids']:
                candidates[cid]['gap_ids'].append(gid)
            rid = _id('required', [scope, request_identity, _text(gap['missing_observation'])])
            evidence.setdefault(rid, {'id': rid, 'kind': 'required', 'request': request,
                                      'missing_observation': gap['missing_observation']})
            item['required_observation_id'] = rid
            edge(cid, rid, 'MISSING', {**origin, 'gap_id': gid})
        except (KeyError, TypeError, ValueError) as exc:
            excluded_gaps.append({**origin, 'candidate_id': cid, 'gap': gap, 'reason': str(exc)})

    return {'scope': scope, 'agents': list(expert_outputs), 'candidates': candidates, 'evidence': evidence,
            'relations': list(relations.values()), 'votes': votes,
            'gaps': list(gaps.values()), 'closed_gaps': closed_gaps, 'excluded_gaps': excluded_gaps,
            'excluded_evidence': excluded_evidence, 'errors': errors}


def _top2_ids(workspace, score):
    ranked = sorted(workspace['candidates'], key=lambda cid: (-(score(cid) or 0), cid))
    return set(ranked[:2])


def _vote_score(workspace):
    best = {}
    for vote in workspace['votes']:
        best[vote['target']] = max(best.get(vote['target'], 0), vote['raw_confidence'])
    return best.get


def _is_high_impact(workspace, gap, top2):
    """A gap matters only if it can reorder the top-2: it belongs to one, or compares against one."""
    if gap['candidate_id'] in top2:
        return True
    comparison = gap.get('compare_with')
    if not comparison:
        return False
    own = workspace['candidates'][gap['candidate_id']]
    return any(workspace['candidates'][cid]['component'] == own['component']
               and workspace['candidates'][cid]['system_level'] == comparison['system_level']
               and workspace['candidates'][cid]['fault_type'] == comparison['fault_type'] for cid in top2)


def close_low_impact_gaps(workspace, top2, stage):
    """Close gaps that cannot change the top-1 ranking, by rule rather than by the LLM."""
    result = copy.deepcopy(workspace)
    low = {g['id'] for g in result['gaps'] if not _is_high_impact(result, g, top2)}
    if not low:
        return result
    for gap in result['gaps']:
        if gap['id'] in low:
            result['closed_gaps'].append({'gap_id': gap['id'], 'candidate_id': gap['candidate_id'], 'gap': gap,
                                          'evidence_ids': [], 'reason': LOW_IMPACT_REASON, 'kind': 'low_impact',
                                          'closed_by': f'low_impact_rule:{stage}'})
    for node in result['candidates'].values():
        node['gap_ids'] = [gid for gid in node['gap_ids'] if gid not in low]
    result['gaps'] = [g for g in result['gaps'] if g['id'] not in low]
    kept = []
    for edge in result['relations']:
        if edge['type'] == 'MISSING':
            edge['asserted_by'] = [o for o in edge['asserted_by'] if o['gap_id'] not in low]
            if not edge['asserted_by']:
                continue
        kept.append(edge)
    result['relations'] = kept
    required = {g['required_observation_id'] for g in result['gaps']}
    result['evidence'] = {eid: n for eid, n in result['evidence'].items() if n['kind'] == 'observed' or eid in required}
    return result


def _short(value, limit=300):
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
    text = _text(text)
    return text if len(text) <= limit else text[:limit] + '…'


def _source_label(ref):
    """One-line provenance; UIDs and resourceVersions are dropped, they don't help the judgement."""
    kind = ref.get('kind')
    if kind == 'query_excerpt' and isinstance(ref.get('query'), dict):
        q = ref['query']
        if 'parameters' in q:
            return q['verb'] + ' ' + _short(q['parameters'], 240)
        names = q.get('name') if isinstance(q.get('name'), list) else [q.get('name')] if q.get('name') else []
        target = q.get('resource', '') + ('/' + ','.join(names) if names else '')
        options = ' '.join(f'{k}={_short(v, 80)}' for k, v in (q.get('options') or {}).items())
        return ' '.join(x for x in (q.get('verb'), target, options) if x)
    if kind == 'query_excerpt':
        return 'kubectl ' + ' '.join(ref.get('source', {}).get('args', []))
    if kind == 'event':
        r = ref.get('resource') or {}
        return f"event {r.get('kind')}/{r.get('name')} {ref.get('reason', '')}".strip()
    if kind == 'log_record':
        return 'logs ' + ref.get('stream', '')
    if kind == 'snapshot_field':
        return f"{ref.get('resource_kind')}/{ref.get('name')} {ref.get('field')}"
    return _short(ref, 120)


def _event_value(value):
    if isinstance(value, dict) and 'message' in value:
        return f"{value.get('type', '')} {value.get('reason', '')}: {value['message']}".strip()
    return value


def _compact_payload(workspace):
    """Payload with short aliases (C1/E1/GAP1) instead of 33-char hashed IDs; returns (payload, alias→id)."""
    alias, back = {}, {}
    def name(prefix, real):
        if real not in alias:
            alias[real] = f'{prefix}{sum(a.startswith(prefix) for a in back) + 1}'
            back[alias[real]] = real
        return alias[real]
    observed = {eid: n for eid, n in workspace['evidence'].items() if n['kind'] == 'observed'}
    for eid in observed:
        name('E', eid)
    links = {}
    for edge in workspace['relations']:
        if edge['type'] in ('SUPPORTS', 'CONTRADICTS') and edge['target'] in observed:
            links.setdefault(edge['source'], {'SUPPORTS': [], 'CONTRADICTS': []})[edge['type']].append(alias[edge['target']])
    candidates = []
    for cid, node in workspace['candidates'].items():
        comp = node['component']
        candidates.append({'id': name('C', cid), 'component': f"{comp['kind']}/{comp['name']}",
                           'system_level': node['system_level'], 'fault_type': node['fault_type'],
                           'expert_supports': links.get(cid, {}).get('SUPPORTS', []),
                           'expert_contradicts': links.get(cid, {}).get('CONTRADICTS', [])})
    evidence = []
    for eid, node in observed.items():
        window = node['time_range']
        evidence.append({'id': alias[eid], 'source': _source_label(node['source_ref']),
                         'time': window['start'][:19] if window else None,
                         'value': _short(_event_value(node['value']))})
    gaps = [{'id': name('GAP', g['id']), 'candidate_id': alias[g['candidate_id']],
             'missing_observation': g['missing_observation'], 'query': ' '.join(g.get('args', [])),
             'decision_impacts': list(dict.fromkeys(p['decision_impact'] for p in g.get('proposals', [])))}
            for g in workspace['gaps']]
    payload = {'namespace': (workspace['scope'] or {}).get('namespace'),
               'deployment_started_at': (workspace['scope'] or {}).get('started_at', '')[:19] or None,
               'candidates': candidates, 'evidence': evidence, 'gaps': gaps}
    return payload, back


def _resolve_aliases(response, back):
    """Map aliases in the model's answer back to real IDs; unknown strings pass through to validation."""
    data = json.loads(response)
    if not isinstance(data, dict):
        return response
    real = lambda v: back.get(v, v) if isinstance(v, str) else v
    reals = lambda ids: [real(v) for v in ids] if isinstance(ids, list) else ids
    for item in data.get('closed_gaps') or []:
        if isinstance(item, dict):
            item['gap_id'] = real(item.get('gap_id'))
            item['evidence_ids'] = reals(item.get('evidence_ids'))
    for item in data.get('candidates') or []:
        if isinstance(item, dict):
            item['candidate_id'] = real(item.get('candidate_id'))
            for key in ('supporting_evidence_ids', 'contradicting_evidence_ids'):
                if key in item:
                    item[key] = reals(item[key])
    return json.dumps(data, ensure_ascii=False)


_ASSESS_SYSTEM = (
    '你是 evidence workspace 的共享证据评估器。只依据这次事故快照的共享观测，重新评估每个候选。'
    '不要推测或平均专家置信度，不按报告人数计票；同一事实的重复引用不增加独立证据强度。'
    '所有候选都要保留，逐候选评估，不生成竞争对分组，不输出诊断状态。'
    'ID 使用输入中的短 ID（C1、E1、GAP1 等），逐字复用，不自行编号；每个候选必须恰好评估一次。'
    'expert_supports / expert_contradicts 只是专家提出的支持或矛盾判断，可以重新判断；可以引用其他候选的共享证据，原始观测不能改写。'
    '先检查 gaps 是否已被共享观测满足，再基于支持证据、反驳证据和仍未关闭的缺口给 confidence（0到1）。'
    '关闭缺口必须引用能实际满足所需信息的证据 ID（不能为空），并简短说明匹配关系；部分信息不足时保留整个缺口，不确定就不关闭。'
    '查询能执行、某对象存在、已有报错或副本为零，不等于已经知道修改来源、操作者或全部时间顺序；不要据此关闭归因缺口。'
    '缺少可执行缺口不代表证据充分，仍应按证据不足降低置信度。来源、对象、字段和时间必须对应。'
    '不添加新候选、证据、工具查询或新缺口。confidence 可升可降，不强制所有候选相加等于1。'
    '每个候选只引用最关键的 1 到 3 条观测，reason 一句话。直接给出判断，不要逐条复述输入。'
    '只返回以下 JSON：\n'
    '{"closed_gaps":[{"gap_id":"GAP1","evidence_ids":["E1"],"reason":"这些观测为何满足缺口"}],'
    '"candidates":[{"candidate_id":"C1","confidence":0.0,"supporting_evidence_ids":[],"contradicting_evidence_ids":[],"reason":"一句话依据"}]}'
)

_ASSESS_MAX_RETRIES = 2


def _missing_candidate_ids(response_text, back, expected_cids):
    """Return alias IDs of candidates absent from the LLM response (for retry hints)."""
    try:
        data = json.loads(response_text)
        returned = {back.get(item.get('candidate_id', ''), item.get('candidate_id', ''))
                    for item in (data.get('candidates') or [])}
        back_inv = {v: k for k, v in back.items()}
        return [back_inv.get(cid, cid) for cid in expected_cids if cid not in returned]
    except Exception:
        return []


async def assess_workspace(expert_outputs, llm_call):
    """Rebuild from expert JSON, then call await llm_call(messages) -> JSON text.

    Retries up to _ASSESS_MAX_RETRIES times when the LLM omits candidates from its response.
    On each retry the missing candidate aliases are injected into the conversation so the model
    can append them without re-scoring the ones it already returned.

    The callable owns provider/client configuration and logging. Original votes are retained for
    audit but are deliberately omitted from the assessment prompt. No tool is executed here.
    Low-impact gaps are closed by rule twice: before the call (top-2 by expert votes, so the LLM
    sees fewer gaps) and after it (top-2 by assessed confidence).
    """
    workspace = build_workspace(expert_outputs)
    if not workspace['candidates']:
        return workspace
    workspace = close_low_impact_gaps(workspace, _top2_ids(workspace, _vote_score(workspace)), 'votes')
    payload, back = _compact_payload(workspace)
    expected_cids = list(workspace['candidates'])

    messages = [
        {'role': 'system', 'content': _ASSESS_SYSTEM},
        {'role': 'user', 'content': json.dumps(payload, ensure_ascii=False, separators=(',', ':'))},
    ]

    last_exc = None
    last_response = None
    for attempt in range(1 + _ASSESS_MAX_RETRIES):
        response = await llm_call(messages, name=f'workspace_assessment_attempt{attempt + 1}')
        last_response = response
        try:
            assessed = _apply_assessment(workspace, _resolve_aliases(response, back))
            scores = {cid: node['confidence'] for cid, node in assessed['candidates'].items()}
            result = close_low_impact_gaps(assessed, _top2_ids(assessed, scores.get), 'assessment')
            result['assessment']['aliases'] = back
            result['assessment']['attempts'] = attempt + 1
            return result
        except ValueError as exc:
            last_exc = exc
            if attempt >= _ASSESS_MAX_RETRIES:
                break
            # Build a targeted retry: tell the model exactly which aliases it missed.
            missing = _missing_candidate_ids(response, back, expected_cids)
            hint = (f'上一次回复遗漏了以下候选，请补全它们的评估（其余候选无需重复）：{missing}。'
                    '仍然只返回完整的 JSON，包含所有候选。') if missing else \
                   f'上一次回复校验失败：{exc}。请重新返回包含所有候选的完整 JSON。'
            print(f'[assess_workspace] attempt {attempt + 1} failed ({exc}); retrying with hint.', flush=True)
            messages = messages + [
                {'role': 'assistant', 'content': last_response},
                {'role': 'user', 'content': hint},
            ]

    # All retries exhausted — surface the error so run_round can handle it.
    workspace['assessment_error'] = {'type': type(last_exc).__name__, 'message': str(last_exc)}
    return workspace


def _apply_assessment(workspace, response):
    """Validate all references before modifying a copy of the merged state."""
    data = json.loads(response)
    if not isinstance(data, dict) or set(data) != {'candidates', 'closed_gaps'}:
        raise ValueError('Assessment requires candidates and closed_gaps')
    if not isinstance(data['candidates'], list) or not isinstance(data['closed_gaps'], list):
        raise ValueError('Assessment candidates and closed_gaps must be arrays')
    observed = {eid for eid, node in workspace['evidence'].items() if node['kind'] == 'observed'}
    pending = {gap['id']: gap for gap in workspace['gaps']}

    def references(ids, require_nonempty=False):
        if not isinstance(ids, list) or any(not isinstance(eid, str) for eid in ids):
            raise ValueError('Evidence references must be an array of IDs')
        if (require_nonempty and not ids) or len(ids) != len(set(ids)) or not set(ids) <= observed:
            raise ValueError('Assessment must cite unique existing observed evidence IDs')

    closed = {}
    for item in data['closed_gaps']:
        if not isinstance(item, dict) or set(item) != {'gap_id', 'evidence_ids', 'reason'}:
            raise ValueError('Malformed gap closure')
        gid = item['gap_id']
        if not isinstance(gid, str) or gid not in pending or gid in closed:
            raise ValueError('Gap closure must refer to one existing pending gap')
        references(item['evidence_ids'], require_nonempty=True)
        if not isinstance(item['reason'], str) or not item['reason'].strip():
            raise ValueError('Gap closure requires an evidence-based explanation')
        closed[gid] = item
    assessed = {}
    for item in data['candidates']:
        if not isinstance(item, dict) or set(item) != {
            'candidate_id', 'confidence', 'supporting_evidence_ids', 'contradicting_evidence_ids', 'reason',
        }:
            raise ValueError('Malformed candidate assessment')
        cid, confidence = item['candidate_id'], item['confidence']
        if not isinstance(cid, str) or cid not in workspace['candidates'] or cid in assessed:
            raise ValueError('Assessment must refer to one existing candidate')
        if type(confidence) not in (int, float) or not math.isfinite(confidence) or not 0 <= confidence <= 1:
            raise ValueError('Assessment confidence must be a number from 0 to 1')
        references(item['supporting_evidence_ids']); references(item['contradicting_evidence_ids'])
        if set(item['supporting_evidence_ids']) & set(item['contradicting_evidence_ids']):
            raise ValueError('One observation cannot both support and contradict the same candidate assessment')
        if not isinstance(item['reason'], str) or not item['reason'].strip():
            raise ValueError('Candidate assessment requires an explanation')
        assessed[cid] = item
    if set(assessed) != set(workspace['candidates']):
        raise ValueError('Assessment must include every candidate exactly once')

    result = copy.deepcopy(workspace)
    for cid, item in assessed.items():
        result['candidates'][cid]['confidence'] = item['confidence']
        result['candidates'][cid]['assessment'] = {k: v for k, v in item.items() if k not in {'candidate_id', 'confidence'}}
        result['candidates'][cid]['gap_ids'] = [gid for gid in result['candidates'][cid]['gap_ids'] if gid not in closed]
    result['gaps'] = [gap for gap in result['gaps'] if gap['id'] not in closed]
    for gid, item in closed.items():
        result['closed_gaps'].append({'gap_id': gid, 'candidate_id': pending[gid]['candidate_id'],
                                     'gap': pending[gid], 'evidence_ids': item['evidence_ids'],
                                     'reason': item['reason'], 'kind': 'evidence',
                                     'closed_by': 'evidence_workspace_llm'})
    kept_edges = []
    for edge in result['relations']:
        if edge['type'] == 'MISSING':
            edge['asserted_by'] = [origin for origin in edge['asserted_by'] if origin['gap_id'] not in closed]
            if not edge['asserted_by']:
                continue
        kept_edges.append(edge)
    result['relations'] = kept_edges
    required = {gap['required_observation_id'] for gap in result['gaps']}
    result['evidence'] = {eid: node for eid, node in result['evidence'].items()
                          if node['kind'] == 'observed' or eid in required}
    result['assessment'] = {'method': 'llm', 'assessor': 'evidence_workspace_llm'}
    return result
