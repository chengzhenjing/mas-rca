"""Merge expert JSON and optionally assess shared evidence through an injected LLM call."""

import hashlib
import copy
import json
import math
import re
from datetime import datetime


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


async def assess_workspace(expert_outputs, llm_call):
    """Rebuild from expert JSON, then call await llm_call(messages) -> JSON text exactly once.

    The callable owns provider/client configuration and logging. Original votes are retained for
    audit but are deliberately omitted from the assessment prompt. No tool is executed here.
    """
    workspace = build_workspace(expert_outputs)
    if not workspace['candidates']:
        return workspace
    evidence = []
    for eid, node in workspace['evidence'].items():
        if node['kind'] != 'observed':
            continue
        windows = []
        for report in node['reports']:
            if report['collected_time_range'] not in windows:
                windows.append(report['collected_time_range'])
        evidence.append({'id': eid, 'source_ref': node['source_ref'], 'value': node['value'],
                         'time_range': node['time_range'], 'collected_time_ranges': windows,
                         'verification': node['verification']})
    payload = {'scope': workspace['scope'],
               'candidates': [{k: node[k] for k in ('id', 'component', 'system_level', 'fault_type', 'gap_ids')}
                              for node in workspace['candidates'].values()],
               'evidence': evidence,
               'relations': [{k: edge[k] for k in ('source', 'target', 'type')}
                             for edge in workspace['relations'] if edge['type'] != 'MISSING'],
               'gaps': [{k: gap[k] for k in ('id', 'candidate_id', 'missing_observation', 'tool', 'args')} |
                        {'decision_impacts': list(dict.fromkeys(p['decision_impact'] for p in gap['proposals']))}
                        for gap in workspace['gaps']],
               'already_closed_gaps': workspace['closed_gaps']}
    messages = [{'role': 'system', 'content':
        '你是 evidence workspace 的共享证据评估器。只依据这次事故快照的共享观测，重新评估每个候选。'
        '不要推测或平均专家置信度，不按报告人数计票；同一事实的重复引用不增加独立证据强度。'
        '所有候选都要保留，逐候选评估，不生成竞争对分组，不输出诊断状态。'
        '所有ID必须逐字复用，不缩写、不自行编号；每个候选必须恰好评估一次。'
        '先检查现有缺口是否已被其他专家的共享观测满足，再基于支持证据、反驳证据和仍未关闭的缺口给 confidence（0到1）。'
        '可以引用原先未与该候选关联的共享证据，但只能引用输入中已观测的 evidence ID。'
        '每个候选只引用最关键的观测，避免重复冗长列表。'
        '关闭缺口必须引用能实际满足所需信息的证据，并简短说明匹配关系；部分信息不足时保留整个缺口。'
        '查询能执行、某对象存在、已有报错或副本为零，不等于已经知道修改来源、操作者或全部时间顺序；不要据此关闭归因缺口。'
        '缺少可执行缺口不代表证据充分，仍应按证据不足降低置信度。来源、对象、字段和时间范围必须对应。'
        '不添加新候选、证据、工具查询或新缺口，不把工具检查的可访问性当成新的事实。'
        '原关系仅是专家提出的支持或矛盾判断，可以重新判断；原始观测不能改写。'
        'confidence 是共享证据下对该候选的重新判断，可升可降，不强制所有候选相加等于1。'
        '**重要：评估完成后，分析哪些缺口可能颠覆当前top-1候选的排名。只保留那些 decision_impact 明确提到"取代top-1"、"超过"、"排序上升"、"让位"或涉及top-2候选之间比较的高影响力缺口。**'
        '**低影响缺口（仅细化同一候选内部细节、不影响候选间排序、或属于低置信候选的缺口）应该关闭并标注reason为"低影响缺口，不影响top-1排序"。**'
        '简短说明评估依据，不输出思考过程。只返回以下 JSON，所有候选恰好出现一次，closed_gaps 包含低影响缺口：\n'
        '{"closed_gaps":[{"gap_id":"已有缺口ID","evidence_ids":["已观测证据ID"],"reason":"这些观测为何满足缺口"}],'
        '"candidates":[{"candidate_id":"已有候选ID","confidence":0.0,"supporting_evidence_ids":[],"contradicting_evidence_ids":[],"reason":"共享证据与剩余缺口对该候选的影响"}]}'} ,
        {'role': 'user', 'content': json.dumps(payload, ensure_ascii=False)}]
    response = await llm_call(messages)
    return _apply_assessment(workspace, response)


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
                                     'reason': item['reason'], 'closed_by': 'evidence_workspace_llm'})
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
