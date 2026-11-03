"""Build an auditable evidence workspace from expert JSON; no agents, tools or LLM clients."""

import hashlib
import copy
import itertools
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
    errors, excluded_candidates, excluded_evidence, excluded_gaps, closed_gaps = [], [], [], [], []
    proposed, candidate_keys = [], {}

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
                if isinstance(root, dict) and root.get('status') == 'UNRESOLVED':
                    excluded_candidates.append({**origin, 'reason': 'UNRESOLVED', 'candidate': candidate})
                    continue
                key = _key(root)
                if scope is not None and key[0] not in (None, scope['namespace']):
                    raise ValueError('Candidate is outside the deployment namespace')
                probability = candidate['raw_confidence']
                if type(probability) not in (int, float) or not math.isfinite(probability) or not 0 <= probability <= 1:
                    raise ValueError('Invalid raw confidence')
                if root['status'] not in {'RESOLVED', 'UNRESOLVED'}:
                    raise ValueError('Invalid candidate status')
                if key in seen:
                    raise ValueError('Duplicate candidate from the same agent')
                if not isinstance(candidate['evidence'], list) or not isinstance(candidate['evidence_gaps'], list):
                    raise ValueError('Evidence and gaps must be arrays')
            except (KeyError, TypeError, ValueError) as exc:
                errors.append({**origin, 'reason': str(exc)})
                continue
            seen.add(key)
            cid = _id('candidate', [scope, key])
            candidate_keys[key] = cid
            candidates.setdefault(cid, {'id': cid, 'component': root['component'],
                                        'system_level': root['system_level'], 'fault_type': root['fault_type']})
            votes.append({'source': agent, 'target': cid, 'type': 'VOTES', 'raw_confidence': probability,
                          'status': root['status'], 'candidate_index': index})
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

    pairs = {}
    for left, right in itertools.combinations(sorted(candidates), 2):
        if candidates[left]['component'] == candidates[right]['component']:
            pid = _id('competition', [left, right])
            pairs[pid] = {'id': pid, 'candidates': [left, right], 'component': candidates[left]['component']}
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
            pair = None
            if comparison is not None:
                if not isinstance(comparison, dict) or set(comparison) != {'system_level', 'fault_type'}:
                    raise ValueError('Malformed compare_with')
                other_key = (*key[:3], comparison['system_level'], comparison['fault_type'])
                if other_key == key:
                    raise ValueError('Cannot compare a candidate with itself')
                other = candidate_keys.get(other_key)
                if other:
                    pair = sorted([cid, other])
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
                                         'priority': 'high' if pair else 'normal', 'proposals': []})
            item['proposals'].append({**origin, 'decision_impact': gap['decision_impact'],
                                      'execution': {k: v for k, v in execution.items() if k != 'output'}})
            if pair:
                item['competition_pair'] = pair
            elif comparison:
                item['unresolved_compare_with'] = comparison
            rid = _id('required', [scope, request_identity, _text(gap['missing_observation'])])
            evidence.setdefault(rid, {'id': rid, 'kind': 'required', 'request': request,
                                      'missing_observation': gap['missing_observation']})
            item['required_observation_id'] = rid
            edge(cid, rid, 'MISSING', {**origin, 'gap_id': gid})
        except (KeyError, TypeError, ValueError) as exc:
            excluded_gaps.append({**origin, 'candidate_id': cid, 'gap': gap, 'reason': str(exc)})

    return {'scope': scope, 'agents': list(expert_outputs), 'candidates': candidates, 'evidence': evidence,
            'relations': list(relations.values()), 'votes': votes, 'competition_pairs': list(pairs.values()),
            'gaps': list(gaps.values()), 'closed_gaps': closed_gaps, 'excluded_gaps': excluded_gaps,
            'excluded_candidates': excluded_candidates, 'excluded_evidence': excluded_evidence, 'errors': errors}
