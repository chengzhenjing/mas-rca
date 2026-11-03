import asyncio
import copy
import importlib.util
import json
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import AsyncMock

import pytest

from aiopslab.multi_agent import evidence_workspace
from aiopslab.multi_agent.evidence_workspace import build_workspace
from aiopslab.multi_agent.tools import check_gap, enrich_observation

NS = 'test-social-network'
START = datetime(2026, 11, 3, 2, tzinfo=timezone.utc)
SCOPE = {'namespace': NS, 'started_at': START.isoformat()}


def fact(agent, output, excerpt, args=None, end='2026-11-03T02:01:00Z', relation='SUPPORTS'):
    record = {'ok': True, 'output': output, 'scope': SCOPE,
              'source': {'tool': 'kubectl_read', 'args': args or ['get', 'events', '-n', NS]},
              'time_range': {'start': START.isoformat(), 'end': end}}
    return {'source_id': agent + ':q1', 'observation': excerpt, 'relation': relation,
            'source': record['source'], 'time_range': record['time_range'], **enrich_observation(record, excerpt)}


def event_fact(agent, **kwargs):
    event = {'event_uid': 'e1', 'observed_at': '2026-11-03T02:00:05Z', 'reason': 'ScalingReplicaSet',
             'message': 'Scaled down user-service to zero', 'resource': {'kind': 'Deployment', 'name': 'user-service', 'uid': 'd1'}}
    return fact(agent, json.dumps({'events_since': START.isoformat(), 'items': [event]}), event['message'], **kwargs)


def candidate(evidence=None, gaps=None, kind='Operation Error', name='user-service', probability=0.8, status='RESOLVED'):
    return {'root_cause': {'component': {'namespace': NS, 'kind': 'Deployment', 'name': name},
                           'system_level': 'Virtualization', 'fault_type': kind, 'status': status},
            'raw_confidence': probability, 'evidence': evidence or [], 'evidence_gaps': gaps or []}


def gap(args=None, compare=None, output='accessible data', missing='需要区分副本设置来源'):
    result = {'missing_observation': missing, 'tool': 'kubectl_read',
              'args': args or ['get', 'deployment', 'user-service', '-o', 'jsonpath={.metadata.managedFields}'],
              'decision_impact': '若为独立 scale 写入则支持操作错误；若由清单声明则配置错误超过当前候选。'}
    if compare:
        result['compare_with'] = {'system_level': 'Virtualization', 'fault_type': compare}
    execution = asyncio.run(check_gap(result, NS, START, reader=AsyncMock(return_value=output)))
    result['args'] = execution['args']; result['execution'] = execution
    return result


def outputs(**agents):
    return {agent: {'scope': SCOPE, 'candidates': values} for agent, values in agents.items()}


def test_merges_same_candidate_and_event_but_preserves_conflicting_assertions_and_raw_votes():
    a = candidate([event_fact('a')], probability=0.8)
    b = candidate([event_fact('b', end='2026-11-03T02:05:00Z', relation='REFUTES')], probability=0.4)
    result = build_workspace(outputs(a=[a], b=[b]))
    assert len(result['candidates']) == len(result['evidence']) == 1
    assert [v['raw_confidence'] for v in result['votes']] == [0.8, 0.4]
    assert {e['type'] for e in result['relations']} == {'SUPPORTS', 'CONTRADICTS'}
    assert {e['asserted_by'][0]['agent_id'] for e in result['relations']} == {'a', 'b'}
    node = next(iter(result['evidence'].values()))
    assert len(node['reports']) == 2


def test_competition_pairs_use_component_and_labels_and_missing_has_a_required_node():
    data = outputs(a=[candidate([event_fact('a')], [gap(compare='Misconfiguration')])],
                   b=[candidate(kind='Misconfiguration'), candidate(name='other-service')])
    result = build_workspace(data)
    assert len(result['candidates']) == 3
    assert len(result['competition_pairs']) == 1
    planned = result['gaps'][0]
    assert planned['priority'] == 'high' and len(planned['competition_pair']) == 2
    missing = next(e for e in result['relations'] if e['type'] == 'MISSING')
    assert result['evidence'][missing['target']]['kind'] == 'required'
    assert result['candidates'][missing['source']]['component']['name'] == 'user-service'
    assert all(cid in result['candidates'] for cid in planned['competition_pair'])


def test_unknown_comparison_does_not_create_a_phantom_candidate():
    result = build_workspace(outputs(a=[candidate(gaps=[gap(compare='Misconfiguration')])]))
    assert len(result['candidates']) == 1 and not result['competition_pairs']
    assert 'competition_pair' not in result['gaps'][0]
    assert result['gaps'][0]['unresolved_compare_with']['fault_type'] == 'Misconfiguration'
    rebuilt = build_workspace(outputs(a=[candidate(gaps=[gap(compare='Misconfiguration')])],
                                      b=[candidate(kind='Misconfiguration')]))
    assert rebuilt['gaps'][0]['id'] == result['gaps'][0]['id']
    assert 'competition_pair' in rebuilt['gaps'][0]


def test_identical_gap_requests_merge_across_query_aliases_and_preserve_proposers():
    a = gap(args=['get', 'deploy/user-service', '-o', 'jsonpath={.metadata.managedFields}'])
    b = gap(args=['get', 'deployment', 'user-service', '--output=jsonpath={.metadata.managedFields}'])
    result = build_workspace(outputs(a=[candidate(gaps=[a])], b=[candidate(gaps=[b])]))
    assert len(result['gaps']) == 1
    assert {p['agent_id'] for p in result['gaps'][0]['proposals']} == {'a', 'b'}


def test_unavailable_forbidden_and_unverified_gaps_are_excluded_without_losing_votes():
    unavailable = gap(output='[ERROR] Metrics API not available')
    forbidden = gap(missing='请求注入目标')
    unverified = gap(); del unverified['execution']
    result = build_workspace(outputs(a=[candidate(gaps=[unavailable, forbidden, unverified])]))
    assert not result['gaps'] and len(result['excluded_gaps']) == 3
    assert len(result['votes']) == 1
    assert not any(e['type'] == 'MISSING' for e in result['relations'])


def snapshot_fact(agent, replicas=0, version='20'):
    obj = {'kind': 'Deployment', 'metadata': {'uid': 'd1', 'resourceVersion': version, 'name': 'user-service', 'namespace': NS},
           'spec': {'replicas': replicas}}
    return fact(agent, json.dumps(obj), '"replicas": ' + str(replicas), ['get', 'deploy/user-service', '-o', 'json', '-n', NS])


def test_shared_complete_observation_closes_another_experts_gap():
    request = gap(args=['get', 'deployment', 'user-service', '-o', 'jsonpath={.spec.replicas}'])
    result = build_workspace(outputs(a=[candidate(gaps=[request])], b=[candidate([snapshot_fact('b')])]))
    assert not result['gaps']
    assert len(result['closed_gaps']) == 1 and result['closed_gaps'][0]['evidence_ids']
    assert not any(e['type'] == 'MISSING' for e in result['relations'])


def test_conflicting_values_or_partial_broad_query_do_not_silently_close_gaps():
    request = gap(args=['get', 'deployment', 'user-service', '-o', 'jsonpath={.spec.replicas}'])
    result = build_workspace(outputs(a=[candidate(gaps=[request])], b=[candidate([snapshot_fact('b')])],
                                     c=[candidate([snapshot_fact('c', replicas=1, version='21')])]))
    assert len(result['gaps']) == 1 and not result['closed_gaps']
    broad = gap(args=['get', 'deployment', 'user-service', '-o', 'json'])
    result = build_workspace(outputs(a=[candidate(gaps=[broad])], b=[candidate([snapshot_fact('b')])]))
    assert len(result['gaps']) == 1 and not result['closed_gaps']


def test_missing_tool_provenance_is_recorded_instead_of_inventing_evidence():
    raw = {'source_id': 'a:q1', 'observation': 'claimed fact', 'relation': 'SUPPORTS'}
    result = build_workspace(outputs(a=[candidate([raw])]))
    assert not result['evidence'] and len(result['excluded_evidence']) == 1
    assert len(result['votes']) == 1


def test_unknown_or_inverted_observation_time_is_not_silently_deduplicated():
    for window in [{}, {'start': '2026-11-03T02:02:00Z', 'end': '2026-11-03T02:01:00Z'}]:
        value = event_fact('a'); value['time_range'] = window
        result = build_workspace(outputs(a=[candidate([value])]))
        assert not result['evidence'] and len(result['excluded_evidence']) == 1


def test_standalone_json_rebuild_has_stable_ids_and_no_input_mutation():
    data = outputs(a=[candidate([event_fact('a')])])
    original = copy.deepcopy(data)
    spec = importlib.util.spec_from_file_location('standalone_workspace', Path(evidence_workspace.__file__))
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    first = module.build_workspace(json.dumps(data))
    second = module.build_workspace(data)
    assert first == second and data == original
    next(iter(second['candidates'].values()))['component']['name'] = 'changed'
    assert data == original
    data['a']['candidates'][0]['raw_confidence'] = 0.5
    third = module.build_workspace(data)
    assert set(third['candidates']) == set(first['candidates'])
    assert len(third['votes']) == 1 and third['votes'][0]['raw_confidence'] == 0.5


def test_different_deployments_cannot_be_merged_and_duplicate_votes_are_not_counted():
    data = outputs(a=[candidate()], b=[candidate()])
    data['b']['scope'] = {**SCOPE, 'started_at': '2026-11-03T04:00:00Z'}
    with pytest.raises(ValueError, match='different deployment'):
        build_workspace(data)
    result = build_workspace(outputs(a=[candidate(), candidate()]))
    assert len(result['votes']) == 1 and len(result['errors']) == 1


def test_component_aliases_and_out_of_scope_candidates_are_not_guessed_or_merged():
    for change in [{'kind': 'deploy'}, {'namespace': 'other-namespace'}]:
        value = candidate(); value['root_cause']['component'].update(change)
        result = build_workspace(outputs(a=[value]))
        assert not result['candidates'] and len(result['errors']) == 1


def test_unresolved_report_does_not_add_vote_evidence_or_gaps_to_a_resolved_candidate():
    retained = candidate([event_fact('a')], probability=0.8)
    filtered = candidate([snapshot_fact('b')], [gap()], probability=0.4, status='UNRESOLVED')
    source = outputs(a=[retained], b=[filtered]); original = copy.deepcopy(source)
    result = build_workspace(source)
    assert len(result['candidates']) == 1 and len(result['evidence']) == 1
    assert len(result['votes']) == 1 and result['votes'][0]['source'] == 'a'
    assert not result['gaps'] and not result['competition_pairs']
    assert all(p['agent_id'] == 'a' for e in result['relations'] for p in e['asserted_by'])
    assert result['excluded_candidates'] == [{'agent_id': 'b', 'candidate_index': 0,
                                             'reason': 'UNRESOLVED', 'candidate': filtered}]
    assert source == original and not result['errors']


def test_filtered_competitor_is_not_recreated_by_compare_with():
    source = outputs(a=[candidate(gaps=[gap(compare='Misconfiguration')])],
                     b=[candidate(kind='Misconfiguration', status='UNRESOLVED')])
    result = build_workspace(source)
    assert len(result['candidates']) == 1 and len(result['excluded_candidates']) == 1
    assert not result['competition_pairs']
    assert result['gaps'][0]['priority'] == 'normal'
    assert 'competition_pair' not in result['gaps'][0]
    assert result['gaps'][0]['unresolved_compare_with']['fault_type'] == 'Misconfiguration'


def test_all_unresolved_outputs_produce_an_empty_active_workspace_with_audit_records():
    result = build_workspace(outputs(a=[candidate([event_fact('a')], [gap()], status='UNRESOLVED')]))
    for key in ('candidates', 'evidence', 'relations', 'votes', 'competition_pairs', 'gaps', 'closed_gaps'):
        assert not result[key]
    assert len(result['excluded_candidates']) == 1 and result['agents'] == ['a']
