import asyncio
import copy
import importlib.util
import json
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import AsyncMock

import pytest

from aiopslab.multi_agent import evidence_workspace
from aiopslab.multi_agent.evidence_workspace import build_workspace, assess_workspace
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


def candidate(evidence=None, gaps=None, kind='Operation Error', name='user-service', probability=0.8):
    return {'root_cause': {'component': {'namespace': NS, 'kind': 'Deployment', 'name': name},
                           'system_level': 'Virtualization', 'fault_type': kind},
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
    assert next(iter(result['candidates'].values()))['confidence'] is None
    assert {e['type'] for e in result['relations']} == {'SUPPORTS', 'CONTRADICTS'}
    assert {e['asserted_by'][0]['agent_id'] for e in result['relations']} == {'a', 'b'}
    node = next(iter(result['evidence'].values()))
    assert len(node['reports']) == 2


def test_gaps_are_listed_per_candidate_without_generating_competition_groups():
    data = outputs(a=[candidate([event_fact('a')], [gap(compare='Misconfiguration')])],
                   b=[candidate(kind='Misconfiguration'), candidate(name='other-service')])
    result = build_workspace(data)
    assert len(result['candidates']) == 3
    assert 'competition_pairs' not in result
    planned = result['gaps'][0]
    assert planned['priority'] == 'normal'
    assert planned['compare_with']['fault_type'] == 'Misconfiguration'
    assert 'competition_pair' not in planned
    missing = next(e for e in result['relations'] if e['type'] == 'MISSING')
    assert result['evidence'][missing['target']]['kind'] == 'required'
    assert result['candidates'][missing['source']]['component']['name'] == 'user-service'
    assert result['candidates'][planned['candidate_id']]['gap_ids'] == [planned['id']]
    assert sum(bool(c['gap_ids']) for c in result['candidates'].values()) == 1


def test_comparison_is_kept_as_expert_intent_without_creating_or_grouping_candidates():
    result = build_workspace(outputs(a=[candidate(gaps=[gap(compare='Misconfiguration')])]))
    assert len(result['candidates']) == 1 and 'competition_pairs' not in result
    assert 'competition_pair' not in result['gaps'][0]
    assert result['gaps'][0]['compare_with']['fault_type'] == 'Misconfiguration'
    rebuilt = build_workspace(outputs(a=[candidate(gaps=[gap(compare='Misconfiguration')])],
                                      b=[candidate(kind='Misconfiguration')]))
    assert rebuilt['gaps'][0]['id'] == result['gaps'][0]['id']
    assert 'competition_pair' not in rebuilt['gaps'][0]
    assert rebuilt['gaps'][0]['compare_with'] == result['gaps'][0]['compare_with']


def test_identical_gap_requests_merge_across_query_aliases_and_preserve_proposers():
    a = gap(args=['get', 'deploy/user-service', '-o', 'jsonpath={.metadata.managedFields}'])
    b = gap(args=['get', 'deployment', 'user-service', '--output=jsonpath={.metadata.managedFields}'])
    result = build_workspace(outputs(a=[candidate(gaps=[a])], b=[candidate(gaps=[b])]))
    assert len(result['gaps']) == 1
    assert {p['agent_id'] for p in result['gaps'][0]['proposals']} == {'a', 'b'}
    assert next(iter(result['candidates'].values()))['gap_ids'] == [result['gaps'][0]['id']]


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
    assert next(iter(third['candidates'].values()))['confidence'] is None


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


def test_all_candidate_reports_contribute_votes_evidence_and_gaps_without_status():
    first = candidate([event_fact('a')], probability=0.8)
    second = candidate([snapshot_fact('b')], [gap()], probability=0.4)
    source = outputs(a=[first], b=[second]); original = copy.deepcopy(source)
    result = build_workspace(source)
    assert len(result['candidates']) == 1
    assert sum(e['kind']=='observed' for e in result['evidence'].values()) == 2
    assert {v['source'] for v in result['votes']} == {'a', 'b'}
    assert all('status' not in v for v in result['votes'])
    assert len(result['gaps']) == 1 and 'competition_pairs' not in result
    assert 'excluded_candidates' not in result
    assert source == original and not result['errors']


@pytest.mark.parametrize('legacy_status', ['RESOLVED', 'UNRESOLVED'])
def test_legacy_status_is_ignored_by_workspace_and_not_copied_into_votes(legacy_status):
    value = candidate([event_fact('a')], [gap()])
    value['root_cause']['status'] = legacy_status
    source = outputs(a=[value]); original = copy.deepcopy(source)
    result = build_workspace(source)
    assert len(result['candidates']) == len(result['votes']) == 1
    assert len(result['gaps']) == 1
    assert 'status' not in result['votes'][0]
    assert 'status' not in next(iter(result['candidates'].values()))
    assert 'excluded_candidates' not in result and source == original


def response_for(payload, confidence=0.91):
    evidence_ids = [item['id'] for item in payload['evidence'][:1]]
    return {'closed_gaps': [], 'candidates': [
        {'candidate_id': item['id'], 'confidence': confidence,
         'supporting_evidence_ids': evidence_ids, 'contradicting_evidence_ids': [],
         'reason': '依据共享观测和仍未关闭的缺口重新评估。'} for item in payload['candidates']]}


def test_llm_reassesses_confidence_and_closes_a_gap_using_another_candidates_evidence():
    source = outputs(a=[candidate(gaps=[gap(missing='本次部署后 user-service 是否被缩容至零')], probability=0.2)],
                     b=[candidate([event_fact('b')], kind='Misconfiguration', probability=0.8)])
    original = copy.deepcopy(source)
    async def review(messages):
        payload = json.loads(messages[-1]['content'])
        assert 'votes' not in payload and 'raw_confidence' not in json.dumps(payload)
        assert all('confidence' not in item for item in payload['candidates'])
        result = response_for(payload)
        eid = payload['evidence'][0]['id']
        for item in result['candidates']:
            node = next(c for c in payload['candidates'] if c['id'] == item['candidate_id'])
            if node['fault_type'] == 'Operation Error':
                item['confidence'] = 0.93
            else:
                item.update(confidence=0.15, supporting_evidence_ids=[], contradicting_evidence_ids=[eid])
        result['closed_gaps'] = [{'gap_id': payload['gaps'][0]['id'], 'evidence_ids': [eid],
                                  'reason': '另一专家观测到本轮缩容至零的事件，已覆盖是否发生缩容这一缺口。'}]
        return json.dumps(result)
    result = asyncio.run(assess_workspace(source, review))
    by_type = {node['fault_type']: node for node in result['candidates'].values()}
    assert by_type['Operation Error']['confidence'] == 0.93
    assert by_type['Misconfiguration']['confidence'] == 0.15
    assert [v['raw_confidence'] for v in result['votes']] == [0.2, 0.8]
    assert not result['gaps'] and not by_type['Operation Error']['gap_ids']
    assert result['closed_gaps'][0]['closed_by'] == 'evidence_workspace_llm'
    assert not any(node['kind'] == 'required' for node in result['evidence'].values())
    assert not any(edge['type'] == 'MISSING' for edge in result['relations'])
    assert source == original and result['assessment']['method'] == 'llm'


@pytest.mark.parametrize('confidence', [-0.1, 1.1, True, float('nan')])
def test_invalid_llm_confidence_is_not_clamped_or_replaced_with_vote_mean(confidence):
    source = outputs(a=[candidate([event_fact('a')])])
    async def review(messages):
        return json.dumps(response_for(json.loads(messages[-1]['content']), confidence))
    with pytest.raises(ValueError, match='confidence'):
        asyncio.run(assess_workspace(source, review))
    assert next(iter(build_workspace(source)['candidates'].values()))['confidence'] is None


@pytest.mark.parametrize('invalid', ['unknown_evidence', 'required_node', 'unknown_candidate', 'missing_candidate', 'unknown_gap'])
def test_llm_cannot_invent_references_or_use_missing_nodes_as_observations(invalid):
    source = outputs(a=[candidate([event_fact('a')], [gap()])])
    base = build_workspace(source)
    async def review(messages):
        payload = json.loads(messages[-1]['content']); result = response_for(payload)
        if invalid == 'unknown_evidence':
            result['candidates'][0]['supporting_evidence_ids'] = ['invented']
        elif invalid == 'required_node':
            rid = next(eid for eid, n in base['evidence'].items() if n['kind'] == 'required')
            result['closed_gaps'] = [{'gap_id': payload['gaps'][0]['id'], 'evidence_ids': [rid], 'reason': 'invalid'}]
        elif invalid == 'unknown_candidate':
            result['candidates'][0]['candidate_id'] = 'invented'
        elif invalid == 'missing_candidate':
            result['candidates'] = []
        else:
            result['closed_gaps'] = [{'gap_id': 'invented', 'evidence_ids': [payload['evidence'][0]['id']], 'reason': 'invalid'}]
        return json.dumps(result)
    with pytest.raises(ValueError):
        asyncio.run(assess_workspace(source, review))
    assert base == build_workspace(source)


def test_llm_format_error_is_not_automatically_retried():
    call = AsyncMock(return_value='not valid JSON')
    with pytest.raises(ValueError):
        asyncio.run(assess_workspace(outputs(a=[candidate([event_fact('a')])]), call))
    assert call.await_count == 1
