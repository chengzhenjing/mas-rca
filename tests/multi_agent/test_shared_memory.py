import asyncio
import copy
import json
import sqlite3
from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock

import pytest

from aiopslab.multi_agent.shared_memory import SharedMemory, calibrate_workspace, external_confirmation


CONTEXT = {'application': 'social-network', 'symptom': '连接拒绝'}
SERVICES = {'user-service': {'version': 'v1', 'change_set': [{'field': 'replicas', 'before': 1, 'after': 0}]}}
TRUTH = {'component': {'namespace': 'test-social-network', 'kind': 'Deployment', 'name': 'user-service'},
         'system_level': 'Virtualization', 'fault_type': 'Operation Error'}


def workspace(start=None):
    start = start or datetime.now(timezone.utc) - timedelta(days=1)
    candidates = {}
    for cid, level, score in [('a', 'Application', 0.55), ('b', 'Virtualization', 0.1)]:
        candidates[cid] = {'id': cid, **copy.deepcopy(TRUTH), 'system_level': level, 'confidence': score,
                           'gap_ids': ['gap1'], 'assessment': {'supporting_evidence_ids': ['e1'],
                                                            'contradicting_evidence_ids': [], 'reason': '副本为零'}}
    return {'scope': {'namespace': 'test-social-network', 'started_at': start.isoformat()},
            'candidates': candidates,
            'evidence': {'e1': {'kind': 'observed', 'source_ref': {'query': 'get deploy'},
                                'value': 'replicas: 0', 'time_range': {'start': start.isoformat(), 'end': start.isoformat()}}},
            'gaps': [{'id': 'gap1', 'candidate_id': 'a', 'missing_observation': '修改副本的客户端'}],
            'relations': [{'source': 'a', 'target': 'e1', 'type': 'SUPPORTS'}],
            'votes': [{'source': 'expert', 'target': 'a', 'raw_confidence': 0.8}]}


def save(memory, rid='r1', **overrides):
    fields = {'context': CONTEXT, 'selected_roles': ['app_service', 'container_runtime'],
              'services': SERVICES, 'workspace': workspace(), 'ground_truth': TRUTH}
    fields.update(overrides)
    fields.setdefault('started_at', fields['workspace']['scope']['started_at'])
    return memory.record_round(rid, **fields)


def test_top1_is_selected_before_external_confirmation_and_a_wrong_layer_is_incorrect():
    w = workspace(); original = copy.deepcopy(w)
    result = external_confirmation(w, TRUTH)
    assert result['top1']['candidate_id'] == 'a'
    assert result['matches'] == {'component': True, 'system_level': False, 'fault_type': True}
    assert result['correct'] is False and result['ground_truth'] == TRUTH
    assert w == original


@pytest.mark.parametrize('field,value', [('component', {**TRUTH['component'], 'kind': 'Service'}),
                                        ('system_level', 'Application'), ('fault_type', 'Misconfiguration')])
def test_confirmation_requires_component_level_and_type_to_all_match(field, value):
    w = workspace(); w['candidates']['b']['confidence'] = 0.9
    truth = copy.deepcopy(TRUTH); truth[field] = value
    assert external_confirmation(w, TRUTH)['correct'] is True
    assert external_confirmation(w, truth)['correct'] is False


def test_score_ties_are_stable_and_do_not_select_the_truth():
    w = workspace(); w['candidates']['b']['confidence'] = 0.55
    assert external_confirmation(w, TRUTH)['top1']['candidate_id'] == 'a'
    w['candidates'] = dict(reversed(list(w['candidates'].items())))
    assert external_confirmation(w, TRUTH)['top1']['candidate_id'] == 'a'


@pytest.mark.parametrize('score', [None, True, float('nan'), 1.1])
def test_unscored_or_invalid_candidate_cannot_enter_confirmed_memory(tmp_path, score):
    memory = SharedMemory(tmp_path / 'memory.db'); w = workspace()
    w['candidates']['a']['confidence'] = score
    with pytest.raises(ValueError, match='confidence'):
        save(memory, workspace=w)
    assert not memory.query(context=CONTEXT, services=SERVICES, before=datetime.now(timezone.utc).isoformat())


def test_memory_persists_only_confirmed_truth_and_metadata_and_rejects_duplicate_rounds(tmp_path):
    path = tmp_path / 'memory.db'; memory = SharedMemory(path)
    original = workspace(); record = save(memory, workspace=original)
    original['candidates'].clear()
    found = SharedMemory(path).query(context=CONTEXT, services=SERVICES,
                                    before=(datetime.now(timezone.utc) + timedelta(seconds=1)).isoformat())
    assert len(found) == 1 and found[0]['round_id'] == 'r1'
    assert found[0]['context'] == CONTEXT and found[0]['services'] == SERVICES
    assert found[0]['selected_roles'] == ['app_service', 'container_runtime']
    assert found[0]['ground_truth'] == TRUTH
    assert 'workspace' not in found[0] and 'confirmation' not in found[0]
    assert 'candidates' not in found[0] and 'top1' not in found[0]
    assert record['ground_truth'] == TRUTH
    with pytest.raises(sqlite3.IntegrityError):
        save(memory)


def test_retrieval_checks_context_version_change_set_and_completion_cutoff(tmp_path):
    memory = SharedMemory(tmp_path / 'memory.db')
    matching = save(memory)
    other_change = copy.deepcopy(SERVICES); other_change['user-service']['change_set'] = []
    save(memory, 'different-change', services=other_change)
    save(memory, 'different-version', services={'user-service': {'version': 'v2', 'change_set': []}})
    save(memory, 'different-app', context={**CONTEXT, 'application': 'hotel'})
    after = (datetime.now(timezone.utc) + timedelta(seconds=1)).isoformat()
    found = memory.query(context=CONTEXT, services=SERVICES, before=after)
    assert [r['round_id'] for r in found] == ['r1', 'different-change']
    assert found[0]['retrieval']['matched_services'] == ['user-service']
    assert len(memory.query(context=CONTEXT, services=SERVICES, before=after, limit=1)) == 1
    assert not memory.query(context=CONTEXT, services=SERVICES, before=matching['recorded_at'])
    assert not memory.query(context=CONTEXT, services={'other': SERVICES['user-service']}, before=after)
    assert not memory.query(context=CONTEXT, services={'user-service': {'version': None, 'change_set': None}}, before=after)


def test_unknown_versions_and_changes_are_recorded_without_inventing_metadata(tmp_path):
    unknown = {'user-service': {'version': None, 'change_set': None}}
    r = save(SharedMemory(tmp_path / 'memory.db'), services=unknown)
    assert r['services'] == unknown


def test_change_baseline_uses_last_application_snapshot_without_version_or_symptom_filter(tmp_path):
    memory = SharedMemory(tmp_path / 'memory.db')
    save(memory)
    other = {'user-service': {'version': 'v2', 'change_set': []}}
    save(memory, 'r2', context={**CONTEXT, 'symptom': '超时'}, services=other)
    before = (datetime.now(timezone.utc) + timedelta(seconds=1)).isoformat()
    baseline = memory.latest_services(context={'application': 'social-network'}, before=before)
    assert baseline == {'round_id': 'r2', 'services': other}


def test_no_matching_experience_keeps_scores_and_does_not_call_model():
    w = workspace(); call = AsyncMock()
    result = asyncio.run(calibrate_workspace(w, round_id='r2', started_at=datetime.now(timezone.utc).isoformat(), context=CONTEXT, services=SERVICES, experiences=[], llm_call=call))
    assert result['candidates'] == w['candidates'] and result['memory_calibration']['method'] == 'none'
    call.assert_not_called()


def test_confirmed_truth_can_calibrate_next_round_without_storing_wrong_candidates(tmp_path):
    memory = SharedMemory(tmp_path / 'memory.db'); save(memory)
    start = datetime.now(timezone.utc) + timedelta(seconds=1)
    experiences = memory.query(context=CONTEXT, services=SERVICES, before=start.isoformat())
    current = workspace(start); original = copy.deepcopy(current)
    async def llm(messages):
        payload = json.loads(messages[-1]['content'])
        assert 'ground_truth' not in payload['current']
        assert 'raw_confidence' not in json.dumps(payload)
        assert payload['history'][0]['ground_truth'] == TRUTH
        assert 'confirmation' not in payload['history'][0] and 'candidates' not in payload['history'][0]
        return json.dumps({'candidates': [
            {'candidate_id': cid, 'confidence': 0.85 if cid == 'b' else 0.15,
             'reason': '参考前轮的层级判断错误，结合本轮证据重新评估。', 'memory_round_ids': ['r1']}
            for cid in current['candidates']]})
    result = asyncio.run(calibrate_workspace(current, round_id='r2', started_at=current['scope']['started_at'], context=CONTEXT, services=SERVICES,
                                            experiences=experiences, llm_call=llm))
    assert external_confirmation(result, TRUTH)['correct'] is True
    assert result['candidates']['b']['calibration']['confidence_before'] == 0.1
    for key in ('evidence', 'gaps', 'relations', 'votes'):
        assert result[key] == current[key]
    assert current == original
    stored = memory.query(context=CONTEXT, services=SERVICES, before=start.isoformat())[0]
    assert stored['ground_truth'] == TRUTH and 'workspace' not in stored


def test_current_round_confirmation_cannot_be_used_to_calibrate_itself(tmp_path):
    memory = SharedMemory(tmp_path / 'memory.db'); record = save(memory)
    call = AsyncMock()
    with pytest.raises(ValueError, match='before this diagnosis'):
        asyncio.run(calibrate_workspace(workspace(), round_id='r1', started_at=record['recorded_at'], context=CONTEXT, services=SERVICES,
                                        experiences=[record], llm_call=call))
    call.assert_not_called()


def test_a_new_round_on_the_same_deployment_can_use_a_previously_confirmed_round(tmp_path):
    current = workspace()
    record = save(SharedMemory(tmp_path / 'memory.db'), workspace=current)
    started = (datetime.now(timezone.utc) + timedelta(seconds=1)).isoformat()
    response = {'candidates': [{'candidate_id': cid, 'confidence': 0.5, 'reason': '先前轮次经验', 'memory_round_ids': ['r1']}
                               for cid in current['candidates']]}
    call = AsyncMock(return_value=json.dumps(response))
    result = asyncio.run(calibrate_workspace(current, round_id='r2', started_at=started,
                                            context=CONTEXT, services=SERVICES, experiences=[record], llm_call=call))
    assert result['memory_calibration']['round_ids'] == ['r1']


@pytest.mark.parametrize('invalid', ['unknown_candidate', 'missing_candidate', 'unknown_memory', 'bad_score', 'malformed'])
def test_bad_calibration_is_recorded_by_caller_without_repair_or_partial_mutation(tmp_path, invalid):
    memory = SharedMemory(tmp_path / 'memory.db'); record = save(memory)
    current = workspace(datetime.now(timezone.utc) + timedelta(seconds=1)); original = copy.deepcopy(current)
    data = {'candidates': [{'candidate_id': cid, 'confidence': 0.5, 'reason': '历史经验', 'memory_round_ids': ['r1']}
                           for cid in current['candidates']]}
    if invalid == 'unknown_candidate': data['candidates'][0]['candidate_id'] = 'invented'
    elif invalid == 'missing_candidate': data['candidates'].pop()
    elif invalid == 'unknown_memory': data['candidates'][0]['memory_round_ids'] = ['invented']
    elif invalid == 'bad_score': data['candidates'][0]['confidence'] = 2
    call = AsyncMock(return_value='invalid JSON' if invalid == 'malformed' else json.dumps(data))
    with pytest.raises(ValueError):
        asyncio.run(calibrate_workspace(current, round_id='r2', started_at=current['scope']['started_at'], context=CONTEXT, services=SERVICES,
                                        experiences=[record], llm_call=call))
    assert call.await_count == 1 and current == original
