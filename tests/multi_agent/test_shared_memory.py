import asyncio
import copy
import json
from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock

import pytest

from aiopslab.multi_agent.shared_memory import (SCHEMA_VERSION, SharedMemory, calibrate_workspace,
                                                external_confirmation)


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
    memory = SharedMemory(tmp_path / 'memory'); w = workspace()
    w['candidates']['a']['confidence'] = score
    with pytest.raises(ValueError, match='confidence'):
        save(memory, workspace=w)
    assert not memory.query(context=CONTEXT, services=SERVICES, before=datetime.now(timezone.utc).isoformat())


def test_memory_persists_only_confirmed_truth_and_metadata_and_rejects_duplicate_rounds(tmp_path):
    path = tmp_path / 'memory'; memory = SharedMemory(path)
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
    assert record['observed_evidence']['e1']['value'] == 'replicas: 0'
    assert 'raw_confidence' not in json.dumps(record)
    files = list(path.glob('*.md'))
    assert len(files) == 1
    markdown = files[0].read_text()
    assert '正确根因：test-social-network/Deployment/user-service' in markdown
    assert '## 服务版本与变更' in markdown and '<!-- shared-memory-record -->' in markdown
    with pytest.raises(FileExistsError):
        save(memory)


def test_round_ids_cannot_write_outside_the_markdown_memory_directory(tmp_path):
    path = tmp_path / 'memory'
    memory = SharedMemory(path)
    save(memory, '../outside/round')
    assert len(list(path.glob('*.md'))) == 1
    assert not (tmp_path / 'outside').exists()


def test_retrieval_checks_context_version_change_set_and_completion_cutoff(tmp_path):
    memory = SharedMemory(tmp_path / 'memory')
    matching = save(memory)
    other_change = copy.deepcopy(SERVICES); other_change['user-service']['change_set'] = []
    save(memory, 'different-change', services=other_change)
    save(memory, 'different-version', services={'user-service': {'version': 'v2', 'change_set': []}})
    save(memory, 'different-app', context={**CONTEXT, 'application': 'hotel'})
    after = (datetime.now(timezone.utc) + timedelta(seconds=1)).isoformat()
    found = memory.query(context=CONTEXT, services=SERVICES, before=after)
    assert [r['round_id'] for r in found] == ['r1', 'different-change', 'different-version']
    assert found[0]['retrieval']['matched_services'] == ['user-service']
    assert len(memory.query(context=CONTEXT, services=SERVICES, before=after, limit=1)) == 1
    assert not memory.query(context=CONTEXT, services=SERVICES, before=matching['recorded_at'])
    assert not memory.query(context=CONTEXT, services={'other': SERVICES['user-service']}, before=after)
    assert memory.query(context=CONTEXT, services={'user-service': {'version': None, 'change_set': None}}, before=after)


def test_unknown_versions_and_changes_are_recorded_without_inventing_metadata(tmp_path):
    unknown = {'user-service': {'version': None, 'change_set': None}}
    r = save(SharedMemory(tmp_path / 'memory'), services=unknown)
    assert r['services'] == unknown


def test_change_baseline_uses_last_application_snapshot_without_version_or_symptom_filter(tmp_path):
    memory = SharedMemory(tmp_path / 'memory')
    save(memory)
    other = {'user-service': {'version': 'v2', 'change_set': []}}
    save(memory, 'r2', context={**CONTEXT, 'symptom': '超时'}, services=other)
    before = (datetime.now(timezone.utc) + timedelta(seconds=1)).isoformat()
    baseline = memory.latest_services(context={'application': 'social-network'}, before=before)
    assert baseline == {'round_id': 'r2', 'services': other}


def test_legacy_schema_records_remain_experiences_but_are_not_version_matches_or_baselines(tmp_path):
    path = tmp_path / 'memory'
    memory = SharedMemory(path)
    record = save(memory)
    assert record['schema_version'] == SCHEMA_VERSION
    file = next(path.glob('*.md'))
    file.write_text(file.read_text().replace(f'"schema_version": {SCHEMA_VERSION}', '"schema_version": 1'))
    after = (datetime.now(timezone.utc) + timedelta(seconds=1)).isoformat()
    found = memory.query(context=CONTEXT, services=SERVICES, before=after)
    assert len(found) == 1 and found[0]['ground_truth'] == TRUTH
    assert found[0]['retrieval']['matched_services'] == ['user-service']
    assert found[0]['retrieval']['matching_versions'] == []
    assert found[0]['retrieval']['matching_change_sets'] == 0
    assert memory.latest_services(context={'application': 'social-network'}, before=after) is None


def test_coarse_retrieval_does_not_require_identical_symptom_wording(tmp_path):
    memory = SharedMemory(tmp_path / 'memory')
    save(memory, context={**CONTEXT, 'symptom': 'RPC connect failed'})
    before = (datetime.now(timezone.utc) + timedelta(seconds=1)).isoformat()
    found = memory.query(context=CONTEXT, services=SERVICES, before=before)
    assert [r['round_id'] for r in found] == ['r1']


def test_memory_keeps_only_actual_observations_and_not_missing_evidence_nodes(tmp_path):
    w = workspace(); w['evidence']['required'] = {'kind': 'required', 'missing_observation': '管理器信息'}
    r = save(SharedMemory(tmp_path / 'memory'), workspace=w)
    assert set(r['observed_evidence']) == {'e1'}
    assert 'workspace' not in r and 'top1' not in r


def test_no_matching_experience_keeps_scores_and_does_not_call_model():
    w = workspace(); call = AsyncMock()
    result = asyncio.run(calibrate_workspace(w, round_id='r2', started_at=datetime.now(timezone.utc).isoformat(), context=CONTEXT, services=SERVICES, experiences=[], llm_call=call))
    assert result['candidates'] == w['candidates'] and result['memory_calibration']['method'] == 'none'
    call.assert_not_called()


def test_current_round_confirmation_cannot_be_used_to_calibrate_itself(tmp_path):
    memory = SharedMemory(tmp_path / 'memory'); record = save(memory)
    call = AsyncMock()
    with pytest.raises(ValueError, match='before this diagnosis'):
        asyncio.run(calibrate_workspace(workspace(), round_id='r1', started_at=record['recorded_at'], context=CONTEXT, services=SERVICES,
                                        experiences=[record], llm_call=call))
    call.assert_not_called()


def test_legacy_experience_without_evidence_is_not_assumed_similar(tmp_path):
    record = save(SharedMemory(tmp_path / 'memory')); record.pop('observed_evidence')
    w = workspace(); call = AsyncMock()
    result = asyncio.run(calibrate_workspace(w, round_id='r2', started_at=datetime.now(timezone.utc).isoformat(),
                                            context=CONTEXT, services=SERVICES, experiences=[record], llm_call=call))
    call.assert_not_called()
    assert result['candidates'] == w['candidates']
    assert result['memory_calibration']['history_without_evidence'] == ['r1']


def test_bad_calibration_is_recorded_by_caller_without_repair_or_partial_mutation(tmp_path):
    memory = SharedMemory(tmp_path / 'memory'); record = save(memory)
    current = workspace(datetime.now(timezone.utc) + timedelta(seconds=1)); original = copy.deepcopy(current)
    call = AsyncMock(return_value='invalid JSON')
    with pytest.raises(ValueError):
        asyncio.run(calibrate_workspace(current, round_id='r2', started_at=current['scope']['started_at'], context=CONTEXT, services=SERVICES,
                                        experiences=[record], llm_call=call))
    assert call.await_count == 1 and current == original
