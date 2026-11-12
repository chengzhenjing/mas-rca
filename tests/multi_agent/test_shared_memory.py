import asyncio
import copy
import json
from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock

import pytest

from aiopslab.multi_agent.shared_memory import (SCHEMA_VERSION, SharedMemory, calibrate_workspace,
                                                external_confirmation)
from aiopslab.multi_agent.memory_retrieval import SemanticMemoryRetriever


class TestEncoder:
    __test__ = False
    model, base_url, identity = 'test-embedding', 'http://test', 'test-embedding-v1'

    def encode(self, texts):
        return [[0, 1, 0] if 'UserNotFound' in t or 'authentication failed' in t else
                [1, 0, 0] if 'replicas' in t else [0, 0, 1] for t in texts]


@pytest.fixture(autouse=True)
def semantic_retrieval_without_network(monkeypatch):
    monkeypatch.setattr(SemanticMemoryRetriever, 'from_settings',
                        lambda *a, **k: SemanticMemoryRetriever(TestEncoder()))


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
    assert [r['round_id'] for r in found] == ['r1', 'different-change', 'different-version', 'different-app']
    assert found[0]['retrieval']['matched_services'] == ['user-service']
    assert len(memory.query(context=CONTEXT, services=SERVICES, before=after, limit=1)) == 1
    assert not memory.query(context=CONTEXT, services=SERVICES, before=matching['recorded_at'])
    assert memory.query(context=CONTEXT, services={'other': SERVICES['user-service']}, before=after)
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


def test_no_history_still_reviews_and_changes_scores_using_current_evidence():
    w = workspace()
    reply = json.loads(calibration_reply(change_existing=0.3))
    reply['experiences'] = []
    reply['candidates'][0]['memory_round_ids'] = []
    call = AsyncMock(return_value=json.dumps(reply))
    result = asyncio.run(calibrate_workspace(w, round_id='r2', started_at=datetime.now(timezone.utc).isoformat(),
                                            context=CONTEXT, services=SERVICES, experiences=[], llm_call=call))
    call.assert_awaited_once()
    assert result['candidates']['a']['confidence'] == 0.3
    assert result['candidates']['a']['calibration']['evidence_ids'] == ['e1']
    assert result['candidates']['a']['calibration']['basis'] == 'current_evidence'
    assert w['candidates']['a']['confidence'] == 0.55
    assert result['memory_calibration']['method'] == 'llm'


def test_current_round_confirmation_cannot_be_used_to_calibrate_itself(tmp_path):
    memory = SharedMemory(tmp_path / 'memory'); record = save(memory)
    call = AsyncMock()
    with pytest.raises(ValueError, match='before this diagnosis'):
        asyncio.run(calibrate_workspace(workspace(), round_id='r1', started_at=record['recorded_at'], context=CONTEXT, services=SERVICES,
                                        experiences=[record], llm_call=call))
    call.assert_not_called()


def test_legacy_experience_without_evidence_is_not_assumed_similar(tmp_path):
    record = save(SharedMemory(tmp_path / 'memory')); record.pop('observed_evidence')
    w = workspace(); reply = json.loads(calibration_reply()); reply['experiences'] = []
    call = AsyncMock(return_value=json.dumps(reply))
    result = asyncio.run(calibrate_workspace(w, round_id='r2', started_at=datetime.now(timezone.utc).isoformat(),
                                            context=CONTEXT, services=SERVICES, experiences=[record], llm_call=call))
    call.assert_awaited_once()
    assert result['candidates']['a']['confidence'] == w['candidates']['a']['confidence']
    assert result['memory_calibration']['history_without_evidence'] == ['r1']


def test_bad_calibration_is_recorded_by_caller_without_repair_or_partial_mutation(tmp_path):
    memory = SharedMemory(tmp_path / 'memory'); record = save(memory)
    current = workspace(datetime.now(timezone.utc) + timedelta(seconds=1)); original = copy.deepcopy(current)
    call = AsyncMock(return_value='invalid JSON')
    with pytest.raises(ValueError):
        asyncio.run(calibrate_workspace(current, round_id='r2', started_at=current['scope']['started_at'], context=CONTEXT, services=SERVICES,
                                        experiences=[record], llm_call=call))
    assert call.await_count == 1 and current == original


NEW_ROOT = {'component': {'namespace': 'test-social-network', 'kind': 'Deployment', 'name': 'user-service'},
            'system_level': 'Virtualization', 'fault_type': 'Resource Exhaustion'}


def calibration_reply(new=None, applicable=True, change_existing=None):
    existing = [{'candidate_id': 'C1', 'confidence': 0.55 if change_existing is None else change_existing, 'reason': '本轮观测支持重新判断', 'evidence_ids': ['E1'], 'memory_round_ids': ['r1'] if change_existing is not None else []},
                {'candidate_id': 'C2', 'confidence': 0.1, 'reason': '保持', 'memory_round_ids': []}]
    reply = {'experiences': [{'round_id': 'r1', 'context_similarity': 0.8, 'applicable': applicable, 'reason': '症状相同'}],
             'candidates': existing}
    if new is not None:
        reply['new_candidates'] = new
    return json.dumps(reply, ensure_ascii=False)


def new_candidate(**overrides):
    item = {**copy.deepcopy(NEW_ROOT), 'confidence': 0.4, 'memory_round_ids': ['r1'],
            'supporting_evidence_ids': ['E1'], 'contradicting_evidence_ids': [],
            'gaps': [{'missing_observation': '节点内存压力事件', 'decision_impact': '区分资源耗尽和人为缩容',
                      'args': ['get', 'events', '-n', 'test-social-network']}],
            'reason': '历史同症状为资源耗尽，本轮副本为零也符合'}
    item.update(overrides)
    return item


def run_calibration(tmp_path, reply):
    record = save(SharedMemory(tmp_path / 'memory'))
    current = workspace(datetime.now(timezone.utc) + timedelta(seconds=1)); original = copy.deepcopy(current)
    call = AsyncMock(return_value=reply)
    result = asyncio.run(calibrate_workspace(current, round_id='r2', started_at=current['scope']['started_at'], context=CONTEXT,
                                             services=SERVICES, experiences=[record], llm_call=call))
    assert current == original
    return result, call


def test_calibration_can_add_a_candidate_backed_by_current_evidence_with_its_gaps(tmp_path):
    result, call = run_calibration(tmp_path, calibration_reply([new_candidate()]))
    payload = json.loads(call.await_args.args[0][1]['content'])
    assert payload['evidence'][0]['id'] == 'E1' and payload['history'][0]['observations'] == ['replicas: 0']
    assert payload['candidates'][0]['previous_assessment'] == {
        'reason': '副本为零', 'supporting_evidence_ids': ['E1'], 'contradicting_evidence_ids': []}
    [cid] = result['memory_calibration']['added_candidate_ids']
    node = result['candidates'][cid]
    assert node['confidence'] == 0.4 and node['origin'] == 'memory_calibration'
    assert node['assessment']['supporting_evidence_ids'] == ['e1']
    [gap] = [g for g in result['gaps'] if g['candidate_id'] == cid]
    assert node['gap_ids'] == [gap['id']] and gap['required_observation_id'] in result['evidence']
    assert {'source': cid, 'target': 'e1', 'type': 'SUPPORTS'}.items() <= next(
        e for e in result['relations'] if e['source'] == cid and e['type'] == 'SUPPORTS').items()
    assert any(e['source'] == cid and e['type'] == 'MISSING' for e in result['relations'])
    assert 'memory_calibration' not in __import__('aiopslab.multi_agent.shared_memory', fromlist=['x']).effective_roles(
        result, NEW_ROOT)


@pytest.mark.parametrize('overrides,match', [
    ({'supporting_evidence_ids': []}, 'supporting evidence'),
    ({'supporting_evidence_ids': ['E9']}, 'observed evidence'),
    ({'system_level': 'Application', 'fault_type': 'Operation Error'}, 'duplicates'),
    ({'component': {**NEW_ROOT['component'], 'namespace': 'other'}}, 'namespace'),
    ({'gaps': [{'missing_observation': '注入目标', 'decision_impact': 'x'}]}, 'Forbidden'),
])
def test_new_candidate_without_current_support_or_valid_history_is_rejected(tmp_path, overrides, match):
    with pytest.raises(ValueError, match=match):
        run_calibration(tmp_path, calibration_reply([new_candidate(**overrides)]))


def test_inapplicable_history_does_not_prevent_evidence_review_or_new_candidates(tmp_path):
    reply = json.loads(calibration_reply([new_candidate(memory_round_ids=[])], applicable=False))
    reply['candidates'][0]['confidence'] = 0.3
    result, _ = run_calibration(tmp_path, json.dumps(reply))
    assert result['candidates']['a']['confidence'] == 0.3
    assert len(result['candidates']) == 3
    assert result['memory_calibration']['round_ids'] == []


def test_review_cannot_cite_inapplicable_history(tmp_path):
    with pytest.raises(ValueError, match='applicable memory'):
        run_calibration(tmp_path, calibration_reply([new_candidate()], applicable=False))


def test_existing_candidates_still_calibrate_with_short_ids_and_no_new_candidates(tmp_path):
    result, _ = run_calibration(tmp_path, calibration_reply(change_existing=0.3))
    assert result['candidates']['a']['confidence'] == 0.3
    assert result['candidates']['a']['calibration']['confidence_before'] == 0.55
    assert result['memory_calibration']['added_candidate_ids'] == []


@pytest.mark.parametrize('evidence_ids', [[], ['E99'], ['E1', 'E1']])
def test_score_changes_require_valid_current_observations(tmp_path, evidence_ids):
    reply = json.loads(calibration_reply(change_existing=0.3))
    reply['candidates'][0]['evidence_ids'] = evidence_ids
    with pytest.raises(ValueError, match='observed evidence'):
        run_calibration(tmp_path, json.dumps(reply))


def test_no_observations_cannot_trigger_ungrounded_review():
    w = workspace(); w['evidence'] = {}
    call = AsyncMock()
    result = asyncio.run(calibrate_workspace(w, round_id='r2', started_at=datetime.now(timezone.utc).isoformat(),
                                            context=CONTEXT, services=SERVICES, experiences=[], llm_call=call))
    call.assert_not_called()
    assert result['memory_calibration']['reason'] == 'No current observed evidence'


def test_symptoms_outrank_application_namespace_and_service_identity(tmp_path):
    memory = SharedMemory(tmp_path / 'memory')
    save(memory, 'same-app-unrelated')  # replicas: 0
    other = workspace()
    other['evidence']['e1']['value'] = 'UserNotFound SASL authentication failed'
    save(memory, 'cross-app-match', context={'application': 'other-app', 'namespace': 'other-ns', 'symptom': 'Mongo authentication failed'},
         services={'other-mongo': {'version': 'v2', 'change_set': []}}, workspace=other)
    observations = {'e': {'value': 'UserNotFound SASL authentication failed'}}
    found = memory.query(context=CONTEXT, services=SERVICES, observations=observations,
                         before=(datetime.now(timezone.utc) + timedelta(seconds=1)).isoformat(), limit=1)
    assert [r['round_id'] for r in found] == ['cross-app-match']
    assert found[0]['retrieval']['matched_services'] == []
    assert found[0]['retrieval']['context_matches'] == 0


def test_retrieval_never_uses_confirmed_root_labels_as_symptoms(tmp_path):
    memory = SharedMemory(tmp_path / 'memory')
    save(memory, 'r1')
    save(memory, 'r2', ground_truth={**TRUTH, 'fault_type': 'UserNotFound'})
    found = memory.query(context=CONTEXT, services=SERVICES, observations={'e': {'value': 'UserNotFound'}},
                         before=(datetime.now(timezone.utc) + timedelta(seconds=1)).isoformat())
    assert found[0]['retrieval']['symptom_similarity'] == found[1]['retrieval']['symptom_similarity']


def test_calibration_receives_retrieved_relevant_observations_before_older_neutral_logs(tmp_path):
    old = save(SharedMemory(tmp_path / 'memory'))
    old['observed_evidence'] = {f'e{i}': {'value': f'neutral log {i}'} for i in range(6)}
    old['observed_evidence']['critical'] = {'value': 'UserNotFound'}
    old['retrieval'] = {'observation_ids': ['critical', 'e5']}
    current = workspace(datetime.now(timezone.utc) + timedelta(seconds=1))
    call = AsyncMock(return_value=calibration_reply())
    asyncio.run(calibrate_workspace(current, round_id='current', started_at=current['scope']['started_at'],
                                   context=CONTEXT, services=SERVICES, experiences=[old], llm_call=call))
    payload = json.loads(call.await_args.args[0][1]['content'])
    assert payload['history'][0]['observations'][0] == 'UserNotFound'
    assert len(payload['history'][0]['observations']) == 5
