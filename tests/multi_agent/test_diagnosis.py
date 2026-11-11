import asyncio
import json
import shlex
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from openai.types.chat import ChatCompletionMessage

from aiopslab.multi_agent import diagnosis
from aiopslab.multi_agent.diagnosis import ExpertAgent, diagnose_team
from aiopslab.multi_agent.experts import load_expert_pool
from aiopslab.multi_agent.evidence_workspace import build_workspace

REAL_READER = diagnosis._read_kubectl
NAMESPACE = 'test-social-network'
STARTED = datetime(2026, 11, 2, 8, tzinfo=timezone.utc)
SOURCE = 'k8s_control_plane:q1'


@pytest.fixture(autouse=True)
def fake_reader(monkeypatch):
    reader = AsyncMock(side_effect=lambda args, *_: '$ kubectl ' + shlex.join(args) + '\nNAME READY\nexample 0/1\n')
    monkeypatch.setattr(diagnosis, '_read_kubectl', reader)
    return reader


def sources():
    return {SOURCE: {'source': {'tool': 'kubectl_read', 'args': ['get', 'pods']},
                     'time_range': {'start': STARTED.isoformat(), 'end': STARTED.isoformat()},
                     'output': 'NAME READY\nexample 0/1\n', 'ok': True}}


def output(**changes):
    value = {
        'root_cause': {'component': {'namespace': NAMESPACE, 'kind': 'Pod', 'name': 'example'},
                       'system_level': 'Application', 'fault_type': 'Code Defect'},
        'evidence': [{'source_id': SOURCE, 'observation': 'example 0/1', 'relation': 'SUPPORTS'}],
        'evidence_gaps': [], 'raw_confidence': 0.7,
    }
    value.update(changes)
    return {'candidates': [value]}


def parse(value, records=None):
    return diagnosis._parse_diagnosis(json.dumps(value), sources() if records is None else records, NAMESPACE, STARTED)[0]


def response(value):
    return SimpleNamespace(choices=[SimpleNamespace(message=ChatCompletionMessage(
        role='assistant', content=json.dumps(value)))])


def query(args):
    return SimpleNamespace(choices=[SimpleNamespace(message=ChatCompletionMessage.model_validate({
        'role': 'assistant', 'content': None, 'tool_calls': [{'id': 'query_1', 'type': 'function',
        'function': {'name': 'kubectl_read', 'arguments': json.dumps({'args': args})}}],
    }))])


def test_observation_is_grounded_and_source_time_are_runtime_metadata():
    result = parse(output())
    assert len(result) == 4
    fact = result.evidence[0]
    assert fact['observation'] == 'example 0/1'
    assert fact['source'] == sources()[SOURCE]['source']
    assert fact['time_range'] == sources()[SOURCE]['time_range']
    assert result.raw_confidence == 0.7
    assert parse(output(evidence=[{'source_id': SOURCE, 'observation': 'example 0/1', 'relation': 'REFUTES'}])).evidence[0]['relation'] == 'REFUTES'


@pytest.mark.parametrize('item', [
    {'source_id': SOURCE, 'observation': 'kubectl get pods', 'relation': 'SUPPORTS'},
    {'source_id': SOURCE, 'observation': 'invented fact', 'relation': 'SUPPORTS'},
    {'source_id': 'infra_host:q1', 'observation': 'example 0/1', 'relation': 'SUPPORTS'},
    {'source_id': SOURCE, 'observation': 'example 0/1', 'relation': 'MAYBE'},
    {'source_id': SOURCE, 'observation': '', 'relation': 'SUPPORTS'},
])
def test_requests_invented_observations_and_foreign_sources_are_rejected(item):
    with pytest.raises(ValueError):
        parse(output(evidence=[item]))


def test_failed_query_is_not_observed_business_evidence():
    records = sources(); records[SOURCE]['ok'] = False
    with pytest.raises(ValueError, match='unsuccessful'):
        parse(output(), records)


@pytest.mark.parametrize('confidence', [-0.1, 1.1, True, '0.7', float('nan'), float('inf')])
def test_invalid_confidence_is_rejected(confidence):
    with pytest.raises(ValueError, match='raw_confidence'):
        parse(output(raw_confidence=confidence))


def test_candidate_without_status_keeps_its_raw_probability():
    value = output(raw_confidence=0.45)
    result = parse(value)
    assert set(result.root_cause) == {'component', 'system_level', 'fault_type'}
    assert result.raw_confidence == 0.45
    assert 'falsifying_observation' not in result.root_cause


@pytest.mark.parametrize('status', ['RESOLVED', 'UNRESOLVED'])
def test_expert_output_must_not_add_diagnostic_status(status):
    value = output(); value['candidates'][0]['root_cause']['status'] = status
    with pytest.raises(ValueError, match='root_cause requires'):
        parse(value)


def test_multiple_candidates_have_independent_evidence_and_confidence():
    first = output(raw_confidence=0.7)['candidates'][0]
    second = output(raw_confidence=0.6)['candidates'][0]
    second['root_cause'].update(system_level='Virtualization', fault_type='Misconfiguration')
    second['evidence'][0]['relation'] = 'REFUTES'
    value = {'candidates': [first, second]}
    candidates = diagnosis._parse_diagnosis(json.dumps(value), sources(), NAMESPACE, STARTED)
    assert len(candidates) == 2
    assert candidates[0].evidence[0]['relation'] == 'SUPPORTS'
    assert candidates[1].evidence[0]['relation'] == 'REFUTES'
    assert [c.raw_confidence for c in candidates] == [0.7, 0.6]  # Independent values, not normalized.
    assert all(c.evidence[0]['source'] == sources()[SOURCE]['source'] for c in candidates)
    value['candidates'][1]['evidence'][0]['source_id'] = 'infra_host:q1'
    with pytest.raises(ValueError, match='Unknown'):
        diagnosis._parse_diagnosis(json.dumps(value), sources(), NAMESPACE, STARTED)


def test_empty_or_duplicate_candidate_pairs_are_rejected():
    with pytest.raises(ValueError, match='nonempty'):
        diagnosis._parse_diagnosis('{"candidates": []}', sources(), NAMESPACE, STARTED)
    candidate = output()['candidates'][0]
    with pytest.raises(ValueError, match='Duplicate'):
        diagnosis._parse_diagnosis(json.dumps({'candidates': [candidate, candidate]}), sources(), NAMESPACE, STARTED)


def test_same_labels_on_different_components_are_distinct_candidates():
    first = output()['candidates'][0]
    second = output()['candidates'][0]
    second['root_cause']['component']['name'] = 'other'
    second['evidence'][0]['observation'] = 'other 0/1'
    records = sources(); records[SOURCE]['output'] += 'other 0/1\n'
    candidates = diagnosis._parse_diagnosis(json.dumps({'candidates': [first, second]}), records, NAMESPACE, STARTED)
    assert [c.root_cause['component']['name'] for c in candidates] == ['example', 'other']


@pytest.mark.parametrize('component', [
    None, 'example', {}, {'kind': 'Pod', 'name': 'example'},
    {'namespace': 'other-namespace', 'kind': 'Pod', 'name': 'example'},
    {'namespace': NAMESPACE, 'kind': 'pod', 'name': 'example'},
    {'namespace': NAMESPACE, 'kind': 'Pod', 'name': ''},
    {'namespace': NAMESPACE, 'kind': 'Pod', 'name': ' example'},
    {'namespace': NAMESPACE, 'kind': 'Pod', 'name': 'example', 'uid': 'invented'},
])
def test_invalid_component_is_rejected(component):
    value = output(); value['candidates'][0]['root_cause']['component'] = component
    with pytest.raises(ValueError, match='component'):
        parse(value)


def test_cluster_scoped_component_uses_null_namespace():
    value = output()
    value['candidates'][0]['root_cause']['component'] = {'namespace': None, 'kind': 'Node', 'name': 'kind-worker'}
    value['candidates'][0]['evidence'][0]['observation'] = 'kind-worker Ready'
    records = sources(); records[SOURCE]['source']['args'] = ['get', 'nodes']
    records[SOURCE]['output'] = 'kind-worker Ready'
    assert parse(value, records).root_cause['component']['namespace'] is None


def gap():
    return {'missing_observation': '对象的详细状态字段', 'tool': 'kubectl_read',
            'args': ['get', 'pods', '-o', 'json'],
            'decision_impact': '若存在启动错误则代码缺陷候选上升；若进程健康而调用失败，则网络候选超过当前候选。'}


def test_gap_has_registered_executable_query_and_conditional_decision_impact():
    result = parse(output(evidence_gaps=[gap()]))
    assert result.evidence_gaps[0]['tool'] == 'kubectl_read'
    assert result.evidence_gaps[0]['args'][-2:] == ['-n', NAMESPACE]


@pytest.mark.parametrize('other', [None, {'system_level': 'Virtualization', 'fault_type': 'Misconfiguration'}])
def test_optional_compare_with_is_preserved_without_requiring_local_target(other):
    plan = gap(); plan['compare_with'] = other
    candidate = parse(output(evidence_gaps=[plan]))
    assert candidate.evidence_gaps[0]['compare_with'] == other
    assert candidate.root_cause['component']['name'] == 'example'
    assert 'compare_with' not in parse(output(evidence_gaps=[gap()])).evidence_gaps[0]


@pytest.mark.parametrize('other', [
    '', False, {}, {'system_level': 'Application'},
    {'system_level': 'Unknown', 'fault_type': 'Misconfiguration'},
    {'system_level': 'Virtualization', 'fault_type': 'Unknown'},
    {'system_level': 'Application', 'fault_type': 'Code Defect'},
    {'system_level': 'Virtualization', 'fault_type': 'Misconfiguration', 'component': 'other'},
])
def test_invalid_or_self_compare_with_is_rejected(other):
    plan = gap(); plan['compare_with'] = other
    with pytest.raises(ValueError, match='compare_with'):
        parse(output(evidence_gaps=[plan]))


@pytest.mark.parametrize('change', [
    {'tool': 'imaginary_tool'}, {'args': ['exec', 'pod/example', '--', 'cat', '/x']},
    {'args': ['logs', 'example', '-n', 'kube-system']},
    {'args': ['get', 'pods']},
])
def test_non_actionable_or_already_obtained_gap_is_recorded(change):
    plan = gap(); plan.update(change)
    parsed = parse(output(evidence_gaps=[plan])).evidence_gaps[0]
    check = asyncio.run(diagnosis.check_gap(parsed, NAMESPACE, STARTED, previous_results=sources()))
    assert check['status'] in {'unavailable', 'forbidden', 'already_requested'}


def test_known_failed_gap_query_is_rejected():
    records = sources()
    records['failed'] = {'source': {'tool': 'kubectl_read', 'args': ['get', 'pods', '-o', 'json']},
                         'time_range': {}, 'output': '[ERROR]', 'ok': False}
    plan = parse(output(evidence_gaps=[gap()]), records).evidence_gaps[0]
    check = asyncio.run(diagnosis.check_gap(plan, NAMESPACE, STARTED, previous_results=records))
    assert check['status'] == 'already_requested'


def test_gap_without_decision_impact_is_still_a_format_error():
    plan = gap(); plan['decision_impact'] = ''
    with pytest.raises(ValueError):
        parse(output(evidence_gaps=[plan]))


def test_independent_concurrent_queries_and_private_observations():
    async def run():
        started = asyncio.Event(); contexts = []
        async def create(**kwargs):
            messages = kwargs['messages']
            role = messages[0]['content'].split('中的 ')[1].split(' 专家')[0]
            if len(messages) == 2:
                contexts.append(id(messages))
                if len(contexts) == 6: started.set()
                await asyncio.wait_for(started.wait(), 1)
                return query(['get', 'pods', '-l', 'expert=' + role])
            assert 'tools' not in kwargs and 'tool_choice' not in kwargs
            assert messages[-1]['role'] == 'user'  # Final submission is a separate, explicit phase.
            item = json.loads(next(msg['content'] for msg in reversed(messages) if msg['role'] == 'tool'))
            assert item['source_id'] == role + ':q1'
            assert 'expert=' + role in item['source']['args']
            value = output(evidence=[{'source_id': item['source_id'], 'observation': 'example 0/1', 'relation': 'SUPPORTS'}])
            return response(value)
        client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
        agents = [ExpertAgent(role, client, 'test-model', NAMESPACE, STARTED) for role in load_expert_pool().roles]
        results = await diagnose_team(agents, '共同任务', max_steps=2)
        assert len(results) == len(set(contexts)) == 6
        assert len({id(a.tool_results) for a in agents}) == 6
        exported = {role: {'candidates': [c._asdict() for c in candidates]} for role, candidates in results.items()}
        workspace = build_workspace(json.dumps(exported))
        assert len(workspace['candidates']) == 1 and len(workspace['votes']) == 6
        assert not workspace['errors'] and not workspace['excluded_evidence']
    asyncio.run(run())


def test_gap_execution_probe_is_separate_from_expert_observations(fake_reader):
    async def run():
        create = AsyncMock(side_effect=[query(['get', 'pods']), response(output(evidence_gaps=[gap()]))])
        client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
        agent = ExpertAgent(load_expert_pool().roles[0], client, 'test-model', NAMESPACE, STARTED)
        result = await agent.diagnose('task')
        assert len(result[0].evidence_gaps) == 1 and len(agent.gap_checks) == 1
        assert agent.gap_checks[0]['ok']
        assert agent.gap_checks[0]['candidate'] == result[0].root_cause
        assert len(agent.tool_results) == 1  # probe results were not supplied as expert evidence
    asyncio.run(run())


def test_invalid_output_is_recorded_without_retry_or_losing_other_experts():
    async def run():
        bad_create = AsyncMock(side_effect=[query(['get', 'pods']), response({'invalid': True})])
        good_value = output(evidence=[{'source_id': 'infra_host:q1', 'observation': 'example 0/1', 'relation': 'SUPPORTS'}])
        good_create = AsyncMock(side_effect=[query(['get', 'pods']), response(good_value)])
        agents = [ExpertAgent(role, SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create))),
                              'test-model', NAMESPACE, STARTED)
                  for role, create in zip(load_expert_pool().roles[:2], [bad_create, good_create])]
        results = await diagnose_team(agents, 'task')
        assert isinstance(results['k8s_control_plane'], diagnosis.DiagnosisOutputError)
        assert results['infra_host'][0].raw_confidence == 0.7
        assert bad_create.await_count == 2  # query then one final output; no format repair
    asyncio.run(run())


def test_unavailable_gap_is_annotated_without_losing_a_valid_candidate(fake_reader):
    async def run():
        fake_reader.side_effect = ['$ kubectl get pods\nexample 0/1', '$ kubectl get pods -o json\n[ERROR] API unavailable']
        create = AsyncMock(side_effect=[query(['get', 'pods']), response(output(evidence_gaps=[gap()]))])
        client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
        agent = ExpertAgent(load_expert_pool().roles[0], client, 'test-model', NAMESPACE, STARTED)
        results = await agent.diagnose('task')
        assert results[0].evidence_gaps[0]['execution']['status'] == 'unavailable'
        exported = {'expert': {'candidates': [c._asdict() for c in results]}}
        workspace = build_workspace(json.dumps(exported))
        assert len(workspace['votes']) == 1 and len(workspace['excluded_gaps']) == 1
        assert create.await_count == 2
    asyncio.run(run())


def test_read_tool_rejects_mutations_and_following():
    # Restore the real validation, without reaching any cluster command.
    for args in [['scale', 'deployment/x', '--replicas=0'], ['delete', 'pod/x'], ['logs', 'x', '-f']]:
        with pytest.raises(ValueError):
            asyncio.run(REAL_READER(args, NAMESPACE, STARTED))


def test_event_filter_excludes_old_history_and_cumulative_counts():
    events = {'items': [
        {'metadata': {'name': 'old', 'creationTimestamp': '2026-11-02T07:00:00Z'},
         'lastTimestamp': '2026-11-02T07:59:59Z', 'message': 'OLD_FAILURE'},
        {'metadata': {'name': 'new'}, 'lastTimestamp': '2026-11-02T08:00:01Z', 'message': 'CURRENT_FAILURE'},
        {'metadata': {'name': 'series', 'creationTimestamp': '2026-11-02T07:00:00Z'},
         'firstTimestamp': '2026-11-02T07:00:00Z', 'lastTimestamp': '2026-11-02T07:59:59Z',
         'series': {'lastObservedTime': '2026-11-02T08:00:02Z', 'count': 100},
         'message': 'REPEATED_IN_CURRENT_WINDOW'},
        {'metadata': {}, 'message': 'UNKNOWN_TIME'},
    ]}
    filtered = diagnosis._current_events(json.dumps(events), STARTED)
    assert 'CURRENT_FAILURE' in filtered and 'REPEATED_IN_CURRENT_WINDOW' in filtered
    assert 'OLD_FAILURE' not in filtered and 'UNKNOWN_TIME' not in filtered
    assert 'count' not in filtered and '07:00:00' not in filtered


def test_logs_cannot_override_deployment_start_or_namespace(monkeypatch):
    commands = []
    monkeypatch.setattr('aiopslab.service.shell.Shell.exec',
                        lambda command, timeout: commands.append(shlex.split(command)) or 'current log')
    result = asyncio.run(REAL_READER(
        ['logs', 'deploy/example', '-n', NAMESPACE, '--since=24h',
         '--since-time', '2020-01-01T00:00:00Z'], NAMESPACE, STARTED,
    ))
    command = commands[0]
    assert command[-1] == '--since-time=2026-11-02T08:00:00Z'
    assert 'old-case' not in command and '--since=24h' not in command
    assert '2020-01-01T00:00:00Z' not in result
    assert NAMESPACE in command


def test_describe_never_returns_embedded_event_history(monkeypatch):
    commands = []
    monkeypatch.setattr('aiopslab.service.shell.Shell.exec',
                        lambda command, timeout: commands.append(command) or 'current state')
    asyncio.run(REAL_READER(['describe', 'node', 'worker', '--show-events=true'], NAMESPACE, STARTED))
    assert '--show-events=false' in commands[0] and '--show-events=true' not in commands[0]
    for args in [['describe', 'events'], ['get', 'pods,events']]:
        with pytest.raises(ValueError, match='events'):
            asyncio.run(REAL_READER(args, NAMESPACE, STARTED))


def test_get_events_is_filtered_before_becoming_model_evidence(monkeypatch):
    commands = []
    content = json.dumps({'items': [
        {'lastTimestamp': '2026-11-02T07:00:00Z', 'message': 'old'},
        {'lastTimestamp': '2026-11-02T08:01:00Z', 'message': 'new'},
    ]})
    monkeypatch.setattr('aiopslab.service.shell.Shell.exec',
                        lambda command, timeout: commands.append(shlex.split(command)) or content)
    result = asyncio.run(REAL_READER(['get', 'events', '-A', '-o', 'yaml'], NAMESPACE, STARTED))
    assert commands[0][-2:] == ['-o', 'json']
    assert '-A' not in commands[0] and NAMESPACE in commands[0]
    filtered = json.loads(result.split('\n', 1)[1])
    assert [event['message'] for event in filtered['items']] == ['new']




def test_gap_owner_can_adapt_query_and_use_result_as_normal_evidence():
    focus = {'missing_observation': 'current readiness',
             'args': ['get', 'pods', 'old-pod'], 'compare_with': {'fault_type': 'Misconfiguration'}}
    # The owner replaces a stale suggested Pod name with a live query.
    create = AsyncMock(side_effect=[query(['get', 'pods']), response(output())])
    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    agent = ExpertAgent(load_expert_pool().roles[0], client, 'test-model', NAMESPACE, STARTED,
                        focus_gap=focus)
    result = asyncio.run(agent.diagnose('task', max_steps=2))
    system = create.call_args_list[0].kwargs['messages'][0]['content']
    assert '本轮由你负责优先补齐的关键缺口' in system
    assert 'current readiness' in system and '自主调整只读查询' in system
    assert agent.tool_results[SOURCE]['source']['args'] == ['get', 'pods']
    assert result[0].evidence[0]['source_id'] == SOURCE


def test_qwen_expert_uses_provider_default_reasoning_in_all_phases():
    create = AsyncMock(side_effect=[query(['get', 'pods']), response(output())])
    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    agent = ExpertAgent(load_expert_pool().roles[0], client, 'qwen3.8-flash', NAMESPACE, STARTED)
    result = asyncio.run(agent.diagnose('task', max_steps=2))
    assert result[0].evidence[0]['source_id'] == SOURCE
    query_request, final_request = [call.kwargs for call in create.call_args_list]
    for request in (query_request, final_request):
        assert request['max_tokens'] == 8192
        assert 'extra_body' not in request
        assert 'max_completion_tokens' not in request
        assert 'reasoning_effort' not in request
    assert 'tools' in query_request and 'tools' not in final_request
