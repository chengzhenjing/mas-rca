import asyncio
import json
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from openai.types.chat import ChatCompletionMessage

from aiopslab.orchestrator.action_backend import NativeActionBackend
from aiopslab.multi_agent.diagnosis import ExpertAgent
from aiopslab.multi_agent.experts import load_expert_pool
from aiopslab.multi_agent.tools import enrich_observation


class Actions:
    @staticmethod
    def exec_shell(command: str, timeout: int = 30):
        return 'example 0/1'

    @staticmethod
    def get_logs(namespace: str, service: str):
        return 'connection refused'

    @staticmethod
    def submit(analysis: dict):
        return 'submitted'


def backend():
    problem = SimpleNamespace(actions=Actions(), get_available_actions=lambda: {
        'exec_shell': 'Execute shell', 'get_logs': 'Get logs', 'submit': 'Submit final answer'})
    problem.perform_action = Mock(side_effect=lambda name, *args, **kwargs: getattr(problem.actions, name)(*args, **kwargs))
    return NativeActionBackend(problem)


def test_native_catalog_and_dispatch_use_the_problems_own_actions():
    b = backend()
    schemas = {t['function']['name']: t['function'] for t in b.tools}
    assert set(schemas) == {'exec_shell', 'get_logs'}
    assert schemas['exec_shell']['parameters']['required'] == ['command']
    assert schemas['exec_shell']['parameters']['properties']['timeout']['type'] == 'integer'
    assert asyncio.run(b.execute('exec_shell', {'command': 'kubectl exec pod -- cat /config.json'})) == 'example 0/1'
    b.problem.perform_action.assert_called_once_with('exec_shell', command='kubectl exec pod -- cat /config.json')
    with pytest.raises(ValueError, match='coordinator'):
        asyncio.run(b.execute('submit', {'analysis': {}}))
    assert b.perform('submit', {'fault_type': 'Misconfiguration'}) == 'submitted'


def test_native_gap_validation_does_not_execute_shell_commands():
    b = backend()
    gap = {'tool': 'exec_shell', 'args': ['kubectl rollout restart deploy/example']}
    assert b.check_gap(gap, {})['status'] == 'unverified'
    b.problem.perform_action.assert_not_called()
    previous = {'q1': {'source': {'tool': 'exec_shell', 'parameters': {'command': gap['args'][0]}}}}
    assert b.check_gap(gap, previous)['status'] == 'already_requested'


def test_native_evidence_identity_includes_action_parameters():
    record = {'ok': True, 'output': 'connection refused', 'scope': None,
              'source': {'tool': 'get_logs', 'args': ['ns', 'geo'], 'parameters': {'namespace': 'ns', 'service': 'geo'}},
              'time_range': {'start': '2026-01-01T00:00:00Z', 'end': '2026-01-01T00:00:01Z'}}
    first = enrich_observation(record, 'connection refused')
    record['source']['parameters']['service'] = 'profile'
    second = enrich_observation(record, 'connection refused')
    assert first['observation_id'] != second['observation_id']


def test_expert_uses_native_actions_and_retains_grounded_evidence():
    b = backend()
    role = load_expert_pool().roles[0]
    source_id = role.id + ':q1'
    candidate = {'root_cause': {'component': {'namespace': 'ns', 'kind': 'Pod', 'name': 'example'},
                              'system_level': 'Application', 'fault_type': 'Misconfiguration'},
                 'evidence': [{'source_id': source_id, 'observation': 'example 0/1', 'relation': 'SUPPORTS'}],
                 'evidence_gaps': [{'missing_observation': 'configuration file contents', 'tool': 'exec_shell',
                                    'args': ['kubectl exec example -- cat /config.json'], 'decision_impact': 'distinguish config from code'}],
                 'raw_confidence': 0.7}
    messages = [ChatCompletionMessage.model_validate({'role': 'assistant', 'tool_calls': [
        {'id': 'q1', 'type': 'function', 'function': {'name': 'exec_shell', 'arguments': json.dumps({'command': 'kubectl get pods'})}}]}),
        ChatCompletionMessage(role='assistant', content=json.dumps({'candidates': [candidate]}))]
    call = AsyncMock(side_effect=[SimpleNamespace(choices=[SimpleNamespace(message=m)]) for m in messages])
    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=call)))
    agent = ExpertAgent(role, client, 'test', 'ns', datetime.now(timezone.utc), action_backend=b)
    [result] = asyncio.run(agent.diagnose('diagnose', max_steps=2))
    assert result.evidence[0]['source']['parameters'] == {'command': 'kubectl get pods'}
    assert agent.tool_results[source_id]['backend'] == 'aiopslab_native'
    assert b.problem.perform_action.call_count == 1  # gap validation is not an extra hidden command
    assert 'kubectl_read' not in call.call_args_list[0].kwargs['messages'][0]['content']
    assert {t['function']['name'] for t in call.call_args_list[0].kwargs['tools']} == {'exec_shell', 'get_logs'}


def test_text_orchestrator_uses_the_same_backend():
    from aiopslab.orchestrator.orchestrator import Orchestrator
    b = backend()
    orch = Orchestrator.__new__(Orchestrator)
    orch.action_backend = b
    orch.session = SimpleNamespace(problem=b.problem, add=Mock())
    orch.parser = SimpleNamespace(parse=lambda _: {'api_name': 'get_logs', 'args': ['ns', 'geo'], 'kwargs': {}})
    assert asyncio.run(orch.ask_env('get_logs("ns", "geo")')) == 'connection refused'
    b.problem.perform_action.assert_called_once_with('get_logs', 'ns', 'geo')
