import asyncio
import json
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

import run_diagnosis
from aiopslab.multi_agent.run_result import RoundResult


@pytest.mark.parametrize('mechanism', ['removed_endpoint', 'retained_target_port'])
@pytest.mark.parametrize('profile', ['off', 'core', 'compat'])
def test_native_submit_and_saved_result_use_adapted_labels_but_workspace_stays_frozen(
        monkeypatch, tmp_path, profile, mechanism):
    retained = mechanism == 'retained_target_port'
    expected_success = retained and profile != 'off'
    original_fault = 'Misconfiguration' if retained else 'Code Defect'
    expected_fault = original_fault
    expected_level = 'Virtualization' if expected_success else 'Application'
    client = MagicMock()
    trace = SimpleNamespace(usage=[], section=lambda *a, **k: None,
                            wrap_client=lambda *a: client.chat.completions.create)
    problem = MagicMock(namespace='ns')
    problem.app.name = 'service'

    def native_eval(submission, *_):
        level_ok = submission['system_level'] == ('Virtualization' if retained else 'Application')
        fault_ok = submission['fault_type'] == 'Misconfiguration'
        return {'success': level_ok and fault_ok, 'system_level_correct': level_ok,
                'fault_type_correct': fault_ok, 'TTA': 1}

    problem.eval.side_effect = native_eval
    session = MagicMock(problem=problem)
    orch = SimpleNamespace(session=session, init_problem=lambda *a: None,
                           register_agent=lambda *a, **k: None)
    monkeypatch.setattr(run_diagnosis, 'Trace', lambda *a: trace)
    monkeypatch.setattr(run_diagnosis, 'Orchestrator', lambda **k: orch)
    monkeypatch.setattr(run_diagnosis, 'ground_truth_for', lambda *a: {
        'component': None, 'system_level': 'Virtualization' if retained else 'Application',
        'fault_type': 'Misconfiguration'})
    monkeypatch.setattr(run_diagnosis, 'collect_services', lambda *a: {})
    monkeypatch.setattr(run_diagnosis.run_result, 'write_result_md', lambda *a: None)
    monkeypatch.setattr(run_diagnosis, 'make_llm_call', lambda *a: None)
    workspace = {'candidates': {'c': {'id': 'c', 'confidence': 0.8,
                 'component': {'kind': 'Deployment', 'name': 'api-worker', 'namespace': 'ns'},
                 'system_level': 'Application', 'fault_type': original_fault, 'gap_ids': []}},
                 'evidence': {}, 'relations': [], 'gaps': []}

    async def round_result(n, team, **kwargs):
        records = {'role': {
            'role:q1': {'source': {'args': ['logs', 'deployment/api-worker', '-n', 'ns']},
                        'output': 'Read database URL: backend:12345\npanic: no reachable servers', 'ok': True},
            'role:q2': {'source': {'args': ['get', 'svc', 'backend', '-n', 'ns', '-o', 'json']},
                        'output': json.dumps({'kind': 'Service', 'metadata': {'name': 'backend'},
                                              'spec': {'ports': [{'port': 23456}]}}), 'ok': True}}}
        if retained:
            records = {'role': {
                'role:q1': {'source': {'args': ['get', 'svc', 'api-worker', '-n', 'ns', '-o', 'json']},
                            'output': json.dumps({'kind': 'Service', 'metadata': {'name': 'api-worker'},
                                                 'spec': {'ports': [{'port': 80, 'targetPort': 9999}]}}), 'ok': True},
                'role:q2': {'source': {'args': ['get', 'deploy', 'api-worker', '-n', 'ns', '-o', 'json']},
                            'output': json.dumps({'kind': 'Deployment', 'metadata': {'name': 'api-worker'},
                                                 'spec': {'template': {'spec': {'containers': [
                                                     {'ports': [{'containerPort': 9090}]}]}}}}), 'ok': True}}}
        (kwargs['folder'] / f'round{n}_tool_results.json').write_text(json.dumps(records))
        return RoundResult(n, team, workspace)

    monkeypatch.setattr(run_diagnosis, 'run_round', round_result)
    result = asyncio.run(run_diagnosis.run_problem('synthetic', client=client, provider='test', model='test',
        max_rounds=1, memory=None, pool_path=None, folder=tmp_path,
        team_mode='static', label_adapter=profile))
    assert result['success'] is expected_success
    assert result['submitted']['fault_type'] == expected_fault
    assert result['submitted']['system_level'] == expected_level
    assert session.set_solution.call_args.args[0]['fault_type'] == expected_fault
    assert session.set_solution.call_args.args[0]['system_level'] == expected_level
    assert problem.eval.call_args.args[0]['fault_type'] == expected_fault
    assert problem.eval.call_args.args[0]['system_level'] == expected_level
    assert workspace['candidates']['c']['fault_type'] == original_fault
    assert workspace['candidates']['c']['system_level'] == 'Application'
    if profile != 'off':
        assert result['submitted_before_adapter']['fault_type'] == original_fault
        assert result['success_before_adapter'] is False
        assert json.loads((tmp_path / 'label_adapter.json').read_text())['changed'] is retained
