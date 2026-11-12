import asyncio
import json
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

import run_diagnosis
from aiopslab.multi_agent.run_result import RoundResult


@pytest.mark.parametrize('profile,expected_fault,expected_success', [
    ('off', 'Code Defect', False), ('compat', 'Misconfiguration', True)])
def test_native_submit_and_saved_result_use_adapted_labels_but_workspace_stays_frozen(
        monkeypatch, tmp_path, profile, expected_fault, expected_success):
    client = MagicMock()
    trace = SimpleNamespace(usage=[], section=lambda *a, **k: None,
                            wrap_client=lambda *a: client.chat.completions.create)
    problem = MagicMock(namespace='ns')
    problem.app.name = 'service'

    def native_eval(submission, *_):
        ok = submission['fault_type'] == 'Misconfiguration'
        return {'success': ok, 'system_level_correct': True, 'fault_type_correct': ok, 'TTA': 1}

    problem.eval.side_effect = native_eval
    session = MagicMock(problem=problem)
    orch = SimpleNamespace(session=session, init_problem=lambda *a: None,
                           register_agent=lambda *a, **k: None)
    monkeypatch.setattr(run_diagnosis, 'Trace', lambda *a: trace)
    monkeypatch.setattr(run_diagnosis, 'Orchestrator', lambda **k: orch)
    monkeypatch.setattr(run_diagnosis, 'ground_truth_for', lambda *a: {
        'component': None, 'system_level': 'Application', 'fault_type': 'Misconfiguration'})
    monkeypatch.setattr(run_diagnosis, 'collect_services', lambda *a: {})
    monkeypatch.setattr(run_diagnosis.run_result, 'write_result_md', lambda *a: None)
    monkeypatch.setattr(run_diagnosis, 'make_llm_call', lambda *a: None)
    workspace = {'candidates': {'c': {'id': 'c', 'confidence': 0.8,
                 'component': {'kind': 'Deployment', 'name': 'api-worker', 'namespace': 'ns'},
                 'system_level': 'Application', 'fault_type': 'Code Defect', 'gap_ids': []}},
                 'evidence': {}, 'relations': [], 'gaps': []}

    async def round_result(n, team, **kwargs):
        records = {'role': {
            'role:q1': {'source': {'args': ['logs', 'deployment/api-worker', '-n', 'ns']},
                        'output': 'Read database URL: backend:12345\npanic: no reachable servers', 'ok': True},
            'role:q2': {'source': {'args': ['get', 'svc', 'backend', '-n', 'ns', '-o', 'json']},
                        'output': json.dumps({'kind': 'Service', 'metadata': {'name': 'backend'},
                                              'spec': {'ports': [{'port': 23456}]}}), 'ok': True}}}
        (kwargs['folder'] / f'round{n}_tool_results.json').write_text(json.dumps(records))
        return RoundResult(n, team, workspace)

    monkeypatch.setattr(run_diagnosis, 'run_round', round_result)
    result = asyncio.run(run_diagnosis.run_problem('synthetic', client=client, provider='test', model='test',
        max_rounds=1, memory=None, pool_path=None, folder=tmp_path,
        team_mode='static', label_adapter=profile))
    assert result['success'] is expected_success
    assert result['submitted']['fault_type'] == expected_fault
    assert session.set_solution.call_args.args[0]['fault_type'] == expected_fault
    assert problem.eval.call_args.args[0]['fault_type'] == expected_fault
    assert workspace['candidates']['c']['fault_type'] == 'Code Defect'
    if profile != 'off':
        assert result['submitted_before_adapter']['fault_type'] == 'Code Defect'
        assert result['success_before_adapter'] is False
        assert json.loads((tmp_path / 'label_adapter.json').read_text())['changed']
