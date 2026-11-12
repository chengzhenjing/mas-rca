"""--no-calibration: run_round must skip calibrate_workspace and keep the assessed confidence."""
import asyncio
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

run_diagnosis = pytest.importorskip('run_diagnosis')

ASSESSED = {'scope': {'namespace': 'ns', 'started_at': '2026-01-01T00:00:00+00:00'},
            'candidates': {'c': {'id': 'c', 'component': {'namespace': 'ns', 'kind': 'Deployment', 'name': 'svc'},
                                 'system_level': 'Virtualization', 'fault_type': 'Operation Error',
                                 'confidence': 0.6, 'gap_ids': [], 'assessment': {
                                     'supporting_evidence_ids': [], 'contradicting_evidence_ids': [], 'reason': 'x'}}},
            'evidence': {'e1': {'kind': 'observed', 'value': 'replicas: 0'}},
            'relations': [], 'votes': [], 'gaps': [], 'closed_gaps': []}


def run(monkeypatch, tmp_path, calibrate, team_result=None, experiences=None, memory=None):
    calibrator = AsyncMock(return_value={**ASSESSED, 'memory_calibration': {'method': 'llm'}})
    monkeypatch.setattr(run_diagnosis, 'calibrate_workspace', calibrator)
    monkeypatch.setattr(run_diagnosis, 'assess_workspace', AsyncMock(return_value=ASSESSED))
    monkeypatch.setattr(run_diagnosis, 'diagnose_team', AsyncMock(return_value=team_result or {}))
    monkeypatch.setattr(run_diagnosis, 'collect_services', lambda *a, **k: {})
    monkeypatch.setattr(run_diagnosis, 'ExpertAgent', lambda *a, **k: None)
    team = SimpleNamespace(ids=[], roles=[])
    trace = SimpleNamespace(section=lambda *a, **k: None)
    result = asyncio.run(run_diagnosis.run_round(
        1, team, client=None, model='m', orch=None, namespace='ns', memory=memory,
        started=datetime(2026, 1, 1, tzinfo=timezone.utc),
        context={'application_name': 'app'}, experiences=([{'round_id': 'old'}] if experiences is None else experiences), incident_id='i',
        folder=tmp_path, trace=trace, llm_call=None, calibrate=calibrate))
    return result, calibrator


def test_calibration_runs_by_default(monkeypatch, tmp_path):
    result, calibrator = run(monkeypatch, tmp_path, True)
    calibrator.assert_awaited_once()
    assert result.workspace['memory_calibration']['method'] == 'llm'


def test_no_calibration_keeps_assessed_confidence(monkeypatch, tmp_path):
    result, calibrator = run(monkeypatch, tmp_path, False)
    calibrator.assert_not_called()
    assert result.workspace['candidates']['c']['confidence'] == 0.6
    assert result.workspace['memory_calibration'] == {'method': 'disabled', 'round_ids': []}


def test_run_round_classifies_output_validation_separately_from_execution(monkeypatch, tmp_path):
    result, _ = run(monkeypatch, tmp_path, False, team_result={
        'app_service': run_diagnosis.DiagnosisOutputError('invalid evidence'),
        'db_middleware': ValueError('tool execution error'),
    })
    assert result.errors['app_service']['stage'] == 'output_validation'
    assert result.errors['db_middleware']['stage'] == 'execution'


@pytest.mark.parametrize('proposer, expected_owner', [('db_middleware', 'db_middleware'),
                                                    ('removed_role', 'app_service')])
def test_run_round_assigns_gap_to_one_owner_without_forcing_query(monkeypatch, tmp_path, proposer, expected_owner):
    import json
    from aiopslab.multi_agent.experts import ExpertRole, TeamConfig
    team = TeamConfig.from_roles([ExpertRole('app_service', 'app'), ExpertRole('db_middleware', 'db')])
    gap = {'id': 'g1', 'missing_observation': 'effective database port',
           'args': ['get', 'svc', 'mongodb'], 'proposals': [{'agent_id': proposer}]}
    agents = []

    def make_agent(role, *args, **kwargs):
        agent = SimpleNamespace(role=role, tool_results={}, gap_checks=[], **kwargs)
        agents.append(agent)
        return agent

    monkeypatch.setattr(run_diagnosis, 'ExpertAgent', make_agent)
    monkeypatch.setattr(run_diagnosis, 'diagnose_team', AsyncMock(return_value={}))
    monkeypatch.setattr(run_diagnosis, 'collect_services', lambda *a, **k: {})
    monkeypatch.setattr(run_diagnosis, 'assess_workspace', AsyncMock(return_value=ASSESSED))
    asyncio.run(run_diagnosis.run_round(
        2, team, client=None, model='m', orch=None, namespace='ns', memory=None,
        started=datetime(2026, 1, 1, tzinfo=timezone.utc), context={'application_name': 'app'},
        experiences=[], incident_id='i', folder=tmp_path,
        trace=SimpleNamespace(section=lambda *a, **k: None), llm_call=None,
        calibrate=False, share_evidence=False, focus_gap=gap))
    owners = [a for a in agents if a.focus_gap]
    assert [a.role.id for a in owners] == [expected_owner]
    assert owners[0].focus_gap == gap
    assert all(a.previous_workspace is None for a in agents)
    metadata = json.loads((tmp_path / 'round2_metadata.json').read_text())
    assert metadata['focus_owner'] == expected_owner
    assert metadata['focus_gap'] == gap


@pytest.mark.parametrize('epsilon,expected_rounds', [(0.05, 2), (0.0, 5)])
def test_problem_loop_carries_low_gain_streak_and_gap_to_next_round(monkeypatch, tmp_path, epsilon, expected_rounds):
    import copy
    import json
    from unittest.mock import MagicMock
    from aiopslab.multi_agent.run_result import RoundResult

    client = MagicMock()
    trace = SimpleNamespace(usage=[], section=lambda *a, **k: None,
                            wrap_client=lambda *a: client.chat.completions.create)
    problem = MagicMock(namespace='ns')
    problem.app.name = 'test-app'
    problem.eval.return_value = {'success': True, 'system_level_correct': True,
                                 'fault_type_correct': True, 'TTA': 1}
    session = MagicMock(problem=problem)
    orch = SimpleNamespace(session=session, init_problem=lambda *a: None, register_agent=lambda *a, **k: None)
    model_call = AsyncMock(return_value='{"p_close":0.1,"delta_p":0.15,"reason":"Low remaining gain"}')
    monkeypatch.setattr(run_diagnosis, 'Trace', lambda *a: trace)
    monkeypatch.setattr(run_diagnosis, 'Orchestrator', lambda **k: orch)
    monkeypatch.setattr(run_diagnosis, 'make_llm_call', lambda *a: model_call)
    monkeypatch.setattr(run_diagnosis, 'ground_truth_for', lambda *a: {
        'component': None, 'system_level': 'Virtualization', 'fault_type': 'Operation Error'})
    monkeypatch.setattr(run_diagnosis, 'collect_services', lambda *a: {})
    monkeypatch.setattr(run_diagnosis.run_result, 'write_result_md', lambda *a: None)
    calls = []

    async def round_result(n, team, **kwargs):
        calls.append(kwargs)
        ws = copy.deepcopy(ASSESSED)
        ws['gaps'] = [{'id': 'g1', 'candidate_id': 'c', 'missing_observation': 'who scaled',
                       'args': ['get', 'deploy', 'svc'], 'proposals': [{'agent_id': 'k8s_control_plane'}]}]
        return RoundResult(n, team, ws)

    monkeypatch.setattr(run_diagnosis, 'run_round', round_result)
    folder = tmp_path / 'Full' / 'case' / 'repeat1'
    results = asyncio.run(run_diagnosis.run_problem(
        'case', client=client, provider='test', model='test', max_rounds=5, memory=None,
        pool_path=None, folder=folder, team_mode='static', share_evidence=False, epsilon=epsilon))
    assert results['rounds'] == expected_rounds
    assert calls[0]['focus_gap'] is None
    assert calls[1]['focus_gap']['id'] == 'g1'
    assert calls[1]['previous_workspace'] is None
    first = json.loads((folder / 'stop_adjust_round1.json').read_text())
    last = json.loads((folder / f'stop_adjust_round{expected_rounds}.json').read_text())
    assert first['delta_detail']['low_gain_streak'] == (1 if epsilon else 0)
    assert last['delta_detail']['low_gain_streak'] == (2 if epsilon else 0)
    assert last['action'] == 'stop' and last['forced'] == (epsilon == 0)
    assert model_call.await_count == expected_rounds
    assert [call.args[1] for call in model_call.call_args_list] == [
        f'gap_gain_round{n}' for n in range(1, expected_rounds + 1)]
    config = json.loads((folder / 'model_config.json').read_text())
    assert config['delta_policy']['epsilon'] == epsilon


def test_review_runs_without_any_retrieved_history(monkeypatch, tmp_path):
    _, calibrator = run(monkeypatch, tmp_path, True, experiences=[])
    calibrator.assert_awaited_once()
    assert calibrator.await_args.kwargs['experiences'] == []


def test_retrieval_refresh_uses_shared_observations_before_review(monkeypatch, tmp_path):
    import json
    from unittest.mock import MagicMock
    memory = MagicMock()
    memory.query.return_value = [{'round_id': 'cross-app'}]
    history = []
    _, calibrator = run(monkeypatch, tmp_path, True, experiences=history, memory=memory)
    memory.query.assert_called_once()
    assert memory.query.call_args.kwargs['observations'] == {'e1': {'value': 'replicas: 0'}}
    assert history == [{'round_id': 'cross-app'}]
    assert calibrator.await_args.kwargs['experiences'] == history
    assert json.loads((tmp_path / 'round1_memory_retrieval.json').read_text()) == history
