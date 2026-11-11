"""Current-gap estimates use diagnostic state, never residual-gap closure rates."""
import asyncio
import json
from unittest.mock import AsyncMock

import pytest

from aiopslab.multi_agent.stop_adjust import _estimate_gap_stats


def test_current_gap_changes_estimate_even_with_identical_history():
    async def estimate(messages):
        payload = json.loads(messages[1]['content'])
        easy = payload['gap']['missing_observation'] == 'current port'
        return json.dumps({'p_close': 0.9 if easy else 0.1, 'delta_p': 0.2,
                           'reason': 'Live Service port is available; historical source code is not'})
    call = AsyncMock(side_effect=estimate)
    history = [{'gaps': [], 'observed_evidence': {}}]
    results = [asyncio.run(_estimate_gap_stats({'missing_observation': gap}, history,
                                               workspace={}, llm_call=call))
               for gap in ['current port', 'historical source code']]
    assert [r['p_close'] for r in results] == [0.9, 0.1]
    assert all(r['method'] == 'llm_estimate' and not r['prior_used'] for r in results)


def test_estimator_receives_competing_candidates_and_evidence_without_history_labels():
    call = AsyncMock(return_value='{"p_close":0.6,"delta_p":0.2,"reason":"Query distinguishes causes"}')
    ws = {'candidates': {'c': {'id': 'c', 'component': {'name': 'svc'},
                             'system_level': 'Application', 'fault_type': 'Misconfiguration',
                             'confidence': 0.7}},
          'evidence': {'e': {'kind': 'observed', 'value': 'port: 27017'},
                       'r': {'kind': 'required', 'value': 'not yet observed'}}}
    history = [{'ground_truth': {'fault_type': 'SECRET_LABEL'},
                'observed_evidence': {'h': {'value': 'historical observation'}}}]
    gap = {'candidate_id': 'c', 'missing_observation': 'effective port', 'args': ['get', 'svc', 'svc']}
    asyncio.run(_estimate_gap_stats(gap, history, workspace=ws, llm_call=call))
    payload = json.loads(call.call_args.args[0][1]['content'])
    assert payload['gap'] == gap
    assert payload['candidates'][0]['id'] == 'c'
    assert payload['observations'][0]['value'] == 'port: 27017'
    assert 'SECRET_LABEL' not in json.dumps(payload)
    assert 'not yet observed' not in json.dumps(payload)


@pytest.mark.parametrize('response', [
    'not JSON', '{}', '[]',
    '{"p_close":true,"delta_p":0.2,"reason":"invalid"}',
    '{"p_close":NaN,"delta_p":0.2,"reason":"invalid"}',
    '{"p_close":0.5,"delta_p":-1,"reason":"invalid"}',
    '{"p_close":0.5,"delta_p":0.2,"reason":""}',
])
def test_invalid_estimate_uses_audited_uncertain_prior(response):
    result = asyncio.run(_estimate_gap_stats({}, [], workspace={},
                                            llm_call=AsyncMock(return_value=response)))
    assert result['p_close'] == 0.4 and result['delta_p'] == 0.15
    assert result['method'] == 'prior' and result['prior_used']
    assert result['error']


def test_model_failure_is_not_treated_as_zero_expected_gain():
    result = asyncio.run(_estimate_gap_stats({}, [], workspace={},
                                            llm_call=AsyncMock(side_effect=RuntimeError('offline'))))
    assert result['p_close'] * result['delta_p'] == pytest.approx(0.06)
    assert result['error']['message'] == 'offline'


def test_no_model_uses_explicit_prior():
    result = asyncio.run(_estimate_gap_stats({}, [], workspace={}))
    assert result['method'] == 'prior' and result['prior_used']
