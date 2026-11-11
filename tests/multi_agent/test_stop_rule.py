import asyncio
from unittest.mock import AsyncMock

import pytest

from aiopslab.multi_agent import stop_adjust
from aiopslab.multi_agent.experts import TeamConfig, load_expert_pool
from aiopslab.multi_agent.stop_adjust import StopAdjustInput, assess_stop_adjust


def workspace(top):
    comp = {'namespace': 'ns', 'kind': 'Deployment', 'name': 'svc'}
    cands = {cid: {'id': cid, 'component': comp, 'system_level': level, 'fault_type': 'Operation Error',
                   'confidence': conf, 'gap_ids': ['g1'] if cid == 'a' else [],
                   'assessment': {'supporting_evidence_ids': [], 'contradicting_evidence_ids': [], 'reason': 'x'}}
             for cid, level, conf in [('a', 'Virtualization', top), ('b', 'Application', 0.1)]}
    # An open gap on the top-1 keeps Δ̂ = prior 0.4 × 0.15 = 0.06 ≥ ε, so the Δ̂ rule would continue.
    return {'candidates': cands, 'evidence': {}, 'relations': [], 'votes': [],
            'gaps': [{'id': 'g1', 'candidate_id': 'a', 'missing_observation': 'who scaled', 'args': []}]}


def decide(top, stop_rule, round_num=1, tau=0.8):
    pool = load_expert_pool()
    inp = StopAdjustInput(workspace=workspace(top), team=TeamConfig.from_roles(pool.roles[:2]), round_num=round_num,
                          max_rounds=3, pool=pool, stop_rule=stop_rule, tau=tau)
    return asyncio.run(assess_stop_adjust(inp))


def test_default_delta_rule_continues_on_confident_top1_with_marginal_gain():
    decision = decide(0.9, 'delta')
    assert decision.action == 'adjust' and decision.delta_detail['stop_rule'] == 'delta'
    assert decision.delta_hat == pytest.approx(0.06)


@pytest.mark.parametrize(('top', 'round_num', 'action', 'forced'), [
    (0.8, 1, 'stop', False),
    (0.5, 1, 'adjust', False),
    (0.5, 3, 'stop', True),
])
def test_threshold_rule_skips_delta_estimation(monkeypatch, top, round_num, action, forced):
    estimate_delta = AsyncMock(side_effect=AssertionError('threshold must skip delta estimation'))
    monkeypatch.setattr(stop_adjust, 'delta_hat_breakdown', estimate_delta)

    decision = decide(top, 'threshold', round_num=round_num)

    estimate_delta.assert_not_called()
    assert decision.action == action and decision.forced == forced
    assert decision.delta_hat is None
    assert decision.delta_detail == {'stop_rule': 'threshold', 'tau': 0.8, 'p_top1': top}
    if action == 'stop':
        assert decision.top1_candidate['id'] == 'a'


def test_unknown_stop_rule_is_rejected():
    with pytest.raises(ValueError, match='stop rule'):
        decide(0.5, 'votes')


def sequence_step(ws, previous=None, streak=0, round_num=1, max_rounds=8, gain_call=None):
    pool = load_expert_pool()
    inp = StopAdjustInput(workspace=ws, team=TeamConfig.from_roles(pool.roles[:2]),
                          round_num=round_num, max_rounds=max_rounds, adjust_team=False,
                          previous_top1=previous, low_gain_streak_prev=streak)
    return asyncio.run(assess_stop_adjust(inp, gain_llm_call=gain_call))


def test_two_low_gain_rounds_with_same_diagnosis_stop_even_when_ids_change():
    ws = workspace(0.7)
    ws['gaps'] = []
    first = sequence_step(ws)
    assert first.action == 'adjust' and first.delta_detail['low_gain_streak'] == 1
    previous = dict(ws['candidates']['a'], id='prior-scope-id')
    second = sequence_step(ws, previous, 1, 2)
    assert second.action == 'stop' and not second.forced
    assert second.delta_detail['low_gain_streak'] == 2


@pytest.mark.parametrize('change', ['name', 'namespace', 'kind', 'system_level', 'fault_type'])
def test_changed_candidate_resets_low_gain_streak(change):
    ws = workspace(0.7)
    ws['gaps'] = []
    previous = {**ws['candidates']['a'], 'component': dict(ws['candidates']['a']['component'])}
    (previous['component'] if change in previous['component'] else previous)[change] = 'different'
    decision = sequence_step(ws, previous, 1, 2)
    assert decision.action == 'adjust'
    assert decision.delta_detail['low_gain_streak'] == 1
    assert not decision.delta_detail['same_top1']


def test_recovery_to_high_gain_resets_streak_and_passes_gap_forward():
    import json
    ws = workspace(0.7)
    call = AsyncMock(return_value=json.dumps({'p_close': 0.9, 'delta_p': 0.4, 'reason': 'Actionable gap'}))
    decision = sequence_step(ws, ws['candidates']['a'], 1, 2, gain_call=call)
    assert decision.action == 'adjust' and decision.delta_detail['low_gain_streak'] == 0
    assert decision.next_gap['id'] == 'g1'
    assert decision.delta_detail['gain_estimate']['method'] == 'llm_estimate'


def test_reversal_uses_expected_gain_without_comparing_different_confidences():
    ws = workspace(0.61)
    previous = {**ws['candidates']['a'], 'fault_type': 'Misconfiguration', 'confidence': 0.78}
    decision = sequence_step(ws, previous, 1, 3)
    assert decision.delta_hat == pytest.approx(0.06)
    assert decision.delta_detail['actual_gain'] is None
    assert decision.action == 'adjust'
    assert decision.delta_detail['low_gain_streak'] == 0


def test_same_candidate_blends_observed_and_expected_gain():
    ws = workspace(0.78)
    previous = {**ws['candidates']['a'], 'confidence': 0.7}
    decision = sequence_step(ws, previous, 0, 2)
    assert decision.delta_hat == pytest.approx(0.07)
    assert decision.delta_detail['actual_gain'] == pytest.approx(0.08)


def test_round_limit_stops_without_waiting_for_stability():
    decision = sequence_step(workspace(0.9), round_num=1, max_rounds=1)
    assert decision.action == 'stop' and decision.forced
    assert decision.next_gap is None


def test_no_gap_does_not_call_gain_model():
    ws = workspace(0.7)
    ws['gaps'] = []
    call = AsyncMock(side_effect=AssertionError('No gap to estimate'))
    decision = sequence_step(ws, gain_call=call)
    call.assert_not_called()
    assert decision.delta_hat == 0
