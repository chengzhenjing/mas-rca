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
