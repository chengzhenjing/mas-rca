import asyncio

import pytest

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


def test_threshold_rule_stops_when_top1_reaches_tau_even_if_delta_is_high():
    decision = decide(0.9, 'threshold')
    assert decision.action == 'stop' and not decision.forced
    assert decision.top1_candidate['id'] == 'a'
    assert decision.delta_detail['p_top1'] == 0.9 and decision.delta_detail['tau'] == 0.8
    assert decision.delta_hat >= 0.05          # Δ̂ is still recorded for audit


def test_threshold_rule_continues_below_tau_and_round_cap_still_forces_stop():
    assert decide(0.5, 'threshold').action == 'adjust'
    capped = decide(0.5, 'threshold', round_num=3)
    assert capped.action == 'stop' and capped.forced


def test_unknown_stop_rule_is_rejected():
    with pytest.raises(ValueError, match='stop rule'):
        decide(0.5, 'votes')
