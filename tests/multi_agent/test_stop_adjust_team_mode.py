import asyncio

from aiopslab.multi_agent.experts import TeamConfig, load_expert_pool
from aiopslab.multi_agent.stop_adjust import StopAdjustInput, assess_stop_adjust


def workspace():
    """Two competing hypotheses on one component (a G1 gap) and an open gap, so dynamic mode adjusts."""
    comp = {'namespace': 'ns', 'kind': 'Deployment', 'name': 'svc'}
    cands = {cid: {'id': cid, 'component': comp, 'system_level': level, 'fault_type': 'Operation Error',
                   'confidence': conf, 'gap_ids': ['g1'] if cid == 'a' else [],
                   'assessment': {'supporting_evidence_ids': [], 'contradicting_evidence_ids': [], 'reason': 'x'}}
             for cid, level, conf in [('a', 'Virtualization', 0.5), ('b', 'Application', 0.4)]}
    return {'candidates': cands, 'evidence': {}, 'relations': [], 'votes': [],
            'gaps': [{'id': 'g1', 'candidate_id': 'a', 'missing_observation': 'who scaled', 'args': [],
                      'compare_with': {'system_level': 'Application', 'fault_type': 'Operation Error'}}]}


def decide(adjust_team):
    pool = load_expert_pool()
    team = TeamConfig.from_roles(pool.roles[:2])
    inp = StopAdjustInput(workspace=workspace(), team=team, round_num=1, max_rounds=3, pool=pool,
                          adjust_team=adjust_team, recruit_targeted=True)
    return team, asyncio.run(assess_stop_adjust(inp))


def test_dynamic_mode_changes_the_team():
    team, decision = decide(True)
    assert decision.action == 'adjust' and decision.next_team.ids != team.ids


def test_static_mode_continues_with_the_same_team_and_no_new_roles():
    team, decision = decide(False)
    assert decision.action == 'adjust' and decision.next_team.ids == team.ids
    assert decision.adjust_actions == [] and decision.next_pool is None
    assert decision.recruitment == {'method': 'static', 'added': []}
