"""Unified observation gaps recruit existing domain experts from the pool only."""
import asyncio
import json
from unittest.mock import AsyncMock

import pytest

from aiopslab.multi_agent.experts import ExpertPool, ExpertRole, TeamConfig, load_expert_pool
from aiopslab.multi_agent.stop_adjust import (
    AdjustAction, StopAdjustInput, _recruit_by_llm, _recruit_by_rules,
    _validate_recruits, assess_stop_adjust,
)
from aiopslab.multi_agent.team_selection import select_initial_team


def gap(args=None, gid='gap-config'):
    return {'gap_id': gid, 'id': gid,
            'component': {'namespace': 'ns', 'kind': 'Deployment', 'name': 'svc'},
            'hypotheses': [{'system_level': 'Application', 'fault_type': 'Code Defect'},
                           {'system_level': 'Application', 'fault_type': 'Misconfiguration'}],
            'missing_observation': 'effective config or startup error',
            'decision_impact': 'Distinguish configuration from code failure',
            'args': args if args is not None else ['get', 'configmap', 'svc']}


def workspace():
    return {'candidates': {'c': {'id': 'c', 'component': gap()['component'],
                               'system_level': 'Application', 'fault_type': 'Code Defect',
                               'confidence': 0.6, 'gap_ids': ['gap-config'], 'assessment': {}}},
            'evidence': {}, 'relations': [], 'votes': [],
            'gaps': [{**gap(), 'candidate_id': 'c'}]}


@pytest.mark.parametrize('missing', [gap(), gap(['logs', 'svc'], 'gap-log')])
@pytest.mark.parametrize('classification', ['system_layer', 'fault_type', 'observability'])
def test_rule_fallback_matches_query_to_existing_pool_roles(missing, classification):
    pool = load_expert_pool(classification=classification)
    team = TeamConfig.from_roles([])
    actions = _recruit_by_rules([missing], team, pool, 2)
    assert actions
    assert all(a.source == 'pool' and a.role.kind == 'domain' and a.role == pool.get_role(a.role_id)
               for a in actions)
    assert len({a.role_id for a in actions}) == len(actions) <= 2


def test_concrete_gap_is_in_llm_payload_and_can_recruit_from_pool():
    pool = load_expert_pool()
    team = TeamConfig.from_roles([pool.get_role('infra_host')])
    call = AsyncMock(return_value=json.dumps({'recruits': [
        {'gap_id': 'gap-config', 'source': 'pool', 'role_id': 'app_service', 'reason': 'Compare app causes'}]}))
    actions = asyncio.run(_recruit_by_llm([gap()], team, pool, 2, call))
    payload = json.loads(call.call_args.args[0][1]['content'])
    assert payload['gaps'][0]['gap_id'] == 'gap-config'
    assert payload['gaps'][0]['missing_observation'] == gap()['missing_observation']
    assert 'type' not in payload['gaps'][0] and 'category' not in payload['gaps'][0]
    assert actions[0].role is pool.get_role('app_service')


@pytest.mark.parametrize('item', [
    {'gap_id': 'gap-config', 'source': 'targeted', 'description': 'new expert', 'reason': 'needed'},
    {'gap_id': 'gap-config', 'source': 'pool', 'role_id': 'invented_id', 'reason': 'needed'},
])
def test_invalid_model_recruitment_falls_back_without_growing_pool(item):
    pool = load_expert_pool()
    team = TeamConfig.from_roles([pool.get_role('k8s_control_plane')])
    call = AsyncMock(return_value=json.dumps({'recruits': [item]}))
    decision = asyncio.run(assess_stop_adjust(
        StopAdjustInput(workspace(), team, 1, 3, pool=pool), llm_call=call))
    assert decision.action == 'adjust'
    assert decision.recruitment['method'] == 'rules'
    assert decision.recruitment['llm_error']
    assert decision.next_pool is pool
    assert all(r.kind == 'domain' and r == pool.get_role(r.id) for r in decision.next_team.roles)
    assert all(a.source == 'pool' for a in decision.adjust_actions if a.op == 'add')


def test_legacy_targeted_entry_is_not_available_for_recruitment():
    pool = load_expert_pool().add(ExpertRole('old_target', 'legacy generated expert', kind='targeted'))
    team = TeamConfig.from_roles([pool.get_role('infra_host')])
    call = AsyncMock(return_value='{"recruits":[]}')
    asyncio.run(_recruit_by_llm([gap()], team, pool, 2, call))
    payload = json.loads(call.call_args.args[0][1]['content'])
    assert all(r['role_id'] != 'old_target' for r in payload['available_pool_roles'])
    with pytest.raises(ValueError, match='Targeted experts'):
        _validate_recruits({'recruits': [{'gap_id': 'gap-config', 'source': 'pool',
                                         'role_id': 'old_target', 'reason': 'reuse'}]}, [gap()], team, pool, 2)
    with pytest.raises(ValueError, match='existing domain pool role'):
        AdjustAction('add', 'old_target', 'reuse', role=pool.get_role('old_target'), source='pool')


def test_initial_selection_and_default_fallback_exclude_legacy_targeted_roles():
    pool = load_expert_pool().add(ExpertRole('old_target', 'legacy generated expert', kind='targeted'))
    call = AsyncMock(return_value=json.dumps({'roles': [
        {'role_id': 'app_service', 'reason': 'app'}, {'role_id': 'infra_host', 'reason': 'host'}]}))
    team, _ = asyncio.run(select_initial_team(pool, context={}, services={}, experiences=[], llm_call=call))
    payload = json.loads(call.call_args.args[0][1]['content'])
    assert all(r['kind'] == 'domain' for r in payload['expert_pool'])
    assert all(r.kind == 'domain' for r in team.roles)
    assert all(r.kind == 'domain' for r in TeamConfig.default(pool).roles)


def test_empty_candidate_pool_skips_recruitment_model_call():
    pool = load_expert_pool()
    call = AsyncMock(side_effect=AssertionError('all pool roles already active'))
    assert asyncio.run(_recruit_by_llm([gap()], TeamConfig.default(pool), pool, 2, call)) == []
    call.assert_not_called()


def test_rule_fallback_leaves_gap_with_existing_expert_when_no_pool_role_covers_it():
    pool = ExpertPool('custom', (ExpertRole('custom', 'custom domain'),))
    assert _recruit_by_rules([gap(), gap(['logs', 'svc'], 'gap-log')], TeamConfig.default(pool), pool, 2) == []


def test_cannot_pass_generated_or_rewritten_roles_as_current_team():
    pool = load_expert_pool()
    with pytest.raises(ValueError, match='Only domain pool experts'):
        StopAdjustInput(workspace(), TeamConfig.from_roles([ExpertRole('target', 'new', kind='targeted')]), 1, 3)
    changed = ExpertRole('app_service', 'rewritten responsibility')
    with pytest.raises(ValueError, match='unchanged members'):
        StopAdjustInput(workspace(), TeamConfig.from_roles([changed]), 1, 3, pool=pool)
