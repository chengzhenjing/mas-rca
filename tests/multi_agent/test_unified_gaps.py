"""A single collection of actual missing observations drives all gap consumers."""
import asyncio
import copy
import json
from unittest.mock import AsyncMock

from aiopslab.multi_agent.experts import TeamConfig, load_expert_pool
from aiopslab.multi_agent.stop_adjust import (
    StopAdjustInput, _highest_weight_gap, assess_stop_adjust, detect_gaps,
)


def workspace():
    comp = {'namespace': 'ns', 'kind': 'Deployment', 'name': 'svc'}
    return {'candidates': {
        'c1': {'id': 'c1', 'component': comp, 'system_level': 'Application',
               'fault_type': 'Misconfiguration', 'confidence': 0.7},
        'c2': {'id': 'c2', 'component': comp, 'system_level': 'Application',
               'fault_type': 'Code Defect', 'confidence': 0.6}},
        'evidence': {}, 'relations': [], 'votes': [],
        'gaps': [{'id': 'gap-config', 'candidate_id': 'c1', 'missing_observation': 'effective DB port',
                  'args': ['get', 'configmap', 'svc'],
                  'compare_with': {'system_level': 'Application', 'fault_type': 'Code Defect'},
                  'proposals': [{'agent_id': 'app_service', 'decision_impact': 'Distinguish config from code'}]}]}


def test_unified_gaps_preserve_workspace_ids_queries_and_candidate_context():
    ws = workspace()
    original = copy.deepcopy(ws)
    gaps = detect_gaps(ws)
    assert ws == original
    assert len(gaps) == 1
    assert gaps[0]['id'] == gaps[0]['gap_id'] == 'gap-config'
    assert gaps[0]['args'] == ['get', 'configmap', 'svc']
    assert gaps[0]['decision_impact'] == 'Distinguish config from code'
    assert len(gaps[0]['hypotheses']) == 2
    assert gaps[0]['component'] == ws['candidates']['c1']['component']
    assert 'type' not in gaps[0] and 'category' not in gaps[0]
    assert _highest_weight_gap(ws) == gaps[0]


def test_missing_signal_or_competing_labels_does_not_invent_an_observation_gap():
    ws = workspace()
    ws['gaps'] = []
    assert detect_gaps(ws) == []
    assert _highest_weight_gap(ws) is None


def test_closed_excluded_and_orphan_gaps_are_not_recruited():
    ws = workspace()
    ws['closed_gaps'] = [{'id': 'closed', 'missing_observation': 'already answered'}]
    ws['excluded_gaps'] = [{'id': 'excluded', 'missing_observation': 'not accessible'}]
    ws['gaps'].append({'id': 'orphan', 'candidate_id': 'missing', 'missing_observation': 'unknown object'})
    ws['gaps'].append(copy.deepcopy(ws['gaps'][0]))
    assert [g['id'] for g in detect_gaps(ws)] == ['gap-config']


def test_priority_uses_decision_impact_without_category_labels():
    ws = workspace()
    other = {'id': 'other', 'component': {'namespace': 'ns', 'kind': 'Pod', 'name': 'other'},
             'system_level': 'Application', 'fault_type': 'Dependency Problem', 'confidence': 0.1}
    ws['candidates']['other'] = other
    ws['gaps'].insert(0, {'id': 'gap-other', 'candidate_id': 'other',
                          'missing_observation': 'other logs', 'args': ['logs', 'other']})
    assert [g['id'] for g in detect_gaps(ws)] == ['gap-config', 'gap-other']


def test_estimation_recruitment_and_focus_use_same_gap_id_and_no_type():
    ws = workspace()
    pool = load_expert_pool()
    team = TeamConfig.from_roles([pool.get_role('infra_host')])
    gain_call = AsyncMock(return_value='{"p_close":0.8,"delta_p":0.2,"reason":"Actionable query"}')
    recruit_call = AsyncMock(return_value=json.dumps({'recruits': [
        {'gap_id': 'gap-config', 'source': 'pool', 'role_id': 'app_service', 'reason': 'Inspect config'}]}))
    decision = asyncio.run(assess_stop_adjust(
        StopAdjustInput(ws, team, 1, 3, pool=pool), llm_call=recruit_call, gain_llm_call=gain_call))
    gain_gap = json.loads(gain_call.call_args.args[0][1]['content'])['gap']
    recruit_gap = json.loads(recruit_call.call_args.args[0][1]['content'])['gaps'][0]
    assert decision.action == 'adjust'
    assert gain_gap['id'] == recruit_gap['gap_id'] == decision.next_gap['id'] == decision.gaps[0]['id']
    assert decision.recruitment['added'][0]['gap_id'] == 'gap-config'
    assert 'type' not in recruit_gap and 'category' not in recruit_gap
    assert '开放缺口 1 个' in decision.reasoning
