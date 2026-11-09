"""Switch 5: --recruit-targeted controls whether targeted experts are generated for gaps."""
import asyncio
import json
from unittest.mock import AsyncMock

import pytest

from aiopslab.multi_agent.experts import ExpertPool, ExpertRole, TeamConfig, load_expert_pool
from aiopslab.multi_agent.stop_adjust import StopAdjustInput, assess_stop_adjust


def workspace_with_open_gap():
    """One Application candidate with missing application signals (G3)."""
    return {
        'candidates': {
            'c1': {'id': 'c1', 'component': {'namespace': 'ns', 'kind': 'Deployment', 'name': 'svc'},
                   'system_level': 'Application', 'fault_type': 'Code Defect', 'confidence': 0.6,
                   'gap_ids': ['g1'], 'assessment': {'supporting_evidence_ids': [], 'contradicting_evidence_ids': []}}
        },
        'evidence': {},
        'relations': [],
        'votes': [],
        'gaps': [{'id': 'g1', 'category': 'G1', 'candidate_id': 'c1', 'missing_observation': 'pod status',
                  'args': ['get', 'pods', 'svc-abc-xyz']}],
    }


async def decide(recruit_targeted, workspace=None):
    pool = ExpertPool(classification='test', roles=tuple([
        ExpertRole('app', 'application layer', kind='domain'),
        ExpertRole('infra', 'infrastructure', kind='domain'),
    ]))
    team = TeamConfig.from_roles(pool.roles[:1])
    inp = StopAdjustInput(workspace=workspace or workspace_with_open_gap(), team=team, round_num=1, max_rounds=3,
                          pool=pool, stop_rule='delta', adjust_team=True, recruit_targeted=recruit_targeted)
    return await assess_stop_adjust(inp)


def test_recruit_targeted_off_by_default_does_not_generate_targeted_experts():
    """Without --recruit-targeted, Stop/Adjust recruits only from the existing pool, no targeted roles."""
    decision = asyncio.run(decide(recruit_targeted=False))
    assert decision.action == 'adjust'
    added = [a for a in decision.adjust_actions if a.op == 'add']
    # No targeted expert is generated; only existing pool roles may be recruited (none match this gap).
    assert all(a.source != 'targeted' for a in added)


def test_recruit_targeted_on_generates_targeted_experts_for_g3_gaps():
    """With --recruit-targeted, Stop/Adjust generates a targeted expert for the G3 gap."""
    decision = asyncio.run(decide(recruit_targeted=True))
    assert decision.action == 'adjust'
    added = [a for a in decision.adjust_actions if a.op == 'add']
    # A targeted expert is generated for the G3 gap.
    targeted = [a for a in added if a.source == 'targeted']
    assert len(targeted) >= 1, f"Expected targeted expert, got {[a.source for a in added]}"


@pytest.mark.parametrize('enabled', [False, True])
def test_llm_recruitment_enforces_targeted_flag_for_g3(enabled):
    pool = load_expert_pool()
    team = TeamConfig.from_roles([pool.get_role('k8s_control_plane')])
    inp = StopAdjustInput(workspace=workspace_with_open_gap(), team=team, round_num=1, max_rounds=3,
                          pool=pool, recruit_targeted=enabled)
    llm_call = AsyncMock(return_value=json.dumps({'recruits': [{
        'gap_id': 'G3-1', 'source': 'targeted', 'description': 'Inspect application logs',
        'reason': 'Application logs are missing',
    }]}))

    decision = asyncio.run(assess_stop_adjust(inp, llm_call=llm_call))

    llm_call.assert_awaited_once()
    assert decision.action == 'adjust'
    if enabled:
        assert decision.recruitment['method'] == 'llm'
        assert len(decision.next_pool.roles) == len(pool.roles) + 1
        assert decision.recruitment['added'][0]['source'] == 'targeted'
    else:
        assert decision.recruitment['method'] == 'rules'
        assert decision.next_pool == pool
        assert decision.recruitment['added'] == [
            {'role_id': 'app_service', 'source': 'pool', 'gap_id': 'G3-1'},
        ]
