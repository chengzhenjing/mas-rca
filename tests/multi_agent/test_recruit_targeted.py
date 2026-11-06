"""Switch 5: --recruit-targeted controls whether targeted experts are generated for gaps."""
import asyncio
from unittest.mock import AsyncMock, MagicMock

import pytest

from aiopslab.multi_agent.experts import ExpertPool, ExpertRole, TeamConfig
from aiopslab.multi_agent.stop_adjust import StopAdjustInput, assess_stop_adjust


def workspace_with_g1_gap():
    """Workspace with a G1 gap (named entity unknown; a real targeted role would query it)."""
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
    inp = StopAdjustInput(workspace=workspace or workspace_with_g1_gap(), team=team, round_num=1, max_rounds=3,
                          pool=pool, stop_rule='delta', adjust_team=True, recruit_targeted=recruit_targeted)
    return await assess_stop_adjust(inp)


def test_recruit_targeted_off_by_default_does_not_generate_targeted_experts():
    """Without --recruit-targeted, Stop/Adjust recruits only from the existing pool, no targeted roles."""
    decision = asyncio.run(decide(recruit_targeted=False))
    assert decision.action == 'adjust'
    added = [a for a in decision.adjust_actions if a.op == 'add']
    # No targeted expert is generated; only existing pool roles may be recruited (none match this gap).
    assert all(a.source != 'targeted' for a in added)


def test_recruit_targeted_on_generates_targeted_experts_for_g1_gaps():
    """With --recruit-targeted, Stop/Adjust generates a targeted expert for the G1 gap."""
    decision = asyncio.run(decide(recruit_targeted=True))
    assert decision.action == 'adjust'
    added = [a for a in decision.adjust_actions if a.op == 'add']
    # A targeted expert is generated for the G1 gap.
    targeted = [a for a in added if a.source == 'targeted']
    assert len(targeted) >= 1, f"Expected targeted expert, got {[a.source for a in added]}"
