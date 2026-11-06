"""Switch 6: --share-evidence shares the previous round's workspace with experts to avoid redundant queries."""
from datetime import datetime, timezone
from unittest.mock import AsyncMock

import pytest

from aiopslab.multi_agent.diagnosis import ExpertAgent
from aiopslab.multi_agent.experts import ExpertRole


@pytest.mark.asyncio
async def test_expert_agent_without_previous_workspace_has_no_evidence_context():
    """Without share_evidence, ExpertAgent sees no previous evidence."""
    role = ExpertRole('app', 'application layer expert', kind='domain')
    client = AsyncMock()
    client.chat.completions.create = AsyncMock(return_value=AsyncMock(
        choices=[AsyncMock(message=AsyncMock(content='{"candidates":[]}', tool_calls=None), finish_reason='stop')]))
    agent = ExpertAgent(role, client, 'model', 'ns', datetime(2026, 1, 1, tzinfo=timezone.utc),
                        previous_workspace=None)
    # The system prompt should not mention previous evidence.
    try:
        await agent.diagnose('task', max_steps=2)
    except ValueError:
        pass  # empty candidates is rejected, but we just want to check the system prompt
    call_args = client.chat.completions.create.call_args
    messages = call_args.kwargs['messages']
    system = messages[0]['content']
    assert '上一轮已收集的证据' not in system


@pytest.mark.asyncio
async def test_expert_agent_with_previous_workspace_sees_evidence_context():
    """With share_evidence, ExpertAgent sees previous round's evidence in system prompt."""
    role = ExpertRole('app', 'application layer expert', kind='domain')
    client = AsyncMock()
    client.chat.completions.create = AsyncMock(return_value=AsyncMock(
        choices=[AsyncMock(message=AsyncMock(content='{"candidates":[]}', tool_calls=None), finish_reason='stop')]))
    previous_ws = {
        'evidence': {
            'e1': {'id': 'e1', 'source_ref': {'kind': 'pod_status'},
                   'value': {'message': 'CrashLoopBackOff in pod svc-abc-xyz'}},
            'e2': {'id': 'e2', 'source_ref': {'kind': 'event'},
                   'value': 'Failed to pull image: connection timeout'},
        }
    }
    agent = ExpertAgent(role, client, 'model', 'ns', datetime(2026, 1, 1, tzinfo=timezone.utc),
                        previous_workspace=previous_ws)
    try:
        await agent.diagnose('task', max_steps=2)
    except ValueError:
        pass
    call_args = client.chat.completions.create.call_args
    messages = call_args.kwargs['messages']
    system = messages[0]['content']
    assert '上一轮已收集的证据（避免重复查询）' in system
    assert 'CrashLoopBackOff' in system or 'pod_status' in system
