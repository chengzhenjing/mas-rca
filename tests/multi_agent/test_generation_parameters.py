"""All diagnosis stages leave reasoning controls at the provider defaults."""
import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from openai.types.chat import ChatCompletion


def response():
    return ChatCompletion.model_validate({
        'id': 'test', 'created': 0, 'object': 'chat.completion', 'model': 'qwen3.8-flash',
        'choices': [{'index': 0, 'finish_reason': 'stop',
                     'message': {'role': 'assistant', 'content': '{}'}}],
        'usage': {'prompt_tokens': 10, 'completion_tokens': 5, 'total_tokens': 15}})


@pytest.mark.parametrize('stage', ['team_selection', 'workspace_assessment_attempt1',
                                  'round2_memory_calibration', 'gap_gain_round1', 'stop_adjust_round1'])
def test_runner_does_not_send_reasoning_overrides(tmp_path, stage):
    from run_diagnosis import make_llm_call
    create = AsyncMock(return_value=response())
    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    call = make_llm_call(client, 'qwen3.8-flash', tmp_path)
    assert asyncio.run(call([{'role': 'user', 'content': 'Return JSON'}], stage)) == '{}'
    request = create.call_args.kwargs
    assert request['max_tokens'] == 8192
    assert not {'extra_body', 'max_completion_tokens', 'reasoning_effort', 'thinking_budget',
                'enable_thinking'} & request.keys()
    saved = json.loads((tmp_path / f'{stage}_call.json').read_text())
    assert saved['generation_options'] == {'max_tokens': 8192}
