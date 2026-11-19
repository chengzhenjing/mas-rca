import asyncio
from types import SimpleNamespace

from paper_experiments.common import TrackedLLM


class FakeCompletions:
    def __init__(self):
        self.requests = []

    async def create(self, **request):
        self.requests.append(request)
        message = SimpleNamespace(
            content="{}",
            model_dump=lambda exclude_none: {"role": "assistant", "content": "{}"},
        )
        return SimpleNamespace(
            choices=[SimpleNamespace(message=message, finish_reason="stop")],
            usage=SimpleNamespace(model_dump=lambda: {
                "prompt_tokens": 1,
                "completion_tokens": 1,
                "completion_tokens_details": {"reasoning_tokens": 0},
            }),
        )


def test_reasoning_effort_is_explicit_and_optional():
    completions = FakeCompletions()
    client = SimpleNamespace(chat=SimpleNamespace(completions=completions))
    low = TrackedLLM("qwen", "qwen3.8-flash", client, reasoning_effort="low")
    default = TrackedLLM("qwen", "qwen3.8-flash", client)

    async def run():
        await low.complete("test", [{"role": "user", "content": "test"}])
        await default.complete("test", [{"role": "user", "content": "test"}])

    asyncio.run(run())
    assert completions.requests[0]["reasoning_effort"] == "low"
    assert "reasoning_effort" not in completions.requests[1]


def test_per_call_reasoning_effort_overrides_without_changing_global_default():
    completions = FakeCompletions()
    client = SimpleNamespace(chat=SimpleNamespace(completions=completions))
    llm = TrackedLLM("qwen", "qwen3.8-flash", client, reasoning_effort="high")

    async def run():
        await llm.complete(
            "workspace_assessment", [{"role": "user", "content": "score"}], reasoning_effort="low",
        )
        await llm.complete("root_cause_adjudication", [{"role": "user", "content": "decide"}])

    asyncio.run(run())
    assert completions.requests[0]["reasoning_effort"] == "low"
    assert completions.requests[1]["reasoning_effort"] == "high"
