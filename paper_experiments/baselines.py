"""Faithful, minimal ReAct and FLASH agents using the shared tracked client."""

from __future__ import annotations

import json

from clients.utils.templates import DOCS

from .common import TrackedLLM


def _trim(history: list[dict], max_chars: int = 100_000) -> list[dict]:
    """Keep the system message and the latest complete messages within a character budget."""
    if not history:
        return []
    system = history[:1] if history[0].get("role") == "system" else []
    rest = history[len(system):]
    kept: list[dict] = []
    total = sum(len(item.get("content") or "") for item in system)
    for message in reversed(rest):
        size = len(message.get("content") or "")
        if kept and total + size > max_chars:
            break
        kept.insert(0, message)
        total += size
    return system + kept


class TextAgent:
    method = "text"
    response_instruction = ""

    def __init__(self, llm: TrackedLLM):
        self.llm = llm
        self.history: list[dict] = []

    def init_context(self, problem_desc: str, instructions: str, apis: dict[str, str]) -> None:
        shell = {k: v for k, v in apis.items() if "exec_shell" in k}
        submit = {k: v for k, v in apis.items() if "submit" in k}
        telemetry = {k: v for k, v in apis.items() if k not in shell and k not in submit}
        stringify = lambda values: "\n\n".join(f"{key}\n{value}" for key, value in values.items())
        self.history = [
            {"role": "system", "content": DOCS.format(
                prob_desc=problem_desc,
                telemetry_apis=stringify(telemetry),
                shell_api=stringify(shell),
                submit_api=stringify(submit),
            )},
            {"role": "user", "content": instructions},
        ]

    async def get_action(self, observation: str) -> str:
        raise NotImplementedError


class ReActAgent(TextAgent):
    method = "react"
    response_instruction = "DO NOT REPEAT ACTIONS! Respond with:\nThought: <your thought>\nAction: <your action>"

    async def get_action(self, observation: str) -> str:
        self.history.append({"role": "user", "content": observation + "\n\n" + self.response_instruction})
        content = await self.llm.text("react", _trim(self.history), max_tokens=4096)
        self.history.append({"role": "assistant", "content": content})
        return content


class FlashAgent(TextAgent):
    method = "flash"

    async def _hindsight(self, observation: str) -> str:
        recent = "\n".join(
            f"{item['role']}: {(item.get('content') or '')[:300]}" for item in self.history[-5:]
        )
        prompt = (
            "You are a helpful assistant determining the next best action.\n\n"
            f"Recent history:\n{recent}\n\nLatest environment output:\n{observation[:1000]}\n\n"
            "1. Should the next action be a submit operation?\n"
            "2. If not, suggest additional diagnostic steps.\n\n"
            "Thought: Identify whether submitting is the right next step.\n"
            "Solution: Provide reasoning and next steps."
        )
        return await self.llm.text("flash_hindsight", [{"role": "user", "content": prompt}], max_tokens=512)

    async def get_action(self, observation: str) -> str:
        hindsight = await self._hindsight(observation)
        combined = observation + (f"\n\nHindsight from Flash agent:\n{hindsight[:1000]}" if hindsight else "")
        payload = _trim(self.history + [{"role": "user", "content": combined}])
        content = await self.llm.text("flash", payload, max_tokens=4096)
        self.history = payload + [{"role": "assistant", "content": content}]
        return content


def external_submission(method: str, raw: dict) -> dict:
    """Recover the original submission when reading an adapter's result.json."""
    if not isinstance(raw, dict):
        raise ValueError("expected a JSON object")
    expected = {"stratus": "b2_stratus", "aoi": "b3_aoi_runtime"}[method]
    if raw.get("baseline") == expected and isinstance(raw.get("raw"), dict):
        raw = raw["raw"]
    if raw.get("error") or raw.get("timed_out") is True:
        raise ValueError(str(raw.get("error") or "timed out"))
    return raw


def external_prediction(method: str, raw: dict) -> dict:
    """Read the documented STRATUS/AOI result shapes without inventing missing values."""
    if method == "stratus":
        return {
            "component": raw.get("predicted_component"),
            "system_level": raw.get("predicted_system_level"),
            "fault_type": raw.get("predicted_fault_type"),
        }
    if method == "aoi":
        cause = raw.get("root_cause")
        return cause if isinstance(cause, dict) else {}
    raise ValueError(f"Not an external baseline: {method}")


def external_metrics(raw: dict) -> dict:
    tokens = raw.get("total_tokens") or raw.get("token_usage") or {}
    return {
        "TTA": raw.get("tta_seconds", raw.get("duration")),
        "rounds": raw.get("rounds"),
        "llm_calls": raw.get("agent_calls"),
        "in_tokens": tokens.get("input", tokens.get("prompt_tokens")),
        "out_tokens": tokens.get("output", tokens.get("completion_tokens")),
    }
