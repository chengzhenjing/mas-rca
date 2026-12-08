"""Shared configuration, model client, and small IO helpers."""

from __future__ import annotations

import asyncio
import json
import math
import os
import re
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import yaml
from dotenv import dotenv_values
from openai import AsyncOpenAI

ROOT = Path(__file__).resolve().parents[1]
GROUND_TRUTH = json.loads(
    (Path(__file__).parent / "analysis_ground_truth.json").read_text(encoding="utf-8")
)
SYSTEM_LEVELS = ("Hardware", "Operating System", "Virtualization", "Application")
FAULT_TYPES = (
    "Misconfiguration", "Code Defect", "Authentication Issue",
    "Network/Storage Issue", "Operation Error", "Dependency Problem",
)


@dataclass(frozen=True)
class Role:
    id: str
    description: str
    tools: tuple[str, ...] | None = None


def paired_initial_team(roles: list[Role], seed: int | str, team_size: int) -> list[Role]:
    """Return the shared random opening team used by paired MAS conditions."""
    import random

    if not 1 <= team_size <= len(roles):
        raise ValueError("paired initial team size must be between 1 and the expert-pool size")
    return random.Random(seed).sample(list(roles), team_size)


@dataclass(frozen=True)
class ExperimentConfig:
    max_rounds: int = 4
    max_steps: int = 6
    dynamic_team: bool = True
    max_team_size: int = 3
    use_memory: bool = True
    calibration: bool = True
    share_evidence: bool = True
    adjudication: bool = True
    stop_rule: str = "delta"
    force_rounds: bool = False
    tau: float = 0.8
    epsilon: float = 0.075
    tool_output_chars: int = 12000
    tool_optimization: bool = True
    # v2 mechanisms: channel-isolated experts, hypothesis-free broadcast scan,
    # and observable stop signals.
    channel_experts: bool = False
    broadcast_scan: bool = False
    observable_stop: bool = False
    # Scan-level signature rules (deterministic directed forensics). Off by default:
    # enable with --scan-rules to measure their contribution separately.
    scan_signature_rules: bool = False
    # Preserve complete per-expert root sets for dual-fault final adjudication.
    # Single-fault diagnosis never enters this path.
    combination_adjudication: bool = False
    # static_initial keeps LLM/provided opening selection but disables later changes.
    freeze_team: bool = False
    initial_team: tuple[str, ...] | None = None
    lean_full: bool = False
    dual_path_coverage: bool = False
    dual_evidence_sweep: bool = False

    def to_dict(self) -> dict:
        return asdict(self)


ABLATIONS = {
    "full": {},
    "no_memory": {"use_memory": False},
    "no_calibration": {"calibration": False},
    "static_team": {"dynamic_team": False},
    "static_initial": {"freeze_team": True},
    "no_adjust": {"max_rounds": 1},
    "no_share_evidence": {"share_evidence": False},
    "no_adjudication": {"adjudication": False},
    "threshold_stop": {"stop_rule": "threshold"},
}


def config_for(
    ablation: str = "full", *, max_rounds: int = 4, max_steps: int = 6,
    max_team_size: int = 3, tool_optimization: bool = True, force_rounds: bool = False,
    epsilon: float = 0.075, v2: bool = False, scan_rules: bool = False,
    combination_adjudication: bool = False, initial_team: tuple[str, ...] | None = None,
    lean_full: bool = False, dual_path_coverage: bool = False, dual_evidence_sweep: bool = False,
) -> ExperimentConfig:
    if ablation not in ABLATIONS:
        raise ValueError(f"Unknown ablation: {ablation}")
    config = replace(
        ExperimentConfig(
            max_rounds=max_rounds, max_steps=max_steps, max_team_size=max_team_size,
            tool_optimization=tool_optimization, force_rounds=force_rounds, epsilon=epsilon,
            channel_experts=v2, broadcast_scan=v2 or scan_rules,
            observable_stop=v2, scan_signature_rules=scan_rules,
            combination_adjudication=combination_adjudication, initial_team=initial_team, lean_full=lean_full,
            dual_path_coverage=dual_path_coverage, dual_evidence_sweep=dual_evidence_sweep,
        ),
        **ABLATIONS[ablation],
    )
    if config.max_rounds < 1 or config.max_steps < 2:
        raise ValueError("max_rounds must be >= 1 and max_steps must be >= 2")
    if config.max_team_size < 1:
        raise ValueError("max_team_size must be >= 1")
    if not 0 <= config.epsilon <= 1:
        raise ValueError("epsilon must be between 0 and 1")
    if config.stop_rule not in {"delta", "threshold"}:
        raise ValueError("Unknown stop rule")
    if config.tool_output_chars < 256:
        raise ValueError("tool_output_chars must be at least 256")
    return config


# Additive ablations start from the independent Vanilla MAS pipeline.  The
# legacy ``full`` condition remains a three-round Vanilla alias for old scripts;
# the new RCA60 matrix uses the explicit conditions below.
VANILLA_ADDITIONS = {
    "vanilla": {},
    "vanilla_dynamic_team": {"dynamic_team": True, "max_rounds": 4},
    "vanilla_marginal_stop": {"stop_rule": "delta", "max_rounds": 4},
    "vanilla_memory": {"use_memory": True},
    "vanilla_calibration": {"calibration": True},
}


def vanilla_config_for(
    ablation: str = "vanilla", *, max_rounds: int | None = None, max_steps: int = 6,
    max_team_size: int = 3, tool_optimization: bool = True, epsilon: float = 0.075,
) -> ExperimentConfig:
    """Build Vanilla or Vanilla+one without inheriting any Ours mechanism."""
    legacy = ablation == "full"
    condition = "vanilla" if legacy else ablation
    if condition not in VANILLA_ADDITIONS:
        raise ValueError(f"Unknown vanilla_mas additive condition: {ablation}")
    overrides = dict(VANILLA_ADDITIONS[condition])
    if max_rounds is not None:
        overrides["max_rounds"] = max_rounds
    config = replace(
        ExperimentConfig(
            max_rounds=3 if legacy else 1, max_steps=max_steps, max_team_size=max_team_size,
            dynamic_team=False, use_memory=False, calibration=False,
            share_evidence=False, adjudication=False, stop_rule="fixed",
            tool_optimization=tool_optimization, force_rounds=False, epsilon=epsilon,
        ),
        **overrides,
    )
    if config.max_rounds < 1 or config.max_steps < 2:
        raise ValueError("max_rounds must be >= 1 and max_steps must be >= 2")
    if config.max_team_size < 1:
        raise ValueError("max_team_size must be >= 1")
    if not 0 <= config.epsilon <= 1:
        raise ValueError("epsilon must be between 0 and 1")
    if config.tool_output_chars < 256:
        raise ValueError("tool_output_chars must be at least 256")
    enabled = [
        config.dynamic_team, config.stop_rule == "delta",
        config.use_memory, config.calibration,
    ]
    if sum(enabled) > 1:
        raise ValueError("Vanilla additive conditions must enable exactly one mechanism")
    return config


def load_roles(classification: str = "system_layer") -> list[Role]:
    filenames = {
        "system_layer": "default.yaml",
        "fault_type": "fault_type.yaml",
        "observability": "observability.yaml",
        "channels": "channels.yaml",
        "trioxpert": "trioxpert.yaml",
        "mabc": "mabc.yaml",
    }
    if classification not in filenames:
        raise ValueError(f"Unknown classification: {classification}")
    path = Path(__file__).parent / "catalogs" / filenames[classification]
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    return [
        Role(
            item["id"], item["description"],
            tuple(item["tools"]) if "tools" in item else None,
        )
        for item in data["roles"] if item.get("kind", "domain") == "domain"
    ]


def ground_truth_for(problem_id: str) -> dict:
    row = GROUND_TRUTH[problem_id]
    service = row.get("faulty_service")
    component = (
        {
            "namespace": row["namespace"],
            "kind": row.get("faulty_kind", "Deployment"),
            "name": service,
        }
        if service else None
    )
    return {
        "component": component,
        "system_level": row["system_level"],
        "fault_type": row["fault_type"],
    }


def parse_json(content: str) -> dict:
    try:
        value = json.loads(content)
    except json.JSONDecodeError:
        blocks = re.findall(r"```(?:json)?\s*\n?(.*?)```", content or "", re.DOTALL)
        if len(blocks) != 1:
            raise
        value = json.loads(blocks[0])
    if not isinstance(value, dict):
        raise ValueError("Expected a JSON object")
    return value


def probability(value) -> float:
    if type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError("Confidence must be a finite number from 0 to 1")
    return float(value)


def joint_rca_summary(rows, level_key="system_level_correct", fault_key="fault_type_correct"):
    """Score all scheduled runs, including failed or missing submissions."""
    valid = [row for row in rows if not row.get("error")]
    hits = sum(row.get(level_key) is True and row.get(fault_key) is True for row in valid)
    total = len(rows)
    return {
        "joint_hits": hits,
        "joint_accuracy": hits / total if total else 0,
        "system_level_accuracy": sum(row.get(level_key) is True for row in valid) / total if total else 0,
        "fault_type_accuracy": sum(row.get(fault_key) is True for row in valid) / total if total else 0,
    }


def dump(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str), encoding="utf-8")


class TrackedLLM:
    """One AsyncOpenAI wrapper shared by every method; all calls are recorded."""

    def __init__(
        self,
        provider: str,
        model: str,
        client: AsyncOpenAI,
        *,
        owns_client: bool = True,
        reasoning_effort: str | None = None,
        temperature: float | None = None,
    ):
        self.provider = provider
        self.model = model
        self.client = client
        self.owns_client = owns_client
        self.reasoning_effort = reasoning_effort
        environment_temperature = os.environ.get("RCA60_LLM_TEMPERATURE")
        self.temperature = (
            float(environment_temperature)
            if temperature is None and environment_temperature is not None
            else temperature
        )
        self.calls: list[dict] = []

    @classmethod
    def from_env(
        cls, provider: str, reasoning_effort: str | None = None, model: str | None = None,
    ) -> "TrackedLLM":
        settings = dict(dotenv_values(ROOT / ".env"))
        prefix = provider.upper()
        for key in ("API_KEY", "BASE_URL", "MODEL"):
            name = f"{prefix}_{key}"
            if os.environ.get(name):
                settings[name] = os.environ[name]
        missing = [f"{prefix}_{key}" for key in ("API_KEY", "BASE_URL", "MODEL") if not settings.get(f"{prefix}_{key}")]
        if missing:
            raise ValueError(f"Missing .env settings: {', '.join(missing)}")
        client = AsyncOpenAI(
            api_key=settings[f"{prefix}_API_KEY"],
            base_url=settings[f"{prefix}_BASE_URL"],
            max_retries=1,
        )
        return cls(
            provider,
            model or settings[f"{prefix}_MODEL"],
            client,
            reasoning_effort=reasoning_effort,
        )

    async def complete(
        self,
        stage: str,
        messages: list[dict],
        *,
        tools: list[dict] | None = None,
        json_mode: bool = False,
        max_tokens: int = 4096,
        temperature: float = 0.2,
        reasoning_effort: str | None = None,
    ):
        if self.temperature is not None:
            temperature = self.temperature
        if json_mode and not any("json" in str(item.get("content", "")) for item in messages):
            # Some compatible providers reject json_object unless this literal token
            # appears in the prompt; apply one provider-neutral rule to every method.
            messages = [*messages, {"role": "system", "content": "请只返回一个有效的 json 对象。"}]
        request = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "timeout": 180,
        }
        effective_reasoning_effort = reasoning_effort or self.reasoning_effort
        if effective_reasoning_effort:
            request["reasoning_effort"] = effective_reasoning_effort
        if tools:
            request.update(tools=tools, tool_choice="auto")
        # The Token Plan Qwen 3.6 Flash endpoint treats JSON mode as a text
        # response even when tools are available. Keep JSON mode for its final
        # submissions and let the provider emit native tool calls during probes.
        if json_mode and (not tools or self.model != "qwen3.6-flash"):
            request["response_format"] = {"type": "json_object"}
        started = time.monotonic()
        try:
            response = await self.client.chat.completions.create(**request)
        except Exception as exc:
            self.calls.append({
                "stage": stage, "seconds": time.monotonic() - started,
                "temperature": temperature,
                "error": f"{type(exc).__name__}: {exc}", "messages": messages,
            })
            raise
        message = response.choices[0].message
        usage = response.usage.model_dump() if response.usage else {}
        self.calls.append({
            "stage": stage,
            "seconds": time.monotonic() - started,
            "temperature": temperature,
            "messages": messages,
            "response": message.model_dump(exclude_none=True),
            "finish_reason": response.choices[0].finish_reason,
            "usage": usage,
            "error": None,
        })
        return message

    async def text(self, stage: str, messages: list[dict], **kwargs) -> str:
        message = await self.complete(stage, messages, **kwargs)
        return message.content or ""

    async def json(self, stage: str, messages: list[dict], **kwargs) -> dict:
        return parse_json(await self.text(stage, messages, json_mode=True, **kwargs))

    def totals(self) -> dict:
        usages = [call.get("usage") or {} for call in self.calls]
        return {
            "llm_calls": len(self.calls),
            "failed_llm_calls": sum(call.get("error") is not None for call in self.calls),
            "in_tokens": sum(usage.get("prompt_tokens") or 0 for usage in usages),
            "out_tokens": sum(usage.get("completion_tokens") or 0 for usage in usages),
            "reasoning_tokens": sum(
                (usage.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0
                for usage in usages
            ),
            "llm_seconds": round(sum(call["seconds"] for call in self.calls), 3),
        }

    async def close(self) -> None:
        if self.owns_client:
            await self.client.close()
