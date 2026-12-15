"""Collect scoped evidence for the final dual-fault decision."""

from __future__ import annotations

import asyncio
import json

from .common import FAULT_TYPES, SYSTEM_LEVELS


def _trace_excerpt(output: str) -> list[dict]:
    trace = json.loads(output)
    fields = ("_log_service", "service", "event", "peer", "status", "peer_statuses", "error", "detail")
    return [
        {"trace_id": row["trace_id"], "events": [
            {key: event[key] for key in fields if key in event}
            for event in row["events"] if event.get("event") != "request_start"
        ]}
        for row in trace["traces"][:2]
    ]


async def verify_failed_operations(task, namespace, backend, workspace, llm):
    """Recheck current configuration and paths using the registered observations."""
    from .core import FAULT_TYPE_GUIDELINES, SYSTEM_LEVEL_GUIDELINES, ranked, trim_tool_output

    scope = backend.backend
    services = getattr(scope, "services", ())
    if not services:
        raise ValueError("No declared service scope for dual-fault verification")
    visible_logs = getattr(scope, "visible_logs", ())
    reporter = getattr(scope, "reporting_service", next(iter(visible_logs), None))
    queries = [("inspect_call_chain", {"service": reporter})] if reporter in visible_logs else []
    queries.extend(
        (tool, {"service": name, "view": view})
        for name in services
        for tool, view in (
            ("inspect_config", "deployment"),
            ("inspect_config", "service"),
            ("inspect_runtime", "endpoints"),
        )
    )
    limit = asyncio.Semaphore(6)

    async def observe(index, tool, parameters):
        async with limit:
            try:
                record = await backend.execute_record(tool, parameters)
                output = record["output"]
                if tool == "inspect_call_chain":
                    value = json.dumps(_trace_excerpt(output), ensure_ascii=False)
                else:
                    value = json.dumps(json.loads(output), ensure_ascii=False)
            except (OSError, RuntimeError, ValueError, KeyError, TypeError):
                return None
        return {
            "id": record["record_id"] or f"direct:q{index}",
            "source": {"tool": tool, "parameters": parameters},
            "output": trim_tool_output(value, 3000 if tool == "inspect_call_chain" else 1800)[0],
            "ok": True,
        }

    observations = [record for record in await asyncio.gather(
        *(observe(index, tool, parameters) for index, (tool, parameters) in enumerate(queries, 1))
    ) if record is not None]
    by_id = {record["id"]: record for record in observations}
    allowed_components = {
        (record["source"]["parameters"]["service"], record["source"]["parameters"]["view"].capitalize())
        for record in observations if record["source"]["tool"] == "inspect_config"
    }
    if not allowed_components:
        raise ValueError("No scoped configuration observations")

    candidates = [
        {key: candidate[key] for key in ("component", "system_level", "fault_type", "confidence")}
        for candidate in ranked(workspace)[:12]
    ]
    data = await llm.json("dual_failed_operation_verification", [
        {"role": "system", "content": (
            "你负责复核前端事故中独立失败的业务操作。沿实际报错子操作的声明依赖追查。"
            "比较同一事故中健康服务与异常服务的配置和端点，区分上游传播、端点缺失、"
            "选择器与标签不匹配、Service 目标端口与应用监听配置不匹配，以及应用自身的错误。"
            "例如两个端口数值不一致时，结合其余同类配置判断是哪一侧变更，不能只根据请求超时判定。"
            "业务状态码只是线索，须定位生效的局部机制。同一组件的下游传播无需再列为根因。"
            "既有候选仅是先前取证的线索。允许根据本轮观测修正标签或提出有配置证据的新组件。"
            "只报告证据支持的独立根因，可能一个或两个。每项必须引用这个组件自己的"
            "Deployment 或 Service 配置记录，另可引用其他直接相关记录。\n"
            f"{FAULT_TYPE_GUIDELINES}\n{SYSTEM_LEVEL_GUIDELINES}\n"
            '只返回JSON：{"root_causes":[{"kind":"Deployment或Service","name":"实际名称",'
            '"system_level":"类别","fault_type":"类别","evidence_ids":["记录ID"],"reason":"解释根因机制"}]}。'
        )},
        {"role": "user", "content": json.dumps({
            "incident": task, "prior_candidates": candidates, "current_observations": observations,
        }, ensure_ascii=False)},
    ], max_tokens=3072, temperature=0.0, request_timeout=420)

    if not isinstance(data, dict) or set(data) != {"root_causes"}:
        raise ValueError("Expected a root_causes object")
    selected = data["root_causes"]
    if not isinstance(selected, list) or not 1 <= len(selected) <= 2:
        raise ValueError("Expected one or two evidence-supported roots")
    roots, names = [], set()
    for item in selected:
        if not isinstance(item, dict) or set(item) != {
            "kind", "name", "system_level", "fault_type", "evidence_ids", "reason",
        }:
            raise ValueError("Invalid evidence verification fields")
        name, kind, level, fault = (item[key] for key in ("name", "kind", "system_level", "fault_type"))
        ids, reason = item["evidence_ids"], item["reason"]
        if not all(isinstance(x, str) for x in (name, kind, level, fault, reason)):
            raise ValueError("Expected string root fields")
        if ((name, kind) not in allowed_components or name in names
                or level not in SYSTEM_LEVELS or fault not in FAULT_TYPES or not reason.strip()):
            raise ValueError("Invalid scoped root component or category")
        if (not isinstance(ids, list) or not ids
                or not all(isinstance(key, str) and key in by_id for key in ids)):
            raise ValueError("Expected valid evidence references")
        evidence = [by_id[key] for key in dict.fromkeys(ids)]
        if not any(
            row["source"]["tool"] == "inspect_config"
            and row["source"]["parameters"] == {"service": name, "view": kind.lower()}
            for row in evidence
        ):
            raise ValueError("Missing configuration evidence for the named component")
        names.add(name)
        roots.append({
            "id": f"verified:{kind}:{name}",
            "component": {"namespace": namespace, "kind": kind, "name": name},
            "system_level": level, "fault_type": fault,
            "evidence": [{"id": row["id"], "source": row["source"], "relation": "SUPPORTS",
                          "observation": row["output"]} for row in evidence],
            "adjudication_reason": reason,
        })
    return roots, {
        "method": "direct_failed_operation_verification",
        "root_count_known_to_agent": False,
        "direct_observations": observations,
    }
