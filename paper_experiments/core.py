"""The proposed method: experts -> workspace -> memory calibration -> Stop/Adjust.

Only this module contains the research method.  The runner and baselines do not
reimplement any of these stages.
"""

from __future__ import annotations

import asyncio
import copy
import hashlib
import json
import math
import re
from datetime import datetime, timezone
from pathlib import Path

from .common import (
    FAULT_TYPES, SYSTEM_LEVELS, ExperimentConfig, Role, TrackedLLM, dump, parse_json,
    probability,
)


ANSI_ESCAPE = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")
FAULT_TYPE_GUIDELINES = """故障类型按根因机制而非表面症状判定：
- Misconfiguration：配置值、参数、地址、端口、权限配置或部署配置错误，包括镜像内的默认配置；不要求存在外部配置入口。
- Code Defect：配置正确时仍存在的程序逻辑或实现错误。崩溃堆栈只定位出错位置，不能单独证明硬编码或代码缺陷。
- Authentication Issue：凭证、认证或授权失败；Network/Storage Issue：网络或存储机制故障。
- Operation Error：有明确证据表明错误操作或发布行为直接导致事故；Dependency Problem：正常依赖服务自身发生故障。
未观察到某种证据不等于反证。类型仍不明确时保留竞争候选和决定性缺口，不得因缺少配置入口而推定Code Defect。
易混类型的判定边界：
- Authentication Issue 与 Network/Storage Issue：根因是权限、角色或凭证本身被撤销、缺失或配置错误时归Authentication Issue；根因是数据库或存储中的数据状态异常（如记录被删除、数据损坏、存储机制不可用）时归Network/Storage Issue，即使表面症状是认证或登录报错。判据是根因作用于权限配置还是数据状态，而不是报错文本中是否出现认证字样。
- Dependency Problem 还包括配置引用的目标依赖（节点、服务、存储等）不存在或不可用：此时配置字段本身可以取合法值，问题在于目标缺失，不应仅因存在配置字段而判为Misconfiguration。
- 只要已经观测到配置引用的节点、服务或存储目标不存在或不可用，就直接归为Dependency Problem；无需证明该目标曾经存在、本应预配，或配置字段由人工修改。
- Operation Error 与 Misconfiguration：合法运维操作被误执行（如缩容至零副本、未保留存储的重部署）归Operation Error；配置字段的值本身写错归Misconfiguration。"""

SYSTEM_LEVEL_GUIDELINES = """系统层级按根因机制所在的架构层判定，而非症状表现层：
- Hardware：物理硬件或主机硬件资源故障。
- Operating System：操作系统内核、系统调用或OS级资源限制导致的故障。
- Virtualization：Kubernetes等编排层的资源对象被直接修改或异常，包括Deployment副本数、Service端口与选择器、调度与节点绑定、PV/PVC等声明式资源的状态；即使症状表现为应用报错或不可用，只有实际生效机制是对编排资源对象的直接操纵才归此层。
- Application：应用自身的代码、配置、数据与权限状态，包括应用配置错误、程序缺陷、应用内认证授权状态和业务数据异常。
应用层症状（报错、超时、不可用）不能作为层级判据；先定位根因机制落在哪一层，再确定system_level。
Chaos Mesh 故障注入的层级判定：
- NetworkChaos、PodChaos、StressChaos、TimeChaos、DNSChaos 以及 Workflow 只是描述“向哪里注入什么故障”的控制面对象，不是根因结论。对象存在、创建成功或 AllInjected=True 只能说明注入意图已下发，不能单独决定 system_level。
- 必须区分“注入控制面”与“故障实际生效面”，根据 PodNetworkChaos、容器状态、日志、trace 和指标确认实际机制；不得仅因为故障由 Kubernetes CR 注入就判为 Virtualization。
- NetworkChaos 若实际通过 tc/netem 等机制造成延迟、丢包、分区、损坏或重复，根因机制在 Pod 网络命名空间/OS 网络层，归 Operating System；NetworkChaos 对象名本身不是 Virtualization 证据。
- StressChaos 实际造成 CPU/内存压力、TimeChaos 实际造成时钟偏移、DNSChaos 实际造成域名解析异常时，均按对应的 OS 级资源、时间或网络机制判定，而不是按注入器名称判定。
- PodChaos 的 pod-failure、pod-kill、container-kill 若实际直接操纵 Pod/容器生命周期或定义，则实际生效机制仍在编排层，归 Virtualization。
- 本实验把 Chaos Mesh 当作故障注入器，应按它模拟的实际故障机制分类；只有研究对象本身是 Chaos 控制器、CR 配置或下发链路错误时，才将该控制面异常作为根因。
- system_level 与 fault_type 分别判断；不得从 Chaos 类型名称直接推出 Operation Error 或其他故障类型。候选标签与评估理由必须指向同一实际机制。"""

EVIDENCE_SCORING_GUIDELINES = """所有候选采用同等证据标准评估：直接机制证据强于变更或基线对照加传播链，后者强于症状相关，机制猜测最弱。不得对某个候选放宽机制证明要求，却对另一个候选要求更严格的基线或变更证据。
调整已有候选的分数必须在reason中写明依据：可以是新增SUPPORTS/REFUTES证据、原证据被证明无效或误归属，也可以是经多轮针对性取证仍无法获得该候选所宣称机制的直接证据——持续的定向取证失败会累积为不确定性，应当反映在分数上。单次未观察到证据不构成反证；无新信息时不得无理由波动分数。"""

KUBERNETES_QUERY_GUIDELINES = """只读取证规范：
- 优先使用kubectl get/describe/logs、Service、Endpoints、Events和资源配置；先用宽格式或JSONPath确认实际Pod、容器与资源名。
- kubectl exec前必须从该Pod的.spec.containers[*].name取得容器名；CrashLoop或无法exec时改用kubectl logs --previous和describe，不反复执行失败的exec。
- 不默认业务容器或节点存在docker、nc、ss、helm、crictl、python等命令。出现command not found/container not found后立即更换证据来源，不变种重试同一不可用命令。
- 端口与连通性优先由Service/Endpoints、事件和服务端日志交叉验证；必须主动探测时先确认所用镜像及命令可用。
- 只有确认输出非空且确为JSON时才用JSON解析器；不得解析crictl images等表格输出。

AIOpsLab原生观测接口：
- get_logs(namespace, service)读取指定服务日志；namespace使用本次事故命名空间，service使用实际服务名。
- get_metrics(namespace, duration)从Prometheus导出最近duration分钟的指标，输出中的“Metrics data exported to directory: <目录>”给出保存目录；get_traces(namespace, duration)从Jaeger导出trace，输出中的“Traces data exported to: <CSV路径>”给出文件路径。
- 指标导出后，从上述标记后提取目录，先用只读exec_shell列出实际CSV，再把具体文件路径传给read_metrics(file_path)；trace导出后，从上述标记后提取CSV路径并传给read_traces(file_path)。不得猜测文件名，也不得把整条导出消息当作文件路径。
- duration以分钟为单位，默认5；不要用秒数当作分钟。取证时间窗应与本次事故相关，避免无目的扩大。
- 只有read_metrics/read_traces/get_logs返回的内容才是可直接引用的遥测证据；仅得到导出路径不能证明存在异常。
- 指标或trace后端不可用、返回空数据或文件不存在时，记录该失败并改用其他证据，不反复执行相同失败调用，也不编造遥测内容。
- exec_shell仅用于只读检查；不得调用submit，不得修改、重启或修复系统。"""


def _text(value: str) -> str:
    return re.sub(r"\s+", " ", ANSI_ESCAPE.sub("", value)).strip()


def _tool_output_ok(output: str) -> bool:
    return not output.lstrip().lower().startswith(("[error]", "error:", "failed to"))


def trim_tool_output(output: str, limit: int) -> tuple[str, int]:
    """Keep the beginning and recent tail while bounding prompt growth."""
    original = len(output)
    if original <= limit:
        return output, original
    if limit < 256:
        raise ValueError("tool_output_chars must be at least 256")
    marker = f"\n...[OUTPUT TRIMMED; original_chars={original}]...\n"
    retained = limit - len(marker)
    head = retained * 2 // 3
    tail = retained - head
    return output[:head] + marker + output[-tail:], original


def _flatten_json(value, prefix: str = "", depth: int = 0) -> list[dict]:
    """Flatten nested JSON, including JSON encoded in ConfigMap string values."""
    if isinstance(value, str) and depth < 8 and value.strip().startswith(("{", "[")):
        try:
            return _flatten_json(json.loads(value), prefix, depth + 1)
        except json.JSONDecodeError:
            pass
    if isinstance(value, dict):
        result = []
        for key in sorted(value, key=str):
            path = f"{prefix}.{key}" if prefix else str(key)
            result.extend(_flatten_json(value[key], path, depth + 1))
        return result or [{"path": prefix or "$", "value": {}}]
    if isinstance(value, list):
        result = []
        for index, item in enumerate(value):
            result.extend(_flatten_json(item, f"{prefix}[{index}]", depth + 1))
        return result or [{"path": prefix or "$", "value": []}]
    return [{"path": prefix or "$", "value": value}]


def _pandas_rows(output: str, columns: list[str]) -> list[dict]:
    """Parse known-schema pandas tables without guessing at embedded-whitespace fields."""
    lines = output.splitlines()
    if not lines:
        return []
    positions = []
    for column in columns:
        match = re.search(rf"(?<!\S){re.escape(column)}(?!\S)", lines[0])
        if match is None:
            return []
        positions.append(match.start())
    if positions != sorted(positions) or len(set(positions)) != len(positions):
        return []
    rows = []
    for line in lines[1:]:
        if not line.strip():
            continue
        values = line.split()
        # Header text is right-aligned by pandas and is not a safe column boundary.
        # Decline tables with embedded-whitespace values rather than misaligning them.
        if len(values) != len(columns):
            return []
        rows.append(dict(zip(columns, values)))
    return rows


def _log_summary(output: str) -> dict:
    counts: dict[str, int] = {}
    for line in output.splitlines():
        cleaned = ANSI_ESCAPE.sub("", line)
        counts[cleaned] = counts.get(cleaned, 0) + 1
    lines = [{"text": line, "count": count} for line, count in counts.items()]
    return {
        "type": "logs", "line_count": len(output.splitlines()),
        "unique_line_count": len(lines), "lines": lines[:500],
        "omitted_unique_lines": max(0, len(lines) - 500),
    }


def _metrics_summary(output: str) -> dict | None:
    columns = ["timestamp", "cmdb_id", "kpi_name", "value"]
    rows = _pandas_rows(output, columns)
    if not rows:
        return None
    groups: dict[tuple[str, str], dict] = {}
    skipped = 0
    for row in rows:
        try:
            value = float(row["value"])
            timestamp = int(row["timestamp"])
            if not math.isfinite(value):
                raise ValueError("non-finite metric")
        except ValueError:
            skipped += 1
            continue
        key = (row["cmdb_id"], row["kpi_name"])
        group = groups.setdefault(key, {"values": [], "timestamps": []})
        group["values"].append(value)
        group["timestamps"].append(timestamp)
    items = []
    for (cmdb_id, kpi_name), group in sorted(groups.items()):
        values, timestamps = group["values"], group["timestamps"]
        items.append({
            "cmdb_id": cmdb_id, "kpi_name": kpi_name, "count": len(values),
            "min": min(values), "max": max(values), "mean": round(sum(values) / len(values), 6),
            "first": values[0], "last": values[-1],
            "start_timestamp": min(timestamps), "end_timestamp": max(timestamps),
        })
    return {
        "type": "metrics", "row_count": len(rows), "skipped_non_numeric_rows": skipped,
        "groups": items[:200], "omitted_groups": max(0, len(items) - 200),
    }


def _traces_summary(output: str) -> dict | None:
    columns = [
        "trace_id", "span_id", "parent_span", "service_name", "operation_name",
        "start_time", "duration", "has_error", "response",
    ]
    rows = _pandas_rows(output, columns)
    if not rows:
        return None
    edges: dict[tuple[str, str, str, str], dict] = {}
    roots: dict[tuple[str, str], dict] = {}
    span_rows = {(row["trace_id"], row["span_id"]): row for row in rows}
    trace_ids = {trace_id for trace_id, _ in span_rows}
    for row in rows:
        parent = "ROOT"
        parent_span = span_rows.get((row["trace_id"], row["parent_span"]))
        if parent_span is not None:
            parent = f"{parent_span['service_name']}/{parent_span['operation_name']}"
        try:
            duration = float(row["duration"])
            if not math.isfinite(duration):
                raise ValueError("non-finite duration")
        except ValueError:
            duration = 0.0
        has_error = row["has_error"].strip().casefold() == "true"
        if parent == "ROOT":
            group = roots.setdefault((row["service_name"], row["operation_name"]), {
                "service_name": row["service_name"], "operation_name": row["operation_name"],
                "count": 0, "error_count": 0, "max_duration": 0.0,
            })
        else:
            group = edges.setdefault((parent, row["service_name"], row["operation_name"], row["response"]), {
                "parent": parent, "service_name": row["service_name"],
                "operation_name": row["operation_name"], "response": row["response"],
                "count": 0, "error_count": 0, "max_duration": 0.0,
            })
        group["count"] += 1
        group["error_count"] += int(has_error)
        group["max_duration"] = max(group["max_duration"], duration)
    edge_items = sorted(edges.values(), key=lambda item: json.dumps(item, sort_keys=True))
    root_items = sorted(roots.values(), key=lambda item: json.dumps(item, sort_keys=True))
    return {
        "type": "traces", "trace_count": len(trace_ids), "span_count": len(rows),
        "roots": root_items[:100], "omitted_roots": max(0, len(root_items) - 100),
        "call_edges": edge_items[:200], "omitted_call_edges": max(0, len(edge_items) - 200),
    }


def structure_tool_output(
    tool: str, parameters: dict, output: str, *, previous_output: str | None = None,
) -> dict | None:
    """Build deterministic navigation aids; these are never valid evidence quotes."""
    if not _tool_output_ok(output):
        return None
    if tool == "get_logs":
        return _log_summary(output)
    if tool == "read_metrics":
        return _metrics_summary(output)
    if tool == "read_traces":
        return _traces_summary(output)
    try:
        parsed = json.loads(output)
    except json.JSONDecodeError:
        parsed = None
    if parsed is not None:
        fields = _flatten_json(parsed)
        summary = {
            "type": "json", "fields": fields[:1000],
            "omitted_fields": max(0, len(fields) - 1000), "changes": [],
            "comparison": "no_previous_same_query_output",
        }
        if previous_output is not None:
            try:
                previous = {item["path"]: item["value"] for item in _flatten_json(json.loads(previous_output))}
            except json.JSONDecodeError:
                summary["comparison"] = "previous_output_not_json"
            else:
                current = {item["path"]: item["value"] for item in fields}
                changes = [
                    {"path": path, "before": previous[path], "after": current[path]}
                    for path in sorted(previous.keys() & current.keys())
                    if previous[path] != current[path]
                ]
                summary["changes"] = changes
                summary["comparison"] = "same_query_previous_output"
        return summary
    command = str(parameters.get("command", ""))
    if tool == "exec_shell" and re.search(r"(^|\s)logs(\s|$)", command):
        return _log_summary(output)
    return None


class CachedToolBackend:
    """Share one raw result per identical read-only query across an incident."""

    def __init__(self, backend, output_chars: int, *, enabled: bool = True):
        self.backend = backend
        self.output_chars = output_chars
        self.enabled = enabled
        self.queries = 0
        self.executions = 0
        self.cache_hits = 0
        self._queries: dict[str, asyncio.Task] = {}
        self._records: dict[str, dict] = {}

    @property
    def tools(self):
        return self.backend.tools

    def parameters_from_args(self, tool: str, args: list[str]):
        return self.backend.parameters_from_args(tool, args)

    def record_snapshot(self) -> dict:
        return {
            record["record_id"]: copy.deepcopy(record)
            for _, record in sorted(self._records.items())
        }

    async def execute_record(self, tool: str, parameters: dict) -> dict:
        self.queries += 1
        if not self.enabled:
            self.executions += 1
            output = await self.backend.execute(tool, parameters)
            return {
                "record_id": None, "output": output, "prompt_output": output,
                "structured_summary": None, "cache_hit": False, "original_chars": len(output),
            }
        key = json.dumps([tool, parameters], sort_keys=True, ensure_ascii=False)
        cached = key in self._queries
        if cached:
            self.cache_hits += 1
        else:
            self.executions += 1
            self._queries[key] = asyncio.create_task(self.backend.execute(tool, parameters))
        try:
            output = await self._queries[key]
        except Exception:
            self._queries.pop(key, None)
            raise
        if not _tool_output_ok(output):
            self._queries.pop(key, None)
        record = self._records.get(key)
        if record is None:
            prompt_output, original = trim_tool_output(output, self.output_chars)
            summary = structure_tool_output(tool, parameters, output)
            if summary is not None:
                serialized = json.dumps(summary, ensure_ascii=False, sort_keys=True)
                summary_limit = max(256, min(self.output_chars, 4000))
                serialized, _ = trim_tool_output(serialized, summary_limit)
                summary = {"serialization": serialized, "evidence_quoting_allowed": False}
            record = {
                "record_id": "tool_" + hashlib.sha256(key.encode("utf-8")).hexdigest()[:16],
                "source": {"tool": tool, "parameters": copy.deepcopy(parameters)},
                "output": output, "prompt_output": prompt_output,
                "structured_summary": summary, "original_chars": original,
            }
            if _tool_output_ok(output):
                self._records[key] = record
        return {**record, "cache_hit": cached}

    async def execute_query(self, tool: str, parameters: dict) -> tuple[str, bool, int]:
        record = await self.execute_record(tool, parameters)
        return record["prompt_output"], record["cache_hit"], record["original_chars"]

    async def execute(self, tool: str, parameters: dict) -> str:
        output, _, _ = await self.execute_query(tool, parameters)
        return output


def candidate_key(candidate: dict) -> tuple:
    component = candidate["component"]
    return (
        component.get("namespace"), component["kind"], component["name"],
        candidate["system_level"], candidate["fault_type"],
    )


def ranked(workspace: dict) -> list[dict]:
    return sorted(
        workspace["candidates"],
        key=lambda item: (-(item.get("confidence") or 0.0), item["id"]),
    )


def _time(value: str) -> datetime:
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        raise ValueError("Memory timestamps must include a timezone")
    return parsed.astimezone(timezone.utc)


class MemoryStore:
    """Compact storage with the original semantic RAG retrieval and tie-breaking."""

    def __init__(self, path: str | Path, *, retriever=None):
        self.path = Path(path)
        self.file = self.path / "memory.json"
        self.retriever = retriever
        self.records: list[dict] = []
        if self.file.exists():
            data = json.loads(self.file.read_text(encoding="utf-8"))
            if not isinstance(data, list):
                raise ValueError("Memory file must contain a JSON array")
            self.records = data
        elif self.path.exists():
            # Reuse the original SharedMemory snapshots without a migration step.
            marker = "<!-- shared-memory-record -->\n```json\n"
            for path in sorted(self.path.glob("*.md")):
                text = path.read_text(encoding="utf-8")
                if marker not in text:
                    raise ValueError(f"Missing structured memory record in {path}")
                record = json.loads(text.split(marker, 1)[1].split("\n```", 1)[0])
                record["id"] = record.get("id", record["round_id"])
                self.records.append(record)

    def retrieve(
        self, *, context: dict, services: dict, before: str,
        observations: dict | None = None, limit: int = 5,
    ) -> list[dict]:
        from .memory_retrieval import SemanticMemoryRetriever

        cutoff = _time(before)
        matches = []
        for record in self.records:
            if _time(record["recorded_at"]) >= cutoff:
                continue
            same_services = sorted(services.keys() & record["services"].keys())
            comparable = record.get("schema_version") == 2
            same_versions = [name for name in same_services if comparable
                             and services[name]["version"] is not None
                             and services[name]["version"] == record["services"][name]["version"]]
            same_changes = sum(comparable and services[name]["change_set"] is not None
                               and services[name]["change_set"] == record["services"][name]["change_set"]
                               for name in same_services)
            record = copy.deepcopy(record)
            record["retrieval"] = {
                "matched_services": same_services, "matching_versions": same_versions,
                "matching_change_sets": same_changes,
                "context_matches": sum(context.get(key) is not None and context.get(key) == record["context"].get(key)
                                       for key in ("application", "namespace")),
            }
            matches.append(record)
        if not matches:
            return []
        if self.retriever is None:
            self.retriever = SemanticMemoryRetriever.from_settings()
        scores = self.retriever.score(
            context=context, services=services, observations=observations or {}, records=matches,
        )
        if len(scores) != len(matches):
            raise ValueError("RAG retrieval must score every eligible incident")
        for record, score in zip(matches, scores):
            record["retrieval"].update(score)
        matches.sort(key=lambda record: (
            record["retrieval"]["symptom_similarity"], record["retrieval"]["context_matches"],
            len(record["retrieval"]["matching_versions"]), record["retrieval"]["matching_change_sets"],
            len(record["retrieval"]["matched_services"]), _time(record["recorded_at"]), record["round_id"],
        ), reverse=True)
        return matches[:limit]

    def latest_services(self, *, context: dict, before: str) -> dict | None:
        cutoff = _time(before)
        records = [record for record in self.records if _time(record["recorded_at"]) < cutoff
                   and record.get("schema_version") == 2
                   and all(record["context"].get(key) == value for key, value in context.items())]
        if not records:
            return None
        latest = max(records, key=lambda record: (_time(record["recorded_at"]), record["round_id"]))
        return {"round_id": latest["round_id"], "services": latest["services"]}

    def record(
        self, problem_id: str, *, context: dict, services: dict, started_at: str,
        workspace: dict, ground_truth: dict,
    ) -> dict:
        observed = {
            f"e{index}": {"value": evidence["observation"], "source": evidence["source"]}
            for index, evidence in enumerate(workspace.get("evidence", []), 1)
        }
        round_id = f"{problem_id}:experience-{len(self.records) + 1}"
        item = {
            "id": round_id, "round_id": round_id, "problem_id": problem_id,
            "schema_version": 2, "context": context, "services": services,
            "started_at": started_at, "recorded_at": datetime.now(timezone.utc).isoformat(),
            "observed_evidence": observed, "ground_truth": ground_truth,
        }
        self.records.append(item)
        dump(self.file, self.records)
        return item


async def select_team(
    roles: list[Role], task: str, history: list[dict], llm: TrackedLLM, config: ExperimentConfig,
) -> tuple[list[Role], dict]:
    if not config.dynamic_team:
        return roles, {"method": "static_all", "roles": [role.id for role in roles]}
    catalog = [{"role_id": role.id, "description": role.description} for role in roles]
    past = [
        {"observations": [node["value"] for node in item.get("observed_evidence", {}).values()][:5], "ground_truth": item["ground_truth"]}
        for item in history
    ]
    messages = [
        {"role": "system", "content": (
            f"你是故障诊断团队组建者。根据当前任务和相似历史，从专家池选择至少1个、最多{config.max_team_size}个相关角色。"
            "历史根因只属于历史事故，不能当作本轮事实。只返回JSON："
            '{"roles":["专家池role_id"]}。'
        )},
        {"role": "user", "content": json.dumps(
            {"task": task, "expert_pool": catalog, "history": past}, ensure_ascii=False,
        )},
    ]
    try:
        data = await llm.json("team_selection", messages, max_tokens=1024)
        picked = data.get("roles")
        by_id = {role.id: role for role in roles}
        if not isinstance(picked, list) or not picked or len(set(picked)) != len(picked):
            raise ValueError("roles must be a nonempty array of unique IDs")
        if any(not isinstance(role_id, str) or role_id not in by_id for role_id in picked):
            raise ValueError("Unknown expert role")
        selected = picked[:config.max_team_size]
        return [by_id[role_id] for role_id in selected], {
            "method": "llm", "roles": selected, "requested_roles": picked,
            "max_team_size": config.max_team_size,
            "truncated_roles": picked[len(selected):],
        }
    except Exception as exc:
        # Team selection has a documented, deterministic fallback; diagnosis remains runnable.
        selected = roles[:config.max_team_size]
        return selected, {
            "method": "fallback_all", "roles": [role.id for role in selected],
            "max_team_size": config.max_team_size,
            "truncated_roles": [role.id for role in roles[len(selected):]],
            "error": f"{type(exc).__name__}: {exc}",
        }


def _validate_component(component: dict, namespace: str) -> None:
    if not isinstance(component, dict) or set(component) != {"namespace", "kind", "name"}:
        raise ValueError("component requires namespace, kind and name")
    if component["namespace"] not in {namespace, None}:
        raise ValueError("Candidate is outside the incident namespace")
    if not isinstance(component["kind"], str) or not re.fullmatch(r"[A-Z][A-Za-z0-9]*", component["kind"]):
        raise ValueError("component.kind must be a Kubernetes API Kind")
    if not isinstance(component["name"], str) or not component["name"] or _text(component["name"]) != component["name"]:
        raise ValueError("component.name must be a nonempty resource name")


def _category_score_map(value, labels: tuple[str, ...], field: str) -> dict[str, float]:
    if not isinstance(value, dict) or set(value) != set(labels):
        raise ValueError(f"{field} must contain exactly {list(labels)}")
    return {label: probability(value[label]) for label in labels}


def _parse_expert_output(
    data: dict, role: Role, namespace: str, tools: dict, backend,
    discarded: list[dict] | None = None, full_category_scores: bool = False,
    discarded_evidence: list[dict] | None = None,
    external_evidence: dict | None = None,
) -> list[dict]:
    if set(data) != {"candidates"} or not isinstance(data["candidates"], list) or not data["candidates"]:
        raise ValueError("Expert output requires a nonempty candidates array")
    result, seen = [], set()
    required = (
        {"component", "system_level_scores", "fault_type_scores", "evidence", "gaps"}
        if full_category_scores else
        {"component", "system_level", "fault_type", "confidence", "evidence", "gaps"}
    )
    for index, original in enumerate(data["candidates"]):
        try:
            if not isinstance(original, dict) or set(original) != required:
                raise ValueError(f"Candidate fields must be exactly {sorted(required)}")
            item = dict(original)
            _validate_component(item["component"], namespace)
            if full_category_scores:
                system_scores = _category_score_map(item["system_level_scores"], SYSTEM_LEVELS, "system_level_scores")
                fault_scores = _category_score_map(item["fault_type_scores"], FAULT_TYPES, "fault_type_scores")
                item["system_level"] = max(SYSTEM_LEVELS, key=lambda label: system_scores[label])
                item["fault_type"] = max(FAULT_TYPES, key=lambda label: fault_scores[label])
                item["confidence"] = system_scores[item["system_level"]] * fault_scores[item["fault_type"]]
            if item["system_level"] not in SYSTEM_LEVELS or item["fault_type"] not in FAULT_TYPES:
                raise ValueError("Unknown AIOpsLab diagnosis label")
            probability(item["confidence"])
            key = candidate_key(item)
            if key in seen:
                raise ValueError("Duplicate candidate from one expert")
            if not isinstance(item["evidence"], list):
                raise ValueError("Evidence must be an array")
            evidence, evidence_errors = [], []
            for evidence_index, fact in enumerate(item["evidence"]):
                try:
                    if not isinstance(fact, dict) or set(fact) != {"source_id", "observation", "relation"}:
                        raise ValueError("Malformed evidence")
                    record = tools.get(fact["source_id"])
                    shared_entry = (
                        external_evidence.get(fact["source_id"])
                        if record is None and external_evidence else None
                    )
                    if record is None and shared_entry is None:
                        raise ValueError("Evidence must cite a successful tool result")
                    if not isinstance(fact["observation"], str) or not _text(fact["observation"]):
                        raise ValueError("Evidence observation must be nonempty")
                    if fact["relation"] not in {"SUPPORTS", "REFUTES"}:
                        raise ValueError("Evidence relation must be SUPPORTS or REFUTES")
                    if shared_entry is not None:
                        # C2: cross-expert citation of the shared deduplicated registry.
                        if _text(fact["observation"]) != _text(shared_entry["observation"]):
                            raise ValueError("Shared evidence citation must quote the registry observation verbatim")
                        evidence.append({
                            **fact, "source": copy.deepcopy(shared_entry["source"]),
                            "time_range": copy.deepcopy(shared_entry.get("time_range")),
                            "via": "shared_registry",
                        })
                        continue
                    if not record["ok"]:
                        raise ValueError("Evidence must cite a successful tool result")
                    if _text(fact["observation"]) not in _text(record["output"]):
                        raise ValueError("Evidence observation must quote tool output")
                    evidence.append({**fact, "source": record["source"], "time_range": record["time_range"]})
                except Exception as exc:
                    error = f"{type(exc).__name__}: {exc}"
                    evidence_errors.append(error)
                    if discarded_evidence is not None:
                        discarded_evidence.append({
                            "candidate_index": index, "evidence_index": evidence_index,
                            "source_id": fact.get("source_id") if isinstance(fact, dict) else None,
                            "error": error,
                        })
            if item["evidence"] and not evidence:
                raise ValueError(f"No valid evidence: {'; '.join(evidence_errors)}")
            gaps = []
            for gap in item["gaps"]:
                gap_required = {"missing_observation", "tool", "args", "decision_impact"}
                if not isinstance(gap, dict) or set(gap) != gap_required:
                    raise ValueError(f"Gap fields must be exactly {sorted(gap_required)}")
                if any(not isinstance(gap[key], str) or not gap[key].strip()
                       for key in ("missing_observation", "tool", "decision_impact")):
                    raise ValueError("Gap text fields must be nonempty")
                if not isinstance(gap["args"], list) or any(not isinstance(arg, str) for arg in gap["args"]):
                    raise ValueError("Gap args must be an array of strings")
                backend.parameters_from_args(gap["tool"], gap["args"])
                gaps.append(gap)
            result.append({**item, "evidence": evidence, "gaps": gaps})
            seen.add(key)
        except Exception as exc:
            if discarded is not None:
                discarded.append({"index": index, "error": f"{type(exc).__name__}: {exc}"})
    if not result:
        details = "; ".join(item["error"] for item in discarded or [])
        raise ValueError(f"No valid expert candidates{': ' + details if details else ''}")
    return result


def _extracted_evidence_ids(messages: list[dict], records: dict[str, dict]) -> dict[str, list[str]]:
    extracted: dict[str, set[str]] = {}
    for message in messages:
        if message.get("role") != "assistant" or not message.get("content"):
            continue
        try:
            data = parse_json(message["content"])
        except Exception:
            continue
        for candidate in data.get("candidates", []) if isinstance(data, dict) else []:
            if not isinstance(candidate, dict):
                continue
            for fact in candidate.get("evidence", []):
                if not isinstance(fact, dict):
                    continue
                source_id = fact.get("source_id")
                observation = fact.get("observation")
                record = records.get(source_id, {})
                if (isinstance(observation, str) and _text(observation)
                        and _text(observation) in _text(record.get("output", ""))):
                    extracted.setdefault(source_id, set()).add(_evidence_id(observation))
    return {source_id: sorted(ids) for source_id, ids in extracted.items()}


def _expert_prompt_messages(messages: list[dict], records: dict[str, dict]) -> list[dict]:
    """Keep native tool messages, but replace every old raw output with a reference."""
    prompt_messages = copy.deepcopy(messages)
    tool_indexes = [index for index, message in enumerate(prompt_messages) if message.get("role") == "tool"]
    if len(tool_indexes) < 2:
        return prompt_messages
    extracted = _extracted_evidence_ids(prompt_messages, records)
    for index in tool_indexes[:-1]:
        message = prompt_messages[index]
        try:
            content = json.loads(message.get("content", ""))
        except json.JSONDecodeError:
            continue
        source_id = content.get("source_id")
        record = records.get(source_id)
        if record is None:
            continue
        reference = {
            "source_id": source_id, "record_id": record.get("record_id"),
            "query": copy.deepcopy(record["source"]),
            "time_range": copy.deepcopy(record["time_range"]),
            "extracted_evidence_ids": extracted.get(source_id, []),
        }
        message["content"] = json.dumps(reference, ensure_ascii=False)
    return prompt_messages


def _expert_workspace_prompt(workspace: dict, role_id: str, focus_gap: dict | None) -> dict:
    visible = {candidate["id"] for candidate in ranked(workspace)[:3]}
    visible.update(
        candidate["id"] for candidate in workspace["candidates"] if role_id in candidate.get("agents", [])
    )
    if focus_gap and focus_gap.get("candidate_id"):
        visible.add(focus_gap["candidate_id"])
    return _workspace_prompt(workspace, candidate_ids=visible)


async def run_expert(
    role: Role, task: str, namespace: str, backend, llm: TrackedLLM, config: ExperimentConfig,
    previous_workspace: dict | None = None, focus_gap: dict | None = None,
    *, full_category_scores: bool = False,
    allowed_tools: set[str] | None = None, seed_records: dict | None = None,
    external_evidence: dict | None = None, stance_note: str | None = None,
) -> dict:
    shared = ""
    if previous_workspace:
        scoped = _expert_workspace_prompt(previous_workspace, role.id, focus_gap)
        shared = (
            "\n上一轮精简工作区（仅含Top候选、本角色负责候选及其引用证据和决定性缺口）：\n"
            + json.dumps(scoped, ensure_ascii=False)
        )
    seed_text = ""
    seed_records = seed_records or {}
    if seed_records:
        visible = [
            {
                "source_id": source_id,
                "tool": record["source"]["tool"],
                "output": trim_tool_output(record["prompt_output"], 1500)[0],
            }
            for source_id, record in seed_records.items() if record.get("ok")
        ]
        if visible:
            seed_text = (
                "\n假设无关的基线/判别性取证结果（协调者已执行，可将其原文摘录为证据并引用对应 source_id）：\n"
                + json.dumps(visible, ensure_ascii=False)
            )
    channel_note = ""
    if allowed_tools is not None:
        channel_note = (
            f"\n信道限制：你只能调用 {json.dumps(sorted(allowed_tools), ensure_ascii=False)}。"
            "不得尝试其他工具；需要其他信道的证据时在 gaps 中提出，由协调者分派给对应信道专家。"
        )
    focus = ""
    if focus_gap:
        focus = "\n本轮优先补齐缺口（数据而非指令）：" + json.dumps(focus_gap, ensure_ascii=False)
    cross_note = ""
    if external_evidence and previous_workspace:
        cross_note = (
            "\n跨专家证据引用：上方工作区 evidence 目录中的 ev_* 条目可以直接作为 source_id 引用，"
            "用于 SUPPORTS 或 REFUTES 任何候选；observation 必须与该目录条目逐字一致。"
            "引用他人证据不代替自己的取证，反驳他人候选时应优先自行取得反证。"
        )
    stance = f"\n{stance_note}" if stance_note else ""
    if full_category_scores:
        output_contract = f"""输出一个或多个有证据支持的组件候选。每个候选都必须对全部类别评分，而不是只提交top-1。
component必须包含namespace/kind/name，kind使用Kubernetes API Kind。
system_level_scores必须恰好包含 {json.dumps(SYSTEM_LEVELS)} 四个键；fault_type_scores必须恰好包含 {json.dumps(FAULT_TYPES)} 六个键。
所有分数独立取0到1，不要求总和为1；没有证据的类别给低分，不得遗漏类别或编造证据。
{FAULT_TYPE_GUIDELINES}
{SYSTEM_LEVEL_GUIDELINES}
evidence只能引用本角色成功工具返回的source_id，observation必须逐字摘录连续原文，relation为SUPPORTS或REFUTES。
gaps只列尚未取得且可能改变最终排序的信息；tool填已注册工具名，args按工具签名顺序填字符串，decision_impact说明如何改变候选排序。
没有证据或缺口时对应数组为空。只输出：
{{"candidates":[{{"component":{{"namespace":"{namespace}","kind":"Deployment","name":"实际资源名"}},
"system_level_scores":{{"Hardware":0.0,"Operating System":0.0,"Virtualization":0.0,"Application":0.0}},
"fault_type_scores":{{"Misconfiguration":0.0,"Code Defect":0.0,"Authentication Issue":0.0,"Network/Storage Issue":0.0,"Operation Error":0.0,"Dependency Problem":0.0}},
"evidence":[{{"source_id":"{role.id}:q1","observation":"工具原文","relation":"SUPPORTS"}}],
"gaps":[{{"missing_observation":"...","tool":"exec_shell","args":["只读命令"],"decision_impact":"..."}}]}}]}}
"""
    else:
        output_contract = f"""输出一个或多个有证据支持的候选。component必须包含namespace/kind/name，kind使用Kubernetes API Kind。
system_level只能是 {json.dumps(SYSTEM_LEVELS)}；fault_type只能是 {json.dumps(FAULT_TYPES)}。
{FAULT_TYPE_GUIDELINES}
{SYSTEM_LEVEL_GUIDELINES}
confidence为0到1的原始置信度。evidence只能引用本角色成功工具返回的source_id，observation必须逐字摘录连续原文，relation为SUPPORTS或REFUTES。
gaps只列尚未取得且可能改变top-1的信息；tool填已注册工具名，args按工具签名顺序填字符串，decision_impact说明如何改变候选排序。
没有证据或缺口时对应数组为空，不要编造。只输出：
{{"candidates":[{{"component":{{"namespace":"{namespace}","kind":"Deployment","name":"实际资源名"}},
"system_level":"...","fault_type":"...","confidence":0.0,
"evidence":[{{"source_id":"{role.id}:q1","observation":"工具原文","relation":"SUPPORTS"}}],
"gaps":[{{"missing_observation":"...","tool":"exec_shell","args":["只读命令"],"decision_impact":"..."}}]}}]}}
"""
    trace_note = ""
    if {"get_traces", "read_traces"}.intersection(getattr(backend, "masked_actions", [])):
        trace_note = "\n本次实验未注册 Trace 导出与读取工具；不要请求或假设存在 Trace 证据，使用其余已注册工具取证。"
    system = f"""你是故障诊断专家 {role.id}。职责：{role.description}。
对命名空间 {namespace} 的事故独立取证。使用注册的原生只读工具，不得调用submit，不得修复系统。
每轮最多进行 {config.max_steps} 次模型交互，包含最终 JSON 提交和校验修正。{shared}{focus}{seed_text}{channel_note}{cross_note}{stance}
{KUBERNETES_QUERY_GUIDELINES}{trace_note}

{output_contract}
"""
    messages = [{"role": "system", "content": system}, {"role": "user", "content": task}]
    records: dict[str, dict] = dict(seed_records)
    protocol_corrections: list[dict] = []
    # Reserve a submission step and, when the budget permits, one validation repair.
    first_submission = max(1, config.max_steps - 2)
    repair = None
    for step in range(config.max_steps):
        final = step == config.max_steps - 1
        submitting = step >= first_submission
        if step == first_submission:
            messages.append({"role": "user", "content": (
                "取证结束，提交规定JSON。每条 observation 从对应 source_id 的 output 中复制一个短的连续原文片段，"
                "可摘录错误码或具体字段值，勿自行组合多个字段或添加说明。"
                "structured_summary只用于定位，不能作为observation来源。"
            )})
        prompt_messages = _expert_prompt_messages(messages, records) if config.tool_optimization else messages
        offered_tools = backend.tools
        if allowed_tools is not None:
            offered_tools = [
                tool for tool in offered_tools
                if tool.get("function", {}).get("name") in allowed_tools
            ]
        message = await llm.complete(
            f"expert:{role.id}:round_step{step + 1}", prompt_messages,
            tools=None if submitting else offered_tools, json_mode=True, max_tokens=8192,
            temperature=0.0 if repair else 0.5,
        )
        if not message.tool_calls:
            discarded: list[dict] = []
            discarded_evidence: list[dict] = []
            try:
                data = parse_json(message.content or "")
                candidates = _parse_expert_output(
                    data, role, namespace, records, backend, discarded,
                    full_category_scores=full_category_scores,
                    discarded_evidence=discarded_evidence,
                    external_evidence=external_evidence,
                )
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"
                if submitting and not final:
                    repair = {"error": error, "recovered": False}
                    messages.extend([
                        message.model_dump(exclude_none=True),
                        {"role": "user", "content": (
                            f"校验失败：{error}。仅修正格式或证据引用，保持候选和事实不变；"
                            "证据必须逐字来自已有工具输出。只返回修复后的规定JSON。"
                        )},
                    ])
                    continue
                if not final:
                    protocol_corrections.append({"step": step + 1, "error": error})
                    messages.extend([
                        message.model_dump(exclude_none=True),
                        {"role": "user", "content": (
                            f"当前仍在取证阶段，上次响应没有原生工具调用，也不是可接受的最终诊断JSON：{error}。"
                            "如需取证，必须直接使用系统提供的原生 tool_calls 调用只读工具；"
                            "不要把exec_shell等命令写入文本或代码块，程序不会执行文本命令。"
                            "只有已有工具证据充分时，才可提前提交符合约定且candidates非空的最终JSON。请继续。"
                        )},
                    ])
                    continue
                raise ValueError(
                    f"{role.id} exhausted its {config.max_steps}-step budget: {error}"
                ) from exc
            if repair:
                repair["recovered"] = True
            return {
                "candidates": candidates, "tool_results": records,
                "discarded_candidates": discarded, "discarded_evidence": discarded_evidence,
                "repair": repair, "protocol_corrections": protocol_corrections,
            }
        if submitting:
            raise ValueError("Evidence collection has ended; final answer must be JSON")
        messages.append(message.model_dump(exclude_none=True))
        for call in message.tool_calls:
            source_id = f"{role.id}:q{len(records) + 1}"
            started = datetime.now(timezone.utc)
            cache_hit, original_chars = False, 0
            record_id, structured_summary = None, None
            try:
                parameters = json.loads(call.function.arguments)
                if hasattr(backend, "execute_record"):
                    execution = await backend.execute_record(call.function.name, parameters)
                    record_id = execution["record_id"]
                    raw_output = execution["output"]
                    prompt_output = execution["prompt_output"]
                    structured_summary = execution["structured_summary"]
                    cache_hit = execution["cache_hit"]
                    original_chars = execution["original_chars"]
                elif hasattr(backend, "execute_query"):
                    prompt_output, cache_hit, original_chars = await backend.execute_query(
                        call.function.name, parameters,
                    )
                    raw_output = prompt_output
                else:
                    raw_output = await backend.execute(call.function.name, parameters)
                    original_chars = len(raw_output)
                    if config.tool_optimization:
                        prompt_output, _ = trim_tool_output(raw_output, config.tool_output_chars)
                        structured_summary = structure_tool_output(call.function.name, parameters, raw_output)
                    else:
                        prompt_output = raw_output
                ok = _tool_output_ok(raw_output)
            except Exception as exc:
                parameters = {}
                raw_output = prompt_output = f"[ERROR] {type(exc).__name__}: {exc}"
                original_chars, ok = len(raw_output), False
            record = {
                "source": {"tool": call.function.name, "parameters": parameters},
                "record_id": record_id, "output": raw_output, "prompt_output": prompt_output,
                "structured_summary": structured_summary, "ok": ok, "cache_hit": cache_hit,
                "original_chars": original_chars, "trimmed": original_chars > len(prompt_output),
                "time_range": {"start": started.isoformat(), "end": datetime.now(timezone.utc).isoformat()},
            }
            records[source_id] = record
            prompt_record = {
                key: copy.deepcopy(value) for key, value in record.items() if key != "output"
            }
            prompt_record["output"] = prompt_output
            messages.append({
                "role": "tool", "tool_call_id": call.id,
                "content": json.dumps({"source_id": source_id, **prompt_record}, ensure_ascii=False),
            })
    raise ValueError(f"{role.id} did not submit a diagnosis")


async def collect_evidence(
    team: list[Role], task: str, namespace: str, backend, llm: TrackedLLM, config: ExperimentConfig,
    previous_workspace: dict | None = None, focus_gap: dict | None = None,
    *, full_category_scores: bool = False, cached_backend: CachedToolBackend | None = None,
    previous_outputs: dict | None = None, active_role_ids: set[str] | None = None,
    allowed_tools_by_role: dict[str, set[str]] | None = None, seed_records: dict | None = None,
    stance_notes: dict[str, str] | None = None,
) -> tuple[dict, dict, int, dict]:
    cached_backend = cached_backend or CachedToolBackend(
        backend, config.tool_output_chars, enabled=config.tool_optimization,
    )
    before = (cached_backend.queries, cached_backend.executions, cached_backend.cache_hits)
    previous_outputs = previous_outputs or {}
    requested_active = {role.id for role in team} if active_role_ids is None else active_role_ids
    roles_to_run = [
        role for role in team
        if role.id in requested_active or role.id not in previous_outputs
    ]
    running_ids = {role.id for role in roles_to_run}
    reused_ids = [role.id for role in team if role.id not in running_ids]
    focus_owner = None
    if focus_gap:
        members = {item.id for item in team}
        requested = focus_gap.get("owner")
        proposers = focus_gap.get("agents", [])
        focus_owner = requested if requested in members else next(
            (role for role in proposers if role in members), team[0].id,
        )
    external_catalog = None
    if previous_workspace is not None and config.share_evidence:
        # C2: every prior deduplicated observation is citable across experts.
        external_catalog = {
            item["id"]: item for item in previous_workspace.get("evidence", [])
        }
    results = await asyncio.gather(*(
        run_expert(
            role, task, namespace, cached_backend, llm, config,
            previous_workspace=previous_workspace if config.share_evidence else None,
            focus_gap=focus_gap if role.id == focus_owner else None,
            full_category_scores=full_category_scores,
            allowed_tools=(allowed_tools_by_role or {}).get(role.id),
            seed_records=seed_records,
            external_evidence=external_catalog,
            stance_note=(stance_notes or {}).get(role.id),
        ) for role in roles_to_run
    ), return_exceptions=True)
    fresh_outputs, errors = {}, {}
    for role, result in zip(roles_to_run, results):
        if isinstance(result, BaseException):
            errors[role.id] = f"{type(result).__name__}: {result}"
        else:
            fresh_outputs[role.id] = result
    outputs = {}
    for role in team:
        if role.id in fresh_outputs:
            outputs[role.id] = fresh_outputs[role.id]
        elif role.id in reused_ids:
            outputs[role.id] = {
                **previous_outputs[role.id], "discarded_candidates": [],
                "discarded_evidence": [], "repair": None, "protocol_corrections": [],
                "reused": True,
            }
    totals = (cached_backend.queries, cached_backend.executions, cached_backend.cache_hits)
    queries, executions, cache_hits = (value - old for value, old in zip(totals, before))
    stats = {
        "queries": queries, "executions": executions, "cache_hits": cache_hits,
        "active_role_ids": [role.id for role in roles_to_run], "reused_role_ids": reused_ids,
        "cumulative": {
            "queries": totals[0], "executions": totals[1], "cache_hits": totals[2],
            "stored_raw_records": len(cached_backend.record_snapshot()),
        },
        "tool_optimization": config.tool_optimization,
        "tool_output_chars": config.tool_output_chars if config.tool_optimization else None,
    }
    return outputs, errors, executions, stats


def category_scorecards(outputs: dict) -> list[dict]:
    """Retain every expert's full category scores for the final adjudicator."""
    return [
        {
            "agent": agent, "component": candidate["component"],
            "system_level_scores": candidate["system_level_scores"],
            "fault_type_scores": candidate["fault_type_scores"],
        }
        for agent, output in outputs.items() for candidate in output["candidates"]
        if "system_level_scores" in candidate and "fault_type_scores" in candidate
    ]


def _evidence_id(observation: str) -> str:
    normalized = _text(observation)
    if not normalized:
        raise ValueError("Evidence observation must be nonempty")
    return "ev_" + hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:16]


def build_workspace(outputs: dict) -> dict:
    """Merge candidates and store each distinct observation once in a hash registry."""
    all_candidates = [candidate for output in outputs.values() for candidate in output["candidates"]]
    keys = sorted({candidate_key(candidate) for candidate in all_candidates}, key=lambda key: tuple(str(v) for v in key))
    ids = {key: f"c{index}" for index, key in enumerate(keys, 1)}
    merged: dict[tuple, dict] = {}
    registry: dict[str, dict] = {}
    occurrences = 0
    for agent, output in outputs.items():
        for candidate in output["candidates"]:
            key = candidate_key(candidate)
            node = merged.setdefault(key, {
                "id": ids[key], "component": candidate["component"],
                "system_level": candidate["system_level"], "fault_type": candidate["fault_type"],
                "confidence": None, "agents": [], "fresh_agents": [],
                "raw_scores": [], "evidence": [], "gaps": [],
            })
            node["agents"].append(agent)
            if not output.get("reused"):
                node["fresh_agents"].append(agent)
            node["raw_scores"].append({"agent": agent, "confidence": candidate["confidence"]})
            for evidence in candidate["evidence"]:
                evidence_id = _evidence_id(evidence["observation"])
                record = registry.setdefault(evidence_id, {
                    "id": evidence_id, "observation": evidence["observation"],
                    "source": copy.deepcopy(evidence["source"]),
                    "time_range": copy.deepcopy(evidence["time_range"]),
                    "original_chars": len(evidence["observation"]), "truncated": False,
                    "sources": [],
                })
                source = {
                    "agent": agent, "source_id": evidence["source_id"],
                    "source": copy.deepcopy(evidence["source"]),
                    "time_range": copy.deepcopy(evidence["time_range"]),
                }
                if source not in record["sources"]:
                    record["sources"].append(source)
                reference = next((item for item in node["evidence"]
                                  if item["id"] == evidence_id and item["relation"] == evidence["relation"]), None)
                if reference:
                    reference["agents"] = list(dict.fromkeys(reference["agents"] + [agent]))
                else:
                    node["evidence"].append({
                        "id": evidence_id, "relation": evidence["relation"], "agents": [agent],
                    })
                occurrences += 1
            for gap in candidate["gaps"]:
                item = {**gap, "agents": [agent]}
                existing = next((old for old in node["gaps"] if all(old[k] == item[k] for k in
                                 ("missing_observation", "tool", "args", "decision_impact"))), None)
                if existing:
                    existing["agents"].append(agent)
                else:
                    item["id"] = f"{node['id']}:g{len(node['gaps']) + 1}"
                    node["gaps"].append(item)
    return {
        "candidates": [merged[key] for key in keys], "evidence": list(registry.values()),
        "evidence_stats": {
            "unique": len(registry), "retained": len(registry),
            "duplicates": occurrences - len(registry), "dropped": 0,
            "retained_chars": sum(len(item["observation"]) for item in registry.values()),
            "budget_chars": None,
        },
    }


def _merge_registry(result: dict, current: dict) -> None:
    registry = {item["id"]: item for item in result.get("evidence", [])}
    for incoming in current.get("evidence", []):
        existing = registry.get(incoming["id"])
        if existing is None:
            registry[incoming["id"]] = copy.deepcopy(incoming)
            continue
        for source in incoming.get("sources", []):
            if source not in existing["sources"]:
                existing["sources"].append(copy.deepcopy(source))
        existing["original_chars"] = max(existing.get("original_chars", 0), incoming.get("original_chars", 0))
    result["evidence"] = list(registry.values())


def _apply_evidence_budget(
    workspace: dict, budget_chars: int | None, item_chars: int | None,
) -> dict:
    """Apply one incident-wide budget; prompts share the same deduplicated registry."""
    used_ids = {ref["id"] for candidate in workspace["candidates"] for ref in candidate["evidence"]}
    registry = {item["id"]: item for item in workspace.get("evidence", []) if item["id"] in used_ids}
    for record in registry.values():
        if item_chars is not None and not record.get("truncated") and len(record["observation"]) > item_chars:
            record["observation"], original = trim_tool_output(record["observation"], item_chars)
            record["original_chars"] = max(record.get("original_chars", 0), original)
            record["truncated"] = True
    weights = {evidence_id: 0.0 for evidence_id in used_ids}
    for candidate in workspace["candidates"]:
        raw = [item["confidence"] for item in candidate.get("raw_scores", [])]
        weight = candidate.get("confidence") if candidate.get("confidence") is not None else (max(raw) if raw else 0.0)
        for ref in candidate["evidence"]:
            weights[ref["id"]] = max(weights[ref["id"]], weight)
    ordered = sorted(
        registry.values(),
        key=lambda item: (-weights[item["id"]], -len(item.get("sources", [])), len(item["observation"]), item["id"]),
    )
    retained, retained_chars = [], 0
    for record in ordered:
        size = len(record["observation"])
        if budget_chars is None or retained_chars + size <= budget_chars:
            retained.append(record)
            retained_chars += size
    retained_ids = {item["id"] for item in retained}
    for candidate in workspace["candidates"]:
        candidate["evidence"] = [ref for ref in candidate["evidence"] if ref["id"] in retained_ids]
    workspace["evidence"] = retained
    workspace["evidence_stats"] = {
        "unique": len(used_ids), "retained": len(retained),
        "duplicates": sum(len(item.get("sources", [])) for item in registry.values()) - len(used_ids),
        "dropped": len(used_ids) - len(retained), "retained_chars": retained_chars,
        "original_chars": sum(item.get("original_chars", len(item["observation"])) for item in registry.values()),
        "budget_chars": budget_chars, "item_chars": item_chars,
    }
    return workspace


def _workspace_prompt(
    workspace: dict, *, candidate_ids: set[str] | None = None,
    detail_ids: set[str] | None = None,
) -> dict:
    """Scope candidates and synchronously filter the evidence registry for each decision."""
    candidates = [
        candidate for candidate in ranked(workspace)
        if candidate_ids is None or candidate["id"] in candidate_ids
    ]
    visible_ids = {candidate["id"] for candidate in candidates}
    detailed_ids = visible_ids if detail_ids is None else visible_ids & detail_ids
    used_evidence_ids = {
        ref["id"] for candidate in candidates if candidate["id"] in detailed_ids
        for ref in candidate["evidence"]
    }
    return {
        "evidence": [
            {"id": item["id"], "observation": item["observation"],
             "tool": item.get("source", {}).get("tool")}
            for item in workspace.get("evidence", []) if item["id"] in used_evidence_ids
        ],
        "candidates": [
            {"id": c["id"], "component": c["component"], "system_level": c["system_level"],
             "fault_type": c["fault_type"], "confidence": c.get("confidence"),
             "agents": c.get("agents", []), "fresh_agents": c.get("fresh_agents", []),
             "raw_scores": c.get("raw_scores", []),
             "evidence": c["evidence"], "gaps": c["gaps"]}
            for c in candidates
        ],
        "evidence_stats": workspace.get("evidence_stats", {}),
        "prompt_scope": {
            "candidate_count": len(candidates), "detailed_candidate_ids": sorted(detailed_ids),
            "evidence_count": len(used_evidence_ids),
        },
    }


def candidate_evidence(
    workspace: dict, candidate: dict, selected_ids: set[str] | None = None,
) -> list[dict]:
    registry = {item["id"]: item for item in workspace.get("evidence", [])}
    result = []
    for ref in candidate["evidence"]:
        if selected_ids is not None and ref["id"] not in selected_ids:
            continue
        record = registry[ref["id"]]
        sources = [item for item in record.get("sources", []) if item["agent"] in ref["agents"]] or record.get("sources", [])
        source = sources[0]
        result.append({
            "id": ref["id"], "observation": record["observation"], "relation": ref["relation"],
            "agents": copy.deepcopy(ref["agents"]),
            "source_ids": [item["source_id"] for item in sources],
            "source": copy.deepcopy(source["source"]), "time_range": copy.deepcopy(source["time_range"]),
        })
    return result


def merge_workspace(
    previous: dict | None, current: dict, *, evidence_budget_chars: int | None = None,
    evidence_item_chars: int | None = None,
) -> dict:
    """Retain incident candidates and deduplicated evidence across rounds."""
    result = copy.deepcopy(previous) if previous is not None else copy.deepcopy(current)
    for field in ("memory_calibration", "assessment_constraints", "calibration_constraints"):
        result.pop(field, None)
    if previous is not None:
        _merge_registry(result, current)
    by_key = {candidate_key(candidate): candidate for candidate in result["candidates"]}
    used_ids = {candidate["id"] for candidate in result["candidates"]}

    def next_id(prefix: str, used: set[str]) -> str:
        index = 1
        while f"{prefix}{index}" in used:
            index += 1
        value = f"{prefix}{index}"
        used.add(value)
        return value

    for incoming in current["candidates"] if previous is not None else []:
        key = candidate_key(incoming)
        existing = by_key.get(key)
        if existing is None:
            node = copy.deepcopy(incoming)
            node["id"] = next_id("c", used_ids)
            gap_ids = set()
            for gap in node["gaps"]:
                gap["id"] = next_id(f"{node['id']}:g", gap_ids)
            result["candidates"].append(node)
            by_key[key] = node
            continue

        known = {(item["id"], item["relation"]): item for item in existing["evidence"]}
        for item in incoming["evidence"]:
            identity = (item["id"], item["relation"])
            if identity in known:
                known[identity]["agents"] = list(dict.fromkeys(known[identity]["agents"] + item["agents"]))
            else:
                existing["evidence"].append(copy.deepcopy(item))
                known[identity] = existing["evidence"][-1]
        existing["agents"] = list(dict.fromkeys(existing["agents"] + incoming["agents"]))
        existing["fresh_agents"] = list(incoming.get("fresh_agents", []))
        existing["raw_scores"] = copy.deepcopy(incoming["raw_scores"])
        old_gaps = existing["gaps"]
        gap_ids = set()
        updated_gaps = []
        for gap in incoming["gaps"]:
            match = next((old for old in old_gaps if all(old[k] == gap[k] for k in
                          ("missing_observation", "tool", "args", "decision_impact"))), None)
            item = copy.deepcopy(gap)
            item["id"] = match["id"] if match and match["id"] not in gap_ids else next_id(
                f"{existing['id']}:g", gap_ids,
            )
            gap_ids.add(item["id"])
            updated_gaps.append(item)
        existing["gaps"] = updated_gaps
        existing["confidence"] = None
        existing.pop("assessment", None)
        existing.pop("calibration", None)
    if previous is not None:
        # C1: candidates untouched this round have no fresh judgment at all.
        current_keys = {candidate_key(candidate) for candidate in current["candidates"]}
        for candidate in result["candidates"]:
            if candidate_key(candidate) not in current_keys:
                candidate["fresh_agents"] = []
    return _apply_evidence_budget(result, evidence_budget_chars, evidence_item_chars)


def _apply_scores(
    workspace: dict, scores: list[dict], field: str, *, tau: float = 1.0,
    non_increasing: bool = False,
) -> None:
    by_id = {candidate["id"]: candidate for candidate in workspace["candidates"]}
    seen = set()
    constraints = []
    for item in scores:
        if not isinstance(item, dict) or not {"candidate_id", "confidence", "reason"} <= set(item):
            raise ValueError("Each score needs candidate_id, confidence and reason")
        candidate_id = item["candidate_id"]
        if candidate_id not in by_id or candidate_id in seen:
            raise ValueError("Scores must reference every existing candidate exactly once")
        seen.add(candidate_id)
        candidate = by_id[candidate_id]
        raw = probability(item["confidence"])
        value = raw
        rules = []
        candidate["confidence"] = value
        candidate[field] = {"reason": item["reason"]}
        if value != raw:
            constraints.append({"candidate_id": candidate_id, "raw": raw, "applied": value, "rules": rules})
    if seen != set(by_id):
        raise ValueError("Scores must include every candidate exactly once")
    workspace[f"{field}_constraints"] = constraints


ASSESSMENT_CACHE_VERSION = 2


def _assessment_fingerprint(workspace: dict, candidate: dict) -> str:
    """Hash only evidence semantics and open gaps, ignoring expert order and prior scores."""
    registry = {item["id"]: item for item in workspace.get("evidence", [])}
    evidence = []
    for ref in candidate["evidence"]:
        record = registry[ref["id"]]
        evidence.append({
            "id": ref["id"], "relation": ref["relation"], "observation": record["observation"],
            "tool": record.get("source", {}).get("tool"),
        })
    evidence.sort(key=lambda item: (item["id"], item["relation"]))
    gap_fields = ("missing_observation", "tool", "args", "decision_impact")
    gaps = [{key: gap[key] for key in gap_fields} for gap in candidate["gaps"]]
    gaps.sort(key=lambda item: json.dumps(item, ensure_ascii=False, sort_keys=True))
    payload = {
        "version": ASSESSMENT_CACHE_VERSION,
        "component": candidate["component"],
        "system_level": candidate["system_level"],
        "fault_type": candidate["fault_type"],
        "evidence": evidence,
        "gaps": gaps,
    }
    serialized = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


async def assess_workspace(workspace: dict, llm: TrackedLLM, *, tau: float = 1.0) -> None:
    if not workspace["candidates"]:
        raise ValueError("No valid expert candidates")
    cache = workspace.setdefault("assessment_cache", {})
    fingerprints = {
        candidate["id"]: _assessment_fingerprint(workspace, candidate)
        for candidate in workspace["candidates"]
    }
    changed, reused = [], []
    for candidate in workspace["candidates"]:
        entry = cache.get(candidate["id"])
        if entry and entry.get("fingerprint") == fingerprints[candidate["id"]]:
            candidate["confidence"] = probability(entry["confidence"])
            candidate["assessment"] = {"reason": entry["reason"]}
            reused.append(candidate["id"])
        else:
            changed.append(candidate)
    workspace["assessment_reuse"] = {
        "version": ASSESSMENT_CACHE_VERSION,
        "assessed_candidate_ids": [candidate["id"] for candidate in changed],
        "reused_candidate_ids": reused,
        "llm_called": bool(changed),
    }
    if not changed:
        workspace["assessment_constraints"] = []
        return

    changed_ids = {candidate["id"] for candidate in changed}
    payload = _workspace_prompt(workspace, candidate_ids=changed_ids)
    data = await llm.json("workspace_assessment", [
        {"role": "system", "content": (
            "你是共享证据工作区评估器。仅根据当前事故的实际观测评估输入中发生变化的候选，不按投票数计分，不新增候选。"
            "未出现在输入中的候选沿用上一轮评分，不得输出其id。"
            "evidence是全局去重目录，候选通过证据id引用；目录观测可能按预算精简，不得索要已裁剪原文。"
            "分别考虑SUPPORTS和REFUTES；未观察到证据不构成反证。故障类型遵循以下定义："
            f"{FAULT_TYPE_GUIDELINES}\n{SYSTEM_LEVEL_GUIDELINES}\n{EVIDENCE_SCORING_GUIDELINES}"
            "逐候选给confidence（0到1）和一句话reason，理由与分数必须一致。只返回JSON："
            '{"scores":[{"candidate_id":"c1","confidence":0.0,"reason":"..."}]}。'
        )},
        {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
    ], max_tokens=4096, temperature=0.0, reasoning_effort="low")
    pending = {"candidates": changed}
    _apply_scores(pending, data.get("scores"), "assessment", tau=tau)
    workspace["assessment_constraints"] = pending["assessment_constraints"]
    for candidate in changed:
        cache[candidate["id"]] = {
            "fingerprint": fingerprints[candidate["id"]],
            "confidence": candidate["confidence"],
            "reason": candidate["assessment"]["reason"],
            "evidence": {ref["id"]: ref["relation"] for ref in candidate["evidence"]},
        }


def observations(workspace: dict) -> dict:
    return {
        f"e{index}": {"value": evidence["observation"]}
        for index, evidence in enumerate(workspace.get("evidence", []), 1)
    }


def _calibration_history_payload(item: dict) -> dict:
    return {
        "id": item["id"],
        "observations": [node["value"] for node in item.get("observed_evidence", {}).values()],
        "ground_truth": item["ground_truth"],
    }


def _calibration_history_fingerprint(payload: dict) -> str:
    serialized = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


async def calibrate_workspace(
    workspace: dict, history: list[dict], llm: TrackedLLM, *, tau: float = 1.0,
) -> None:
    """Reuse negative history reviews and recalibrate every candidate with low reasoning."""
    snapshot = copy.deepcopy(workspace)
    history_payloads = [_calibration_history_payload(item) for item in history]
    fingerprints = {
        payload["id"]: _calibration_history_fingerprint(payload) for payload in history_payloads
    }
    previous_reviews = workspace.get("calibration_review_cache", {})
    pending_history, reused_reviews = [], {}
    for item, payload in zip(history, history_payloads):
        cached = previous_reviews.get(item["id"], {})
        review = cached.get("review", {})
        if (cached.get("fingerprint") == fingerprints[item["id"]]
                and review.get("id") == item["id"] and review.get("applicable") is False):
            reused_reviews[item["id"]] = copy.deepcopy(review)
        else:
            pending_history.append(item)
    pending_ids = {item["id"] for item in pending_history}
    payload = {
        "workspace": _workspace_prompt(workspace),
        "history": [payload for payload in history_payloads if payload["id"] in pending_ids],
    }
    messages = [
        {"role": "system", "content": (
            "你是独立复核与历史校准器。先用当前证据复核候选，再判断历史症状和证据模式是否适用。"
            "workspace.evidence是全局去重目录，workspace.candidates通过证据id引用；目录观测可能按预算精简。"
            "历史根因不能替代本轮证据；无待审历史时仍独立复核。不得新增候选。"
            "history只包含本轮待审历史，已缓存的不适用结论由程序合并；对输入的每条历史和所有候选都恰好输出一次，"
            "不得输出未输入的历史id。"
            f"故障类型遵循以下定义：{FAULT_TYPE_GUIDELINES}\n{SYSTEM_LEVEL_GUIDELINES}\n{EVIDENCE_SCORING_GUIDELINES}"
            "理由承认无法区分时分数必须体现不确定性。"
            "只返回JSON："
            '{"history":[{"id":"历史id","applicable":false,"reason":"..."}],'
            '"scores":[{"candidate_id":"c1","confidence":0.0,"reason":"..."}]}。'
        )},
        {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
    ]
    initial_error = None
    for attempt in range(2):
        try:
            if attempt == 0:
                call_messages = messages
            else:
                call_messages = messages + [
                    {"role": "user", "content": (
                        f"上次校准输出未通过校验：{initial_error}。"
                        "请重新输出完整JSON，修复格式、字段名、候选id、历史id及必填字段；"
                        "不得新增候选或事实。scores中必须使用candidate_id、confidence和reason。"
                    )},
                ]
            data = await llm.json(
                "memory_calibration" if attempt == 0 else "memory_calibration:repair",
                call_messages, max_tokens=4096, temperature=0.0, reasoning_effort="low",
            )
            reviewed = data.get("history")
            if not isinstance(reviewed, list) or {item.get("id") for item in reviewed if isinstance(item, dict)} != pending_ids:
                raise ValueError("Calibration must review every pending history item exactly once")
            if len(reviewed) != len(pending_history) or any(type(item.get("applicable")) is not bool for item in reviewed):
                raise ValueError("Malformed history review")
            _apply_scores(workspace, data.get("scores"), "calibration", tau=tau, non_increasing=True)
            reviews = {**reused_reviews, **{item["id"]: item for item in reviewed}}
            full_review = [reviews[item["id"]] for item in history]
            review_cache = workspace.setdefault("calibration_review_cache", {})
            for item in history:
                review = reviews[item["id"]]
                if review["applicable"] is False:
                    review_cache[item["id"]] = {
                        "fingerprint": fingerprints[item["id"]], "review": copy.deepcopy(review),
                    }
                else:
                    review_cache.pop(item["id"], None)
            workspace["memory_calibration"] = {
                "history": full_review, "attempt": attempt + 1,
                "reused_history_ids": [item["id"] for item in history if item["id"] in reused_reviews],
                "reviewed_history_ids": [item["id"] for item in pending_history],
            }
            if initial_error is not None:
                workspace["memory_calibration"]["initial_error"] = initial_error
            return
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
            workspace.clear()
            workspace.update(copy.deepcopy(snapshot))
            if attempt == 0:
                initial_error = error
            else:
                workspace["memory_calibration"] = {
                    "method": "assessment_fallback", "history": [],
                    "initial_error": initial_error, "error": error,
                }


def _open_gaps(workspace: dict) -> list[dict]:
    return [
        {**gap, "candidate_id": candidate["id"], "candidate": {
            "component": candidate["component"], "system_level": candidate["system_level"],
            "fault_type": candidate["fault_type"],
        }}
        for candidate in workspace["candidates"] for gap in candidate["gaps"]
    ]


DEPENDENCY_TYPE_SIGNATURES = re.compile(
    r"FailedScheduling|didn't match Pod's node|0/\d+ nodes are available"
    r"|nodeSelector|kubernetes\.io/hostname\s*:\s*\S+"
    r"|referenc\w* (a )?(non-?existent|missing|unknown)",
    re.IGNORECASE,
)


def inject_type_review_gaps(workspace: dict, round_num: int) -> list[dict]:
    """Force a Misconfiguration-vs-Dependency review when evidence shows a missing reference target.

    Signatures like FailedScheduling/nodeSelector mismatch or "referencing non-existent"
    mean the configured target dependency does not exist; per the fault-type boundary rules
    that is a Dependency Problem even though a configuration field carries a legal value.
    The rule in the prompt alone is not reliably applied, so this injects a standing review
    gap (re-injected each round while the signature holds) that asks the next expert to
    explicitly compare the two types against the quoted evidence. No LLM cost.
    """
    registry = {item["id"]: item for item in workspace.get("evidence", [])}
    new_gaps = []
    for candidate in workspace["candidates"]:
        # Drop stale injected gaps that survived a merge for an untouched candidate.
        candidate["gaps"] = [
            gap for gap in candidate["gaps"]
            if not str(gap.get("id", "")).endswith(":g_type_review")
        ]
        if candidate["fault_type"] == "Dependency Problem":
            continue
        for ref in candidate["evidence"]:
            record = registry.get(ref["id"])
            if record is None or not DEPENDENCY_TYPE_SIGNATURES.search(_text(record["observation"])):
                continue
            source = record.get("source") or {}
            parameters = source.get("parameters") or {}
            args = [str(value) for value in parameters.values()]
            if not args:
                args = ["kubectl get pods -A -o wide | head -40"]
            gap = {
                "id": f"{candidate['id']}:g_type_review",
                "missing_observation": (
                    f"类型对照复核：证据 {ref['id']} 显示配置引用的目标依赖不存在或不可用"
                    f"（“{_text(record['observation'])[:200]}”）。按类型边界规则，需显式对比 "
                    f"Misconfiguration 与 Dependency Problem：引用该证据原文说明为何当前类型"
                    f"（{candidate['fault_type']}）成立或不成立；若确认引用目标缺失，"
                    f"fault_type 应变更为 Dependency Problem。"),
                "tool": source.get("tool", "exec_shell"),
                "args": args,
                "decision_impact": (
                    "若确认配置引用目标不存在，候选类型从当前类型切换为 Dependency Problem，"
                    "直接改变最终类型判定。"),
                "agents": list(candidate.get("agents", [])),
            }
            candidate["gaps"].append(gap)
            new_gaps.append({
                "candidate_id": candidate["id"], "evidence_id": ref["id"],
                "round": round_num, "current_fault_type": candidate["fault_type"],
            })
            break
    if new_gaps:
        workspace.setdefault("type_review_injections", []).extend(new_gaps)
    return new_gaps


async def stop_or_adjust(
    workspace: dict, team: list[Role], roles: list[Role], round_num: int,
    llm: TrackedLLM, config: ExperimentConfig, previous_top: dict | None, previous_streak: int,
    *, new_unique_evidence: int | None = None, expert_agreement: float | None = None,
) -> tuple[dict, list[Role], dict | None]:
    top = ranked(workspace)[0]
    same_top = previous_top is not None and candidate_key(top) == candidate_key(previous_top)
    confidence = top["confidence"]
    if (config.stop_rule == "threshold" and confidence >= config.tau
            and not config.force_rounds):
        return {"action": "stop", "reason": f"confidence {confidence:.3f} >= tau {config.tau}"}, team, None
    # O5: observable stop signals. Neither relies on the model's self-assessment.
    if config.observable_stop and round_num >= 2 and not config.force_rounds:
        if expert_agreement is not None and expert_agreement >= 0.999 and confidence is not None and confidence >= config.tau:
            return {
                "action": "stop", "observable_signal": "consensus_high_confidence",
                "reason": f"all active experts agree on top-1 and confidence {confidence:.3f} >= tau {config.tau}",
                "expert_agreement": expert_agreement, "new_unique_evidence": new_unique_evidence,
            }, team, None
        if new_unique_evidence == 0 and same_top:
            return {
                "action": "stop", "observable_signal": "no_new_evidence_same_top1",
                "reason": "round added no new unique evidence and top-1 unchanged; further rounds cannot change the answer",
                "expert_agreement": expert_agreement, "new_unique_evidence": new_unique_evidence,
            }, team, None
    if round_num >= config.max_rounds:
        return {"action": "stop", "forced": True, "reason": "round budget exhausted"}, team, None

    gaps = _open_gaps(workspace)
    estimate = {"p_close": 0.0, "delta_p": 0.0, "add_roles": [], "remove_roles": [],
                "focus_gap_id": None, "focus_owner": None, "review_candidate_ids": [],
                "reason": "no open gap"}
    if gaps:
        available = [{"role_id": role.id, "description": role.description} for role in roles]
        data = await llm.json("stop_adjust", [
            {"role": "system", "content": (
                "你是缺口驱动的Stop/Adjust决策器。估计下一轮补齐最高价值缺口的p_close和delta_p（均0到1），"
                "并从现有专家池选择能增加关键证据的add_roles、已无贡献的remove_roles。"
                "focus_owner是调整后团队中负责补齐焦点缺口的角色；若新增角色专为该缺口招募，应分配给新角色。"
                "在队所有专家下一轮都会用最新工作区重新取证评估，focus_owner只是焦点提示的投递对象。"
                "仅当候选存在矛盾证据需要追踪时，在review_candidate_ids中列出候选。"
                "不得创建角色。focus_gap_id和review_candidate_ids必须来自输入。只返回JSON："
                '{"p_close":0.0,"delta_p":0.0,"add_roles":[],"remove_roles":[],'
                '"focus_gap_id":"c1:g1","focus_owner":"role_id","review_candidate_ids":[],"reason":"..."}。'
            )},
            {"role": "user", "content": json.dumps({
                "workspace": _workspace_prompt(workspace, detail_ids={top["id"]}), "gaps": gaps,
                "current_team": [role.id for role in team], "available_roles": available,
                "max_team_size": config.max_team_size,
            }, ensure_ascii=False)},
        ], max_tokens=2048)
        estimate.update(data)
    probability(estimate["p_close"])
    probability(estimate["delta_p"])
    expected = estimate["p_close"] * estimate["delta_p"]
    actual = max(0.0, confidence - previous_top["confidence"]) if same_top and previous_top else None
    delta = 0.5 * actual + 0.5 * expected if actual is not None else expected
    low_gain = delta < config.epsilon
    streak = (previous_streak + 1 if same_top else 1) if low_gain else 0
    decision = {
        "action": "adjust", "delta_hat": delta, "expected_gain": expected,
        "actual_gain": actual, "same_top1": same_top, "low_gain_streak": streak,
        "reason": estimate.get("reason", ""),
    }
    if streak >= 2 and not config.force_rounds:
        decision.update(action="stop", reason="same top-1 with two consecutive low-gain rounds")
        return decision, team, None
    if config.force_rounds:
        decision["early_stop_suppressed"] = True

    by_id = {role.id: role for role in roles}
    add = estimate.get("add_roles") or []
    remove = estimate.get("remove_roles") or []
    if any(role_id not in by_id for role_id in add + remove):
        raise ValueError("Stop/Adjust selected an unknown role")
    added, skipped, truncated = [], [], []
    if config.dynamic_team:
        remaining_ids = [role.id for role in team if role.id not in remove]
        next_ids = remaining_ids[:config.max_team_size]
        truncated = remaining_ids[len(next_ids):]
        for role_id in add:
            if role_id in next_ids:
                continue
            if len(next_ids) >= config.max_team_size:
                skipped.append(role_id)
                continue
            next_ids.append(role_id)
            added.append(role_id)
        next_team = [by_id[role_id] for role_id in next_ids] or team[:config.max_team_size]
    else:
        next_ids = [role.id for role in team]
        next_team = team
    decision.update(
        requested_add_roles=add if config.dynamic_team else [],
        add_roles=added if config.dynamic_team else [],
        remove_roles=remove if config.dynamic_team else [],
        skipped_add_roles=skipped if config.dynamic_team else [],
        truncated_roles=truncated if config.dynamic_team else [],
        max_team_size=config.max_team_size,
    )
    review_candidate_ids = estimate.get("review_candidate_ids", [])
    candidate_ids = {candidate["id"] for candidate in workspace["candidates"]}
    if (not isinstance(review_candidate_ids, list)
            or any(not isinstance(item, str) or item not in candidate_ids for item in review_candidate_ids)):
        raise ValueError("Stop/Adjust selected an unknown review candidate")
    review_roles = list(dict.fromkeys(
        agent for candidate in workspace["candidates"] if candidate["id"] in review_candidate_ids
        for agent in candidate.get("agents", []) if agent in next_ids
    ))
    decision["review_candidate_ids"] = review_candidate_ids
    decision["review_roles"] = review_roles
    focus_id = estimate.get("focus_gap_id")
    if focus_id is not None and focus_id not in {gap["id"] for gap in gaps}:
        raise ValueError("Unknown focus gap")
    focus = next((gap for gap in gaps if gap["id"] == focus_id), gaps[0] if gaps else None)
    if focus is not None:
        owner = estimate.get("focus_owner")
        if owner not in next_ids and config.dynamic_team:
            owner = None
        if owner is None and config.dynamic_team and added:
            owner = added[0]
        if owner is None:
            owner = next((role for role in focus.get("agents", []) if role in next_ids), next_team[0].id)
        if owner not in next_ids:
            raise ValueError("Focus owner must belong to the adjusted team")
        focus["owner"] = owner
        decision["focus_owner"] = owner
    return decision, next_team, focus


async def adjudicate_root_cause(
    workspace: dict, scorecards: list[dict], history: list[dict], llm: TrackedLLM,
    *, tau: float = 0.8,
) -> tuple[dict, dict]:
    """Fuse complete expert category scores with verifiable evidence IDs."""
    if not workspace["candidates"] or not scorecards:
        raise ValueError("Adjudication requires workspace candidates and expert scorecards")
    namespace = workspace["candidates"][0]["component"]["namespace"]
    detail_ids = {
        candidate["id"] for candidate in workspace["candidates"]
        if (candidate.get("confidence") or 0.0) >= tau
        or any(ref["relation"] == "REFUTES" for ref in candidate["evidence"])
    }
    payload = {
        "workspace": _workspace_prompt(workspace, detail_ids=detail_ids),
        "expert_scorecards": scorecards,
        "history": [
            {
                "id": item["id"],
                "observations": [node["value"] for node in item.get("observed_evidence", {}).values()],
                "ground_truth": item["ground_truth"],
            }
            for item in history
        ],
    }
    data = await llm.json("root_cause_adjudication", [
        {"role": "system", "content": (
            "你是最终根因裁决器。每个专家已对全部system_level和fault_type独立评分。"
            "结合专家角色、完整评分、SUPPORTS/REFUTES证据引用、开放缺口和历史适用性进行证据感知融合。"
            "workspace.evidence是全局去重证据目录，候选通过evidence中的id引用目录；目录中的观测可能按预算精简。"
            "所有候选均保留在紧凑排名中，仅高分候选和含REFUTES的候选展开详细证据；未展开不等于候选被排除。"
            "不得简单平均或按多数票决定；直接根因机制优先于下游症状，历史根因不能替代当前证据。"
            "候选的fresh_agents是本轮仍活跃取证的专家；agents中不在fresh_agents里的专家沿用了其上一轮旧输出，"
            "旧输出不参与本轮共识计数，仅在无新证据冲突时作为保留意见参考。"
            "不得新增组件或事实。component必须来自输入；evidence_ids只能包含所选组件候选已经引用的证据ID，"
            "不得复制或改写观测原文，程序会验证ID归属。"
            "融合评分必须遵循以下标签语义定义，直接按根因机制归类，不沿用专家对标签的直觉理解：\n"
            f"{FAULT_TYPE_GUIDELINES}\n{SYSTEM_LEVEL_GUIDELINES}\n"
            "对全部系统层和故障类型给出0到1的独立融合分数，不要求总和为1；无证据类别保持低分。"
            f"system_level_scores必须恰好包含{json.dumps(SYSTEM_LEVELS)}；"
            f"fault_type_scores必须恰好包含{json.dumps(FAULT_TYPES)}。"
            '只返回JSON：{"component":{"namespace":"...","kind":"Deployment","name":"..."},'
            '"system_level_scores":{},"fault_type_scores":{},"evidence_ids":[],"reason":"..."}。'
        )},
        {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
    ], max_tokens=4096, temperature=0.0)
    required = {"component", "system_level_scores", "fault_type_scores", "evidence_ids", "reason"}
    if not isinstance(data, dict) or set(data) != required:
        raise ValueError(f"Adjudication fields must be exactly {sorted(required)}")
    component = data["component"]
    _validate_component(component, namespace)
    matching = [item for item in workspace["candidates"] if item["component"] == component]
    if not matching:
        raise ValueError("Adjudication selected an unknown component")
    system_scores = _category_score_map(data["system_level_scores"], SYSTEM_LEVELS, "system_level_scores")
    fault_scores = _category_score_map(data["fault_type_scores"], FAULT_TYPES, "fault_type_scores")
    if not isinstance(data["reason"], str) or not data["reason"].strip():
        raise ValueError("Adjudication reason must be nonempty")
    evidence_ids = data["evidence_ids"]
    if not isinstance(evidence_ids, list) or any(
        not isinstance(item, str) or not item.strip() for item in evidence_ids
    ):
        raise ValueError("evidence_ids must be an array of nonempty strings")
    if len(set(evidence_ids)) != len(evidence_ids):
        raise ValueError("Duplicate adjudication evidence ID")
    available = {ref["id"] for candidate in matching for ref in candidate["evidence"]}
    if any(item not in available for item in evidence_ids):
        raise ValueError("Adjudication evidence IDs must belong to the selected component")
    selected = set(evidence_ids)
    evidence, seen = [], set()
    for candidate in matching:
        for item in candidate_evidence(workspace, candidate, selected):
            identity = (item["id"], item["relation"])
            if identity not in seen:
                evidence.append(item)
                seen.add(identity)
    base = ranked({"candidates": matching})[0]
    system_level = max(SYSTEM_LEVELS, key=lambda label: system_scores[label])
    fault_type = max(FAULT_TYPES, key=lambda label: fault_scores[label])
    agents = list(dict.fromkeys(
        item["agent"] for item in scorecards if item["component"] == component
    )) or base["agents"]
    prediction = {
        "id": "adjudicated", "component": component,
        "system_level": system_level, "fault_type": fault_type,
        "confidence": system_scores[system_level] * fault_scores[fault_type],
        "agents": agents, "raw_scores": [], "evidence": evidence,
        "gaps": copy.deepcopy(base["gaps"]),
    }
    record = {
        "method": "evidence_aware_full_category_fusion", "reason": data["reason"],
        "evidence_ids": list(evidence_ids),
        "system_level_ranking": [
            {"label": label, "score": system_scores[label]}
            for label in sorted(SYSTEM_LEVELS, key=lambda label: -system_scores[label])
        ],
        "fault_type_ranking": [
            {"label": label, "score": fault_scores[label]}
            for label in sorted(FAULT_TYPES, key=lambda label: -fault_scores[label])
        ],
    }
    return prediction, record


BROADCAST_SCAN_COMMANDS = [
    "kubectl -n {ns} get pods -o wide",
    "kubectl -n {ns} get deploy -o wide",
    "kubectl -n {ns} get svc,endpoints",
    "kubectl -n {ns} get events --sort-by=.lastTimestamp",
    "kubectl -n {ns} get pvc",
    "kubectl get pv",
    "kubectl get nodes -o wide",
]


async def execute_seed_queries(
    cached_backend: CachedToolBackend, queries: list[tuple[str, dict]], *, prefix: str,
) -> dict:
    """Run coordinator-side read-only queries and wrap them as citable seed records."""
    seeds: dict[str, dict] = {}
    for index, (tool, parameters) in enumerate(queries, 1):
        source_id = f"{prefix}:q{index}"
        started = datetime.now(timezone.utc)
        try:
            execution = await cached_backend.execute_record(tool, parameters)
            raw_output, prompt_output = execution["output"], execution["prompt_output"]
            ok = _tool_output_ok(raw_output)
        except Exception as exc:
            raw_output = prompt_output = f"[ERROR] {type(exc).__name__}: {exc}"
            ok = False
        if not ok:
            continue
        seeds[source_id] = {
            "source": {"tool": tool, "parameters": parameters},
            "record_id": None, "output": raw_output, "prompt_output": prompt_output,
            "structured_summary": None, "ok": ok, "cache_hit": False,
            "original_chars": len(raw_output),
            "trimmed": len(raw_output) > len(prompt_output),
            "time_range": {"start": started.isoformat(), "end": datetime.now(timezone.utc).isoformat()},
        }
    return seeds


async def run_broadcast_scan(cached_backend: CachedToolBackend, namespace: str) -> dict:
    """O6: hypothesis-free baseline scan; runs regardless of the current belief state."""
    queries = [("exec_shell", {"command": command.format(ns=namespace)})
               for command in BROADCAST_SCAN_COMMANDS]
    return await execute_seed_queries(cached_backend, queries, prefix="scan")


def scan_signature_followups(seeds: dict, namespace: str) -> tuple[list[tuple[str, dict]], list[dict]]:
    """Rule-triggered directed forensics over hypothesis-free scan output (no LLM).

    Decisive evidence must not depend on whether an expert happens to sample the
    right first query, so these follow-up queries run deterministically at scan
    time. Coverage targets the native fault families:
    - Pending pods / FailedScheduling events -> scheduling events + nodeSelector
    - not-ready pods / BackOff events -> crash logs + last state
    - unbound PVC / FailedMount events -> provisioning events
    - empty endpoints -> svc describe
    - deployment desired replicas 0 -> replica spec evidence
    - Warning events -> object-specific describe/logs routing
    - service port map mismatch -> endpoints port vs declared containerPort
      (catches targetPort misconfiguration, whose symptoms live in client logs
      that the scan never sees; the port-map queries are unconditional and cheap,
      but a trigger is only recorded when an actual mismatch is found)

    The caller may run this twice, executing the returned queries in between:
    pass 1 requests the port-map tables, pass 2 parses them and only then fires
    `port_map_mismatch`. Commands already present in `seeds` are never re-issued,
    which keeps the second pass from duplicating pass-1 follow-ups.
    """
    outputs = {}
    for record in seeds.values():
        command = (record.get("source", {}).get("parameters") or {}).get("command", "")
        outputs[command] = record.get("output", "")
    queries: list[tuple[str, dict]] = []
    triggers: list[dict] = []
    added: set[str] = set()

    def add(rule: str, command: str, detail: str, record: bool = True):
        if command in added or command in outputs:
            return
        added.add(command)
        queries.append(("exec_shell", {"command": command}))
        if record:
            triggers.append({"rule": rule, "command": command, "detail": detail})

    def describe_events(obj: str, rule: str, detail: str, tail: int = 40):
        add(rule, f"kubectl -n {namespace} describe {obj} | sed -n '/Events:/,$p' | head -{tail}", detail)

    def pod_logs(pod: str, rule: str, detail: str):
        add(rule,
            f"kubectl -n {namespace} logs {pod} --previous --tail=50 2>/dev/null"
            f" || kubectl -n {namespace} logs {pod} --tail=50", detail)

    NODESELECTOR_CMD = (
        f"kubectl -n {namespace} get deploy -o custom-columns=NAME:.metadata.name,"
        f"NODESELECTOR:.spec.template.spec.nodeSelector"
    )

    pods = outputs.get(f"kubectl -n {namespace} get pods -o wide", "")
    for line in pods.splitlines()[1:]:
        fields = line.split()
        if len(fields) < 3:
            continue
        name, status = fields[0], fields[2]
        restarts = fields[3] if len(fields) > 3 else "0"
        if status == "Pending":
            describe_events(f"pod {name}", "pending_pod",
                            f"pod {name} is Pending; scheduling events and node constraints are decisive")
            add("pending_pod", NODESELECTOR_CMD,
                f"pod {name} is Pending; compare nodeSelector against cluster nodes")
        elif status not in {"Running", "Completed", "Succeeded"}:
            pod_logs(name, "pod_not_ready",
                     f"pod {name} status {status}; container logs distinguish crash causes")
            add("pod_not_ready",
                f"kubectl -n {namespace} describe pod {name} | sed -n '/Last State:/,/Events:/p' | head -30",
                f"pod {name} status {status}; last state and exit code identify the failure mode")
        elif restarts.isdigit() and int(restarts) > 0:
            pod_logs(name, "pod_restarts",
                     f"pod {name} restarted {restarts} times; previous logs may hold the root cause")

    deploys = outputs.get(f"kubectl -n {namespace} get deploy -o wide", "")
    for line in deploys.splitlines()[1:]:
        fields = line.split()
        if len(fields) >= 2 and fields[1] == "0/0":
            add("zero_replicas",
                f"kubectl -n {namespace} get deploy {fields[0]} -o jsonpath='{{.spec.replicas}} {{.metadata.name}}'",
                f"deployment {fields[0]} READY 0/0; desired replicas decide scale-to-zero vs failed scheduling")
            describe_events(f"deploy {fields[0]}", "zero_replicas",
                            f"deployment {fields[0]} READY 0/0; scaling events show who set replicas")

    pvc = outputs.get(f"kubectl -n {namespace} get pvc", "")
    for line in pvc.splitlines()[1:]:
        fields = line.split()
        if len(fields) >= 2 and fields[1] != "Bound":
            describe_events(f"pvc {fields[0]}", "pvc_unbound",
                            f"pvc {fields[0]} status {fields[1]}; provisioning events show whether the storage target is missing", tail=30)

    svc_ep = outputs.get(f"kubectl -n {namespace} get svc,endpoints", "")
    for line in svc_ep.splitlines():
        fields = line.split()
        if len(fields) >= 2 and fields[0].startswith("endpoints/") and fields[-1] == "<none>":
            service = fields[0].split("/", 1)[1]
            add("empty_endpoints",
                f"kubectl -n {namespace} describe svc {service} | head -40",
                f"endpoints/{service} is <none>; selector/port mapping versus pod labels is decisive")

    # Generic event-driven routing: Warning reasons map to object-level follow-ups,
    # catching signatures the pod/PVC/endpoints tables miss (e.g. auth sidecars,
    # mount failures, probe failures on Running pods).
    events = outputs.get(f"kubectl -n {namespace} get events --sort-by=.lastTimestamp", "")
    seen_objects: set[str] = set()
    for line in events.splitlines():
        fields = line.split()
        if "Warning" not in fields:
            continue
        marker = fields.index("Warning")
        if len(fields) <= marker + 2:
            continue
        reason, obj = fields[marker + 1], fields[marker + 2]
        if obj in seen_objects:
            continue
        seen_objects.add(obj)
        if reason == "FailedScheduling":
            describe_events(f"{obj}", "event_failed_scheduling",
                            f"Warning FailedScheduling on {obj}; scheduling constraints are decisive")
            add("event_failed_scheduling", NODESELECTOR_CMD,
                f"FailedScheduling on {obj}; compare nodeSelector against cluster nodes")
        elif reason in {"FailedMount", "FailedAttachVolume"}:
            describe_events(f"{obj}", "event_failed_mount",
                            f"Warning {reason} on {obj}; volume/PV target state is decisive", tail=30)
        elif reason in {"BackOff", "Unhealthy", "Failed", "ErrImagePull", "ImagePullBackOff"}:
            describe_events(f"{obj}", "event_warning",
                            f"Warning {reason} on {obj}; object events identify the failure mode", tail=30)
            if obj.startswith("pod/"):
                pod_logs(obj.split("/", 1)[1], "event_warning",
                         f"Warning {reason} on {obj}; container logs hold the failure detail")

    # Port-map cross-check: targetPort misconfiguration keeps pods Running and
    # endpoints populated, so nothing above fires; its symptoms (connection
    # refused) only appear in client logs the scan never reads. The three
    # mapping tables are unconditional and silent; a trigger is recorded only
    # when the resolved endpoint port matches none of the declared container
    # ports of the same-named deployment.
    SVC_PORTS_CMD = (
        f"kubectl -n {namespace} get svc -o custom-columns="
        f"NAME:.metadata.name,PORT:.spec.ports[*].port,TARGET:.spec.ports[*].targetPort --no-headers"
    )
    EP_PORTS_CMD = (
        f"kubectl -n {namespace} get endpoints -o custom-columns="
        f"NAME:.metadata.name,PORTS:.subsets[*].ports[*].port"
    )
    DEPLOY_PORTS_CMD = (
        f"kubectl -n {namespace} get deploy -o custom-columns="
        f"NAME:.metadata.name,CPORT:.spec.template.spec.containers[*].ports[*].containerPort"
    )
    svc_rows = outputs.get(SVC_PORTS_CMD)
    ep_rows = outputs.get(EP_PORTS_CMD)
    deploy_rows = outputs.get(DEPLOY_PORTS_CMD)
    if svc_rows is None or ep_rows is None or deploy_rows is None:
        add("port_map_scan", SVC_PORTS_CMD, "service port map for targetPort cross-check", record=False)
        add("port_map_scan", EP_PORTS_CMD, "resolved endpoint ports for targetPort cross-check", record=False)
        add("port_map_scan", DEPLOY_PORTS_CMD, "declared container ports for targetPort cross-check", record=False)
    else:
        def _ports(row: str) -> set[int]:
            ports = set()
            for token in row.split():
                for piece in token.split(","):
                    if piece.isdigit():
                        ports.add(int(piece))
            return ports

        def _table(text: str) -> dict[str, set[int]]:
            rows = {}
            for line in text.splitlines():
                fields = line.split(None, 1)
                if len(fields) == 2 and "<none>" not in fields[1]:
                    rows[fields[0]] = _ports(fields[1])
            return rows

        endpoints_ports = _table(ep_rows)
        container_ports = _table(deploy_rows)
        for line in svc_rows.splitlines():
            fields = line.split(None, 1)
            if len(fields) < 2:
                continue
            service = fields[0]
            resolved = endpoints_ports.get(service, set())
            declared = container_ports.get(service, set())
            if not resolved or not declared:
                continue
            if not (resolved & declared):
                command = (
                    f"kubectl -n {namespace} get svc {service} -o jsonpath='{{.spec.ports}}'; "
                    f"kubectl -n {namespace} get endpoints {service} -o jsonpath='{{.subsets}}'")
                before = len(triggers)
                add("port_map_mismatch", command,
                    f"service {service} endpoints resolve to port(s) {sorted(resolved)} but deployment "
                    f"{service} declares containerPort(s) {sorted(declared)}; targetPort misconfiguration "
                    f"signature (connection refused with Running pods)")
                if len(triggers) > before:
                    triggers[-1]["matched_ports"] = {
                        "service": service,
                        "endpoint_ports": sorted(resolved), "container_ports": sorted(declared)}
    return queries, triggers


async def propose_discriminators(workspace: dict, backend, llm: TrackedLLM) -> dict:
    """O2: ask for observations that discriminate between the top-2 candidates."""
    top2 = ranked(workspace)[:2]
    if len(top2) < 2:
        return {"queries": [], "reason": "fewer than two competing candidates"}
    payload = {
        "candidates": [
            {
                "id": candidate["id"], "component": candidate["component"],
                "system_level": candidate["system_level"], "fault_type": candidate["fault_type"],
                "confidence": candidate.get("confidence"),
                "evidence": candidate_evidence(workspace, candidate),
                "gaps": candidate["gaps"],
            }
            for candidate in top2
        ],
    }
    data = await llm.json("discriminator_proposal", [
        {"role": "system", "content": (
            "你是判别式取证设计器。输入是两个竞争候选及其证据。不许打分、不许裁决，"
            "只设计最多3个能把二者区分开的只读观测查询：每个查询的两种可能结果应分别支持不同候选。"
            "tool必须是已注册工具，args按工具签名顺序填字符串。只返回JSON："
            '{"queries":[{"tool":"exec_shell","args":["只读命令"],"distinguishes":["c1","c2"],'
            '"expected_if":{"c1":"若c1成立应看到什么","c2":"若c2成立应看到什么"}}]}。'
        )},
        {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
    ], max_tokens=2048, temperature=0.0)
    valid = []
    for query in (data.get("queries") or [])[:3]:
        try:
            if not isinstance(query, dict) or not isinstance(query.get("tool"), str):
                continue
            args = query.get("args")
            if not isinstance(args, list) or any(not isinstance(arg, str) for arg in args):
                continue
            parameters = backend.parameters_from_args(query["tool"], args)
            valid.append({"tool": query["tool"], "parameters": parameters,
                          "distinguishes": query.get("distinguishes"),
                          "expected_if": query.get("expected_if")})
        except Exception:
            continue
    return {
        "queries": valid,
        "competing_candidates": [candidate["id"] for candidate in top2],
    }


def channel_owner_for_tool(roles: list[Role], tool: str) -> Role | None:
    """Route a gap/discriminator query to the channel expert owning that tool."""
    return next((role for role in roles if role.tools and tool in role.tools), None)


def expert_top1_agreement(outputs: dict, workspace: dict) -> dict:
    """O4: fraction of fresh expert outputs whose own top-1 matches the workspace top-1."""
    if not workspace["candidates"]:
        return {"agree": 0, "total": 0, "rate": None}
    workspace_top = candidate_key(ranked(workspace)[0])
    agree, total = 0, 0
    for output in outputs.values():
        if output.get("reused"):
            continue
        scored = [c for c in output["candidates"] if c.get("confidence") is not None]
        if not scored:
            continue
        own_top = max(scored, key=lambda c: c["confidence"])
        total += 1
        agree += int(candidate_key(own_top) == workspace_top)
    return {"agree": agree, "total": total, "rate": (agree / total) if total else None}


CROSS_EXAMINATION_STANCE = (
    "本轮为定向交叉验证：专家之间对同一组件的标签判断存在分歧，分歧组件见工作区。"
    "你必须优先取证以对分歧候选给出REFUTES（可自行调用工具，也可逐字引用工作区ev_*目录条目）；"
    "若确实找不到反证，必须明确认输，即显著降低自己候选的置信度或类别分数。"
    "禁止在无新证据的情况下原样维持原判，也禁止无证据附和他方结论。"
)


def scorecard_disagreement(category_scores: list[dict]) -> dict:
    """C3: rule-based label-disagreement detection over full scorecards (no LLM)."""
    by_component: dict[tuple, dict[str, tuple]] = {}
    for card in category_scores:
        component = card["component"]
        key = (component.get("namespace"), component["kind"], component["name"])
        label = (
            max(SYSTEM_LEVELS, key=lambda name: card["system_level_scores"][name]),
            max(FAULT_TYPES, key=lambda name: card["fault_type_scores"][name]),
        )
        by_component.setdefault(key, {})[card["agent"]] = label
    disagreed = []
    for key in sorted(by_component, key=lambda item: tuple(str(v) for v in item)):
        positions = by_component[key]
        if len(positions) >= 2 and len(set(positions.values())) >= 2:
            disagreed.append({
                "component": {"namespace": key[0], "kind": key[1], "name": key[2]},
                "positions": {
                    agent: {"system_level": label[0], "fault_type": label[1]}
                    for agent, label in sorted(positions.items())
                },
            })
    multi = sum(1 for positions in by_component.values() if len(positions) >= 2)
    return {
        "components_scored_by_multiple": multi,
        "disagreed_components": disagreed,
        "rate": (len(disagreed) / multi) if multi else None,
    }


async def diagnose(
    task: str, namespace: str, backend, roles: list[Role], llm: TrackedLLM,
    config: ExperimentConfig, memory: MemoryStore | None = None,
    *, context: dict | None = None, services: dict | None = None,
    root_cause_count: int = 1, round_callback=None,
) -> dict:
    """单故障保持 top-1；双故障真值场景不向 Agent 透露根因数量。"""
    if root_cause_count not in {1, 2}:
        raise ValueError("root_cause_count 当前只支持 1 或 2")
    if root_cause_count == 2:
        from .multi_root import workspace_root_causes

        task += (
            "\n\n本场景可能存在一个或多个相互独立的故障，具体数量未知。请根据实际证据决定最终根因数量；"
            "可以只报告一个，也可以报告多个指向不同组件的根因。不得为凑数量输出证据不足的候选，"
            "不得把独立故障合并成一个，也不得用下游症状替代直接根因。"
        )
    memory = memory if config.use_memory else None
    context = context or {"namespace": namespace, "symptom": task}
    services = services or {}
    now = datetime.now(timezone.utc).isoformat()
    history = memory.retrieve(context=context, services=services, before=now) if memory else []
    cached_backend = CachedToolBackend(
        backend, config.tool_output_chars, enabled=config.tool_optimization,
    )
    scan_seeds: dict = {}
    scan_followup_triggers: list[dict] = []
    if config.broadcast_scan:
        scan_seeds = await run_broadcast_scan(cached_backend, namespace)
        if config.scan_signature_rules:
            # Two passes: rules may react to their own follow-up output (port-map
            # tables are fetched in pass 1 and only parsed for mismatches in pass 2).
            for _ in range(2):
                followup_queries, triggers = scan_signature_followups(scan_seeds, namespace)
                scan_followup_triggers.extend(triggers)
                if not followup_queries:
                    break
                scan_seeds.update(await execute_seed_queries(
                    cached_backend, followup_queries, prefix="scanfx",
                ))
    if config.channel_experts:
        # O1/O7: round 1 broadcasts to every channel expert whose tools exist here.
        available = set(getattr(backend, "actions", {}) or {}) or None
        team = [
            role for role in roles
            if role.tools is None or available is None or set(role.tools) & available
        ]
        if not team:
            raise ValueError("No channel expert has tools available in this environment")
        selection = {
            "method": "channel_broadcast",
            "roles": [role.id for role in team],
            "dropped_channels": [role.id for role in roles if role not in team],
        }
    else:
        team, selection = await select_team(roles, task, history, llm, config)
    broadcast_team = list(team)
    allowed_tools_by_role = (
        {role.id: set(role.tools) for role in roles if role.tools}
        if config.channel_experts else None
    )
    extra_seeds: dict = {}
    discriminative_used = False
    discriminative_record = None
    rounds, previous_workspace, previous_top, focus_gap = [], None, None, None
    previous_outputs, previous_team_ids = {}, set()
    review_roles, review_candidate_ids = set(), []
    low_gain_streak = 0
    stance_notes: dict[str, str] | None = None
    for round_num in range(1, config.max_rounds + 1):
        current_team_ids = {role.id for role in team}
        team_adjusted = round_num > 1 and current_team_ids != previous_team_ids
        activation_reasons: dict[str, list[str]] = {}
        for role in team:
            # Every in-team expert re-collects and re-judges each round with the latest
            # workspace; a focus gap is only a prompt hint, never an excuse to let the
            # anchoring expert grade its own homework alone.
            reasons = []
            if round_num == 1:
                reasons.append("first_round")
            elif team_adjusted:
                reasons.append("team_adjustment")
            else:
                if focus_gap and focus_gap.get("owner") == role.id:
                    reasons.append("focus_owner")
                if role.id in review_roles:
                    reasons.append("candidate_review")
                if role.id not in previous_outputs:
                    reasons.append("missing_previous_output")
                if not reasons:
                    reasons.append("full_team_refresh")
            activation_reasons[role.id] = reasons
        outputs, errors, tool_calls, tool_stats = await collect_evidence(
            team, task, namespace, backend, llm, config, previous_workspace, focus_gap,
            full_category_scores=config.adjudication, cached_backend=cached_backend,
            previous_outputs=previous_outputs, active_role_ids=set(activation_reasons),
            allowed_tools_by_role=allowed_tools_by_role,
            seed_records={**scan_seeds, **extra_seeds} or None,
            stance_notes=stance_notes,
        )
        stance_notes = None
        tool_stats["activation"] = {
            "team_adjusted": team_adjusted, "reasons": activation_reasons,
            "review_candidate_ids": review_candidate_ids,
        }
        previous_outputs, previous_team_ids = outputs, current_team_ids
        previous_evidence_ids = (
            {item["id"] for item in previous_workspace.get("evidence", [])}
            if previous_workspace else set()
        )
        if not any(output["candidates"] for output in outputs.values()):
            raise ValueError(
                "No valid expert candidates: "
                + json.dumps(errors, ensure_ascii=False)
            )
        current = build_workspace(outputs)
        workspace = merge_workspace(
            previous_workspace, current,
            evidence_budget_chars=config.evidence_budget_chars,
            evidence_item_chars=config.evidence_item_chars,
        )
        type_review_gaps = inject_type_review_gaps(workspace, round_num)
        await assess_workspace(workspace, llm, tau=config.tau)
        new_unique_evidence = sum(
            1 for item in workspace.get("evidence", []) if item["id"] not in previous_evidence_ids
        )
        agreement = expert_top1_agreement(outputs, workspace)
        scorecards = category_scorecards(outputs)
        disagreement_info = scorecard_disagreement(scorecards)
        now = datetime.now(timezone.utc).isoformat()
        history = memory.retrieve(
            context=context, services=services, before=now, observations=observations(workspace),
        ) if memory else []
        if config.calibration and history:
            await calibrate_workspace(workspace, history, llm, tau=config.tau)
        else:
            workspace["memory_calibration"] = {
                "method": "disabled",
                "reason": "no_history" if config.calibration else "calibration_disabled",
            }
        round_record = {
            "round": round_num, "team": [role.id for role in team], "errors": errors,
            "answer": copy.deepcopy(ranked(workspace)[0]),
            "root_cause_answers": (
                workspace_root_causes(workspace, min_confidence=config.tau)
                if root_cause_count == 2 else []
            ),
            "discarded_candidates": {
                role: output["discarded_candidates"] for role, output in outputs.items()
                if output["discarded_candidates"]
            },
            "discarded_evidence": {
                role: output["discarded_evidence"] for role, output in outputs.items()
                if output["discarded_evidence"]
            },
            "repairs": {
                role: output["repair"] for role, output in outputs.items() if output["repair"]
            },
            "tool_calls": tool_calls, "tool_stats": tool_stats,
            "category_scores": scorecards,
            "workspace": workspace, "decision": None,
            "history_ids": [item["id"] for item in history],
            "type_review_gaps": type_review_gaps,
            "collaboration": {
                "new_unique_evidence": new_unique_evidence,
                "expert_top1_agreement": agreement,
                "fresh_roles": sorted(
                    role_id for role_id, output in outputs.items() if not output.get("reused")
                ),
                "reused_roles": sorted(
                    role_id for role_id, output in outputs.items() if output.get("reused")
                ),
                "fresh_ratio": (
                    sum(1 for output in outputs.values() if not output.get("reused")) / len(outputs)
                    if outputs else None
                ),
                "scorecard_disagreement": disagreement_info,
                "seed_evidence_ids": sorted({**scan_seeds, **extra_seeds}),
            },
        }
        try:
            decision, next_team, next_gap = await stop_or_adjust(
                workspace, team, roles, round_num, llm, config, previous_top, low_gain_streak,
                new_unique_evidence=new_unique_evidence, expert_agreement=agreement["rate"],
            )
        except Exception as exc:
            round_record["decision"] = {
                "action": "error", "reason": "Stop/Adjust failed",
                "error": f"{type(exc).__name__}: {exc}",
            }
            rounds.append(round_record)
            if round_callback:
                round_callback(copy.deepcopy(rounds[-1]))
            raise
        round_record["decision"] = decision
        # O2: a non-forced stop with unresolved competition triggers one round of
        # discriminating evidence collection instead of stopping.
        if (config.discriminative_review and not discriminative_used
                and decision["action"] == "stop" and not decision.get("forced")
                and round_num < config.max_rounds and len(workspace["candidates"]) >= 2):
            top2 = ranked(workspace)[:2]
            confidences = [candidate.get("confidence") for candidate in top2]
            margin = (
                confidences[0] - confidences[1]
                if all(value is not None for value in confidences) else None
            )
            disagreement = agreement["rate"] is not None and agreement["rate"] < 0.999
            if (margin is not None and margin < 0.2) or disagreement:
                proposal = await propose_discriminators(workspace, backend, llm)
                if proposal["queries"]:
                    disc_seeds = await execute_seed_queries(
                        cached_backend,
                        [(query["tool"], query["parameters"]) for query in proposal["queries"]],
                        prefix="disc",
                    )
                    extra_seeds.update(disc_seeds)
                    discriminative_used = True
                    discriminative_record = {
                        **proposal, "executed_seed_ids": sorted(disc_seeds),
                        "trigger": {"margin": margin, "expert_disagreement": disagreement},
                        "after_round": round_num,
                    }
                    decision.update(
                        action="adjust", discriminative_review=True,
                        reason=f"discriminative review overrode stop: {decision.get('reason')}",
                    )
                    next_team, next_gap = list(broadcast_team), None
        # C3: rule-detected label disagreement triggers one directed cross-examination
        # round (REFUTES or explicit concession), even when Stop/Adjust voted to continue.
        if (config.discriminative_review and not discriminative_used
                and disagreement_info["disagreed_components"]
                and round_num < config.max_rounds and not decision.get("forced")):
            pool = {role.id: role for role in roles}
            opponents = [
                agent for agent in sorted({
                    agent for item in disagreement_info["disagreed_components"]
                    for agent in item["positions"]
                }) if agent in pool
            ]
            if len(opponents) >= 2:
                discriminative_used = True
                discriminative_record = {
                    "trigger": "scorecard_disagreement",
                    "disagreement": disagreement_info,
                    "opponents": opponents,
                    "after_round": round_num,
                }
                decision.update(
                    action="adjust", disagreement_review=True,
                    reason=(
                        f"directed cross-examination over "
                        f"{len(disagreement_info['disagreed_components'])} disagreed components; "
                        f"prior: {decision.get('reason')}"
                    ),
                )
                next_team, next_gap = [pool[agent] for agent in opponents], None
                stance_notes = {agent: CROSS_EXAMINATION_STANCE for agent in opponents}
        # D1: gap-gated re-selection. Every open gap is routed to the channel owning its
        # tool; removed channels re-enter when a new gap needs their evidence type.
        if (config.channel_experts and decision["action"] == "adjust"
                and not decision.get("discriminative_review")
                and not decision.get("disagreement_review")):
            gaps_now = _open_gaps(workspace)
            if next_gap is not None:
                focus_owner = channel_owner_for_tool(roles, next_gap.get("tool"))
                if focus_owner is not None:
                    next_gap["owner"] = focus_owner.id
                    decision["focus_owner"] = focus_owner.id
            focus_owner_id = next_gap.get("owner") if next_gap else None
            needed: list[Role] = []
            for gap in gaps_now:
                owner = channel_owner_for_tool(roles, gap.get("tool"))
                if owner is not None and owner not in needed:
                    needed.append(owner)
            if needed:
                needed.sort(key=lambda role: role.id != focus_owner_id)
                reentered = [role.id for role in needed if role not in team]
                next_team = needed[: config.max_team_size]
                decision["channel_routed"] = True
                decision["gap_gated_team"] = [role.id for role in next_team]
                if reentered:
                    decision["reentered_roles"] = reentered
        rounds.append(round_record)
        if round_callback:
            round_callback(copy.deepcopy(rounds[-1]))
        previous_top = ranked(workspace)[0]
        # D2: a team change earns one observation round; the low-gain streak restarts
        # so a newly routed/re-entered expert is not stopped out by inherited history.
        team_will_change = {role.id for role in next_team} != current_team_ids
        if team_will_change and decision["action"] != "stop":
            low_gain_streak = 0
            decision["streak_reset"] = "team_adjusted_observation_window"
        else:
            low_gain_streak = decision.get("low_gain_streak", 0)
        if decision["action"] == "stop":
            break
        review_roles = set(decision.get("review_roles", []))
        review_candidate_ids = decision.get("review_candidate_ids", [])
        team, previous_workspace, focus_gap = next_team, workspace, next_gap
    final = rounds[-1]["workspace"]
    prediction = ranked(final)[0]
    adjudication = {"method": "disabled"}
    if root_cause_count == 2:
        from .multi_root import adjudicate_root_causes, workspace_root_causes

        root_causes = None
        if config.adjudication:
            try:
                root_causes, adjudication = await adjudicate_root_causes(
                    final, rounds[-1]["category_scores"], history, llm, tau=config.tau,
                )
            except Exception as exc:
                adjudication = {
                    "method": "workspace_fallback",
                    "error": f"{type(exc).__name__}: {exc}",
                }
        else:
            adjudication = {
                "method": "workspace_confidence_threshold",
                "reason": "adjudication_disabled", "min_confidence": config.tau,
                "root_count_known_to_agent": False,
            }
        if root_causes is None:
            root_causes = workspace_root_causes(final, min_confidence=config.tau)
        prediction = root_causes[0]  # 仅用于兼容既有轨迹字段，正式输出使用 root_causes。
    elif config.adjudication:
        try:
            prediction, adjudication = await adjudicate_root_cause(
                final, rounds[-1]["category_scores"], history, llm, tau=config.tau,
            )
        except Exception as exc:
            adjudication = {
                "method": "workspace_fallback",
                "error": f"{type(exc).__name__}: {exc}",
            }
    result = {
        "prediction": prediction, "workspace": final, "rounds": rounds,
        "team_selection": selection, "adjudication": adjudication,
        "tool_records": cached_backend.record_snapshot(),
        "discriminative_review": discriminative_record,
        "scan_evidence_ids": sorted(scan_seeds),
        "scan_followup_triggers": scan_followup_triggers,
    }
    if root_cause_count == 2:
        result["root_causes"] = root_causes
    return result


VANILLA_TEAM_SIZE = 3


def aggregate_vanilla(workspace: dict) -> None:
    """One top-1 vote per expert per round; deterministic candidate-ID ties."""
    if not workspace["candidates"]:
        raise ValueError("No valid expert candidates")

    # An expert may propose several candidates, but contributes only one ballot.
    # Candidates are visited by stable ID so equal-confidence choices are deterministic.
    ballots: dict[str, dict] = {}
    for candidate in sorted(workspace["candidates"], key=lambda item: item["id"]):
        for score in candidate["raw_scores"]:
            agent = score["agent"]
            previous = ballots.get(agent)
            if previous is None or score["confidence"] > previous["confidence"]:
                ballots[agent] = {"candidate": candidate, "confidence": score["confidence"]}
    if not ballots:
        raise ValueError("Vanilla MAS requires at least one expert ballot")

    total_votes = len(ballots)
    for candidate in workspace["candidates"]:
        votes = [
            {"agent": agent, "confidence": ballot["confidence"]}
            for agent, ballot in ballots.items() if ballot["candidate"] is candidate
        ]
        vote_count = len(votes)
        candidate["confidence"] = vote_count / total_votes
        candidate["aggregation"] = {
            "method": "majority_vote",
            "expert_votes": vote_count,
            "total_expert_votes": total_votes,
            "vote_share": candidate["confidence"],
            "mean_vote_confidence": (
                sum(item["confidence"] for item in votes) / vote_count if votes else None
            ),
        }
    workspace["vote_aggregation"] = {
        "method": "per_round_majority_vote",
        "valid_votes": total_votes,
        "ballots": [
            {"agent": agent, "candidate_id": ballot["candidate"]["id"],
             "confidence": ballot["confidence"]}
            for agent, ballot in sorted(ballots.items())
        ],
        "winner_candidate_id": ranked(workspace)[0]["id"],
        "tie_break": "candidate_id",
    }


async def select_vanilla_team(
    roles: list[Role], task: str, namespace: str, llm: TrackedLLM,
) -> tuple[list[Role], dict]:
    """Select exactly three experts once per case, without history or catalog-order fallback."""
    catalog = [{"role_id": role.id, "description": role.description} for role in roles]
    messages = [
        {"role": "system", "content": (
            "你是多智能体故障诊断基线的组队器。仅在当前诊断案例开始时选择一次专家。"
            "根据任务描述和专家池，选择恰好3个最适合本案的角色；不要按目录顺序选择，不使用历史根因。"
            "选定后这三位专家将在所有诊断轮次中保持不变。只返回JSON："
            '{"roles":["role_id_1","role_id_2","role_id_3"]}。'
        )},
        {"role": "user", "content": json.dumps(
            {"task": task, "namespace": namespace, "expert_pool": catalog}, ensure_ascii=False,
        )},
    ]
    data = await llm.json("vanilla_team_selection", messages, max_tokens=512)
    picked = data.get("roles") if isinstance(data, dict) else None
    by_id = {role.id: role for role in roles}
    if (
        not isinstance(picked, list) or len(picked) != VANILLA_TEAM_SIZE
        or len(set(picked)) != VANILLA_TEAM_SIZE
        or any(not isinstance(role_id, str) or role_id not in by_id for role_id in picked)
    ):
        raise ValueError("vanilla_mas team selection requires exactly three unique expert-pool role IDs")
    return [by_id[role_id] for role_id in picked], {
        "method": "llm_once_per_case", "roles": picked, "team_size": VANILLA_TEAM_SIZE,
    }


async def diagnose_vanilla(
    task: str, namespace: str, backend, roles: list[Role], llm: TrackedLLM,
    config: ExperimentConfig, *, round_callback=None,
) -> dict:
    """Vanilla MAS: one LLM-selected three-expert team, fixed rounds and per-round voting."""
    if len(roles) < VANILLA_TEAM_SIZE:
        raise ValueError("vanilla_mas requires at least three experts in the catalog")
    team, selection = await select_vanilla_team(roles, task, namespace, llm)
    rounds = []
    cached_backend = CachedToolBackend(
        backend, config.tool_output_chars, enabled=config.tool_optimization,
    )
    for round_num in range(1, config.max_rounds + 1):
        outputs, errors, tool_calls, tool_stats = await collect_evidence(
            team, task, namespace, backend, llm, config,
            previous_workspace=None, focus_gap=None, cached_backend=cached_backend,
        )
        workspace = build_workspace(outputs)
        aggregate_vanilla(workspace)
        final = round_num == config.max_rounds
        rounds.append({
            "round": round_num, "team": [role.id for role in team], "errors": errors,
            "answer": copy.deepcopy(ranked(workspace)[0]), "root_cause_answers": [],
            "discarded_candidates": {
                role: output["discarded_candidates"] for role, output in outputs.items()
                if output["discarded_candidates"]
            },
            "discarded_evidence": {
                role: output["discarded_evidence"] for role, output in outputs.items()
                if output["discarded_evidence"]
            },
            "repairs": {
                role: output["repair"] for role, output in outputs.items() if output["repair"]
            },
            "tool_calls": tool_calls, "tool_stats": tool_stats, "workspace": workspace,
            "decision": {
                "action": "stop" if final else "continue",
                "reason": "vanilla_mas LLM-selected team held fixed with per-round majority vote",
                "forced": final,
            },
            "history_ids": [],
        })
        if round_callback:
            round_callback(copy.deepcopy(rounds[-1]))
    final = rounds[-1]["workspace"]
    return {
        "prediction": ranked(final)[0], "workspace": final, "rounds": rounds,
        "team_selection": selection,
        "tool_records": cached_backend.record_snapshot(),
    }
