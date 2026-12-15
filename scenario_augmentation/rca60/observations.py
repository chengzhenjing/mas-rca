"""RCA60-only live observations; legacy episode observation semantics are unchanged."""

from __future__ import annotations

from dataclasses import replace
import json
import os
from urllib.parse import urlsplit

from scenario_augmentation.dynamic_single.observations import ObservationBackend, scoped_roles as base_scoped_roles

from .case_profile import MATCHED_BRANCH, active_profile
from .design import PROTOCOL

CALL_CHAIN = "inspect_call_chain"
REMOVED_NATIVE_TOOLS = {"get_traces", "read_traces", "get_metrics", "read_metrics"}
TELEMETRY_GAP_BRIEF = "遥测缺失：业务日志和调用链不可用，部署配置中的调用路由和监听端口变量及 Service 选择器不可见。"
ROUTES_VISIBLE_GAP = "routes_visible"
ROUTES_VISIBLE_GAP_BRIEF = (
    "业务日志和调用链不可用。部署配置保留声明的调用路由，隐藏监听端口变量和 Service 选择器。"
)
TELEMETRY_GAP_ENV_FIELDS = {"MAIN_NEXT", "INDEPENDENT_NEXTS", "BACKGROUND_NEXT", "PORT"}
MABC_SCOPED_TOOLS = {
    "data_detective": ("inspect_logs", "inspect_usage", "inspect_runtime", CALL_CHAIN),
    "dependency_explorer": (CALL_CHAIN, "inspect_config", "probe_peer"),
    "probability_oracle": ("inspect_usage", "inspect_runtime", "probe_peer"),
    "solution_engineer": ("inspect_logs", CALL_CHAIN, "inspect_usage", "inspect_config",
                          "inspect_runtime", "inspect_events", "probe_peer"),
}


def scoped_roles(roles):
    original_descriptions = {role.id: role.description for role in roles}
    adjusted = []
    for role in base_scoped_roles(roles):
        tools = role.tools
        if role.id == "traces_topology_expert":
            tools = (CALL_CHAIN, "inspect_logs")
            description = original_descriptions[role.id] + f" 可用观测工具：{CALL_CHAIN}, inspect_logs。RCA60 调用链来自同 trace ID 的跨容器真实日志。"
        elif role.id == "metrics_resource_expert":
            tools = ("inspect_usage",)
            description = original_descriptions[role.id] + " 可用观测工具：inspect_usage。RCA60 不伪造 Jaeger／Prometheus 导出，仅提供容器原始资源读数。"
        elif role.id in MABC_SCOPED_TOOLS:
            tools = MABC_SCOPED_TOOLS[role.id]
            description = original_descriptions[role.id] + " 可用观测工具：" + ", ".join(tools)
        else:
            description = role.description
        adjusted.append(replace(role, description=description, tools=tools))
    return adjusted


class RCA60ObservationBackend(ObservationBackend):
    """Expose chain, config, runtime and logs without requiring Social Network telemetry."""

    def __init__(self, native, namespace, ticket, *, since=None):
        if ticket.get("protocol") != PROTOCOL:
            raise ValueError("RCA60ObservationBackend 只接受 rca60_controlled_v1")
        super().__init__(native, namespace, ticket, since=since)
        self.opening_dependency_failure = None
        self.opening_dependency_ambiguity = None
        self.reporting_service = ticket["reporting_service"]
        self.matched_branch = active_profile() == MATCHED_BRANCH
        gap = os.environ.get("RCA60_TELEMETRY_GAP")
        self.telemetry_gap = gap in {"1", ROUTES_VISIBLE_GAP}
        self.keep_routes_in_gap = gap == ROUTES_VISIBLE_GAP
        self.visible_logs = (
            (self.reporting_service,)
            if os.environ.get("RCA60_REPORTER_LOGS_ONLY") == "1" else tuple(self.services)
        )
        if self.telemetry_gap:
            self.visible_logs = ()
        self.tools = [tool for tool in self.tools if tool["function"]["name"] not in REMOVED_NATIVE_TOOLS]
        self.tools.append({
            "type": "function",
            "function": {
                "name": CALL_CHAIN,
                "description": "按 trace ID 聚合各业务容器的请求、下游响应和状态日志；返回与指定组件相关的最近五条调用链。",
                "parameters": {
                    "type": "object",
                    "properties": {"service": {"type": "string", "enum": list(self.services)}},
                    "required": ["service"],
                    "additionalProperties": False,
                },
            },
        })
        self.actions = {tool["function"]["name"]: tool["function"]["description"] for tool in self.tools}

    def brief(self, intake):
        brief = super().brief(intake)
        if self.telemetry_gap:
            brief += "\n" + (ROUTES_VISIBLE_GAP_BRIEF if self.keep_routes_in_gap else TELEMETRY_GAP_BRIEF)
        elif len(self.visible_logs) < len(self.services):
            brief += "\n业务日志及由日志聚合的调用观测仅覆盖报障服务。其余服务的运行状态和部署配置仍可查询。"
        if self.matched_branch:
            brief += "\n多个依赖异常时，请用调用观测和运行配置核实哪些异常会传播到报障入口。"
        return brief

    async def opening_observation(self, service):
        opening = await super().opening_observation(service)
        if os.environ.get("RCA60_OPENING_TRACE_FOLLOWUP") != "1":
            return opening
        for line in reversed(opening.get("excerpt", "").splitlines()):
            start = line.find("{")
            if start < 0:
                continue
            try:
                event = json.loads(line[start:])
            except json.JSONDecodeError:
                continue
            if (not isinstance(event, dict) or event.get("event") != "request_complete" or event.get("service") != service
                    or type(event.get("status")) is not int):
                continue
            if self.matched_branch and event["status"] >= 400:
                failed = sum(item["status"] == event["status"] for item in event.get("peer_statuses", []))
                if failed >= 2:
                    self.opening_dependency_ambiguity = service
                break
            peer_url = event.get("main_peer")
            if not isinstance(peer_url, str):
                break
            try:
                peer = urlsplit(peer_url).hostname
            except ValueError:
                break
            if event["status"] >= 400 and peer in self.services:
                self.opening_dependency_failure = {"reporter": service, "peer": peer, "status": event["status"]}
            break
        return opening

    def parameters_from_args(self, name, args):
        if name == CALL_CHAIN:
            params = dict(zip(("service",), args, strict=True))
            self._validate_call_chain(params["service"])
            return params
        return super().parameters_from_args(name, args)

    def _validate_call_chain(self, service):
        if service not in self.services:
            raise ValueError("Select a workload from the incident scope")

    async def execute(self, name, parameters):
        if name == CALL_CHAIN:
            self._validate_call_chain(parameters.get("service"))
            if self.telemetry_gap:
                return "[ERROR] Call chains are unavailable under the observation scope."
            return await self._call_chain(parameters["service"])
        return await super().execute(name, parameters)

    async def _call_chain(self, selected_service):
        traces = {}
        for service in self.visible_logs:
            try:
                output = await self._observe("inspect_logs", service)
            except ValueError as exc:
                if not str(exc).startswith("No running pod for app="):
                    raise
                continue
            for line in output.splitlines():
                start = line.find("{")
                if start < 0:
                    continue
                try:
                    event = json.loads(line[start:])
                except json.JSONDecodeError:
                    continue
                trace_id = event.get("trace_id")
                if not trace_id:
                    continue
                event["_timestamp"] = line[:start].strip()
                event["_log_service"] = service
                traces.setdefault(trace_id, []).append(event)
        relevant = [
            (max(event.get("_timestamp", "") for event in events), trace_id, events)
            for trace_id, events in traces.items()
            if any(event.get("service") == selected_service for event in events)
        ]
        relevant.sort(reverse=True)
        result = []
        for _, trace_id, events in relevant[:5]:
            events.sort(key=lambda event: event.get("_timestamp", ""))
            result.append({"trace_id": trace_id, "events": events})
        return json.dumps({"service": selected_service, "trace_count": len(result), "traces": result}, ensure_ascii=False)

    async def _peer_probe(self, service, peer, view):
        pods = await self._pods(service)
        running = [pod for pod in pods if pod["status"]["phase"] == "Running" and not pod["metadata"].get("deletionTimestamp")]
        if not running:
            raise ValueError(f"No running pod for app={service}")
        pod = running[0]
        pod_name = pod["metadata"]["name"]
        container = pod["spec"]["containers"][0]["name"]
        port = await self._kubectl("get", "svc", peer, "-o", "jsonpath={.spec.ports[0].port}")
        if view == "dns":
            script = (
                "import json,socket,sys; "
                "host=sys.argv[1]; "
                "result=socket.getaddrinfo(host,None); "
                "print(json.dumps({'host':host,'addresses':sorted({item[4][0] for item in result})}))"
            )
            args = ("python", "-c", script, peer)
        else:
            script = (
                "import json,socket,sys; "
                "host=sys.argv[1]; port=int(sys.argv[2]); "
                "s=socket.create_connection((host,port),2); s.close(); "
                "print(json.dumps({'host':host,'port':port,'tcp_connected':True}))"
            )
            args = ("python", "-c", script, peer, port)
        output = await self._kubectl("exec", pod_name, "-c", container, "--", *args)
        return f"pod={pod_name} container={container}\n{output}"

    async def _observe(self, name, service, view=None, peer=None):
        if name == "inspect_logs" and service not in self.visible_logs:
            return "[ERROR] This service's application logs are unavailable under the observation scope."
        if name == "inspect_logs" and self.matched_branch:
            output = await super()._observe(name, service, view, peer)
            lines = []
            for line in output.splitlines():
                prefix, delimiter, payload = line.partition("{")
                if delimiter:
                    try:
                        event = json.loads(delimiter + payload)
                    except json.JSONDecodeError:
                        lines.append(line)
                        continue
                    if isinstance(event, dict):
                        if event.get("event") == "request_complete":
                            peers = [{"peer": item["peer"], "status": item["status"]}
                                     for item in event.get("side_statuses", [])]
                            if event.get("main_peer") and not event.get("error"):
                                peers.append({"peer": event["main_peer"], "status": event["status"]})
                            event["peer_statuses"] = sorted(peers, key=lambda item: item["peer"])
                        for field in ("main_peer", "side_statuses", "main_next", "independent_nexts", "background_next"):
                            event.pop(field, None)
                        line = prefix + json.dumps(event, ensure_ascii=False)
                lines.append(line)
            return "\n".join(lines)
        if name == "inspect_config":
            if view == "service":
                output = await self._kubectl("get", "service", service, "-o", "json")
                resource = json.loads(output)
                config = {"kind": "Service", "name": service}
                if not self.telemetry_gap:
                    config["selector"] = resource.get("spec", {}).get("selector")
                config["ports"] = resource.get("spec", {}).get("ports")
                return json.dumps(config, ensure_ascii=False)
            output = await self._kubectl("get", "deployment", service, "-o", "json")
            resource = json.loads(output)
            spec = resource.get("spec", {})
            containers = spec.get("template", {}).get("spec", {}).get("containers", []) or []
            visible_env_fields = {
                "PORT", "MAIN_NEXT", "INDEPENDENT_NEXTS", "BACKGROUND_NEXT",
                "RCA_FORCE_NOT_READY", "RCA_BUSINESS_ERROR", "RCA_ACCEPT_VERSION",
            }
            if self.telemetry_gap:
                visible_env_fields -= {"PORT"} if self.keep_routes_in_gap else TELEMETRY_GAP_ENV_FIELDS
            return json.dumps({
                "kind": "Deployment", "name": service,
                "desired_replicas": spec.get("replicas"),
                "ready_replicas": resource.get("status", {}).get("readyReplicas", 0),
                "selector": spec.get("selector"),
                "pod_labels": spec.get("template", {}).get("metadata", {}).get("labels"),
                "containers": [{
                    "name": container.get("name"),
                    "ports": container.get("ports"),
                    "env": [item for item in container.get("env", []) or []
                            if item.get("name") in visible_env_fields],
                    "readinessProbe": container.get("readinessProbe"),
                    "livenessProbe": container.get("livenessProbe"),
                } for container in containers],
            }, ensure_ascii=False)
        if name == "inspect_runtime" and view == "endpoints":
            output = await self._kubectl("get", "endpoints", service, "-o", "json")
            resource = json.loads(output)
            return json.dumps({
                "name": service,
                "subsets": resource.get("subsets", []) or [],
            }, ensure_ascii=False)
        if name == "inspect_runtime" and view == "pods":
            pods = await self._pods(service)
            return json.dumps([{
                "pod": pod["metadata"]["name"],
                "labels": pod["metadata"].get("labels", {}),
                "phase": pod["status"].get("phase"),
                "conditions": pod["status"].get("conditions", []),
                "container_statuses": pod["status"].get("containerStatuses", []),
            } for pod in pods], ensure_ascii=False)
        if name == "probe_peer" and view in {"dns", "tcp"}:
            self._validate(name, service, view, peer)
            return await self._peer_probe(service, peer, view)
        return await super()._observe(name, service, view, peer)
