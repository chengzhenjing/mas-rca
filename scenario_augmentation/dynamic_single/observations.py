"""Live, case-scoped evidence sources shared by all methods in the revised suites."""

from dataclasses import replace
import json
from pathlib import Path
import re
import shlex

from .investigations import PROTOCOL

SUPPORTED_TICKET_PROTOCOLS = {PROTOCOL, "selected_single_fault_test_v1", "rca60_controlled_v1"}

# The same role gets the same sources for a fixed or dynamic team. No lookup uses truth.
ROLE_TOOLS = {
    "logs_expert": ("inspect_logs",),
    "traces_topology_expert": ("get_traces", "read_traces"),
    "metrics_resource_expert": ("inspect_usage", "get_metrics", "read_metrics"),
    "config_expert": ("inspect_config",),
    "runtime_state_expert": ("inspect_runtime", "probe_peer"),
    "k8s_events_expert": ("inspect_events",),
}
VIEWS = {
    "inspect_logs": ("业务容器的近期日志，同时保留采集时间与应用时间。", ()),
    "inspect_config": ("单个组件的服务映射或控制器期望配置。", ("service", "deployment")),
    "inspect_usage": ("同一容器间隔一秒的 cgroup CPU 与内存原始读数。", ()),
    "inspect_runtime": ("实际 Pod、Endpoints、监听套接字、进程、墙钟或网络规则状态。", (
        "pods", "endpoints", "listeners", "processes", "clock", "network")),
    "inspect_events": ("当前 Deployment 和它当前 Pod 的 Kubernetes 事件。", ()),
    "probe_peer": ("从指定组件与对照组件比较 DNS、TCP 可达性或实时墙钟。", ("dns", "tcp", "clock")),
}
EXPORTS = {
    "get_traces": ("Traces data exported to: ", "read_traces"),
    "get_metrics": ("Metrics data exported to directory: ", "read_metrics"),
}
SERVICE_NAME = re.compile(r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?")


def scoped_roles(roles):
    # For other taxonomies preserve their native capabilities, translating the
    # original shell capability to the equivalent structured workload probes.
    equivalents = {"exec_shell": tuple(VIEWS), "get_logs": ("inspect_logs",)}
    adjusted = []
    for role in roles:
        names = ROLE_TOOLS.get(role.id)
        if names is None and role.tools is not None:
            names = tuple(dict.fromkeys(
                item for name in role.tools for item in equivalents.get(name, (name,))
            ))
        description = role.description
        if names:
            description += " 可用观测工具：" + ", ".join(names)
        adjusted.append(replace(role, description=description, tools=names))
    return adjusted


def _fields(resource, name, fields):
    return ["get", resource, name, "-o", "custom-columns=" + fields]


class ObservationBackend:
    scoped_observations = True
    name = PROTOCOL

    def __init__(self, native, namespace, ticket, *, since=None):
        self.native = native
        self.namespace = namespace
        self.since = since
        self.services = tuple(ticket["services"])
        if (ticket["protocol"] not in SUPPORTED_TICKET_PROTOCOLS or len(set(self.services)) < 2
                or not all(SERVICE_NAME.fullmatch(s) for s in (*self.services, namespace))):
            raise ValueError("Invalid scoped incident ticket")
        self.name = ticket["protocol"]
        self.files = {"read_metrics": set(), "read_traces": set()}
        self.tools = [tool for tool in native.tools if tool["function"]["name"] in {
            "get_metrics", "read_metrics", "get_traces", "read_traces",
        }]
        for name, (description, views) in VIEWS.items():
            properties = {"service": {"type": "string", "enum": list(self.services)}}
            if views:
                properties["view"] = {"type": "string", "enum": list(views)}
            if name == "probe_peer":
                properties["peer"] = properties["service"].copy()
            self.tools.append({"type": "function", "function": {
                "name": name, "description": description, "parameters": {
                    "type": "object", "properties": properties, "required": list(properties),
                    "additionalProperties": False,
                }}})
        self.actions = {t["function"]["name"]: t["function"]["description"] for t in self.tools}

    def brief(self, intake):
        signatures = []
        for tool in self.tools:
            f = tool["function"]
            params = f["parameters"]["properties"]
            signature = f"{f['name']}({', '.join(params)})"
            if "view" in params:
                signature += "[" + "|".join(params["view"]["enum"]) + "]"
            signatures.append(signature)
        return (f"{intake}\n候选服务（按名称排序）：{', '.join(self.services)}。"
                "\n根据可引用的实际观测，区分至少两种解释；指出故障所在的 Service 或所属 Deployment。"
                "从工具返回的导出路径读取遥测。按需对照不同组件与观测面，缺证时写明待查项。"
                "\n可调查的证据源：" + "、".join(signatures))

    async def opening_observation(self, service):
        params = {"service": service}
        try:
            output = await self.execute("inspect_logs", params)
            status = "observed" if len(output.splitlines()) > 1 else "no_log_lines"
        except (RuntimeError, ValueError, OSError) as exc:
            output, status = str(exc), "unavailable"
        return {"tool": "inspect_logs", "parameters": params, "since": self.since,
                "status": status, "excerpt": output[-1400:]}

    def parameters_from_args(self, name, args):
        if name not in self.actions:
            raise ValueError(f"Unregistered observation: {name}")
        if name not in VIEWS:
            return self.native.parameters_from_args(name, args)
        keys = ["service"]
        if VIEWS[name][1]:
            keys.append("view")
        if name == "probe_peer":
            keys.append("peer")
        params = dict(zip(keys, args, strict=True))
        self._validate(name, **params)
        return params

    def _validate(self, name, service, view=None, peer=None):
        if service not in self.services or (peer is not None and peer not in self.services):
            raise ValueError("Select a workload from the incident scope")
        if (view is not None or VIEWS[name][1]) and view not in VIEWS[name][1]:
            raise ValueError("Select a registered observation view")
        if name == "probe_peer" and (peer is None or peer == service):
            raise ValueError("Choose a distinct peer service")

    async def _kubectl(self, *args):
        command = shlex.join(["kubectl", "--request-timeout=6s", "-n", self.namespace, *args])
        out = await self.native.execute("exec_shell", {"command": command})
        if out.lstrip().lower().startswith(("[error]", "error:", "failed to")):
            raise RuntimeError(out[:1200])
        return out.strip()

    async def _pods(self, service):
        out = await self._kubectl("get", "pods", "-l", f"app={service}", "-o", "json")
        return sorted(json.loads(out)["items"], key=lambda pod: pod["metadata"]["name"])

    async def execute(self, name, parameters):
        if name not in self.actions:
            raise ValueError(f"Unregistered observation: {name}")
        if name in self.files:
            path = Path(parameters["file_path"]).resolve()
            if path not in self.files[name]:
                raise ValueError("Read a CSV exported during this diagnosis")
            return await self.native.execute(name, {"file_path": str(path)})
        if name in EXPORTS:
            if parameters.get("namespace") != self.namespace:
                raise ValueError("Use the incident namespace")
            out = await self.native.execute(name, parameters)
            marker, reader = EXPORTS[name]
            if marker in out:
                path = Path(out.split(marker, 1)[1].splitlines()[0].strip()).resolve()
                files = [path] if reader == "read_traces" else sorted(path.glob("*/*.csv"))
                self.files[reader].update(p for p in files if p.is_file())
            return out
        return await self._observe(name, **parameters)

    async def _observe(self, name, service, view=None, peer=None):
        self._validate(name, service, view, peer)
        if name == "inspect_config":
            if view == "service":
                args = _fields("svc", service, "NAME:.metadata.name,SELECTOR:.spec.selector,PORT:.spec.ports[*].port,TARGET:.spec.ports[*].targetPort")
            else:
                args = _fields("deploy", service, "NAME:.metadata.name,DESIRED:.spec.replicas,NODE_SELECTOR:.spec.template.spec.nodeSelector,RESOURCES:.spec.template.spec.containers[*].resources")
            return await self._kubectl(*args)
        if name == "inspect_runtime" and view == "endpoints":
            return await self._kubectl(*_fields("endpoints", service,
                "NAME:.metadata.name,READY:.subsets[*].addresses[*].ip,PORT:.subsets[*].ports[*].port"))
        pods = await self._pods(service)
        if name == "inspect_runtime" and view == "pods":
            return json.dumps([{
                "pod": p["metadata"]["name"], "owner": p["metadata"].get("ownerReferences", [{}])[0].get("name"),
                "phase": p["status"]["phase"], "ready": [
                    c["ready"] for c in p["status"].get("containerStatuses", [])],
            } for p in pods])
        if name == "inspect_events":
            # UIDs prevent events from the last deployment/episode being used as evidence.
            deploy_uid = await self._kubectl("get", "deploy", service, "-o", "jsonpath={.metadata.uid}")
            outputs = []
            for uid in [deploy_uid, *(p["metadata"]["uid"] for p in pods)]:
                outputs.append(await self._kubectl("get", "events", "--field-selector", f"involvedObject.uid={uid}",
                    "-o", "custom-columns=OBJECT:.involvedObject.name,REASON:.reason,MESSAGE:.message"))
            return "\n".join(outputs)
        ready = [p for p in pods if p["status"]["phase"] == "Running" and not p["metadata"].get("deletionTimestamp")]
        if not ready:
            raise ValueError(f"No running pod for app={service}")
        pod = ready[0]["metadata"]["name"]
        container = ready[0]["spec"]["containers"][0]["name"]
        header = f"pod={pod} container={container}\n"
        async def inside(*args):
            return await self._kubectl("exec", pod, "-c", container, "--", *args)

        if name == "inspect_logs":
            window = ["--since-time", self.since] if self.since else []
            return header + await self._kubectl("logs", pod, "-c", container, "--timestamps", "--tail=80", *window)
        if name == "inspect_usage":
            script = ('set -e; for i in 1 2; do date +%s; '
                      'if test -f /sys/fs/cgroup/cpu.stat && test -f /sys/fs/cgroup/memory.current; then '
                      'cat /sys/fs/cgroup/cpu.stat /sys/fs/cgroup/memory.current; '
                      'else cat /sys/fs/cgroup/cpuacct/cpuacct.usage /sys/fs/cgroup/memory/memory.usage_in_bytes; fi; '
                      'if test "$i" = 1; then sleep 1; fi; done')
            return header + "CPU counters and memory bytes:\n" + await inside("sh", "-c", script)
        if name == "probe_peer":
            if view == "clock":
                # Bracket the remote sample by two source samples in one tool call.
                # This avoids comparing cached standalone timestamps across rounds.
                before = await inside("date", "-u", "+%s")
                reference = await self._observe("inspect_runtime", peer, "clock")
                after = await inside("date", "-u", "+%s")
                return f"{header}source_epoch_before={before}\nreference={reference}\nsource_epoch_after={after}"
            if view == "dns":
                script = 'getent hosts "$1"; r=$?; case $r in 0|2) echo "resolver_exit=$r";; *) exit "$r";; esac'
                return header + await inside("sh", "-c", script, "probe", peer)
            port = await self._kubectl("get", "svc", peer, "-o", "jsonpath={.spec.ports[0].port}")
            if not port.isdecimal():
                raise ValueError("Peer has no service port")
            # One TCP handshake to a declared in-scope Service; no application payload.
            script = 'timeout 2 bash -c \'exec 3<>"/dev/tcp/$1/$2"\' probe "$1" "$2"; r=$?; case $r in 0|1|124) echo "tcp_exit=$r";; *) exit "$r";; esac'
            return header + await inside("sh", "-c", script, "probe", peer, port)
        if view == "network":
            # Some application images have no tc. Expose only reconciled low-level fields;
            # annotation names, source CR identifiers and desired-but-unapplied rules are excluded.
            resource = await self._kubectl("get", "podnetworkchaos", pod, "--ignore-not-found", "-o", "json")
            if not resource:
                return header + "No PodNetworkChaos record for this pod"
            data = json.loads(resource)
            status = data.get("status", {})
            if status.get("failedMessage") or status.get("observedGeneration") != data["metadata"]["generation"]:
                raise ValueError("Pod network rules have no confirmed reconciliation")
            spec = data["spec"]
            return header + json.dumps({
                "source": "reconciled pod network settings",
                "tcs": [{k: v for k, v in tc.items() if k in {
                    "device", "type", "delay", "loss", "duplicate", "corrupt", "rate", "bandwidth"}}
                    for tc in spec.get("tcs", [])],
                "filter_directions": [r.get("direction") for r in spec.get("iptables", [])],
            })
        if view == "processes":
            return header + await inside("sh", "-c",
                'for p in /proc/[0-9]*/status; do awk \'/^(Name|VmRSS):/{printf "%s ",$0} END{print ""}\' "$p"; done')
        if view == "listeners":
            table = await inside("cat", "/proc/net/tcp", "/proc/net/tcp6")
            listeners = []
            for line in table.splitlines():
                cells = line.split()
                if len(cells) >= 4 and cells[3] == "0A":
                    listeners.append(int(cells[1].rsplit(":", 1)[-1], 16))
            return header + f"tcp_listen_ports={sorted(set(listeners))}"
        return header + await inside("date", "-u", "+%s")
