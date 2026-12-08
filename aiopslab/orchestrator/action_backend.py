"""Shared native action dispatch for text agents and multi-agent function calls."""

import asyncio
import inspect
import json
import os
from pathlib import Path
import shlex
import subprocess
import threading


def _diagnostic_shell(command, timeout):
    """Run only read-only Kubernetes diagnostics against the worker cluster."""
    argv = shlex.split(command)
    if not argv or argv.pop(0) != "kubectl":
        raise ValueError("Use a read-only kubectl diagnostic command")
    if argv[:1] in (["-n"], ["--namespace"]) and len(argv) >= 3:
        argv = [*argv[2:], *argv[:2]]
    if not argv or argv[0] not in {"get", "describe", "logs", "top", "events"}:
        raise ValueError("Allowed kubectl commands are get, describe, logs, top and events")
    resources = {
        "all", "pods", "pod", "po", "deployments", "deployment", "deploy",
        "replicasets", "replicaset", "rs", "services", "service", "svc",
        "endpoints", "ep", "endpointslices", "events", "event", "ev", "namespaces", "namespace", "ns",
        "nodes", "node", "no", "persistentvolumes", "persistentvolume", "pv",
        "persistentvolumeclaims", "persistentvolumeclaim", "pvc",
        "statefulsets", "sts", "daemonsets", "ds", "jobs", "job", "cronjobs", "cj",
    }
    positionals = []
    args = iter(argv[1:])
    for item in args:
        if not item.startswith("-"):
            positionals.append(item)
            continue
        key, separator, value = item.partition("=")
        if key in {"-A", "--all-namespaces", "--previous", "-p", "--all-containers", "--show-labels", "--timestamps"}:
            if separator and value not in {"true", "false"}:
                raise ValueError("Invalid diagnostic flag value")
        elif key in {"-n", "--namespace", "-l", "--selector", "--field-selector", "-c", "--container",
                     "--since", "--tail", "--sort-by", "--since-time", "-o", "--output"}:
            value = value if separator else next(args, "")
            if not value or value.startswith("-"):
                raise ValueError("Invalid diagnostic flag value")
            if key in {"-o", "--output"} and value not in {"wide", "json", "yaml", "name"} and not value.startswith("jsonpath="):
                raise ValueError("Use wide, json, yaml, name or inline jsonpath output")
        else:
            raise ValueError(f"Unsupported diagnostic flag {key}")
    if argv[0] in {"get", "describe", "top"} and (
        not positionals or not set(positionals[0].split(",")) <= resources or any("/" in item for item in positionals)
    ):
        raise ValueError("Select a diagnostic Kubernetes resource")
    if argv[0] == "logs" and (len(positionals) != 1 or positionals[0].startswith(("http:", "https:"))):
        raise ValueError("Select one pod or workload for logs")
    result = subprocess.run(
        ["kubectl", "--request-timeout=20s", *argv], text=True,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=min(int(timeout), 30), check=False,
    )
    return result.stdout


class NativeActionBackend:
    name = 'aiopslab_native'

    def __init__(self, problem, masked_actions=None):
        self.problem = problem
        self.read_only = os.environ.get("AIOPSLAB_DIAGNOSTIC_READ_ONLY") == "1"
        self._diagnostic_files = {"read_metrics": set(), "read_traces": set()}
        available_actions = problem.get_available_actions()
        self.masked_actions = sorted(set(masked_actions or []))
        unknown = set(self.masked_actions) - available_actions.keys()
        if unknown:
            raise ValueError(f'Cannot mask unregistered native actions: {sorted(unknown)}')
        self.actions = {
            name: description for name, description in available_actions.items()
            if name not in self.masked_actions
        }
        self._lock = threading.RLock()

    def signature(self, name):
        if name not in self.actions:
            raise ValueError(f'Unknown native action: {name}')
        return inspect.signature(getattr(self.problem.actions, name))

    def perform(self, name, *args, **kwargs):
        bound = self.signature(name).bind(*args, **kwargs)
        # Experts share a live environment. Serialize commands, not their model reasoning.
        with self._lock:
            if not self.read_only:
                return self.problem.perform_action(name, *args, **kwargs)
            bound.apply_defaults()
            if name == "exec_shell":
                return _diagnostic_shell(**bound.arguments)
            if "namespace" in bound.arguments and bound.arguments["namespace"] != self.problem.namespace:
                raise ValueError("Use the incident namespace for telemetry")
            if name in self._diagnostic_files:
                file = Path(bound.arguments["file_path"]).resolve()
                if file not in self._diagnostic_files[name]:
                    raise ValueError("Select a CSV exported during this diagnosis")
                return self.problem.perform_action(name, str(file))
            output = self.problem.perform_action(name, *args, **kwargs)
            if name == "get_metrics" and isinstance(output, str) and "Metrics data exported to directory: " in output:
                folder = Path(output.split("Metrics data exported to directory: ", 1)[1].splitlines()[0].strip())
                self._diagnostic_files["read_metrics"].update(p.resolve() for p in folder.glob("*/*.csv"))
            if name == "get_traces" and isinstance(output, str) and "Traces data exported to: " in output:
                file = Path(output.split("Traces data exported to: ", 1)[1].splitlines()[0].strip())
                if file.suffix == ".csv":
                    self._diagnostic_files["read_traces"].add(file.resolve())
            return output

    def parameters_from_args(self, name, args):
        if name == 'submit':
            raise ValueError('Only the coordinator may submit the final diagnosis')
        signature = self.signature(name)
        bound = signature.bind(*args)
        for key, value in bound.arguments.items():
            annotation = signature.parameters[key].annotation
            if annotation is int:
                bound.arguments[key] = int(value)
        return dict(bound.arguments)

    @property
    def tools(self):
        tools = []
        for name, description in self.actions.items():
            if name == 'submit':
                continue
            properties, required = {}, []
            for key, parameter in self.signature(name).parameters.items():
                properties[key] = {'type': 'integer' if parameter.annotation is int else 'string'}
                if parameter.default is inspect.Parameter.empty:
                    required.append(key)
                else:
                    properties[key]['default'] = parameter.default
            tools.append({'type': 'function', 'function': {'name': name, 'description': description,
                          'parameters': {'type': 'object', 'properties': properties,
                                         'required': required, 'additionalProperties': False}}})
        return tools

    async def execute(self, name, parameters):
        if name == 'submit':
            raise ValueError('Only the coordinator may submit the final diagnosis')
        if not isinstance(parameters, dict):
            raise ValueError('Native action parameters must be an object')
        output = await asyncio.to_thread(self.perform, name, **parameters)
        return output if isinstance(output, str) else json.dumps(output, ensure_ascii=False, default=str)

    def check_gap(self, gap, previous_results):
        """Validate a planned action without executing an arbitrary shell command as a hidden probe."""
        parameters = self.parameters_from_args(gap['tool'], gap['args'])
        source = {'tool': gap['tool'], 'parameters': parameters}
        duplicate = any(r['source'].get('tool') == source['tool'] and
                        r['source'].get('parameters') == parameters for r in previous_results.values())
        return {'status': 'already_requested' if duplicate else 'unverified',
                'reason': 'Action already attempted' if duplicate else 'Registered native action; not executed during gap validation',
                'tool': gap['tool'], 'args': gap['args'], 'output': '', 'parameters': parameters}
