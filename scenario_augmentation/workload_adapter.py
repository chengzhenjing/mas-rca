"""Run a matrix workload at the benchmark application's native frontend."""

from contextlib import ExitStack
from pathlib import Path
from dataclasses import dataclass
import re
import shlex
import uuid

from kubernetes import client

from aiopslab.generators.workload.wrk import Wrk


def integer(parameters, key, minimum, maximum, *, default=None):
    value = parameters.get(key, default)
    if type(value) is not int or not minimum <= value <= maximum:
        raise ValueError(f"{key} must be an integer in [{minimum}, {maximum}]")
    return value


@dataclass(frozen=True)
class Phase:
    name: str
    rate: int
    seconds: int


def phases(profile):
    name, p = profile["name"], profile["parameters"]
    if name == "baseline":
        return []
    if name not in {"steady_high", "burst"} or p.get("generator") != "wrk":
        raise ValueError(f"Unsupported workload: {name}")
    duration = integer(p, "duration_s", 1, 600)
    warmup = integer(p, "warmup_s", 0, 120)
    if p.get("dist", "exp") != "exp":
        raise ValueError(
            "Only the matrix's exponential arrival distribution is supported"
        )
    connections = integer(p, "connections", 1, 32, default=2)
    integer(p, "threads", 1, connections, default=2)
    if name == "steady_high":
        rate = integer(p, "rate", 1, 100)
        segments = [Phase("warmup", rate, warmup), Phase("steady", rate, duration)]
    else:
        low = integer(p, "background_rate", 1, 100)
        high = integer(p, "peak_rate", low + 1, 100)
        up = integer(p, "ramp_up_s", 1, duration)
        hold = integer(p, "hold_s", 1, duration)
        down = integer(p, "ramp_down_s", 1, duration)
        rest = duration - up - hold - down
        if rest < 0:
            raise ValueError("Burst phases exceed the measurement window")
        # One-second staircase; the timeline is wrk request time, excluding process startup.
        segments = [Phase("warmup", low, warmup), Phase("background", low, rest // 2)]
        segments.extend(
            Phase("ramp_up", round(low + (high - low) * i / up), 1)
            for i in range(1, up + 1)
        )
        segments.append(Phase("peak", high, hold))
        segments.extend(
            Phase("ramp_down", round(high - (high - low) * i / down), 1)
            for i in range(1, down + 1)
        )
        segments.append(Phase("background", low, rest - rest // 2))
    return [phase for phase in segments if phase.seconds]


def _run_frontend_baseline(problem):
    """Record an injected frontend outage without endless native Job retries."""
    namespace = problem.namespace
    route = {
        "test-social-network": "/wrk2-api/post/compose",
        "test-hotel-reservation": "",
    }[namespace]
    address = problem.kubectl.get_cluster_ip(problem.app.frontend_service, namespace)
    url = f"http://{address}:{problem.app.frontend_port}{route}"
    script = Path(problem.payload_script)
    name = "paper-wrk-" + uuid.uuid4().hex[:12]
    core, batch = client.CoreV1Api(), client.BatchV1Api()
    wrk = shlex.join(
        [
            "wrk", "-D", "exp", "-t", "2", "-c", "2", "-d", "10s",
            "-L", "-s", f"/scripts/{script.name}", url, "-R", "10", "--latency",
        ]
    )
    # Always finish the Pod so its real wrk output remains available. The log
    # validator below distinguishes an expected outage from executor failures.
    command = f"set +e\n{wrk}\nstatus=$?\necho PAPER_WRK_EXIT_CODE=$status\nexit 0"
    job = {
        "metadata": {"name": name},
        "spec": {
            "backoffLimit": 0,
            "activeDeadlineSeconds": 70,
            "template": {
                "spec": {
                    "restartPolicy": "Never",
                    "containers": [
                        {
                            "name": "wrk2",
                            "image": "deathstarbench/wrk2-client:latest",
                            "imagePullPolicy": "IfNotPresent",
                            "command": ["/bin/sh", "-c"],
                            "args": [command],
                            "volumeMounts": [
                                {"name": "scripts", "mountPath": "/scripts", "readOnly": True}
                            ],
                        }
                    ],
                    "volumes": [{"name": "scripts", "configMap": {"name": name}}],
                }
            },
        },
    }
    with ExitStack() as cleanup:
        core.create_namespaced_config_map(
            namespace, {"metadata": {"name": name}, "data": {script.name: script.read_text()}}
        )
        cleanup.callback(core.delete_namespaced_config_map, name, namespace)
        batch.create_namespaced_job(namespace, job)
        cleanup.callback(
            batch.delete_namespaced_job, name, namespace, propagation_policy="Foreground"
        )
        Wrk(rate=10).wait_for_job(batch, name, namespace, timeout=70)
        pods = core.list_namespaced_pod(namespace, label_selector=f"job-name={name}")
        if len(pods.items) != 1:
            raise RuntimeError(f"Expected one frontend baseline Pod, found {len(pods.items)}")
        log = core.read_namespaced_pod_log(pods.items[0].metadata.name, namespace)

    exit_match = re.search(r"(?m)^PAPER_WRK_EXIT_CODE=(\d+)\s*$", log)
    if not exit_match:
        raise RuntimeError(f"Frontend baseline finished without an exit marker: {log[-500:]}")
    exit_code = int(exit_match[1])
    unavailable = "unable to connect" in log and "Connection refused" in log
    healthy = exit_code == 0 and re.search(r"Requests/sec:\s*[\d.]+", log) is not None
    if not unavailable and not healthy:
        raise RuntimeError(f"Unrecognized frontend baseline wrk result: {log[-1000:]}")
    return {
        "profile": "baseline",
        "expected_frontend_unavailable": unavailable,
        "wrk_exit_code": exit_code,
        "wrk_log": log,
    }


def run_workload(problem, profile, *, faulty_service=None):
    segments = phases(profile)
    if not segments:
        effective_service = faulty_service or problem.faulty_service
        if effective_service == problem.app.frontend_service:
            return _run_frontend_baseline(problem)
        problem.start_workload()
        return {"profile": "baseline"}
    p = profile["parameters"]
    namespace = problem.namespace
    route = {
        "test-social-network": "/wrk2-api/post/compose",
        "test-hotel-reservation": "",
    }[namespace]
    address = problem.kubectl.get_cluster_ip(problem.app.frontend_service, namespace)
    url = f"http://{address}:{problem.app.frontend_port}{route}"
    script = Path(problem.payload_script)
    name = "paper-wrk-" + uuid.uuid4().hex[:12]
    core, batch = client.CoreV1Api(), client.BatchV1Api()
    commands = []
    for idx, phase in enumerate(segments):
        commands.append(f"echo PAPER_PHASE_{idx}")
        commands.append(
            shlex.join(
                [
                    "wrk",
                    "-D",
                    "exp",
                    "-t",
                    str(p.get("threads", 2)),
                    "-c",
                    str(p.get("connections", 2)),
                    "-d",
                    f"{phase.seconds}s",
                    "-L",
                    "-s",
                    f"/scripts/{script.name}",
                    url,
                    "-R",
                    str(phase.rate),
                    "--latency",
                ]
            )
        )
    pod = {
        "restartPolicy": "Never",
        "containers": [
            {
                "name": "wrk2",
                "image": "deathstarbench/wrk2-client:latest",
                "command": ["/bin/sh", "-ec"],
                "args": ["\n".join(commands)],
                "volumeMounts": [
                    {"name": "scripts", "mountPath": "/scripts", "readOnly": True}
                ],
            }
        ],
        "volumes": [{"name": "scripts", "configMap": {"name": name}}],
    }
    timeout = sum(s.seconds for s in segments) + 300
    job = {
        "metadata": {"name": name},
        "spec": {
            "backoffLimit": 0,
            "activeDeadlineSeconds": timeout,
            "template": {"spec": pod},
        },
    }
    with ExitStack() as cleanup:
        core.create_namespaced_config_map(
            namespace, {"metadata": {"name": name}, "data": {script.name: script.read_text()}}
        )
        cleanup.callback(core.delete_namespaced_config_map, name, namespace)
        batch.create_namespaced_job(namespace, job)
        cleanup.callback(batch.delete_namespaced_job, name, namespace, propagation_policy="Foreground")

        Wrk(rate=segments[0].rate).wait_for_job(
            batch, name, namespace, timeout=timeout
        )
        pods = core.list_namespaced_pod(
            namespace, label_selector=f"job-name={name}"
        )
        log = core.read_namespaced_pod_log(pods.items[0].metadata.name, namespace)

    return {"profile": profile["name"], "phases": measured_phases(log, segments), "wrk_log": log}


def measured_phases(log, segments):
    chunks = re.split(r"(?m)^PAPER_PHASE_\d+\s*$", log)[1:]
    if len(chunks) != len(segments):
        raise RuntimeError("Incomplete wrk phase log")
    measured = []
    for segment, chunk in zip(segments, chunks):
        match = re.search(r"Requests/sec:\s*([\d.]+)", chunk)
        if not match:
            raise RuntimeError(
                f"Missing throughput in {segment.name}: {chunk[-500:]}"
            )
        measured.append(
            {**vars(segment), "requests_per_second": float(match[1])}
        )
    return measured
