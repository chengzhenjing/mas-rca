import asyncio
import json

import yaml

from aiopslab.observer.metric_api import PrometheusAPI
from aiopslab.observer.trace_api import TraceAPI
from scenario_augmentation.dynamic_single import run_local_parallel as parallel


def test_load_workers_resolves_kubeconfigs_and_ports(tmp_path):
    for name in ("a.yaml", "b.yaml"):
        (tmp_path / name).write_text("current-context: test\n", encoding="utf-8")
    config = tmp_path / "workers.yaml"
    config.write_text(yaml.safe_dump({"workers": [
        {"id": "a", "cluster": "kind", "kubeconfig": "a.yaml"},
        {"id": "b", "cluster": "aiops-b", "kubeconfig": "b.yaml"},
    ]}), encoding="utf-8")

    workers = parallel.load_workers(config)

    assert [item.worker_id for item in workers] == ["a", "b"]
    assert workers[0].kubeconfig == (tmp_path / "a.yaml").resolve()
    assert workers[0].prometheus_port == 32000
    assert workers[1].prometheus_port == 32001
    assert workers[1].jaeger_port == 16687


def test_worker_environment_isolates_cluster_ports_and_pythonpath(monkeypatch, tmp_path):
    spec = parallel.WorkerSpec("b", "aiops-b", tmp_path / "b.yaml", 32001, 16687)
    monkeypatch.setenv("PYTHONPATH", "existing")

    env = parallel.worker_environment(spec)

    assert env["KUBECONFIG"] == str(spec.kubeconfig)
    assert env["AIOPSLAB_CLUSTER"] == "aiops-b"
    assert env["AIOPSLAB_PROMETHEUS_PORT"] == "32001"
    assert env["AIOPSLAB_JAEGER_PORT"] == "16687"
    assert env["PYTHONPATH"].split(parallel.os.pathsep) == [str(parallel.ROOT), "existing"]


def test_build_tasks_selects_cases_and_methods(monkeypatch):
    monkeypatch.setattr(parallel, "suite_rows", lambda suite: [
        {"episode_id": "target_port_user--baseline--r001"}, {"episode_id": "other"},
    ])
    tasks = parallel.build_tasks(
        ["original"], ["target_port_user--baseline--r001"], ["ours"],
    )

    assert len(tasks) == 1
    assert tasks[0]["suite"] == "original"
    assert tasks[0]["method"] == "ours"
    assert tasks[0]["row"]["episode_id"] == "target_port_user--baseline--r001"


def test_local_worker_config_has_eight_isolated_workers():
    workers = parallel.load_workers(parallel.ROOT / ".parallel/local_workers.yaml")

    assert [item.worker_id for item in workers] == [f"worker-{c}" for c in "abcdefgh"]
    assert [item.cluster for item in workers] == ["kind"] + [f"aiops-{c}" for c in "bcdefgh"]
    assert [item.prometheus_port for item in workers] == list(range(32000, 32008))
    assert [item.jaeger_port for item in workers] == list(range(16686, 16694))


def test_parallel_pool_uses_eight_workers(monkeypatch, tmp_path):
    active = 0
    max_active = 0
    assigned = []

    async def fake_run_task(spec, task, batch_root):
        nonlocal active, max_active
        active += 1
        max_active = max(max_active, active)
        assigned.append(spec.worker_id)
        await asyncio.sleep(0.02)
        active -= 1
        return {
            "suite": task["suite"], "episode_id": task["row"]["episode_id"],
            "method": task["method"], "worker_id": spec.worker_id,
            "status": "passed",
        }

    monkeypatch.setattr(parallel, "run_task", fake_run_task)
    workers = [
        parallel.WorkerSpec(
            c, "kind" if c == "a" else f"aiops-{c}", tmp_path / c,
            32000 + index, 16686 + index,
        )
        for index, c in enumerate("abcdefgh")
    ]
    tasks = [
        {"suite": "original", "method": "ours", "row": {"episode_id": f"case-{index}"}}
        for index in range(16)
    ]

    state = asyncio.run(parallel.run_pool(tasks, workers, tmp_path))

    assert max_active == 8
    assert set(assigned) == set("abcdefgh")
    assert state["status"] == "finished"
    assert state["passed_runs"] == 16
    assert state["current"] == {}
    saved = json.loads((tmp_path / "run_state.json").read_text(encoding="utf-8"))
    assert saved["completed_runs"] == 16


def test_jaeger_uses_worker_specific_port(monkeypatch):
    monkeypatch.setenv("AIOPSLAB_JAEGER_PORT", "16687")
    monkeypatch.setattr(TraceAPI, "start_port_forward", lambda self: None)
    monkeypatch.setattr(TraceAPI, "get_nodeport", lambda self, name, namespace: "30000")

    api = TraceAPI("test-social-network")

    assert api.local_port == 16687
    assert api.base_url == "http://localhost:16687"


def test_prometheus_client_uses_worker_forwarding_port(monkeypatch):
    monkeypatch.setenv("AIOPSLAB_PROMETHEUS_PORT", "32001")
    monkeypatch.setattr(PrometheusAPI, "start_port_forward", lambda self: None)
    monkeypatch.setattr(
        PrometheusAPI, "initialize_pod_and_service_lists", lambda self, namespace: ([], []),
    )
    connected = []
    monkeypatch.setattr(
        "aiopslab.observer.metric_api.PrometheusConnect",
        lambda url, disable_ssl: connected.append((url, disable_ssl)),
    )

    api = PrometheusAPI("http://localhost:32000", "test-social-network")

    assert api.port == 32001
    assert connected == [("http://localhost:32001", True)]


def test_metrics_action_closes_forwarding_on_error(monkeypatch):
    from aiopslab.orchestrator.actions.base import TaskActions

    class BrokenMetrics:
        cleaned = False

        def initialize_pod_and_service_lists(self, namespace):
            pass

        def export_all_metrics(self, **kwargs):
            raise RuntimeError("query failed")

        def cleanup(self):
            self.cleaned = True

    api = BrokenMetrics()
    monkeypatch.setattr(
        "aiopslab.orchestrator.actions.base.PrometheusAPI", lambda *args: api,
    )

    try:
        TaskActions.get_metrics("test-social-network")
    except RuntimeError as exc:
        assert str(exc) == "query failed"
    else:
        raise AssertionError("get_metrics should propagate the query failure")
    assert api.cleaned


def test_traces_action_closes_forwarding_on_error(monkeypatch):
    from aiopslab.orchestrator.actions.base import TaskActions

    class BrokenTraces:
        cleaned = False

        def extract_traces(self, **kwargs):
            raise RuntimeError("query failed")

        def cleanup(self):
            self.cleaned = True

    api = BrokenTraces()
    monkeypatch.setattr(
        "aiopslab.orchestrator.actions.base.TraceAPI", lambda *args, **kwargs: api,
    )

    try:
        TaskActions.get_traces("test-social-network")
    except RuntimeError as exc:
        assert str(exc) == "query failed"
    else:
        raise AssertionError("get_traces should propagate the query failure")
    assert api.cleaned
