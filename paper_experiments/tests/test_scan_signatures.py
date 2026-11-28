"""Unit tests for high-precision scan follow-ups (no LLM, no cluster)."""

from paper_experiments.core import scan_signature_followups


def _seeds(outputs: dict[str, str]) -> dict:
    return {
        f"scan:q{i}": {"source": {"tool": "exec_shell", "parameters": {"command": cmd}},
                        "output": out}
        for i, (cmd, out) in enumerate(outputs.items())
    }


NS = "test-ns"
PODS = f"kubectl -n {NS} get pods -o wide"
DEPLOYS = f"kubectl -n {NS} get deploy -o wide"
SVC_EP = f"kubectl -n {NS} get svc,endpoints"
EVENTS = f"kubectl -n {NS} get events --sort-by=.lastTimestamp"
PVC = f"kubectl -n {NS} get pvc"

HEALTHY_TABLES = {
    PODS: "NAME        READY   STATUS    RESTARTS   AGE\nweb-1       1/1     Running   0          5m",
    DEPLOYS: "NAME   READY   UP-TO-DATE   AVAILABLE   AGE\nweb    1/1     1            1           5m",
    SVC_EP: "NAME                 TYPE       CLUSTER-IP   PORT(S)\nservice/web   ClusterIP   10.0.0.1   9090/TCP",
    EVENTS: "",
    PVC: "NAME   STATUS   VOLUME   CAPACITY\n",
}


def test_healthy_env_needs_no_queries_or_triggers():
    queries, triggers = scan_signature_followups(_seeds(HEALTHY_TABLES), NS)
    assert queries == []
    assert triggers == []


def test_pending_pod_followups_are_idempotent():
    outputs = dict(HEALTHY_TABLES)
    outputs[PODS] = ("NAME   READY   STATUS    RESTARTS   AGE\n"
                     "db-1   0/1     Pending   0          5m")
    seeds = _seeds(outputs)
    queries1, triggers1 = scan_signature_followups(seeds, NS)
    assert any(t["rule"] == "pending_pod" for t in triggers1)
    assert any("describe pod db-1" in q[1]["command"] for q in queries1)
    assert any("NODESELECTOR" in q[1]["command"] for q in queries1)

    seeds.update(_seeds({q[1]["command"]: "some output" for q in queries1}))
    queries2, triggers2 = scan_signature_followups(seeds, NS)
    assert queries2 == []
    assert triggers2 == []


def test_generic_warning_and_failed_mount_do_not_trigger():
    outputs = dict(HEALTHY_TABLES)
    outputs[EVENTS] = (
        "LAST SEEN   TYPE      REASON        OBJECT    MESSAGE\n"
        "1m          Warning   FailedMount   pod/web   generic mount warning\n"
        "1m          Warning   Unhealthy     pod/web   generic probe warning"
    )
    queries, triggers = scan_signature_followups(_seeds(outputs), NS)
    assert queries == []
    assert triggers == []


def test_failed_scheduling_still_triggers_targeted_followups():
    outputs = dict(HEALTHY_TABLES)
    outputs[EVENTS] = (
        "LAST SEEN   TYPE      REASON             OBJECT    MESSAGE\n"
        "1m          Warning   FailedScheduling   pod/db    no nodes available"
    )
    queries, triggers = scan_signature_followups(_seeds(outputs), NS)
    assert any(t["rule"] == "event_failed_scheduling" for t in triggers)
    assert any("describe pod/db" in q[1]["command"] for q in queries)
    assert any("NODESELECTOR" in q[1]["command"] for q in queries)


def test_zero_replicas_pvc_and_empty_endpoints_remain_covered():
    outputs = dict(HEALTHY_TABLES)
    outputs[DEPLOYS] = "NAME   READY   UP-TO-DATE   AVAILABLE   AGE\nweb    0/0     0            0           5m"
    outputs[PVC] = "NAME   STATUS    VOLUME   CAPACITY\ndata   Pending   <none>   <none>"
    outputs[SVC_EP] = "NAME             ENDPOINTS   AGE\nendpoints/web    <none>      5m"
    queries, triggers = scan_signature_followups(_seeds(outputs), NS)
    rules = {item["rule"] for item in triggers}
    assert {"zero_replicas", "pvc_unbound", "empty_endpoints"} <= rules
    assert any("get deploy web" in q[1]["command"] for q in queries)
    assert any("describe pvc data" in q[1]["command"] for q in queries)
    assert any("describe svc web" in q[1]["command"] for q in queries)
