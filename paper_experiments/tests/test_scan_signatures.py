"""Unit tests for scan-level signature follow-ups (no LLM, no cluster)."""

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
SVC_PORTS = (f"kubectl -n {NS} get svc -o custom-columns="
             "NAME:.metadata.name,PORT:.spec.ports[*].port,TARGET:.spec.ports[*].targetPort --no-headers")
EP_PORTS = (f"kubectl -n {NS} get endpoints -o custom-columns="
            "NAME:.metadata.name,PORTS:.subsets[*].ports[*].port")
DEPLOY_PORTS = (f"kubectl -n {NS} get deploy -o custom-columns="
                "NAME:.metadata.name,CPORT:.spec.template.spec.containers[*].ports[*].containerPort")

HEALTHY_TABLES = {
    PODS: "NAME        READY   STATUS    RESTARTS   AGE\nweb-1       1/1     Running   0          5m",
    DEPLOYS: "NAME   READY   UP-TO-DATE   AVAILABLE   AGE\nweb    1/1     1            1           5m",
    SVC_EP: "NAME                 TYPE       CLUSTER-IP   PORT(S)\nservice/web   ClusterIP   10.0.0.1   9090/TCP",
    EVENTS: "",
    PVC: "NAME   STATUS   VOLUME   CAPACITY\n",
}


def test_healthy_env_records_no_triggers_and_pass2_is_empty():
    seeds = _seeds(HEALTHY_TABLES)
    queries, triggers = scan_signature_followups(seeds, NS)
    assert triggers == []  # port-map tables are fetched silently
    silent_cmds = {q[1]["command"] for q in queries}
    assert {SVC_PORTS, EP_PORTS, DEPLOY_PORTS} <= silent_cmds

    # Pass 2: tables present and consistent -> nothing new, still no triggers.
    seeds.update(_seeds({
        SVC_PORTS: "web 9090 9090",
        EP_PORTS: "NAME   PORTS\nweb    9090",
        DEPLOY_PORTS: "NAME   CPORT\nweb    9090",
    }))
    queries2, triggers2 = scan_signature_followups(seeds, NS)
    assert queries2 == [] and triggers2 == []


def test_targetport_mismatch_fires_in_pass2_with_matched_ports():
    seeds = _seeds(HEALTHY_TABLES)
    queries, triggers = scan_signature_followups(seeds, NS)
    assert triggers == []
    seeds.update(_seeds({cmd: out for (tool, params), out in  # execute pass 1
                         zip(queries, ["web 9090 9999\ntext 8080 8080",
                                       "NAME   PORTS\nweb    9999\ntext   8080",
                                       "NAME   CPORT\nweb    9090\ntext   8080"])
                         for cmd in [params["command"]]}))
    queries2, triggers2 = scan_signature_followups(seeds, NS)
    mismatches = [t for t in triggers2 if t["rule"] == "port_map_mismatch"]
    assert len(mismatches) == 1
    assert mismatches[0]["matched_ports"]["service"] == "web"
    assert mismatches[0]["matched_ports"]["endpoint_ports"] == [9999]
    assert mismatches[0]["matched_ports"]["container_ports"] == [9090]
    assert any("svc web" in q[1]["command"] for q in queries2)


def test_pass2_does_not_reissue_pass1_followups():
    outputs = dict(HEALTHY_TABLES)
    outputs[PODS] = ("NAME   READY   STATUS    RESTARTS   AGE\n"
                     "db-1   0/1     Pending   0          5m")
    seeds = _seeds(outputs)
    queries1, triggers1 = scan_signature_followups(seeds, NS)
    assert any(t["rule"] == "pending_pod" for t in triggers1)
    seeds.update(_seeds({q[1]["command"]: "some output" for q in queries1}))
    seeds.update(_seeds({SVC_PORTS: "db 9090 9090", EP_PORTS: "NAME PORTS\ndb 9090",
                         DEPLOY_PORTS: "NAME CPORT\ndb 9090"}))
    queries2, _ = scan_signature_followups(seeds, NS)
    assert queries2 == []  # every pass-1 command is already in seeds


def test_missing_container_port_never_false_fires():
    seeds = _seeds(HEALTHY_TABLES)
    seeds.update(_seeds({
        SVC_PORTS: "web 9090 9999",
        EP_PORTS: "NAME   PORTS\nweb    9999",
        DEPLOY_PORTS: "NAME   CPORT\nweb    <none>",  # nothing declared: cannot compare
    }))
    queries, triggers = scan_signature_followups(seeds, NS)
    assert [t for t in triggers if t["rule"] == "port_map_mismatch"] == []
