import json
from collections import Counter

from paper_experiments.multi_root import evaluate_root_causes
from scenario_augmentation.rca60.dual import DEFAULT_DUAL_PLAN, build_plan, fault_http
from scenario_augmentation.rca60.dual_runtime import RCA60DualRuntime
from scenario_augmentation.rca60.episode import RCA60Episode
from scenario_augmentation.rca60.manifests import manifest_for_episode


def test_frozen_dual_cohort_balances_independent_fault_pairs():
    plan = build_plan()
    assert plan == json.loads(DEFAULT_DUAL_PLAN.read_text())
    pairs = Counter(tuple(sorted(fault["mechanism"] for fault in row["faults"])) for row in plan["episodes"])
    assert len(pairs) == 21
    assert Counter(pairs.values()) == {2: 3, 3: 18}
    for row in plan["episodes"]:
        episode = RCA60Episode(row)
        assert episode.root_cause_count == 2
        assert episode.ground_truth["root_causes"] == row["faults"]
        assert evaluate_root_causes(list(reversed(row["faults"])), row["faults"])["root_cause_exact_set"]
        resources = {r["metadata"]["name"]: r for r in manifest_for_episode(row) if r["kind"] == "Deployment"}
        frontend = resources["frontend"]["spec"]["template"]["spec"]["containers"][0]
        env = {item["name"]: item["value"] for item in frontend["env"]}
        for variable, branch in (("MAIN_NEXT", "primary"), ("INDEPENDENT_NEXTS", "secondary"),
                                 ("BACKGROUND_NEXT", "background")):
            assert env[variable] == f"http://{row['operation_paths'][branch][1]}:8080/work"


def test_runtime_verifies_both_single_effects_and_restores_each_resource(monkeypatch):
    row = json.loads(DEFAULT_DUAL_PLAN.read_text())["episodes"][0]
    runtime = RCA60DualRuntime(row, poll_seconds=0, timeout_seconds=0)
    operations = row["operation_paths"]
    observed = []
    for i, member in enumerate(runtime.members):
        monkeypatch.setattr(member, "_resource", lambda: {"spec": {"replicas": 1}})
        monkeypatch.setattr(member, "active_episode", lambda i=i, **_: row["episode_id"] if i in runtime._active else None)
        monkeypatch.setattr(member, "structural_checks", lambda i=i: {"active": i in runtime._active})
        monkeypatch.setattr(member, "_patch_fault", lambda _kind, target, _patch: observed.append(("inject", target)))
        monkeypatch.setattr(member, "_run", lambda _op, _kind, target, *_args: observed.append(("restore", target)))

    def probe():
        a, b = [fault_http(member.mechanism) if i in runtime._active else 200
                for i, member in enumerate(runtime.members)]
        return {"status": a, "body": {"side": [
            {"kind": "independent", "peer": f"http://{operations['secondary'][1]}:8080/work", "status": b},
            {"kind": "background", "peer": f"http://{operations['background'][1]}:8080/work", "status": 200},
        ]}}

    monkeypatch.setattr(runtime.primary, "probe", probe)
    injected = runtime.inject()
    assert injected["primary_only"]["operation_statuses"]["secondary"] == 200
    assert all(injected["injected"]["operation_statuses"][path] != 200 for path in ("primary", "secondary"))
    recovered = runtime.recover()
    assert recovered["secondary_only"]["operation_statuses"]["primary"] == 200
    assert recovered["secondary_only"]["operation_statuses"]["secondary"] != 200
    assert recovered["verification"]["operation_statuses"] == dict.fromkeys(operations, 200)
    assert [(action, member.target) for action in ("inject", "restore") for member in runtime.members] == observed
