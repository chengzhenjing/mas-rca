import json
from collections import Counter
from pathlib import Path

import pytest

from paper_experiments.common import ExperimentConfig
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


@pytest.mark.parametrize("matched_background", [False, True])
def test_runtime_verifies_both_single_effects_and_restores_each_resource(monkeypatch, matched_background):
    row = json.loads(DEFAULT_DUAL_PLAN.read_text())["episodes"][0]
    if matched_background:
        fault = row["faults"][0]
        row["background_fault"] = {
            k: fault[k] for k in ("mechanism", "fault_type", "system_level")
        }
        row["background_fault"]["component"] = {
            **fault["component"], "name": row["operation_paths"]["background"][-1]
        }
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
        statuses = [fault_http(member.mechanism) if i in runtime._active else 200
                    for i, member in enumerate(runtime.members)]
        a, b = statuses[:2]
        return {"status": a, "body": {"side": [
            {"kind": "independent", "peer": f"http://{operations['secondary'][1]}:8080/work", "status": b},
            {"kind": "background", "peer": f"http://{operations['background'][1]}:8080/work",
             "status": statuses[2] if matched_background else 200},
        ]}}

    monkeypatch.setattr(runtime.primary, "probe", probe)
    injected = runtime.inject()
    if matched_background:
        assert injected["background_only"]["operation_statuses"] == {
            "primary": 200, "secondary": 200, "background": fault_http(fault["mechanism"]),
        }
    assert injected["primary_only"]["operation_statuses"]["secondary"] == 200
    assert all(injected["injected"]["operation_statuses"][path] != 200 for path in ("primary", "secondary"))
    recovered = runtime.recover()
    assert recovered["secondary_only"]["operation_statuses"]["primary"] == 200
    assert recovered["secondary_only"]["operation_statuses"]["secondary"] != 200
    assert recovered["verification"]["operation_statuses"] == dict.fromkeys(operations, 200)
    injected_order = (2, 0, 1) if matched_background else (0, 1)
    recovered_order = (0, 2, 1) if matched_background else (0, 1)
    assert observed == ([('inject', runtime.members[i].target) for i in injected_order]
                        + [('restore', runtime.members[i].target) for i in recovered_order])


@pytest.mark.parametrize("sweep_enabled", [True, False])
def test_dual_scorer_checks_trace_temperatures_when_result_omits_them(tmp_path, monkeypatch, sweep_enabled):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / ".parallel"))
    from summarize_rca60_mechanism_study import evaluate_run

    case = json.loads(DEFAULT_DUAL_PLAN.read_text())["episodes"][0]
    a, b = [fault_http(fault["mechanism"]) for fault in case["faults"]]

    def probe(primary, secondary):
        return {"passed": True, "operation_statuses": {"primary": primary, "secondary": secondary, "background": 200}}

    path = tmp_path / "result.json"
    path.write_text(json.dumps({
        "episode_id": case["episode_id"], "condition": "full", "method": "ours", "model": "model",
        "config": ExperimentConfig(lean_full=True, dual_evidence_sweep=sweep_enabled).to_dict(),
        "error": None, "rounds": 1,
        "prediction": case["ground_truth"], "ground_truth": case["ground_truth"],
        "augmentation": {
            "case_profile": case["case_profile"], "baseline_verification": probe(200, 200),
            "injection": {"primary_only": probe(a, 200), "injected": probe(a, b)},
            "recovery": {"passed": True, "secondary_only": probe(200, b), "verification": probe(200, 200)},
        },
    }))
    trace = tmp_path / "trace.json"
    call = {"temperature": 0.0, "messages": [
        {"role": "user", "content": "业务日志及由日志聚合的调用观测仅覆盖报障服务"}
    ]}
    t = {"rounds": [{}], "llm_calls": [call], "team_selection": {"roles": []}}
    if sweep_enabled:
        t["adjudication"] = {"method": "direct_failed_operation_verification"}
    trace.write_text(json.dumps(t))

    def score():
        return evaluate_run({"result_path": str(path)}, case, "full", "model",
                            fixed4_additive=True, observation_scope="reporter_only", lean_full=True,
                            dual_evidence_sweep=sweep_enabled)

    assert score()["valid"] and score()["pair_at_1"]
    call["temperature"] = 0.5
    trace.write_text(json.dumps(t))
    assert not score()["valid"]
