import importlib.util
import json
from pathlib import Path


def test_route_prefix_rebuilds_memory_and_stops_at_first_changed_input(monkeypatch, tmp_path):
    tools = Path(__file__).resolve().parents[1] / ".parallel"
    monkeypatch.syspath_prepend(str(tools))
    spec = importlib.util.spec_from_file_location("prefix_test", tools / "seed_rca60_route_prefix.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    monkeypatch.setattr(mod, "validate_variant_locks", lambda *_: None)
    monkeypatch.setattr(mod, "evaluate_run", lambda *_, **__: {"valid": True})
    reference, snapshot = tmp_path / "reference", tmp_path / "snapshot"
    frozen = [{"id": "frozen"}]
    stamp = mod.write_json(snapshot / "memory.json", frozen)
    mod.write_json(reference / "cohort.json", {"memory_sha256": stamp})
    side = {"component": {"namespace": "test", "name": "side", "kind": "Service"},
            "system_level": "Virtualization", "fault_type": "Misconfiguration"}
    main = {**side, "component": {**side["component"], "name": "main"}}
    monkeypatch.setattr(mod, "reconcile_prediction", lambda *_: (main, ["frontend", "main"]))
    records, runs = frozen[:], {}
    for index, case in enumerate(("a", "b")):
        job = reference / case / f"rca60-{case}-analysis" / "repeat1"
        memory = reference / case / "memory"
        records.append({"id": case, "ground_truth": None, "unverified_prediction": side})
        next_stamp = mod.write_json(memory / "memory.json", records)
        mod.write_json(job / "result.json", {
            "prediction": side, "ground_truth": main, "memory_record": case,
            "online_memory": {"input_sha256": stamp, "output_sha256": next_stamp, "output_path": str(memory)},
        })
        trace = {"team_selection": {"method": "paired_full_initial"}, "llm_calls": [],
                 "rounds": [{"history_ids": ["a"] if index else []}]}
        mod.write_json(job / "trace.json", trace)
        runs[f"{case}:full"] = {"status": "completed", "result_path": str(job / "result.json"),
                                "trace_path": str(job / "trace.json")}
        stamp = next_stamp
    mod.write_json(reference / "status.json", {"runs": runs})

    accepted, cuts = mod.seed(reference, {"model": "test", "memory_blocks": [["a", "b"]]}, snapshot,
                              tmp_path / "target", [{"episode_id": "a"}, {"episode_id": "b"}])
    assert list(accepted) == ["a:full"]
    assert cuts == [{"batch": 1, "reused_cases": ["a"], "first_online_rerun": "b"}]
    entry = accepted["a:full"]
    assert entry["execution_origin"] == "verified_trace_prefix"
    result = mod.read_json(Path(entry["result_path"]))
    assert result["pair_at_1"] is True and result["prediction"] == main
    output = Path(entry["online_memory"]["output_path"]) / "memory.json"
    assert mod.read_json(output) == [*frozen, {"id": "a", "ground_truth": None, "unverified_prediction": main}]
    assert mod.digest(output.read_bytes()) == entry["online_memory"]["output_sha256"]
