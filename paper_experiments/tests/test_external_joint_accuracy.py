import json

import pytest

from baseline import b2_stratus, b3_aoi_runtime
from paper_experiments.common import GROUND_TRUTH
from paper_experiments.runner import run_external_problem, write_summary


@pytest.mark.parametrize(("adapter", "method"), [(b2_stratus, "stratus"), (b3_aoi_runtime, "aoi")])
def test_joint_accuracy_uses_final_labels_for_every_scheduled_case(tmp_path, adapter, method):
    source = tmp_path / "inputs"
    source.mkdir()
    ids = sorted(GROUND_TRUTH)
    for index, pid in enumerate(ids[:4]):
        truth = GROUND_TRUTH[pid]
        labels = {
            "system_level": truth["system_level"].lower() if index != 2 else None,
            "fault_type": truth["fault_type"] if index != 1 else "wrong",
            "component": "wrong",
        }
        raw = ({"root_cause": labels} if method == "aoi" else
               {f"predicted_{key}": value for key, value in labels.items()})
        raw["success"] = index != 0
        if index == 3:
            raw["timed_out"] = True
        (source / f"{pid}.json").write_text(json.dumps(raw))
    (source / f"{ids[4]}.json").write_text("broken json")

    converted = tmp_path / "converted"
    adapter.convert_results(source, converted)
    summary = json.loads((converted / "batch_summary.json").read_text())
    total = len(ids)
    assert summary["problems"] == total
    assert summary["completed"] == 3
    assert summary["joint_hits"] == 1
    assert summary["joint_accuracy"] == summary["success_rate"] == 1 / total
    assert summary["fault_type_accuracy"] == summary["system_level_accuracy"] == 2 / total
    assert [row["success"] for row in summary["rows"]] == [True] + [False] * (total - 1)

    # A converted result can be rescored by either entry point.
    adapter.convert_results(converted, tmp_path / "rescore")
    assert json.loads((tmp_path / "rescore/batch_summary.json").read_text()) == summary
    case = run_external_problem(method, ids[0], tmp_path / "paper", converted, 1, "full")
    assert case["success"]
    paper = write_summary(tmp_path / "paper", [case, {"error": "missing"}], {"method": method})
    assert paper["success_rate"] == paper["joint_accuracy"] == 0.5
