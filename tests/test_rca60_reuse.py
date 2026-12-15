from copy import deepcopy
from pathlib import Path

import pytest


def test_legacy_route_upgrade_reuses_only_unchanged_telemetry(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from reuse_rca60_background_runs import ROUTE_OBSERVATION_UPGRADE, TELEMETRY_CODE, reusable, run_key

    modes = {"standard": "0", "masked": "1", "route": "routes_visible", "unspecified": None}
    jobs = [
        {"case": case, "cohort": "dual", "arm": "full_paired",
         "environment": {"RCA60_TELEMETRY_GAP": mode} if mode is not None else {}}
        for case, mode in modes.items()
    ]
    source = {"jobs": jobs, "memory_predecessors": {}, "full_inputs": {},
              "code_sha256": {TELEMETRY_CODE: ROUTE_OBSERVATION_UPGRADE[0], "other.py": "same"}}
    target = deepcopy(source)
    target["code_sha256"][TELEMETRY_CODE] = ROUTE_OBSERVATION_UPGRADE[1]
    design = ({"dual": {case: {"episode_id": case} for case in modes}}, {})
    keys = {run_key(job) for job in jobs}

    with pytest.raises(ValueError, match="diagnostic source code differs"):
        reusable(source, target, design, design, keys)
    assert reusable(source, target, design, design, keys, allow_legacy_telemetry=True) == {
        "standard:full_paired", "masked:full_paired",
    }

    target["jobs"][0]["environment"]["RCA60_TELEMETRY_GAP"] = "routes_visible"
    assert reusable(source, target, design, design, keys, allow_legacy_telemetry=True) == {"masked:full_paired"}
    target["code_sha256"]["other.py"] = "changed"
    with pytest.raises(ValueError, match="diagnostic source code differs"):
        reusable(source, target, design, design, keys, allow_legacy_telemetry=True)
