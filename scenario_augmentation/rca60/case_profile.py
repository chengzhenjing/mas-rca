"""Derive matched-background RCA60 cases from an immutable source plan."""

from __future__ import annotations

import copy
import hashlib
import os

MATCHED_BRANCH = "matched_branch_v1"


def active_profile() -> str:
    return os.environ.get("RCA60_CASE_PROFILE", "")


def profile_episode(source: dict, profile: str | None) -> dict:
    if not profile:
        return source
    if profile != MATCHED_BRANCH:
        raise ValueError(f"Unknown RCA60 case profile: {profile}")

    row = copy.deepcopy(source)
    topology = row["topology"]
    if len(topology["main_chain"]) < 3:
        raise ValueError("The matched-branch profile requires at least two hops on the main chain")
    if not topology["background_chain"]:
        topology["background_chain"] = ["background-1", "background-2"]
        topology["services"].extend(topology["background_chain"])
        topology["edges"].extend([["frontend", "background-1"], ["background-1", "background-2"]])
    aliases = {
        name: "svc-" + hashlib.sha256(f"{profile}:{row['group_id']}:{name}".encode()).hexdigest()[:8]
        for name in topology["services"] if name != "frontend"
    }
    aliases["frontend"] = "frontend"
    if len(set(aliases.values())) != len(aliases):
        raise ValueError("The case profile generated colliding service names")
    for key in ("main_chain", "independent_branches", "background_chain", "services"):
        topology[key] = [aliases[name] for name in topology[key]]
    topology["edges"] = [[aliases[left], aliases[right]] for left, right in topology["edges"]]
    positions = topology["main_chain"][2:]
    digest = hashlib.sha256(f"{profile}:target:{row['episode_id']}".encode()).digest()
    target = positions[int.from_bytes(digest[:4], "big") % len(positions)]
    row["ground_truth"]["component"]["name"] = target
    row["faults"][0]["component"]["name"] = target
    row["incident_ticket"]["services"] = sorted(topology["services"])
    row["case_profile"] = profile
    return row
