"""Resolve a target change only when the benchmark defines its fault semantics."""

ASSIGN_NODE = "assign_to_non_existent_node_social_net-analysis-1"
SINGLE_REPLICA_SUFFIX = "-single-replica"


def single_replica_name(service: str) -> str:
    """Return the stable faulty Deployment name used by single-replica episodes."""
    return f"{service[:63 - len(SINGLE_REPLICA_SUFFIX)]}{SINGLE_REPLICA_SUFFIX}".rstrip("-")


def resolve_target(base_id, target, seed, registered_ids):
    if target == "native" or (target == "single_replica" and base_id == ASSIGN_NODE):
        return base_id
    if target == "alternate_service":
        family, _, _ = base_id.rpartition("-analysis-")
        peers = sorted(
            pid
            for pid in registered_ids
            if pid != base_id and pid.rpartition("-analysis-")[0] == family
        )
        if peers:
            return peers[seed % len(peers)]
        raise ValueError(f"No registered equivalent target for {base_id}")
    raise ValueError(f"Unsupported target {target} for {base_id}")
