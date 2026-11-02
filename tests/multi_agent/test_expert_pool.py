import pytest

from aiopslab.multi_agent.experts import ExpertPool, ExpertRole, load_expert_pool


def test_default_pool():
    pool = load_expert_pool()
    assert pool.classification == "system_layer"
    assert [role.id for role in pool.roles] == [
        "k8s_control_plane", "infra_host", "container_runtime",
        "app_service", "network_mesh", "db_middleware",
    ]
    assert all(role.description for role in pool.roles)
    assert pool.get_role("k8s_control_plane") == pool.roles[0]


def test_unknown_role():
    with pytest.raises(KeyError):
        load_expert_pool().get_role("unknown")


def test_load_config_file(tmp_path):
    path = tmp_path / "roles.yaml"
    path.write_text("classification: system_layer\nroles:\n  - id: infra_host\n    description: Host expert\n")
    assert load_expert_pool(path).roles == (ExpertRole("infra_host", "Host expert"),)


def test_duplicate_roles():
    role = ExpertRole("infra_host", "Host expert")
    with pytest.raises(ValueError, match="unique"):
        ExpertPool("system_layer", (role, role))
