"""Test the expert catalogs used by the current paper experiment runner."""

import unittest

from paper_experiments.common import load_roles


class TestClassificationSwitch(unittest.TestCase):
    def test_supported_classifications_load_nonempty_role_sets(self):
        for classification in (
            "system_layer", "fault_type", "observability", "channels", "trioxpert", "mabc",
        ):
            with self.subTest(classification=classification):
                self.assertTrue(load_roles(classification))

    def test_load_default_classification(self):
        role_ids = [role.id for role in load_roles()]
        self.assertIn("k8s_control_plane", role_ids)
        self.assertIn("infra_host", role_ids)
        self.assertIn("container_runtime", role_ids)

    def test_load_fault_type_classification(self):
        role_ids = [role.id for role in load_roles("fault_type")]
        self.assertIn("config_release_error", role_ids)
        self.assertIn("resource_exhaustion", role_ids)
        self.assertIn("scheduling_startup_failure", role_ids)
        self.assertIn("network_service_discovery", role_ids)
        self.assertIn("auth_permission", role_ids)
        self.assertIn("dependency_exception", role_ids)
        self.assertEqual(len(role_ids), 6)

    def test_load_observability_classification(self):
        role_ids = [role.id for role in load_roles("observability")]
        self.assertIn("metrics_resource_expert", role_ids)
        self.assertIn("logs_expert", role_ids)
        self.assertIn("traces_topology_expert", role_ids)
        self.assertIn("config_expert", role_ids)
        self.assertIn("runtime_state_expert", role_ids)
        self.assertIn("k8s_events_expert", role_ids)
        self.assertNotIn("metrics_expert", role_ids)
        self.assertNotIn("resource_expert", role_ids)
        self.assertNotIn("traces_expert", role_ids)
        self.assertNotIn("topology_expert", role_ids)
        self.assertEqual(len(role_ids), 6)

    def test_load_invalid_classification(self):
        with self.assertRaisesRegex(ValueError, "Unknown classification: nonexistent"):
            load_roles("nonexistent")

    def test_primary_classifications_have_distinct_roles(self):
        layer = {role.id for role in load_roles("system_layer")}
        fault = {role.id for role in load_roles("fault_type")}
        observability = {role.id for role in load_roles("observability")}
        self.assertFalse(layer & fault)
        self.assertFalse(layer & observability)
        self.assertFalse(fault & observability)


if __name__ == "__main__":
    unittest.main()
