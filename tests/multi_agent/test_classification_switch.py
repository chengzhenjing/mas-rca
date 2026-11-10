"""Test switching between different expert classification schemes."""

import unittest

from aiopslab.multi_agent.experts import CLASSIFICATIONS, load_expert_pool


class TestClassificationSwitch(unittest.TestCase):
    """Test loading different classification schemes."""

    def test_list_available_classifications(self):
        """Should list all available classification schemes."""
        expected = {'system_layer', 'fault_type', 'observability'}
        self.assertEqual(set(CLASSIFICATIONS.keys()), expected)

    def test_load_default_classification(self):
        """Should load system_layer by default."""
        pool = load_expert_pool()
        self.assertEqual(pool.classification, 'system_layer')
        role_ids = [r.id for r in pool.roles]
        self.assertIn('k8s_control_plane', role_ids)
        self.assertIn('infra_host', role_ids)
        self.assertIn('container_runtime', role_ids)

    def test_load_fault_type_classification(self):
        """Should load fault_type classification."""
        pool = load_expert_pool(classification='fault_type')
        self.assertEqual(pool.classification, 'fault_type')
        role_ids = [r.id for r in pool.roles]
        self.assertIn('config_release_error', role_ids)
        self.assertIn('resource_exhaustion', role_ids)
        self.assertIn('scheduling_startup_failure', role_ids)
        self.assertIn('network_service_discovery', role_ids)
        self.assertIn('auth_permission', role_ids)
        self.assertIn('dependency_exception', role_ids)
        self.assertEqual(len(pool.roles), 6)

    def test_load_observability_classification(self):
        """Should load observability classification."""
        pool = load_expert_pool(classification='observability')
        self.assertEqual(pool.classification, 'observability_pillars')
        role_ids = [r.id for r in pool.roles]
        # Core observability pillars
        self.assertIn('metrics_expert', role_ids)
        self.assertIn('logs_expert', role_ids)
        self.assertIn('traces_expert', role_ids)
        self.assertIn('topology_expert', role_ids)
        # Extended observability dimensions
        self.assertIn('config_expert', role_ids)
        self.assertIn('runtime_state_expert', role_ids)
        self.assertIn('k8s_events_expert', role_ids)
        self.assertIn('resource_expert', role_ids)
        self.assertEqual(len(pool.roles), 8)


    def test_load_invalid_classification(self):
        """Should raise ValueError for unknown classification."""
        with self.assertRaises(ValueError) as ctx:
            load_expert_pool(classification='nonexistent')
        self.assertIn("Unknown classification 'nonexistent'", str(ctx.exception))
        self.assertIn('system_layer', str(ctx.exception))
        self.assertIn('fault_type', str(ctx.exception))

    def test_explicit_path_overrides_classification(self):
        """Should use explicit path even when classification is provided."""
        # This should load fault_type.yaml, not default
        import importlib.resources
        path = importlib.resources.files('aiopslab.multi_agent.experts').joinpath(
            'catalogs/fault_type.yaml'
        )
        pool = load_expert_pool(path=path, classification='system_layer')
        self.assertEqual(pool.classification, 'fault_type')

    def test_different_pools_have_different_roles(self):
        """Should verify that different classifications have distinct role sets."""
        pool_layer = load_expert_pool(classification='system_layer')
        pool_fault = load_expert_pool(classification='fault_type')
        pool_obs = load_expert_pool(classification='observability')

        # Get all role IDs
        ids_layer = {r.id for r in pool_layer.roles}
        ids_fault = {r.id for r in pool_fault.roles}
        ids_obs = {r.id for r in pool_obs.roles}

        # Verify they are distinct (no overlapping role IDs)
        self.assertEqual(len(ids_layer & ids_fault), 0)
        self.assertEqual(len(ids_layer & ids_obs), 0)
        self.assertEqual(len(ids_fault & ids_obs), 0)


if __name__ == '__main__':
    unittest.main()
