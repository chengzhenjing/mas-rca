"""Do not score models when an environment fails to reproduce a fault."""
import unittest
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch
from run_analysis import validate_injected_fault


class AnalysisFaultValidationTest(unittest.TestCase):
    def setUp(self):
        self.kubectl = Mock()
        self.orch = NS(kubectl=self.kubectl, session=NS(problem=NS(namespace='test')))

    def test_zero_replica_fault(self):
        self.kubectl.get_deployment.return_value = NS(spec=NS(replicas=0), status=NS(available_replicas=None))
        self.assertTrue(validate_injected_fault(self.orch, 'scale_pod_zero_social_net-analysis-1')['valid'])

    def test_selector_must_reference_nonexistent_node(self):
        self.kubectl.get_deployment.return_value = NS(spec=NS(template=NS(spec=NS(node_selector={'kubernetes.io/hostname':'kind-worker'}))))
        self.kubectl.core_v1_api.list_node.return_value = NS(items=[NS(metadata=NS(name='kind-worker'))])
        self.assertFalse(validate_injected_fault(self.orch, 'assign_to_non_existent_node_social_net-analysis-1')['valid'])

    def test_healthy_storage_redeployment_is_not_a_fault(self):
        api = self.kubectl.core_v1_api
        api.list_namespaced_persistent_volume_claim.return_value = NS(items=[NS(metadata=NS(name='db-pvc'),status=NS(phase='Bound'))])
        api.list_namespaced_pod.return_value = NS(items=[NS()])
        self.kubectl._pod_is_ready_or_succeeded.return_value = True
        api.list_namespaced_event.return_value = NS(items=[])
        evidence = validate_injected_fault(self.orch, 'redeploy_without_PV-analysis-1')
        self.assertFalse(evidence['valid'])
        self.assertTrue(evidence['all_pods_ready'])

    @patch('run_analysis.time.monotonic',side_effect=[0,61])
    def test_persistent_unbound_claim_is_recorded(self, clock):
        api = self.kubectl.core_v1_api
        api.list_namespaced_persistent_volume_claim.return_value = NS(items=[NS(metadata=NS(name='db-pvc'),status=NS(phase='Pending'))])
        api.list_namespaced_pod.return_value = NS(items=[NS()])
        self.kubectl._pod_is_ready_or_succeeded.return_value = False
        api.list_namespaced_event.return_value = NS(items=[])
        evidence = validate_injected_fault(self.orch, 'redeploy_without_PV-analysis-1')
        self.assertTrue(evidence['valid'])
        self.assertEqual(evidence['pending_pvcs'],['db-pvc'])
