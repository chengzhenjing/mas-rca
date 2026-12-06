"""Regression checks for deployment failures and workload completion."""
import subprocess
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from aiopslab.service.helm import Helm
from aiopslab.service.kubectl import KubeCtl
from aiopslab.service.telemetry.prometheus import Prometheus
from aiopslab.generators.workload.wrk import Wrk


class HelmTest(unittest.TestCase):
    def test_fault_upgrade_preserves_existing_platform_overrides(self):
        with patch.object(Helm, '_validate_chart_path'), patch.object(Helm, '_run', return_value='updated') as run:
            Helm.upgrade(release_name='demo', chart_path='/tmp/chart', namespace='test',
                         set_values={'mongodb.tls.mode': 'requireTLS'})
        command = run.call_args.args[0]
        self.assertIn('--reuse-values', command)
        self.assertIn('mongodb.tls.mode=requireTLS', command)

    @patch('aiopslab.service.helm.subprocess.run')
    @patch('aiopslab.service.helm.shutil.which', return_value='/tmp/tools/helm')
    def test_install_preserves_spaces_and_uses_bundled_dependencies(self, which, run):
        run.side_effect = [
            subprocess.CompletedProcess([], 0, 'NAME VERSION REPOSITORY STATUS\nredis 1.0 local unpacked\n', ''),
            subprocess.CompletedProcess([], 0, 'deployed', ''),
        ]
        with patch.object(Helm, '_validate_chart_path'):
            Helm.install(release_name='demo', chart_path='/tmp/my chart', namespace='test')
        self.assertEqual(len(run.call_args_list), 2)
        self.assertIn('/tmp/my chart', run.call_args.args[0])

    @patch('aiopslab.service.helm.subprocess.run')
    @patch('aiopslab.service.helm.shutil.which', return_value='/tmp/tools/helm')
    def test_failed_command_reports_stderr(self, which, run):
        run.return_value = subprocess.CompletedProcess([], 1, '', 'cannot connect to cluster')
        with self.assertRaisesRegex(RuntimeError, 'cannot connect to cluster'):
            Helm._run(['list'])

    def test_release_lookup_does_not_match_name_substrings(self):
        with patch.object(Helm, '_run', return_value='demo-other\n'):
            self.assertFalse(Helm.exists_release('demo', 'test'))


class PrometheusTest(unittest.TestCase):
    def test_claim_uses_observe_namespace_and_configured_storage(self):
        prom = Prometheus()
        with patch('aiopslab.service.telemetry.prometheus.config') as config, patch(
            'aiopslab.service.telemetry.prometheus.client.CoreV1Api'
        ) as api:
            config.get.return_value = 'standard'
            prom._apply_pvc()
        namespace, claim = api.return_value.create_namespaced_persistent_volume_claim.call_args.args
        self.assertEqual(namespace, 'observe')
        self.assertEqual(claim['metadata']['namespace'], 'observe')
        self.assertEqual(claim['spec']['storageClassName'], 'standard')

    @patch('aiopslab.service.telemetry.prometheus.KubeCtl')
    def test_claim_deletion_does_not_block_on_pod_termination(self, kubectl):
        kubectl.return_value.exec_command.side_effect = ['prometheus-pvc', None]

        Prometheus()._delete_pvc()

        delete_command = kubectl.return_value.exec_command.call_args_list[1].args[0]
        self.assertIn('--wait=false', delete_command)
        self.assertIn('--ignore-not-found', delete_command)
        self.assertNotIn('--timeout=', delete_command)

    @patch('aiopslab.service.telemetry.prometheus.time.sleep')
    def test_deploy_waits_for_terminating_claim_to_disappear(self, sleep):
        prom = Prometheus()
        with patch.object(prom, '_pvc_exists', side_effect=[True, False]) as exists:
            prom._wait_for_pvc_deleted('prometheus-pvc')
        self.assertEqual(exists.call_count, 2)
        sleep.assert_called_once_with(2)

    @patch('aiopslab.service.telemetry.prometheus.KubeCtl')
    @patch('aiopslab.service.telemetry.prometheus.Helm.status')
    def test_deployed_release_without_pods_is_not_running(self, status, kubectl):
        status.return_value = 'NAME: prometheus\nSTATUS: deployed\n'
        kubectl.return_value.list_pods.return_value = SimpleNamespace(items=[])
        self.assertFalse(Prometheus()._is_prometheus_running())


class KubectlCommandTest(unittest.TestCase):
    @patch('aiopslab.service.kubectl.subprocess.run')
    def test_checked_command_reports_install_failure(self, run):
        run.side_effect = subprocess.CalledProcessError(
            1, 'kubectl apply', stderr=b'lookup openebs.github.io: no such host'
        )
        kubectl = KubeCtl.__new__(KubeCtl)
        with self.assertRaisesRegex(RuntimeError, 'no such host'):
            kubectl.exec_command('kubectl apply', check=True)


class WorkloadTest(unittest.TestCase):
    def setUp(self):
        self.wrk = Wrk.__new__(Wrk)
        self.wrk.duration = 10
        self.api = Mock()

    @patch('aiopslab.generators.workload.wrk.time.sleep')
    def test_ready_pod_does_not_mean_job_completed(self, sleep):
        self.api.read_namespaced_job_status.side_effect = [
            SimpleNamespace(status=SimpleNamespace(ready=1, succeeded=None, conditions=None)),
            SimpleNamespace(status=SimpleNamespace(ready=0, succeeded=1, conditions=None)),
        ]
        self.wrk.wait_for_job(self.api, 'wrk2-job', 'default')
        self.assertEqual(self.api.read_namespaced_job_status.call_count, 2)
        sleep.assert_called_once()

    def test_failed_job_raises(self):
        self.api.read_namespaced_job_status.return_value = SimpleNamespace(
            status=SimpleNamespace(succeeded=None, conditions=[SimpleNamespace(type='Failed', status='True')])
        )
        with self.assertRaisesRegex(RuntimeError, 'kubectl logs'):
            self.wrk.wait_for_job(self.api, 'wrk2-job', 'default')

    @patch('aiopslab.generators.workload.wrk.time.monotonic', side_effect=[0, 301])
    def test_pending_job_has_bounded_wait(self, monotonic):
        with self.assertRaises(TimeoutError):
            self.wrk.wait_for_job(self.api, 'wrk2-job', 'default', timeout=300)
