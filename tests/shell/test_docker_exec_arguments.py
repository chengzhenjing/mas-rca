"""Commands must be interpreted by the debugging container's shell."""
import subprocess
import unittest
from unittest.mock import patch

from aiopslab.service.shell import Shell


class DockerExecArgumentsTest(unittest.TestCase):
    @patch('aiopslab.service.shell.subprocess.run')
    def test_substitution_and_quotes_are_passed_to_container(self, run):
        command = '''printf '%s' "$(hostname)"; kubectl get pods -o jsonpath='{.items[0].metadata.name}' '''
        run.return_value = subprocess.CompletedProcess([], 0, b'container-host', b'')
        self.assertEqual(Shell.docker_exec('kind-control-plane', command), 'container-host')
        self.assertEqual(run.call_args.args[0], ['docker', 'exec', 'kind-control-plane', 'sh', '-c', command])
        self.assertFalse(run.call_args.kwargs.get('shell', False))
