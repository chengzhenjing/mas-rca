from types import SimpleNamespace

import pytest

from aiopslab.service.shell import Shell


@pytest.mark.parametrize('stdout,stderr,code,expected', [
    (b'', b'No resources found in test-social-network namespace.\n', 0,
     'No resources found in test-social-network namespace.\n'),
    (b'{"items": []}', b'Warning: deprecated API\n', 0, '{"items": []}'),
    (b'', b'Error from server (Forbidden)', 1,
     '[ERROR] Docker command execution failed: Error from server (Forbidden)'),
])
def test_docker_shell_preserves_stderr_only_observation_without_corrupting_json(
    monkeypatch, stdout, stderr, code, expected,
):
    monkeypatch.setattr('aiopslab.service.shell.subprocess.run',
                        lambda *args, **kwargs: SimpleNamespace(stdout=stdout, stderr=stderr, returncode=code))
    assert Shell.docker_exec('kind-control-plane', 'kubectl get hpa') == expected
