"""Shell observations must follow the worker's selected kind cluster."""

import os
import unittest
from unittest.mock import patch

from aiopslab.service.shell import Shell


class TestKindClusterRouting(unittest.TestCase):
    def _run(self, cluster=None):
        env = {} if cluster is None else {"AIOPSLAB_CLUSTER": cluster}
        with (
            patch.dict(os.environ, env, clear=False),
            patch("aiopslab.service.shell.config.get", return_value="kind"),
            patch.object(Shell, "docker_exec", return_value="ok") as docker_exec,
        ):
            if cluster is None:
                os.environ.pop("AIOPSLAB_CLUSTER", None)
            self.assertEqual(Shell.exec("kubectl get pods", timeout=17), "ok")
        return docker_exec

    def test_default_kind_cluster(self):
        self._run().assert_called_once_with(
            "kind-control-plane", "kubectl get pods", timeout=17
        )

    def test_selected_parallel_cluster(self):
        self._run("aiops-d").assert_called_once_with(
            "aiops-d-control-plane", "kubectl get pods", timeout=17
        )


if __name__ == "__main__":
    unittest.main()
