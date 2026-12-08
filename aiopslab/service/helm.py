# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""Interface for Helm operations."""

import os
import shlex
import shutil
import subprocess
from pathlib import Path

from aiopslab.service.kubectl import KubeCtl


class Helm:
    @staticmethod
    def _run(arguments):
        arguments = [str(a) for a in arguments]
        executable = shutil.which("helm")
        if executable is None:
            local = Path.home() / "bin" / "helm"
            if local.is_file() and os.access(local, os.X_OK):
                executable = str(local)
        if executable is None:
            raise FileNotFoundError("Helm was not found. Install Helm or add its directory to PATH.")
        environment = None
        if os.environ.get("AIOPSLAB_DIAGNOSTIC_READ_ONLY") == "1" and arguments[0] in {"install", "uninstall", "upgrade"}:
            environment = os.environ.copy()
            environment.setdefault("HELM_QPS", "4")
            environment.setdefault("HELM_BURST_LIMIT", "8")
        result = subprocess.run(
            [executable, *arguments], capture_output=True, text=True, timeout=300, env=environment,
        )
        if result.returncode:
            raise RuntimeError(f"Helm {' '.join(arguments)} failed:\n{result.stderr.strip()}")
        return result.stdout

    @staticmethod
    def _validate_chart_path(chart_path, remote_chart):
        """Check that a local chart path exists, raising if not."""
        if not remote_chart and chart_path and not os.path.exists(chart_path):
            raise FileNotFoundError(
                f"Helm chart not found at: {chart_path}\n"
                "This is likely because git submodules were not cloned.\n"
                "Run: git submodule update --init --recursive"
            )

    @staticmethod
    def install(**args):
        """Install a chart, using bundled dependencies when available."""
        print("== Helm Install ==")
        chart_path = args.get("chart_path")
        remote_chart = args.get("remote_chart", False)
        Helm._validate_chart_path(chart_path, remote_chart)
        if not remote_chart:
            dependencies = Helm._run(["dependency", "list", str(chart_path)])
            if any(line.split()[-1:] == ["missing"] for line in dependencies.splitlines()):
                Helm._run(["dependency", "update", str(chart_path)])
        command = [
            "install", args.get("release_name"), str(chart_path),
            "-n", args.get("namespace"), "--create-namespace",
        ]
        if args.get("version"):
            command.extend(["--version", args["version"]])
        if args.get("extra_args"):
            command.extend(shlex.split(" ".join(args["extra_args"])))
        print(Helm._run(command))

    @staticmethod
    def uninstall(**args):
        """Uninstall a release if it exists."""
        print("== Helm Uninstall ==")
        release_name, namespace = args.get("release_name"), args.get("namespace")
        if not Helm.exists_release(release_name, namespace):
            print(f"Release {release_name} does not exist. Skipping uninstall.")
            return
        print(Helm._run(["uninstall", release_name, "-n", namespace]))

    @staticmethod
    def exists_release(release_name: str, namespace: str) -> bool:
        """Check release names exactly, including failed releases."""
        releases = Helm._run(["list", "-n", namespace, "--all", "--short"])
        return release_name in releases.splitlines()

    @staticmethod
    def assert_if_deployed(namespace: str):
        """Wait for all services in the application to be ready."""
        KubeCtl().wait_for_ready(namespace)
        return True

    @staticmethod
    def upgrade(**args):
        """Upgrade a Helm chart."""
        print("== Helm Upgrade ==")
        chart_path = args.get("chart_path")
        Helm._validate_chart_path(chart_path, args.get("remote_chart", False))
        command = ["upgrade", args.get("release_name"), str(chart_path), "-n", args.get("namespace")]
        if args.get("reuse_values", True):
            command.append("--reuse-values")
        if args.get("values_file"):
            command.extend(["-f", args["values_file"]])
        for key, value in args.get("set_values", {}).items():
            command.extend(["--set", f"{key}={value}"])
        print(Helm._run(command))

    @staticmethod
    def add_repo(name: str, url: str):
        """Add a Helm repository."""
        print(Helm._run(["repo", "add", name, url]))

    @staticmethod
    def status(release_name: str, namespace: str) -> str:
        """Get release status, raising on a failed Helm command."""
        if not release_name or not namespace:
            raise ValueError("Both release_name and namespace must be provided")
        return Helm._run(["status", release_name, "-n", namespace]).strip()
