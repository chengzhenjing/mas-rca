from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path

SERVER = Path(__file__).resolve().parents[1] / "scenario_augmentation" / "rca60" / "app" / "server.py"


def free_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def get(url, *, trace="test-trace", version="v1"):
    request = urllib.request.Request(url, headers={"X-Trace-Id": trace, "X-API-Version": version})
    try:
        with urllib.request.urlopen(request, timeout=2) as response:
            return response.status, json.loads(response.read() or b"{}")
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read() or b"{}")


class Process:
    def __init__(self, **env):
        self.port = env.pop("PORT", free_port())
        environment = os.environ.copy()
        environment.update({
            "SERVICE_NAME": "payment", "PORT": str(self.port),
            "MAIN_NEXT": "", "INDEPENDENT_NEXTS": "", "BACKGROUND_NEXT": "",
            "RCA_FORCE_NOT_READY": "0", "RCA_BUSINESS_ERROR": "0",
            "RCA_ACCEPT_VERSION": "v1", "RCA_LOAD_TARGET": "",
            **{key: str(value) for key, value in env.items()},
        })
        self.process = subprocess.Popen(
            [sys.executable, str(SERVER)], env=environment,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
        )
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            if self.process.poll() is not None:
                raise RuntimeError(self.process.stdout.read())
            try:
                status, _ = get(f"http://127.0.0.1:{self.port}/healthz")
                if status == 200:
                    return
            except OSError:
                time.sleep(0.05)
        self.stop()
        raise RuntimeError("RCA60 test server did not start")

    def url(self, path="/work"):
        return f"http://127.0.0.1:{self.port}{path}"

    def stop(self):
        if self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait(timeout=3)
        self.process.stdout.close()


class RCA60ApplicationTest(unittest.TestCase):
    def test_business_and_contract_errors_keep_process_ready(self):
        for env, expected, error in (
            ({"RCA_BUSINESS_ERROR": "500"}, 500, "business_processing_failed"),
            ({"RCA_ACCEPT_VERSION": "v2"}, 422, "api_version_mismatch"),
        ):
            with self.subTest(expected=expected):
                process = Process(**env)
                try:
                    self.assertEqual(get(process.url("/ready"))[0], 200)
                    status, body = get(process.url())
                    self.assertEqual(status, expected)
                    self.assertEqual(body["error"], error)
                finally:
                    process.stop()

    def test_readiness_failure_does_not_kill_business_process(self):
        process = Process(RCA_FORCE_NOT_READY="1")
        try:
            self.assertEqual(get(process.url("/healthz"))[0], 200)
            self.assertEqual(get(process.url("/ready"))[0], 503)
            self.assertEqual(get(process.url())[0], 200)
        finally:
            process.stop()

    def test_chain_healthy_then_payment_loss_propagates_to_frontend(self):
        payment = Process()
        frontend = Process(
            SERVICE_NAME="frontend", MAIN_NEXT=payment.url(),
            INDEPENDENT_NEXTS="", BACKGROUND_NEXT="",
        )
        try:
            status, body = get(frontend.url(), trace="chain-test")
            self.assertEqual(status, 200)
            self.assertEqual(body["main"]["status"], 200)
        finally:
            frontend.stop()
            payment.stop()
        payment = Process()
        frontend = Process(SERVICE_NAME="frontend", MAIN_NEXT=payment.url())
        try:
            payment.stop()
            status, body = get(frontend.url(), trace="chain-failure")
            self.assertEqual(status, 503)
            self.assertIn("error", body["main"]["body"])
        finally:
            frontend.stop()

    def test_probe_exit_code_distinguishes_business_failure(self):
        process = Process(RCA_BUSINESS_ERROR="500")
        try:
            result = subprocess.run(
                [sys.executable, str(SERVER), "--probe", process.url()],
                text=True, capture_output=True, check=False,
            )
            self.assertEqual(result.returncode, 3)
            payloads = [json.loads(line) for line in result.stdout.splitlines()]
            probe = next(item for item in payloads if item.get("probe") == "frontend_business")
            self.assertEqual(probe["status"], 500)
        finally:
            process.stop()


if __name__ == "__main__":
    unittest.main()
