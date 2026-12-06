from __future__ import annotations

import copy
import json
import os
from pathlib import Path
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import yaml

from scenario_augmentation.rca60.design import DEFAULT_OUTPUT, SUPPORTED_MECHANISMS
from scenario_augmentation.rca60.manifests import manifest_for_episode
from scenario_augmentation.rca60.runtime import EPISODE_ANNOTATION, RCA60Runtime, fault_patch


class FakeKubectl:
    """Small stateful kubectl double covering all seven inject/recover paths."""

    def __init__(self, row):
        self.row = row
        resources = manifest_for_episode(row)
        self.baseline = {
            kind: copy.deepcopy(next(item for item in resources if item["kind"].lower() == kind and item["metadata"]["name"] == "payment"))
            for kind in ("service", "deployment")
        }
        self.state = copy.deepcopy(self.baseline)
        self.commands = []
        self.status = 200
        self.pod_present = True
        self.pod_ready = True
        self.endpoints = {}
        self._set_endpoints(ready=True, port=8080)

    def _set_endpoints(self, *, ready, port=8080, not_ready=False):
        subset = {"ports": [{"port": port}]}
        if ready:
            subset["addresses"] = [{"ip": "10.0.0.8"}]
        if not_ready:
            subset["notReadyAddresses"] = [{"ip": "10.0.0.8"}]
        self.endpoints = {"subsets": [subset] if ready or not_ready else []}

    def _result(self, stdout="", returncode=0):
        return SimpleNamespace(stdout=stdout, stderr="", returncode=returncode, args=[])

    def _container(self):
        return self.state["deployment"]["spec"]["template"]["spec"]["containers"][0]

    def _env(self, name, value):
        for item in self._container()["env"]:
            if item["name"] == name:
                item["value"] = value
                return
        self._container()["env"].append({"name": name, "value": value})

    def _patch(self, kind, patch):
        self.state[kind].setdefault("metadata", {}).setdefault("annotations", {})[EPISODE_ANNOTATION] = self.row["episode_id"]
        mechanism = self.row["faults"][0]["mechanism"]
        if mechanism == "service_target_port":
            self.state[kind]["spec"]["ports"][0]["targetPort"] = 18080
            self._set_endpoints(ready=True, port=18080)
            self.status = 503
        elif mechanism == "service_selector":
            self.state[kind]["spec"]["selector"] = {"app": "payment-missing"}
            self._set_endpoints(ready=False)
            self.status = 503
        elif mechanism == "scale_to_zero":
            self.state[kind]["spec"]["replicas"] = 0
            self.pod_present = False
            self._set_endpoints(ready=False)
            self.status = 503
        elif mechanism == "readiness_probe_failure":
            self._env("RCA_FORCE_NOT_READY", "1")
            self.pod_ready = False
            self._set_endpoints(ready=False, not_ready=True)
            self.status = 503
        elif mechanism == "business_http_500":
            self._env("RCA_BUSINESS_ERROR", "500")
            self.status = 500
        elif mechanism == "process_listen_port":
            self._env("PORT", "18080")
            self._container()["ports"][0]["containerPort"] = 18080
            self._container()["readinessProbe"]["httpGet"]["port"] = 18080
            self._container()["livenessProbe"]["httpGet"]["port"] = 18080
            self._set_endpoints(ready=True, port=8080)
            self.status = 503
        elif mechanism == "api_contract_v1_v2":
            self._env("RCA_ACCEPT_VERSION", "v2")
            self.status = 422

    def run(self, args, *, check=True):
        self.commands.append((args, check))
        command = args[2:]
        if command[0] == "get" and command[1] in {"service", "deployment"}:
            return self._result(json.dumps(self.state[command[1]]))
        if command[0] == "get" and command[1] == "pods":
            pods = [{
                "metadata": {"name": "payment-pod", "labels": {"app": "payment"}},
                "status": {"phase": "Running", "containerStatuses": [{"ready": self.pod_ready}]},
            }] if self.pod_present else []
            return self._result(json.dumps({"items": pods}))
        if command[0] == "get" and command[1] == "endpoints":
            return self._result(json.dumps(self.endpoints))
        if command[0] == "exec":
            payload = {"probe": "frontend_business", "trace_id": "fake-trace", "status": self.status}
            return self._result(json.dumps(payload) + "\n", returncode=0 if self.status == 200 else 3)
        if command[0] == "patch":
            self._patch(command[1], json.loads(command[-1]))
            return self._result()
        if command[0] == "apply":
            self.state = copy.deepcopy(self.baseline)
            self.status = 200
            self.pod_present = True
            self.pod_ready = True
            self._set_endpoints(ready=True, port=8080)
            return self._result()
        if command[0] == "annotate":
            self.state[command[1]].get("metadata", {}).get("annotations", {}).pop(EPISODE_ANNOTATION, None)
            return self._result()
        if command[0] in {"wait", "delete"}:
            return self._result()
        raise AssertionError(f"Unexpected kubectl command: {args}")


class RCA60RuntimeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        plan = yaml.safe_load((DEFAULT_OUTPUT / "plan.yaml").read_text(encoding="utf-8"))
        cls.rows = plan["episodes"]
        cls.by_mechanism = {row["faults"][0]["mechanism"]: row for row in cls.rows}

    def test_every_selected_mechanism_injects_and_recovers(self):
        self.assertEqual(set(self.by_mechanism), set(SUPPORTED_MECHANISMS))
        expected_status = {
            "business_http_500": 500,
            "api_contract_v1_v2": 422,
        }
        for mechanism, row in self.by_mechanism.items():
            with self.subTest(mechanism=mechanism):
                fake = FakeKubectl(row)
                runtime = RCA60Runtime(row, executor=fake, poll_seconds=0, timeout_seconds=0.01)
                result = runtime.inject()
                self.assertTrue(result["baseline"]["passed"])
                self.assertTrue(result["injected"]["passed"])
                self.assertEqual(result["injected"]["entry_probe"]["status"], expected_status.get(mechanism, 503))
                recovered = runtime.recover()
                self.assertTrue(recovered["passed"])
                self.assertEqual(recovered["verification"]["entry_probe"]["status"], 200)
                self.assertIsNone(fake.state["service"]["metadata"].get("annotations", {}).get(EPISODE_ANNOTATION))
                self.assertIsNone(fake.state["deployment"]["metadata"].get("annotations", {}).get(EPISODE_ANNOTATION))
                patches = [args for args, _ in fake.commands if args[2] == "patch"]
                self.assertEqual(len(patches), 1)

    def test_background_negative_control_stays_visible_without_driving_the_entry_failure(self):
        from aiopslab.orchestrator.problems.registry import ProblemRegistry

        row = next(row for row in self.rows if row["group_id"] == "g026")

        class BackgroundControlKubectl(FakeKubectl):
            def run(self, args, *, check=True):
                if args[2] == "apply":
                    resources = list(yaml.safe_load_all(Path(args[-1]).read_text(encoding="utf-8")))
                    control = next(resource for resource in resources if resource["kind"] == "Deployment"
                                   and resource["metadata"]["name"] == "background-1")
                    variables = RCA60Runtime._container(control)["env"]
                    self.background_status = int(next(x["value"] for x in variables if x["name"] == "RCA_BUSINESS_ERROR"))
                if args[2] == "exec":
                    return self._result(json.dumps({
                        "probe": "frontend_business", "trace_id": "fake-trace", "status": self.status,
                        "body": {"side": [{"peer": "http://background-1:8080/work", "kind": "background",
                                           "status": self.background_status}]},
                    }))
                return super().run(args, check=check)

        fake = BackgroundControlKubectl(row)
        with patch.dict(os.environ, {"RCA60_BACKGROUND_NEGATIVE_CONTROL": "1"}):
            runtime = RCA60Runtime(row, executor=fake, poll_seconds=0, timeout_seconds=0.01)
            summary = ProblemRegistry().get_problem_instance(row["problem_id"]).app.get_app_summary()
        self.assertNotIn("main chain", summary)
        baseline = runtime.deploy()
        injected = runtime.inject()["injected"]
        recovered = runtime.recover()["verification"]
        self.assertEqual([phase["entry_probe"]["status"] for phase in (baseline, injected, recovered)], [200, 503, 200])
        for phase in (baseline, injected, recovered):
            self.assertEqual(phase["entry_probe"]["negative_control"]["statuses"], [500])
            self.assertTrue(phase["passed"])

    def test_patch_shapes_preserve_required_pod_states(self):
        readiness = fault_patch(self.by_mechanism["readiness_probe_failure"])[1]
        env = readiness["spec"]["template"]["spec"]["containers"][0]["env"]
        self.assertEqual(env, [{"name": "RCA_FORCE_NOT_READY", "value": "1"}])
        process = fault_patch(self.by_mechanism["process_listen_port"])[1]
        container = process["spec"]["template"]["spec"]["containers"][0]
        self.assertEqual(container["readinessProbe"]["httpGet"]["port"], 18080)
        self.assertEqual(container["livenessProbe"]["httpGet"]["port"], 18080)
        resources = manifest_for_episode(self.by_mechanism["process_listen_port"])
        baseline_deployment = next(
            resource for resource in resources
            if resource["kind"] == "Deployment" and resource["metadata"]["name"] == "payment"
        )
        baseline_container = baseline_deployment["spec"]["template"]["spec"]["containers"][0]
        merged_ports = baseline_container["ports"] + container["ports"]
        self.assertEqual(len({port["name"] for port in merged_ports}), len(merged_ports))
        self.assertIn(18080, [port["containerPort"] for port in merged_ports])
        target = fault_patch(self.by_mechanism["service_target_port"])[1]
        self.assertEqual(target["spec"]["ports"][0]["port"], 8080)
        self.assertEqual(target["spec"]["ports"][0]["targetPort"], 18080)

    def test_refuses_unimplemented_delay_and_overlapping_episode(self):
        row = copy.deepcopy(self.rows[0])
        row["faults"][0]["mechanism"] = "edge_delay"
        with self.assertRaisesRegex(ValueError, "未实现"):
            fault_patch(row)
        with self.assertRaisesRegex(ValueError, "只接受一个已实现"):
            RCA60Runtime(row, executor=FakeKubectl(self.rows[0]))
        row = copy.deepcopy(self.rows[0])
        fake = FakeKubectl(row)
        fake.state["deployment"]["metadata"].setdefault("annotations", {})[EPISODE_ANNOTATION] = "rca-other"
        runtime = RCA60Runtime(row, executor=fake)
        with self.assertRaisesRegex(RuntimeError, "拒绝覆盖"):
            runtime.inject()

    def test_probe_requires_structured_business_result(self):
        row = self.rows[0]
        fake = FakeKubectl(row)
        original = fake.run
        def malformed(args, *, check=True):
            if args[2] == "exec":
                return SimpleNamespace(stdout="connection refused", stderr="", returncode=1, args=[])
            return original(args, check=check)
        fake.run = malformed
        runtime = RCA60Runtime(row, executor=fake)
        with self.assertRaisesRegex(RuntimeError, "结构化结果"):
            runtime.probe()

    def test_first_deploy_allows_missing_namespace(self):
        row = self.rows[0]
        fake = FakeKubectl(row)
        original = fake.run
        missing = {"value": True}
        def run(args, *, check=True):
            if missing["value"] and args[2] == "get" and args[3] in {"service", "deployment"}:
                return SimpleNamespace(stdout="", stderr='Error from server (NotFound): namespaces "rca60-g001" not found', returncode=1, args=[])
            if args[2] == "apply":
                missing["value"] = False
            return original(args, check=check)
        fake.run = run
        runtime = RCA60Runtime(row, executor=fake, poll_seconds=0, timeout_seconds=0.01)
        result = runtime.deploy()
        self.assertTrue(result["passed"])
        self.assertFalse(missing["value"])

    def test_delete_allows_slow_namespace_cleanup(self):
        row = self.rows[0]
        fake = FakeKubectl(row)
        runtime = RCA60Runtime(row, executor=fake)
        result = runtime.delete()
        self.assertTrue(result["deleted"])
        delete_commands = [args for args, _ in fake.commands if args[2] == "delete"]
        self.assertEqual(len(delete_commands), 1)
        self.assertIn("--timeout=300s", delete_commands[0])


if __name__ == "__main__":
    unittest.main()
