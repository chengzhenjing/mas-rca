from __future__ import annotations

import json
import unittest
from unittest.mock import patch

import pytest
import yaml

from scenario_augmentation.rca60.design import DEFAULT_OUTPUT
from scenario_augmentation.rca60.observations import CALL_CHAIN, ROUTES_VISIBLE_GAP, RCA60ObservationBackend, scoped_roles
from paper_experiments.common import Role, load_roles
from scripts.audit_rca60_reporter_only_traces import audit


@pytest.mark.parametrize("retained_origin", ["frontend", "hidden-service"])
def test_trace_audit_checks_complete_origins_in_trimmed_output(tmp_path, retained_origin):
    case = {"episode_id": "example", "visible_application_logs": ["frontend"]}
    manifest = tmp_path / "cases.json"
    manifest.write_text(json.dumps({"cases": [case]}))
    (tmp_path / "cohort.json").write_text(json.dumps({
        "cases": ["example"], "observation_scope": "reporter_only",
    }))
    trace = tmp_path / "trace.json"
    output = ('{"trace_count": 1, "traces": [{"_log_service":"svc-\n'
              '...[OUTPUT TRIMMED]...\nrequest_received"}, '
              f'{{"_log_service":{json.dumps(retained_origin)}}}]}}')
    response = {"tool": CALL_CHAIN, "parameters": {"service": "frontend"}, "output": output}
    trace.write_text(json.dumps({"llm_calls": [{"messages": [
        {"role": "tool", "content": json.dumps(response)},
    ]}]}))
    (tmp_path / "status.json").write_text(json.dumps({"runs": {"run": {
        "status": "completed", "case": "example", "trace_path": str(trace),
    }}}))

    result = audit(tmp_path, manifest)
    assert result["counts"]["trace_log_origins"] == 1
    expected = [("run", CALL_CHAIN, "out-of-scope trace evidence")] if retained_origin != "frontend" else []
    assert result["violations"] == expected


class Native:
    tools = []

    async def execute(self, name, parameters):
        raise AssertionError("Native telemetry must not be used for RCA60")


class RCA60ObservationTest(unittest.IsolatedAsyncioTestCase):
    @classmethod
    def setUpClass(cls):
        plan = yaml.safe_load((DEFAULT_OUTPUT / "plan.yaml").read_text(encoding="utf-8"))
        cls.row = plan["episodes"][0]

    def backend(self):
        return RCA60ObservationBackend(Native(), self.row["namespace"], self.row["incident_ticket"], since="2026-12-03T00:00:00Z")

    def test_mabc_roles_use_only_scoped_replacements(self):
        roles = {role.id: role.tools for role in scoped_roles(load_roles("mabc"))}
        self.assertIn(CALL_CHAIN, roles["dependency_explorer"])
        self.assertIn("inspect_usage", roles["probability_oracle"])
        self.assertEqual(roles["alert_receiver"], ())
        for names in roles.values():
            self.assertLessEqual(set(names), self.backend().actions.keys())

    async def test_config_exposes_discriminating_fields(self):
        backend = self.backend()
        async def kubectl(*args):
            if args[1] == "deployment":
                return json.dumps({
                    "spec": {"replicas": 1, "selector": {"matchLabels": {"app": "payment"}}, "template": {"metadata": {"labels": {"app": "payment"}}, "spec": {"containers": [{
                        "name": "chain", "ports": [{"containerPort": 18080}],
                        "env": [{"name": "PORT", "value": "18080"}, {"name": "RCA_ACCEPT_VERSION", "value": "v2"}, {"name": "SECRET", "value": "hidden"}],
                        "readinessProbe": {"httpGet": {"port": 18080}},
                    }]}}}, "status": {"readyReplicas": 1},
                })
            return json.dumps({"spec": {"selector": {"app": "payment"}, "ports": [{"port": 8080, "targetPort": 8080}]}})
        backend._kubectl = kubectl
        config = json.loads(await backend.execute("inspect_config", {"service": "payment", "view": "deployment"}))
        container = config["containers"][0]
        self.assertEqual(container["ports"][0]["containerPort"], 18080)
        self.assertEqual(container["readinessProbe"]["httpGet"]["port"], 18080)
        self.assertNotIn("SECRET", {item["name"] for item in container["env"]})

    async def test_call_chain_groups_real_json_logs_by_trace_id(self):
        backend = self.backend()
        logs = {
            "frontend": [
                '2026-12-03T00:00:02Z {"event":"request_complete","service":"frontend","trace_id":"trace-a","status":500}',
                '2026-12-03T00:00:03Z {"event":"request_complete","service":"frontend","trace_id":"trace-b","status":200}',
            ],
            "payment": [
                '2026-12-03T00:00:01Z {"event":"request_complete","service":"payment","trace_id":"trace-a","status":500}',
            ],
        }
        async def observe(name, service, view=None, peer=None):
            self.assertEqual(name, "inspect_logs")
            return "pod=test\n" + "\n".join(logs.get(service, []))
        backend._observe = observe
        chain = json.loads(await backend.execute(CALL_CHAIN, {"service": "payment"}))
        self.assertEqual(chain["trace_count"], 1)
        self.assertEqual(chain["traces"][0]["trace_id"], "trace-a")
        self.assertEqual([event["service"] for event in chain["traces"][0]["events"]], ["payment", "frontend"])
        with self.assertRaises(ValueError):
            await backend.execute(CALL_CHAIN, {"service": "not-in-scope"})

    async def test_reporter_only_hides_downstream_logs_and_spans(self):
        with patch.dict("os.environ", {"RCA60_REPORTER_LOGS_ONLY": "1"}):
            backend = self.backend()

        downstream = next(service for service in backend.services if service != "frontend")

        async def pods(service):
            self.assertEqual(service, "frontend")
            return [{"metadata": {"name": "frontend-pod"}, "status": {"phase": "Running"},
                     "spec": {"containers": [{"name": "chain"}]}}]

        async def kubectl(*args):
            self.assertEqual(args[:2], ("logs", "frontend-pod"))
            return '{"event":"request_complete","service":"frontend","trace_id":"t","status":503}'

        backend._pods = pods
        backend._kubectl = kubectl
        hidden = await backend.execute("inspect_logs", {"service": downstream})
        self.assertIn("unavailable", hidden)
        chain = json.loads(await backend.execute(CALL_CHAIN, {"service": "frontend"}))
        self.assertEqual(chain["trace_count"], 1)
        self.assertEqual([event["service"] for event in chain["traces"][0]["events"]], ["frontend"])
        hidden_chain = json.loads(await backend.execute(CALL_CHAIN, {"service": downstream}))
        self.assertEqual(hidden_chain["trace_count"], 0)

    async def test_native_trace_exports_are_not_faked(self):
        backend = self.backend()
        self.assertIn(CALL_CHAIN, backend.actions)
        self.assertNotIn("get_traces", backend.actions)
        self.assertNotIn("get_metrics", backend.actions)
        roles = scoped_roles([Role("traces_topology_expert", "trace"), Role("metrics_resource_expert", "metrics")])
        self.assertEqual(roles[0].tools, (CALL_CHAIN, "inspect_logs"))
        self.assertEqual(roles[1].tools, ("inspect_usage",))
        self.assertNotIn("get_traces", roles[0].description)
        self.assertNotIn("get_metrics", roles[1].description)


    async def test_telemetry_gap_preserves_live_state_and_selected_config(self):
        routing_env = [
            {"name": "MAIN_NEXT", "value": "http://payment"},
            {"name": "INDEPENDENT_NEXTS", "value": "http://shipping"},
            {"name": "BACKGROUND_NEXT", "value": "http://reporting"},
        ]
        version_env = {"name": "RCA_ACCEPT_VERSION", "value": "v2"}
        async def kubectl(*args):
            if args[1] == "deployment":
                return json.dumps({"spec": {"template": {"spec": {"containers": [{
                    "name": "chain",
                    "ports": [{"containerPort": 18080}],
                    "env": [*routing_env, {"name": "PORT", "value": "18081"}, version_env],
                }]}}}})
            if args[1] == "service":
                return json.dumps({"spec": {"selector": {"app": "payment"}, "ports": [{"port": 8080}]}})
            self.assertEqual(args[1], "endpoints")
            return json.dumps({"subsets": []})

        for mode, expected_env in (("1", [version_env]), (ROUTES_VISIBLE_GAP, [*routing_env, version_env])):
            with self.subTest(mode=mode):
                with patch.dict("os.environ", {"RCA60_TELEMETRY_GAP": mode}):
                    backend = self.backend()
                backend._kubectl = kubectl
                self.assertIn("unavailable", (await backend.opening_observation("frontend"))["excerpt"])
                self.assertIn("unavailable", await backend.execute(CALL_CHAIN, {"service": "frontend"}))
                for target in backend.services:
                    self.assertIn("unavailable", await backend.execute("inspect_logs", {"service": target}))
                deployment = json.loads(await backend.execute("inspect_config", {"service": "frontend", "view": "deployment"}))
                self.assertEqual(deployment["containers"][0]["env"], expected_env)
                self.assertEqual(deployment["containers"][0]["ports"], [{"containerPort": 18080}])
                service = json.loads(await backend.execute("inspect_config", {"service": "frontend", "view": "service"}))
                self.assertNotIn("selector", service)
                self.assertEqual(service["ports"], [{"port": 8080}])
                endpoints = json.loads(await backend.execute("inspect_runtime", {"service": "frontend", "view": "endpoints"}))
                self.assertEqual(endpoints["subsets"], [])


if __name__ == "__main__":
    unittest.main()
