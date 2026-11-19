"""Offline regressions for robust, persistent multi-agent diagnosis."""

import json
import unittest
from types import SimpleNamespace

from .common import ExperimentConfig, Role
from .core import (
    _parse_expert_output, assess_workspace, build_workspace, calibrate_workspace,
    merge_workspace, run_expert, stop_or_adjust,
)


NAMESPACE = "test-hotel-reservation"
APP = Role("app_service", "应用配置与代码")
RUNTIME = Role("container_runtime", "镜像与容器运行时")


def candidate(fault_type="Misconfiguration", confidence=0.8, evidence=None, gaps=None):
    return {
        "component": {"namespace": NAMESPACE, "kind": "Deployment", "name": "geo"},
        "system_level": "Application", "fault_type": fault_type,
        "confidence": confidence, "evidence": evidence or [], "gaps": gaps or [],
    }


def gap():
    return {
        "missing_observation": "确认配置来源", "tool": "exec_shell",
        "args": ["kubectl get deploy geo"], "decision_impact": "区分配置与代码根因",
    }


class Backend:
    tools = []

    def parameters_from_args(self, tool, args):
        return {"tool": tool, "args": args}


class ToolBackend(Backend):
    tools = [{"type": "function", "function": {"name": "exec_shell"}}]

    def __init__(self, output="pod Running"):
        self.output = output
        self.calls = []

    async def execute(self, tool, parameters):
        self.calls.append((tool, parameters))
        return self.output


class Message:
    def __init__(self, content, tool_calls=None):
        self.content = content
        self.tool_calls = tool_calls

    def model_dump(self, exclude_none=True):
        data = {"role": "assistant", "content": self.content}
        if self.tool_calls:
            data["tool_calls"] = self.tool_calls
        return data


def native_tool_call(command="kubectl get pods -n test-hotel-reservation"):
    function = SimpleNamespace(name="exec_shell", arguments=json.dumps({"command": command}))
    return Message("", [SimpleNamespace(id="call_1", function=function)])


class FakeLLM:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    async def complete(self, stage, messages, **kwargs):
        self.calls.append((stage, messages, kwargs))
        response = self.responses.pop(0)
        return response if isinstance(response, Message) else Message(response)

    async def json(self, stage, messages, **kwargs):
        self.calls.append((stage, messages, kwargs))
        return self.responses.pop(0)


class ExpertOutputTests(unittest.IsolatedAsyncioTestCase):
    async def test_fenced_json_is_accepted(self):
        llm = FakeLLM(["```json\n" + json.dumps({"candidates": [candidate()]}) + "\n```"])
        result = await run_expert(APP, "task", NAMESPACE, Backend(), llm, ExperimentConfig(max_steps=2))
        self.assertEqual(result["candidates"][0]["fault_type"], "Misconfiguration")
        self.assertIsNone(result["repair"])

    async def test_expert_prompt_requires_command_preflight(self):
        llm = FakeLLM([json.dumps({"candidates": [candidate()]})])
        await run_expert(APP, "task", NAMESPACE, Backend(), llm, ExperimentConfig(max_steps=2))
        prompt = llm.calls[0][1][0]["content"]
        self.assertIn(".spec.containers[*].name", prompt)
        self.assertIn("不默认业务容器或节点存在docker、nc、ss、helm、crictl", prompt)
        self.assertIn("只有确认输出非空且确为JSON时才用JSON解析器", prompt)

    async def test_nonfinal_command_text_gets_protocol_correction_and_tool_call(self):
        observation = "Read database URL: mongodb-geo:27777"
        final = candidate(evidence=[{
            "source_id": "app_service:q1", "observation": observation, "relation": "SUPPORTS",
        }])
        llm = FakeLLM([
            "```\nexec_shell(\"kubectl get pods -n test-hotel-reservation\")\n```",
            native_tool_call(),
            json.dumps({"candidates": [final]}),
        ])
        backend = ToolBackend(observation)
        result = await run_expert(APP, "task", NAMESPACE, backend, llm, ExperimentConfig(max_steps=3))
        self.assertEqual(result["candidates"][0]["fault_type"], "Misconfiguration")
        self.assertEqual(len(result["protocol_corrections"]), 1)
        self.assertIn("JSONDecodeError", result["protocol_corrections"][0]["error"])
        self.assertIsNone(result["repair"])
        self.assertEqual(backend.calls, [(
            "exec_shell", {"command": "kubectl get pods -n test-hotel-reservation"},
        )])
        self.assertEqual([call[0] for call in llm.calls], [
            "expert:app_service:round_step1", "expert:app_service:round_step2",
            "expert:app_service:round_step3",
        ])
        self.assertTrue(any(
            "原生 tool_calls" in item["content"] and "程序不会执行文本命令" in item["content"]
            for item in llm.calls[1][1] if item["role"] == "user"
        ))

    async def test_invalid_final_output_gets_one_repair(self):
        llm = FakeLLM([
            native_tool_call(), "not-json", json.dumps({"candidates": [candidate()]}),
        ])
        result = await run_expert(
            APP, "task", NAMESPACE, ToolBackend(), llm, ExperimentConfig(max_steps=2),
        )
        self.assertTrue(result["repair"]["recovered"])
        self.assertEqual(result["protocol_corrections"], [])
        self.assertEqual(len(llm.calls), 3)
        self.assertEqual(llm.calls[-1][0], "expert:app_service:repair")
        self.assertEqual(llm.calls[-1][2]["temperature"], 0.0)

    def test_ansi_evidence_and_candidate_isolation(self):
        evidence = [{"source_id": "app_service:q1", "observation": "Read database URL: mongodb-geo:27777",
                     "relation": "SUPPORTS"}]
        tools = {"app_service:q1": {
            "ok": True, "output": "\x1b[32mRead database URL: mongodb-geo:27777\x1b[0m",
            "source": {"tool": "get_logs", "parameters": {}},
            "time_range": {"start": "2026-01-01T00:00:00+00:00", "end": "2026-01-01T00:00:01+00:00"},
        }}
        discarded = []
        result = _parse_expert_output(
            {"candidates": [candidate(evidence=evidence), candidate("Code Defect", evidence=evidence[:-1] + [{
                "source_id": "missing", "observation": "invalid", "relation": "SUPPORTS",
            }])]},
            APP, NAMESPACE, tools, Backend(), discarded,
        )
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]["fault_type"], "Misconfiguration")
        self.assertEqual(len(discarded), 1)


class AdjudicationTests(unittest.IsolatedAsyncioTestCase):
    @staticmethod
    def full_category_candidate():
        from .common import FAULT_TYPES, SYSTEM_LEVELS

        return {
            "component": {"namespace": NAMESPACE, "kind": "Deployment", "name": "geo"},
            "system_level_scores": {
                label: 0.9 if label == "Virtualization" else 0.05 for label in SYSTEM_LEVELS
            },
            "fault_type_scores": {
                label: 0.8 if label == "Dependency Problem" else 0.05 for label in FAULT_TYPES
            },
            "evidence": [], "gaps": [],
        }

    async def test_full_category_expert_output_derives_provisional_top1(self):
        llm = FakeLLM([json.dumps({"candidates": [self.full_category_candidate()]})])
        result = await run_expert(
            APP, "task", NAMESPACE, Backend(), llm, ExperimentConfig(max_steps=2),
            full_category_scores=True,
        )
        item = result["candidates"][0]
        self.assertEqual(item["system_level"], "Virtualization")
        self.assertEqual(item["fault_type"], "Dependency Problem")
        self.assertAlmostEqual(item["confidence"], 0.72)
        self.assertEqual(len(item["system_level_scores"]), 4)
        self.assertEqual(len(item["fault_type_scores"]), 6)

    async def test_adjudicator_fuses_complete_scores_and_component_evidence(self):
        from .common import FAULT_TYPES, SYSTEM_LEVELS, config_for
        from .core import adjudicate_root_cause

        workspace = build_workspace({"app_service": {"candidates": [candidate()]}})
        workspace["candidates"][0]["confidence"] = 0.8
        component = workspace["candidates"][0]["component"]
        scorecards = [{
            "agent": "app_service", "component": component,
            "system_level_scores": {label: 0.1 for label in SYSTEM_LEVELS},
            "fault_type_scores": {label: 0.1 for label in FAULT_TYPES},
        }]
        response = {
            "component": component,
            "system_level_scores": {
                label: 0.9 if label == "Virtualization" else 0.05 for label in SYSTEM_LEVELS
            },
            "fault_type_scores": {
                label: 0.85 if label == "Operation Error" else 0.05 for label in FAULT_TYPES
            },
            "evidence_ids": [], "reason": "实际缩容事件支持运行态操作",
        }
        llm = FakeLLM([response])
        prediction, record = await adjudicate_root_cause(workspace, scorecards, [], llm)
        self.assertEqual(prediction["system_level"], "Virtualization")
        self.assertEqual(prediction["fault_type"], "Operation Error")
        self.assertAlmostEqual(prediction["confidence"], 0.765)
        self.assertEqual(len(record["system_level_ranking"]), 4)
        self.assertEqual(len(record["fault_type_ranking"]), 6)
        self.assertFalse(config_for("no_adjudication").adjudication)

    async def test_adjudicator_uses_verified_evidence_ids(self):
        from .common import FAULT_TYPES, SYSTEM_LEVELS
        from .core import adjudicate_root_cause

        evidence = {
            "source_id": "app_service:q1", "observation": "port: 27017", "relation": "SUPPORTS",
            "source": {"tool": "exec_shell", "parameters": {"command": "kubectl get svc"}},
            "time_range": {"start": "a", "end": "b"},
        }
        workspace = build_workspace({"app_service": {"candidates": [candidate(evidence=[evidence])]}})
        workspace["candidates"][0]["confidence"] = 0.8
        component = workspace["candidates"][0]["component"]
        evidence_id = workspace["evidence"][0]["id"]
        scorecards = [{
            "agent": "app_service", "component": component,
            "system_level_scores": {label: 0.1 for label in SYSTEM_LEVELS},
            "fault_type_scores": {label: 0.1 for label in FAULT_TYPES},
        }]
        response = {
            "component": component,
            "system_level_scores": {label: 0.1 for label in SYSTEM_LEVELS},
            "fault_type_scores": {label: 0.1 for label in FAULT_TYPES},
            "evidence_ids": [evidence_id], "reason": "引用已验证的证据ID",
        }
        llm = FakeLLM([response])
        prediction, record = await adjudicate_root_cause(workspace, scorecards, [], llm)
        self.assertEqual(prediction["evidence"][0]["id"], evidence_id)
        self.assertEqual(record["evidence_ids"], [evidence_id])
        self.assertEqual(llm.calls[0][1][1]["content"].count("port: 27017"), 1)
        with self.assertRaisesRegex(ValueError, "selected component"):
            await adjudicate_root_cause(
                workspace, scorecards, [], FakeLLM([{**response, "evidence_ids": ["ev_other"]}]),
            )

    async def test_ours_diagnosis_uses_final_adjudication(self):
        from .common import FAULT_TYPES, SYSTEM_LEVELS
        from .core import diagnose

        component = {"namespace": NAMESPACE, "kind": "Deployment", "name": "geo"}
        adjudicated = {
            "component": component,
            "system_level_scores": {
                label: 0.9 if label == "Virtualization" else 0.05 for label in SYSTEM_LEVELS
            },
            "fault_type_scores": {
                label: 0.85 if label == "Operation Error" else 0.05 for label in FAULT_TYPES
            },
            "evidence_ids": [], "reason": "融合证据支持运行态操作",
        }
        llm = FakeLLM([
            json.dumps({"candidates": [self.full_category_candidate()]}),
            {"scores": [{"candidate_id": "c1", "confidence": 0.7, "reason": "临时排序"}]},
            adjudicated,
        ])
        result = await diagnose(
            "task", NAMESPACE, Backend(), [APP], llm,
            ExperimentConfig(
                max_rounds=1, max_steps=2, dynamic_team=False,
                use_memory=False, calibration=False,
            ),
        )
        self.assertEqual(result["prediction"]["fault_type"], "Operation Error")
        self.assertEqual(result["adjudication"]["method"], "evidence_aware_full_category_fusion")
        self.assertEqual(len(result["rounds"][0]["category_scores"]), 1)


class ExpertCatalogTests(unittest.IsolatedAsyncioTestCase):
    async def test_all_three_catalogs_drive_the_diagnosis_team(self):
        from .common import FAULT_TYPES, SYSTEM_LEVELS, load_roles
        from .core import diagnose

        expected_counts = {"system_layer": 6, "fault_type": 6, "observability": 8}
        for classification, expected_count in expected_counts.items():
            with self.subTest(classification=classification):
                roles = load_roles(classification)
                role_ids = [role.id for role in roles]
                self.assertEqual(len(roles), expected_count)
                self.assertEqual(len(set(role_ids)), expected_count)
                self.assertTrue(all(role.description.strip() for role in roles))
                component = {"namespace": NAMESPACE, "kind": "Deployment", "name": "geo"}
                adjudicated = {
                    "component": component,
                    "system_level_scores": {label: 0.1 for label in SYSTEM_LEVELS},
                    "fault_type_scores": {label: 0.1 for label in FAULT_TYPES},
                    "evidence_ids": [], "reason": "三种专家划分使用相同的最终标签空间",
                }
                llm = FakeLLM(
                    [json.dumps({"candidates": [AdjudicationTests.full_category_candidate()]}) for _ in roles]
                    + [
                        {"scores": [{"candidate_id": "c1", "confidence": 0.7, "reason": "临时排序"}]},
                        adjudicated,
                    ]
                )
                result = await diagnose(
                    "task", NAMESPACE, Backend(), roles, llm,
                    ExperimentConfig(
                        max_rounds=1, max_steps=2, dynamic_team=False,
                        use_memory=False, calibration=False,
                    ),
                )
                self.assertEqual(result["team_selection"]["roles"], role_ids)
                self.assertEqual(result["rounds"][0]["team"], role_ids)
                self.assertEqual(
                    {item["agent"] for item in result["rounds"][0]["category_scores"]}, set(role_ids),
                )
                stages = [call[0] for call in llm.calls]
                self.assertTrue(all(f"expert:{role_id}:round_step1" in stages for role_id in role_ids))


class WorkspaceTests(unittest.TestCase):
    def test_candidates_and_evidence_persist_without_duplicates(self):
        evidence = {"source_id": "app_service:q1", "observation": "port: 27017", "relation": "SUPPORTS",
                    "source": {"tool": "exec_shell", "parameters": {"command": "kubectl get svc"}},
                    "time_range": {"start": "a", "end": "b"}}
        previous = build_workspace({"app_service": {"candidates": [
            candidate("Code Defect", 0.3), candidate("Misconfiguration", 0.8, [evidence], [gap()]),
        ]}})
        previous["candidates"][0]["confidence"] = 0.3
        previous["candidates"][1]["confidence"] = 0.8
        current = build_workspace({"app_service": {"candidates": [
            candidate("Misconfiguration", 0.9, [evidence]),
        ]}})
        merged = merge_workspace(previous, current)
        self.assertEqual(len(merged["candidates"]), 2)
        self.assertEqual([item["id"] for item in merged["candidates"]], ["c1", "c2"])
        persistent = next(item for item in merged["candidates"] if item["fault_type"] == "Misconfiguration")
        self.assertEqual(len(persistent["evidence"]), 1)
        self.assertEqual(len(merged["evidence"]), 1)
        self.assertEqual(persistent["evidence"][0]["id"], merged["evidence"][0]["id"])
        self.assertEqual(persistent["gaps"], [])
        self.assertEqual(persistent["raw_scores"][0]["confidence"], 0.9)

    def test_content_hash_deduplicates_across_candidates(self):
        first = {
            "source_id": "app_service:q1", "observation": "port:   27017\n", "relation": "SUPPORTS",
            "source": {"tool": "exec_shell", "parameters": {"command": "kubectl get svc"}},
            "time_range": {"start": "a", "end": "b"},
        }
        second = {
            "source_id": "container_runtime:q1", "observation": "port: 27017", "relation": "SUPPORTS",
            "source": {"tool": "get_logs", "parameters": {}},
            "time_range": {"start": "c", "end": "d"},
        }
        current = build_workspace({
            "app_service": {"candidates": [candidate("Misconfiguration", 0.8, [first])]},
            "container_runtime": {"candidates": [candidate("Code Defect", 0.3, [second])]},
        })
        merged = merge_workspace(None, current, evidence_budget_chars=30000, evidence_item_chars=256)
        self.assertEqual(len(merged["evidence"]), 1)
        self.assertEqual(merged["evidence_stats"]["duplicates"], 1)
        self.assertEqual(
            [ref["id"] for c in merged["candidates"] for ref in c["evidence"]],
            [merged["evidence"][0]["id"], merged["evidence"][0]["id"]],
        )

    def test_incident_evidence_budget_prunes_references_and_reports_stats(self):
        def evidence(text, source_id):
            return {
                "source_id": source_id, "observation": text, "relation": "SUPPORTS",
                "source": {"tool": "get_logs", "parameters": {}},
                "time_range": {"start": "a", "end": "b"},
            }

        current = build_workspace({"app_service": {"candidates": [
            candidate("Misconfiguration", 0.9, [evidence("a" * 800, "app_service:q1")]),
            candidate("Code Defect", 0.8, [evidence("b" * 700, "app_service:q2")]),
            candidate("Operation Error", 0.7, [evidence("c" * 600, "app_service:q3")]),
        ]}})
        merged = merge_workspace(None, current, evidence_budget_chars=600, evidence_item_chars=256)
        stats = merged["evidence_stats"]
        self.assertEqual((stats["unique"], stats["retained"], stats["dropped"]), (3, 2, 1))
        self.assertLessEqual(stats["retained_chars"], 600)
        self.assertGreater(stats["original_chars"], stats["retained_chars"])
        retained_ids = {item["id"] for item in merged["evidence"]}
        self.assertTrue(all(
            ref["id"] in retained_ids for c in merged["candidates"] for ref in c["evidence"]
        ))


class WorkspaceAssessmentTests(unittest.IsolatedAsyncioTestCase):
    @staticmethod
    def evidence():
        return {
            "source_id": "app_service:q1", "observation": "port: 27017", "relation": "SUPPORTS",
            "source": {"tool": "exec_shell", "parameters": {"command": "kubectl get svc"}},
            "time_range": {"start": "a", "end": "b"},
        }

    def current(self, *, with_gap: bool, raw_confidence=0.8):
        return build_workspace({"app_service": {"candidates": [
            candidate("Code Defect", raw_confidence),
            candidate("Misconfiguration", raw_confidence, [self.evidence()], [gap()] if with_gap else []),
        ]}})

    async def test_reuses_unchanged_scores_and_assesses_only_changed_candidates(self):
        first = merge_workspace(None, self.current(with_gap=True))
        llm = FakeLLM([
            {"scores": [
                {"candidate_id": "c1", "confidence": 0.41, "reason": "首轮c1"},
                {"candidate_id": "c2", "confidence": 0.62, "reason": "首轮c2"},
            ]},
            {"scores": [{"candidate_id": "c2", "confidence": 0.83, "reason": "缺口已闭合"}]},
        ])
        await assess_workspace(first, llm)
        self.assertEqual(llm.calls[0][2]["reasoning_effort"], "low")

        second = merge_workspace(first, self.current(with_gap=False, raw_confidence=0.99))
        await assess_workspace(second, llm)
        by_id = {item["id"]: item for item in second["candidates"]}
        self.assertEqual(by_id["c1"]["confidence"], 0.41)
        self.assertEqual(by_id["c2"]["confidence"], 0.83)
        self.assertEqual(second["assessment_reuse"], {
            "version": 1, "assessed_candidate_ids": ["c2"],
            "reused_candidate_ids": ["c1"], "llm_called": True,
        })
        second_payload = json.loads(llm.calls[1][1][1]["content"])
        self.assertEqual([item["id"] for item in second_payload["candidates"]], ["c2"])

        by_id["c2"]["confidence"] = 0.99
        by_id["c2"]["calibration"] = {"reason": "历史校准分不应污染评估缓存"}
        third = merge_workspace(second, self.current(with_gap=False, raw_confidence=0.7))
        await assess_workspace(third, llm)
        by_id = {item["id"]: item for item in third["candidates"]}
        self.assertEqual(by_id["c1"]["confidence"], 0.41)
        self.assertEqual(by_id["c2"]["confidence"], 0.83)
        self.assertEqual(len(llm.calls), 2)
        self.assertEqual(third["assessment_reuse"], {
            "version": 1, "assessed_candidate_ids": [],
            "reused_candidate_ids": ["c1", "c2"], "llm_called": False,
        })


class CoordinationTests(unittest.IsolatedAsyncioTestCase):
    async def test_new_expert_receives_focus_gap(self):
        workspace = build_workspace({"app_service": {"candidates": [candidate(gaps=[gap()])]}})
        workspace["candidates"][0]["confidence"] = 0.7
        llm = FakeLLM([{
            "p_close": 0.8, "delta_p": 0.5, "add_roles": ["container_runtime"],
            "remove_roles": [], "focus_gap_id": "c1:g1", "focus_owner": "container_runtime",
            "reason": "需要镜像检查",
        }])
        decision, team, focus = await stop_or_adjust(
            workspace, [APP], [APP, RUNTIME], 1, llm, ExperimentConfig(), None, 0,
        )
        self.assertEqual(focus["owner"], "container_runtime")
        self.assertEqual(decision["focus_owner"], "container_runtime")
        self.assertEqual([role.id for role in team], ["app_service", "container_runtime"])

    async def test_initial_dynamic_team_respects_configured_size(self):
        from .core import select_team

        k8s = Role("k8s_control_plane", "Kubernetes")
        network = Role("network_mesh", "网络")
        database = Role("db_middleware", "数据库")
        roles = [APP, RUNTIME, k8s, network, database]
        llm = FakeLLM([{"roles": [role.id for role in roles]}])
        team, selection = await select_team(roles, "task", [], llm, ExperimentConfig())
        self.assertEqual([role.id for role in team], ["app_service", "container_runtime", "k8s_control_plane"])
        self.assertEqual(selection["truncated_roles"], ["network_mesh", "db_middleware"])
        self.assertIn("最多3个", llm.calls[0][1][0]["content"])

    async def test_full_team_skips_addition_and_falls_back_to_existing_focus_owner(self):
        k8s = Role("k8s_control_plane", "Kubernetes")
        database = Role("db_middleware", "数据库")
        roles = [APP, RUNTIME, k8s, database]
        workspace = build_workspace({"app_service": {"candidates": [candidate(gaps=[gap()])]}})
        workspace["candidates"][0]["confidence"] = 0.7
        llm = FakeLLM([{
            "p_close": 0.8, "delta_p": 0.5, "add_roles": ["db_middleware"],
            "remove_roles": [], "focus_gap_id": "c1:g1", "focus_owner": "db_middleware",
            "reason": "需要数据库专家",
        }])
        decision, team, focus = await stop_or_adjust(
            workspace, [APP, RUNTIME, k8s], roles, 1, llm, ExperimentConfig(), None, 0,
        )
        self.assertEqual([role.id for role in team], ["app_service", "container_runtime", "k8s_control_plane"])
        self.assertEqual(decision["requested_add_roles"], ["db_middleware"])
        self.assertEqual(decision["add_roles"], [])
        self.assertEqual(decision["skipped_add_roles"], ["db_middleware"])
        self.assertEqual(focus["owner"], "app_service")

    async def test_full_team_can_replace_one_expert_without_exceeding_limit(self):
        k8s = Role("k8s_control_plane", "Kubernetes")
        database = Role("db_middleware", "数据库")
        roles = [APP, RUNTIME, k8s, database]
        workspace = build_workspace({"app_service": {"candidates": [candidate(gaps=[gap()])]}})
        workspace["candidates"][0]["confidence"] = 0.7
        llm = FakeLLM([{
            "p_close": 0.8, "delta_p": 0.5, "add_roles": ["db_middleware"],
            "remove_roles": ["container_runtime"], "focus_gap_id": "c1:g1",
            "focus_owner": "db_middleware", "reason": "替换为数据库专家",
        }])
        decision, team, focus = await stop_or_adjust(
            workspace, [APP, RUNTIME, k8s], roles, 1, llm, ExperimentConfig(), None, 0,
        )
        self.assertEqual([role.id for role in team], ["app_service", "k8s_control_plane", "db_middleware"])
        self.assertEqual(decision["add_roles"], ["db_middleware"])
        self.assertEqual(decision["skipped_add_roles"], [])
        self.assertEqual(focus["owner"], "db_middleware")

    async def test_threshold_stops_despite_open_gap(self):
        workspace = build_workspace({"app_service": {"candidates": [candidate(gaps=[gap()])]}})
        workspace["candidates"][0]["confidence"] = 0.95
        llm = FakeLLM([{
            "p_close": 0.8, "delta_p": 0.5, "add_roles": [], "remove_roles": [],
            "focus_gap_id": "c1:g1", "focus_owner": "app_service", "reason": "继续取证",
        }])
        decision, _, focus = await stop_or_adjust(
            workspace, [APP], [APP], 1, llm,
            ExperimentConfig(stop_rule="threshold"), None, 0,
        )
        self.assertEqual(decision["action"], "stop")
        self.assertIsNone(focus)
        self.assertEqual(len(llm.calls), 0)

    async def test_open_gap_does_not_cap_assessment_or_calibration_growth(self):
        workspace = build_workspace({"app_service": {"candidates": [candidate(gaps=[gap()])]}})
        llm = FakeLLM([
            {"scores": [{"candidate_id": "c1", "confidence": 0.95, "reason": "现有证据充分"}]},
            {"history": [], "scores": [{"candidate_id": "c1", "confidence": 0.99, "reason": "历史模式进一步支持"}]},
        ])
        await assess_workspace(workspace, llm, tau=0.8)
        self.assertAlmostEqual(workspace["candidates"][0]["confidence"], 0.95)
        await calibrate_workspace(workspace, [], llm, tau=0.8)
        self.assertAlmostEqual(workspace["candidates"][0]["confidence"], 0.99)
        self.assertEqual(len(workspace["assessment_constraints"]), 0)
        self.assertEqual(len(workspace["calibration_constraints"]), 0)

    async def test_invalid_calibration_gets_one_repair(self):
        workspace = build_workspace({"app_service": {"candidates": [candidate()]}})
        workspace["candidates"][0]["confidence"] = 0.6
        llm = FakeLLM([
            {"history": [], "scores": [{"id": "c1", "confidence": 0.9, "reason": "字段名错误"}]},
            {"history": [], "scores": [{"candidate_id": "c1", "confidence": 0.7, "reason": "修复完成"}]},
        ])
        await calibrate_workspace(workspace, [], llm, tau=0.8)
        self.assertEqual(workspace["candidates"][0]["confidence"], 0.7)
        self.assertEqual(workspace["memory_calibration"]["attempt"], 2)
        self.assertIn("Each score needs candidate_id", workspace["memory_calibration"]["initial_error"])
        self.assertEqual(len(llm.calls), 2)

    async def test_failed_calibration_restores_assessment_after_partial_write(self):
        workspace = build_workspace({"app_service": {"candidates": [
            candidate("Code Defect", 0.4), candidate("Misconfiguration", 0.6),
        ]}})
        for item in workspace["candidates"]:
            item["confidence"] = 0.4 if item["fault_type"] == "Code Defect" else 0.6
            item["assessment"] = {"reason": "保留工作区评估"}
        original = {item["id"]: item["confidence"] for item in workspace["candidates"]}
        first, second = workspace["candidates"]
        invalid = {
            "history": [], "scores": [
                {"candidate_id": first["id"], "confidence": 0.95, "reason": "先写入再失败"},
                {"id": second["id"], "confidence": 0.2, "reason": "错误字段名"},
            ],
        }
        llm = FakeLLM([invalid, invalid])
        await calibrate_workspace(workspace, [], llm, tau=0.8)
        self.assertEqual({item["id"]: item["confidence"] for item in workspace["candidates"]}, original)
        self.assertTrue(all(item["assessment"]["reason"] == "保留工作区评估"
                            for item in workspace["candidates"]))
        self.assertTrue(all("calibration" not in item for item in workspace["candidates"]))
        self.assertNotIn("calibration_constraints", workspace)
        self.assertEqual(workspace["memory_calibration"]["method"], "assessment_fallback")
        self.assertEqual(len(llm.calls), 2)


class VanillaMultiRoundTests(unittest.IsolatedAsyncioTestCase):
    async def test_vanilla_runs_all_rounds_without_early_stop(self):
        from .core import diagnose_vanilla

        llm = FakeLLM([json.dumps({"candidates": [candidate()]}) for _ in range(3)])
        result = await diagnose_vanilla(
            "task", NAMESPACE, Backend(), [APP], llm,
            ExperimentConfig(max_rounds=3, max_steps=2, dynamic_team=False,
                             use_memory=False, calibration=False, share_evidence=False),
        )
        self.assertEqual(len(result["rounds"]), 3)
        self.assertEqual([item["decision"]["action"] for item in result["rounds"]],
                         ["continue", "continue", "stop"])
        self.assertTrue(all(not item["history_ids"] for item in result["rounds"]))
        self.assertEqual(result["prediction"]["fault_type"], "Misconfiguration")


class ToolBackendTests(unittest.IsolatedAsyncioTestCase):
    def test_output_trim_preserves_head_and_tail(self):
        from .core import trim_tool_output

        output, original = trim_tool_output("begin-" + "x" * 400 + "-end", 256)
        self.assertEqual(original, 410)
        self.assertEqual(len(output), 256)
        self.assertTrue(output.startswith("begin-"))
        self.assertTrue(output.endswith("-end"))
        self.assertIn("OUTPUT TRIMMED", output)

    async def test_concurrent_duplicate_queries_share_one_execution(self):
        import asyncio
        from .core import CachedToolBackend

        class SlowBackend:
            tools = []

            def __init__(self):
                self.calls = 0

            async def execute(self, tool, parameters):
                self.calls += 1
                await asyncio.sleep(0.01)
                return "x" * 600

        raw = SlowBackend()
        backend = CachedToolBackend(raw, 300)
        results = await asyncio.gather(
            backend.execute_query("exec_shell", {"command": "kubectl get pods"}),
            backend.execute_query("exec_shell", {"command": "kubectl get pods"}),
            backend.execute_query("exec_shell", {"command": "kubectl get svc"}),
        )
        self.assertEqual(raw.calls, 2)
        self.assertEqual(backend.queries, 3)
        self.assertEqual(backend.executions, 2)
        self.assertEqual(backend.cache_hits, 1)
        self.assertEqual(sum(item[1] for item in results), 1)
        self.assertTrue(all(len(item[0]) == 300 and item[2] == 600 for item in results))

    async def test_disabled_optimization_preserves_output_and_executes_duplicates(self):
        import asyncio
        from .common import config_for
        from .core import CachedToolBackend

        class RawBackend:
            tools = []

            def __init__(self):
                self.calls = 0

            async def execute(self, tool, parameters):
                self.calls += 1
                await asyncio.sleep(0.01)
                return "x" * 600

        raw = RawBackend()
        backend = CachedToolBackend(raw, 256, enabled=False)
        results = await asyncio.gather(
            backend.execute_query("exec_shell", {"command": "kubectl get pods"}),
            backend.execute_query("exec_shell", {"command": "kubectl get pods"}),
        )
        self.assertTrue(config_for().tool_optimization)
        self.assertFalse(config_for(tool_optimization=False).tool_optimization)
        self.assertEqual(raw.calls, 2)
        self.assertEqual((backend.queries, backend.executions, backend.cache_hits), (2, 2, 0))
        self.assertTrue(all(item == ("x" * 600, False, 600) for item in results))

    async def test_error_output_is_not_cached(self):
        from .core import CachedToolBackend

        class FlakyBackend:
            tools = []

            def __init__(self):
                self.calls = 0

            async def execute(self, tool, parameters):
                self.calls += 1
                return "error: temporary" if self.calls == 1 else "ok"

        raw = FlakyBackend()
        backend = CachedToolBackend(raw, 300)
        await backend.execute_query("exec_shell", {"command": "kubectl get pods"})
        await backend.execute_query("exec_shell", {"command": "kubectl get pods"})
        self.assertEqual(raw.calls, 2)
        self.assertEqual(backend.cache_hits, 0)


if __name__ == "__main__":
    unittest.main()
