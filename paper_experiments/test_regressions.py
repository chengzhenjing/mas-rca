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
        self.assertEqual(result["discarded_evidence"], [])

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
        result = await run_expert(APP, "task", NAMESPACE, backend, llm, ExperimentConfig(max_steps=4))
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

    async def test_invalid_final_output_gets_one_repair_within_budget(self):
        llm = FakeLLM([
            native_tool_call(), "not-json", json.dumps({"candidates": [candidate()]}),
        ])
        result = await run_expert(
            APP, "task", NAMESPACE, ToolBackend(), llm, ExperimentConfig(max_steps=3),
        )
        self.assertTrue(result["repair"]["recovered"])
        self.assertEqual(result["protocol_corrections"], [])
        self.assertEqual(len(llm.calls), 3)
        self.assertEqual(llm.calls[-1][0], "expert:app_service:round_step3")
        self.assertEqual(llm.calls[-1][2]["temperature"], 0.0)

    async def test_failed_repair_does_not_exceed_step_budget(self):
        llm = FakeLLM([native_tool_call(), "not-json", "still-not-json"])
        with self.assertRaisesRegex(ValueError, "exhausted its 3-step budget"):
            await run_expert(
                APP, "task", NAMESPACE, ToolBackend(), llm, ExperimentConfig(max_steps=3),
            )
        self.assertEqual(len(llm.calls), 3)
        self.assertEqual([call[0] for call in llm.calls], [
            "expert:app_service:round_step1", "expert:app_service:round_step2",
            "expert:app_service:round_step3",
        ])
        self.assertTrue(all(call[2]["tools"] is None for call in llm.calls[1:]))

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

    def test_invalid_evidence_is_filtered_without_discarding_candidate(self):
        valid = "Read database URL: mongodb-geo:27777"
        tools = {
            "app_service:q1": {
                "ok": True, "output": valid,
                "source": {"tool": "get_logs", "parameters": {}},
                "time_range": {"start": "a", "end": "b"},
            },
            "app_service:q2": {
                "ok": True, "output": "port: 27017",
                "source": {"tool": "exec_shell", "parameters": {}},
                "time_range": {"start": "a", "end": "b"},
            },
        }
        item = candidate(evidence=[
            {"source_id": "app_service:q1", "observation": valid, "relation": "SUPPORTS"},
            {"source_id": "app_service:q2", "observation": "port...27017", "relation": "SUPPORTS"},
        ])
        discarded, discarded_evidence = [], []
        result = _parse_expert_output(
            {"candidates": [item]}, APP, NAMESPACE, tools, Backend(), discarded,
            discarded_evidence=discarded_evidence,
        )
        self.assertEqual(len(result), 1)
        self.assertEqual([fact["observation"] for fact in result[0]["evidence"]], [valid])
        self.assertEqual(discarded, [])
        self.assertEqual(discarded_evidence, [{
            "candidate_index": 0, "evidence_index": 1, "source_id": "app_service:q2",
            "error": "ValueError: Evidence observation must quote tool output",
        }])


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
            "version": 2, "assessed_candidate_ids": ["c2"],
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
            "version": 2, "assessed_candidate_ids": [],
            "reused_candidate_ids": ["c1", "c2"], "llm_called": False,
        })

    async def test_downgrade_without_new_refutation_is_blocked(self):
        first = merge_workspace(None, self.current(with_gap=True))
        llm = FakeLLM([
            {"scores": [
                {"candidate_id": "c1", "confidence": 0.41, "reason": "首轮c1"},
                {"candidate_id": "c2", "confidence": 0.62, "reason": "首轮c2"},
            ]},
            {"scores": [{"candidate_id": "c2", "confidence": 0.3, "reason": "仍未找到基线"}]},
        ])
        await assess_workspace(first, llm)
        second = merge_workspace(first, self.current(with_gap=False))
        await assess_workspace(second, llm)
        by_id = {item["id"]: item for item in second["candidates"]}
        self.assertEqual(by_id["c2"]["confidence"], 0.62)
        self.assertEqual(second["assessment_constraints"], [{
            "candidate_id": "c2", "raw": 0.3, "applied": 0.62,
            "previous_confidence": 0.62,
            "rules": ["downgrade_requires_new_refutation_or_invalidated_support"],
        }])
        self.assertIn("所有候选采用同等证据标准", llm.calls[0][1][0]["content"])

    async def test_invalid_invalidation_restores_previous_score_instead_of_raising(self):
        first = merge_workspace(None, self.current(with_gap=True))
        llm = FakeLLM([
            {"scores": [
                {"candidate_id": "c1", "confidence": 0.41, "reason": "首轮c1"},
                {"candidate_id": "c2", "confidence": 0.62, "reason": "首轮c2"},
            ]},
            {"scores": [{
                "candidate_id": "c2", "confidence": 0.3, "reason": "证据误归属",
                "invalidated_evidence_ids": [],
            }]},
        ])
        await assess_workspace(first, llm)
        by_id = {item["id"]: item for item in first["candidates"]}
        evidence_id = by_id["c2"]["evidence"][0]["id"]
        llm.responses[0]["scores"][0]["invalidated_evidence_ids"] = [evidence_id]

        second = merge_workspace(first, self.current(with_gap=False))
        await assess_workspace(second, llm)
        by_id = {item["id"]: item for item in second["candidates"]}
        self.assertEqual(by_id["c2"]["confidence"], 0.62)
        self.assertEqual(second["assessment_constraints"], [{
            "candidate_id": "c2", "raw": 0.3, "applied": 0.62,
            "previous_confidence": 0.62,
            "rules": ["downgrade_requires_new_refutation_or_invalidated_support"],
            "error": "Invalidated evidence must be former SUPPORTS that is no longer SUPPORTS",
        }])

    async def test_new_refutation_allows_downgrade(self):
        first = merge_workspace(None, self.current(with_gap=True))
        refutation = {
            **self.evidence(), "source_id": "app_service:q2",
            "observation": "normal baseline", "relation": "REFUTES",
        }
        llm = FakeLLM([
            {"scores": [
                {"candidate_id": "c1", "confidence": 0.41, "reason": "首轮c1"},
                {"candidate_id": "c2", "confidence": 0.62, "reason": "首轮c2"},
            ]},
            {"scores": [{"candidate_id": "c2", "confidence": 0.3, "reason": "正常基线反驳异常假设"}]},
        ])
        await assess_workspace(first, llm)
        current = build_workspace({"app_service": {"candidates": [
            candidate("Code Defect"),
            candidate("Misconfiguration", evidence=[self.evidence(), refutation], gaps=[gap()]),
        ]}})
        second = merge_workspace(first, current)
        await assess_workspace(second, llm)
        by_id = {item["id"]: item for item in second["candidates"]}
        self.assertEqual(by_id["c2"]["confidence"], 0.3)
        self.assertEqual(second["assessment_constraints"], [])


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

    async def test_calibration_downgrade_without_new_refutation_is_blocked(self):
        workspace = build_workspace({"app_service": {"candidates": [candidate()]}})
        workspace["candidates"][0]["confidence"] = 0.62
        llm = FakeLLM([{
            "history": [],
            "scores": [{"candidate_id": "c1", "confidence": 0.3, "reason": "仍未找到基线"}],
        }])
        await calibrate_workspace(workspace, [], llm, tau=0.8)
        self.assertEqual(workspace["candidates"][0]["confidence"], 0.62)
        self.assertEqual(workspace["calibration_constraints"], [{
            "candidate_id": "c1", "raw": 0.3, "applied": 0.62,
            "previous_confidence": 0.62,
            "rules": ["downgrade_requires_new_refutation_or_invalidated_support"],
        }])
        self.assertEqual(len(llm.calls), 1)

    async def test_calibration_uses_low_reasoning_and_reuses_negative_history_review(self):
        workspace = build_workspace({"app_service": {"candidates": [candidate()]}})
        workspace["candidates"][0]["confidence"] = 0.6
        history = [{
            "id": "h1", "observed_evidence": {"e1": {"value": "旧证据"}},
            "ground_truth": {"entities": ["old-root"]},
        }]
        llm = FakeLLM([
            {
                "history": [{"id": "h1", "applicable": False, "reason": "机制不同"}],
                "scores": [{"candidate_id": "c1", "confidence": 0.7, "reason": "首次校准"}],
            },
            {
                "history": [],
                "scores": [{"candidate_id": "c1", "confidence": 0.8, "reason": "仅更新候选分"}],
            },
        ])
        await calibrate_workspace(workspace, history, llm, tau=0.8)
        await calibrate_workspace(workspace, history, llm, tau=0.8)
        self.assertEqual(workspace["candidates"][0]["confidence"], 0.8)
        self.assertTrue(all(call[2]["reasoning_effort"] == "low" for call in llm.calls))
        first_payload = json.loads(llm.calls[0][1][1]["content"])
        second_payload = json.loads(llm.calls[1][1][1]["content"])
        self.assertEqual([item["id"] for item in first_payload["history"]], ["h1"])
        self.assertEqual(second_payload["history"], [])
        self.assertEqual(workspace["memory_calibration"]["history"], [{
            "id": "h1", "applicable": False, "reason": "机制不同",
        }])
        self.assertEqual(workspace["memory_calibration"]["reused_history_ids"], ["h1"])
        self.assertEqual(workspace["memory_calibration"]["reviewed_history_ids"], [])

    async def test_changed_history_invalidates_negative_review_cache(self):
        workspace = build_workspace({"app_service": {"candidates": [candidate()]}})
        workspace["candidates"][0]["confidence"] = 0.6
        history = [{
            "id": "h1", "observed_evidence": {"e1": {"value": "旧证据"}},
            "ground_truth": {"entities": ["old-root"]},
        }]
        response = {
            "history": [{"id": "h1", "applicable": False, "reason": "机制不同"}],
            "scores": [{"candidate_id": "c1", "confidence": 0.7, "reason": "校准"}],
        }
        llm = FakeLLM([response, response])
        await calibrate_workspace(workspace, history, llm, tau=0.8)
        changed = [{**history[0], "observed_evidence": {"e1": {"value": "新证据"}}}]
        await calibrate_workspace(workspace, changed, llm, tau=0.8)
        second_payload = json.loads(llm.calls[1][1][1]["content"])
        self.assertEqual([item["observations"] for item in second_payload["history"]], [["新证据"]])
        self.assertEqual(workspace["memory_calibration"]["reused_history_ids"], [])
        self.assertEqual(workspace["memory_calibration"]["reviewed_history_ids"], ["h1"])

    async def test_applicable_history_is_not_reused(self):
        workspace = build_workspace({"app_service": {"candidates": [candidate()]}})
        workspace["candidates"][0]["confidence"] = 0.6
        history = [{
            "id": "h1", "observed_evidence": {"e1": {"value": "相同证据"}},
            "ground_truth": {"entities": ["same-root"]},
        }]
        response = {
            "history": [{"id": "h1", "applicable": True, "reason": "机制相同"}],
            "scores": [{"candidate_id": "c1", "confidence": 0.7, "reason": "校准"}],
        }
        llm = FakeLLM([response, response])
        await calibrate_workspace(workspace, history, llm, tau=0.8)
        await calibrate_workspace(workspace, history, llm, tau=0.8)
        second_payload = json.loads(llm.calls[1][1][1]["content"])
        self.assertEqual([item["id"] for item in second_payload["history"]], ["h1"])
        self.assertEqual(workspace["memory_calibration"]["reused_history_ids"], [])
        self.assertEqual(workspace["memory_calibration"]["reviewed_history_ids"], ["h1"])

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
    @staticmethod
    def roles():
        return [
            APP, RUNTIME, Role("k8s_control_plane", "Kubernetes"),
            Role("network_mesh", "Must not run"),
        ]

    async def test_vanilla_llm_selects_three_once_and_keeps_team_fixed(self):
        from .core import diagnose_vanilla

        selected = {"roles": ["network_mesh", "app_service", "k8s_control_plane"]}
        llm = FakeLLM([selected] + [json.dumps({"candidates": [candidate()]}) for _ in range(9)])
        result = await diagnose_vanilla(
            "task", NAMESPACE, Backend(), self.roles(), llm,
            ExperimentConfig(max_rounds=3, max_steps=2, dynamic_team=False,
                             use_memory=False, calibration=False, share_evidence=False),
        )
        expected_team = selected["roles"]
        self.assertEqual(len(result["rounds"]), 3)
        self.assertEqual([item["team"] for item in result["rounds"]], [expected_team] * 3)
        self.assertEqual(result["team_selection"], {
            "method": "llm_once_per_case", "roles": expected_team, "team_size": 3,
        })
        self.assertEqual([item["decision"]["action"] for item in result["rounds"]],
                         ["continue", "continue", "stop"])
        self.assertTrue(all(not item["history_ids"] for item in result["rounds"]))
        self.assertTrue(all(item["workspace"]["vote_aggregation"]["valid_votes"] == 3
                            for item in result["rounds"]))
        self.assertEqual(sum(call[0] == "vanilla_team_selection" for call in llm.calls), 1)
        self.assertFalse(any(call[0].startswith("expert:container_runtime:") for call in llm.calls))
        self.assertEqual(result["prediction"]["fault_type"], "Misconfiguration")

    async def test_vanilla_rejects_invalid_llm_team_without_fallback(self):
        from .core import diagnose_vanilla

        llm = FakeLLM([{"roles": ["app_service", "app_service", "k8s_control_plane"]}])
        with self.assertRaisesRegex(ValueError, "exactly three unique"):
            await diagnose_vanilla(
                "task", NAMESPACE, Backend(), self.roles(), llm,
                ExperimentConfig(max_rounds=3, max_steps=2, dynamic_team=False),
            )
        self.assertEqual(len(llm.calls), 1)
        self.assertEqual(llm.calls[0][0], "vanilla_team_selection")

    async def test_vanilla_majority_vote_overrides_confidence_average(self):
        from .core import aggregate_vanilla, build_workspace, ranked

        workspace = build_workspace({
            "app_service": {"candidates": [candidate("Misconfiguration", 0.2)]},
            "container_runtime": {"candidates": [candidate("Misconfiguration", 0.4)]},
            "k8s_control_plane": {"candidates": [candidate("Code Defect", 0.99)]},
        })
        aggregate_vanilla(workspace)
        top = ranked(workspace)[0]
        self.assertEqual(top["fault_type"], "Misconfiguration")
        self.assertAlmostEqual(top["confidence"], 2 / 3)
        self.assertEqual(top["aggregation"]["expert_votes"], 2)
        self.assertEqual(top["aggregation"]["method"], "majority_vote")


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


class ContextOptimizationTests(unittest.IsolatedAsyncioTestCase):
    @staticmethod
    def evidence(observation, relation="SUPPORTS"):
        return {
            "source_id": "app_service:q1", "observation": observation, "relation": relation,
            "source": {"tool": "exec_shell", "parameters": {"command": "kubectl get pods"}},
            "time_range": {"start": "a", "end": "b"},
        }

    async def test_old_tool_output_becomes_reference_but_raw_evidence_still_validates(self):
        class RawBackend(ToolBackend):
            async def execute(self, tool, parameters):
                self.calls.append((tool, parameters))
                return "FIRST_RAW_SECRET" if parameters["command"] == "first" else "SECOND_RAW_VISIBLE"

        final = candidate(evidence=[{
            "source_id": "app_service:q1", "observation": "FIRST_RAW_SECRET", "relation": "SUPPORTS",
        }])
        llm = FakeLLM([
            native_tool_call("first"), native_tool_call("second"),
            json.dumps({"candidates": [final]}),
        ])
        result = await run_expert(
            APP, "task", NAMESPACE, RawBackend(), llm, ExperimentConfig(max_steps=4),
        )
        prompt = llm.calls[2][1]
        tool_messages = [json.loads(item["content"]) for item in prompt if item["role"] == "tool"]
        self.assertEqual(len(tool_messages), 2)
        reference, latest = tool_messages
        self.assertEqual(reference["source_id"], "app_service:q1")
        self.assertEqual(reference["query"]["parameters"], {"command": "first"})
        self.assertIn("time_range", reference)
        self.assertEqual(reference["extracted_evidence_ids"], [])
        self.assertNotIn("output", reference)
        self.assertEqual(latest["output"], "SECOND_RAW_VISIBLE")
        self.assertNotIn("FIRST_RAW_SECRET", str(prompt))
        self.assertEqual(result["tool_results"]["app_service:q1"]["output"], "FIRST_RAW_SECRET")
        self.assertEqual(result["candidates"][0]["evidence"][0]["observation"], "FIRST_RAW_SECRET")

    async def test_incident_cache_reuses_raw_record_and_reports_round_deltas(self):
        from .core import CachedToolBackend, collect_evidence

        raw = ToolBackend("pod Running")
        cached = CachedToolBackend(raw, 12000)
        final = json.dumps({"candidates": [candidate(evidence=[{
            "source_id": "app_service:q1", "observation": "pod Running", "relation": "SUPPORTS",
        }])]})
        llm = FakeLLM([native_tool_call(), final, native_tool_call(), final])
        config = ExperimentConfig(max_steps=2)
        _, _, first_calls, first_stats = await collect_evidence(
            [APP], "task", NAMESPACE, raw, llm, config, cached_backend=cached,
        )
        _, _, second_calls, second_stats = await collect_evidence(
            [APP], "task", NAMESPACE, raw, llm, config, cached_backend=cached,
        )
        self.assertEqual((first_calls, second_calls), (1, 0))
        self.assertEqual((first_stats["executions"], first_stats["cache_hits"]), (1, 0))
        self.assertEqual((second_stats["executions"], second_stats["cache_hits"]), (0, 1))
        self.assertEqual(second_stats["cumulative"], {
            "queries": 2, "executions": 1, "cache_hits": 1, "stored_raw_records": 1,
        })
        self.assertEqual(len(raw.calls), 1)
        snapshot = cached.record_snapshot()
        self.assertEqual(len(snapshot), 1)
        self.assertEqual(next(iter(snapshot.values()))["output"], "pod Running")

    async def test_expert_workspace_contains_top_and_owned_candidates_only(self):
        specs = [
            ("top1", "container_runtime", 0.9), ("top2", "container_runtime", 0.8),
            ("top3", "container_runtime", 0.7), ("excluded", "container_runtime", 0.6),
            ("owned", "app_service", 0.1),
        ]
        outputs = {}
        for name, agent, _ in specs:
            item = candidate(evidence=[self.evidence(f"OBS_{name}")])
            item["component"]["name"] = name
            outputs.setdefault(agent, {"candidates": []})["candidates"].append(item)
        workspace = build_workspace(outputs)
        confidence = {name: value for name, _, value in specs}
        for item in workspace["candidates"]:
            item["confidence"] = confidence[item["component"]["name"]]
        llm = FakeLLM([json.dumps({"candidates": [candidate()]})])
        await run_expert(
            APP, "task", NAMESPACE, Backend(), llm, ExperimentConfig(max_steps=2),
            previous_workspace=workspace,
        )
        system = llm.calls[0][1][0]["content"]
        self.assertIn("OBS_top1", system)
        self.assertIn("OBS_owned", system)
        self.assertNotIn("OBS_excluded", system)

    async def test_workspace_assessment_filters_unchanged_candidate_evidence(self):
        from .core import _assessment_fingerprint

        selected = candidate(evidence=[self.evidence("SELECTED_EVIDENCE")])
        other = candidate("Code Defect", evidence=[self.evidence("OTHER_EVIDENCE")])
        other["component"]["name"] = "frontend"
        workspace = build_workspace({"app_service": {"candidates": [selected, other]}})
        selected = next(item for item in workspace["candidates"] if item["component"]["name"] == "geo")
        other = next(item for item in workspace["candidates"] if item["component"]["name"] == "frontend")
        workspace["assessment_cache"] = {other["id"]: {
            "fingerprint": _assessment_fingerprint(workspace, other), "confidence": 0.4,
            "reason": "沿用", "evidence": {ref["id"]: ref["relation"] for ref in other["evidence"]},
        }}
        llm = FakeLLM([{"scores": [{
            "candidate_id": selected["id"], "confidence": 0.7, "reason": "重新评估",
        }]}])
        await assess_workspace(workspace, llm)
        payload = json.loads(llm.calls[0][1][1]["content"])
        self.assertEqual([item["id"] for item in payload["candidates"]], [selected["id"]])
        self.assertIn("SELECTED_EVIDENCE", payload["evidence"][0]["observation"])
        self.assertNotIn("OTHER_EVIDENCE", json.dumps(payload))

    async def test_stop_prompt_retains_ranking_but_only_expands_top_evidence(self):
        top = candidate(evidence=[self.evidence("TOP_EVIDENCE")], gaps=[gap()])
        other = candidate("Code Defect", evidence=[self.evidence("OTHER_EVIDENCE")], gaps=[gap()])
        other["component"]["name"] = "frontend"
        workspace = build_workspace({"app_service": {"candidates": [top, other]}})
        top = next(item for item in workspace["candidates"] if item["component"]["name"] == "geo")
        other = next(item for item in workspace["candidates"] if item["component"]["name"] == "frontend")
        top["confidence"], other["confidence"] = 0.9, 0.2
        llm = FakeLLM([{
            "p_close": 0.2, "delta_p": 0.2, "add_roles": [], "remove_roles": [],
            "focus_gap_id": top["gaps"][0]["id"], "focus_owner": "app_service", "reason": "继续",
        }])
        await stop_or_adjust(workspace, [APP], [APP], 1, llm, ExperimentConfig(), None, 0)
        payload = json.loads(llm.calls[0][1][1]["content"])
        self.assertEqual(len(payload["workspace"]["candidates"]), 2)
        self.assertEqual(payload["workspace"]["prompt_scope"]["detailed_candidate_ids"], [top["id"]])
        self.assertIn("TOP_EVIDENCE", json.dumps(payload))
        self.assertNotIn("OTHER_EVIDENCE", json.dumps(payload))
        self.assertEqual(len(payload["gaps"]), 2)

    async def test_final_adjudication_expands_only_high_and_refuted_evidence(self):
        from .common import FAULT_TYPES, SYSTEM_LEVELS
        from .core import adjudicate_root_cause

        high = candidate(evidence=[self.evidence("HIGH_EVIDENCE")])
        low = candidate("Code Defect", evidence=[self.evidence("LOW_EVIDENCE")])
        low["component"]["name"] = "frontend"
        refuted = candidate("Operation Error", evidence=[self.evidence("REFUTED_EVIDENCE", "REFUTES")])
        refuted["component"]["name"] = "cart"
        workspace = build_workspace({"app_service": {"candidates": [high, low, refuted]}})
        by_name = {item["component"]["name"]: item for item in workspace["candidates"]}
        by_name["geo"]["confidence"] = 0.9
        by_name["frontend"]["confidence"] = 0.2
        by_name["cart"]["confidence"] = 0.1
        component = by_name["geo"]["component"]
        scorecards = [{
            "agent": "app_service", "component": component,
            "system_level_scores": {label: 0.1 for label in SYSTEM_LEVELS},
            "fault_type_scores": {label: 0.1 for label in FAULT_TYPES},
        }]
        response = {
            "component": component,
            "system_level_scores": {label: 0.1 for label in SYSTEM_LEVELS},
            "fault_type_scores": {label: 0.1 for label in FAULT_TYPES},
            "evidence_ids": [], "reason": "保留全部候选并展开关键证据",
        }
        llm = FakeLLM([response])
        await adjudicate_root_cause(workspace, scorecards, [], llm, tau=0.8)
        payload = json.loads(llm.calls[0][1][1]["content"])
        self.assertEqual(len(payload["workspace"]["candidates"]), 3)
        self.assertEqual(set(payload["workspace"]["prompt_scope"]["detailed_candidate_ids"]), {
            by_name["geo"]["id"], by_name["cart"]["id"],
        })
        self.assertIn("HIGH_EVIDENCE", json.dumps(payload))
        self.assertIn("REFUTED_EVIDENCE", json.dumps(payload))
        self.assertNotIn("LOW_EVIDENCE", json.dumps(payload))


class SelectiveExpertTests(unittest.IsolatedAsyncioTestCase):
    class SchedulingLLM:
        def __init__(self, mode, roles):
            self.mode = mode
            self.roles = roles
            self.expert_roles = []

        async def complete(self, stage, messages, **kwargs):
            role_id = stage.split(":")[1]
            self.expert_roles.append(role_id)
            names = {
                "app_service": "geo", "container_runtime": "frontend",
                "k8s_control_plane": "cart", "db_middleware": "mongodb",
            }
            item = candidate(gaps=[gap()])
            item["component"]["name"] = names[role_id]
            return Message(json.dumps({"candidates": [item]}))

        async def json(self, stage, messages, **kwargs):
            if stage == "team_selection":
                return {"roles": [role.id for role in self.roles[:3]]}
            payload = json.loads(messages[1]["content"])
            if stage == "workspace_assessment":
                return {"scores": [
                    {"candidate_id": item["id"], "confidence": 0.7, "reason": "当前证据评估"}
                    for item in payload["candidates"]
                ]}
            if stage == "stop_adjust":
                candidates = payload["workspace"]["candidates"]
                focus_candidate = next(item for item in candidates if item["component"]["name"] == "geo")
                response = {
                    "p_close": 0.3, "delta_p": 0.3, "add_roles": [], "remove_roles": [],
                    "focus_gap_id": focus_candidate["gaps"][0]["id"],
                    "focus_owner": "app_service", "review_candidate_ids": [], "reason": "按需续跑",
                }
                if self.mode == "review":
                    reviewed = next(item for item in candidates if item["component"]["name"] == "frontend")
                    response["review_candidate_ids"] = [reviewed["id"]]
                elif self.mode == "team_adjustment":
                    response["add_roles"] = ["db_middleware"]
                    response["remove_roles"] = ["container_runtime"]
                return response
            raise AssertionError(stage)

    async def run_two_rounds(self, mode):
        k8s = Role("k8s_control_plane", "Kubernetes")
        database = Role("db_middleware", "数据库")
        roles = [APP, RUNTIME, k8s, database]
        llm = self.SchedulingLLM(mode, roles)
        from .core import diagnose

        result = await diagnose(
            "task", NAMESPACE, Backend(), roles, llm,
            ExperimentConfig(
                max_rounds=2, max_steps=2, use_memory=False,
                calibration=False, adjudication=False,
            ),
        )
        return result, llm

    async def test_second_round_only_focus_owner_reruns(self):
        result, llm = await self.run_two_rounds("default")
        self.assertEqual(llm.expert_roles, [
            "app_service", "container_runtime", "k8s_control_plane", "app_service",
        ])
        stats = result["rounds"][1]["tool_stats"]
        self.assertEqual(stats["active_role_ids"], ["app_service"])
        self.assertEqual(stats["reused_role_ids"], ["container_runtime", "k8s_control_plane"])
        self.assertEqual(stats["activation"]["reasons"], {"app_service": ["focus_owner"]})
        self.assertEqual(len(result["workspace"]["candidates"]), 3)

    async def test_team_adjustment_wakes_the_adjusted_team(self):
        result, llm = await self.run_two_rounds("team_adjustment")
        self.assertEqual(llm.expert_roles, [
            "app_service", "container_runtime", "k8s_control_plane",
            "app_service", "k8s_control_plane", "db_middleware",
        ])
        stats = result["rounds"][1]["tool_stats"]
        self.assertEqual(stats["active_role_ids"], ["app_service", "k8s_control_plane", "db_middleware"])
        self.assertEqual(stats["reused_role_ids"], [])
        self.assertTrue(stats["activation"]["team_adjusted"])
        self.assertTrue(all(
            reasons == ["team_adjustment"] for reasons in stats["activation"]["reasons"].values()
        ))

    async def test_candidate_review_wakes_only_related_extra_expert(self):
        result, llm = await self.run_two_rounds("review")
        self.assertEqual(llm.expert_roles, [
            "app_service", "container_runtime", "k8s_control_plane",
            "app_service", "container_runtime",
        ])
        first_decision = result["rounds"][0]["decision"]
        self.assertEqual(first_decision["review_roles"], ["container_runtime"])
        stats = result["rounds"][1]["tool_stats"]
        self.assertEqual(stats["active_role_ids"], ["app_service", "container_runtime"])
        self.assertEqual(stats["reused_role_ids"], ["k8s_control_plane"])
        self.assertEqual(stats["activation"]["reasons"], {
            "app_service": ["focus_owner"], "container_runtime": ["candidate_review"],
        })


class StructuredTelemetryTests(unittest.IsolatedAsyncioTestCase):
    @staticmethod
    def table(columns, rows):
        widths = [max(len(str(column)), *(len(str(row[index])) for row in rows))
                  for index, column in enumerate(columns)]
        return "\n".join(
            " ".join(str(value).rjust(widths[index]) for index, value in enumerate(row))
            for row in [columns, *rows]
        )

    def test_nested_configmap_flattens_and_only_compares_explicit_previous_output(self):
        from .core import structure_tool_output

        def raw(cart="on"):
            return json.dumps({
                "kind": "ConfigMap", "metadata": {"name": "flagd-config"},
                "data": {"flags": json.dumps({
                    "cartFailure": {"defaultVariant": cart},
                    "adHighCpu": {"defaultVariant": "off"},
                })},
            })

        first = structure_tool_output("exec_shell", {"command": "kubectl get cm -o json"}, raw())
        fields = {item["path"]: item["value"] for item in first["fields"]}
        self.assertEqual(fields["data.flags.cartFailure.defaultVariant"], "on")
        self.assertEqual(fields["data.flags.adHighCpu.defaultVariant"], "off")
        self.assertEqual(first["changes"], [])
        self.assertEqual(first["comparison"], "no_previous_same_query_output")
        changed = structure_tool_output(
            "exec_shell", {"command": "kubectl get cm -o json"}, raw(), previous_output=raw("off"),
        )
        self.assertEqual(changed["changes"], [{
            "path": "data.flags.cartFailure.defaultVariant", "before": "off", "after": "on",
        }])

    def test_logs_are_ansi_cleaned_and_exactly_deduplicated(self):
        from .core import structure_tool_output

        summary = structure_tool_output(
            "get_logs", {}, "\x1b[31mERROR failed\x1b[0m\nERROR failed\nWARN other\n",
        )
        self.assertEqual(summary["line_count"], 3)
        self.assertEqual(summary["unique_line_count"], 2)
        self.assertEqual(summary["lines"][0], {"text": "ERROR failed", "count": 2})

    def test_metrics_are_aggregated_using_real_schema(self):
        from .core import structure_tool_output

        output = self.table(
            ["timestamp", "cmdb_id", "kpi_name", "value"],
            [[100, "10.0.0.1.ad", "cpu", 1.0], [115, "10.0.0.1.ad", "cpu", 3.0]],
        )
        summary = structure_tool_output("read_metrics", {"file_path": "cpu.csv"}, output)
        self.assertEqual(summary["row_count"], 2)
        self.assertEqual(summary["groups"], [{
            "cmdb_id": "10.0.0.1.ad", "kpi_name": "cpu", "count": 2,
            "min": 1.0, "max": 3.0, "mean": 2.0, "first": 1.0, "last": 3.0,
            "start_timestamp": 100, "end_timestamp": 115,
        }])

    async def test_trace_call_edges_and_summary_cannot_replace_raw_evidence(self):
        from .core import CachedToolBackend, structure_tool_output

        columns = [
            "trace_id", "span_id", "parent_span", "service_name", "operation_name",
            "start_time", "duration", "has_error", "response",
        ]
        output = self.table(columns, [
            ["t1", "s1", "ROOT", "frontend", "GET", 100, 10, False, 200],
            ["t1", "s2", "s1", "cart", "update", 101, 5, True, 500],
        ])
        summary = structure_tool_output("read_traces", {"file_path": "traces.csv"}, output)
        self.assertEqual(summary["trace_count"], 1)
        self.assertEqual(summary["span_count"], 2)
        self.assertEqual(summary["call_edges"], [{
            "parent": "frontend/GET", "service_name": "cart", "operation_name": "update",
            "response": "500", "count": 1, "error_count": 1, "max_duration": 5.0,
        }])
        backend = CachedToolBackend(ToolBackend(output), 12000)
        record = await backend.execute_record("read_traces", {"file_path": "traces.csv"})
        self.assertEqual(record["output"], output)
        self.assertFalse(record["structured_summary"]["evidence_quoting_allowed"])
        self.assertIn("frontend/GET", record["structured_summary"]["serialization"])


if __name__ == "__main__":
    unittest.main()
