from __future__ import annotations

import importlib.util
from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parents[1]
SUMMARIZER_PATH = ROOT / ".parallel" / "summarize_rca60_g001_additive.py"
SPEC = importlib.util.spec_from_file_location("rca60_additive_summary", SUMMARIZER_PATH)
assert SPEC and SPEC.loader
SUMMARIZER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(SUMMARIZER)


class RCA60AdditiveSummaryTest(unittest.TestCase):
    def setUp(self):
        self.truth = {
            "component": {"namespace": "shop", "kind": "Deployment", "name": "payment"},
            "system_level": "Application",
            "fault_type": "Misconfiguration",
        }

    def test_wrong_component_cannot_receive_full_score(self):
        answer = {
            **self.truth,
            "component": {"namespace": "shop", "kind": "Deployment", "name": "tier-1"},
        }
        result = SUMMARIZER.evaluate(answer, self.truth)
        self.assertFalse(result["component_correct"])
        self.assertTrue(result["system_level_correct"])
        self.assertTrue(result["fault_type_correct"])
        self.assertFalse(result["pair_at_1"])
        self.assertAlmostEqual(result["score"], 200.0 / 3.0)

    def test_correct_answer_receives_full_score(self):
        result = SUMMARIZER.evaluate(self.truth, self.truth)
        self.assertTrue(result["pair_at_1"])
        self.assertEqual(result["score"], 100.0)

    def test_full_expected_team_matches_paired_vanilla_seed(self):
        full = SUMMARIZER.expected_config("rca-463931", "full")
        vanilla = SUMMARIZER.expected_config("rca-463931", "vanilla")
        self.assertIsNotNone(full.initial_team)
        self.assertIsNone(vanilla.initial_team)
        self.assertEqual(len(full.initial_team), 3)
        self.assertEqual(len(set(full.initial_team)), 3)
        roles = SUMMARIZER.scoped_roles(SUMMARIZER.load_roles("observability"))
        paired = SUMMARIZER.paired_initial_team(
            roles, "0:rca60-rca-463931-analysis:1", full.max_team_size,
        )
        self.assertEqual(full.initial_team, tuple(role.id for role in paired))
        wrongly_short_seed = SUMMARIZER.paired_initial_team(
            roles, "0:rca-463931:1", full.max_team_size,
        )
        self.assertNotEqual(
            full.initial_team, tuple(role.id for role in wrongly_short_seed),
        )
        other = SUMMARIZER.expected_config("rca-471820", "full")
        self.assertEqual(full.initial_team, SUMMARIZER.expected_config("rca-463931", "full").initial_team)
        self.assertNotEqual(full.initial_team, other.initial_team)
        serialized = __import__("json").loads(__import__("json").dumps(full.to_dict()))
        self.assertIsInstance(serialized["initial_team"], list)
        self.assertEqual(serialized["initial_team"], list(full.initial_team))

    def test_full_requires_all_four_core_mechanisms(self):
        rounds = [{
            "answer": {"calibration": {"reason": "calibrated"}},
            "history_ids": ["memory-1"],
            "decision": {
                "delta_hat": 0.1,
                "add_roles": ["config_expert"],
                "remove_roles": ["logs_expert"],
            },
        }]
        self.assertEqual(SUMMARIZER.mechanism_observations("full", rounds), {
            "dynamic_team": True,
            "marginal_stop": True,
            "memory": True,
            "calibration": True,
        })
        rounds[0]["decision"]["add_roles"] = []
        rounds[0]["decision"]["remove_roles"] = []
        self.assertFalse(SUMMARIZER.mechanism_observations("full", rounds)["dynamic_team"])

    def test_full_calibration_accepts_successful_core_trace_but_not_fallback(self):
        rounds = [{"workspace": {"memory_calibration": {"history": [], "attempt": 1}}}]
        self.assertTrue(SUMMARIZER.mechanism_observations("full", rounds)["calibration"])
        rounds[0]["workspace"]["memory_calibration"] = {
            "method": "assessment_fallback", "history": [],
        }
        self.assertFalse(SUMMARIZER.mechanism_observations("full", rounds)["calibration"])
        rounds[0]["workspace"]["memory_calibration"] = {
            "method": "disabled", "reason": "no_history",
        }
        self.assertFalse(SUMMARIZER.mechanism_observations("full", rounds)["calibration"])

    def test_team_baseline_is_valid_even_when_no_replacement_is_needed(self):
        rounds = [{"decision": {"add_roles": [], "remove_roles": []}}]
        self.assertTrue(
            SUMMARIZER.mechanism_observations("vanilla_dynamic_team", rounds)["dynamic_team"]
        )
        self.assertFalse(SUMMARIZER.mechanism_observations("full", rounds)["dynamic_team"])

    def test_answer_migration_requires_first_to_final_change(self):
        answer = {"component": {"kind": "Deployment", "name": "payment"}}
        later = {"component": {"kind": "Service", "name": "payment"}}
        self.assertTrue(SUMMARIZER.answer_migrated([{"answer": answer}, {"answer": later}]))
        self.assertFalse(SUMMARIZER.answer_migrated([{"answer": answer}, {"answer": answer}]))
        self.assertFalse(SUMMARIZER.answer_migrated([{"answer": answer}]))

    def test_round_errors_include_partial_expert_failures(self):
        self.assertEqual(SUMMARIZER.round_error_count([
            {"errors": ["expert failed", "repair failed"]},
            {"errors": []},
            {},
        ]), 2)

    def test_calibration_reports_before_and_after_winner(self):
        changes = SUMMARIZER.calibration_winner_changes([{
            "round": 1,
            "workspace": {"vote_aggregation": {
                "vote_winner_combination_id": "combo_1",
                "winner_combination_id": "combo_2",
            }},
        }])
        self.assertEqual(changes, [{"round": 1, "before": "combo_1", "after": "combo_2", "changed": True}])


if __name__ == "__main__":
    unittest.main()
