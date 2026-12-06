from __future__ import annotations

import unittest

from scenario_augmentation.rca60.design import DEFAULT_OUTPUT, SUPPORTED_MECHANISMS
from scenario_augmentation.rca60.evaluation import (
    DEVELOPMENT_GROUPS, PILOT_GROUPS, VALIDATION_GROUPS, frozen_evaluation_cases,
)


class RCA60EvaluationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sets = frozen_evaluation_cases()
        cls.development = cls.sets["development"]
        cls.validation = cls.sets["validation"]

    def test_frozen_sizes_and_group_order(self):
        self.assertEqual(DEVELOPMENT_GROUPS, ("g002", "g012", "g016", "g019"))
        self.assertEqual(VALIDATION_GROUPS, ("g006", "g027", "g041", "g055"))
        self.assertEqual(len(self.development), 12)
        self.assertEqual(len(self.validation), 12)
        for groups, episodes in ((DEVELOPMENT_GROUPS, self.development), (VALIDATION_GROUPS, self.validation)):
            self.assertEqual([row["group_id"] for row in episodes], [g for g in groups for _ in range(3)])

    def test_development_validation_and_pilot_are_disjoint(self):
        development_ids = {row["episode_id"] for row in self.development}
        validation_ids = {row["episode_id"] for row in self.validation}
        self.assertFalse(development_ids & validation_ids)
        self.assertFalse(set(DEVELOPMENT_GROUPS) & set(VALIDATION_GROUPS))
        self.assertFalse(set(PILOT_GROUPS) & set(DEVELOPMENT_GROUPS))
        self.assertFalse(set(PILOT_GROUPS) & set(VALIDATION_GROUPS))
        self.assertEqual(len(development_ids | validation_ids), 24)

    def test_source_splits_and_combinatorial_holdout(self):
        self.assertTrue(all(row["split"] == "train" for row in self.development))
        self.assertEqual({row["split"] for row in self.validation}, {"validation", "novel_mechanism"})
        self.assertFalse(any(row["split"] == "combinatorial_generalization" for row in self.development + self.validation))

    def test_every_group_has_three_distinct_supported_mechanisms_and_shared_topology(self):
        for episodes in (self.development, self.validation):
            for index in range(0, len(episodes), 3):
                group = episodes[index:index + 3]
                self.assertEqual(len({row["faults"][0]["mechanism"] for row in group}), 3)
                self.assertTrue(all(row["faults"][0]["mechanism"] in SUPPORTED_MECHANISMS for row in group))
                self.assertTrue(all(row["topology"] == group[0]["topology"] for row in group))
                self.assertTrue(all(row["namespace"] == group[0]["namespace"] for row in group))
                self.assertTrue(
                    {row["ground_truth"]["component"]["kind"] for row in group}
                    >= {"Service", "Deployment"}
                )

    def test_combined_evaluation_covers_all_supported_mechanisms(self):
        mechanisms = {
            row["faults"][0]["mechanism"]
            for row in self.development + self.validation
        }
        self.assertEqual(mechanisms, set(SUPPORTED_MECHANISMS))
        self.assertIn("api_contract_v1_v2", {row["faults"][0]["mechanism"] for row in self.validation})


if __name__ == "__main__":
    unittest.main()
