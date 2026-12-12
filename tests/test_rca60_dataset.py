from __future__ import annotations

import asyncio
import copy
import filecmp
import hashlib
import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import yaml

from scenario_augmentation.rca60.design import (
    DEFAULT_OUTPUT, DEFAULT_SOURCE, EXPECTED_GROUPS, MODE, PROTOCOL,
    build_dataset, parse_design, validate_dataset,
)
from scenario_augmentation.rca60.generate import generate
from scenario_augmentation.rca60.manifests import manifest_for_episode, validate_manifest


class RCA60DatasetTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = parse_design(DEFAULT_SOURCE)
        cls.plan = yaml.safe_load((DEFAULT_OUTPUT / "plan.yaml").read_text(encoding="utf-8"))
        cls.episodes = cls.plan["episodes"]

    def test_exact_source_first_row_and_provenance(self):
        self.assertEqual(validate_dataset(self.plan, self.rows)["episodes"], 60)
        first = {}
        for row in self.rows:
            first.setdefault(row["group_id"], row)
        source_hash = hashlib.sha256(DEFAULT_SOURCE.read_bytes()).hexdigest()
        for episode in self.episodes:
            row = first[episode["group_id"]]
            self.assertEqual(episode["episode_id"], row["case_id"])
            self.assertEqual(episode["faults"][0]["design"], row["fault_design"])
            self.assertEqual(episode["topology"]["main_chain"], row["main_chain"])
            self.assertEqual(episode["split"], row["split"])
            self.assertEqual(episode["provenance"]["source_line"], row["source_line"])
            self.assertEqual(episode["provenance"]["source_sha256"], source_hash)
            self.assertEqual(episode["provenance"]["source_group_row"], 1)

    def test_taxonomy_matches_the_implemented_root_mechanisms(self):
        from scenario_augmentation.rca60.design import ground_truth_for

        expected = {
            "readiness_probe_failure": ("Application", "Misconfiguration"),
            "business_http_500": ("Application", "Misconfiguration"),
            "service_target_port": ("Virtualization", "Misconfiguration"),
            "service_selector": ("Virtualization", "Misconfiguration"),
            "process_listen_port": ("Application", "Misconfiguration"),
            "scale_to_zero": ("Virtualization", "Operation Error"),
            "api_contract_v1_v2": ("Application", "Misconfiguration"),
            "edge_delay": ("Operating System", "Network/Storage Issue"),
        }
        self.assertEqual({row["mechanism"] for row in self.rows}, set(expected))
        for mechanism, (level, fault_type) in expected.items():
            with self.subTest(mechanism=mechanism):
                truth = ground_truth_for(mechanism, "ns")
                self.assertEqual((truth["system_level"], truth["fault_type"]), (level, fault_type))

    def test_counts_splits_and_mechanisms(self):
        self.assertEqual(len(self.rows), 180)
        self.assertEqual(len(self.episodes), 60)
        self.assertEqual({row["group_id"] for row in self.episodes}, set(EXPECTED_GROUPS))
        self.assertEqual(Counter(row["split"] for row in self.episodes), Counter({
            "train": 36, "validation": 8,
            "combinatorial_generalization": 8, "novel_mechanism": 8,
        }))
        self.assertEqual(Counter(row["faults"][0]["mechanism"] for row in self.episodes), Counter({
            "service_target_port": 13,
            "scale_to_zero": 11,
            "business_http_500": 10,
            "service_selector": 10,
            "readiness_probe_failure": 9,
            "process_listen_port": 6,
            "api_contract_v1_v2": 1,
        }))
        self.assertNotIn("edge_delay", {row["faults"][0]["mechanism"] for row in self.episodes})

    def test_competitors_are_registered_not_generated(self):
        all_source_ids = {row["case_id"] for row in self.rows}
        selected_ids = {row["episode_id"] for row in self.episodes}
        registered = []
        for episode in self.episodes:
            competitors = episode["competing_hypotheses"]
            self.assertEqual(len(competitors), 2)
            self.assertTrue(all(item["episode_generated"] is False for item in competitors))
            self.assertEqual(episode["incident_ticket"]["intake"], "frontend 的业务请求失败")
            self.assertEqual(episode["incident_ticket"]["protocol"], PROTOCOL)
            source_group = [row for row in self.rows if row["group_id"] == episode["group_id"]]
            for source_row in source_group:
                self.assertEqual(source_row["main_chain"], episode["topology"]["main_chain"])
                self.assertEqual(source_row["independent_branch_count"], len(episode["topology"]["independent_branches"]))
                self.assertEqual(source_row["background_hop_count"], len(episode["topology"]["background_chain"]))
            registered.extend(item["case_id"] for item in competitors)
        self.assertEqual(set(registered) | selected_ids, all_source_ids)
        self.assertFalse(set(registered) & selected_ids)

    def test_all_generated_manifests_match_topology(self):
        for episode in self.episodes:
            path = DEFAULT_OUTPUT / "manifests" / f"{episode['group_id']}.yaml"
            resources = list(yaml.safe_load_all(path.read_text(encoding="utf-8")))
            validate_manifest(resources, episode)
            self.assertEqual(resources[0]["kind"], "Namespace")
            self.assertEqual(resources[0]["metadata"]["name"], episode["namespace"])
            self.assertEqual(resources, manifest_for_episode(episode))
            deployments = [item for item in resources if item["kind"] == "Deployment"]
            self.assertTrue(all(item["spec"]["strategy"]["type"] == "Recreate" for item in deployments))
            payment = next(item for item in deployments if item["metadata"]["name"] == "payment")
            env = payment["spec"]["template"]["spec"]["containers"][0]["env"]
            self.assertEqual(next(item["value"] for item in env if item["name"] == "PORT"), "8080")

    def test_individual_episode_files_and_registry(self):
        registry = json.loads((DEFAULT_OUTPUT / "registry.json").read_text(encoding="utf-8"))
        self.assertEqual(registry["mode"], MODE)
        self.assertEqual(len(registry["groups"]), 60)
        for episode in self.episodes:
            saved = yaml.safe_load((DEFAULT_OUTPUT / "episodes" / f"{episode['episode_id']}.yaml").read_text(encoding="utf-8"))
            self.assertEqual(saved, episode)
            self.assertEqual(saved["application"], "RCA60 Synthetic Chain")
            self.assertEqual(saved["namespace"], f"rca60-{episode['group_id']}")
            self.assertNotEqual(saved["application"], "Social Network")

    def test_reproducible_generation(self):
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder)
            generate(DEFAULT_SOURCE, output)
            for name in ("plan.yaml", "registry.json", "validation.json"):
                self.assertTrue(filecmp.cmp(output / name, DEFAULT_OUTPUT / name, shallow=False), name)
            for episode in self.episodes:
                for relative in (Path("episodes") / f"{episode['episode_id']}.yaml", Path("manifests") / f"{episode['group_id']}.yaml"):
                    self.assertTrue(filecmp.cmp(output / relative, DEFAULT_OUTPUT / relative, shallow=False), str(relative))

    def test_validation_rejects_extra_fault_or_competitor_promotion(self):
        invalid = copy.deepcopy(self.plan)
        invalid["episodes"][0]["faults"].append(copy.deepcopy(invalid["episodes"][0]["faults"][0]))
        with self.assertRaises(ValueError):
            validate_dataset(invalid)
        invalid = copy.deepcopy(self.plan)
        invalid["episodes"][0]["competing_hypotheses"][0]["episode_generated"] = True
        with self.assertRaises(ValueError):
            validate_dataset(invalid)

    def test_problem_registry_contains_main_and_executable_control_ids(self):
        from aiopslab.orchestrator.problems.registry import ProblemRegistry
        from scenario_augmentation.rca60.design import control_episodes

        registry = ProblemRegistry()
        expected = {
            row["problem_id"]
            for episode in self.episodes
            for row in [episode, *control_episodes(episode)]
        }
        actual = {problem_id for problem_id in registry.get_problem_ids() if problem_id.startswith("rca60-")}
        self.assertEqual(actual, expected)

    def test_g001_controls_expand_on_demand_without_changing_main_plan(self):
        from scenario_augmentation.rca60.design import load_episode

        expected = {
            "rca-471820": ("business_http_500", "Deployment", "Application", "Misconfiguration"),
            "rca-898939": ("service_target_port", "Service", "Virtualization", "Misconfiguration"),
        }
        for case_id, (mechanism, kind, level, fault_type) in expected.items():
            row = load_episode(DEFAULT_OUTPUT / "plan.yaml", case_id)
            self.assertEqual(row["episode_id"], case_id)
            self.assertEqual(row["execution_mode"], "rca60_control_competitor")
            self.assertEqual(row["faults"][0]["mechanism"], mechanism)
            self.assertEqual(row["ground_truth"]["component"]["kind"], kind)
            self.assertEqual(row["ground_truth"]["system_level"], level)
            self.assertEqual(row["ground_truth"]["fault_type"], fault_type)
            self.assertEqual(row["namespace"], "rca60-g001")
            self.assertEqual(row["topology"], self.episodes[0]["topology"])
        self.assertEqual(len(self.plan["episodes"]), 60)

    def test_episode_truth_passes_batch_guard_without_joining_legacy_catalogue(self):
        from paper_experiments.common import config_for
        from paper_experiments.runner import run_batch

        row = self.episodes[0]
        episode = SimpleNamespace(problem_id=row["problem_id"], row=row)
        with tempfile.TemporaryDirectory() as folder:
            with patch("paper_experiments.runner.TrackedLLM.from_env", side_effect=RuntimeError("batch guard passed")):
                with self.assertRaisesRegex(RuntimeError, "batch guard passed"):
                    asyncio.run(run_batch(
                        "ours", [row["problem_id"]], episode=episode,
                        config=config_for(use_memory=False), output_root=folder,
                    ))
            with self.assertRaisesRegex(ValueError, "Unknown analysis problems"):
                asyncio.run(run_batch(
                    "ours", ["not-a-native-problem"], config=config_for(use_memory=False), output_root=folder,
                ))


if __name__ == "__main__":
    unittest.main()
