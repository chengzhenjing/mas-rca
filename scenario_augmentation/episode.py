"""Bind the three augmentation axes to one registered analysis episode."""

import atexit
import re
from concurrent.futures import ThreadPoolExecutor
from time import monotonic, sleep

from paper_experiments.common import GROUND_TRUTH, ground_truth_for
from .fault_timing_adapter import FaultTimingAdapter
from .target_topology_adapter import TargetTopologyAdapter
from .targets import resolve_target
from .workload_adapter import phases, run_workload


class Episode:
    def __init__(self, row):
        self.row = row
        self.base_id = row["native_problem_id"]
        self.pair_id = row["pair_id"]
        if (
            not re.fullmatch(r"[A-Za-z0-9_-]+", row["episode_id"])
            or type(row["repeat"]) is not int
            or row["repeat"] < 1
        ):
            raise ValueError("Invalid episode identity or repeat")
        target = row["scenario"]["target"]["name"]
        self.problem_id = resolve_target(
            self.base_id, target, row["seed"], GROUND_TRUTH
        )
        expected = GROUND_TRUTH[self.problem_id]
        if row["ground_truth"]["namespace"] != expected["namespace"]:
            raise ValueError("Episode namespace differs from the registered target")
        self.ground_truth = ground_truth_for(self.problem_id)
        if target == "single_replica":
            from .targets import single_replica_name

            expected_component = {
                "kind": "Deployment",
                "name": single_replica_name(expected["faulty_service"]),
            }
            if row["ground_truth"]["component"] != expected_component:
                raise ValueError("Single-replica target must use its stable faulty Deployment name")
            self.ground_truth["component"] = {
                "namespace": expected["namespace"],
                **expected_component,
            }
        self.workload = row["scenario"]["workload"]
        phases(self.workload)
        self.timing = FaultTimingAdapter(row["scenario"]["timing"])
        self.observability = row["observability"]
        self.observability_pair_id = row["observability_pair_id"]
        expected_observability = {
            1: ("full", []),
            2: ("no_trace", ["get_traces", "read_traces"]),
        }
        expected_name, expected_masked = expected_observability[row["repeat"]]
        if (
            self.observability.get("name") != expected_name
            or self.observability.get("masked_actions") != expected_masked
        ):
            raise ValueError("Observability condition does not match the planned repeat")
        self.masked_actions = list(expected_masked)
        self.report = {
            key: row[key]
            for key in (
                "episode_id", "pair_id", "observability_pair_id", "repeat", "seed",
                "scenario", "observability",
            )
        }
        self.report.update(
            base_problem_id=self.base_id,
            effective_problem_id=self.problem_id,
            ground_truth=self.ground_truth,
            events=self.timing.events,
        )
        self.exit_callback = self.abort

    def start(self, problem):
        target = self.row["scenario"]["target"]["name"]
        inject, recover = problem.inject_fault, problem.recover_fault
        if target == "single_replica":
            topology = TargetTopologyAdapter(self.row, kubectl=problem.kubectl)

            def inject():
                self.report["target"] = topology.inject()
                deadline = monotonic() + 120
                while True:
                    checks = topology.verify()
                    if checks["passed"]:
                        self.report["target_verification"] = checks
                        return
                    if monotonic() >= deadline:
                        raise RuntimeError(
                            f"Single-replica target verification failed: {checks}"
                        )
                    sleep(2)

            def recover():
                if "target" not in self.report:
                    return  # inject() handles its own partial failure.
                topology.recover()
                if not topology.wait_for_recovery():
                    raise RuntimeError("Single-replica recovery did not converge")

        def restore():
            recover()
            if self.timing.duration is not None:
                problem.kubectl.wait_for_ready(problem.namespace, max_wait=120)
                self.report["recovery_pods_ready"] = True

        atexit.register(self.exit_callback)
        if self.timing.delay:
            # Collect healthy traffic from the native request mix during the pre-fault window.
            # Join before the measured workload because native wrk uses a fixed Job name.
            with ThreadPoolExecutor(max_workers=1) as pool:
                self.timing.mark("prefault_workload_submitted")
                warmup = pool.submit(problem.start_workload)
                self.timing.start(inject, restore)
                warmup.result()
                self.timing.mark("prefault_workload_joined")
        else:
            self.timing.start(inject, restore)
        self.timing.mark("workload_started")
        self.report["workload"] = run_workload(problem, self.workload)
        self.timing.mark("workload_returned")

    def abort(self):
        self.finish(abort=True)

    def finish(self, *, abort=False):
        try:
            self.timing.finish(abort=abort)
        finally:
            if not self.timing.needs_recovery:
                atexit.unregister(self.exit_callback)
