"""AIOpsLab lifecycle, native scoring, external adapters, and batch summaries."""

from __future__ import annotations

import asyncio
import atexit
import csv
import hashlib
import json
import os
import re
import shutil
import subprocess
import time
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

from dotenv import dotenv_values

from .memory_retrieval import SemanticMemoryRetriever
from .service_metadata import collect_service_metadata
from aiopslab.orchestrator import Orchestrator
from aiopslab.orchestrator.orchestrator import exit_cleanup_fault
from aiopslab.paths import RESULTS_DIR

from .baselines import external_metrics, external_prediction, external_submission
from .common import (
    ROOT, GROUND_TRUTH, ExperimentConfig, TrackedLLM, config_for, dump,
    ground_truth_for, joint_rca_summary, load_roles, paired_initial_team, vanilla_config_for,
)
from .core import MemoryStore, diagnose
from .vanilla_mas import diagnose_vanilla
from .static_mas import diagnose_mabc, diagnose_trioxpert

STATIC_STYLE_METHODS = {"trioxpert_style", "mabc_style"}

RESULT_FIELDS = [
    "method", "condition", "problem_id", "episode_id", "pair_id", "observability_pair_id",
    "observability_condition", "masked_actions", "base_problem_id", "repeat", "success", "system_level_correct",
    "fault_type_correct", "component_correct", "pair_at_1", "rca_succ_stratus",
    "root_cause_precision", "root_cause_recall", "root_cause_f1", "root_cause_exact_set",
    "predicted_root_cause_count", "truth_root_cause_count",
    "component_set_precision", "component_set_recall", "component_set_f1", "component_exact_set", "TTA",
    "rounds", "tool_calls", "llm_calls", "in_tokens", "out_tokens", "reasoning_tokens", "error",
]


def _same(left, right) -> bool:
    return str(left or "").strip().casefold() == str(right or "").strip().casefold()


def make_result(
    method: str, problem_id: str, repeat: int, condition: str, native: dict,
    *, prediction: dict | None, config: ExperimentConfig | None, llm: TrackedLLM,
    tool_calls: int, rounds: int | None, truth_override: dict | None = None,
) -> dict:
    truth = truth_override or ground_truth_for(problem_id)
    prediction = prediction or {}
    level_correct = bool(native.get("system_level_correct", _same(prediction.get("system_level"), truth["system_level"])))
    fault_correct = bool(native.get("fault_type_correct", _same(prediction.get("fault_type"), truth["fault_type"])))
    predicted_component = prediction.get("component")
    true_component = truth["component"]
    if isinstance(predicted_component, dict):
        component_correct = (
            _same(predicted_component.get("namespace"), (true_component or {}).get("namespace"))
            and _same(predicted_component.get("kind"), (true_component or {}).get("kind"))
            and _same(predicted_component.get("name"), (true_component or {}).get("name"))
        ) if true_component else None
    elif isinstance(predicted_component, str) and predicted_component:
        component_correct = _same(predicted_component, (true_component or {}).get("name")) if true_component else None
    else:
        component_correct = None
    pair_at_1 = (
        bool(level_correct and fault_correct and component_correct)
        if component_correct is not None else None
    )
    return {
        **native,
        "method": method, "problem_id": problem_id, "repeat": repeat, "condition": condition,
        "provider": llm.provider if llm else None, "model": llm.model if llm else None,
        "reasoning_effort": llm.reasoning_effort if llm else None,
        "temperature": getattr(llm, "temperature", None) if llm else None,
        "config": config.to_dict() if config else None,
        "prediction": prediction, "ground_truth": truth,
        "success": bool(native.get("success", level_correct and fault_correct)),
        "system_level_correct": level_correct, "fault_type_correct": fault_correct,
        "component_correct": component_correct, "pair_at_1": pair_at_1,
        "rca_succ_stratus": (level_correct + fault_correct) / 2 * 100,
        "TTA": native.get("TTA"), "rounds": rounds, "tool_calls": tool_calls,
        **(llm.totals() if llm else {}),
        "error": None,
    }


def error_result(method: str, problem_id: str, repeat: int, condition: str, exc: Exception) -> dict:
    result = {
        **{key: None for key in RESULT_FIELDS},
        "method": method, "problem_id": problem_id, "repeat": repeat, "condition": condition,
        "error": f"{type(exc).__name__}: {exc}",
    }
    if method == "vanilla_mas":
        # A validation failure is an incorrect prediction, not a missing evaluation.
        # Never schedule a retry: keep the error for diagnosis and score every metric as false.
        result.update(
            success=False,
            system_level_correct=False,
            fault_type_correct=False,
            component_correct=False,
            root_cause_exact_set=False,
            component_exact_set=False,
            predicted_root_cause_count=0,
        )
    return result


def _reset_native_study_namespace(namespace: str) -> bool:
    """Remove stale native app state only on the official study's assigned Kind worker."""
    if os.environ.get("AIOPSLAB_DIAGNOSTIC_READ_ONLY") != "1":
        return False
    cluster = os.environ.get("AIOPSLAB_CLUSTER", "")
    kubeconfig = os.environ.get("KUBECONFIG", "")
    if (namespace not in {"test-social-network", "test-hotel-reservation"}
            or not re.fullmatch(r"aiops-[a-z]", cluster)
            or Path(kubeconfig).name != f"{cluster}.kubeconfig"):
        raise ValueError("Native study namespace reset requires its dedicated Kind worker")
    kubectl = ["kubectl", "--kubeconfig", kubeconfig, "--request-timeout=30s"]
    deleted = subprocess.run(
        [*kubectl, "delete", "namespace", namespace, "--ignore-not-found", "--wait=true", "--timeout=180s"],
        capture_output=True, text=True, check=False, timeout=210,
    )
    if deleted.returncode != 0:
        remaining = subprocess.run(
            [*kubectl, "get", "namespace", namespace, "--ignore-not-found", "-o", "name"],
            capture_output=True, text=True, check=True, timeout=35,
        )
        if remaining.stdout.strip():
            raise RuntimeError(f"Native study namespace {namespace} could not be reset: {deleted.stderr.strip()}")
    return True


def _cleanup(orch: Orchestrator, *, native_recovery: bool = True) -> None:
    problem = orch.session.problem if orch.session else None
    recover_fault = native_recovery and getattr(orch, "native_fault_started", False)
    if problem is not None:
        try:
            if recover_fault:
                problem.recover_fault()
        finally:
            try:
                if recover_fault:
                    atexit.unregister(exit_cleanup_fault)
            except Exception:
                pass
            try:
                problem.app.cleanup()
            except RuntimeError:
                if not native_recovery or not _reset_native_study_namespace(problem.namespace):
                    raise
    if hasattr(orch, "prometheus"):
        try:
            orch.prometheus.teardown()
        except Exception as exc:
            # Cleanup is best-effort: never replace a completed diagnosis with a
            # telemetry teardown error. The next deploy still validates readiness.
            print(f"[cleanup warning] Prometheus teardown failed: {type(exc).__name__}: {exc}", flush=True)


def _collect_services(orch, namespace: str, memory: MemoryStore | None, context: dict, before: str) -> dict:
    baseline = memory.latest_services(context=context, before=before) if memory else None
    serialize = orch.kubectl.apps_v1_api.api_client.sanitize_for_serialization
    return collect_service_metadata(
        serialize(orch.kubectl.apps_v1_api.list_namespaced_deployment(namespace).items),
        serialize(orch.kubectl.core_v1_api.list_namespaced_pod(namespace).items),
        serialize(orch.kubectl.core_v1_api.list_namespaced_service(namespace).items),
        previous=baseline["services"] if baseline else None,
        baseline_round_id=baseline["round_id"] if baseline else None,
    )


async def run_ours_problem(
    problem_id: str, folder: Path, llm: TrackedLLM, config: ExperimentConfig,
    memory: MemoryStore | None, classification: str, repeat: int, condition: str,
    method: str = "ours", episode=None, vanilla_seed: int | str = 0, online_memory: bool = False,
    required_route_check: bool = False,
) -> dict:
    folder.mkdir(parents=True, exist_ok=True)
    call_offset = len(llm.calls)
    root_cause_count = getattr(episode, "root_cause_count", 1)
    config = replace(config, dual_evidence_sweep=(
        method == "ours" and root_cause_count == 2 and config.adjudication and config.dual_evidence_sweep
    ))
    round_answers_path = folder / "round_answers.json"
    round_answers = {
        "provider": llm.provider, "model": llm.model, "problem_id": problem_id,
        "episode_id": episode.row["episode_id"] if episode else None,
        "repeat": repeat, "force_rounds": config.force_rounds,
        "complete": False, "error": None, "rounds": [],
    }

    def save_round(round_record):
        round_answers["rounds"].append({
            key: round_record.get(key) for key in (
                "round", "team", "answer", "root_cause_answers", "decision", "history_ids",
            )
        })
        dump(round_answers_path, round_answers)

    dump(round_answers_path, round_answers)
    orch = Orchestrator(results_dir=folder)
    orch.register_agent(None, name=f"paper-{method}")
    try:
        if episode is None:
            _reset_native_study_namespace(GROUND_TRUTH.get(problem_id, {}).get("namespace", ""))
        if episode:
            from scenario_augmentation.rca60.dual import DUAL_MODE

            if episode.row.get("execution_mode") == DUAL_MODE:
                from scenario_augmentation.rca60.problem import RCA60Analysis

                orch.probs.PROBLEM_REGISTRY[problem_id] = lambda: RCA60Analysis(episode.row)
        options = (
            {
                "start_scenario": episode.start,
                "masked_actions": getattr(episode, "masked_actions", []),
            }
            if episode else {}
        )
        description, instructions, _ = orch.init_problem(problem_id, **options)
        task = f"{description}\n\n{instructions}"
        problem = orch.session.problem
        roles = load_roles(classification)
        backend = orch.action_backend
        ticket = episode.row.get("incident_ticket") if episode else None
        if ticket:
            since = episode.report.get("events", {}).get("injection_started")
            if ticket.get("protocol") == "rca60_controlled_v1":
                from scenario_augmentation.rca60.observations import RCA60ObservationBackend, scoped_roles

                backend = RCA60ObservationBackend(backend, problem.namespace, ticket, since=since)
            else:
                from scenario_augmentation.dynamic_single.observations import ObservationBackend, scoped_roles

                backend = ObservationBackend(backend, problem.namespace, ticket, since=since)
            roles = scoped_roles(roles)
            opening = await backend.opening_observation(ticket["reporting_service"])
            task = (f"{description}\n\n{backend.brief(ticket['intake'])}\n"
                    + "报障端日志采样：" + json.dumps(opening, ensure_ascii=False))
            episode.report["opening_observation"] = opening
            config = replace(config, broadcast_scan=False, scan_signature_rules=False)
            episode.report.update(incident_ticket=ticket, dynamic_design=episode.row["dynamic_design"])
        orch.session.start()
        context = services = started_at = None
        if method == "ours" or (method == "vanilla_mas" and memory is not None):
            app_name = getattr(problem.app, "name", problem.namespace)
            context = {
                "application": re.sub(r"[^a-z0-9]+", "-", app_name.lower()).strip("-"),
                "namespace": problem.namespace, "symptom": f"{app_name} 服务异常",
            }
            started_at = datetime.now(timezone.utc).isoformat()
            services = _collect_services(orch, problem.namespace, memory, context, started_at)
        if method == "vanilla_mas":
            outcome = await diagnose_vanilla(
                task, problem.namespace, backend, roles, llm, config, memory,
                context=context, services=services, root_cause_count=root_cause_count,
                seed=f"{vanilla_seed}:{problem_id}:{repeat}",
                round_callback=save_round,
                **({"calibration_history": True} if online_memory and config.calibration else {}),
            )
        elif method in STATIC_STYLE_METHODS:
            diagnose_static = diagnose_trioxpert if method == "trioxpert_style" else diagnose_mabc
            outcome = await diagnose_static(
                task, problem.namespace, backend, roles, llm, config,
                root_cause_count=root_cause_count, round_callback=save_round,
            )
        else:
            team_seed = f"{vanilla_seed}:{problem_id}:{repeat}"
            if config.initial_team is None and roles:
                # Pair the opening team with Vanilla so only subsequent mechanisms differ.
                opening_team = paired_initial_team(roles, team_seed, config.max_team_size)
                config = replace(config, initial_team=tuple(role.id for role in opening_team))
            outcome = await diagnose(
                task, problem.namespace, backend, roles, llm, config, memory,
                context=context, services=services, root_cause_count=root_cause_count,
                round_callback=save_round, team_seed=team_seed,
            )
        route_check = None
        if required_route_check:
            from scenario_augmentation.rca60.required_route import reconcile_prediction

            original = outcome["prediction"]
            chosen, route = reconcile_prediction(original, outcome["rounds"], llm.calls[call_offset:])
            outcome["prediction"] = chosen
            route_check = {
                "observed_required_route": route,
                "changed": chosen is not original,
                "original_component": original["component"],
                "submitted_component": chosen["component"],
            }
        if root_cause_count == 2:
            from .multi_root import evaluate_root_causes, workspace_root_causes

            root_causes = outcome.get("root_causes") or workspace_root_causes(
                outcome["workspace"], min_confidence=config.tau,
            )
            outcome["root_causes"] = root_causes
            submission = {
                "root_causes": [
                    {
                        "component": root["component"],
                        "system_level": root["system_level"],
                        "fault_type": root["fault_type"],
                    }
                    for root in root_causes
                ]
            }
            orch.session.end()
            orch.session.set_solution(submission)
            metrics = evaluate_root_causes(
                submission["root_causes"], episode.ground_truth["root_causes"],
            )
            result = {
                "method": method, "problem_id": problem_id, "repeat": repeat, "condition": condition,
                "provider": llm.provider, "model": llm.model, "temperature": llm.temperature,
                "config": config.to_dict(), "prediction": submission,
                "ground_truth": episode.ground_truth,
                "success": metrics["root_cause_exact_set"],
                "system_level_correct": all(item["system_level_correct"] for item in metrics["per_root_cause"]),
                "fault_type_correct": all(item["fault_type_correct"] for item in metrics["per_root_cause"]),
                "component_correct": metrics["component_exact_set"],
                "pair_at_1": None, "rca_succ_stratus": None,
                "TTA": orch.session.get_duration(), "rounds": len(outcome["rounds"]),
                "tool_calls": sum(item["tool_calls"] for item in outcome["rounds"])
                + outcome.get("adjudication_tool_calls", 0),
                **llm.totals(), **metrics,
                "evaluation_scope": "parallel_independent_dual_root_cause",
                "error": None,
            }
        else:
            top = outcome["prediction"]
            submission = {"system_level": top["system_level"], "fault_type": top["fault_type"]}
            orch.action_backend.perform("submit", submission)
            orch.session.set_solution(submission)
            orch.session.end()
            native = dict(problem.eval(submission, [], orch.session.get_duration()))
            if episode:
                # The host Problem only supplies deployment and workload. Its hard-coded
                # labels belong to the original case, not to this transferred fault.
                for key in ("success", "system_level_correct", "fault_type_correct"):
                    native.pop(key, None)
            result = make_result(
                method, problem_id, repeat, condition, native, prediction=top, config=config,
                llm=llm, tool_calls=sum(item["tool_calls"] for item in outcome["rounds"]),
                rounds=len(outcome["rounds"]),
                truth_override=episode.ground_truth if episode else None,
            )
        result["scan_followup_triggers"] = outcome.get("scan_followup_triggers", [])
        if route_check is not None:
            result["required_route_check"] = route_check
        if episode:
            episode.finish()
            result.update(
                episode_id=episode.row["episode_id"], pair_id=episode.pair_id,
                observability_pair_id=getattr(episode, "observability_pair_id", None),
                observability_condition=getattr(episode, "observability", {}).get("name"),
                masked_actions=getattr(episode, "masked_actions", []),
                base_problem_id=episode.base_id, augmentation=episode.report,
            )
        if ticket:
            result["observation_protocol"] = ticket["protocol"]
            result["diagnostic_tools"] = sorted(backend.actions)
        result["native_observability"] = {
            "backend": orch.action_backend.name,
            "available_actions": sorted(orch.action_backend.actions),
            "masked_actions": getattr(orch.action_backend, "masked_actions", []),
        }
        if method == "ours" and memory and not online_memory:
            final_services = _collect_services(
                orch, problem.namespace, memory, context, datetime.now(timezone.utc).isoformat(),
            )
            memory_record = memory.record(
                problem_id, context=context, services=final_services, started_at=started_at,
                workspace=outcome["workspace"], ground_truth=result["ground_truth"],
            )
            result["memory_record"] = memory_record["id"]
        if online_memory:
            # Subsequent diagnoses get tool evidence and a hypothesis, never the scorer's label.
            workspace = outcome["workspace"] if method == "ours" else {"evidence": [
                {"observation": record["prompt_output"], "source": record["source"]}
                for record in outcome["tool_records"].values() if record["ok"]
            ]}
            prediction = (
                submission if root_cause_count == 2
                else {key: outcome["prediction"][key] for key in ("component", "system_level", "fault_type")}
            )
            result["memory_record"] = memory.record(
                problem_id, context=context, services=services, started_at=started_at,
                workspace=workspace, ground_truth=None, prediction=prediction,
            )["id"]
        orch.session.set_results(result)
        orch.session.to_json()
        dump(folder / "result.json", result)
        trace = {
            "provider": llm.provider, "model": llm.model, "force_rounds": config.force_rounds,
            "round_count": len(outcome["rounds"]),
            "team_selection": outcome["team_selection"], "rounds": outcome["rounds"],
            "active_additions": outcome.get("active_additions", []),
            "adjudication": outcome.get("adjudication"),
            "scan_followup_triggers": outcome.get("scan_followup_triggers", []),
            "llm_calls": llm.calls[call_offset:],
        }
        if route_check is not None:
            trace["required_route_check"] = route_check
        if ticket:
            trace["observation_protocol"] = ticket["protocol"]
        if root_cause_count == 2:
            trace["root_causes"] = outcome["root_causes"]
        if method == "vanilla_mas" or method in STATIC_STYLE_METHODS:
            trace[method] = {
                "inter_round_context": outcome["inter_round_context"],
                "expert_proposals": outcome["expert_proposals"],
                "votes": outcome["votes"],
                "aggregation": outcome.get("aggregation"),
                "tool_records": outcome.get("tool_records", {}),
            }
        dump(folder / "trace.json", trace)
        round_answers.update(complete=True, error=None)
        dump(round_answers_path, round_answers)
        return result
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
        round_answers.update(complete=False, error=error)
        dump(round_answers_path, round_answers)
        dump(folder / "trace.json", {
            "provider": llm.provider, "model": llm.model, "force_rounds": config.force_rounds,
            "round_count": len(round_answers["rounds"]), "error": error,
            "llm_calls": llm.calls[call_offset:],
        })
        raise
    finally:
        if episode is None:
            _cleanup(orch)
        else:
            try:
                episode.abort()
            finally:
                try:
                    dump(folder / "augmentation.json", episode.report)
                finally:
                    _cleanup(orch, native_recovery=False)


async def run_text_problem(
    method: str, problem_id: str, folder: Path, llm: TrackedLLM, max_steps: int,
    repeat: int, condition: str, episode=None,
) -> dict:
    """Run the official client's action loop against the case's observation interface."""
    from aiopslab.utils.status import ResponseParsingError
    from .common import FAULT_TYPES, SYSTEM_LEVELS
    from .official_clients import OfficialClient, REVISION, SOURCE_SHA256

    folder.mkdir(parents=True, exist_ok=True)
    call_offset = len(llm.calls)
    agent = OfficialClient(method, llm)
    orch = Orchestrator(results_dir=folder)
    orch.register_agent(agent, name=f"official-{method}")
    receipts = []
    try:
        if episode is None:
            _reset_native_study_namespace(GROUND_TRUTH.get(problem_id, {}).get("namespace", ""))
        if episode:
            from scenario_augmentation.rca60.dual import DUAL_MODE
            if episode.row.get("execution_mode") == DUAL_MODE:
                from scenario_augmentation.rca60.problem import RCA60Analysis
                orch.probs.PROBLEM_REGISTRY[problem_id] = lambda: RCA60Analysis(episode.row)
        ticket = episode.row["incident_ticket"] if episode else None
        options = {
            "start_scenario": episode.start, "masked_actions": episode.masked_actions,
            "deploy_prometheus": False,
        } if ticket else {}
        description, instructions, _ = orch.init_problem(problem_id, **options)
        backend = orch.action_backend
        backend.read_only = True
        dual = bool(episode and episode.root_cause_count == 2)
        native = ticket is None
        if ticket:
            from scenario_augmentation.rca60.observations import RCA60ObservationBackend
            # Its scoped read-only tools dispatch trusted commands through the native backend.
            backend.read_only = False
            backend = RCA60ObservationBackend(
                backend, orch.session.problem.namespace, ticket,
                since=episode.report.get("events", {}).get("injection_started"),
            )
            opening = await backend.opening_observation(ticket["reporting_service"])
            episode.report["opening_observation"] = opening
            description = f"{description}\n\n{backend.brief(ticket['intake'])}\nOpening observation: {json.dumps(opening, ensure_ascii=False)}"
            root = {"component": {"namespace": "namespace", "kind": "Deployment or Service", "name": "name"},
                    "system_level": "level", "fault_type": "type"}
            contract = {"root_causes": [root]} if dual else root
            submission = f"submit({json.dumps(contract)})"
            apis = {"submit(analysis)": submission}
            for tool in backend.tools:
                definition = tool["function"]
                fields = definition["parameters"]["properties"]
                signature = ", ".join(fields)
                choices = [f"{key}={value['enum']}" for key, value in fields.items()
                           if "enum" in value and key not in {"service", "peer"}]
                apis[f"{definition['name']}({signature})"] = " ".join([definition["description"], *choices])
            instructions = (
                "Use one API call in a bare triple-backtick code block per turn. "
                f"System levels: {', '.join(SYSTEM_LEVELS)}. Fault types: {', '.join(FAULT_TYPES)}. "
                + ("There may be one or two independent root causes. Report only supported causes on distinct components. "
                   if dual else "Report the single root cause and its component. ")
                + f"Submit using this shape: {submission}."
            )
        else:
            apis = dict(backend.actions)
            if "exec_shell" in apis:
                apis["exec_shell"] += " Use read-only kubectl get, describe, logs, top or events on this worker."

        agent.init_context(description, instructions, apis)
        session = orch.session
        session.start()
        observation = "Please take the next action"
        solution = {}
        steps = 0
        tool_calls = 0
        for steps in range(1, max_steps + 1):
            answer = await orch.ask_agent(observation)
            try:
                parsed = orch.parser.parse(answer)
                name, args, kwargs = parsed["api_name"], parsed["args"], parsed["kwargs"]
                if name == "submit":
                    if native and not args and not kwargs:
                        break
                    if len(args) != 1 or kwargs or not isinstance(args[0], dict):
                        raise ValueError("Submit one structured analysis dictionary")
                    proposed = args[0]
                    roots = proposed.get("root_causes") if dual else [proposed]
                    if (not isinstance(roots, list) or not 1 <= len(roots) <= (2 if dual else 1)
                            or any(not isinstance(item, dict) or not {"system_level", "fault_type"} <= item.keys()
                                   or ticket and (not isinstance(item.get("component"), dict)
                                                  or not {"namespace", "kind", "name"} <= item["component"].keys())
                                   for item in roots)):
                        raise ValueError("Use the disclosed root-cause submission schema")
                    solution = proposed
                    break
                if native:
                    params = dict(backend.signature(name).bind(*args, **kwargs).arguments)
                elif kwargs:
                    if args:
                        raise ValueError("Use either positional or named arguments")
                    params = kwargs
                else:
                    params = backend.parameters_from_args(name, args)
                tool_calls += 1
                output = await backend.execute(name, params)
                receipts.append({"source": {"tool": name, "parameters": params}, "ok": not output.startswith("[ERROR]"),
                                 "output": output})
                feedback = output
            except (ResponseParsingError, OSError, TypeError, ValueError, RuntimeError) as exc:
                feedback = str(exc)
            session.add({"role": "env", "content": feedback})
            observation = f"{feedback}\nPlease take the next action"
        session.end()
        session.set_solution(solution)
        truth = episode.ground_truth if episode else ground_truth_for(problem_id)
        if dual:
            from .multi_root import evaluate_root_causes
            score = evaluate_root_causes(solution.get("root_causes", []), truth["root_causes"])
            result = {
                **score, "method": method, "condition": condition, "problem_id": problem_id, "repeat": repeat,
                "success": score["root_cause_exact_set"], "prediction": solution, "ground_truth": truth,
                "provider": llm.provider, "model": llm.model, "temperature": llm.temperature,
                "TTA": session.get_duration(), "rounds": None, "tool_calls": tool_calls,
                "error": None, "evaluation_scope": "parallel_independent_dual_root_cause", **llm.totals(),
            }
        else:
            result = make_result(
                method, problem_id, repeat, condition, {"TTA": session.get_duration()}, prediction=solution,
                config=None, llm=llm, tool_calls=tool_calls, rounds=None, truth_override=truth,
            )
        if episode:
            episode.finish()
            result.update(augmentation=episode.report, observation_protocol=ticket["protocol"],
                          prometheus_deployed=False)
        result.update(agent_steps=steps, max_steps=max_steps,
                      official_client={"revision": REVISION, "source_sha256": SOURCE_SHA256[method]})
        session.set_results(result)
        session.to_json()
        dump(folder / "result.json", result)
        dump(folder / "trace.json", {
            "history": session.to_dict()["trace"], "llm_calls": llm.calls[call_offset:],
            "official_observations": receipts,
        })
        return result
    except Exception as exc:
        dump(folder / "trace.json", {"error": f"{type(exc).__name__}: {exc}", "llm_calls": llm.calls[call_offset:]})
        raise
    finally:
        try:
            if episode:
                episode.abort()
        finally:
            _cleanup(orch, native_recovery=not episode)


def _external_file(root: Path, problem_id: str) -> Path | None:
    return next((path for path in (
        root / f"{problem_id}.json", root / problem_id / "result.json", root / problem_id / "output.json",
    ) if path.exists()), None)


def run_external_problem(
    method: str, problem_id: str, folder: Path, source: Path, repeat: int, condition: str,
) -> dict:
    import json
    path = _external_file(source, problem_id)
    if path is None:
        raise FileNotFoundError(f"No {method} result for {problem_id}")
    raw = external_submission(method, json.loads(path.read_text(encoding="utf-8")))
    prediction = external_prediction(method, raw)
    result = make_result(
        method, problem_id, repeat, condition, {}, prediction=prediction, config=None,
        llm=None, tool_calls=None, rounds=raw.get("rounds"),
    )
    result.update({key: value for key, value in external_metrics(raw).items() if value is not None})
    result["external_raw"] = raw
    dump(folder / "result.json", result)
    return result


def write_summary(root: Path, rows: list[dict], metadata: dict) -> dict:
    done = [row for row in rows if not row.get("error")]

    def mean(key):
        values = [float(row[key]) for row in done if row.get(key) is not None]
        return round(sum(values) / len(values), 4) if values else None

    summary = {
        **metadata, "runs": len(rows), "completed": len(done), "errors": len(rows) - len(done),
        "success_rate": mean("success"), "rca_succ_stratus_mean": mean("rca_succ_stratus"),
        "pair_at_1_mean": mean("pair_at_1"), "component_accuracy": mean("component_correct"),
        "root_cause_precision_mean": mean("root_cause_precision"),
        "root_cause_recall_mean": mean("root_cause_recall"),
        "root_cause_f1_mean": mean("root_cause_f1"),
        "root_cause_exact_set_rate": mean("root_cause_exact_set"),
        "component_set_f1_mean": mean("component_set_f1"),
        "component_exact_set_rate": mean("component_exact_set"),
        "avg_TTA": mean("TTA"), "avg_rounds": mean("rounds"), "avg_tool_calls": mean("tool_calls"),
        "total_in_tokens": sum(row.get("in_tokens") or 0 for row in done),
        "total_out_tokens": sum(row.get("out_tokens") or 0 for row in done),
        "rows": rows,
    }
    if metadata.get("method") in {"stratus", "aoi"}:
        summary.update(joint_rca_summary(rows))
        summary["success_rate"] = summary["joint_accuracy"]
    dump(root / "summary.json", summary)
    with (root / "results.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=RESULT_FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    return summary


async def run_batch(
    method: str, problem_ids: list[str], *, provider: str = "qwen", model: str | None = None,
    ablation: str = "full", config: ExperimentConfig | None = None, repeats: int = 1, max_steps: int = 20,
    classification: str = "system_layer", memory_snapshot: str | Path | None = None,
    external_results: str | Path | None = None, output_root: str | Path | None = None, episode=None,
    reasoning_effort: str | None = None, vanilla_seed: int | str = 0, online_memory: bool = False,
    required_route_check: bool = False,
) -> tuple[Path, dict]:
    multi_agent_methods = {"ours", "vanilla_mas", *STATIC_STYLE_METHODS}
    if episode and (problem_ids != [episode.problem_id] or repeats != 1 or method not in multi_agent_methods | {"react", "flash"}):
        raise ValueError("One episode requires one matching diagnosis run")
    # Episode plans carry independent ground truth; native batch problems still
    # require the static registry. Do not add generated RCA60 IDs to the legacy
    # all-problems catalogue just to pass this guard.
    unknown = [
        problem_id for problem_id in problem_ids
        if problem_id not in GROUND_TRUTH and (episode is None or problem_id != episode.problem_id)
    ]
    if unknown:
        raise ValueError(f"Unknown analysis problems: {unknown}")
    if repeats < 1:
        raise ValueError("repeats must be >= 1")
    if method == "trioxpert_style":
        classification = "trioxpert"
    elif method == "mabc_style":
        classification = "mabc"
    if method == "ours" and config is None:
        config = config_for(ablation, max_steps=max_steps)
    if method == "vanilla_mas" and config is None:
        config = vanilla_config_for(ablation, max_steps=max_steps)
    if method in STATIC_STYLE_METHODS and config is None:
        config = ExperimentConfig(
            max_rounds=1, max_steps=max_steps, dynamic_team=False,
            max_team_size=3 if method == "trioxpert_style" else 7,
            use_memory=False, calibration=False, share_evidence=False, adjudication=False,
        )
    if method == "vanilla_mas" and config.use_memory and memory_snapshot is None:
        raise ValueError("vanilla_memory requires memory_snapshot")
    if online_memory and ((method, ablation) not in {("ours", "full"), ("vanilla_mas", "vanilla_memory"),
                                                     ("vanilla_mas", "vanilla_calibration")}
                          or not episode or not memory_snapshot or not (Path(memory_snapshot) / "memory.json").is_file()):
        raise ValueError("Online memory requires a memory or calibration episode and an input memory.json")
    if required_route_check:
        from scenario_augmentation.rca60.case_profile import MATCHED_BRANCH

        if ((method, ablation) != ("ours", "full") or episode is None
                or episode.row.get("case_profile") != MATCHED_BRANCH or episode.root_cause_count != 1):
            raise ValueError("Required-route checking needs a single-root matched-branch Full episode")
    stamp = datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y%m%d_%H%M%S")
    if online_memory:
        stamp += f"_{time.time_ns() % 1_000_000_000:09d}"
    base = Path(output_root) if output_root else RESULTS_DIR / "paper_experiments" / method / ablation
    root = (base / episode.row["episode_id"] / stamp) if episode else base / stamp
    root.mkdir(parents=True, exist_ok=True)
    llm = (
        None
        if method in {"stratus", "aoi"}
        else TrackedLLM.from_env(provider, reasoning_effort=reasoning_effort, model=model)
    )
    retriever = None
    if method in {"ours", "vanilla_mas"} and (config.use_memory or online_memory):
        retriever = SemanticMemoryRetriever.from_settings(
            dotenv_values(ROOT / ".env"), cache_dir=(base if online_memory else root) / "_rag_cache",
        )
    rows = []
    try:
        for problem_id in problem_ids:
            for repeat in ([episode.row["repeat"]] if episode else range(1, repeats + 1)):
                folder = root / problem_id / f"repeat{repeat}"
                try:
                    if method in {"stratus", "aoi"}:
                        if not external_results:
                            raise ValueError("external_results is required for STRATUS/AOI")
                        row = run_external_problem(method, problem_id, folder, Path(external_results), repeat, ablation)
                    elif method in {"react", "flash"}:
                        row = await run_text_problem(method, problem_id, folder, llm, max_steps, repeat, ablation, episode)
                    elif method in multi_agent_methods:
                        memory = None
                        if method in {"ours", "vanilla_mas"} and (config.use_memory or online_memory):
                            # Each attempt writes its own copy of its assigned input snapshot.
                            memory_path = root / "_memory" / problem_id / f"repeat{repeat}"
                            if memory_snapshot and not memory_path.exists():
                                shutil.copytree(memory_snapshot, memory_path)
                            memory = MemoryStore(memory_path, retriever=retriever)
                        if online_memory:
                            input_sha = hashlib.sha256(memory.file.read_bytes()).hexdigest()
                            input_count = len(memory.records)
                        row = await run_ours_problem(
                            problem_id, folder, llm, config, memory, classification, repeat, ablation,
                            method=method, episode=episode, vanilla_seed=vanilla_seed,
                            **({"online_memory": True} if online_memory else {}),
                            **({"required_route_check": True} if required_route_check else {}),
                        )
                        if online_memory:
                            row["online_memory"] = {
                                "input_sha256": input_sha, "input_count": input_count,
                                "output_sha256": hashlib.sha256(memory.file.read_bytes()).hexdigest(),
                                "output_count": len(memory.records), "output_path": str(memory.path.resolve()),
                            }
                    else:
                        raise ValueError(f"Unknown method: {method}")
                except Exception as exc:
                    import traceback
                    traceback.print_exc()
                    print(f"{method} {problem_id} repeat{repeat} FAILED: {type(exc).__name__}: {exc}", flush=True)
                    row = error_result(method, problem_id, repeat, ablation, exc)
                if episode:
                    row.update(
                        episode_id=episode.row["episode_id"], pair_id=episode.pair_id,
                        observability_pair_id=getattr(episode, "observability_pair_id", None),
                        observability_condition=getattr(episode, "observability", {}).get("name"),
                        masked_actions=getattr(episode, "masked_actions", []),
                        base_problem_id=episode.base_id,
                    )
                rows.append(row)
                dump(folder / "result.json", row)
                print(
                    f"{method} {problem_id} repeat{repeat}: success={row.get('success')} "
                    f"RCA={row.get('rca_succ_stratus')} error={row.get('error')}", flush=True,
                )
    finally:
        if llm:
            try:
                await asyncio.wait_for(llm.close(), timeout=30)
            except Exception as exc:
                print(f"warning: llm.close() did not complete cleanly: {exc!r}", flush=True)
        if retriever:
            try:
                retriever.close()
            except Exception as exc:
                print(f"warning: retriever.close() failed: {exc!r}", flush=True)
    metadata = {
        "method": method, "provider": provider if llm else None, "model": llm.model if llm else None,
        "reasoning_effort": llm.reasoning_effort if llm else None,
        "temperature": getattr(llm, "temperature", None) if llm else None,
        "ablation": ablation, "config": config.to_dict() if config else None,
        "classification": classification if method in multi_agent_methods else None,
        "memory_snapshot": str(memory_snapshot) if memory_snapshot else None,
        "memory_retrieval": retriever.metadata() if retriever else None,
    }
    return root, write_summary(root, rows, metadata)
