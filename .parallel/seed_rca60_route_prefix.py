"""Reuse a captured Full prefix while revised memories leave its prompts unchanged."""

from copy import deepcopy
import hashlib
import json
from pathlib import Path

from review_rca60_progress import validate_variant_locks
from scenario_augmentation.rca60.required_route import reconcile_prediction
from summarize_rca60_g001_additive import evaluate
from summarize_rca60_mechanism_study import evaluate_run, read_json


def trace_reads_changed_memory(trace, changed_ids):
    if trace["team_selection"]["method"] != "paired_full_initial":
        return True
    if any(changed_ids.intersection(row["history_ids"]) for row in trace["rounds"]):
        return True
    return any(
        key in message["content"] for call in trace["llm_calls"] for message in call["messages"]
        if message.get("role") in {"system", "user"} and isinstance(message.get("content"), str)
        for key in changed_ids
    )


def digest(content):
    return hashlib.sha256(content).hexdigest()


def prediction_fields(prediction):
    return {key: prediction[key] for key in ("component", "system_level", "fault_type")}


def write_json(path, record):
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(record, ensure_ascii=False, indent=2).encode("utf-8")
    staged = path.with_suffix(".tmp")
    staged.write_bytes(payload)
    staged.replace(path)
    return digest(payload)


def seed(reference_work, variant_lock, snapshot, output, episodes):
    reference_lock = read_json(reference_work / "cohort.json")
    validate_variant_locks(reference_lock, variant_lock)
    runs = read_json(reference_work / "status.json")["runs"]
    episode_by_id = {row["episode_id"]: row for row in episodes}
    frozen = (snapshot / "memory.json").read_bytes()
    frozen_sha = digest(frozen)
    if frozen_sha != reference_lock["memory_sha256"]:
        raise ValueError("Frozen memory fingerprint changed before prefix reuse")

    accepted, cuts = {}, []
    for batch, order in enumerate(variant_lock["memory_blocks"], 1):
        original_memory = json.loads(frozen)
        revised_memory = deepcopy(original_memory)
        previous_original_sha = previous_revised_sha = frozen_sha
        changed_ids = set()
        reused_cases = []
        first_rerun = None
        for case in order:
            key = f"{case}:full"
            run = runs.get(key)
            if not run or run["status"] != "completed":
                first_rerun = case
                break
            result_path = Path(run["result_path"])
            original = read_json(result_path)
            trace_path = Path(run["trace_path"])
            trace = read_json(trace_path)
            if trace_reads_changed_memory(trace, changed_ids):
                first_rerun = case
                break
            row = evaluate_run(run, episode_by_id[case], "full", variant_lock["model"], fixed4_additive=True)
            lineage = original["online_memory"]
            raw = (Path(lineage["output_path"]) / "memory.json").read_bytes()
            memories = json.loads(raw)
            if (not row["valid"] or lineage["input_sha256"] != previous_original_sha
                    or lineage["output_sha256"] != digest(raw) or memories[:-1] != original_memory
                    or memories[-1]["id"] != original["memory_record"] or memories[-1]["ground_truth"] is not None
                    or memories[-1]["unverified_prediction"] != prediction_fields(original["prediction"])):
                raise ValueError(f"Source Full lineage is not valid for prefix reuse: {case}")

            before = original["prediction"]
            predicted, route = reconcile_prediction(before, trace["rounds"], trace["llm_calls"])
            revised_hypothesis = prediction_fields(predicted)
            changed = revised_hypothesis != prediction_fields(before)
            if changed:
                changed_ids.add(original["memory_record"])
            updated = {**memories[-1], "unverified_prediction": revised_hypothesis}
            trace_prefix = output / "full" / case / "reused_trace_prefix"
            destination = trace_prefix / result_path.parent.parent.name / result_path.parent.name
            memory_path = trace_prefix / "_memory" / result_path.parent.parent.name / result_path.parent.name
            prior_size = len(revised_memory)
            revised_memory.append(updated)
            next_revised_sha = write_json(memory_path / "memory.json", revised_memory)
            metadata = {
                "input_sha256": previous_revised_sha, "output_sha256": next_revised_sha,
                "input_count": prior_size, "output_count": len(revised_memory),
                "output_path": str(memory_path.resolve()),
            }
            route_check = {
                "observed_required_route": route, "changed": changed,
                "original_component": before["component"], "submitted_component": predicted["component"],
            }
            origin = "verified_trace_prefix"
            source = {"result_path": str(result_path), "trace_path": str(trace_path),
                      "trace_sha256": digest(trace_path.read_bytes())}
            metrics = evaluate(predicted, original["ground_truth"])
            metrics.pop("score")
            both_labels = metrics["system_level_correct"] and metrics["fault_type_correct"]
            stratus = 50 * (metrics["system_level_correct"] + metrics["fault_type_correct"])
            write_json(destination / "result.json", {
                **original, **metrics, "prediction": predicted, "success": both_labels,
                "rca_succ_stratus": stratus, "online_memory": metadata, "required_route_check": route_check,
                "execution_origin": origin, "trace_source": source,
            })
            write_json(destination / "trace.json", {
                **trace, "required_route_check": route_check, "execution_origin": origin, "trace_source": source,
            })
            accepted[key] = {**run, "result_path": str(destination / "result.json"),
                             "trace_path": str(destination / "trace.json"), "online_memory": metadata,
                             "execution_origin": origin, "success": both_labels, "score": stratus}
            previous_original_sha, previous_revised_sha = lineage["output_sha256"], next_revised_sha
            original_memory = memories
            reused_cases.append(case)
        cuts.append({"batch": batch, "reused_cases": reused_cases, "first_online_rerun": first_rerun})
    return accepted, cuts
