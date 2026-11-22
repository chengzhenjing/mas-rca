"""Convert one run of external Analysis predictions and score its two RCA labels."""

import json
from pathlib import Path

from paper_experiments.baselines import external_prediction, external_submission
from paper_experiments.common import GROUND_TRUTH, dump, joint_rca_summary


def label_matches(value, expected: str) -> bool:
    return isinstance(value, str) and value.strip().casefold() == expected.casefold()


def adapt_result(method: str, baseline: str, raw: dict, problem_id: str) -> dict:
    raw = external_submission(method, raw)
    truth = GROUND_TRUTH[problem_id]
    prediction = external_prediction(method, raw)
    level_hit = label_matches(prediction.get("system_level"), truth["system_level"])
    fault_hit = label_matches(prediction.get("fault_type"), truth["fault_type"])
    joint_hit = level_hit and fault_hit
    return {
        "baseline": baseline,
        "problem_id": problem_id,
        "ground_truth": {
            "component": truth.get("faulty_service"),
            "system_level": truth["system_level"],
            "fault_type": truth["fault_type"],
        },
        "prediction": prediction,
        "level_hit": level_hit,
        "fault_hit": fault_hit,
        "joint_hit": joint_hit,
        "success": joint_hit,
        "raw": raw,
    }


def convert_batch(results_dir: Path, output_root: Path, problems, baseline, adapt, filenames):
    rows = []
    for problem_id in problems:
        candidates = [results_dir / f"{problem_id}.json"]
        candidates.extend(results_dir / problem_id / name for name in filenames)
        source = next((path for path in candidates if path.is_file()), None)
        try:
            if source is None:
                raise FileNotFoundError("result file not found")
            raw = json.loads(source.read_text(encoding="utf-8"))
            result = adapt(raw, problem_id)
        except (OSError, ValueError, TypeError) as exc:
            result = {
                "baseline": baseline, "problem_id": problem_id, "error": str(exc),
                "level_hit": False, "fault_hit": False, "joint_hit": False, "success": False,
            }
        dump(output_root / problem_id / "result.json", result)
        rows.append({key: result[key] for key in (
            "problem_id", "success", "joint_hit", "level_hit", "fault_hit",
            "tta_seconds", "rounds", "error",
        ) if key in result})
        print(f'[{baseline}] {problem_id}: joint_hit={result["joint_hit"]}'
              + (f' ({result["error"]})' if "error" in result else ""))

    total = len(rows)
    metrics = joint_rca_summary(rows, "level_hit", "fault_hit")
    summary = {
        "baseline": baseline,
        "problems": total,
        "completed": sum("error" not in row for row in rows),
        **metrics,
        "success_rate": metrics["joint_accuracy"],
        "rows": rows,
    }
    dump(output_root / "batch_summary.json", summary)
    print(f'[{baseline}] joint_accuracy={summary["joint_hits"]}/{total} ({summary["joint_accuracy"]:.2%}) → {output_root}')
