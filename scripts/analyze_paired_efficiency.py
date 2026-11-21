import json
import statistics
from pathlib import Path

from paper_experiments.core import ranked

ROOT = Path(__file__).resolve().parents[1]
COMPARISONS = [
    ROOT / "aiopslab/data/results/paper_experiments/native13_llm3_paired/comparison.json",
    ROOT / "aiopslab/data/results/paper_experiments/augmented_llm3_paired/comparison.json",
    ROOT / "aiopslab/data/results/paper_experiments/augmented_mechanism_llm3_paired/comparison_progress.json",
    ROOT / "aiopslab/data/results/paper_experiments/augmented_extra_llm3_paired/comparison_progress.json",
]


def same(left, right):
    return str(left or "").strip().casefold() == str(right or "").strip().casefold()


def correct(prediction, truth):
    component = prediction.get("component") or {}
    expected = truth.get("component") or {}
    return (
        same(prediction.get("system_level"), truth.get("system_level"))
        and same(prediction.get("fault_type"), truth.get("fault_type"))
        and same(component.get("namespace"), expected.get("namespace"))
        and same(component.get("kind"), expected.get("kind"))
        and same(component.get("name"), expected.get("name"))
    )


def describe(rows, method, key):
    values = [row[method][key] for row in rows if row[method].get(key) is not None]
    return {
        "mean": round(statistics.mean(values), 3),
        "median": round(statistics.median(values), 3),
        "total": round(sum(values), 3),
    }


pairs = {}
for path in COMPARISONS:
    for row in json.loads(path.read_text())["results"]:
        if row["run_complete"] and not row.get("unscored"):
            pairs[row["case"]] = row
rows = list(pairs.values())
print("PAIR_COUNT", len(rows))
for method in ("ours", "vanilla_mas"):
    print("FINAL_SUCCESS", method, sum(row[method]["success"] for row in rows), "/", len(rows))
    for key in ("rounds", "tool_calls", "llm_calls", "in_tokens", "out_tokens", "seconds"):
        print("METRIC", method, key, describe(rows, method, key))
    print("EARLY_STOP", method, sum(row[method]["rounds"] < 3 for row in rows))
print("OUTCOMES", {
    "both": sum(row["ours"]["success"] and row["vanilla_mas"]["success"] for row in rows),
    "ours_only": sum(row["ours"]["success"] and not row["vanilla_mas"]["success"] for row in rows),
    "vanilla_only": sum(row["vanilla_mas"]["success"] and not row["ours"]["success"] for row in rows),
    "neither": sum(not row["vanilla_mas"]["success"] and not row["ours"]["success"] for row in rows),
})
for key in ("tool_calls", "llm_calls", "in_tokens", "out_tokens", "seconds"):
    differences = [row["ours"][key] - row["vanilla_mas"][key] for row in rows]
    print("PAIRED_DIFF", key, {
        "ours_minus_vanilla_median": round(statistics.median(differences), 3),
        "ours_lower_cases": sum(value < 0 for value in differences),
        "ours_equal_cases": sum(value == 0 for value in differences),
        "ours_higher_cases": sum(value > 0 for value in differences),
    })

round_correct = {"ours": [0, 0, 0], "vanilla_mas": [0, 0, 0]}
budget_correct = {"ours": [0, 0, 0], "vanilla_mas": [0, 0, 0]}
first_correct = {"ours": [], "vanilla_mas": []}
missing_traces = []
for row in rows:
    truth = json.loads(Path(row["ours"]["result_path"]).read_text())["ground_truth"]
    for method in ("ours", "vanilla_mas"):
        trace_path = Path(row[method]["result_path"]).with_name("trace.json")
        if not trace_path.exists():
            missing_traces.append(str(trace_path))
            continue
        trace = json.loads(trace_path.read_text())
        flags = []
        for round_record in trace.get("rounds", [])[:3]:
            try:
                prediction = ranked(round_record["workspace"])[0]
                flags.append(correct(prediction, truth))
            except Exception:
                flags.append(False)
        for index, flag in enumerate(flags):
            round_correct[method][index] += int(flag)
        for budget in (1, 2, 3):
            index = min(budget, len(flags)) - 1
            budget_correct[method][budget - 1] += int(flags[index])
        if any(flags):
            first_correct[method].append(flags.index(True) + 1)
print("ROUND_TOP1_CORRECT", round_correct)
print("FIXED_ROUND_BUDGET_TOP1_CORRECT", budget_correct)
print("FIRST_CORRECT", {
    method: {
        "ever_correct": len(values),
        "round1": values.count(1),
        "round2": values.count(2),
        "round3": values.count(3),
        "median": statistics.median(values) if values else None,
    }
    for method, values in first_correct.items()
})
print("MISSING_TRACES", len(missing_traces))
print("OURS_ADVANTAGE_CASES")
for row in rows:
    if row["ours_advantage"]:
        print(row["case"], {
            "ours_rounds": row["ours"]["rounds"],
            "vanilla_rounds": row["vanilla_mas"]["rounds"],
            "ours_tools": row["ours"]["tool_calls"],
            "vanilla_tools": row["vanilla_mas"]["tool_calls"],
            "ours_llm": row["ours"]["llm_calls"],
            "vanilla_llm": row["vanilla_mas"]["llm_calls"],
            "ours_seconds": round(row["ours"]["seconds"], 1),
            "vanilla_seconds": round(row["vanilla_mas"]["seconds"], 1),
        })
