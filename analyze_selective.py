import csv
import json
from pathlib import Path

ROOT = Path("aiopslab/data/results/paper_experiments/ours")
BASELINE = ROOT / "full/20261119_220038"
OPTIMIZED = ROOT / "selective_experts/20261120_001323"


def rows(path):
    with path.open(newline="", encoding="utf-8") as handle:
        return {row["problem_id"]: row for row in csv.DictReader(handle)}


baseline = rows(BASELINE / "results.csv")
optimized = rows(OPTIMIZED / "results.csv")
totals = {key: {"baseline": 0.0, "optimized": 0.0} for key in ("TTA", "llm_calls", "in_tokens", "out_tokens", "tool_calls")}
for problem_id, new in optimized.items():
    if new["error"]:
        continue
    old = baseline[problem_id]
    print(f"\n{problem_id}")
    print(f"  success: {old['success']} -> {new['success']}; component: {old['component_correct']} -> {new['component_correct']}")
    for key in totals:
        before, after = float(old[key]), float(new[key])
        totals[key]["baseline"] += before
        totals[key]["optimized"] += after
        delta = (after - before) / before * 100 if before else 0.0
        print(f"  {key}: {before:.0f} -> {after:.0f} ({delta:+.1f}%)")
    result_path = OPTIMIZED / problem_id / "repeat1/trace.json"
    result = json.loads(result_path.read_text(encoding="utf-8"))
    for round_data in result.get("rounds", []):
        stats = round_data["tool_stats"]
        activation = stats.get("activation", {})
        print(
            f"  round {round_data['round']}: active={stats.get('active_role_ids', [])}, "
            f"reused={stats.get('reused_role_ids', [])}, reasons={activation.get('reasons', {})}"
        )

print("\nTOTALS (four completed cases)")
for key, values in totals.items():
    before, after = values["baseline"], values["optimized"]
    delta = (after - before) / before * 100 if before else 0.0
    print(f"  {key}: {before:.0f} -> {after:.0f} ({delta:+.1f}%)")
