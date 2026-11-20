"""Create a compact audit summary from the frozen LLM-selected-team cohort."""
import argparse
import json
from pathlib import Path


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def diagnosis(result):
    prediction = result.get("prediction") or {}
    truth = result.get("ground_truth") or {}
    return {
        "success": result.get("pair_at_1"),
        "prediction": {
            "component": prediction.get("component"),
            "system_level": prediction.get("system_level"),
            "fault_type": prediction.get("fault_type"),
        },
        "ground_truth": {
            "component": truth.get("component"),
            "system_level": truth.get("system_level"),
            "fault_type": truth.get("fault_type"),
        },
        "component_correct": result.get("component_correct"),
        "system_level_correct": result.get("system_level_correct"),
        "fault_type_correct": result.get("fault_type_correct"),
        "error": result.get("error"),
        "result_path": result.get("_result_path"),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", type=Path, required=True)
    parser.add_argument("--verification", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    cohort = load(args.cohort)
    documents = [load(path) for group in ("native", "augmented")
                 for path in cohort["inputs"][group]]
    sources = [{
        "path": str(path),
        "dataset": document["dataset"],
        "expected_cases": document["expected_cases"],
        "observed_pairs": document["observed_pairs"],
        "completed_pairs": document["completed_pairs"],
        "unscored_pairs": document["unscored_pairs"],
        "ours_advantages": document["ours_advantages"],
        "vanilla_advantages": document["vanilla_advantages"],
        "ours_errors": document["ours_errors"],
        "vanilla_errors": document["vanilla_errors"],
    } for path, document in zip(
        [Path(path) for group in ("native", "augmented") for path in cohort["inputs"][group]],
        documents,
    )]
    advantages = []
    for item in cohort["advantage_cases"]:
        row = {"cohort": item["cohort"], "case": item["case"], "dataset": item["dataset"]}
        for method in ("ours", "vanilla_mas"):
            result_path = Path(item[method]["result_path"])
            result = load(result_path)
            result["_result_path"] = str(result_path)
            row[method] = diagnosis(result)
            if method == "vanilla_mas":
                trace = load(result_path.with_name("trace.json"))
                row[method]["selected_experts"] = trace.get("team_selection", {}).get("roles")
        advantages.append(row)
    payload = {
        "cohort": str(args.cohort.resolve()),
        "native": cohort["native"],
        "augmented": cohort["augmented"],
        "total": cohort["total"],
        "total_unscored_pairs": sum(source["unscored_pairs"] for source in sources),
        "total_ours_errors": sum(source["ours_errors"] for source in sources),
        "total_vanilla_errors": sum(source["vanilla_errors"] for source in sources),
        "sources": sources,
        "advantage_cases": advantages,
    }
    if args.verification:
        verification = load(args.verification)
        payload["independent_verification"] = {
            "path": str(args.verification.resolve()),
            "completed_pairs": verification["completed_pairs"],
            "ours_advantages": verification["ours_advantages"],
            "vanilla_advantages": verification["vanilla_advantages"],
            "ours_errors": verification["ours_errors"],
            "vanilla_errors": verification["vanilla_errors"],
            "reproduced_advantage": verification["ours_advantages"] == 1,
        }
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({key: value for key, value in payload.items()
                      if key not in {"sources", "advantage_cases"}}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
