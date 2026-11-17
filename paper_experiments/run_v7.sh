#!/usr/bin/env bash
set -euo pipefail

CURRENT="misconfig_app_hotel_res-analysis-1"
PROBLEMS="revoke_auth_mongodb-analysis-1,assign_to_non_existent_node_social_net-analysis-1,user_unregistered_mongodb-analysis-1,scale_pod_zero_social_net-analysis-1"

run_and_copy() {
  local classification="$1"
  local source_repeat="$2"
  local log="paper_experiments/validation_${classification}_v7.log"
  local output_root="aiopslab/data/results/paper_experiments/classification_comparison/${classification}"

  echo "[$(date)] Running ${classification}"

  venv/bin/python -m paper_experiments.run \
    --method ours \
    --problems "$PROBLEMS" \
    --ablation full \
    --classification "$classification" \
    --repeats 1 \
    --output-root "$output_root" \
    > "$log" 2>&1

  local batch
  batch=$(sed -n 's/.*output=//p' "$log" | tail -n 1)

  if [[ -z "$batch" || ! -d "$batch" ]]; then
    echo "Cannot find output directory for ${classification}" >&2
    exit 1
  fi

  mkdir -p "$batch/$CURRENT"
  cp -R "$source_repeat" "$batch/$CURRENT/"

  venv/bin/python - "$batch" <<'PY'
import json
import sys
from pathlib import Path
from paper_experiments.runner import write_summary

root = Path(sys.argv[1])
metadata = json.loads((root / "summary.json").read_text(encoding="utf-8"))
rows = [
    json.loads(path.read_text(encoding="utf-8"))
    for path in sorted(root.glob("*/repeat*/result.json"))
]
write_summary(root, rows, metadata)
print(f"Merged {len(rows)} cases: {root}")
PY

  echo "[$(date)] Finished ${classification}: ${batch}"
}

run_and_copy \
  "system_layer" \
  "aiopslab/data/results/paper_experiments/ours/full/20261113_145637/$CURRENT/repeat1"

run_and_copy \
  "fault_type" \
  "aiopslab/data/results/paper_experiments/ours/full/20261113_151422/$CURRENT/repeat1"

run_and_copy \
  "observability" \
  "aiopslab/data/results/paper_experiments/classification_comparison/observability/20261113_142623/$CURRENT/repeat1"

echo "All v7 experiments finished."
