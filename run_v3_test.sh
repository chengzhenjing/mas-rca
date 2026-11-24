#!/bin/bash
# v3 pass 3: test split with the frozen shared training memory.
# Snapshot is copied per case by the runner, so test cases cannot read each
# other's outcomes; parallel lanes are safe.
cd "$(dirname "$0")"
PY=venv/bin/python
OUT=aiopslab/data/results/paper_experiments/v3_test
SNAP=aiopslab/data/results/paper_experiments/v3_train_shared_snapshot
TEST="$1"   # comma-separated problem IDs
mkdir -p logs

IFS=',' read -ra PROBLEMS <<< "$TEST"
half=$(( (${#PROBLEMS[@]} + 1) / 2 ))
lane_a=("${PROBLEMS[@]:0:$half}")
lane_b=("${PROBLEMS[@]:$half}")

run_lane() {
  local tag="$1"; shift
  for p in "$@"; do
    echo "[$tag] start $p $(date +%H:%M:%S)"
    $PY -m paper_experiments.run --method ours --problem "$p" \
      --ablation full --v2 --max-rounds 4 --output-root "$OUT" \
      --memory-snapshot "$SNAP" \
      > "logs/v3_test_${p}.log" 2>&1
    echo "[$tag] done  $p rc=$? $(date +%H:%M:%S)"
    sleep 45
  done
}

sleep 60
run_lane laneA "${lane_a[@]}" & run_lane laneB "${lane_b[@]}" &
wait
echo "TEST DONE $(date +%H:%M:%S)"
