#!/bin/bash
# v3 pass 3: test split with the frozen shared training memory.
# Serial: parallel lanes race on shared cluster resources (prometheus PVC,
# app namespaces) — proven in pass 1.
cd "$(dirname "$0")"
PY=venv/bin/python
OUT=aiopslab/data/results/paper_experiments/v3_test
SNAP=aiopslab/data/results/paper_experiments/v3_train_shared_snapshot
TEST="$1"   # comma-separated problem IDs
mkdir -p logs

IFS=',' read -ra PROBLEMS <<< "$TEST"
sleep 60  # let the cluster settle
for p in "${PROBLEMS[@]}"; do
  echo "[test] start $p $(date +%H:%M:%S)"
  $PY -m paper_experiments.run --method ours --problem "$p" \
    --ablation full --v2 --max-rounds 4 --output-root "$OUT" \
    --memory-snapshot "$SNAP" \
    > "logs/v3_test_${p}.log" 2>&1
  echo "[test] done  $p rc=$? $(date +%H:%M:%S)"
  sleep 60
done
echo "TEST DONE $(date +%H:%M:%S)"
