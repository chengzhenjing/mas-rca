#!/bin/bash
# v3 pass 2: build shared memory from the training split.
# Cases run sequentially; each starts from the accumulated snapshot and its
# resulting memory is merged back, so later train cases see earlier train cases.
cd "$(dirname "$0")"
PY=venv/bin/python
OUT=aiopslab/data/results/paper_experiments/v3_train
SNAP=aiopslab/data/results/paper_experiments/v3_train_shared_snapshot
TRAIN="$1"   # comma-separated problem IDs
mkdir -p logs "$SNAP"
echo "[]" > "$SNAP/memory.json"

IFS=',' read -ra PROBLEMS <<< "$TRAIN"
for p in "${PROBLEMS[@]}"; do
  echo "[train] start $p $(date +%H:%M:%S)"
  $PY -m paper_experiments.run --method ours --problem "$p" \
    --ablation full --v2 --max-rounds 4 --output-root "$OUT" \
    --memory-snapshot "$SNAP" \
    > "logs/v3_train_${p}.log" 2>&1
  echo "[train] done  $p rc=$? $(date +%H:%M:%S)"
  $PY - "$OUT" "$p" "$SNAP" <<'EOF'
import json, sys, glob
out, prob, snap = sys.argv[1], sys.argv[2], sys.argv[3]
mem_files = sorted(glob.glob(f"{out}/*/_memory/{prob}/repeat1/memory.json"))
if not mem_files:
    print(f"[train] WARN no memory produced for {prob}")
    sys.exit(0)
case_records = json.load(open(mem_files[-1]))
shared = json.load(open(f"{snap}/memory.json"))
known = {r["id"] for r in shared}
new = [r for r in case_records if r["id"] not in known]
shared.extend(new)
json.dump(shared, open(f"{snap}/memory.json", "w"), ensure_ascii=False, indent=2)
print(f"[train] memory +{len(new)} -> {len(shared)} records")
EOF
  sleep 45
done
echo "TRAIN DONE $(date +%H:%M:%S)"
