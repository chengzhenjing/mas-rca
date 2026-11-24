#!/bin/bash
# v3 pass 1 rerun: serial, one case at a time (parallel lanes caused PVC/service races).
cd "$(dirname "$0")"
PY=venv/bin/python
OUT=aiopslab/data/results/paper_experiments/v3_zeromem
mkdir -p logs

sleep 60  # let the cluster settle
for p in assign_to_non_existent_node_social_net-analysis-1 \
         auth_miss_mongodb-analysis-1 \
         k8s_target_port-misconfig-analysis-3 \
         scale_pod_zero_social_net-analysis-1 \
         user_unregistered_mongodb-analysis-1 \
         user_unregistered_mongodb-analysis-2 \
         wrong_bin_usage-analysis-1; do
  echo "[rerun] start $p $(date +%H:%M:%S)"
  $PY -m paper_experiments.run --method ours --problem "$p" \
    --ablation full --v2 --max-rounds 4 --output-root "$OUT" \
    > "logs/v3_zero_${p}.log" 2>&1
  echo "[rerun] done  $p rc=$? $(date +%H:%M:%S)"
  sleep 60
done
echo "ALL DONE $(date +%H:%M:%S)"
