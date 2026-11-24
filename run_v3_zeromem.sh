#!/bin/bash
# v3 pass 1: all 13 native cases, per-case isolated memory (empty history = zero-memory
# effect) with memory recording kept for the later train/test split.
cd "$(dirname "$0")"
PY=venv/bin/python
OUT=aiopslab/data/results/paper_experiments/v3_zeromem
mkdir -p logs

lane_a() {
  for p in assign_to_non_existent_node_social_net-analysis-1 \
           auth_miss_mongodb-analysis-1 \
           k8s_target_port-misconfig-analysis-1 \
           k8s_target_port-misconfig-analysis-2 \
           misconfig_app_hotel_res-analysis-1 \
           redeploy_without_PV-analysis-1 \
           revoke_auth_mongodb-analysis-1; do
    echo "[laneA] start $p $(date +%H:%M:%S)"
    $PY -m paper_experiments.run --method ours --problem "$p" \
      --ablation full --v2 --max-rounds 4 --output-root "$OUT" \
      > "logs/v3_zero_${p}.log" 2>&1
    echo "[laneA] done  $p rc=$? $(date +%H:%M:%S)"
    sleep 45
  done
}

lane_b() {
  for p in k8s_target_port-misconfig-analysis-3 \
           revoke_auth_mongodb-analysis-2 \
           scale_pod_zero_social_net-analysis-1 \
           user_unregistered_mongodb-analysis-1 \
           user_unregistered_mongodb-analysis-2 \
           wrong_bin_usage-analysis-1; do
    echo "[laneB] start $p $(date +%H:%M:%S)"
    $PY -m paper_experiments.run --method ours --problem "$p" \
      --ablation full --v2 --max-rounds 4 --output-root "$OUT" \
      > "logs/v3_zero_${p}.log" 2>&1
    echo "[laneB] done  $p rc=$? $(date +%H:%M:%S)"
    sleep 45
  done
}

sleep 60  # let the cluster settle after previous runs
lane_a & lane_b &
wait
echo "ALL DONE $(date +%H:%M:%S)"
