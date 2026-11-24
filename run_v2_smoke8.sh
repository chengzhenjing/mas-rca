#!/bin/bash
# v2 smoke run: 8 native cases, zero memory, 2 lanes by app namespace.
cd "$(dirname "$0")"
PY=venv/bin/python
OUT=aiopslab/data/results/paper_experiments/v2_smoke8
mkdir -p logs

lane_a() {
  for p in assign_to_non_existent_node_social_net-analysis-1 \
           auth_miss_mongodb-analysis-1 \
           k8s_target_port-misconfig-analysis-1 \
           scale_pod_zero_social_net-analysis-1; do
    echo "[laneA] start $p $(date +%H:%M:%S)"
    $PY -m paper_experiments.run --method ours --problem "$p" \
      --ablation no_memory --v2 --max-rounds 4 --output-root "$OUT" \
      > "logs/v2_smoke8_${p}.log" 2>&1
    echo "[laneA] done  $p rc=$? $(date +%H:%M:%S)"
  done
}

lane_b() {
  for p in misconfig_app_hotel_res-analysis-1 \
           redeploy_without_PV-analysis-1 \
           revoke_auth_mongodb-analysis-1 \
           wrong_bin_usage-analysis-1; do
    echo "[laneB] start $p $(date +%H:%M:%S)"
    $PY -m paper_experiments.run --method ours --problem "$p" \
      --ablation no_memory --v2 --max-rounds 4 --output-root "$OUT" \
      > "logs/v2_smoke8_${p}.log" 2>&1
    echo "[laneB] done  $p rc=$? $(date +%H:%M:%S)"
  done
}

lane_a & lane_b &
wait
echo "ALL DONE $(date +%H:%M:%S)"
