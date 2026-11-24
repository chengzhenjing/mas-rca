#!/bin/bash
# Serial retry for v2_fix1 rerun failures, with env-settle delay between cases.
cd "$(dirname "$0")"
PY=venv/bin/python
OUT=aiopslab/data/results/paper_experiments/v2_fix1
mkdir -p logs

# Let the cluster settle after the previous parallel run.
sleep 60
for p in assign_to_non_existent_node_social_net-analysis-1 \
         auth_miss_mongodb-analysis-1 \
         k8s_target_port-misconfig-analysis-1 \
         misconfig_app_hotel_res-analysis-1 \
         redeploy_without_PV-analysis-1 \
         wrong_bin_usage-analysis-1; do
  echo "[serial] start $p $(date +%H:%M:%S)"
  $PY -m paper_experiments.run --method ours --problem "$p" \
    --ablation no_memory --v2 --max-rounds 4 --output-root "$OUT" \
    > "logs/v2_fix1_retry2_${p}.log" 2>&1
  echo "[serial] done  $p rc=$? $(date +%H:%M:%S)"
  sleep 45
done
echo "ALL DONE $(date +%H:%M:%S)"
