#!/bin/bash
# Chaos Workflow 8 案例对照：ours (v2, --scan-rules 显式打开) vs vanilla_mas。
# 必须串行：所有案例共享同一个 social-network 应用，并行会让故障交叉污染。
cd "$(dirname "$0")"
PY=venv/bin/python
PLAN=scenario_augmentation/chaos_workflow/chaos_workflow_plan.yaml
OUT=aiopslab/data/results/paper_experiments/chaos_wf_compare
mkdir -p logs

EPISODES=(
  chaos_wf_netdelay_user__podfailure_text--r001
  chaos_wf_stress_compose__netloss_hometimeline--r001
  chaos_wf_partition_user__podkill_media--r001
  chaos_wf_dns_compose__memstress_poststorage--r001
  chaos_wf_corrupt_text__containerkill_urlshorten--r001
  chaos_wf_duplicate_redis__timeskew_user--r001
  chaos_wf_delay_nginx__cpustress_user--r001
  chaos_wf_partition_hometimeline__podfailure_uniqueid--r001
)

sleep 30
for ep in "${EPISODES[@]}"; do
  for method in ours vanilla_mas; do
    echo "[compare] start $method $ep $(date +%H:%M:%S)"
    extra="--vanilla-seed 20261126 --max-rounds 4"
    if [ "$method" = "ours" ]; then extra="--ablation full --v2 --scan-rules --max-rounds 4"; fi
    $PY -m paper_experiments.run --method "$method" \
      --plan "$PLAN" --episode-id "$ep" $extra \
      --output-root "$OUT" \
      > "logs/compare_${method}_${ep}.log" 2>&1
    echo "[compare] done  $method $ep rc=$? $(date +%H:%M:%S)"
    sleep 45
  done
done
echo "COMPARE DONE $(date +%H:%M:%S)"
