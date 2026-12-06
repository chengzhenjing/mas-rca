#!/usr/bin/env bash
set -euo pipefail

BASE=/home/aiopslab-test
PROJECT="$BASE/AIOpsLab"
PARALLEL="$PROJECT/.parallel"
LETTERS=(a b c d e f g h i j k l m n o p q r s t u v w x y z aa ab ac ad ae af)
mkdir -p "$PARALLEL" "$PROJECT/logs"
cd "$PROJECT"
export XDG_CACHE_HOME="$BASE/.cache"

cat > /etc/sysctl.d/99-aiopslab-test.conf <<'EOF'
fs.inotify.max_user_instances=8192
fs.inotify.max_user_watches=1048576
EOF
sysctl -p /etc/sysctl.d/99-aiopslab-test.conf

cp "$BASE/kubeconfig" "$PARALLEL/kind.kubeconfig"
chmod 600 "$PARALLEL/kind.kubeconfig"
cp "$PROJECT/scripts/kind-config-remote.yaml" "$BASE/kind-thirty-two-worker.yaml"

for index in "${!LETTERS[@]}"; do
  letter="${LETTERS[$index]}"
  if [[ "$index" -eq 0 ]]; then
    continue
  fi
  cluster="aiops-$letter"
  kubeconfig="$PARALLEL/$cluster.kubeconfig"
  if ! kind get clusters 2>/dev/null | grep -qx "$cluster"; then
    kind create cluster \
      --name "$cluster" \
      --config "$BASE/kind-thirty-two-worker.yaml" \
      --kubeconfig "$kubeconfig" \
      --wait 180s
  elif [[ ! -s "$kubeconfig" ]]; then
    kind export kubeconfig --name "$cluster" --kubeconfig "$kubeconfig"
  fi
  chmod 600 "$kubeconfig"
done

CONFIG_TMP="$PARALLEL/local_workers.yaml.tmp"
echo "workers:" > "$CONFIG_TMP"
for index in "${!LETTERS[@]}"; do
  letter="${LETTERS[$index]}"
  if [[ "$index" -eq 0 ]]; then
    cluster=kind
  else
    cluster="aiops-$letter"
  fi
  cat >> "$CONFIG_TMP" <<EOF
  - id: worker-$letter
    cluster: $cluster
    kubeconfig: $PARALLEL/$cluster.kubeconfig
    prometheus_port: $((32000 + index))
    jaeger_port: $((16686 + index))
EOF
done
mv "$CONFIG_TMP" "$PARALLEL/local_workers.yaml"
chmod 600 "$PARALLEL/local_workers.yaml"

"$PROJECT/venv/bin/python" - <<'PY'
from scenario_augmentation.dynamic_single.run_local_parallel import load_workers
from pathlib import Path
workers = load_workers(Path('/home/aiopslab-test/AIOpsLab/.parallel/local_workers.yaml'))
assert len(workers) == 32
for worker in workers:
    print(worker.worker_id, worker.cluster, worker.prometheus_port, worker.jaeger_port)
PY

for index in "${!LETTERS[@]}"; do
  letter="${LETTERS[$index]}"
  if [[ "$index" -eq 0 ]]; then
    cluster=kind
  else
    cluster="aiops-$letter"
  fi
  echo "--- $cluster ---"
  KUBECONFIG="$PARALLEL/$cluster.kubeconfig" kubectl get nodes -o wide
done

systemctl is-active aiopslab-test
curl -fsS http://127.0.0.1:1818/health
