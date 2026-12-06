#!/usr/bin/env bash
set -euo pipefail

BASE=/home/aiopslab-test
PROJECT="$BASE/AIOpsLab"
PARALLEL="$PROJECT/.parallel"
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
cp "$PROJECT/scripts/kind-config-remote.yaml" "$BASE/kind-four-worker.yaml"

for cluster in aiops-b aiops-c aiops-d; do
  kubeconfig="$PARALLEL/${cluster}.kubeconfig"
  if ! kind get clusters 2>/dev/null | grep -qx "$cluster"; then
    kind create cluster \
      --name "$cluster" \
      --config "$BASE/kind-four-worker.yaml" \
      --kubeconfig "$kubeconfig" \
      --wait 180s
  fi
  chmod 600 "$kubeconfig"
done

cat > "$PARALLEL/local_workers.yaml" <<'EOF'
workers:
  - id: worker-a
    cluster: kind
    kubeconfig: /home/aiopslab-test/AIOpsLab/.parallel/kind.kubeconfig
    prometheus_port: 32000
    jaeger_port: 16686
  - id: worker-b
    cluster: aiops-b
    kubeconfig: /home/aiopslab-test/AIOpsLab/.parallel/aiops-b.kubeconfig
    prometheus_port: 32001
    jaeger_port: 16687
  - id: worker-c
    cluster: aiops-c
    kubeconfig: /home/aiopslab-test/AIOpsLab/.parallel/aiops-c.kubeconfig
    prometheus_port: 32002
    jaeger_port: 16688
  - id: worker-d
    cluster: aiops-d
    kubeconfig: /home/aiopslab-test/AIOpsLab/.parallel/aiops-d.kubeconfig
    prometheus_port: 32003
    jaeger_port: 16689
EOF
chmod 600 "$PARALLEL/local_workers.yaml"

"$PROJECT/venv/bin/python" - <<'PY'
from scenario_augmentation.dynamic_single.run_local_parallel import load_workers
from pathlib import Path
workers = load_workers(Path('/home/aiopslab-test/AIOpsLab/.parallel/local_workers.yaml'))
assert len(workers) == 4
for worker in workers:
    print(worker.worker_id, worker.cluster, worker.prometheus_port, worker.jaeger_port)
PY

for cluster in kind aiops-b aiops-c aiops-d; do
  echo "--- $cluster ---"
  KUBECONFIG="$PARALLEL/${cluster}.kubeconfig" kubectl get nodes -o wide
done

systemctl is-active aiopslab-test
curl -fsS http://127.0.0.1:1818/health
