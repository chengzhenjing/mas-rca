#!/usr/bin/env bash
set -euo pipefail

BASE=/home/aiopslab-test
PROJECT="$BASE/AIOpsLab"
export KUBECONFIG="$BASE/kubeconfig"
export XDG_CACHE_HOME="$BASE/.cache"
mkdir -p "$XDG_CACHE_HOME" "$PROJECT/logs"
cd "$PROJECT"

export PIP_INDEX_URL=https://mirrors.aliyun.com/pypi/simple/
python3 -m venv "$PROJECT/venv"
"$PROJECT/venv/bin/python" -m pip install --upgrade pip setuptools wheel
"$PROJECT/venv/bin/python" -m pip install -e . uvicorn groq pytest pytest-asyncio

if [[ -f "$PROJECT/.env" ]]; then
  chmod 600 "$PROJECT/.env"
fi

cat > "$BASE/env.sh" <<'EOF'
export AIOPSLAB_TEST_HOME=/home/aiopslab-test
export KUBECONFIG=/home/aiopslab-test/kubeconfig
export XDG_CACHE_HOME=/home/aiopslab-test/.cache
export PATH=/home/aiopslab-test/AIOpsLab/venv/bin:/usr/local/bin:$PATH
EOF
chmod 644 "$BASE/env.sh"

cp "$PROJECT/scripts/kind-config-remote.yaml" "$BASE/kind-config-x86.yaml"
if ! kind get clusters 2>/dev/null | grep -qx 'kind'; then
  kind create cluster --config "$BASE/kind-config-x86.yaml" --wait 180s
fi
chmod 600 "$KUBECONFIG"
mkdir -p /root/.kube
ln -sfn "$KUBECONFIG" /root/.kube/config
kubectl config use-context kind-kind
kubectl wait --for=condition=Ready nodes --all --timeout=180s

cat > /etc/systemd/system/aiopslab-test.service <<'EOF'
[Unit]
Description=AIOpsLab isolated test environment
After=network-online.target docker.service
Wants=network-online.target docker.service

[Service]
Type=simple
User=root
WorkingDirectory=/home/aiopslab-test/AIOpsLab
Environment=PYTHONUNBUFFERED=1
Environment=KUBECONFIG=/home/aiopslab-test/kubeconfig
Environment=XDG_CACHE_HOME=/home/aiopslab-test/.cache
Environment=SERVICE_HOST=0.0.0.0
Environment=SERVICE_PORT=1818
Environment=SERVICE_WORKERS=1
ExecStart=/home/aiopslab-test/AIOpsLab/venv/bin/python /home/aiopslab-test/AIOpsLab/service.py
Restart=on-failure
RestartSec=5
TimeoutStartSec=120

[Install]
WantedBy=multi-user.target
EOF
systemctl daemon-reload
systemctl enable --now aiopslab-test
systemctl restart aiopslab-test

for attempt in {1..30}; do
  if curl -fsS http://127.0.0.1:1818/health; then
    break
  fi
  if [[ "$attempt" == 30 ]]; then
    systemctl status aiopslab-test --no-pager
    journalctl -u aiopslab-test -n 80 --no-pager
    exit 1
  fi
  sleep 2
done

printf '\n--- cluster ---\n'
kubectl get nodes -o wide
printf '\n--- service ---\n'
systemctl is-enabled aiopslab-test
systemctl is-active aiopslab-test
ss -ltnp | grep ':1818'
printf '\n--- storage ---\n'
df -h / /home
docker info --format 'DockerRootDir={{.DockerRootDir}}'
