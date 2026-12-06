#!/usr/bin/env bash
set -euo pipefail

BASE=/home/aiopslab-test
mkdir -p "$BASE/docker" "$BASE/downloads"

dnf install -y python3 python3-pip git rsync curl tar unzip gettext

if ! command -v docker >/dev/null 2>&1; then
  curl -fsSL --retry 3 https://mirrors.aliyun.com/docker-ce/linux/centos/docker-ce.repo \
    -o /etc/yum.repos.d/docker-ce.repo
  sed -i 's|https://download.docker.com|https://mirrors.aliyun.com/docker-ce|g' \
    /etc/yum.repos.d/docker-ce.repo
  dnf install -y docker-ce docker-ce-cli containerd.io docker-buildx-plugin docker-compose-plugin
fi

mkdir -p /etc/docker
cat > /etc/docker/daemon.json <<'EOF'
{
  "data-root": "/home/aiopslab-test/docker",
  "exec-opts": ["native.cgroupdriver=systemd"],
  "registry-mirrors": [
    "https://docker.m.daocloud.io",
    "https://docker.1ms.run"
  ],
  "log-driver": "json-file",
  "log-opts": {
    "max-size": "100m",
    "max-file": "3"
  }
}
EOF
systemctl enable --now docker
systemctl restart docker

if ! command -v kind >/dev/null 2>&1; then
  curl -fSL --retry 3 https://files.m.daocloud.io/github.com/kubernetes-sigs/kind/releases/download/v0.27.0/kind-linux-amd64 \
    -o /usr/local/bin/kind
  chmod 0755 /usr/local/bin/kind
fi

if ! command -v kubectl >/dev/null 2>&1; then
  curl -fSL --retry 3 https://files.m.daocloud.io/dl.k8s.io/release/v1.32.1/bin/linux/amd64/kubectl \
    -o /usr/local/bin/kubectl
  chmod 0755 /usr/local/bin/kubectl
fi

if ! command -v helm >/dev/null 2>&1; then
  curl -fSL --retry 3 https://mirrors.huaweicloud.com/helm/v3.16.4/helm-v3.16.4-linux-amd64.tar.gz \
    -o "$BASE/downloads/helm.tar.gz"
  tar -xzf "$BASE/downloads/helm.tar.gz" -C "$BASE/downloads"
  install -m 0755 "$BASE/downloads/linux-amd64/helm" /usr/local/bin/helm
fi

python3 --version
docker --version
kind --version
kubectl version --client
helm version --short
systemctl is-active docker
df -h "$BASE"
