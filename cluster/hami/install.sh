#!/usr/bin/env bash
# k3s and HAMi on the GPU box, for session B. About 20 minutes, most of it the
# vLLM image (10 GB). Give the same command again after a stop.
#
#   bash cluster/hami/install.sh
#   bash cluster/hami/install.sh remove     # k3s and all it runs
#
# The same HAMi version and settings as in the course. No KEDA and no gateway
# here: the gateway stays outside, and HAMi is not in the request path.
set -euo pipefail
cd "$(dirname "$0")/../.."
source cluster/scripts/_lambda_only.sh
IMAGE="docker.io/vllm/vllm-openai:v${VLLM_VERSION:-0.36.0}"
HAMI_VERSION=2.9.0

if [[ "${1:-}" == remove ]]; then exec /usr/local/bin/k3s-uninstall.sh; fi

command -v nvidia-container-runtime >/dev/null || {
  echo "nvidia-container-runtime is missing. k3s cannot give a pod the GPU." >&2; exit 1; }

if ! command -v k3s >/dev/null; then
  echo "== k3s =="
  curl -sfL https://get.k3s.io | INSTALL_K3S_EXEC="--write-kubeconfig-mode 644 --default-runtime nvidia --disable traefik,servicelb,metrics-server" sh -
fi
export KUBECONFIG=/etc/rancher/k3s/k3s.yaml
until kubectl get nodes 2>/dev/null | grep -q ' Ready'; do sleep 2; done
NODE="$(kubectl get nodes -o jsonpath='{.items[0].metadata.name}')"
kubectl label node "$NODE" gpu=on --overwrite

command -v helm >/dev/null || curl -sfL https://raw.githubusercontent.com/helm/helm/main/scripts/get-helm-3 | bash

echo "== HAMi $HAMI_VERSION =="
K8S="$(kubectl version -o json | python3 -c 'import json,sys; print(json.load(sys.stdin)["serverVersion"]["gitVersion"].split("+")[0])')"
helm repo add hami-charts https://project-hami.github.io/HAMi/ >/dev/null
helm repo update hami-charts >/dev/null
helm upgrade --install hami hami-charts/hami --version "$HAMI_VERSION" --namespace kube-system \
  --set scheduler.kubeScheduler.image.registry=registry.k8s.io \
  --set scheduler.kubeScheduler.image.repository=kube-scheduler \
  --set "scheduler.kubeScheduler.image.tag=$K8S" \
  --set "scheduler.kubeScheduler.imageTag=$K8S" \
  --set devicePlugin.deviceSplitCount=4 \
  --wait --timeout 10m

echo "== vLLM image =="
sudo k3s crictl pull "$IMAGE"

mkdir -p results/hami
{ k3s --version; helm -n kube-system list; sudo k3s crictl images --digests | grep vllm; } | tee results/hami/versions.txt
kubectl get node "$NODE" -o jsonpath='{.status.allocatable}' | tee -a results/hami/versions.txt
echo; echo "Done. Next: python -m benchmarks.hami"
