#!/usr/bin/env bash
set -euo pipefail

# The REPOSITORY root, not cluster/. requirements.txt lives at the root, and
# with ROOT set to cluster/ this failed on the box with "Could not open
# requirements file" - after the meter had started. Inherited from the class 6
# lab, where cluster/ was the whole project. sync_to_lambda.sh and ssh.sh had
# the same bug.
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"

echo "== GPU =="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

# vLLM 0.36 and this project (tomllib, datetime.UTC) both need Python 3.11+.
# Lambda Stack 22.04 has 3.10; Lambda Stack 24.04 has 3.12.
python3 -c 'import sys; sys.exit(sys.version_info < (3, 11))' || {
  echo "Python 3.11+ is required. Launch with Lambda Stack 24.04." >&2; exit 1; }

echo "== venv =="
sudo apt-get update -qq && sudo apt-get install -y -qq python3-venv tmux
python3 -m venv .venv
source .venv/bin/activate
pip install -U pip wheel
pip install -r requirements.txt
pip install "vllm==${VLLM_VERSION:-0.36.0}"

echo "== verify =="
python -c "
import torch, vllm
assert torch.cuda.is_available(), 'torch cannot see the GPU: driver and CUDA build do not match'
print('torch', torch.__version__)
print('cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')
print('vllm', vllm.__version__)
"
echo "Setup done. Next: bash cluster/scripts/box.sh pin"
