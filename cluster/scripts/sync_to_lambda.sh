#!/usr/bin/env bash
set -euo pipefail

# The REPOSITORY root, not cluster/. This script was inherited from the
# class 6 lab, where cluster/ was the whole project. Here it is one directory
# of it, and syncing only cluster/ would leave control/, app/, tests/ and
# notebook/ off the box entirely - so `python -m control.gateway.serve` would
# fail there with a ModuleNotFoundError after the meter had already started.
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"

if [[ -f "$ROOT/.env" ]]; then
  set -a
  source "$ROOT/.env"
  set +a
fi

if [[ -z "${LAMBDA:-}" || -z "${LAMBDA_SSH_KEY:-}" || ! -f "$LAMBDA_SSH_KEY" ]]; then
  echo "Set LAMBDA and LAMBDA_SSH_KEY in .env" >&2
  exit 1
fi

# Where the project lives on the box. ~/class6 was the class 6 lab's name
# for it, and this is not that project.
REMOTE_DIR="${REMOTE_DIR:-tinyharness-lab}"

echo "Sync Mac -> $LAMBDA:~/$REMOTE_DIR/  (from $ROOT)"
ssh -i "$LAMBDA_SSH_KEY" -o StrictHostKeyChecking=accept-new "$LAMBDA" "mkdir -p ~/$REMOTE_DIR"
# --update: keep any file that is newer on the box. pins.toml and
# profiles.toml are filled in there, and a second sync must not blank them.
rsync -avz --update -e "ssh -i $LAMBDA_SSH_KEY -o StrictHostKeyChecking=accept-new" \
  --exclude '.venv' \
  --exclude '__pycache__' \
  --exclude '.pytest_cache' \
  --exclude '.env' \
  --exclude '.git' \
  --exclude '.ipynb_checkpoints' \
  --exclude 'results' \
  --exclude 'logs' \
  ./ \
  "$LAMBDA:~/$REMOTE_DIR/"
echo "Synced."
