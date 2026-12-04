#!/usr/bin/env bash
set -euo pipefail
# UNUSED on this topology, and the paths below were broken by the move from
# class 6: there is no cluster/setup/ any more. Left pointing at the right
# place so it fails honestly rather than with "no such file", but it installs
# k3s and HAMi, which this project does not use. See cluster/README.md.
ROOT="$(cd "$(dirname "$0")" && pwd)"
echo "unused: this installs k3s and HAMi. The topology is one replica per" >&2
echo "physical GPU with no HAMi. Use cluster/scripts/launch_engine.py." >&2
exit 2
source "$ROOT/_lambda_only.sh"
bash "$ROOT/lambda_k3s_hami.sh"
bash "$ROOT/lambda_apply_slices.sh"
