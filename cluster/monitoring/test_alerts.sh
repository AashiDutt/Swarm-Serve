#!/usr/bin/env bash
# Checks the config and the alerts with promtool, from the Prometheus image
# that the dashboards use. Nothing stays running.
set -euo pipefail
cd "$(dirname "$0")"
image="$(sed -n 's/^ *image: \(prom\/prometheus.*\)$/\1/p' docker-compose.yml)"
tool() { docker run --rm --network none -v "$PWD:/etc/prometheus:ro" -w /etc/prometheus --entrypoint promtool "$image" "$@"; }
tool check config prometheus.yml
tool test rules alerts_test.yml
