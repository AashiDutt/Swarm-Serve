#!/usr/bin/env bash
# Keep the dashboards after the GPU box is gone.
#
#   box:     sudo bash cluster/monitoring/charts.sh save   -> results/charts.tar.gz
#   laptop:  bash cluster/monitoring/charts.sh open        -> http://127.0.0.1:3000
#   laptop:  bash cluster/monitoring/charts.sh close       (the saved file stays)
#
# Another file: CHARTS=charts-session2.tar.gz bash cluster/monitoring/charts.sh open
# If the SSH tunnel to the box still uses port 3000: GRAFANA_PORT=3001 bash ... open
# `save` stops Prometheus for a moment, so the copy is complete. Run it after
# the experiment and not during it.
set -euo pipefail
cd "$(dirname "$0")/../.."
FILE="results/${CHARTS:-charts.tar.gz}" VOLUME=capstone-monitoring_prometheus
IMAGE="$(sed -n 's/.*image: \(prom\/.*\)/\1/p' cluster/monitoring/docker-compose.yml)"
BOX=(docker compose -f cluster/monitoring/docker-compose.yml)
MAC=("${BOX[@]}" -f cluster/monitoring/mac.yml)
[[ "$(uname)" == Darwin ]] && HERE=("${MAC[@]}") || HERE=("${BOX[@]}")

in_volume() { docker run --rm --user 0 --entrypoint sh -v "$VOLUME:/data" -v "$PWD/results:/out" "$IMAGE" -c "$1"; }

if [[ "${1:-}" =~ ^(open|close)$ && "$(uname)" != Darwin ]]; then
  echo "Run '$1' on the laptop. On the box, 'close' would delete the only copy." >&2; exit 1
fi

case "${1:-}" in
  save)
    mkdir -p results
    docker volume inspect "$VOLUME" >/dev/null
    "${HERE[@]}" stop prometheus
    trap '"${HERE[@]}" start prometheus' EXIT
    in_volume "rm -f /data/lock && tar -czf /out/$(basename "$FILE") -C /data . && chmod 644 /out/$(basename "$FILE")"
    ls -lh "$FILE" ;;
  open)
    [[ -f "$FILE" ]] || { echo "no $FILE" >&2; exit 1; }
    if docker volume inspect "$VOLUME" >/dev/null 2>&1; then
      echo "Chart data is already loaded. Use 'close' first to load the file again." >&2
    else
      "${MAC[@]}" create prometheus
      in_volume "tar -xzf /out/$(basename "$FILE") -C /data && chown -R 65534:65534 /data"
    fi
    "${MAC[@]}" up -d
    echo "Open http://127.0.0.1:${GRAFANA_PORT:-3000}/dashboards and set the time range to the day of the run." ;;
  close) "${MAC[@]}" down -v ;;
  *) sed -n '2,11p' "$0"; exit 2 ;;
esac
