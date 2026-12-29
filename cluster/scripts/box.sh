#!/usr/bin/env bash
# Everything that runs on the GPU box, after lambda_setup.sh.
#
#   box.sh pin             measure the KV pool, fill pins.toml and profiles.toml
#   box.sh run [OPTIONS]   the 15 runs. Run it again to go on after a stop
#   box.sh a               session A: smoke, rules, follow-up runs, V2. Goes on after a stop
#   box.sh b               session B: HAMi, after cluster/hami/install.sh
#   box.sh pack            the alerts that fired, and one archive of the new results
#   box.sh serve [PROFILE] engines and gateway for the UI, until Ctrl-C
#   box.sh stop            stop the workers that `pin` left, if it was interrupted
set -euo pipefail
cd "$(dirname "$0")/../.."
[[ -d .venv ]] && export PATH="$PWD/.venv/bin:$PATH"
export PYTHONPATH="$PWD"
MODEL="${MODEL:-Qwen/Qwen3-4B-Instruct-2507}"
export LOCAL_MODEL="$MODEL"
MAX_LEN=8192
E0="${E0:-http://127.0.0.1:8000}" E1="${E1:-http://127.0.0.1:8001}"
mkdir -p logs results

die() { echo "ERROR: $*" >&2; exit 1; }

wait_for() {  # url, seconds, pid, log
  local i
  for ((i = 0; i < $2; i++)); do
    curl -fs -o /dev/null --max-time 2 "$1" && return 0
    kill -0 "$3" 2>/dev/null || { tail -30 "$4" >&2; die "process died, see $4"; }
    sleep 1
  done
  tail -30 "$4" >&2; die "$1 did not answer in $2 s, see $4"
}

stop_engines() {  # only the workers this script started
  local f pid i
  for f in logs/engine-*.pid; do
    [[ -f "$f" ]] || continue
    pid="$(cat "$f")"
    kill "$pid" 2>/dev/null || true
    for ((i = 0; i < 60; i++)); do kill -0 "$pid" 2>/dev/null || break; sleep 1; done
    kill -0 "$pid" 2>/dev/null && die "worker $pid did not stop"
    rm -f "$f"
  done
  sleep 3   # let the driver release the memory
}

start() {  # name, port, command...
  local name="$1" port="$2"; shift 2
  echo "starting $name on :$port (log: logs/$name.log)"
  nohup "$@" >"logs/$name.log" 2>&1 &
  echo $! >"logs/$name.pid"
  wait_for "http://127.0.0.1:$port/health" 1200 "$!" "logs/$name.log"
}

case "${1:-}" in
  pin)
    stop_engines
    # One after the other. Two workers that profile memory together can each
    # count the other's.
    for i in 0 1; do
      start "engine-$i" "800$i" vllm serve "$MODEL" --host 127.0.0.1 --port "800$i" \
        --max-model-len $MAX_LEN --dtype bfloat16 --max-num-seqs 32 \
        --enable-prefix-caching --scheduling-policy priority --gpu-memory-utilization 0.425
    done
    python cluster/scripts/calibrate_pins.py --engine "$E0" --engine "$E1" --seats 32 --write
    python cluster/scripts/fill_pins.py --model "$MODEL" --max-model-len $MAX_LEN
    stop_engines
    python cluster/scripts/same_pool.py
    echo "Done. Next: bash cluster/scripts/box.sh a" ;;
  run)
    shift
    exec python benchmarks/run_all.py --output results/capstone "$@" ;;
  a)
    python -m benchmarks.smoke || die "the smoke test failed. Read results/smoke/ before you pay for more"
    # A part that fails must not cost the others. Its message stays on the screen.
    [[ -f results/rules/rules.json ]] || python -m benchmarks.rules --output results/rules || echo "!! rules: see above"
    python benchmarks/run_all.py --config experiments/followup.yaml --output results/followup-runs || echo "!! follow-up runs: see above"
    python -m benchmarks.followup --output results/followup || echo "!! follow-up: see above"
    python benchmarks/run_all.py --config experiments/v2.yaml --output results/v2 || echo "!! V2: see above"
    bash "$0" pack ;;
  b)
    python -m benchmarks.hami --output results/hami || echo "!! HAMi: see above"
    bash "$0" pack ;;
  pack)
    python -m benchmarks.alerts_seen --output results/alerts.json || true
    cp cluster/pins.toml cluster/profiles.toml results/
    cd results
    tar -czf session2.tar.gz $(ls -d smoke rules followup-runs followup v2 hami locust alerts.json pins.toml profiles.toml 2>/dev/null)
    echo "Copy this file to the laptop: results/session2.tar.gz ($(du -h session2.tar.gz | cut -f1))" ;;
  serve)
    exec python -m benchmarks.serve --profile "${2:-normal}" ;;
  stop) stop_engines ;;
  *) sed -n '2,11p' "$0"; exit 2 ;;
esac
