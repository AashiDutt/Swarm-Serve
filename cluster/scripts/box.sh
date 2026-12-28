#!/usr/bin/env bash
# Everything that runs on the GPU box, after lambda_setup.sh.
#
#   box.sh pin                 measure the KV pool, fill pins.toml and profiles.toml
#   box.sh engines PROFILE     (re)start both vLLM workers: normal|constrained|severe
#   box.sh trial PROFILE       one 1-minute run, to check the load before paying for it
#   box.sh run PROFILE         the 12 runs of one profile, about 70 minutes
#   box.sh stop                stop both workers
#
# Load settings, from the environment: RATE (turns/s per agent), TURNS, SWARMS
# (swarms in the overload arms), REPEATS.
set -euo pipefail
cd "$(dirname "$0")/../.."
[[ -d .venv ]] && export PATH="$PWD/.venv/bin:$PATH"
export PYTHONPATH="$PWD"
MODEL="${MODEL:-Qwen/Qwen3-4B-Instruct-2507}"
export LOCAL_MODEL="$MODEL"
MAX_LEN=8192
E0="${E0:-http://127.0.0.1:8000}" E1="${E1:-http://127.0.0.1:8001}"
GW=http://127.0.0.1:8080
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

check_blocks() {  # both workers must hold exactly this profile's pool
  python - "$1" "$E0" "$E1" <<'PY'
import sys
from app.harness.pins import require_profile
sys.path.insert(0, "cluster/scripts")
from calibrate_pins import pool_of
want = require_profile(sys.argv[1]).kv_blocks
for url in sys.argv[2:]:
    tokens, size = pool_of(url)
    if tokens // size != want:
        sys.exit(f"{url} has {tokens // size} KV blocks, profile {sys.argv[1]} needs {want}."
                 f" Run: bash cluster/scripts/box.sh engines {sys.argv[1]}")
    print(f"{url}: {want} KV blocks, as the profile says")
PY
}

one_run() {  # name, swarms, controls, turns
  local name="$1" swarms="$2" controls="$3" turns="$4" gw s0 s1
  echo; echo "== $name: $((swarms * 5)) agents, controls $controls =="
  curl -fs -o /dev/null "$GW/metrics" 2>/dev/null && die "port 8080 is already in use"
  # A fresh gateway per run: the token buckets and the counters start clean.
  rm -f "results/join-$name.jsonl"
  local tok rev
  tok="$(python -c 'from app.harness.pins import read; print(read()["tokenizer"]["repo"])')"
  rev="$(python -c 'from app.harness.pins import read; print(read()["tokenizer"]["revision"])')"
  # The tenant budget is far above the load on purpose. Otherwise the run
  # measures the token bucket and not the GPU.
  PREFILL_URLS="$E0,$E1" DECODE_URLS="$E0,$E1" LAB_TOPOLOGY=aggregated \
  ORCH_TOKENIZER="$tok" ORCH_TOKENIZER_REVISION="$rev" \
  ORCH_SEATS=32 ORCH_MAX_MODEL_LEN=$MAX_LEN ORCH_TENANT_TOKENS_PER_MIN=5000000 \
  ORCH_CONTROLS="$controls" ORCH_JOIN_LOG="results/join-$name.jsonl" \
  SERVE_HOST=127.0.0.1 SERVE_PORT=8080 \
    python -m control.gateway.serve >"logs/gateway-$name.log" 2>&1 &
  gw=$!
  PIDS="$gw"
  wait_for "$GW/metrics" 60 "$gw" "logs/gateway-$name.log"
  python cluster/scripts/scrape_loop.py --engine "$E0" --gateway "$GW" \
    --interval 5 --label "$name-w0" >/dev/null & s0=$!
  python cluster/scripts/scrape_loop.py --engine "$E1" \
    --interval 5 --label "$name-w1" >/dev/null & s1=$!
  PIDS="$gw $s0 $s1"
  python -m app.loadrunner --url "$GW" --swarms "$swarms" --turns "$turns" \
    --mode open --rate-per-agent "$RATE" --mix agent --out "results/load-$name.jsonl"
  curl -fs "$GW/metrics" >"results/metrics-$name.txt"
  cleanup
  python -m control.observability.analyse "results/load-$name.jsonl"
}

PIDS=""
cleanup() { [[ -z "$PIDS" ]] || { kill $PIDS 2>/dev/null || true; wait $PIDS 2>/dev/null || true; }; PIDS=""; }
trap cleanup EXIT

RATE="${RATE:-0.1}" TURNS="${TURNS:-30}" SWARMS="${SWARMS:-5}" REPEATS="${REPEATS:-3}"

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
    echo "Done. Next: bash cluster/scripts/box.sh engines constrained" ;;
  engines)
    [[ -n "${2:-}" ]] || die "which profile? normal, constrained or severe"
    stop_engines
    for i in 0 1; do
      start "engine-$i" "800$i" python cluster/scripts/launch_engine.py \
        --engine "cluster/engines/vllm-gpu$i.yaml" --profile "$2"
    done
    check_blocks "$2" ;;
  trial)
    check_blocks "${2:?which profile?}"
    one_run "trial-$2-5agents" 1 off 6
    one_run "trial-$2-$((SWARMS * 5))agents" "$SWARMS" off 6 ;;
  run)
    check_blocks "${2:?which profile?}"
    [[ -f "results/load-$2-5agents-off-r1.jsonl" && -z "${OVERWRITE:-}" ]] \
      && die "results for $2 exist. Set OVERWRITE=1 to replace them."
    # What this run was configured with, kept beside its results.
    mkdir -p "results/config-$2"
    cp cluster/pins.toml cluster/profiles.toml "results/config-$2/"
    echo "rate=$RATE turns=$TURNS swarms=$SWARMS repeats=$REPEATS" >"results/config-$2/load.txt"
    # The arms take turns inside each repeat, so slow drift hits all of them.
    for r in $(seq 1 "$REPEATS"); do
      one_run "$2-5agents-off-r$r" 1 off "$TURNS"
      for c in off admit on; do
        one_run "$2-$((SWARMS * 5))agents-$c-r$r" "$SWARMS" "$c" "$TURNS"
      done
    done
    echo; echo "Profile $2 is complete." ;;
  stop) stop_engines ;;
  *) sed -n '2,12p' "$0"; exit 2 ;;
esac
