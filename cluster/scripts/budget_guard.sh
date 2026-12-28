#!/usr/bin/env bash
# Terminate the instance at its spend cap.
#
# The ceiling is enforced on elapsed instance time, not on tokens: a
# self-hosted engine reports no price, so a dollar cap in the harness would
# silently never fire. Rate and cap come in as arguments so the arithmetic is
# visible in the command that ran.
#
#   bash cluster/scripts/budget_guard.sh --started-at 1733000000 --rate 1.09 --cap 30 --dry-run
#
# The rate is ONE RTX A6000. Read it off the provider's console each run: a
# guard that computes spend from a stale price fires late and says nothing.
#
# Terminating is refused anywhere that is not the GPU box, so a dry run on a
# laptop can never shut anything down.
set -euo pipefail

STARTED_AT=""
# ONE RTX A6000. The old default of 2.18 was a 2-GPU instance and would
# have under-counted this run by half, which is the wrong direction for a
# guard to be wrong in.
#
# CHECK THIS AGAINST THE PROVIDER'S CONSOLE BEFORE EACH RUN. The guard
# computes spend from elapsed time times this number: a stale price makes the
# cap fire late and silently. It is passed as an argument for that reason.
RATE_PER_HOUR="1.09"
CAP_DOLLARS="30"          # the hard stop; the plan's budget is ~14
WARN_FRACTION="0.8"
POLL_S="300"
DRY_RUN="0"
ONCE="0"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --started-at) STARTED_AT="$2"; shift 2 ;;
    --rate) RATE_PER_HOUR="$2"; shift 2 ;;
    --cap) CAP_DOLLARS="$2"; shift 2 ;;
    --warn-fraction) WARN_FRACTION="$2"; shift 2 ;;
    --poll) POLL_S="$2"; shift 2 ;;
    --dry-run) DRY_RUN="1"; shift ;;
    --once) ONCE="1"; shift ;;
    -h|--help) sed -n '2,14p' "$0"; exit 0 ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done

if [[ -z "$STARTED_AT" ]]; then
  echo "--started-at is required: the unix time the instance was launched." >&2
  echo "Without it the guard cannot know what has been spent, and a guard" >&2
  echo "that guesses is worse than none." >&2
  exit 2
fi

API="https://cloud.lambda.ai/api/v1"

# The key goes in on stdin, so it never shows in the process list.
api() {
  printf 'user = "%s:"\n' "$LAMBDA_CLOUD_API_KEY" | curl -fsS --max-time 30 -K - "$@"
}

spent_now() {
  local now elapsed_h
  now="$(date +%s)"
  elapsed_h="$(awk -v a="$now" -v b="$STARTED_AT" 'BEGIN{printf "%.6f", (a-b)/3600}')"
  awk -v h="$elapsed_h" -v r="$RATE_PER_HOUR" 'BEGIN{printf "%.4f", h*r}'
}

terminate() {
  echo "CAP REACHED. Terminating."
  if [[ "$DRY_RUN" == "1" ]]; then
    echo "  --dry-run: would terminate the instance here and stop."
    return 0
  fi
  if [[ "$(uname -s)" == "Darwin" ]] || ! command -v nvidia-smi >/dev/null 2>&1; then
    echo "  REFUSED: this is not the GPU box (no nvidia-smi, or Darwin)." >&2
    echo "  A guard must never terminate something it cannot identify." >&2
    return 1
  fi
  if [[ -n "${LAMBDA_CLOUD_API_KEY:-}" && -n "${LAMBDA_INSTANCE_ID:-}" ]]; then
    # The API takes JSON with an ARRAY of ids. This used to send form data and
    # discard the error, so the cap would have fired and stopped nothing.
    if api -X POST "$API/instance-operations/terminate" \
         -H 'Content-Type: application/json' \
         --data "{\"instance_ids\": [\"${LAMBDA_INSTANCE_ID}\"]}"; then
      echo; echo "  terminate accepted for ${LAMBDA_INSTANCE_ID}"
      return 0
    fi
    echo "  TERMINATE FAILED. THE SPEND IS NOT STOPPED." >&2
    echo "  Terminate it in the dashboard NOW: https://cloud.lambda.ai/instances" >&2
    return 1
  else
    # It used to run `sudo shutdown -h now` here, on the belief that halting
    # the OS stopped the spend. It does not. Lambda's own documentation warns
    # against that command by name: the instance goes into Alert status and
    # BILLING CONTINUES. So the fallback achieved the worst of both - the box
    # unreachable, so nobody could fix it, and the meter still running.
    #
    # There is no local action that stops the spend. Only a terminate call to
    # the provider does, so without the credentials for it this guard can
    # warn and nothing more. It says so loudly rather than pretending.
    echo "  LAMBDA_CLOUD_API_KEY or LAMBDA_INSTANCE_ID unset." >&2
    echo "  THE SPEND IS NOT STOPPED, AND THIS GUARD CANNOT STOP IT." >&2
    echo "  Nothing on the box can: halting the OS leaves the instance" >&2
    echo "  billable and unreachable. Terminate it in the dashboard NOW." >&2
    echo "  https://cloud.lambda.ai/instances" >&2
    return 1
  fi
}

# Prove at the START that the key and the id work. Finding out at the cap is
# too late. With no id given, use the account's instance if there is only one.
if [[ "$DRY_RUN" == "0" && "$(uname -s)" != "Darwin" && -n "${LAMBDA_CLOUD_API_KEY:-}" ]]; then
  ids="$(api "$API/instances" | python3 -c 'import json,sys; print(" ".join(i["id"] for i in json.load(sys.stdin)["data"]))')" \
    || { echo "The Lambda API refused this key. The guard cannot protect you." >&2; exit 2; }
  if [[ -z "${LAMBDA_INSTANCE_ID:-}" ]]; then
    [[ -n "$ids" && "$ids" != *" "* ]] \
      || { echo "Set LAMBDA_INSTANCE_ID to one of: ${ids:-none}" >&2; exit 2; }
    LAMBDA_INSTANCE_ID="$ids"
  elif [[ " $ids " != *" $LAMBDA_INSTANCE_ID "* ]]; then
    echo "LAMBDA_INSTANCE_ID is not in this account: $ids" >&2; exit 2
  fi
  echo "key accepted; guarding instance $LAMBDA_INSTANCE_ID"
fi

warned="0"
while true; do
  spent="$(spent_now)"
  warn_at="$(awk -v c="$CAP_DOLLARS" -v f="$WARN_FRACTION" 'BEGIN{printf "%.4f", c*f}')"
  over="$(awk -v s="$spent" -v c="$CAP_DOLLARS" 'BEGIN{print (s>=c)?1:0}')"
  near="$(awk -v s="$spent" -v w="$warn_at" 'BEGIN{print (s>=w)?1:0}')"

  printf '%s spent $%s of $%s at $%s/hr\n' \
    "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$spent" "$CAP_DOLLARS" "$RATE_PER_HOUR"

  if [[ "$over" == "1" ]]; then
    if terminate; then exit 0; fi
    # A failed terminate leaves the meter running, so keep trying.
    if [[ "$ONCE" == "1" || "$(uname -s)" == "Darwin" ]]; then exit 1; fi
    sleep 60
    continue
  fi
  if [[ "$near" == "1" && "$warned" == "0" ]]; then
    echo "  WARNING: past ${WARN_FRACTION} of the cap. Checkpoint now."
    warned="1"
  fi
  [[ "$ONCE" == "1" ]] && exit 0
  sleep "$POLL_S"
done
