#!/usr/bin/env python3
"""Three numbers about warmth, kept apart.

Acceptance criterion 4: startup duration, cold TTFT and warm TTFT are
reported as **three separate numbers**. Rolled into one "time to first
token" they are useless, because they answer different questions:

* `startup_s` -- how long the engine took to become ready. Paid once per
  deployment, and only knowable by whoever started the process, so it must
  be passed in with `--started-at`. Reported as null otherwise rather than
  guessed.
* `cold_ttft_s` -- the first request against an empty prefix cache.
* `warm_ttft_s` -- the same prompt again, with the prefix cached.

`warm_ttft_s` is a prefix-cache hit, which is recompute avoided. It is not
a KV transfer, and nothing here may be reported as one.

    python cluster/scripts/declare_warm.py --engine fake
    python cluster/scripts/declare_warm.py --engine http://127.0.0.1:8000 --started-at 1733...
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parents[2]), str(Path(__file__).resolve().parent)]

import _artefact
from _engine import engine_from_arg

PROMPT_TOKENS = 2_048
OUTPUT_TOKENS = 16
READY_TIMEOUT_S = 600.0
POLL_S = 2.0


def wait_until_ready(engine, timeout_s: float = READY_TIMEOUT_S) -> tuple[bool, float]:
    """Poll until the engine answers. Returns (ready, seconds waited)."""
    started = time.monotonic()
    while time.monotonic() - started < timeout_s:
        caps = engine.capabilities()
        if caps.get("metrics_reachable") or caps.get("models"):
            return True, time.monotonic() - started
        time.sleep(POLL_S)
    return False, time.monotonic() - started


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", default="fake")
    parser.add_argument("--started-at", type=float, default=None,
                        help="unix time the engine process was started, for startup_s")
    parser.add_argument("--prompt-tokens", type=int, default=PROMPT_TOKENS)
    parser.add_argument("--out", default="warmth.json")
    args = parser.parse_args(argv)

    engine = engine_from_arg(args.engine)
    ready, waited_s = wait_until_ready(engine)
    if not ready:
        print(f"the engine never became ready after {waited_s:.0f}s")
        return 1

    startup_s = None if args.started_at is None else round(time.time() - args.started_at, 3)

    # The same prompt twice: the second should hit the prefix cache.
    cold = engine.complete(args.prompt_tokens, OUTPUT_TOKENS, seed=0, prefix_hash="warmth")
    warm = engine.complete(args.prompt_tokens, OUTPUT_TOKENS, seed=0, prefix_hash="warmth")
    if not (cold.ok and warm.ok):
        print(f"a probe failed: cold={cold.error} warm={warm.error}")
        return 1

    speedup = cold.ttft_s / warm.ttft_s if warm.ttft_s > 0 else None
    # A warm probe that is no faster means the prefix cache did not hit. That
    # is a result worth reporting, not a number to quietly publish as "warm".
    hit = speedup is not None and speedup > 1.05
    body = {
        "startup_s": startup_s,
        "startup_known": startup_s is not None,
        "ready_wait_s": round(waited_s, 3),
        "cold_ttft_s": round(cold.ttft_s, 6),
        "warm_ttft_s": round(warm.ttft_s, 6),
        "warm_speedup": None if speedup is None else round(speedup, 3),
        "prompt_tokens": args.prompt_tokens,
        "prefix_cache_hit": hit,
        "mechanism": "prefix cache hit: recompute avoided",
        "not_a_kv_transfer": (
            "A warm TTFT is the engine's prefix cache serving blocks it already "
            "holds. No KV moved between replicas. Only a real disaggregated "
            "configuration may emit orch_kv_transfer_total."
        ),
    }
    if startup_s is None:
        body["startup_note"] = (
            "Not measured: --started-at was not given, and a script that did not "
            "start the process cannot know when it started. Reported as null "
            "rather than as the time spent waiting, which is a different number."
        )

    path = _artefact.write(args.out, body, engine)
    print(f"wrote {path}")
    print(f"  startup     {startup_s if startup_s is not None else 'not measured'}")
    print(f"  cold TTFT   {body['cold_ttft_s']}s")
    print(f"  warm TTFT   {body['warm_ttft_s']}s  ({body['warm_speedup']}x)")
    if not hit:
        print("  WARNING: the warm probe was no faster, so the prefix cache did "
              "not hit. The two numbers describe the same thing.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
