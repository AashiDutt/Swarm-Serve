#!/usr/bin/env python3
"""Scrape the engine and the gateway on an interval, append-only.

Infrastructure numbers live in Prometheus. This writes the same scrapes to
`metrics/scrapes/` as JSONL so an experiment's record is self-contained and
survives the cluster being torn down -- which is how the class-5 Prometheus
volume was nearly lost.

One line per scrape, flushed as it is written, so a run killed by the budget
guard keeps everything up to its last tick.

**Per-request GPU attribution is never claimed.** A scrape is a fleet-level
sample at a moment. Joining it to one request would be an invention, and the
file says so.

    python cluster/scripts/scrape_loop.py --engine fake --duration 2 --interval 0.5
"""

from __future__ import annotations

import argparse
import json
import signal
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parents[2]), str(Path(__file__).resolve().parent)]

import _artefact
from _engine import engine_from_arg

SCRAPES = _artefact.METRICS / "scrapes"
_stop = False


def _ask_to_stop(_signum, _frame) -> None:
    global _stop
    _stop = True


def scrape_once(engine, gateway_url: str | None) -> dict:
    row = {
        "at": datetime.now(UTC).isoformat(timespec="milliseconds"),
        "monotonic": round(time.monotonic(), 3),
        "engine": engine.name,
        "engine_metrics": engine.metrics(),
    }
    if gateway_url:
        import urllib.error
        import urllib.request

        try:
            with urllib.request.urlopen(f"{gateway_url.rstrip('/')}/metrics", timeout=5) as r:
                text = r.read().decode("utf-8", "replace")
            row["gateway_lines"] = sum(
                1 for line in text.splitlines()
                if line.startswith("orch_") and not line.startswith("#")
            )
            row["gateway_metrics"] = {
                parts[0]: float(parts[1])
                for line in text.splitlines()
                if line.startswith("orch_") and len(parts := line.split()) == 2
            }
        except (OSError, urllib.error.URLError, ValueError) as exc:
            row["gateway_error"] = f"{type(exc).__name__}: {exc}"
    return row


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", default="fake")
    parser.add_argument("--gateway", default=None, help="gateway base URL, for orch_* metrics")
    parser.add_argument("--interval", type=float, default=5.0)
    parser.add_argument("--duration", type=float, default=0.0, help="0 means until stopped")
    parser.add_argument("--label", default="run", help="goes in the file name")
    args = parser.parse_args(argv)

    if args.interval <= 0:
        print("--interval must be positive")
        return 2

    engine = engine_from_arg(args.engine)
    SCRAPES.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    path = SCRAPES / f"{args.label}-{stamp}.jsonl"

    signal.signal(signal.SIGINT, _ask_to_stop)
    signal.signal(signal.SIGTERM, _ask_to_stop)

    header = {
        "header": True,
        "provenance": _artefact.provenance(engine, label=args.label),
        "interval_s": args.interval,
        "no_per_request_attribution": (
            "Each row is a fleet-level sample at a moment. It cannot be joined "
            "to an individual request, and no result claims per-request GPU "
            "attribution."
        ),
    }

    started = time.monotonic()
    rows = 0
    with path.open("w", encoding="utf-8") as handle:
        handle.write(json.dumps(header) + "\n")
        handle.flush()
        while not _stop:
            handle.write(json.dumps(scrape_once(engine, args.gateway)) + "\n")
            handle.flush()                   # a killed run keeps every tick so far
            rows += 1
            elapsed = time.monotonic() - started
            if args.duration and elapsed >= args.duration:
                break
            time.sleep(min(args.interval, max(0.0, args.duration - elapsed) or args.interval))

    print(f"wrote {path} ({rows} scrapes over {time.monotonic() - started:.1f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
