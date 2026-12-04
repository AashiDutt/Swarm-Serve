#!/usr/bin/env python3
"""Fit the engine's timing, so thresholds come from measurement.

Three things, per GPU and per profile:

* **prefill** -- TTFT against prompt length, fitted as
  `TTFT = intercept + prompt_tokens / rate`. The intercept is the fixed cost
  of a request; the rate is prefill throughput in tokens per second.
* **decode** -- inter-token latency, as p50 and p95. Decode is bound by
  memory bandwidth, so this barely moves with prompt length and is reported
  separately rather than folded into one number.
* **queueing** -- seconds added per request already waiting, fitted the same
  way. This is what makes a deadline estimate possible at all.

Everything the control plane gates on is derived from these and written
alongside them, so a threshold can always be traced to the measurement it
came from.

    python cluster/scripts/measure_calibration.py --engine fake --profile normal
"""

from __future__ import annotations

import argparse
import statistics
import sys
from dataclasses import dataclass
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parents[2]), str(Path(__file__).resolve().parent)]

import _artefact
from _engine import Sample, engine_from_arg

#: Prompt lengths to fit the prefill line through. Spread wide, because a
#: line fitted over a narrow range extrapolates badly.
PROMPT_TOKENS = (128, 512, 1_024, 2_048, 4_096, 8_000)
#: Output lengths. Long enough that ITL is not dominated by the first token.
OUTPUT_TOKENS = 64
#: Queue depths to fit the queueing line through.
WAITING = (0, 2, 4, 8)
REPEATS = 3


class CalibrationError(RuntimeError):
    """Not enough usable samples to fit anything. Never a silent zero."""


@dataclass(frozen=True)
class Line:
    """`y = intercept + slope * x`, with how well it fits."""

    intercept: float
    slope: float
    r2: float
    n: int

    def at(self, x: float) -> float:
        return self.intercept + self.slope * x


def fit_line(points: list[tuple[float, float]]) -> Line:
    """Least squares. Raises rather than returning a meaningless line."""
    if len(points) < 3:
        raise CalibrationError(f"a line needs at least 3 points, got {len(points)}")
    xs = [x for x, _y in points]
    ys = [y for _x, y in points]
    if len(set(xs)) < 2:
        raise CalibrationError("every point has the same x; the slope is undefined")
    mx, my = statistics.fmean(xs), statistics.fmean(ys)
    sxx = sum((x - mx) ** 2 for x in xs)
    sxy = sum((x - mx) * (y - my) for x, y in points)
    slope = sxy / sxx
    intercept = my - slope * mx
    ss_tot = sum((y - my) ** 2 for y in ys)
    ss_res = sum((y - (intercept + slope * x)) ** 2 for x, y in points)
    r2 = 1.0 if ss_tot == 0 else 1.0 - ss_res / ss_tot
    return Line(intercept, slope, r2, len(points))


def _usable(samples: list[Sample]) -> list[Sample]:
    return [s for s in samples if s.ok and s.ttft_s > 0]


def measure_prefill(engine, repeats: int = REPEATS) -> tuple[Line, list[dict]]:
    rows: list[Sample] = []
    for n_in in PROMPT_TOKENS:
        for seed in range(repeats):
            rows.append(engine.complete(n_in, OUTPUT_TOKENS, seed=seed))
    good = _usable(rows)
    if not good:
        raise CalibrationError("no prompt-length sample completed")
    line = fit_line([(float(s.prompt_tokens), s.ttft_s) for s in good])
    detail = [
        {"prompt_tokens": s.prompt_tokens, "ttft_s": round(s.ttft_s, 6)} for s in good
    ]
    return line, detail


def measure_decode(engine, repeats: int = REPEATS) -> dict:
    itls = []
    for seed in range(repeats):
        sample = engine.complete(512, 256, seed=seed)
        if sample.ok and sample.itl_s is not None:
            itls.append(sample.itl_s)
    if not itls:
        raise CalibrationError("no decode sample produced two or more tokens")
    ordered = sorted(itls)
    return {
        "itl_p50_s": round(statistics.median(ordered), 6),
        "itl_p95_s": round(ordered[min(len(ordered) - 1, int(0.95 * len(ordered)))], 6),
        "itl_mean_s": round(statistics.fmean(ordered), 6),
        "n": len(ordered),
    }


def measure_queueing(engine) -> Line | None:
    """Seconds added per waiting request.

    Only measurable when the engine lets a depth be set or observed. On a
    real engine this is driven by load; `FakeEngine` exposes it directly,
    which is enough to check the fit.
    """
    if not hasattr(engine, "waiting"):
        return None
    points: list[tuple[float, float]] = []
    original = engine.waiting
    try:
        for depth in WAITING:
            engine.waiting = depth
            for seed in range(REPEATS):
                sample = engine.complete(512, OUTPUT_TOKENS, seed=seed)
                if sample.ok:
                    points.append((float(depth), sample.ttft_s))
    finally:
        engine.waiting = original
    return fit_line(points) if len(points) >= 3 else None


def derive_gates(prefill: Line, decode: dict, queueing: Line | None) -> dict:
    """The thresholds the control plane uses, each traced to its measurement."""
    rate = 1.0 / prefill.slope if prefill.slope > 0 else None
    return {
        "ttft_intercept_s": round(prefill.intercept, 6),
        "prefill_rate_tok_s": None if rate is None else round(rate, 2),
        "prefill_fit_r2": round(prefill.r2, 6),
        "itl_s": decode["itl_p50_s"],
        "queue_s_per_waiting": None if queueing is None else round(queueing.slope, 6),
        "estimate_total_s": {
            "formula": "ttft_intercept_s + n_in / prefill_rate_tok_s "
                       "+ itl_s * (n_out - 1) + queue_s_per_waiting * waiting",
            "note": (
                "What deadline_unmeetable compares a request's timeout against. "
                "Derived here so the gate can never be a constant again."
            ),
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", default="fake")
    parser.add_argument("--profile", default="normal",
                        choices=("normal", "constrained", "severe"))
    parser.add_argument("--gpu", default="gpu-0")
    parser.add_argument("--repeats", type=int, default=REPEATS)
    parser.add_argument("--out", default="calibration.json")
    args = parser.parse_args(argv)

    engine = engine_from_arg(args.engine)
    prefill, detail = measure_prefill(engine, args.repeats)
    decode = measure_decode(engine, args.repeats)
    queueing = measure_queueing(engine)

    body = {
        "gpu": args.gpu,
        "profile": args.profile,
        "prefill": {
            "intercept_s": round(prefill.intercept, 6),
            "slope_s_per_token": prefill.slope,
            "rate_tok_s": round(1.0 / prefill.slope, 2) if prefill.slope > 0 else None,
            "r2": round(prefill.r2, 6),
            "n": prefill.n,
            "samples": detail,
        },
        "decode": decode,
        "queueing": None if queueing is None else {
            "intercept_s": round(queueing.intercept, 6),
            "s_per_waiting_request": round(queueing.slope, 6),
            "r2": round(queueing.r2, 6),
            "n": queueing.n,
        },
        "derived_gates": derive_gates(prefill, decode, queueing),
    }
    path = _artefact.write(args.out, body, engine, profile=args.profile, gpu=args.gpu)
    gates = body["derived_gates"]
    print(f"wrote {path}")
    print(f"  prefill  {gates['ttft_intercept_s']}s + n/{gates['prefill_rate_tok_s']} "
          f"(r2 {gates['prefill_fit_r2']})")
    print(f"  decode   itl p50 {decode['itl_p50_s']}s  p95 {decode['itl_p95_s']}s")
    print(f"  queueing {gates['queue_s_per_waiting']}s per waiting request")
    if prefill.r2 < 0.9:
        print("  WARNING: the prefill fit is poor; the line may not describe this engine")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
