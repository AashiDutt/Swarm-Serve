"""Read a run's artefacts and report what they actually show.

Three things the dashboards cannot give, because a Prometheus histogram has
already thrown the needed information away:

* **Percentiles from raw samples.** A bucketed p99 is an interpolation
  between bucket edges. With the raw list the number is the number.
* **Cv2, the squared coefficient of variation.** variance / mean^2. The
  queueing deck's point is that the latency multiplier at utilisation rho is
  (1 + Cv2)/2 x 1/(1-rho), not 1/(1-rho). At Cv2 = 1 the two agree. Above it
  they do not, which is how a fleet at 80% reaches 14x rather than 5x.
* **Served versus usable.** parse_ok and needs_human against the same
  denominator as the status codes, so "99.2% success" can be read next to
  the share of those successes nobody could act on.

Nothing here invents a number. Where there is no data the field is None and
says so, rather than defaulting to zero.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, asdict
from pathlib import Path


def percentile(values: list[float], q: float) -> float | None:
    """Nearest-rank percentile of raw samples. None when there are none."""
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    rank = max(1, min(len(ordered), int(round(q * len(ordered) + 0.5))))
    return ordered[rank - 1]


def cv2(values: list[float]) -> float | None:
    """variance / mean^2. None below two samples: one sample has no spread."""
    n = len(values)
    if n < 2:
        return None
    mean = sum(values) / n
    if mean <= 0:
        return None
    var = sum((x - mean) ** 2 for x in values) / (n - 1)
    return var / (mean * mean)


def queue_multiplier(rho: float, c2: float | None) -> float | None:
    """(1 + Cv2)/2 x 1/(1 - rho). None at or above full utilisation.

    This is the Kingman approximation for the waiting time, and the reason
    the plan refuses to call 80% a healthy cluster.
    """
    if c2 is None or rho >= 1.0 or rho < 0:
        return None
    return ((1.0 + c2) / 2.0) * (1.0 / (1.0 - rho))


@dataclass
class Report:
    turns: int
    served: int
    refused: int
    failed: int
    #: Shed reasons, most common first.
    reasons: dict[str, int]
    ttft_p50: float | None
    ttft_p95: float | None
    ttft_p99: float | None
    ttft_cv2: float | None
    total_p99: float | None
    #: Of the SERVED turns, how many were usable.
    judged: int
    parse_ok: int
    needs_human: int
    #: How far behind its own timetable the runner fell. Non-zero means the
    #: load generator itself queued, so the measured latency is optimistic.
    #: None in a closed-loop run, which has no timetable to fall behind.
    late_p99_s: float | None

    def to_dict(self) -> dict:
        return asdict(self)

    def lines(self) -> list[str]:
        def _s(value: float | None, unit: str = "s") -> str:
            return "n/a" if value is None else f"{value:.3f}{unit}"

        out = [
            f"turns          {self.turns}",
            f"served         {self.served}",
            f"refused        {self.refused}",
            f"failed         {self.failed}",
        ]
        for reason, n in sorted(self.reasons.items(), key=lambda kv: -kv[1]):
            out.append(f"  {reason:<22} {n}")
        out += [
            f"ttft p50       {_s(self.ttft_p50)}",
            f"ttft p95       {_s(self.ttft_p95)}",
            f"ttft p99       {_s(self.ttft_p99)}",
            f"ttft Cv2       {_s(self.ttft_cv2, '')}",
            f"total p99      {_s(self.total_p99)}",
        ]
        if self.judged:
            usable = self.parse_ok - self.needs_human
            out += [
                f"judged         {self.judged}",
                f"  parse_ok     {self.parse_ok}"
                f"  ({100.0 * self.parse_ok / self.judged:.1f}%)",
                f"  needs_human  {self.needs_human}"
                f"  ({100.0 * self.needs_human / self.judged:.1f}%)",
                f"  usable       {max(0, usable)}",
            ]
        else:
            out.append("judged         none; no reply was checked")
        if self.late_p99_s is not None and self.late_p99_s > 0.0005:
            out.append(
                f"runner late    {_s(self.late_p99_s)} at p99 -"
                " the load generator fell behind its own timetable, so these"
                " latencies are optimistic"
            )
        if self.ttft_cv2 is not None:
            for rho in (0.5, 0.8, 0.9):
                mult = queue_multiplier(rho, self.ttft_cv2)
                plain = queue_multiplier(rho, 1.0)
                out.append(
                    f"at {rho:.0%} utilisation  {mult:.1f}x"
                    f"   (Poisson would say {plain:.1f}x)"
                )
        return out


def load_rows(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return rows


def report(rows: list[dict]) -> Report:
    turns = [r for r in rows if "status" in r and r.get("kind") != "outcome"]
    served = [r for r in turns if int(r.get("status") or 0) == 200]
    refused = [r for r in turns if int(r.get("status") or 0) in (429, 503, 529)]
    failed = [r for r in turns if int(r.get("status") or 0) not in (200, 429, 503, 529)]

    reasons: dict[str, int] = {}
    for row in turns:
        reason = row.get("reason")
        if reason:
            reasons[str(reason)] = reasons.get(str(reason), 0) + 1

    ttfts = [float(r["ttft_s"]) for r in served if r.get("ttft_s") is not None]
    totals = [float(r["total_s"]) for r in served if r.get("total_s") is not None]
    lates = [float(r["late_by_s"]) for r in turns if r.get("late_by_s") is not None]

    judged = [r for r in turns if r.get("parse_ok") is not None]
    judged += [r for r in rows if r.get("kind") == "outcome"]

    return Report(
        turns=len(turns),
        served=len(served),
        refused=len(refused),
        failed=len(failed),
        reasons=reasons,
        ttft_p50=percentile(ttfts, 0.50),
        ttft_p95=percentile(ttfts, 0.95),
        ttft_p99=percentile(ttfts, 0.99),
        ttft_cv2=cv2(ttfts),
        total_p99=percentile(totals, 0.99),
        judged=len(judged),
        parse_ok=sum(1 for r in judged if r.get("parse_ok")),
        needs_human=sum(1 for r in judged if r.get("needs_human")),
        late_p99_s=percentile(lates, 0.99),
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", help="a load runner JSONL, or a join log")
    parser.add_argument("--json", action="store_true", help="machine-readable")
    args = parser.parse_args(argv)

    out = report(load_rows(Path(args.path)))
    if args.json:
        print(json.dumps(out.to_dict(), indent=2, sort_keys=True))
    else:
        print("\n".join(out.lines()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
