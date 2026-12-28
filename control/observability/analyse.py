"""Read a run's artefacts and report what they actually show.

Three things the dashboards cannot give, because a Prometheus histogram has
already thrown the needed information away:

* **Percentiles from raw samples.** A bucketed p99 is an interpolation
  between bucket edges. With the raw list the number is the number.
* **Cv2, the squared coefficient of variation.** variance / mean^2. The
  queueing deck's point is that the latency multiplier at utilisation rho is
  1 + rho/(1-rho) x (Ca2 + Cs2)/2, not 1/(1-rho). At Ca2 = Cs2 = 1 the two
  agree. Above it they do not, which is how a fleet at 80% reaches 14x
  rather than 5x.
* **Served versus usable.** parse_ok and needs_human against the same
  denominator as the status codes, so "99.2% success" can be read next to
  the share of those successes nobody could act on.

Nothing here invents a number. Where there is no data the field is None and
says so, rather than defaulting to zero.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass, field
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


def queue_multiplier(rho: float, cs2: float | None, ca2: float = 1.0) -> float | None:
    """Response time over service time: 1 + rho/(1 - rho) x (Ca2 + Cs2)/2.

    The second term is Kingman's approximation of the WAIT, in units of the
    mean service time. The 1 is the service itself. Ca2 is the spread of the
    gaps between arrivals (1 for Poisson) and Cs2 that of the service times.

    It assumes one server, first come first served, independent arrivals, and
    a load near full. A vLLM worker batches, so it is not one server: read
    this as the direction and rough size of the effect and not as a forecast.
    None at or above full utilisation, where no steady state exists.
    """
    if cs2 is None or rho >= 1.0 or rho < 0:
        return None
    return 1.0 + rho / (1.0 - rho) * (ca2 + cs2) / 2.0


@dataclass
class ClassReport:
    """One workload class on its own.

    A p50 and a p99 over a mixed run describe the MIX. Change the weights and
    both move without anything about the system having changed, so a figure
    quoted without its class is not a figure about the system.
    """

    name: str
    turns: int
    served: int
    refused: int
    prompt_tokens: int
    max_tokens: int
    ttft_p50: float | None
    ttft_p99: float | None
    total_p99: float | None


def workload_cv2(rows: list[dict]) -> float | None:
    """Cv2 of what was ASKED for, not of what it took.

    Zero means every request was the same shape, and then any spread in the
    measured latency came from the scheduler rather than from the work. This
    is the number that says whether a run tested the queueing result at all.
    """
    sizes = [
        float(r["prompt_tokens"]) + float(r["max_tokens"])
        for r in rows
        if r.get("prompt_tokens") and r.get("max_tokens")
    ]
    return cv2(sizes)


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
    #: Cv2 of the requested sizes. None when the artefact does not record
    #: them, 0.0 when every request was identical.
    workload_cv2: float | None = None
    #: Per workload class. Empty for a run that recorded no class.
    classes: list[ClassReport] = field(default_factory=list)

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
        top = max(self.reasons, key=lambda k: self.reasons[k], default=None)
        if top == "rate_limit_error" and self.refused > self.served:
            # Otherwise this reads as a capacity result, and it is not one.
            out.append(
                "  ^ the token bucket refused more than the fleet served, so"
                " this run measures the bucket and not the GPU. Raise"
                " ORCH_TENANT_TOKENS_PER_MIN and run it again before quoting"
                " any capacity figure from it."
            )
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
        if self.workload_cv2 is not None:
            out.append(f"workload Cv2   {_s(self.workload_cv2, '')}")
            if self.workload_cv2 == 0.0:
                out.append(
                    "  every request the same shape, so the spread below is"
                    " the scheduler's and not the work's"
                )
        if self.classes:
            out.append("")
            out.append(
                f"{'class':<10}{'turns':>6}{'served':>7}{'refused':>8}"
                f"{'in':>7}{'out':>6}{'p50':>9}{'p99':>9}{'total p99':>11}"
            )
            out.append("-" * 73)
            for c in self.classes:
                out.append(
                    f"{c.name:<10}{c.turns:>6}{c.served:>7}{c.refused:>8}"
                    f"{c.prompt_tokens:>7}{c.max_tokens:>6}"
                    f"{_s(c.ttft_p50):>9}{_s(c.ttft_p99):>9}"
                    f"{_s(c.total_p99):>11}"
                )
            out.append("")
        if self.workload_cv2 is not None:
            # The size of the WORK stands in for the service time. TTFT will
            # not do: it already contains the waiting this formula predicts.
            for rho in (0.5, 0.8, 0.9):
                mult = queue_multiplier(rho, self.workload_cv2)
                plain = queue_multiplier(rho, 1.0)
                out.append(
                    f"at {rho:.0%} utilisation  {mult:.1f}x"
                    f"   (Poisson would say {plain:.1f}x)"
                )
        return out


def _classes(rows: list[dict]) -> list[ClassReport]:
    names = [r.get("workload") for r in rows if r.get("workload")]
    if not names or len(set(names)) < 2:
        # One class is the whole run, and the table would repeat it.
        return []
    out: list[ClassReport] = []
    for name in sorted(set(names)):
        mine = [r for r in rows if r.get("workload") == name]
        served = [r for r in mine if int(r.get("status", 0)) == 200]
        ttfts = [float(r["ttft_s"]) for r in served if r.get("ttft_s") is not None]
        totals = [float(r["total_s"]) for r in served if r.get("total_s") is not None]
        out.append(
            ClassReport(
                name=str(name),
                turns=len(mine),
                served=len(served),
                refused=sum(1 for r in mine if 400 <= int(r.get("status", 0)) < 600),
                prompt_tokens=int(mine[0].get("prompt_tokens") or 0),
                max_tokens=int(mine[0].get("max_tokens") or 0),
                ttft_p50=percentile(ttfts, 0.50),
                ttft_p99=percentile(ttfts, 0.99),
                total_p99=percentile(totals, 0.99),
            )
        )
    # Smallest first, so the table reads as a size ladder.
    out.sort(key=lambda c: c.prompt_tokens + c.max_tokens)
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
        workload_cv2=workload_cv2(rows),
        classes=_classes(rows),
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
