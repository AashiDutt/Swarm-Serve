"""Which alerts fired, and when. Read from Prometheus before the box goes away.

    python -m benchmarks.alerts_seen --hours 6 --output results/alerts.json
"""

from __future__ import annotations

import argparse
import json
import time
import urllib.parse
from datetime import datetime, timezone
from pathlib import Path

from benchmarks.stack import get

QUERY = 'ALERTS{alertstate="firing"}'


def periods(result: list[dict], step: float) -> list[dict]:
    """Each stretch without a hole, for each alert."""
    out = []
    for one in result:
        name, times = one["metric"], [float(t) for t, _ in one["values"]]
        start = times[0]
        for now, after in zip(times, [*times[1:], None]):
            if after is None or after - now > 1.5 * step:
                out.append({"alert": name.get("alertname"), "instance": name.get("instance"),
                            "from": datetime.fromtimestamp(start, timezone.utc).isoformat(timespec="seconds"),
                            "seconds": round(now - start + step)})
                start = after
    return sorted(out, key=lambda r: r["from"])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--url", default="http://127.0.0.1:9090")
    parser.add_argument("--hours", type=float, default=6)
    parser.add_argument("--output", type=Path, default=Path("results/alerts.json"))
    args = parser.parse_args()
    now, step = time.time(), max(5.0, args.hours * 3600 / 10_000)
    page = get(f"{args.url}/api/v1/query_range?" + urllib.parse.urlencode(
        {"query": QUERY, "start": now - args.hours * 3600, "end": now, "step": step}), 30)
    if page is None:
        print(f"Prometheus does not answer on {args.url}. No alert was recorded.")
        return 1
    found = periods(json.loads(page)["data"]["result"], step)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(found, indent=2) + "\n")
    for row in found:
        print(f"{row['from']}  {row['alert']:<22} {row['instance'] or '':<10} {row['seconds']} s")
    print(f"{len(found)} periods, saved in {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
