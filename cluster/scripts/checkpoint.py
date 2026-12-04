#!/usr/bin/env python3
"""Record each arm as it finishes, so a killed run loses at most one.

The budget guard terminates the instance at its cap, and an instance can
disappear for other reasons. An experiment that writes its results at the
end loses all of them; one that writes after each arm loses the arm in
flight. That is the whole idea.

Append-only JSONL, flushed per write, keyed by arm name. Re-running skips
the arms already recorded unless `--force` is given, which is what makes a
resumed session cheap.

    python cluster/scripts/checkpoint.py --list
    python cluster/scripts/checkpoint.py --pending e1 e2 e3
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parents[2]), str(Path(__file__).resolve().parent)]

import _artefact

ARMS = _artefact.METRICS / "arms"
LEDGER = ARMS / "checkpoint.jsonl"


@dataclass
class Checkpoint:
    """The ledger of finished arms."""

    path: Path = LEDGER

    def __post_init__(self) -> None:
        self.path = Path(self.path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def rows(self) -> list[dict]:
        if not self.path.exists():
            return []
        out = []
        for line in self.path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError:
                    # A line torn in half by a kill is skipped, loudly, rather
                    # than taking the whole ledger down with it.
                    out.append({"arm": None, "corrupt_line": line[:120]})
        return out

    def done(self) -> list[str]:
        """Arms recorded as finished, most recent record winning."""
        seen: dict[str, bool] = {}
        for row in self.rows():
            if row.get("arm"):
                seen[row["arm"]] = bool(row.get("complete", True))
        return sorted(arm for arm, complete in seen.items() if complete)

    def corrupt(self) -> list[str]:
        return [r["corrupt_line"] for r in self.rows() if r.get("corrupt_line")]

    def pending(self, arms: list[str]) -> list[str]:
        finished = set(self.done())
        return [arm for arm in arms if arm not in finished]

    def record(self, arm: str, result: dict, *, complete: bool = True) -> None:
        row = {
            "arm": arm,
            "at": datetime.now(UTC).isoformat(timespec="seconds"),
            "complete": complete,
            "result": result,
        }
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row) + "\n")
            handle.flush()

    def result_of(self, arm: str) -> dict | None:
        latest = None
        for row in self.rows():
            if row.get("arm") == arm:
                latest = row.get("result")
        return latest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ledger", default=str(LEDGER))
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--pending", nargs="*", default=None, metavar="ARM")
    parser.add_argument("--record", default=None, metavar="ARM")
    parser.add_argument("--note", default="", help="free text to store with --record")
    args = parser.parse_args(argv)

    ledger = Checkpoint(Path(args.ledger))

    if args.record:
        ledger.record(args.record, {"note": args.note})
        print(f"recorded {args.record}")
    if args.pending is not None:
        pending = ledger.pending(args.pending)
        print(" ".join(pending) if pending else "(nothing pending)")
    if args.list or (not args.record and args.pending is None):
        finished = ledger.done()
        print(f"{len(finished)} arm(s) recorded in {ledger.path}")
        for arm in finished:
            print(f"  {arm}")
        for line in ledger.corrupt():
            print(f"  CORRUPT LINE (a run was killed mid-write): {line}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
