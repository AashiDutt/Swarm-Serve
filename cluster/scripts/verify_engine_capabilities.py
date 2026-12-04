#!/usr/bin/env python3
"""Ask the engine what it supports, and write down the answer.

Every threshold in the control plane rests on something the engine reports.
Assuming a capability it does not have is how a gate comes to look like it
is working while measuring nothing, so each one is probed and recorded.

    python cluster/scripts/verify_engine_capabilities.py --engine fake
    python cluster/scripts/verify_engine_capabilities.py --engine http://127.0.0.1:8000
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parents[2]), str(Path(__file__).resolve().parent)]

import _artefact
from _engine import engine_from_arg

#: Each capability, and what depends on it if it is missing.
CONSEQUENCES = {
    "metrics_reachable": "every signal the gateway uses; without it the fleet is blind",
    "reports_kv_capacity": "kv_pressure and headroom; defect 3 was exactly this missing",
    "reports_kv_usage": "kv_pressure",
    "reports_prefix_cache": "the predicted-versus-measured prefix hit rate in E4 and E10",
    "honours_priority": "the only channel between the gateway and the engine's scheduler",
    "aborts_on_stream_close": "cancellation; if absent the gateway must send an explicit abort",
}


def probe_priority(engine) -> tuple[bool | None, str]:
    """Whether the engine accepts a `priority` field at all.

    Acceptance is not the same as honouring it. Proving that it reorders the
    queue needs load, which is E7's job; this only establishes that the
    field is not rejected, and says so.
    """
    sample = engine.complete(64, 4, priority=1)
    if sample.error:
        return None, f"could not tell: {sample.error}"
    return True, "the field was accepted; whether it reorders the queue is measured in E7"


def probe_abort(engine) -> tuple[bool | None, str]:
    """Whether closing the stream aborts the request server-side.

    Risk 4 in the plan. If it does not, the gateway must send an explicit
    abort, and that is a finding rather than a failure.
    """
    if engine.kind == "fake":
        return None, (
            "not knowable in a dry run: FakeWorker.abort always works, so a dry run "
            "cannot tell you what vLLM does when a stream closes. Run against the "
            "engine in P1 (risk 4)."
        )
    before = engine.metrics().get("running")
    return None, (
        f"needs the live check in cancellation_proof.py; running was {before} "
        "before the probe"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", default="fake", help="'fake' or a base URL")
    parser.add_argument("--out", default="engine_capabilities.json")
    args = parser.parse_args(argv)

    engine = engine_from_arg(args.engine)
    reported = engine.capabilities()

    priority_ok, priority_note = probe_priority(engine)
    abort_ok, abort_note = probe_abort(engine)
    reported["honours_priority"] = priority_ok
    reported["aborts_on_stream_close"] = abort_ok

    checks = {}
    for name, consequence in CONSEQUENCES.items():
        value = reported.get(name)
        checks[name] = {
            "supported": value,
            "at_risk_if_absent": consequence,
            "unknown": value is None,
        }
    checks["honours_priority"]["note"] = priority_note
    checks["aborts_on_stream_close"]["note"] = abort_note

    missing = sorted(n for n, c in checks.items() if c["supported"] is False)
    unknown = sorted(n for n, c in checks.items() if c["unknown"])

    path = _artefact.write(
        args.out,
        {"reported": reported, "checks": checks, "missing": missing, "unknown": unknown},
        engine,
    )
    print(f"wrote {path}")
    for name in missing:
        print(f"  MISSING  {name}: {checks[name]['at_risk_if_absent']}")
    for name in unknown:
        print(f"  unknown  {name}: {checks[name].get('note', '')}")
    if not missing and not unknown:
        print("  every capability reported")
    # A missing capability is a finding to act on, not a crash.
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
