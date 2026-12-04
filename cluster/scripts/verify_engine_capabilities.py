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
    "honours_kv_block_override": (
        "the constrained and severe profiles. They are created with "
        "--num-gpu-blocks-override, so if the engine ignores it all three "
        "profiles are the normal profile under three different names"
    ),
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



def probe_kv_block_override(engine, *, requested_blocks: int = 0) -> tuple[bool | None, str]:
    """Did the engine actually give us the KV pool we asked for?

    This is the assumption the whole profile scheme rests on, and it is the
    kind that fails quietly: a flag the engine accepts and ignores leaves
    three profiles that are all the normal profile. So the check is against
    the engine's own reported block count, not against the flag being
    accepted.

    `--num-gpu-blocks-override` also interacts with prefix caching, which this
    lab needs switched on, and that interaction can only be observed on a real
    engine.
    """
    reported = engine.kv_blocks() if hasattr(engine, "kv_blocks") else None
    if reported is None:
        return None, (
            "the engine reports no block count, so an override cannot be "
            "confirmed. Without this the constrained and severe profiles are "
            "unverified and E3/E4 across profiles should not be run"
        )
    if not requested_blocks:
        return None, (
            f"engine reports {reported} GPU blocks; pass --expect-blocks N "
            "(from the profile) to check that an override was honoured"
        )
    # Exact, not approximate. The engine either took the number or it did not.
    if int(reported) == int(requested_blocks):
        return True, f"engine reports {reported} blocks, exactly as requested"
    return False, (
        f"asked for {requested_blocks} GPU blocks and the engine reports "
        f"{reported}. The profile is not the profile it claims to be"
    )

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", default="fake", help="'fake' or a base URL")
    parser.add_argument("--out", default="engine_capabilities.json")
    parser.add_argument(
        "--expect-blocks", type=int, default=0,
        help="the profile's kv_blocks, to check --num-gpu-blocks-override was honoured",
    )
    args = parser.parse_args(argv)

    engine = engine_from_arg(args.engine)
    reported = engine.capabilities()

    priority_ok, priority_note = probe_priority(engine)
    abort_ok, abort_note = probe_abort(engine)
    blocks_ok, blocks_note = probe_kv_block_override(
        engine, requested_blocks=args.expect_blocks
    )
    reported["honours_priority"] = priority_ok
    reported["aborts_on_stream_close"] = abort_ok
    reported["honours_kv_block_override"] = blocks_ok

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
    checks["honours_kv_block_override"]["note"] = blocks_note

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
