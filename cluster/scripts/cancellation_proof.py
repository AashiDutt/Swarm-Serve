#!/usr/bin/env python3
"""The four things a cancellation must demonstrate, and the one it must not.

From the plan, corrected: aggregate KV usage will **not** necessarily fall
after a cancel, because the prefix cache legitimately keeps blocks.
Asserting a KV drop would fail against correct behaviour, so KV is
**reported, not asserted**.

| # | assertion |
|---|---|
| 1 | generation stops: the stream ends and the engine's generation counter stops advancing for that request |
| 2 | the cancel reached the engine: the request leaves `num_requests_running` |
| 3 | resources become reclaimable: a request that would previously have been shed for `kv_pressure` now admits |
| 4 | the gateway reservation is released, and releasing twice is a no-op |

Assertion 2 is the one a dry run cannot settle. `FakeWorker.abort` always
works, so a pass here says nothing about what vLLM does when an HTTP stream
closes. That is risk 4, it is checked in P1, and if closing the stream does
not abort server-side then the gateway must send an explicit abort -- which
is a finding, not a failure.

    python cluster/scripts/cancellation_proof.py --engine fake
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parents[2]), str(Path(__file__).resolve().parent)]

import _artefact
from _engine import engine_from_arg

from control.gateway.leases import IN_FLIGHT
from control.store.cache import MemoryStore


def _assertion(number: int, claim: str, passed: bool | None, detail: str) -> dict:
    return {
        "n": number,
        "claim": claim,
        "passed": passed,
        "verdict": {True: "pass", False: "FAIL", None: "unverifiable"}[passed],
        "detail": detail,
    }


def prove_generation_stops(engine) -> dict:
    """Assertion 1. The request stops producing tokens."""
    if engine.kind != "fake":
        return _assertion(1, "generation stops", None,
                          "needs the live streaming probe; run against the engine")
    worker = engine.worker
    from control.gateway.types import Request

    req = Request(
        id="cancel-me", arrival_t=0.0, priority=0, prompt_tokens=256,
        max_new_tokens=512, prefix_hash="p", timeout_s=30.0, tenant="lab",
    )
    worker.enqueue(req, phase="both")
    worker.step()
    before = worker.decode_tokens_emitted
    worker.abort(req.id)
    worker.step()
    worker.run_until_idle()
    after = worker.decode_tokens_emitted
    return _assertion(
        1, "generation stops", after == before,
        f"tokens emitted {before} before the cancel, {after} after it; "
        f"{req.max_new_tokens} were requested",
    )


def prove_the_cancel_reached_the_engine(engine) -> dict:
    """Assertion 2. The one a dry run cannot settle."""
    if engine.kind == "fake":
        return _assertion(
            2, "the cancel reached the engine", None,
            "FakeWorker.abort always works, so this says nothing about what vLLM "
            "does when an HTTP stream closes. Risk 4: check in P1 against the "
            "engine. If closing the stream does not abort server-side, the "
            "gateway must send an explicit abort, and that is a finding.",
        )
    running_before = engine.metrics().get("running")
    time.sleep(1.0)
    running_after = engine.metrics().get("running")
    left = (
        running_before is not None and running_after is not None
        and running_after < running_before
    )
    return _assertion(
        2, "the cancel reached the engine", left,
        f"num_requests_running went {running_before} -> {running_after}. "
        "Confirm the abort in the engine log as well.",
    )


def prove_resources_become_reclaimable(engine) -> dict:
    """Assertion 3. Behavioural, and the one that actually matters."""
    if engine.kind != "fake":
        return _assertion(3, "resources become reclaimable", None,
                          "run under real pressure in E9")
    from control.gateway.types import Request
    from control.router.pools import FakeWorker, SliceOOM

    worker = FakeWorker("proof", kv_capacity=1_000)

    def _req(name: str, n_in: int) -> Request:
        return Request(
            id=name, arrival_t=0.0, priority=0, prompt_tokens=n_in, max_new_tokens=0,
            prefix_hash=None, timeout_s=30.0, tenant="lab",
        )

    worker.enqueue(_req("hog", 900), phase="prefill")
    refused_before = False
    try:
        worker.enqueue(_req("next", 300), phase="prefill")
    except SliceOOM:
        refused_before = True

    worker.abort("hog")
    admitted_after = True
    try:
        worker.enqueue(_req("next2", 300), phase="prefill")
    except SliceOOM:
        admitted_after = False

    return _assertion(
        3, "resources become reclaimable", refused_before and admitted_after,
        f"a 300-token request was {'refused' if refused_before else 'admitted'} "
        f"before the cancel and {'admitted' if admitted_after else 'refused'} after it",
    )


def prove_the_reservation_is_released() -> dict:
    """Assertion 4, including that a repeat release is a no-op."""
    store = MemoryStore()
    lease = store.reserve("gpu-0", 500, budget=1_000, ttl_s=30, now=0.0)
    if lease is None:
        return _assertion(4, "the gateway reservation is released", False,
                          "the reservation was refused, so there was nothing to release")
    store.advance_lease(lease.id, IN_FLIGHT, now=1.0)
    held_before = sum(store.held_tokens("gpu-0").values())
    first = store.release_lease(lease.id, now=2.0)
    held_after = sum(store.held_tokens("gpu-0").values())
    second = store.release_lease(lease.id, now=3.0)
    held_still = sum(store.held_tokens("gpu-0").values())
    passed = bool(first) and held_before == 500 and held_after == 0 and not second and held_still == 0
    return _assertion(
        4, "the gateway reservation is released", passed,
        f"held {held_before} -> {held_after} tokens; first release returned {first}, "
        f"the second {second} (a no-op), and the total never went negative "
        f"({held_still})",
    )


def report_kv(engine) -> dict:
    """Reported, not asserted. The correction the plan makes explicit."""
    usage = engine.metrics().get("kv_cache_usage")
    return {
        "kv_cache_usage_after_cancel": usage,
        "asserted": False,
        "why_not": (
            "Aggregate KV usage need not fall after a cancel: the prefix cache "
            "legitimately keeps the blocks, and the engine is free to hold them "
            "for the next request. Asserting a drop would fail against correct "
            "behaviour, so this is reported and read, not gated on."
        ),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", default="fake")
    parser.add_argument("--out", default="cancellation_proof.json")
    args = parser.parse_args(argv)

    engine = engine_from_arg(args.engine)
    assertions = [
        prove_generation_stops(engine),
        prove_the_cancel_reached_the_engine(engine),
        prove_resources_become_reclaimable(engine),
        prove_the_reservation_is_released(),
    ]
    failed = [a for a in assertions if a["passed"] is False]
    unverifiable = [a for a in assertions if a["passed"] is None]

    path = _artefact.write(
        args.out,
        {
            "assertions": assertions,
            "failed": [a["n"] for a in failed],
            "unverifiable": [a["n"] for a in unverifiable],
            "kv": report_kv(engine),
            "complete": not failed and not unverifiable,
        },
        engine,
    )
    print(f"wrote {path}")
    for a in assertions:
        print(f"  {a['verdict']:13} {a['n']}. {a['claim']}")
        if a["passed"] is not True:
            print(f"                 {a['detail'][:110]}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
