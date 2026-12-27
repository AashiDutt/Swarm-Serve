"""Step 3: the straggler guard, and an estimate that is not shared.

The failure-modes deck's straggler case is one rank slow while the fleet
average still looks fine. Averages hide it; a spread does not.
"""

from __future__ import annotations

import threading

import pytest

from control.gateway.signals import (
    Fleet,
    ReplicaSample,
    TAIL_SPREAD_MIN_SAMPLES,
    should_shed,
    shed_status,
    tail_spread,
)
from control.store.cache import get_store, reset_store


def _sample(pod: str, *, ttft_s: float, n: int, prev_sum=0.0, prev_n=0.0) -> ReplicaSample:
    """A replica that produced `n` first tokens averaging `ttft_s` since last seen."""
    return ReplicaSample(
        pod_id=pod,
        scraped_at=100.0,
        ttft_sum=prev_sum + ttft_s * n,
        ttft_count=prev_n + n,
        prev_ttft_sum=prev_sum,
        prev_ttft_count=prev_n,
        kv_cache_usage=0.2,
        kv_capacity_tokens=80_000,
        healthy=True,
    )


def _fleet(*samples: ReplicaSample) -> Fleet:
    return Fleet(replicas=list(samples), now=100.0)


# ------------------------------------------------------- interval reading

def test_the_interval_ignores_the_lifetime_average():
    """A replica slow for an hour and fast now must read as fast now."""
    slow_history = _sample("w0", ttft_s=0.1, n=10, prev_sum=600.0, prev_n=1_000)
    assert slow_history.interval_ttft_s == pytest.approx(0.1)


def test_no_first_token_in_the_interval_is_not_zero():
    quiet = _sample("w0", ttft_s=0.0, n=0, prev_sum=50.0, prev_n=100)
    assert quiet.interval_ttft_s is None


def test_a_restarted_engine_starts_again():
    """vLLM's counters go back to zero on restart; a negative delta is not a
    fast replica."""
    fresh = ReplicaSample(pod_id="w0", scraped_at=1.0, ttft_sum=1.0, ttft_count=2)
    carried = fresh.carry_from(
        ReplicaSample(pod_id="w0", scraped_at=0.0, ttft_sum=900.0, ttft_count=1_000)
    )
    assert carried.prev_ttft_count == 0.0
    assert carried.interval_ttft_s == pytest.approx(0.5)


# ------------------------------------------------------------- the spread

def test_one_replica_cannot_have_a_spread():
    assert tail_spread(_fleet(_sample("w0", ttft_s=1.0, n=20))) is None


def test_a_quiet_fleet_reports_no_spread_rather_than_one():
    """Returning 1.0 on no evidence would claim health that was not measured."""
    quiet = _fleet(
        _sample("w0", ttft_s=0.1, n=TAIL_SPREAD_MIN_SAMPLES - 1),
        _sample("w1", ttft_s=9.9, n=TAIL_SPREAD_MIN_SAMPLES - 1),
    )
    assert tail_spread(quiet) is None


def test_two_replicas_can_still_show_a_straggler():
    """The baseline is the median of the OTHERS, not of the whole fleet.

    Against the whole-fleet median, two replicas can never exceed a ratio of
    2.0: the slow one sits in the half that sets the median. Two workers on
    one card is this project's own shape, so that would have left the guard
    unable to fire at all.
    """
    fleet = _fleet(_sample("w0", ttft_s=0.2, n=20), _sample("w1", ttft_s=4.0, n=20))
    assert tail_spread(fleet) == pytest.approx(20.0)
    assert should_shed(fleet, 100) == "p99_spread"


def test_twins_under_contention_are_not_stragglers():
    """Two workers on one card share compute. 2x is ordinary."""
    spread = tail_spread(
        _fleet(_sample("w0", ttft_s=0.20, n=20), _sample("w1", ttft_s=0.40, n=20))
    )
    assert spread == pytest.approx(2.0)
    assert should_shed(
        _fleet(_sample("w0", ttft_s=0.20, n=20), _sample("w1", ttft_s=0.40, n=20)), 100
    ) is None


def test_a_straggler_is_refused():
    fleet = _fleet(
        _sample("w0", ttft_s=0.20, n=20),
        _sample("w1", ttft_s=0.20, n=20),
        _sample("w2", ttft_s=4.00, n=20),
    )
    assert tail_spread(fleet) == pytest.approx(20.0)
    assert should_shed(fleet, 100) == "p99_spread"


def test_the_fleet_average_still_looks_fine():
    """The point of the guard: the mean hides what the spread shows."""
    fleet = _fleet(
        _sample("w0", ttft_s=0.20, n=20),
        _sample("w1", ttft_s=0.20, n=20),
        _sample("w2", ttft_s=4.00, n=20),
    )
    overall = sum(r.interval_ttft_s for r in fleet.replicas) / 3
    assert overall < 1.5
    assert should_shed(fleet, 100) == "p99_spread"


def test_an_unhealthy_replica_is_not_counted_as_a_straggler():
    """It is already excluded from routing; counting it would shed twice."""
    bad = _sample("w2", ttft_s=9.0, n=20)
    bad.healthy = False
    fleet = _fleet(_sample("w0", ttft_s=0.2, n=20), _sample("w1", ttft_s=0.2, n=20), bad)
    assert tail_spread(fleet) == pytest.approx(1.0)
    assert should_shed(fleet, 100) is None


def test_capacity_reasons_win_over_the_spread():
    """A specific reason is worth more in the log than a general one."""
    fleet = _fleet(
        _sample("w0", ttft_s=0.2, n=20),
        _sample("w1", ttft_s=9.0, n=20),
    )
    for replica in fleet.replicas:
        replica.kv_cache_usage = 0.99
    assert tail_spread(fleet) > 3.0
    assert should_shed(fleet, 100) == "kv_pressure"


def test_p99_spread_has_a_short_retry():
    """The fleet is not out of room, so a five second backoff would be wrong."""
    status, retry, _ = shed_status("p99_spread")
    assert status == 503
    assert retry == 2


# -------------------------------------------------- the estimate is per call

def test_the_store_carries_counters_forward():
    reset_store()
    store = get_store()
    store.put_replica(_sample("w0", ttft_s=1.0, n=10))
    store.put_replica(
        ReplicaSample(pod_id="w0", scraped_at=101.0, ttft_sum=10.0 + 2.0, ttft_count=11)
    )
    kept = store.get_replica("w0")
    assert kept.prev_ttft_count == 10
    assert kept.interval_ttft_s == pytest.approx(2.0)
    reset_store()


def test_two_threads_do_not_share_one_estimate():
    """The Gateway object is shared by every thread of the HTTP server.

    `self._estimate` therefore recorded whichever request finished last.
    """
    from control.gateway.types import Request

    def _req(rid: str) -> Request:
        return Request(
            id=rid,
            arrival_t=0.0,
            priority=1,
            prompt_tokens=10,
            max_new_tokens=10,
            prefix_hash=None,
            timeout_s=30.0,
            tenant="lab",
        )

    a, b = _req("a"), _req("b")
    done = threading.Barrier(2)

    def run(req: Request, value: float) -> None:
        req.estimate_s = value
        done.wait(timeout=5)

    threads = [
        threading.Thread(target=run, args=(a, 1.0)),
        threading.Thread(target=run, args=(b, 99.0)),
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=5)

    assert a.estimate_s == 1.0
    assert b.estimate_s == 99.0


def test_the_gateway_no_longer_holds_an_estimate_field():
    from control.gateway.admission import Gateway
    from control.router.router import Router

    gw = Gateway(Router([], []))
    assert not hasattr(gw, "_estimate")
