"""The four lease rules, including the two the plan singles out.

A lease is the thing that stops N agents of one swarm reading the same
one-second snapshot and all spawning on the strength of it.
"""

from __future__ import annotations

import threading

import pytest

from control.gateway.leases import (
    ADMITTED,
    EXPIRED,
    IN_FLIGHT,
    RELEASED,
    RESERVED,
)
from control.store.cache import MemoryStore


@pytest.fixture()
def store() -> MemoryStore:
    return MemoryStore()


def _held(store: MemoryStore, worker: str = "w0") -> int:
    return sum(store.held_tokens(worker).values())


# ---- rule 1: bound to a worker -------------------------------------------

def test_a_reservation_is_per_worker() -> None:
    s = MemoryStore()
    assert s.reserve("w0", 200, budget=250, ttl_s=30, now=0) is not None
    # w1 has its own budget; w0's reservation must not consume it.
    assert s.reserve("w1", 200, budget=250, ttl_s=30, now=0) is not None
    assert _held(s, "w0") == 200
    assert _held(s, "w1") == 200


# ---- rule 2: no double accounting ----------------------------------------

def test_tokens_are_counted_once_across_the_lifecycle(store: MemoryStore) -> None:
    lease = store.reserve("w0", 100, budget=250, ttl_s=30, now=0)
    assert lease is not None and lease.state == RESERVED
    assert store.held_tokens("w0") == {RESERVED: 100, ADMITTED: 0, IN_FLIGHT: 0}

    store.advance_lease(lease.id, ADMITTED, now=1)
    assert store.held_tokens("w0") == {RESERVED: 0, ADMITTED: 100, IN_FLIGHT: 0}

    store.advance_lease(lease.id, IN_FLIGHT, now=2)
    assert store.held_tokens("w0") == {RESERVED: 0, ADMITTED: 0, IN_FLIGHT: 100}

    # Never reserved AND in-flight at the same time.
    assert _held(store, "w0") == 100

    store.release_lease(lease.id, now=3)
    assert _held(store, "w0") == 0


def test_the_budget_counts_reserved_and_inflight_together(store: MemoryStore) -> None:
    a = store.reserve("w0", 150, budget=250, ttl_s=30, now=0)
    assert a is not None
    store.advance_lease(a.id, IN_FLIGHT, now=1)
    # 150 in flight leaves 100. A 120-token request must not fit.
    assert store.reserve("w0", 120, budget=250, ttl_s=30, now=1) is None
    assert store.reserve("w0", 100, budget=250, ttl_s=30, now=1) is not None


# ---- rule 3: release is idempotent ---------------------------------------

def test_release_is_idempotent(store: MemoryStore) -> None:
    lease = store.reserve("w0", 100, budget=250, ttl_s=30, now=0)
    assert lease is not None

    assert store.release_lease(lease.id, now=1) is True
    assert _held(store, "w0") == 0
    # Completion, cancellation and the sweeper may all fire for one lease.
    assert store.release_lease(lease.id, now=2) is False
    assert store.release_lease(lease.id, now=3) is False
    assert _held(store, "w0") == 0          # and never goes negative

    assert store.release_lease("no-such-lease", now=4) is False


# ---- rule 4: a TTL never reclaims active capacity ------------------------

def test_ttl_reclaims_a_reservation_that_never_started(store: MemoryStore) -> None:
    lease = store.reserve("w0", 100, budget=250, ttl_s=10, now=0)
    assert lease is not None
    assert store.sweep_leases(now=5) == 0           # still inside the TTL
    assert _held(store, "w0") == 100
    assert store.sweep_leases(now=11) == 1          # a crashed agent's hold
    assert _held(store, "w0") == 0


def test_ttl_never_reclaims_an_in_flight_lease(store: MemoryStore) -> None:
    """The rule the plan singles out.

    A generation slower than the TTL is not a leak. Reclaiming it would
    double-book capacity that a live request is still using.
    """
    lease = store.reserve("w0", 100, budget=250, ttl_s=10, now=0)
    assert lease is not None
    store.advance_lease(lease.id, IN_FLIGHT, now=1)

    assert store.sweep_leases(now=10_000) == 0
    assert store.held_tokens("w0")[IN_FLIGHT] == 100

    # It leaves only when the request actually finishes.
    assert store.release_lease(lease.id, now=10_001) is True
    assert _held(store, "w0") == 0


def test_an_expired_lease_cannot_be_advanced(store: MemoryStore) -> None:
    lease = store.reserve("w0", 100, budget=250, ttl_s=10, now=0)
    assert lease is not None
    store.sweep_leases(now=11)
    assert store.advance_lease(lease.id, IN_FLIGHT, now=12) is None
    assert _held(store, "w0") == 0


# ---- the race the lease exists to prevent --------------------------------

def test_concurrent_agents_cannot_overbook_one_worker() -> None:
    """Five agents of a swarm ask at once against room for two.

    This is the failure a snapshot cannot prevent: every reader saw free
    capacity, and each was individually right.

    Repeated, because the race is probabilistic. Measured against a
    read-then-write implementation of the same method, one round catches the
    overbooking about 60% of the time and 20 rounds make a miss negligible;
    the lock-free version reached 5 grants against room for 2.
    """
    budget, tokens, n_agents = 250, 100, 5      # room for exactly 2

    for round_no in range(20):
        s = MemoryStore()
        granted: list[object] = []
        barrier = threading.Barrier(n_agents)

        def ask() -> None:
            barrier.wait()                      # maximise the overlap
            lease = s.reserve("w0", tokens, budget=budget, ttl_s=30, now=0)
            if lease is not None:
                granted.append(lease)

        threads = [threading.Thread(target=ask) for _ in range(n_agents)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert len(granted) == 2, f"round {round_no}: overbooked, {len(granted)} grants"
        assert _held(s, "w0") == 200
        assert _held(s, "w0") <= budget


# ---- the three series the plan requires to be observable ----------------

def _capacity_lines() -> list[str]:
    from control.gateway.metrics import METRICS

    return [line for line in METRICS.render().splitlines() if "orch_capacity" in line]


def test_every_transition_is_counted_by_the_state_it_entered() -> None:
    s = MemoryStore()
    lease = s.reserve("w0", 100, budget=250, ttl_s=10, now=0)
    assert lease is not None
    s.advance_lease(lease.id, ADMITTED, now=1)
    s.advance_lease(lease.id, IN_FLIGHT, now=2)
    s.release_lease(lease.id, now=3)
    assert s.lease_transitions() == {
        RESERVED: 1, ADMITTED: 1, IN_FLIGHT: 1, RELEASED: 1,
    }


def test_an_idempotent_release_is_not_counted_twice() -> None:
    """Else the counter says capacity was returned twice and the dashboard
    shows releases outnumbering reservations."""
    s = MemoryStore()
    lease = s.reserve("w0", 100, budget=250, ttl_s=10, now=0)
    assert lease is not None
    s.release_lease(lease.id, now=1)
    s.release_lease(lease.id, now=2)
    s.release_lease(lease.id, now=3)
    assert s.lease_transitions()[RELEASED] == 1


def test_a_denied_reservation_is_not_counted() -> None:
    s = MemoryStore()
    assert s.reserve("w0", 300, budget=250, ttl_s=10, now=0) is None
    assert s.lease_transitions().get(RESERVED, 0) == 0


def test_reserved_and_inflight_tokens_are_separate_series(store: MemoryStore) -> None:
    """Acceptance criterion 6: counted once each. One gauge carrying the sum
    would make double accounting invisible."""
    from control.store.cache import get_store

    s = get_store()
    s.reset()
    a = s.reserve("engine-0", 100, budget=500, ttl_s=10, now=0)
    assert a is not None
    s.advance_lease(a.id, IN_FLIGHT, now=1)
    s.reserve("engine-1", 60, budget=500, ttl_s=10, now=0)

    lines = _capacity_lines()
    assert 'orch_capacity_inflight_tokens{pod="engine-0"} 100' in lines
    assert 'orch_capacity_reserved_tokens{pod="engine-0"} 0' in lines
    assert 'orch_capacity_reserved_tokens{pod="engine-1"} 60' in lines
    assert 'orch_capacity_inflight_tokens{pod="engine-1"} 0' in lines
    s.reset()


def test_the_series_exist_even_with_no_leases() -> None:
    """A metric with no series is indistinguishable from a broken exporter."""
    from control.store.cache import get_store

    get_store().reset()
    lines = _capacity_lines()
    assert any("orch_capacity_lease_total{state=" in line for line in lines)
    assert any(line.startswith("orch_capacity_reserved_tokens{") for line in lines)
    assert any(line.startswith("orch_capacity_inflight_tokens{") for line in lines)


def test_the_inflight_gauge_does_not_fall_when_a_ttl_passes() -> None:
    """The gauge must agree with the rule: a slow generation is not a leak."""
    from control.store.cache import get_store

    s = get_store()
    s.reset()
    lease = s.reserve("engine-0", 100, budget=500, ttl_s=1, now=0)
    assert lease is not None
    s.advance_lease(lease.id, IN_FLIGHT, now=1)
    s.sweep_leases(now=10_000)
    assert 'orch_capacity_inflight_tokens{pod="engine-0"} 100' in _capacity_lines()
    s.reset()
