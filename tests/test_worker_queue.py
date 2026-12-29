"""Step 5: a queue that holds requests back, in an order we chose."""

from __future__ import annotations

import threading
import time

import pytest

from control.gateway.metrics import METRICS
from control.gateway.signals import BATCH_PENALTY_S, queue_key
from control.gateway.workerqueue import QueueSet, Ramp, WorkerQueue, _Item


def _item(rid: str, tenant: str, deadline: float, enqueued_at: float = 0.0) -> _Item:
    return _Item(request_id=rid, tenant=tenant, deadline=deadline, enqueued_at=enqueued_at)


# ------------------------------------------------------------- the ordering

def test_earliest_deadline_runs_first():
    q = WorkerQueue("w0", seats=1)
    assert q.key(_item("soon", "interactive", 10), 0) < q.key(
        _item("late", "interactive", 50), 0
    )


def test_a_live_user_beats_batch_work_of_the_same_deadline():
    """The optimizer runs as batch so it cannot starve an agent turn."""
    q = WorkerQueue("w0", seats=1)
    assert q.key(_item("live", "interactive", 30), 0) < q.key(
        _item("opt", "batch", 30), 0
    )


def test_batch_is_delayed_and_not_starved():
    """Aging moves both at one second per second, so waiting catches up."""
    q = WorkerQueue("w0", seats=1)
    live = _item("live", "interactive", 30, enqueued_at=0.0)
    old_batch = _item("opt", "batch", 30, enqueued_at=-BATCH_PENALTY_S - 1)
    assert q.key(old_batch, 0) < q.key(live, 0)


def test_the_store_and_the_queue_share_one_rule():
    q = WorkerQueue("w0", seats=1)
    item = _item("x", "batch", 30, enqueued_at=1.0)
    assert q.key(item, 5.0) == queue_key(
        deadline=30, now=5.0, enqueued_at=1.0, tenant="batch"
    )


# ----------------------------------------------------------------- the wait

def test_a_free_seat_is_taken_at_once():
    q = WorkerQueue("w0", seats=2)
    assert q.acquire(request_id="a", tenant="interactive", timeout_s=5) is None
    assert q.held == 1
    q.release()
    assert q.held == 0


def test_a_full_worker_makes_the_next_request_wait():
    q = WorkerQueue("w0", seats=1)
    assert q.acquire(request_id="a", tenant="interactive", timeout_s=5) is None

    out: list[str | None] = []

    def second() -> None:
        out.append(q.acquire(request_id="b", tenant="interactive", timeout_s=5))

    t = threading.Thread(target=second)
    t.start()
    # Give it long enough to have been admitted had there been a seat.
    time.sleep(0.2)
    assert out == []
    assert q.depth == 1

    q.release()
    t.join(timeout=5)
    assert out == [None]


def test_waiting_past_the_deadline_is_refused_not_bounced():
    """A bounce back to Place would lose the prefix and hide the wait."""
    q = WorkerQueue("w0", seats=1)
    q.acquire(request_id="a", tenant="interactive", timeout_s=5)
    assert q.acquire(request_id="b", tenant="interactive", timeout_s=0.15) == "timeout_queue"
    assert q.expired_total == 1
    # No seat was taken by the refused request.
    assert q.held == 1


def test_an_expired_request_leaves_the_queue():
    q = WorkerQueue("w0", seats=1)
    q.acquire(request_id="a", tenant="interactive", timeout_s=5)
    q.acquire(request_id="b", tenant="interactive", timeout_s=0.1)
    assert q.depth == 0


def test_the_live_user_is_let_through_first():
    q = WorkerQueue("w0", seats=1)
    q.acquire(request_id="held", tenant="interactive", timeout_s=5)

    order: list[str] = []
    ready = threading.Barrier(3)

    def run(rid: str, tenant: str) -> None:
        ready.wait(timeout=5)
        if q.acquire(request_id=rid, tenant=tenant, timeout_s=5) is None:
            order.append(rid)
            time.sleep(0.05)
            q.release()

    threads = [
        threading.Thread(target=run, args=("batch-job", "batch")),
        threading.Thread(target=run, args=("live-turn", "interactive")),
    ]
    for t in threads:
        t.start()
    ready.wait(timeout=5)
    # Both are queued before the seat frees.
    time.sleep(0.2)
    q.release()
    for t in threads:
        t.join(timeout=5)

    assert order == ["live-turn", "batch-job"]


def test_seats_are_never_oversubscribed():
    q = WorkerQueue("w0", seats=3)
    peak = 0
    lock = threading.Lock()
    live = 0

    def run(i: int) -> None:
        nonlocal live, peak
        if q.acquire(request_id=f"r{i}", tenant="interactive", timeout_s=5) is not None:
            return
        with lock:
            live += 1
            peak = max(peak, live)
        time.sleep(0.02)
        with lock:
            live -= 1
        q.release()

    threads = [threading.Thread(target=run, args=(i,)) for i in range(12)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10)
    assert peak <= 3


# ------------------------------------------------------------- the metrics

def test_each_worker_gets_its_own_queue():
    qs = QueueSet(seats=2)
    a, b = qs.for_worker("w0"), qs.for_worker("w1")
    assert a is not b
    assert qs.for_worker("w0") is a
    assert {q.worker_id for q in qs.items()} == {"w0", "w1"}


def test_our_queue_is_reported_apart_from_the_engines():
    METRICS.reset()
    qs = QueueSet(seats=1)
    q = qs.for_worker("w0")
    q.acquire(request_id="a", tenant="interactive", timeout_s=5)
    q.acquire(request_id="b", tenant="interactive", timeout_s=0.1)
    METRICS.observe_queues(qs)
    text = METRICS.render()
    assert 'orch_gateway_queue_seats_held{pod="w0"} 1' in text
    assert 'orch_gateway_queue_admitted_total{pod="w0"} 1' in text
    assert 'orch_gateway_queue_expired_total{pod="w0"} 1' in text
    METRICS.reset()


# --------------------------------------------- the gateway actually uses it

def test_the_gateway_refuses_with_timeout_queue_when_the_seat_never_frees():
    """End to end: a full worker, a short deadline, a 503 that says why."""
    from control.gateway.admission import Gateway
    from control.gateway.types import Request
    from control.router.pools import FakeWorker
    from control.router.router import Router
    from control.store.cache import reset_store

    reset_store()
    METRICS.reset()

    class SlowWorker(FakeWorker):
        def enqueue(self, req, phase="both"):
            time.sleep(0.6)
            return super().enqueue(req, phase=phase)

    worker = SlowWorker("w0", kv_capacity=1_000_000)
    gw = Gateway(Router([worker], [worker]), tokens_per_min=10_000_000, seats=1)

    def _req(rid: str, timeout_s: float) -> Request:
        return Request(
            id=rid,
            arrival_t=0.0,
            priority=1,
            prompt_tokens=10,
            max_new_tokens=10,
            prefix_hash=None,
            timeout_s=timeout_s,
            tenant="interactive",
        )

    results: dict[str, int] = {}

    def run(rid: str, timeout_s: float) -> None:
        results[rid] = gw.handle(_req(rid, timeout_s)).status

    first = threading.Thread(target=run, args=("slow", 30.0))
    first.start()
    time.sleep(0.15)
    run("impatient", 0.2)
    first.join(timeout=10)

    assert results["slow"] == 200
    assert results["impatient"] == 503
    assert METRICS.shed_total.get(("timeout_queue", 503), 0) == 1

    METRICS.reset()
    reset_store()


# --- why a request waits


def _wait(q: WorkerQueue, waited: dict, *, name: str = "r", timeout_s: float = 0.4, **kw):
    return q.acquire(request_id=name, tenant="live", timeout_s=timeout_s, waited=waited, **kw)


def test_the_wait_names_what_was_missing() -> None:
    q, waited = WorkerQueue("w0", seats=1), {}
    assert _wait(q, {}) is None
    assert _wait(q, waited) == "timeout_queue"
    assert set(waited) == {"seat"} and 0.3 < waited["seat"] < 0.6

    q, waited = WorkerQueue("w0", seats=1), {}
    assert _wait(q, waited, try_take=lambda: None, short_of=lambda: "prefill") == "timeout_queue"
    assert set(waited) == {"prefill"}
    assert abs(sum(q.waited_on.values()) - q.waited_on["prefill"]) < 1e-9


def test_a_request_behind_a_large_one_says_so() -> None:
    q, head, second = WorkerQueue("w0", seats=2), {}, {}
    big = threading.Thread(target=_wait, args=(q, head), kwargs={"name": "a", "try_take": lambda: None})
    big.start()
    time.sleep(0.05)
    # A later deadline, so it stays behind the large one until that expires.
    assert _wait(q, second, name="b", timeout_s=2.0) is None
    big.join()
    assert set(head) == {"kv"} and set(second) == {"behind"}


# --- slow start


def _ramp(seats: int = 32) -> Ramp:
    ramp = Ramp(seats)
    ramp.start(0.0)
    return ramp


def test_seats_open_step_by_step() -> None:
    ramp, seen = _ramp(), []
    for second in range(40):
        for _ in range(4):
            ramp.note(float(second), ok=True)
        seen.append(ramp.limit)
    assert list(dict.fromkeys(seen)) == [4, 8, 16, 24, 32]
    assert not ramp.active and seen.index(32) == 20


def test_an_idle_worker_and_a_new_one_are_not_ramped() -> None:
    assert WorkerQueue("w0", 32).limit == 32
    ramp = _ramp()
    ramp.note(100.0, ok=True)               # one answer is no evidence
    assert ramp.limit == 4


def test_an_error_goes_back_and_slow_answers_hold_for_a_time() -> None:
    ramp = _ramp()
    for t in (1, 2, 3, 6):
        ramp.note(float(t), ok=True)
    assert ramp.limit == 8
    ramp.note(7.0, ok=False)
    assert ramp.limit == 4
    seen = {}
    for t in range(8, 40):
        ramp.note(float(t), ok=True, slow=True)
        seen.setdefault(ramp.limit, t)
    assert seen[8] - 7 >= 20                # held, and not for ever


def test_small_seat_counts_have_a_legal_ramp() -> None:
    assert Ramp(1).steps == [1] and Ramp(8).steps == [4, 8]
    ramp = _ramp(1)
    assert not ramp.active and ramp.limit == 1


def test_a_slow_start_holds_seats_back_and_says_why() -> None:
    q, waited = WorkerQueue("w0", seats=32), {}
    q.slow_start()
    for i in range(4):
        assert _wait(q, {}, name=str(i)) is None
    assert q.busy_ramp
    assert _wait(q, waited) == "timeout_queue" and set(waited) == {"ramp"}
