"""The per-tenant bucket must be one step, or it is not a cap.

Defect 6 gave each tenant its own budget. That fix is only half of one while
the bucket is read-then-write: the policy is right and the mechanism leaks.
"""

from __future__ import annotations

import threading

import pytest

from control.store.cache import BUCKET, MemoryStore, RedisStore


# ---- the real race, on the store the tests actually run ------------------

def test_concurrent_requests_cannot_both_pass_one_cap() -> None:
    """Five callers of one tenant against room for two.

    Repeated, because the race is probabilistic. This is the lease test's
    shape applied to the bucket, and for the same reason: every caller read
    the same balance and each was individually right.
    """
    capacity, cost, callers = 250, 100, 5          # room for exactly 2

    for round_no in range(20):
        s = MemoryStore()
        passed: list[bool] = []
        barrier = threading.Barrier(callers)
        lock = threading.Lock()

        def ask() -> None:
            barrier.wait()                         # maximise the overlap
            ok = s.try_take("interactive", cost, capacity, 0.0, 0.0)
            if ok:
                with lock:
                    passed.append(ok)

        threads = [threading.Thread(target=ask) for _ in range(callers)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert len(passed) == 2, f"round {round_no}: {len(passed)} passed a cap of 2"


def test_one_tenant_s_spending_does_not_touch_another_s() -> None:
    s = MemoryStore()
    assert s.try_take("batch", 100, 100, 0.0, 0.0) is True
    assert s.try_take("batch", 1, 100, 0.0, 0.0) is False      # batch is spent
    assert s.try_take("interactive", 100, 100, 0.0, 0.0) is True


def test_the_bucket_refills_at_the_rate_it_is_given() -> None:
    s = MemoryStore()
    assert s.try_take("t", 100, 100, 10.0, 0.0) is True        # empty at t=0
    assert s.try_take("t", 50, 100, 10.0, 1.0) is False        # 10 refilled
    assert s.try_take("t", 50, 100, 10.0, 5.0) is True         # 50 refilled
    # Refill never exceeds the capacity.
    assert s.try_take("t", 100, 100, 10.0, 10_000.0) is True


# ---- the Redis path: structure only, and that is stated -----------------

class _ScriptOnlyRedis:
    """A client that fails any non-atomic read-then-write of a bucket.

    There is no fakeredis or lupa in this environment, so the Lua **cannot be
    executed here**. This test therefore proves only that the bucket goes
    through a registered script rather than HGETALL followed by HSET — it
    does **not** prove the script is correct. The Lua is verified against a
    real Redis in P1, alongside the lease scripts, which are in the same
    position.
    """

    def __init__(self, result: int = 1) -> None:
        self.result = result
        self.registered: list[str] = []
        self.calls: list[tuple] = []

    def register_script(self, body: str):
        self.registered.append(body)

        def call(keys=None, args=None):
            self.calls.append((tuple(keys or ()), tuple(args or ())))
            return self.result

        return call

    def hgetall(self, *a, **k):                     # pragma: no cover
        raise AssertionError("the bucket read Redis outside a script")

    def hset(self, *a, **k):                        # pragma: no cover
        raise AssertionError("the bucket wrote Redis outside a script")


def _redis_store(client) -> RedisStore:
    store = RedisStore.__new__(RedisStore)          # no connection attempt
    store.redis = client
    return store


def test_the_redis_bucket_runs_as_one_script() -> None:
    client = _ScriptOnlyRedis(result=1)
    store = _redis_store(client)

    assert store.try_take("interactive", 100, 250, 4.0, 1234.0) is True
    assert len(client.registered) == 1
    keys, args = client.calls[0]
    assert keys == (BUCKET + "interactive",)
    assert args == (100, 250.0, 4.0, 1234.0)


def test_a_refusal_comes_back_as_a_refusal() -> None:
    store = _redis_store(_ScriptOnlyRedis(result=0))
    assert store.try_take("batch", 100, 50, 0.0, 0.0) is False


def test_the_script_is_registered_once_and_reused() -> None:
    client = _ScriptOnlyRedis()
    store = _redis_store(client)
    for _ in range(5):
        store.try_take("t", 1, 100, 1.0, 0.0)
    assert len(client.registered) == 1               # not re-registered per call
    assert len(client.calls) == 5


def test_the_lua_is_not_assembled_from_the_tenant_name() -> None:
    """The tenant arrives as a key, never spliced into the script body."""
    client = _ScriptOnlyRedis()
    store = _redis_store(client)
    store.try_take("'); redis.call('FLUSHALL'); --", 1, 100, 1.0, 0.0)
    assert "FLUSHALL" not in client.registered[0]
    assert client.calls[0][0] == (BUCKET + "'); redis.call('FLUSHALL'); --",)
