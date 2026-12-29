"""One slow worker: live work goes around it, and only background work is refused."""

from __future__ import annotations

import pytest

from control.gateway.admission import Gateway
from control.gateway.metrics import METRICS
from control.gateway.signals import Fleet, ReplicaSample, should_shed, slow_workers
from control.gateway.types import Request, Snapshot
from control.router.router import Router


class Stub:
    def __init__(self, id: str, **snap) -> None:
        self.id = id
        self.snap = {"tokens_in_flight": 0, "active_requests": 0, "queue_depth": 0, "waiting": 0,
                     "running": 0, "kv_free_ratio": 0.9} | snap

    def snapshot(self) -> Snapshot:
        return Snapshot(pod_id=self.id, age_s=0.0, **self.snap)


def req(tenant: str = "live", **kw) -> Request:
    return Request(**(dict(id="r", arrival_t=0.0, priority=0, prompt_tokens=100, max_new_tokens=8,
                           prefix_hash="p", timeout_s=30.0, tenant=tenant) | kw))


def fleet(slow_ttft: float) -> Fleet:
    def one(pod: str, ttft: float) -> ReplicaSample:
        return ReplicaSample(pod_id=pod, scraped_at=1.0, ttft_sum=ttft * 10, ttft_count=10,
                             kv_cache_usage=0.1, kv_capacity_tokens=30_000)
    return Fleet([one("w0", 0.1), one("w1", slow_ttft)], 1.0)


def test_the_slow_worker_is_named() -> None:
    assert slow_workers(fleet(1.0)) == {"w1"}
    assert slow_workers(fleet(0.2)) == set()


def test_a_slow_worker_is_not_a_full_fleet() -> None:
    assert should_shed(fleet(1.0), 10, reserving=True) is None


def test_live_work_avoids_it_even_when_it_holds_the_prefix() -> None:
    router = Router([Stub("w0"), Stub("w1")], [Stub("w0"), Stub("w1")])
    held = {"matched": {"w0": 0, "w1": 100}}
    assert router.place(req(**held)).decode.id == "w1", "the prefix decides when no worker is slow"
    assert router.place(req(**held, avoid={"w1"})).decode.id == "w0"


def test_it_is_still_used_when_no_other_worker_can_serve() -> None:
    pool = [Stub("w0", healthy=False), Stub("w1")]
    assert Router(pool, pool).place(req(avoid={"w1"})).decode.id == "w1"


@pytest.mark.parametrize("tenant,reason", [("live", None), ("batch-1", "p99_spread")])
def test_only_background_work_is_refused(monkeypatch, tenant, reason) -> None:
    METRICS.reset()
    monkeypatch.setattr(Gateway, "_publish_fleet", lambda self, now: fleet(1.0))
    monkeypatch.setattr(Gateway, "_watch_restarts", lambda self, fleet: None)
    from control.router.pools import FakeWorker

    pool = [FakeWorker("w0"), FakeWorker("w1")]
    resp = Gateway(Router(pool, pool)).handle(req(tenant))
    assert resp.reason == reason and (resp.status == 200) is (reason is None)


# --- queue depth is a scorer, under every policy that looks at load

@pytest.mark.parametrize("mode", ["kv", "least_loaded", "max"])
def test_waiting_requests_change_the_choice(monkeypatch, mode) -> None:
    monkeypatch.setenv("ORCH_ROUTING", mode)
    pool = [Stub("w0", queue_depth=6, waiting=6, tokens_in_flight=6, active_requests=6), Stub("w1")]
    picks = {Router(pool, pool).place(req(prefix_hash=None)).decode.id for _ in range(10)}
    assert picks == {"w1"}


def test_random_ignores_load(monkeypatch) -> None:
    monkeypatch.setenv("ORCH_ROUTING", "random")
    pool = [Stub("w0", queue_depth=6, waiting=6, tokens_in_flight=6, active_requests=6), Stub("w1")]
    router = Router(pool, pool)
    assert {router.place(req()).decode.id for _ in range(40)} == {"w0", "w1"}
