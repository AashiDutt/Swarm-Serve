"""The gateway must serve again when a bad moment is over. `benchmarks.rules`
found each of these: the refusals outlived the condition."""

from __future__ import annotations

import time

import pytest

from control.gateway.metrics import METRICS
from control.gateway.signals import Fleet, ReplicaSample, estimate_total, should_shed
from control.router.pools import VLLMWorker


def sample(at: float, **kw) -> ReplicaSample:
    base = dict(pod_id="w0", scraped_at=at, kv_cache_usage=0.1, kv_capacity_tokens=30_000)
    return ReplicaSample(**(base | kw))


def test_an_old_overload_does_not_count_against_a_new_request() -> None:
    after = sample(2.0, queue_time_sum=7_700.0, queue_time_count=100)
    assert estimate_total(Fleet([after], 2.0), 100, 8) < 1.0


def test_the_wait_is_that_of_the_last_interval() -> None:
    before = sample(1.0, queue_time_sum=7_700.0, queue_time_count=100)
    now = sample(2.0, waiting=3, queue_time_sum=7_702.0, queue_time_count=104).carry_from(before)
    assert Fleet([now], 2.0).queue_wait_s == pytest.approx(0.5)
    again = ReplicaSample.from_dict(now.to_dict())          # the Redis path
    assert Fleet([again], 2.0).queue_wait_s == pytest.approx(0.5)


def test_a_restarted_engine_gives_no_negative_wait() -> None:
    old = sample(1.0, ttft_count=50, queue_time_sum=90.0, queue_time_count=50)
    new = sample(2.0, waiting=1, ttft_count=2, queue_time_sum=1.0, queue_time_count=2).carry_from(old)
    assert Fleet([new], 2.0).queue_wait_s == pytest.approx(0.5)


def test_a_new_gateway_does_not_read_history_as_a_slow_worker() -> None:
    fast = sample(1.0, ttft_sum=5.0, ttft_count=100).carry_from(None)
    slow = sample(1.0, pod_id="w1", ttft_sum=90.0, ttft_count=100).carry_from(None)
    assert should_shed(Fleet([fast, slow], 1.0), 10, reserving=True) is None


def test_a_frozen_worker_is_waited_for_once(monkeypatch) -> None:
    METRICS.reset()
    calls = []

    def hang(self, path, timeout_s=None):
        calls.append(path)
        time.sleep(1.1)
        raise TimeoutError

    monkeypatch.setattr(VLLMWorker, "_get", hang)
    worker = VLLMWorker("frozen-worker", "http://127.0.0.1:9")
    assert [worker.snapshot().healthy for _ in range(5)] == [False] * 5
    assert len(calls) == 1


def test_a_dead_worker_is_asked_every_time(monkeypatch) -> None:
    calls = []

    def refuse(self, path, timeout_s=None):
        calls.append(path)
        raise ConnectionRefusedError

    monkeypatch.setattr(VLLMWorker, "_get", refuse)
    worker = VLLMWorker("dead-worker", "http://127.0.0.1:9")
    for _ in range(3):
        worker.snapshot()
    assert len(calls) == 3, "a restart must be noticed at once"
