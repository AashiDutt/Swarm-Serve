from __future__ import annotations

import sys
import threading

from control.gateway.admission import Gateway
from control.gateway.signals import (
    Fleet,
    ReplicaSample,
    effective_deadline,
    estimate_total,
    place_score,
    queue_bound,
    score_load,
    should_shed,
)
from control.router.pools import FakeWorker, parse_vllm_metrics
from control.router.router import Router
from control.gateway.types import Request
from control.store.cache import MemoryStore, get_store

TEXT = """
# TYPE vllm:num_requests_running gauge
vllm:num_requests_running{model_name="lab"} 3
# TYPE vllm:num_requests_waiting gauge
vllm:num_requests_waiting{model_name="lab"} 2
# TYPE vllm:num_requests_waiting_by_reason gauge
vllm:num_requests_waiting_by_reason{reason="capacity"} 2
# TYPE vllm:kv_cache_usage_perc gauge
vllm:kv_cache_usage_perc{model_name="lab"} 0.4
# TYPE vllm:prefix_cache_queries_total counter
vllm:prefix_cache_queries_total{model_name="lab"} 100
# TYPE vllm:prefix_cache_hits_total counter
vllm:prefix_cache_hits_total{model_name="lab"} 40
# TYPE vllm:request_queue_time_seconds histogram
vllm:request_queue_time_seconds_sum 1.5
vllm:request_queue_time_seconds_count 3
# TYPE vllm:time_to_first_token_seconds histogram
vllm:time_to_first_token_seconds_sum 0.6
vllm:time_to_first_token_seconds_count 3
"""


def _req(**kw) -> Request:
    base = dict(
        id="s0",
        arrival_t=0.0,
        priority=1,
        prompt_tokens=32,
        max_new_tokens=8,
        prefix_hash="p",
        timeout_s=30.0,
        tenant="lab",
    )
    base.update(kw)
    return Request(**base)


def _fleet(*usages: float, waiting: float = 0, age: float = 0, now: float = 100.0) -> Fleet:
    replicas = [
        ReplicaSample(
            pod_id=f"r{i}",
            scraped_at=now - age,
            running=0,
            waiting=waiting,
            kv_cache_usage=usage,
            # A replica that reports usage but not capacity is blind to the
            # gateway, so these fixtures must model a measured pool.
            kv_capacity_tokens=16384,
        )
        for i, usage in enumerate(usages)
    ]
    return Fleet(replicas=replicas, now=now)


def test_parse_keeps_the_eight_scraped_lines() -> None:
    parsed = parse_vllm_metrics(TEXT)
    assert parsed["running"] == 3
    assert parsed["waiting"] == 2
    assert parsed["waiting_by_reason"] == 2
    assert parsed["kv_cache_usage"] == 0.4
    assert parsed["prefix_queries"] == 100
    assert parsed["prefix_hits"] == 40
    assert parsed["queue_time_sum"] == 1.5
    assert parsed["queue_time_count"] == 3
    assert parsed["ttft_sum"] == 0.6
    assert parsed["ttft_count"] == 3


def test_should_shed_matches_the_slide_rules() -> None:
    assert should_shed(_fleet(0.1, age=9), 10) == "no_signal"
    assert should_shed(_fleet(0.95), 10) == "kv_pressure"
    assert should_shed(_fleet(0.1, waiting=20), 10) == "queue_depth"
    tight = Fleet(
        replicas=[
            ReplicaSample(
                pod_id="r0", scraped_at=100, kv_cache_usage=0.0, kv_capacity_tokens=100
            )
        ],
        now=100,
    )
    assert should_shed(tight, 101) == "no_headroom"

    # Usage without a measured pool size is not a headroom figure, it is an
    # absence of one. The control plane says so rather than guessing.
    blind = Fleet(
        replicas=[ReplicaSample(pod_id="r0", scraped_at=100, kv_cache_usage=0.1)],
        now=100,
    )
    assert should_shed(blind, 10) == "no_signal"

    # But one silent replica must not take the fleet down.
    partial = Fleet(
        replicas=[
            ReplicaSample(pod_id="r0", scraped_at=100, kv_cache_usage=0.1),
            ReplicaSample(
                pod_id="r1", scraped_at=100, kv_cache_usage=0.1, kv_capacity_tokens=16384
            ),
        ],
        now=100,
    )
    assert should_shed(partial, 10) is None
    healthy = _fleet(0.2)
    assert should_shed(healthy, 10) is None
    assert estimate_total(healthy, 100, 200) > 0


def test_queue_pops_earliest_deadline_and_ages() -> None:
    store = MemoryStore()
    store.push_queue({"request_id": "late", "deadline": 50, "enqueued_at": 0})
    store.push_queue({"request_id": "soon", "deadline": 10, "enqueued_at": 0})
    store.push_queue({"request_id": "aged", "deadline": 40, "enqueued_at": 0})
    assert effective_deadline(40, now=30, enqueued_at=0, gain=1) == 10
    first = store.pop_next(0)
    assert first is not None and first["request_id"] == "soon"
    aged = store.pop_next(35)
    assert aged is not None and aged["request_id"] == "aged"


def test_error_log_records_admission_codes() -> None:
    worker = FakeWorker("p0", kv_capacity=1000)
    worker._kv_by_req["warm"] = 960
    gw = Gateway(Router([worker], [worker]), tokens_per_min=100_000)
    resp = gw.handle(_req())
    assert resp.status == 503
    assert resp.reason == "kv_pressure"
    assert resp.headers["Retry-After"] == "5"
    errors = get_store().recent_errors()
    assert errors[0]["reason"] == "kv_pressure"
    assert errors[0]["status"] == 503
    fleet = get_store().fleet()
    assert fleet.replicas and fleet.replicas[0].kv_cache_usage is not None
    assert fleet.kv_usage_max > 0.9


def test_deadline_refusal_names_the_estimate() -> None:
    worker = FakeWorker("p0")
    gw = Gateway(Router([worker], [worker]), tokens_per_min=100_000)
    resp = gw.handle(_req(prompt_tokens=100, max_new_tokens=100, timeout_s=0.01))
    assert resp.status == 429
    assert resp.reason == "deadline_unmeetable"
    assert "estimate_s" in resp.body["error"]


def test_place_score_trades_prefix_against_load() -> None:
    light = place_score(matched=18_000, prompt=20_000, load=score_load(1, 1, 0.1))
    heavy = place_score(matched=0, prompt=20_000, load=score_load(40, 8, 0.9))
    assert light > heavy
    assert queue_bound(50, budget_s=1, floor=1) == 50


def test_queue_reads_while_other_threads_write():
    """Run 22 lost one call here: a thread copied the queue while another changed it."""
    store = MemoryStore()
    for i in range(200):
        store.push_queue({"request_id": f"old-{i}", "deadline": 1e9, "enqueued_at": 0})
    stop, errors = threading.Event(), []

    def write(name):
        i = 0
        while not stop.is_set():
            store.push_queue({"request_id": f"{name}-{i}", "deadline": 1e9, "enqueued_at": 0})
            store.drop_queue(f"{name}-{i}")
            i += 1

    def read(call):
        try:
            for _ in range(400):
                call()
        except RuntimeError as exc:
            errors.append(exc)

    writers = [threading.Thread(target=write, args=(n,), daemon=True) for n in ("a", "b")]
    readers = [threading.Thread(target=read, args=(call,), daemon=True)
               for call in (store.queue_items, lambda: store.pop_next(0) and None)]
    before = sys.getswitchinterval()
    sys.setswitchinterval(1e-6)  # change threads often, so the error shows quickly
    try:
        for t in writers + readers:
            t.start()
        for t in readers:
            t.join(30)
    finally:
        stop.set()
        sys.setswitchinterval(before)
    assert not errors
    assert not any(t.is_alive() for t in readers)


def test_two_threads_never_pop_the_same_request():
    store = MemoryStore()
    for i in range(400):
        store.push_queue({"request_id": str(i), "deadline": 1e9, "enqueued_at": 0})
    got = []

    def pop():
        while (item := store.pop_next(0)) is not None:
            got.append(item["request_id"])

    threads = [threading.Thread(target=pop) for _ in range(4)]
    before = sys.getswitchinterval()
    sys.setswitchinterval(1e-6)
    try:
        for t in threads:
            t.start()
        for t in threads:
            t.join(30)
    finally:
        sys.setswitchinterval(before)
    assert sorted(got, key=int) == [str(i) for i in range(400)]
