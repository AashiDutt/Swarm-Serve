"""The core of the gateway: reservations, queue order, prefixes, cancellation.

Each test drives the real gateway over HTTP against stub engines, unless the
piece under test has no network in it.
"""

from __future__ import annotations

import json
import socket
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from http.server import ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "cluster" / "scripts"))

import fake_vllm  # noqa: E402

from control.gateway.admission import Gateway  # noqa: E402
from control.gateway.metrics import METRICS  # noqa: E402
from control.gateway.reserve import GPU, Ledger, OutputEstimator, SLOGate  # noqa: E402
from control.gateway.serve import Handler  # noqa: E402
from control.gateway.workerqueue import WorkerQueue  # noqa: E402
from control.router.overflow import Overflow  # noqa: E402
from control.router.pools import VLLMWorker  # noqa: E402
from control.router.prefix_index import PrefixIndex, chain_of  # noqa: E402
from control.router.router import Router  # noqa: E402
from control.store.cache import get_store, reset_store  # noqa: E402

TOOL = {"type": "function", "function": {"name": "run_tests", "parameters": {"type": "object"}}}


def _port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


@pytest.fixture
def start():
    """start(workers=…, seats=…, pool=…, itl=…) -> (url, gateway, engines)."""
    servers = []
    reset_store()
    METRICS.reset()

    def make(workers=1, seats=4, pool=40_000, itl=0.001, oracle=None):
        engines, ports = [], []
        for _ in range(workers):
            port = _port()
            server = fake_vllm.serve(port=port, seats=seats, kv_pool_tokens=pool,
                                     prefill_ms_per_1k=5.0, inter_token_s=itl, oracle=oracle)
            threading.Thread(target=server.serve_forever, daemon=True).start()
            servers.append(server)
            engines.append(server.engine)
            ports.append(port)
        nodes = [VLLMWorker(f"w{i}", f"http://127.0.0.1:{p}", model="stub")
                 for i, p in enumerate(ports)]
        gateway = Gateway(Router(nodes, nodes), tokens_per_min=50_000_000, seats=seats)
        handler = type("H", (Handler,), {"overflow": Overflow(local=gateway), "metrics": METRICS,
                                         "gateway": gateway})
        front = ThreadingHTTPServer(("127.0.0.1", _port()), handler)
        threading.Thread(target=front.serve_forever, daemon=True).start()
        servers.append(front)
        return f"http://127.0.0.1:{front.server_port}/v1/chat/completions", gateway, engines

    yield make
    for server in reversed(servers):
        server.shutdown()
        server.server_close()
    METRICS.reset()
    reset_store()


def _body(text="hello", **extra) -> dict:
    return {"model": "text", "tenant": "t", "max_tokens": 64, "timeout_s": 20,
            "messages": [{"role": "user", "content": text}], **extra}


def _held(*workers: str) -> int:
    store = get_store()
    return sum(sum(store.held_tokens(w).values()) for w in (*workers, GPU))


def _until(test, seconds=5.0) -> bool:
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if test():
            return True
        time.sleep(0.02)
    return False


def _dispatched() -> int:
    return sum(METRICS.dispatch_total.values())


# ------------------------------------------------------------- reservations

def test_a_reservation_is_all_or_nothing_under_a_race(monkeypatch):
    """Many threads, one pool. The sum of what was granted never passes it."""
    reset_store()
    monkeypatch.setenv("ORCH_PREFILL_TOKENS_PER_S", "1000000")
    sample = SimpleNamespace(kv_capacity_tokens=10_000, kv_cache_usage=0.0)
    monkeypatch.setattr(type(get_store()), "get_replica", lambda self, wid: sample)
    ledger = Ledger(8192)
    with ThreadPoolExecutor(32) as pool:
        grants = [g for g in pool.map(lambda _: ledger.take("w", 1_000, 10), range(64)) if g]
    assert len(grants) == 9                       # 90% of 10,000 tokens
    # A refused request left nothing behind on the shared GPU either.
    assert _held() == 9 * 10
    for grant in grants:
        grant.release()
        grant.release()                           # twice is safe
    assert _held("w") == 0
    reset_store()


def test_two_workers_share_one_prefill_budget(monkeypatch):
    """The chip is one. Each worker having room is not enough."""
    reset_store()
    monkeypatch.setenv("ORCH_PREFILL_TOKENS_PER_S", "5000")       # budget 10,000
    ledger = Ledger(8192)
    first = ledger.take("w0", 100, 7_000)
    assert first is not None
    assert ledger.take("w1", 100, 7_000) is None
    first.prefill_done()                          # first token: the budget is free
    assert ledger.take("w1", 100, 7_000) is not None
    reset_store()


def test_a_full_pool_makes_requests_wait_and_not_fail(start):
    """Six requests, room for two. All are served and none is preempted."""
    url, _, (engine,) = start(seats=8, pool=3_000, itl=0.005)
    text = "x" * 4_000
    with ThreadPoolExecutor(6) as pool:
        rows = list(pool.map(lambda i: httpx.post(url, json=_body(f"{i} {text}"), timeout=30),
                             range(6)))
    assert [r.status_code for r in rows] == [200] * 6
    assert engine.preemptions == 0
    assert _held("w0") == 0


def test_capacity_comes_back_after_every_kind_of_ending(start, monkeypatch):
    url, gateway, (engine,) = start()
    assert httpx.post(url, json=_body()).status_code == 200                      # served
    assert httpx.post(url, json=_body(timeout_s=0.0001)).status_code != 200      # refused
    monkeypatch.setattr(VLLMWorker, "complete", _raises, raising=False)
    httpx.post(url, json=_body(), timeout=20)                                    # engine broke
    assert _until(lambda: _held("w0") == 0)
    assert gateway.queues.for_worker("w0").held == 0


def _raises(self, *args, **kwargs):
    raise ConnectionError("engine gone")


def test_adaptive_reservation_learns_and_max_does_not():
    req = SimpleNamespace(max_new_tokens=1024, identity=SimpleNamespace(role="coder", task="qa"))
    other = SimpleNamespace(max_new_tokens=1024, identity=SimpleNamespace(role="coder", task="bug"))
    adaptive, fixed = OutputEstimator("adaptive"), OutputEstimator("max")
    for i in range(20):
        assert adaptive.reserve(req) == 1024      # too little evidence yet
        adaptive.observe(req, 100)
        fixed.observe(req, 100)
    assert adaptive.reserve(req) == 120           # p95 of 100, plus a fifth
    assert adaptive.reserve(other) == 1024        # another kind of work learns alone
    assert fixed.reserve(req) == 1024


def test_a_large_maximum_does_not_lock_the_gateway_out(start, monkeypatch):
    """Found in rehearsal. Every request allowed 1,024 tokens, which at this
    speed is past the deadline. All were refused, so none was ever measured."""
    from control.gateway import signals

    url, _, (engine,) = start(itl=0.005)
    monkeypatch.setattr(signals.Fleet, "inter_token_s", 0.06, raising=False)
    rows = [httpx.post(url, json=_body(f"{i}", max_tokens=1024, timeout_s=10)) for i in range(25)]
    assert {r.status_code for r in rows} == {200}


def test_an_invalid_request_reaches_no_engine(start):
    url, _, (engine,) = start()
    for body in (
        _body(messages=[]), _body(max_tokens=100_000), _body("x" * 60_000),
        _body(max_tokens=-1), {"model": "text"},
    ):
        resp = httpx.post(url, json=body)
        assert 400 <= resp.status_code < 500, (body.keys(), resp.status_code)
    assert httpx.post(url, content=b"not json").status_code == 400
    assert _dispatched() == 0 and not engine.ttft


# -------------------------------------------------------------- queue order

def _order(discipline: str) -> list[str]:
    queue = WorkerQueue("w", 1, discipline=discipline)
    assert queue.acquire(request_id="first", tenant="live", timeout_s=9) is None
    served: list[str] = []

    def wait(name: str, tenant: str) -> None:
        if queue.acquire(request_id=name, tenant=tenant, timeout_s=9) is None:
            served.append(name)
            queue.release()

    threads = []
    for name, tenant in (("background", "batch-4"), ("live", "swarm-0")):
        threads.append(threading.Thread(target=wait, args=(name, tenant)))
        threads[-1].start()
        assert _until(lambda n=len(threads): queue.depth == n)
    queue.release()
    for thread in threads:
        thread.join(5)
    return served


def test_priority_serves_live_users_first_and_fifo_does_not():
    assert _order("priority") == ["live", "background"]
    assert _order("fifo") == ["background", "live"]


def test_work_that_can_no_longer_finish_in_time_is_not_dispatched():
    queue = WorkerQueue("w", 1)
    assert queue.acquire(request_id="a", tenant="t", timeout_s=9) is None
    began = time.monotonic()
    got = queue.acquire(request_id="b", tenant="t", timeout_s=1.0, service_s=0.7)
    assert got == "timeout_queue"
    assert time.monotonic() - began < 0.9         # refused before the deadline itself


def test_the_latency_gate_needs_evidence_and_has_hysteresis():
    gate = SLOGate(1.0)
    for _ in range(29):
        gate.observe(5.0, 0.0)
    assert not gate.refuses(0.0)                  # 29 samples prove nothing
    gate.observe(5.0, 0.0)
    assert gate.refuses(0.0)
    for _ in range(40):
        gate.observe(0.9, 61.0)
    assert gate.refuses(61.0)                     # under the target, but not by enough
    for _ in range(40):
        gate.observe(0.5, 122.0)
    assert not gate.refuses(122.0)
    assert not SLOGate(0.0).refuses(0.0)


# ----------------------------------------------------------------- prefixes

def test_every_turn_of_a_conversation_extends_the_same_chain():
    index = PrefixIndex(block=4)
    first, second = list(range(10)), list(range(10)) + [90, 91, 92]
    index.record("w", chain_of(first, "t", 4), 1000)
    assert index.expected("w", chain_of(second, "t", 4)) == 8
    assert index.expected("w", chain_of(second, "other tenant", 4)) == 0
    assert index.expected("w", chain_of([7, *first], "t", 4)) == 0       # shifted: shares nothing


def test_a_ghost_is_counted_and_forgotten():
    index = PrefixIndex(block=4)
    chain = chain_of(range(40), "t", 4)
    index.record("w", chain, 1000)
    assert index.verify("w", chain, expected=40, actual=36, now=0) == 0   # one block of slack
    assert index.verify("w", chain, expected=40, actual=8, now=0) == 32
    assert index.expected("w", chain) == 8


def test_a_restart_clears_a_workers_records():
    index = PrefixIndex(block=4)
    chain = chain_of(range(40), "t", 4)
    index.observe_process("w", started=100.0, counter=50)
    index.record("w", chain, 1000)
    assert not index.observe_process("w", started=100.0, counter=60)
    assert not index.observe_process("w", started=None, counter=0, healthy=False)   # just down
    assert index.expected("w", chain) == 40
    assert index.observe_process("w", started=200.0, counter=1)
    assert index.expected("w", chain) == 0


def test_a_second_turn_goes_back_to_the_worker_that_has_the_prefix(start):
    url, _, engines = start(workers=2)
    text = " ".join(f"word{i}" for i in range(1500))
    history = [{"role": "user", "content": text}]
    httpx.post(url, json=_body(messages=history))
    where = [len(e.ttft) for e in engines]
    for turn in range(3):
        history = [*history, {"role": "assistant", "content": "ok"},
                   {"role": "user", "content": f"go on {turn}"}]
        httpx.post(url, json=_body(messages=history))
    home = where.index(1)
    assert len(engines[home].ttft) == 4 and not engines[1 - home].ttft
    assert engines[home].prefix_hits > 3 * 2_000


@pytest.mark.parametrize("switch, seats", [("on", 4), ("off", 32)])
def test_a_worker_that_came_back_starts_slowly(start, monkeypatch, switch, seats):
    monkeypatch.setenv("ORCH_SLOW_START", switch)
    url, gateway, engines = start(workers=2, seats=32)
    assert httpx.post(url, json=_body()).status_code == 200
    queue = gateway.queues.for_worker("w0")
    gateway.prefixes.observe_process("w0", started=1.0, counter=5000)     # an older process
    assert httpx.post(url, json=_body()).status_code == 200
    assert queue.limit == seats and gateway.queues.for_worker("w1").limit == 32
    if switch == "off":
        return
    # Its few seats are taken: new work goes to the other worker.
    for i in range(4):
        assert queue.acquire(request_id=str(i), tenant="t", timeout_s=1) is None
    seen = METRICS.dispatch_total.copy()
    for i in range(6):
        assert httpx.post(url, json=_body(f"{i} new text")).status_code == 200
    new = {pod: n - seen.get((pod, r), 0) for (pod, r), n in METRICS.dispatch_total.items()}
    assert new.get("w0", 0) == 0 and new["w1"] == 6
    assert 'orch_gateway_queue_seats{pod="w0"} 4' in httpx.get(url.split("/v1")[0] + "/metrics").text


# ---------------------------------------------------------------- streaming

def test_a_streamed_tool_call_arrives_whole(start):
    from app.harness.agent import TOOLS, assemble
    from app.tasks.dataset import load_tasks

    task = next(t for t in load_tasks() if t.breaks)
    url, _, _ = start(oracle=1.0)
    pieces = []
    body = _body(stream=True, tools=TOOLS, messages=[
        {"role": "system", "content": "s"}, {"role": "user", "content": task.prompt}])
    with httpx.stream("POST", url, json=body, timeout=20) as resp:
        for line in resp.iter_lines():
            if line.startswith("data: {"):
                for choice in json.loads(line[6:]).get("choices") or []:
                    pieces += (choice.get("delta") or {}).get("tool_calls") or []
    message, ok = assemble("", pieces)
    assert ok
    call = message["tool_calls"][0]["function"]
    assert call["name"] == "read_file"
    assert json.loads(call["arguments"]) == {"path": task.files[0]}


def test_a_client_that_leaves_stops_the_engine(start):
    url, _, (engine,) = start(itl=0.02)
    body = _body("Count from 1 to 900", stream=True, max_tokens=900, timeout_s=60)
    with httpx.stream("POST", url, json=body, timeout=20) as resp:
        next(resp.iter_lines())
        assert _until(lambda: engine.running == 1)
    assert _until(lambda: engine.running == 0, 3)
    assert engine.aborted == 1 and engine.generation_tokens < 300
    assert _until(lambda: _held("w0") == 0)
    assert _until(lambda: METRICS.cancelled_total["engine"] == 1)


def test_a_client_that_leaves_the_queue_never_reaches_the_engine(start):
    url, gateway, (engine,) = start(seats=1, itl=0.01)
    long = _body("Count from 1 to 200", max_tokens=200, timeout_s=60)
    with ThreadPoolExecutor(1) as pool:
        busy = pool.submit(httpx.post, url, json=long, timeout=30)
        assert _until(lambda: engine.running == 1)
        with pytest.raises(httpx.ReadTimeout):
            httpx.post(url, json=_body(stream=True, timeout_s=60), timeout=0.4)
        assert _until(lambda: gateway.queues.for_worker("w0").depth == 0, 2)
        assert busy.result().status_code == 200
    assert _dispatched() == 1
    assert METRICS.cancelled_total["queue"] == 1


def test_an_engine_that_dies_mid_answer_is_an_error_and_not_a_short_answer(start, monkeypatch):
    url, _, _ = start(itl=0.01)
    real, sent = fake_vllm.Handler._event, []

    def dies(self, choice):
        sent.append(1)
        if len(sent) > 3:
            self.connection.shutdown(socket.SHUT_RDWR)
            raise BrokenPipeError
        real(self, choice)

    monkeypatch.setattr(fake_vllm.Handler, "_event", dies)
    with httpx.stream("POST", url, json=_body(stream=True), timeout=20) as resp:
        text = "".join(resp.iter_text())
    assert "[DONE]" not in text
    assert '"error"' in text


def test_a_bad_request_the_engine_rejects_keeps_its_status(start, monkeypatch):
    url, _, _ = start()
    monkeypatch.setattr(fake_vllm.Handler, "do_POST", lambda self: self.send_error(400, "no"))
    resp = httpx.post(url, json=_body())
    assert resp.status_code == 400
    assert resp.json()["error"]["code"] == "engine_rejected"
