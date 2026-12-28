"""The gate before any GPU: the whole stack, on a laptop, with no card.

Agents -> gateway -> guard, admit, place, our queue -> two vLLM-speaking
stubs -> back, streamed, judged and counted. If this does not pass there is
nothing worth renting a GPU to find out.

The stub is not a model. Nothing here says anything about answer quality.
What it proves is that every seam carries what it is supposed to carry.
"""

from __future__ import annotations

import socket
import threading
import time
from pathlib import Path

import pytest

from app.harness.reply import PATCH
from control.gateway.admission import Gateway
from control.gateway.metrics import METRICS
from control.gateway.serve import Handler, build_gateway
from control.router.overflow import Overflow
from control.router.pools import VLLMWorker
from control.router.router import Router
from control.store.cache import reset_store

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "cluster" / "scripts"))
import fake_vllm  # noqa: E402


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


@pytest.fixture
def stack():
    """Two engine stubs and a gateway in front of them."""
    from http.server import ThreadingHTTPServer

    reset_store()
    METRICS.reset()

    engines = []
    for _ in range(2):
        port = _free_port()
        server = fake_vllm.serve(
            port=port, seats=2, kv_pool_tokens=82_662,
            prefill_ms_per_1k=5.0, inter_token_s=0.001,
        )
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        engines.append((server, port))

    workers = [
        VLLMWorker(f"w{i}", f"http://127.0.0.1:{port}", model="stub")
        for i, (_, port) in enumerate(engines)
    ]
    gateway = Gateway(Router(workers, workers), tokens_per_min=50_000_000, seats=2)

    gw_port = _free_port()

    class _H(Handler):
        pass

    _H.overflow = Overflow(local=gateway)
    _H.metrics = METRICS
    _H.gateway = gateway
    front = ThreadingHTTPServer(("127.0.0.1", gw_port), _H)
    threading.Thread(target=front.serve_forever, daemon=True).start()

    yield f"http://127.0.0.1:{gw_port}", gateway, [s for s, _ in engines]

    front.shutdown()
    for server, _ in engines:
        server.shutdown()
    METRICS.reset()
    reset_store()


def test_one_swarm_gets_through_the_whole_stack(stack):
    from app.loadrunner import run

    url, gateway, _ = stack
    result = run(url=url, swarms=1, turns=2, mode="closed", max_tokens=64, expect=PATCH)

    assert len(result.turns) == 10          # 5 agents x 2 turns
    served = [t for t in result.turns if t.status == 200]
    assert served, [t.reason for t in result.turns]

    # Our own TTFT was measured off the wire, not reconstructed afterwards.
    assert all(t.ttft_s is not None and t.ttft_s > 0 for t in served)
    assert all(t.ttft_s < t.total_s for t in served)


def test_the_reply_is_judged_and_the_judgement_reaches_the_gateway(stack):
    from app.loadrunner import run

    url, _, _ = stack
    result = run(url=url, swarms=1, turns=1, mode="closed", max_tokens=64, expect=PATCH)
    served = [t for t in result.turns if t.status == 200]
    assert served
    assert all(t.parse_ok for t in served)

    # The two booleans travelled back to the control plane.
    text = METRICS.render()
    assert f"orch_answers_total {len(served)}" in text
    assert f"orch_parse_ok_total {len(served)}" in text


def _at_most(hist, bound: float) -> int:
    """How many samples fell at or below `bound`. The buckets are not
    cumulative, so they have to be added up."""
    return sum(n for b, n in zip(hist.buckets, hist.counts) if b <= bound)


def test_our_ttft_is_split_and_is_not_the_engines(stack):
    from app.loadrunner import run

    url, gateway, _ = stack
    # Two swarms, so there is enough load for the queue to be the thing that
    # costs, and enough samples that one cold scrape does not set the shape.
    run(url=url, swarms=2, turns=4, mode="closed", max_tokens=64)

    for stage in ("admit", "queue", "engine", "total"):
        assert METRICS.ttft[stage].count > 0, stage

    # The four series are distinct, which is the point of the split: the
    # engine's own histogram starts after all three of ours.
    assert METRICS.ttft["total"].sum >= METRICS.ttft["engine"].sum

    admit = METRICS.ttft["admit"]
    queue = METRICS.ttft["queue"]

    # Admission is cheap for the typical request: the fleet reading is
    # cached for SCRAPE_INTERVAL_S, so most requests decide off memory.
    assert _at_most(admit, 0.001) > admit.count / 2, (
        "most requests should be admitted in under a millisecond; if not,"
        " the fleet scrape is not being cached"
    )

    # And it has a tail, because the first request after each interval pays
    # a synchronous /metrics round trip to every worker inside its admit
    # span. That cost is real and belongs to a real request.
    assert _at_most(admit, 0.001) < admit.count, (
        "no request paid for a scrape, so this run did not cross a scrape"
        " interval and the tail was not exercised"
    )

    # Under load the wait dominates, not the decision. This is the shape the
    # project is about: the engine's own TTFT cannot see any of it.
    assert queue.sum > admit.sum


def test_every_call_is_recorded_on_every_path(tmp_path, stack):
    """Acceptance: no inference call goes unrecorded, admitted or shed."""
    import json

    from control.observability.joinlog import JoinLog
    from app.loadrunner import run

    url, gateway, _ = stack
    gateway.join_log = JoinLog(tmp_path / "join.jsonl")
    result = run(url=url, swarms=1, turns=1, mode="closed", max_tokens=64)

    rows = [
        json.loads(line)
        for line in (tmp_path / "join.jsonl").read_text().splitlines()
    ]
    requests = [r for r in rows if r.get("request_id") and r.get("kind") != "outcome"]
    assert len(requests) == len(result.turns)
    # Every one carries the agent that asked, so it can be joined.
    assert all(r.get("agent_id") for r in requests)


def test_three_swarms_queue_rather_than_fail(stack):
    """15 agents, 4 seats. Something must wait, and nothing may be lost."""
    from app.loadrunner import run

    url, gateway, _ = stack
    result = run(url=url, swarms=3, turns=2, mode="closed", max_tokens=64)

    assert len(result.turns) == 30
    statuses = {t.status for t in result.turns}
    assert statuses <= {200, 429, 503}, statuses

    # Our queue did work: more requests were admitted through it than there
    # are seats, which can only happen by waiting.
    admitted = sum(q.admitted_total for q in gateway.queues.items())
    assert admitted > gateway.queues.seats


def test_the_analyser_reads_a_run(stack):
    from app.loadrunner import run
    from control.observability.analyse import report

    url, _, _ = stack
    result = run(url=url, swarms=1, turns=2, mode="closed", max_tokens=64)
    out = report(result.rows())
    assert out.turns == 10
    assert out.served + out.refused + out.failed == out.turns
    if out.served >= 2:
        assert out.ttft_p99 is not None


def test_two_turns_share_the_system_prompt_and_nothing_after_it() -> None:
    """Identical filler let the engine cache whole prompts across agents and
    runs, so the KV pool never came under pressure."""
    import os

    from app.loadrunner import WORKLOADS, _payload

    def users(run_id: str, request_id: str) -> tuple[str, str]:
        msgs = _payload(0, 0, 0, request_id, workload=WORKLOADS[0], run_id=run_id)["messages"]
        return msgs[0]["content"], msgs[1]["content"]

    a, b, again = users("r1", "s0-a0-t0"), users("r1", "s0-a1-t0"), users("r2", "s0-a0-t0")
    assert a[0] == b[0]
    assert len(os.path.commonprefix([a[1], b[1]])) < 40
    assert len(os.path.commonprefix([a[1], again[1]])) < 40


def test_the_gateway_accepts_a_burst_of_connections() -> None:
    """The default backlog of 5 is smaller than one burst from 25 agents."""
    from control.gateway.serve import Server

    assert Server.request_queue_size >= 256


def test_a_named_tokenizer_that_does_not_load_stops_the_gateway(monkeypatch) -> None:
    """Falling back would label an estimate as a pinned count."""
    import pytest

    from control.gateway import serve, tokens

    monkeypatch.setenv(tokens.TOKENIZER_ENV, "some/repo")
    monkeypatch.setattr(tokens, "tokenizer", lambda: None)
    with pytest.raises(SystemExit):
        serve.load_tokenizer()
    monkeypatch.delenv(tokens.TOKENIZER_ENV)
    assert "estimated" in serve.load_tokenizer()
