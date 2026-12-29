from __future__ import annotations

import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from control.gateway.serve import sse_from_completion
from control.router.overflow import DEFAULT_MAX_REQS, FakeOverflow, Overflow, send
from control.router.router import Router
from control.gateway.admission import Gateway
from control.router.kvbus import KVBus
from control.gateway.metrics import METRICS
from control.router.pools import FakeWorker
from control.router.trace import TRACES
from control.gateway.types import Request, Response

def _req(**kw) -> Request:
    base = dict(
        id="ov",
        arrival_t=0.0,
        priority=1,
        prompt_tokens=32,
        max_new_tokens=8,
        prefix_hash=None,
        timeout_s=30.0,
        tenant="lab",
    )
    base.update(kw)
    return Request(**base)

def test_429_does_not_call_backup_or_router() -> None:
    METRICS.reset()
    bus = KVBus()
    router = Router([FakeWorker("p0", bus=bus)], [FakeWorker("d0", bus=bus)])
    called = {"n": 0}
    orig = router.place

    def wrapped(req: Request):
        called["n"] += 1
        return orig(req)

    router.place = wrapped
    gw = Gateway(router, tokens_per_min=10)
    port = FakeOverflow()
    resp = send(_req(prompt_tokens=64, max_new_tokens=8), gw, port)
    assert resp.status == 429
    assert resp.via == "local"
    assert called["n"] == 0
    assert port.calls == []
    assert TRACES.overflow_count() == 0
    assert TRACES.events[-1]["via"] == "local"
    assert TRACES.events[-1]["happened"] == "tenant_refuse"
    assert "local_ms" in TRACES.events[-1]

def test_503_backup_called_once_no_cross_pool_hop() -> None:
    METRICS.reset()
    bus = KVBus()
    prefill = [FakeWorker("p0", bus=bus)]
    decode = [FakeWorker("d0", bus=bus)]
    for w in prefill + decode:
        w.saturating = True
    gw = Gateway(Router(prefill, decode))
    port = FakeOverflow()
    req = _req()
    resp = send(req, gw, port)
    assert resp.status == 200
    assert resp.via == "overflow"
    assert resp.local_status == 503
    assert resp.headers["X-Via"] == "overflow"
    assert resp.body["via"] == "overflow"
    assert port.calls == [req]
    assert all(not w._reqs for w in prefill + decode)
    assert TRACES.overflow_count() == 1
    ev = TRACES.events[-1]
    assert ev["via"] == "overflow"
    assert ev["local_status"] == 503
    assert ev["happened"] == "overflow_ok"
    assert "local_ms" in ev and "overflow_ms" in ev and "total_ms" in ev
    assert ev["total_ms"] >= ev["local_ms"]

def test_trace_path_labels_overflow_after_local_503(tmp_path, monkeypatch) -> None:
    dest = tmp_path / "requests.jsonl"
    monkeypatch.setenv("TRACE_PATH", str(dest))
    METRICS.reset()
    bus = KVBus()
    prefill = [FakeWorker("p0", bus=bus)]
    decode = [FakeWorker("d0", bus=bus)]
    for w in prefill + decode:
        w.saturating = True
    gw = Gateway(Router(prefill, decode))
    resp = send(_req(), gw, FakeOverflow())
    assert resp.via == "overflow"
    rows = [json.loads(ln) for ln in dest.read_text().splitlines() if ln.strip()]
    assert rows[-1]["via"] == "overflow"
    assert rows[-1]["local_status"] == 503
    assert rows[-1]["happened"] == "overflow_ok"
    assert "overflow_ms" in rows[-1]
    assert "total_ms" in rows[-1]

def test_overflow_source_does_not_import_place_or_pools() -> None:
    root = Path(__file__).resolve().parents[1]
    src = (root / "control" / "router" / "overflow.py").read_text()
    assert "from control.router.router" not in src and "import control.router.router" not in src
    assert "from control.gateway.admission" not in src and "import control.gateway.admission" not in src
    assert "from control.router.pools" not in src and "import control.router.pools" not in src
    assert "from control.gateway.queue" not in src and "import control.gateway.queue" not in src
    assert "provider" not in src
    assert "superlinked" not in src.lower()
    assert "mooncake" not in src.lower()
    for rel in (
        ("control", "gateway", "admission.py"),
        ("control", "gateway", "queue.py"),
        ("control", "router", "router.py"),
        ("control", "router", "planner.py"),
    ):
        other = root.joinpath(*rel).read_text()
        assert "router.overflow" not in other
        assert "from router.overflow" not in other


# --- what may leave, and what the caller gets back

class Local:
    """A gateway that always gives the same answer."""

    def __init__(self, status=503, error="server_is_overloaded", reason="queue_depth", stream=(), wait_s=0.0):
        self.args, self.stream, self.wait_s, self.calls = (status, error, reason), stream, wait_s, 0

    def handle(self, req: Request) -> Response:
        self.calls += 1
        for piece in self.stream:
            req.on_token(piece)
        time.sleep(self.wait_s)
        status, error, reason = self.args
        return Response(status=status, error=error, reason=reason, headers={"Retry-After": "2"})


class Down(FakeOverflow):
    def complete(self, req: Request) -> Response:
        self.calls.append(req)
        return Response(status=502, error="overloaded_error")


@pytest.mark.parametrize("status,error,leaves", [
    (503, "server_is_overloaded", True), (529, "overloaded_error", True),
    (400, "invalid_request_error", False), (429, "rate_limit_error", False),
    (499, "client_closed_request", False), (500, "server_error", False),
    (503, "slice_oom", False),
])
def test_only_a_full_fleet_may_leave(status, error, leaves) -> None:
    port = FakeOverflow()
    resp = send(_req(), Local(status, error), port)
    assert bool(port.calls) is leaves
    assert resp.status == (200 if leaves else status)


@pytest.mark.parametrize("status", [500, 503])
def test_nothing_is_tried_again_after_the_first_token(status) -> None:
    got, port, local = [], FakeOverflow(), Local(status, stream=["Hel"])
    resp = send(_req(on_token=got.append), local, port)
    assert got == ["Hel"] and local.calls == 1 and port.calls == []
    assert resp.status == status, "a cut answer must not end as a 200"


def test_background_work_stays(monkeypatch) -> None:
    port = FakeOverflow()
    assert send(_req(tenant="batch-8"), Local(), port).status == 503
    assert port.calls == []
    monkeypatch.setenv("OVERFLOW_BATCH", "1")
    assert send(_req(tenant="batch-8"), Local(), port).status == 200


def test_a_request_with_no_time_left_stays() -> None:
    port = FakeOverflow()
    assert send(_req(timeout_s=1.1), Local(wait_s=0.2), port).status == 503
    assert port.calls == []


def test_the_budget_holds_when_many_threads_ask_at_once(monkeypatch) -> None:
    monkeypatch.delenv("OVERFLOW_MAX_REQS", raising=False)
    port = FakeOverflow()
    gate = Overflow(local=Local(), backup=port)
    with ThreadPoolExecutor(64) as pool:
        rows = list(pool.map(lambda i: gate.send(_req(id=str(i))), range(300)))
    assert len(port.calls) == DEFAULT_MAX_REQS == 20
    assert sum(r.status == 200 for r in rows) == 20


def test_a_failed_remote_call_gives_the_local_refusal_back() -> None:
    METRICS.reset()
    resp = send(_req(), Local(), Down())
    assert (resp.status, resp.reason, resp.headers["Retry-After"]) == (503, "queue_depth", "2")
    assert TRACES.events[-1]["happened"] == "overflow_error"
    assert METRICS.overflow_total == METRICS.overflow_failed_total == 1


class Remote(BaseHTTPRequestHandler):
    seen: list = []
    status, wait_s = 200, 0.0

    def do_POST(self) -> None:
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        type(self).seen.append(body)
        time.sleep(self.wait_s)
        raw = json.dumps({"id": "r", "object": "chat.completion", "created": 1, "model": body["model"],
                          "choices": [{"index": 0, "finish_reason": "stop",
                                       "message": {"role": "assistant", "content": "hi"}}]}).encode()
        try:
            self.send_response(self.status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
        except OSError:
            pass

    def log_message(self, *a) -> None:
        pass


@pytest.fixture
def remote(monkeypatch):
    kind = type("R", (Remote,), {"seen": []})
    server = ThreadingHTTPServer(("127.0.0.1", 0), kind)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setenv("OVERFLOW_BASE_URL", f"http://127.0.0.1:{server.server_port}/v1")
    monkeypatch.setenv("OVERFLOW_MODEL", "same-model")
    monkeypatch.delenv("OVERFLOW_MAX_TOKENS", raising=False)
    yield kind
    server.shutdown()
    server.server_close()


def test_the_remote_call_asks_for_the_same_answer(remote) -> None:
    tools = [{"type": "function", "function": {"name": "read_file", "parameters": {"type": "object"}}}]
    resp = Overflow(local=Local()).send(_req(
        max_new_tokens=1024, tools=tools, tool_choice="auto",
        sampling={"temperature": 0.2, "top_p": 0.9, "seed": 3},
        messages=[{"role": "user", "content": "hi"}]))
    assert resp.status == 200 and resp.via == "overflow"
    [sent] = remote.seen
    assert sent["max_tokens"] == 1024, "the old limit of 64 cut agent answers"
    assert sent["tools"] == tools and sent["tool_choice"] == "auto"
    assert (sent["temperature"], sent["top_p"], sent["seed"]) == (0.2, 0.9, 3)


def test_one_unit_of_budget_is_one_remote_call(remote) -> None:
    remote.status = 503
    assert Overflow(local=Local()).send(_req()).status == 503
    assert len(remote.seen) == 1, "the client library must not retry on its own"


def test_the_remote_call_gets_only_the_time_that_is_left(remote) -> None:
    remote.wait_s = 5.0
    began = time.monotonic()
    resp = Overflow(local=Local(wait_s=0.5)).send(_req(timeout_s=2.0))
    assert resp.status == 503
    assert time.monotonic() - began < 3.0


def test_a_whole_remote_answer_streams_with_numbered_tools_and_usage() -> None:
    call = {"id": "a", "type": "function", "function": {"name": "f", "arguments": "{}"}}
    raw = sse_from_completion({"choices": [{"message": {"content": None, "tool_calls": [call, call]},
                                            "finish_reason": "tool_calls"}],
                               "usage": {"prompt_tokens": 7}}).decode()
    chunks = [json.loads(ln[6:]) for ln in raw.splitlines() if ln.startswith("data: {")]
    assert [c["index"] for c in chunks[0]["choices"][0]["delta"]["tool_calls"]] == [0, 1]
    assert chunks[1]["usage"] == {"prompt_tokens": 7}


# --- no endpoint: the decision is recorded, and nothing goes out

@pytest.fixture
def record_only(monkeypatch):
    for key in ("OVERFLOW_BASE_URL", "OVERFLOW_MAX_REQS", "OVERFLOW_BATCH"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("OVERFLOW_MODEL", "same-model")
    monkeypatch.setattr("control.router.overflow._backup_http",
                        lambda *a: pytest.fail("record-only must not call out"))
    METRICS.reset()


def test_a_named_model_without_an_endpoint_only_records(record_only) -> None:
    resp = Overflow(local=Local()).send(_req())
    assert (resp.status, resp.reason, resp.via) == (503, "queue_depth", "local")
    assert resp.headers["Retry-After"] == "2"
    event = TRACES.events[-1]
    assert event["happened"] == "would_overflow"
    assert (event["overflow_model"], event["overflow_used"], event["overflow_limit"]) == ("same-model", 1, 20)
    assert (METRICS.overflow_would_total, METRICS.overflow_total) == (1, 0)


def test_the_recorded_decisions_stop_at_the_limit(record_only, monkeypatch) -> None:
    monkeypatch.setenv("OVERFLOW_MAX_REQS", "2")
    gate = Overflow(local=Local())
    for _ in range(3):
        gate.send(_req())
    assert METRICS.overflow_would_total == 2
    assert TRACES.events[-1]["stay"] == "budget_spent"


@pytest.mark.parametrize("status,error,tenant,stay", [
    (400, "invalid_request_error", "lab", None), (429, "rate_limit_error", "lab", None),
    (500, "server_error", "lab", None), (503, "slice_oom", "lab", None),
    (503, "server_is_overloaded", "batch-8", "background"),
])
def test_what_must_stay_is_not_recorded_as_overflow(record_only, status, error, tenant, stay) -> None:
    assert Overflow(local=Local(status, error)).send(_req(tenant=tenant)).status == status
    event = TRACES.events[-1]
    assert event["happened"] != "would_overflow" and event.get("stay") == stay
    assert METRICS.overflow_would_total == 0


def test_without_a_model_overflow_is_off(record_only, monkeypatch) -> None:
    monkeypatch.delenv("OVERFLOW_MODEL")
    Overflow(local=Local()).send(_req())
    assert TRACES.events[-1]["stay"] == "off" and METRICS.overflow_would_total == 0
