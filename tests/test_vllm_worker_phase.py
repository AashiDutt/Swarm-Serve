"""Laptop coverage for VLLMWorker against a stub OpenAI server.

The inherited suite exercised only FakeWorker, and the single VLLMWorker test
skips unless PREFILL_URLS is set. That is why the worker shipped ignoring
`phase`, never streaming, never sending `priority`, and using a hardcoded 8 s
timeout that turned every long generation into a fabricated 503.
"""

from __future__ import annotations

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from control.gateway.types import Request
from control.router.pools import VLLMWorker

RECEIVED: list[dict] = []
CHUNK_DELAY_S = 0.0
N_CHUNKS = 3


class _Stub(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.0"

    def log_message(self, *a: object) -> None:  # silence
        return

    def do_POST(self) -> None:
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        RECEIVED.append(body)

        if not body.get("stream"):
            self._json({
                "id": "cmpl-warm",
                "model": body["model"],
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "x"},
                             "finish_reason": "length"}],
                "usage": {"prompt_tokens": 7, "completion_tokens": 1, "total_tokens": 8},
            })
            return

        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Connection", "close")
        self.end_headers()
        for i in range(N_CHUNKS):
            time.sleep(CHUNK_DELAY_S)
            self._sse({"id": "cmpl-1", "model": body["model"],
                       "choices": [{"index": 0, "delta": {"content": f"tok{i} "}}]})
        self._sse({"id": "cmpl-1", "model": body["model"],
                   "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                   "usage": {"prompt_tokens": 11, "completion_tokens": N_CHUNKS,
                             "total_tokens": 11 + N_CHUNKS}})
        self.wfile.write(b"data: [DONE]\n\n")
        self.wfile.flush()

    def _sse(self, obj: dict) -> None:
        self.wfile.write(b"data: " + json.dumps(obj).encode() + b"\n\n")
        self.wfile.flush()

    def _json(self, obj: dict) -> None:
        raw = json.dumps(obj).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(raw)


@pytest.fixture()
def stub():
    global CHUNK_DELAY_S, N_CHUNKS
    RECEIVED.clear()
    CHUNK_DELAY_S, N_CHUNKS = 0.0, 3
    srv = ThreadingHTTPServer(("127.0.0.1", 0), _Stub)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_port}"
    srv.shutdown()


def _req(**kw) -> Request:
    base = dict(
        id="r1", arrival_t=0.0, priority=0, prompt_tokens=100, max_new_tokens=64,
        prefix_hash="p", timeout_s=30.0, tenant="interactive",
        messages=[
            {"role": "system", "content": "SYS"},
            {"role": "user", "content": "SHARED FILES"},
            {"role": "user", "content": "UNIQUE SUBGOAL"},
        ],
    )
    base.update(kw)
    return Request(**base)


def test_prefill_warms_the_prefix_only_and_returns_none(stub) -> None:
    w = VLLMWorker("gpu-0", stub)
    out = w.enqueue(_req(prefix_len=2), phase="prefill")

    # A warm is not an answer. Returning a completion here would let it be
    # mistaken for one by gateway/queue.py.
    assert out is None

    sent = RECEIVED[-1]
    assert sent["max_tokens"] == 1
    assert [m["content"] for m in sent["messages"]] == ["SYS", "SHARED FILES"]
    assert sent.get("stream") is not True


def test_prefix_boundary_defaults_to_all_but_the_last_message(stub) -> None:
    VLLMWorker("gpu-0", stub).enqueue(_req(), phase="prefill")
    assert [m["content"] for m in RECEIVED[-1]["messages"]] == ["SYS", "SHARED FILES"]


def test_decode_streams_and_measures_ttft(stub) -> None:
    global CHUNK_DELAY_S
    CHUNK_DELAY_S = 0.05
    out = VLLMWorker("gpu-0", stub).enqueue(_req(), phase="decode")

    assert out is not None
    assert out["choices"][0]["message"]["content"] == "tok0 tok1 tok2 "
    assert out["choices"][0]["finish_reason"] == "stop"
    assert out["usage"]["completion_tokens"] == 3
    # TTFT is the first token, not the whole generation.
    assert out["ttft_s"] is not None
    assert out["ttft_s"] < out["total_s"]
    assert RECEIVED[-1]["stream"] is True
    assert [m["content"] for m in RECEIVED[-1]["messages"]][-1] == "UNIQUE SUBGOAL"


def test_priority_and_pinned_sampling_reach_the_engine(stub) -> None:
    VLLMWorker("gpu-0", stub).enqueue(
        _req(priority=10, sampling={"temperature": 0.2, "top_p": 0.9, "seed": 0}),
        phase="decode",
    )
    sent = RECEIVED[-1]
    # Without this the gateway and the engine disagree about what matters.
    assert sent["priority"] == 10
    # A pinned temperature that never reaches the engine is an unpinned run.
    assert sent["temperature"] == 0.2 and sent["top_p"] == 0.9 and sent["seed"] == 0


def test_generation_outlives_the_control_plane_timeout(stub) -> None:
    """The defect, pinned.

    The worker's own timeout_s is for /metrics scrapes. A generation that
    takes longer than it must still succeed, because the caller's deadline is
    req.timeout_s. The old code used self.timeout_s and raised URLError, which
    admission turned into a 503 that never happened.
    """
    global CHUNK_DELAY_S
    CHUNK_DELAY_S = 0.15                       # ~0.45 s of streaming
    w = VLLMWorker("gpu-0", stub, timeout_s=0.1)   # control-plane timeout
    out = w.enqueue(_req(timeout_s=30.0), phase="decode")
    assert out is not None
    assert out["choices"][0]["message"]["content"].startswith("tok0")


def test_request_budget_is_still_enforced(stub) -> None:
    global CHUNK_DELAY_S, N_CHUNKS
    CHUNK_DELAY_S, N_CHUNKS = 0.2, 40          # ~8 s of streaming
    w = VLLMWorker("gpu-0", stub)
    with pytest.raises((TimeoutError, OSError)):
        w.enqueue(_req(timeout_s=1.0), phase="decode")


def test_a_failed_warm_is_not_a_failed_request() -> None:
    """A warm is an optimisation. If the engine is unreachable it must not
    raise, or a cold decode replica would take the whole request down."""
    w = VLLMWorker("gpu-0", "http://127.0.0.1:1")   # nothing listening
    assert w.enqueue(_req(timeout_s=1.0), phase="prefill") is None
