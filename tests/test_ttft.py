"""Step 2: our own TTFT, the tools we used to drop, and real streaming.

vLLM's `time_to_first_token_seconds` starts when the engine accepts a
request. Guard, admit, place and queue have all finished by then, so the
engine's own histogram can never show what admission control cost. These
tests pin the series that can.
"""

from __future__ import annotations

import io
import json

import pytest

from control.gateway.metrics import Metrics
from control.gateway.serve import SSEStream
from control.gateway.types import Request, request_from_openai
from control.router.pools import VLLMWorker


def _req(**kw) -> Request:
    base = dict(
        id="r1",
        arrival_t=0.0,
        priority=1,
        prompt_tokens=100,
        max_new_tokens=16,
        prefix_hash=None,
        timeout_s=30.0,
        tenant="lab",
    )
    base.update(kw)
    return Request(**base)


TOOLS = [
    {
        "type": "function",
        "function": {"name": "read_file", "parameters": {"type": "object"}},
    }
]


# ---------------------------------------------------------------- tools

def test_tools_reach_the_engine():
    """They used to be dropped, so an agent asked for tools and got prose."""
    worker = VLLMWorker("w0", "http://127.0.0.1:1", model="m")
    payload = worker._chat_payload(
        _req(tools=TOOLS, tool_choice="auto"), [{"role": "user", "content": "x"}], 16
    )
    assert payload["tools"] == TOOLS
    assert payload["tool_choice"] == "auto"


def test_the_warm_carries_tools_but_not_tool_choice():
    """Tools are prompt text, so the warm must cache the same prefix.

    tool_choice is a decoding constraint. In a max_tokens=1 warm a forced
    call either errors or wastes the slot.
    """
    worker = VLLMWorker("w0", "http://127.0.0.1:1", model="m")
    payload = worker._chat_payload(
        _req(tools=TOOLS, tool_choice="required"),
        [{"role": "user", "content": "x"}],
        1,
        include_tool_choice=False,
    )
    assert payload["tools"] == TOOLS
    assert "tool_choice" not in payload


def test_tools_survive_the_openai_door():
    req = request_from_openai(
        {"messages": [{"role": "user", "content": "hi"}], "tools": TOOLS}
    )
    assert req.tools == TOOLS


def test_a_request_without_tools_sends_no_tools_key():
    worker = VLLMWorker("w0", "http://127.0.0.1:1", model="m")
    payload = worker._chat_payload(_req(), [{"role": "user", "content": "x"}], 16)
    assert "tools" not in payload


# ---------------------------------------------------------------- ttft

def test_ttft_renders_four_stages():
    m = Metrics()
    m.observe_ttft("admit", 0.002)
    m.observe_ttft("queue", 0.01)
    m.observe_ttft("engine", 0.3)
    m.observe_ttft("total", 0.312)
    text = m.render()
    for stage in ("admit", "queue", "engine", "total"):
        assert f'orch_ttft_seconds_count{{stage="{stage}"}} 1' in text


def test_ttft_buckets_separate_the_fast_stages():
    """LATENCY_BUCKETS starts at 5 ms, which buries every admit decision."""
    m = Metrics()
    m.observe_ttft("admit", 0.0008)
    m.observe_ttft("admit", 0.004)
    hist = m.ttft["admit"]
    assert hist.counts[hist.buckets.index(0.001)] == 1
    assert hist.counts[hist.buckets.index(0.005)] == 1


def test_cv2_is_zero_below_two_samples():
    """One sample has no spread. A number there would be invented."""
    m = Metrics()
    assert m.ttft_cv2() == 0.0
    m.observe_ttft("total", 0.5)
    assert m.ttft_cv2() == 0.0


def test_cv2_rises_with_spread():
    """An even split cannot pass Cv2 = 1. Rare long requests can.

    This is the deck's point. A 50/50 mix of fast and slow tops out at 1,
    however wide the gap. The 14x latency multiplier needs ONE long-sequence
    hostage among many short turns, which is what a coding swarm produces.
    """
    even = Metrics()
    for _ in range(20):
        even.observe_ttft("total", 1.0)
    half = Metrics()
    for i in range(20):
        half.observe_ttft("total", 0.1 if i % 2 else 5.0)
    hostage = Metrics()
    for _ in range(19):
        hostage.observe_ttft("total", 0.1)
    hostage.observe_ttft("total", 10.0)

    assert even.ttft_cv2() == pytest.approx(0.0, abs=1e-12)
    assert half.ttft_cv2() < 1.0
    assert hostage.ttft_cv2() > 10.0


def test_cv2_of_a_known_sample():
    m = Metrics()
    for value in (1.0, 3.0):
        m.observe_ttft("total", value)
    # mean 2, sample variance 2, Cv2 = 2 / 4
    assert m.ttft_cv2() == pytest.approx(0.5)


# ------------------------------------------------------------- streaming

class _FakeHandler:
    """Enough of BaseHTTPRequestHandler for SSEStream."""

    def __init__(self) -> None:
        self.wfile = io.BytesIO()
        self.status: int | None = None
        self.headers_sent: dict[str, str] = {}
        self.ended = False

    def send_response(self, code: int) -> None:
        self.status = code

    def send_header(self, key: str, value: str) -> None:
        self.headers_sent[key] = value

    def end_headers(self) -> None:
        self.ended = True


def _events(raw: bytes) -> list:
    out = []
    for block in raw.decode().split("\n\n"):
        block = block.strip()
        if not block.startswith("data:"):
            continue
        blob = block[5:].strip()
        if blob == "[DONE]":
            out.append("[DONE]")
        else:
            out.append(json.loads(blob))
    return out


def test_no_headers_go_out_before_the_first_token():
    """Until a token arrives the gateway may still answer 429 or 503."""
    h = _FakeHandler()
    stream = SSEStream(h, model="m")
    assert not stream.started
    assert h.status is None
    assert h.wfile.getvalue() == b""


def test_the_first_token_opens_the_stream():
    h = _FakeHandler()
    stream = SSEStream(h, model="m")
    stream.send("Hel")
    assert stream.started
    assert h.status == 200
    assert h.headers_sent["Content-Type"] == "text/event-stream"
    # A length cannot be known while the answer is still being generated.
    assert "Content-Length" not in h.headers_sent


def test_each_token_is_its_own_event():
    h = _FakeHandler()
    stream = SSEStream(h, model="m")
    for piece in ("Hel", "lo", " world"):
        stream.send(piece)
    stream.finish({"choices": [{"finish_reason": "stop"}]})
    events = _events(h.wfile.getvalue())
    assert events[-1] == "[DONE]"
    contents = [
        e["choices"][0]["delta"].get("content")
        for e in events
        if e != "[DONE]" and e["choices"]
    ]
    assert [c for c in contents if c] == ["Hel", "lo", " world"]


def test_the_stream_opens_with_a_role_delta():
    h = _FakeHandler()
    SSEStream(h, model="m").send("x")
    first = _events(h.wfile.getvalue())[0]
    assert first["choices"][0]["delta"] == {"role": "assistant"}


def test_finish_on_an_unopened_stream_writes_nothing():
    h = _FakeHandler()
    SSEStream(h, model="m").finish({"choices": [{"finish_reason": "stop"}]})
    assert h.wfile.getvalue() == b""
    assert h.status is None


def test_tool_calls_come_back_in_the_last_chunk():
    h = _FakeHandler()
    stream = SSEStream(h, model="m")
    stream.send("x")
    calls = [{"id": "c1", "function": {"name": "read_file", "arguments": "{}"}}]
    stream.finish(
        {"choices": [{"finish_reason": "tool_calls", "message": {"tool_calls": calls}}]}
    )
    events = [e for e in _events(h.wfile.getvalue()) if e != "[DONE]"]
    last = events[-1]
    assert last["choices"][0]["finish_reason"] == "tool_calls"
    assert last["choices"][0]["delta"]["tool_calls"] == calls


def test_a_hung_up_client_does_not_raise():
    class Broken(_FakeHandler):
        def __init__(self) -> None:
            super().__init__()

            class _W:
                def write(self, raw: bytes) -> None:
                    raise BrokenPipeError("gone")

                def flush(self) -> None:
                    pass

            self.wfile = _W()

    stream = SSEStream(Broken(), model="m")
    stream.send("x")
    stream.finish({"choices": [{"finish_reason": "stop"}]})


def test_cv2_follows_the_phase_and_not_the_whole_session():
    """A lifetime list across a phase change measures the CHANGE.

    A dry run drove three load levels through one gateway and read
    Cv2 = 3.45 from the lifetime samples while each phase on its own was
    between 0.3 and 1.3. The window is what stops that.
    """
    from control.gateway.metrics import CV2_WINDOW

    m = Metrics()
    for _ in range(CV2_WINDOW):          # a fast phase
        m.observe_ttft("total", 0.1)
    for _ in range(CV2_WINDOW):          # then a slow one
        m.observe_ttft("total", 5.0)
    # The fast phase has fallen out of the window, so what is left is the
    # slow phase's own spread, which is none.
    assert m.ttft_cv2() == pytest.approx(0.0, abs=1e-9)


def test_the_window_is_bounded():
    from control.gateway.metrics import CV2_WINDOW

    m = Metrics()
    for i in range(CV2_WINDOW * 3):
        m.observe_ttft("total", 0.1 + i * 1e-6)
    assert len(m.ttft_samples) == CV2_WINDOW
