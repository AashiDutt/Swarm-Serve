from __future__ import annotations

import json
import os
import select
import socket
import threading
import uuid
import time
from types import SimpleNamespace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from app.guardrails import inspect
from control.router.overflow import Overflow
from control.router.router import Router, infer_capability
from control.gateway import tokens
from control.gateway.admission import Gateway
from control.gateway.metrics import METRICS, Metrics
from control.router.pools import build_pools
from control.gateway.identity import from_headers as identity_from_headers
from control.gateway.types import request_from_openai
from control.store.cache import get_store

ROOT = Path(__file__).resolve().parents[1]

def prepare_chat(payload: dict) -> tuple[int, dict]:
    edge = inspect(payload)
    if not edge.ok:
        return edge.status, {"error": {"type": edge.reason, "message": edge.message}}
    return 200, edge.payload

def _guard_subject(payload: dict, headers: object | None) -> SimpleNamespace:
    """The little that is known about a request the guard refused.

    A call stopped at the guard never reaches `Gateway.handle`, so it would
    otherwise be recorded nowhere, and "every inference call provably passed
    guard, admit, place and queue" could not be checked for the calls that
    did not get past the first stage. The guard rejected the body, so most
    fields are genuinely unknown and stay null rather than being guessed.
    """
    return SimpleNamespace(
        id=str(payload.get("id") or uuid.uuid4().hex),
        tenant=str(payload.get("tenant") or payload.get("user") or "lab"),
        priority=payload.get("priority"),
        prompt_tokens=None,
        tokens_measured=None,
        max_new_tokens=None,
        prefix_hash=None,
        identity=identity_from_headers(headers),
    )


def _assistant_text(body: dict) -> str:
    if body.get("error"):
        err = body["error"]
        if isinstance(err, dict):
            return str(err.get("message") or err.get("type") or "error")
        return str(err)
    choices = body.get("choices") or []
    if not choices or not isinstance(choices[0], dict):
        return ""
    first = choices[0]
    msg = first.get("message") if isinstance(first.get("message"), dict) else {}
    text = msg.get("content") or first.get("text") or ""
    return text if isinstance(text, str) else ""

def sse_from_completion(body: dict, *, model: str = "text") -> bytes:
    text = _assistant_text(body)
    delta: dict = {"role": "assistant", "content": text}
    first = (body.get("choices") or [{}])[0]
    calls = (first.get("message") or {}).get("tool_calls") if isinstance(first, dict) else None
    if calls:
        # A stream numbers its tool calls. Without the number a client joins
        # two calls into one.
        delta["tool_calls"] = [{"index": i, **call} for i, call in enumerate(calls)]
    chunk = {
        "id": body.get("id") or "orch",
        "object": "chat.completion.chunk",
        "model": body.get("model") or model,
        "choices": [
            {
                "index": 0,
                "delta": delta,
                "finish_reason": first.get("finish_reason") or "stop",
            }
        ],
    }
    pieces = [chunk]
    if body.get("usage"):
        pieces.append({**chunk, "choices": [], "usage": body["usage"]})
    lines = "".join(f"data: {json.dumps(piece)}\n\n" for piece in pieces)
    return f"{lines}data: [DONE]\n\n".encode("utf-8")

class SSEStream:
    """Writes OpenAI stream chunks to the socket as the engine produces them.

    The headers are sent on the FIRST token, not before. Until a token
    arrives the gateway may still refuse the request with a 429 or a 503, and
    a status line already on the wire cannot be taken back.

    `started` says whether that happened. False means nothing was streamed and
    the caller should answer in the ordinary way.
    """

    def __init__(self, handler: BaseHTTPRequestHandler, *, model: str) -> None:
        self.handler = handler
        self.model = model
        self.started = False
        self.sent_tools = False
        self.id = "orch"

    def send(self, piece: str) -> None:
        if not self.started:
            self._open()
        self._chunk({"delta": {"content": piece}})

    def send_tools(self, deltas: list) -> None:
        if not self.started:
            self._open()
        self.sent_tools = True
        self._chunk({"delta": {"tool_calls": deltas}})

    def _open(self) -> None:
        h = self.handler
        h.send_response(200)
        h.send_header("Content-Type", "text/event-stream")
        h.send_header("Cache-Control", "no-cache")
        # No Content-Length: the length is unknown while the answer is still
        # being generated, which is the whole point.
        h.send_header("Connection", "close")
        h.end_headers()
        self.started = True
        self._chunk({"delta": {"role": "assistant"}})

    def _chunk(self, choice: dict) -> None:
        payload = {
            "id": self.id,
            "object": "chat.completion.chunk",
            "model": self.model,
            "choices": [dict({"index": 0}, **choice)],
        }
        self._write(f"data: {json.dumps(payload)}\n\n".encode("utf-8"))

    def _write(self, raw: bytes) -> None:
        try:
            self.handler.wfile.write(raw)
            self.handler.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, OSError):
            # The caller hung up. Stop writing; the generation is cancelled
            # separately by whoever owns the request.
            self.started = True

    def fail(self, reason: str) -> None:
        """The answer broke off. The 200 is already sent, so say it in the
        stream, and leave out [DONE]: a cut answer must not look complete."""
        self._write(f"data: {json.dumps({'error': {'code': reason}})}\n\n".encode("utf-8"))
        self.handler.close_connection = True

    def finish(self, body: dict) -> None:
        """Close the stream after the generation returns."""
        if not self.started:
            return
        choices = body.get("choices") or []
        finish_reason = "stop"
        tool_calls = None
        if choices and isinstance(choices[0], dict):
            finish_reason = choices[0].get("finish_reason") or "stop"
            msg = choices[0].get("message")
            if isinstance(msg, dict) and msg.get("tool_calls"):
                tool_calls = msg["tool_calls"]
        last: dict = {"delta": {}, "finish_reason": finish_reason}
        if tool_calls and not self.sent_tools:
            last["delta"] = {"tool_calls": tool_calls}
        self._chunk(last)
        if body.get("usage"):
            self._write(
                f"data: {json.dumps({'id': self.id, 'object': 'chat.completion.chunk', 'model': self.model, 'choices': [], 'usage': body['usage']})}\n\n".encode(
                    "utf-8"
                )
            )
        self._write(b"data: [DONE]\n\n")


class Watch:
    """Cancels a request when its caller hangs up.

    The request body has been read, so a readable socket with nothing in it
    means the other end closed. Without this the gateway noticed only when it
    tried to write a token, and a request still queued or still in prefill
    kept its place for nobody.
    """

    PERIOD_S = 0.1

    def __init__(self, conn: socket.socket, cancel) -> None:
        self.conn, self.cancel = conn, cancel
        self._stop = threading.Event()

    def __enter__(self) -> "Watch":
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self._stop.set()
        self._thread.join(timeout=1.0)

    def _run(self) -> None:
        while not self._stop.wait(self.PERIOD_S):
            try:
                ready, _, _ = select.select([self.conn], [], [], 0)
                if ready and self.conn.recv(1, socket.MSG_PEEK) == b"":
                    self.cancel.cancel()
                    return
            except (OSError, ValueError):
                self.cancel.cancel()
                return


def listed_models() -> dict:
    ids: list[str] = []
    for env in ("TEXT_MODEL", "VISION_MODEL", "LOCAL_MODEL"):
        value = os.environ.get(env, "").strip()
        if value and value not in ids:
            ids.append(value)
    for alias in ("text", "vision"):
        if alias not in ids:
            ids.append(alias)
    return {"object": "list", "data": [{"id": name, "object": "model", "owned_by": "local-vllm"} for name in ids]}

def evict_prefixes(gateway: Gateway, prefix_hash: str | None = None) -> int:
    workers = list(gateway.router.prefill) + list(gateway.router.decode)
    seen: set[int] = set()
    dropped = 0
    for worker in workers:
        bus = getattr(worker, "bus", None)
        if bus is None or id(bus) in seen:
            continue
        seen.add(id(bus))
        dropped += sum(bus.evict(other.id, prefix_hash) for other in workers)
    return dropped

def build_gateway() -> tuple[Gateway, Metrics]:
    prefill, decode = build_pools()
    return Gateway(Router(prefill, decode)), METRICS

class Handler(BaseHTTPRequestHandler):
    overflow: Overflow
    metrics: Metrics
    gateway: Gateway

    def log_message(self, fmt: str, *args: object) -> None:
        return

    def do_GET(self) -> None:
        path = self.path.split("?", 1)[0]
        if path == "/logs":
            body = json.dumps({"errors": get_store().recent_errors(50)}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        if path == "/metrics":
            self.gateway.refresh_metrics()
            body = self.metrics.render().encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/plain; version=0.0.4")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        if path in ("/v1/models", "/models"):
            body = json.dumps(listed_models()).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        self.send_error(404)

    def _json(self, status: int, body: dict) -> None:
        raw = json.dumps(body).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def _do_outcome(self, payload: dict) -> None:
        """What the APPLICATION made of a reply.

        The gateway sees a 200 and a token count. Only the caller knows
        whether the answer had the shape it asked for, and whether the agent
        gave up. Without this endpoint the two booleans would live in the
        application's own log and never reach the dashboard that claims to
        show whether the system is working.
        """
        parse_ok = bool(payload.get("parse_ok"))
        needs_human = bool(payload.get("needs_human"))
        METRICS.inc_answer(parse_ok=parse_ok, needs_human=needs_human)
        identity = identity_from_headers(self.headers)
        agent_id = payload.get("agent_id") or (
            identity.agent if identity is not None else None
        )
        log = getattr(self.gateway, "join_log", None)
        if log is not None:
            log.record_outcome(
                request_id=payload.get("request_id"),
                agent_id=agent_id,
                parse_ok=parse_ok,
                needs_human=needs_human,
                task_id=payload.get("task_id"),
                reason=payload.get("reason"),
            )
        self._json(200, {"object": "orch.outcome", "recorded": True})

    def do_POST(self) -> None:
        path = self.path.split("?", 1)[0]
        if path not in ("/v1/chat/completions", "/v1/outcome"):
            self.send_error(404)
            return
        n = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(n)
        try:
            payload = json.loads(raw or b"{}")
        except ValueError:
            payload = None
        if not isinstance(payload, dict):
            METRICS.inc_guard_refused("bad_json")
            self._json(400, {"error": {"type": "invalid_request_error", "code": "bad_json",
                                       "message": "the body must be a JSON object"}})
            return
        if path == "/v1/outcome":
            self._do_outcome(payload)
            return
        t0 = time.perf_counter()
        refused = dict(payload)
        status, payload = prepare_chat(payload)
        if status != 200:
            reason = (payload.get("error") or {}).get("type")
            METRICS.inc_guard_refused(str(reason))
            if (log := getattr(self.gateway, "join_log", None)) is not None:
                log.record(
                    _guard_subject(refused, self.headers),
                    status=status,
                    reason=reason,
                    pod=None,
                    gateway_s=time.perf_counter() - t0,
                )
            body = json.dumps(payload).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        if payload.get("kv_evict") and not payload.get("kv_hop"):
            dropped = evict_prefixes(self.gateway, payload.get("prefix_hash"))
            body = json.dumps({"object": "kv.evict", "evicted": dropped}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        # The identity headers are the join key; they live on the request,
        # not in the body, because TinyHarness sends them as headers.
        req = request_from_openai(payload, self.headers)
        req.capability = infer_capability(payload) if not req.capability else req.capability
        stream: SSEStream | None = None
        if payload.get("stream"):
            stream = SSEStream(self, model=str(payload.get("model") or "text"))
            req.on_token = stream.send
            req.on_tool_delta = stream.send_tools
        with Watch(self.connection, req.cancel):
            resp = self.overflow.send(req)
        if resp.status == 499:
            self.close_connection = True
            return
        if stream is not None and stream.started:
            # Headers and at least one token are already on the wire. The
            # status can no longer change, so close the stream and stop.
            if resp.status == 200:
                stream.finish(resp.body)
            else:
                stream.fail(resp.reason or resp.error or "error")
            return
        if payload.get("stream") and resp.status == 200:
            # Streaming was asked for but no token came through: a fake
            # worker, or an overflow answer that arrived whole. Send the
            # completion as a single chunk rather than pretending to stream.
            body = sse_from_completion(resp.body, model=str(payload.get("model") or "text"))
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        body = json.dumps(resp.body).encode("utf-8")
        self.send_response(resp.status)
        self.send_header("Content-Type", "application/json")
        for key, value in resp.headers.items():
            self.send_header(key, value)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

class Server(ThreadingHTTPServer):
    # The default is 5 pending connections, which is less than one burst from
    # 25 agents.
    request_queue_size = 1024
    daemon_threads = True


def load_tokenizer() -> str:
    """Load the pinned tokenizer before the port opens.

    It used to load inside the first request, before that request's timer
    started. Importing it takes seconds, so every fresh gateway put a delay
    into its first TTFTs that none of our own spans could show.
    """
    name = os.environ.get(tokens.TOKENIZER_ENV, "").strip()
    if not name:
        return "none; prompt tokens are estimated as characters / 4"
    if tokens.tokenizer() is None:
        raise SystemExit(
            f"{tokens.TOKENIZER_ENV}={name} did not load. Every gate would run "
            "on an estimate while the run claims a pinned tokenizer."
        )
    tokens.count("warm up")
    return name


def main(host: str | None = None, port: int | None = None) -> None:
    host = host or os.environ.get("SERVE_HOST", "0.0.0.0")
    port = int(os.environ.get("SERVE_PORT", port or 8080))
    os.environ.setdefault("TRACE_PATH", str(ROOT / "traces" / "requests.jsonl"))
    print(f"tokenizer: {load_tokenizer()}", flush=True)
    gw, metrics = build_gateway()
    Handler.overflow = Overflow(local=gw)
    Handler.metrics = metrics
    Handler.gateway = gw
    server = Server((host, port), Handler)
    print(f"gateway on http://{host}:{port}", flush=True)
    server.serve_forever()

if __name__ == "__main__":
    main()
