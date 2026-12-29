from __future__ import annotations

import hashlib
import json
import threading
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable
from control.gateway.identity import Identity, from_headers as identity_from_headers
from control.gateway.tokens import prompt_tokens as count_prompt_tokens
from control.gateway.tokens import rendered_ids
from control.router.prefix_index import chain_of
from typing import Protocol

STALE_S = 5.0

KV_SATURATION = 0.80

STICKY_OVERLAP = 0.8
# Sticky routing yields once a replica is this busy. The unit is REQUESTS:
# router._sticky compares it against Snapshot.tokens_in_flight, which
# pools._snapshot_from_sample sets to waiting + running, a count. The previous
# value of 10_000 was a token-scale number, so the comparison was never true
# and the escape valve never opened — every shared prefix pinned to one
# replica no matter how deep its queue. That, not good routing, produced the
# 88% sticky rate in the class 6 run.
STICKY_TAU = 6

PLAN_HIGH_WATER = 0.7

class Cancelled(Exception):
    """The caller went away. Not a failure of the engine and not a refusal."""


class CancelToken:
    """Set once by whoever notices the caller has gone. Read by everyone.

    `on_cancel` registers how to stop the current piece of work; for a running
    generation that is closing the engine's stream, which is how vLLM learns
    that nobody is listening.
    """

    def __init__(self) -> None:
        self._event = threading.Event()
        self._hooks: list[Callable[[], None]] = []
        self._lock = threading.Lock()

    def cancelled(self) -> bool:
        return self._event.is_set()

    def on_cancel(self, hook: Callable[[], None]) -> None:
        with self._lock:
            if not self._event.is_set():
                self._hooks.append(hook)
                return
        hook()

    def cancel(self) -> None:
        with self._lock:
            if self._event.is_set():
                return
            self._event.set()
            hooks, self._hooks = self._hooks, []
        for hook in hooks:
            try:
                hook()
            except Exception:
                pass


@dataclass
class Request:
    id: str
    arrival_t: float
    priority: int
    prompt_tokens: int
    max_new_tokens: int
    prefix_hash: str | None
    timeout_s: float
    tenant: str
    aborted: bool = False

    capability: str = "text"
    prompt: str = ""
    messages: list | None = None
    force_phase: bool = False
    evict_after: bool = False

    # Sampling the caller pinned. The gateway must forward it: a pinned
    # temperature that never reaches the engine is a silently unpinned run.
    sampling: dict | None = None

    # True when the caller supplied a real token count. False means every gate
    # below ran on the len//4 character heuristic. types.py cannot import
    # metrics without a cycle, so provenance travels on the request and
    # admission counts it.
    tokens_measured: bool = False

    # Who asked: the calling agent, from the X-Agent-* headers. None when the
    # caller sent none (a load generator, a smoke test, a hand-written curl),
    # which means this call cannot be joined to any agent trace.
    identity: Identity | None = None

    # How many leading messages form the shared prefix, under the caller's own
    # canonical ordering. None means "everything but the final message", which
    # is the right default when the last message is the unique sub-goal.
    prefix_len: int | None = None

    # The caller's tool definitions and tool choice. A coding agent sends these
    # on every turn, and they are part of the prompt the engine must see. The
    # gateway used to drop them silently, which meant the agent asked for tools
    # and got prose, and the tokens charged against the tenant were not the
    # tokens the engine processed.
    tools: list | None = None
    tool_choice: Any = None

    # Called with each content delta as the engine emits it, so that the HTTP
    # layer can stream. None for every caller that does not stream. Excluded
    # from compare and repr: it is plumbing, not request data.
    on_token: Callable[[str], None] | None = field(
        default=None, repr=False, compare=False
    )

    # The same, for pieces of a tool call. An agent turn is often only that.
    on_tool_delta: Callable[[list], None] | None = field(
        default=None, repr=False, compare=False
    )
    # Called once, when the first token arrives: the prefill is over.
    on_first_token: Callable[[], None] | None = field(
        default=None, repr=False, compare=False
    )
    cancel: CancelToken = field(default_factory=CancelToken, repr=False, compare=False)

    # Hashes of the prompt's leading token blocks. See router/prefix_index.py.
    prefix_chain: list[str] = field(default_factory=list, repr=False, compare=False)
    # Tokens each worker should already hold for this prompt. None means the
    # index was not consulted, and the older whole-prefix record is used.
    matched: dict[str, int] | None = field(default=None, repr=False, compare=False)
    # Workers that are much slower than the others now. Place uses one only
    # when no other worker can take the request.
    avoid: set[str] = field(default_factory=set, repr=False, compare=False)
    #: Seconds in our queue, by what the request waited for.
    waited_on: dict[str, float] = field(default_factory=dict, repr=False, compare=False)
    # Requests of ours already queued or seated per worker, right now. The
    # engine's own counts can be a second old.
    backlog: dict[str, int] | None = field(default=None, repr=False, compare=False)
    # Output tokens reserved for this request. Below max_new_tokens when the
    # reservation is adaptive.
    reserved_output: int | None = field(default=None, repr=False, compare=False)
    queue_s: float | None = field(default=None, repr=False, compare=False)
    # What the engine said about its own cache. None means it did not say.
    cached_tokens: int | None = field(default=None, repr=False, compare=False)
    output_tokens: int | None = field(default=None, repr=False, compare=False)

    # Set by the engine path once the first token arrives, in seconds. None
    # means no token was produced, which is not the same as zero.
    engine_ttft_s: float | None = field(default=None, repr=False, compare=False)

    # What admission predicted this request would take, in seconds. It lives
    # on the request and not on the Gateway because the gateway object is
    # shared by every thread of a ThreadingHTTPServer: one field there is
    # overwritten by whichever request runs next, so the join log recorded
    # another request's estimate.
    estimate_s: float | None = field(default=None, repr=False, compare=False)

def request_messages(req: Request) -> list:
    if req.messages:
        return req.messages
    return [{"role": "user", "content": req.prompt or req.id}]

def prefix_messages(req: Request) -> list:
    """The shared-prefix portion of the prompt, for a phase="prefill" warm.

    Warming is only honest if the boundary is the caller's own, so the caller
    sets prefix_len. Falling back to all-but-the-last message is a heuristic;
    it is correct when the prompt is assembled in canonical order.
    """
    msgs = request_messages(req)
    n = req.prefix_len if req.prefix_len is not None else max(1, len(msgs) - 1)
    n = max(1, min(int(n), len(msgs)))
    return msgs[:n]

def _message_text(payload: dict) -> str:
    parts: list[str] = []
    for msg in payload.get("messages") or []:
        if not isinstance(msg, dict):
            continue
        content = msg.get("content")
        if isinstance(content, str):
            parts.append(content)
            continue
        if not isinstance(content, list):
            continue
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text":
                parts.append(str(item.get("text") or ""))
    if payload.get("prompt"):
        parts.append(str(payload["prompt"]))
    return "\n".join(parts)

def estimate_prompt_tokens(payload: dict) -> int:
    if payload.get("prompt_tokens") is not None:
        return max(1, int(payload["prompt_tokens"]))
    text = _message_text(payload)
    return max(16, max(1, len(text) // 4))

def _canonical(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)


def prefix_key(payload: dict, tenant: str) -> str | None:
    """The cache key for this request's SHARED prefix, namespaced by tenant.

    Three things were wrong with hashing sha256(text[:256]).

    The key was not namespaced. Two tenants whose prompts begin the same way
    - and agents of the same kind always do, because the system prompt is the
    same - produced the SAME key. The router then read tenant A's record as
    evidence that a worker held tenant B's prefix, and routed B onto A's
    data. That is the prefix-cache leak from the deck, and the deck's answer
    is exactly this: a namespace per tenant ID.

    The key covered only 256 characters. Any two prompts sharing a preamble
    longer than that collided, however different the rest.

    The key ignored tools. A chat template renders tool definitions AHEAD of
    the messages, so two requests with the same messages and different tools
    do not share a prefix in the engine at all. Scoring them as a hit sent
    work to a worker that had to prefill from the first token.

    The key covers the shared portion only - every message but the last, or
    as many as the caller's own `prefix_len` says. The final message is the
    unique sub-goal, and including it would give every turn its own key and
    no reuse at all.
    """
    given = payload.get("prefix_hash")
    if given:
        return f"{tenant}:{given}"
    msgs = payload.get("messages")
    if isinstance(msgs, list) and msgs:
        raw = payload.get("prefix_len")
        n = max(1, len(msgs) - 1) if raw is None else int(raw)
        n = max(1, min(n, len(msgs)))
        body = _canonical(msgs[:n])
    else:
        body = _message_text(payload)
    if not body:
        return None
    tools = _canonical(payload.get("tools") or [])
    digest = hashlib.sha256(
        f"{tenant}\x00{tools}\x00{body}".encode("utf-8")
    ).hexdigest()[:16]
    return f"{tenant}:{digest}"


SAMPLING_KEYS = ("temperature", "top_p", "top_k", "seed", "stop", "presence_penalty",
                 "frequency_penalty", "repetition_penalty")

def _sampling_from(payload: dict) -> dict | None:
    picked = {k: payload[k] for k in SAMPLING_KEYS if payload.get(k) is not None}
    return picked or None

def request_from_openai(payload: dict, headers: object | None = None) -> Request:
    """Build a Request from an OpenAI-shaped body, plus the identity headers.

    `headers` is optional so that every existing caller (tests, the load
    generator, the overflow smoke) keeps working unchanged; those callers have
    no agent, and the Request says so rather than guessing.
    """
    text = _message_text(payload)
    tenant = str(payload.get("tenant") or payload.get("user") or "lab")
    prefix = prefix_key(payload, tenant)
    prefix_len = payload.get("prefix_len")
    # (tokens, measured). False means every gate below ran on the len//4
    # heuristic, and admission counts that.
    ids = rendered_ids(payload)
    _counted = count_prompt_tokens(payload, text, ids)
    # Without a tokenizer, four characters stand for one token. The property
    # that matters survives: equal leading text gives equal leading blocks.
    units: list = ids if ids is not None else _pseudo_tokens(payload, text)
    if payload.get("tools") and not _counted[1]:
        # The estimate read the message text only. Tool schemas and earlier
        # tool calls are part of the prompt, and on a first turn most of it.
        _counted = (max(_counted[0], len(units)), False)
    return Request(
        id=str(payload.get("id") or uuid.uuid4().hex),
        arrival_t=float(payload.get("arrival_t") or 0.0),
        priority=int(payload.get("priority", 1)),
        prompt_tokens=_counted[0],
        max_new_tokens=int(payload.get("max_tokens", payload.get("max_new_tokens", 512))),
        prefix_hash=prefix,
        timeout_s=float(payload.get("timeout_s", 30)),
        tenant=tenant,
        capability=str(payload.get("capability") or ""),
        prompt=text,
        messages=payload.get("messages") if isinstance(payload.get("messages"), list) else None,
        force_phase=bool(payload.get("kv_hop")),
        evict_after=bool(payload.get("kv_hop") and payload.get("kv_evict")),
        sampling=_sampling_from(payload),
        prefix_len=int(prefix_len) if prefix_len is not None else None,
        tools=payload.get("tools") if isinstance(payload.get("tools"), list) else None,
        tool_choice=payload.get("tool_choice"),
        tokens_measured=_counted[1],
        identity=identity_from_headers(headers),
        prefix_chain=chain_of(units, tenant),
    )


def _pseudo_tokens(payload: dict, text: str) -> list[str]:
    messages = payload.get("messages")
    if isinstance(messages, list) and messages:
        text = _canonical(payload.get("tools") or []) + "".join(map(_canonical, messages))
    return [text[i:i + 4] for i in range(0, len(text), 4)]

@dataclass
class Snapshot:
    pod_id: str
    age_s: float
    healthy: bool = True
    saturating: bool = False
    kv_free_ratio: float | None = None
    tokens_in_flight: int | None = None
    uncached_prefill_tokens: int | None = None
    active_requests: int | None = None
    queue_depth: int | None = None
    waiting: int | None = None
    running: int | None = None
    prefix_tokens: dict[str, int] | None = None
    # Measured KV pool size in tokens. None means not measured.
    kv_capacity_tokens: int | None = None

    soak_weight: float = 1.0

@dataclass
class Shed:

    status: int
    error: str
    reason: str = "no_eligible_pod"
    retry_after_s: float | None = None
    message: str = ""

    def to_response(self) -> Response:
        headers: dict[str, str] = {}
        if self.status in (503, 529):
            headers["Retry-After"] = str(int(self.retry_after_s or 2))
        return Response(
            status=self.status,
            error=self.error,
            reason=self.reason,
            headers=headers,
            body={"error": {"type": self.error, "code": self.reason, "message": self.message}},
        )

@dataclass
class Handoff:
    prefill: Worker
    decode: Worker

@dataclass
class Response:
    status: int
    error: str | None = None
    reason: str | None = None
    headers: dict[str, str] = field(default_factory=dict)
    body: dict = field(default_factory=dict)
    handoff: Handoff | None = None

    via: str = "local"
    local_status: int | None = None

class SliceOOM(Exception):
    pass

class Worker(Protocol):
    id: str

    def enqueue(self, req: Request, phase: str = "both") -> dict | None: ...
    def snapshot(self) -> Snapshot: ...
    def abort(self, req_id: str) -> None: ...
