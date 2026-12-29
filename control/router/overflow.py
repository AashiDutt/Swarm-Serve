from __future__ import annotations

import json
import os
import threading
import time
import urllib.error
import urllib.request
from typing import Any, Protocol

from control.gateway.metrics import METRICS
from control.gateway.signals import is_batch
from control.router.trace import TRACES
from control.gateway.types import Request, Response, request_messages

#: Requests one gateway may send out when OVERFLOW_MAX_REQS is not set.
DEFAULT_MAX_REQS = 20
#: With less time than this left, a remote answer would come too late.
MIN_REMAINING_S = 1.0


class OverflowPort(Protocol):

    calls: list[Request]

    def complete(self, req: Request) -> Response: ...

class FakeOverflow:

    def __init__(self) -> None:
        self.calls: list[Request] = []

    def complete(self, req: Request) -> Response:
        self.calls.append(req)
        return Response(status=200, body={"id": "overflow-fake", "choices": []})

class Overflow:

    def __init__(
        self,
        local: Any | None = None,
        backup: OverflowPort | None = None,
    ) -> None:
        self.local = local
        self.backup = backup
        self._overflow_used = 0
        # One thread per request, so read-then-add must be one step.
        self._lock = threading.Lock()

    def send(self, req: Request) -> Response:
        t0 = time.perf_counter()
        begun = _watch_first_piece(req)
        resp = self._call_local(req)
        local_ms = _ms(t0)
        if resp.status == 500 and not begun.is_set():
            t1 = time.perf_counter()
            resp = self._call_local(req)
            local_ms += _ms(t1)
            return self._finish(req, resp, via="local", local_ms=local_ms)
        if resp.status not in (503, 529) or resp.error == "slice_oom":
            return self._finish(req, resp, via="local", local_ms=local_ms)
        target = self._target()
        stay, used = self._why_stay(req, begun, t0, target)
        decision = {"overflow_model": os.environ.get("OVERFLOW_MODEL", "").strip() or None,
                    "overflow_used": used, "overflow_limit": _limit()} if target != "off" else {}
        if stay:
            return self._finish(req, resp, via="local", local_ms=local_ms,
                                decision={**decision, "stay": stay})
        if target == "record":
            METRICS.overflow_would_total += 1
            return self._finish(req, resp, via="local", local_ms=local_ms,
                                decision={**decision, "happened": "would_overflow"})
        METRICS.inc_overflow()
        return self._overflow(req, resp, local_ms=local_ms, t0=t0, decision=decision)

    def _target(self) -> str:
        """`send` with an endpoint. `record` with only a model name: the same
        decision and the same budget, written down, and nothing goes out."""
        if self.backup is not None or os.environ.get("OVERFLOW_BASE_URL", "").strip():
            return "send"
        return "record" if os.environ.get("OVERFLOW_MODEL", "").strip() else "off"

    def _why_stay(self, req: Request, begun: threading.Event, t0: float,
                  target: str) -> tuple[str | None, int]:
        """Every reason to stay, cheapest first, and the budget used so far.
        The budget is last, because asking for it spends it."""
        used = self._overflow_used
        if target == "off":
            return "off", used
        if req.cancel.cancelled():
            return "cancelled", used
        # The caller already has part of an answer. A second one from another
        # machine would be glued to it, or would make a cut answer look whole.
        if begun.is_set():
            return "answer_started", used
        # Background work can wait and try again. The budget is for live users.
        if is_batch(req.tenant) and os.environ.get("OVERFLOW_BATCH", "") != "1":
            return "background", used
        if _remaining_s(req, t0) < MIN_REMAINING_S:
            return "no_time_left", used
        with self._lock:
            if self._overflow_used >= _limit():
                return "budget_spent", self._overflow_used
            self._overflow_used += 1
            return None, self._overflow_used

    def _call_local(self, req: Request) -> Response:
        if self.local is not None:
            return self.local.handle(req)
        base = os.environ.get("LOCAL_BASE_URL", "").rstrip("/")
        if not base:
            return Response(status=503, error="server_is_overloaded")
        return _chat_completions(
            base,
            req,
            model=os.environ.get("LOCAL_MODEL", ""),
            api_key="",
            max_tokens=int(req.max_new_tokens),
        )

    def _overflow(self, req: Request, local_resp: Response, *, local_ms: float, t0: float,
                  decision: dict) -> Response:
        t1 = time.perf_counter()
        if self.backup is not None:
            out = self.backup.complete(req)
        else:
            out = _backup_http(req, _remaining_s(req, t0))
        spent = {
            "local_ms": local_ms,
            "overflow_ms": _ms(t1),
            "backend": os.environ.get("OVERFLOW_BACKEND", "").strip() or None,
            "decision": decision,
        }
        if out.status != 200:
            # The remote endpoint did not help. The local refusal is still
            # true, and it tells the caller when to try again.
            METRICS.overflow_failed_total += 1
            return self._finish(req, local_resp, via="local", overflow_status=out.status, **spent)
        return self._finish(
            req,
            out,
            via="overflow",
            local_status=local_resp.status,
            local_reason=local_resp.reason,
            **spent,
        )

    def _finish(
        self,
        req: Request,
        resp: Response,
        *,
        via: str,
        local_status: int | None = None,
        local_reason: str | None = None,
        backend: str | None = None,
        local_ms: float = 0.0,
        overflow_ms: float | None = None,
        overflow_status: int | None = None,
        decision: dict | None = None,
    ) -> Response:
        resp.via = via
        resp.local_status = local_status
        resp.headers["X-Via"] = via
        resp.body["via"] = via
        if local_status is not None:
            resp.body["local_status"] = local_status
        total_ms = local_ms + (overflow_ms or 0.0)
        METRICS.observe_duration("local", local_ms / 1000.0)
        METRICS.observe_duration("e2e", total_ms / 1000.0)
        if overflow_ms is not None:
            METRICS.observe_duration("overflow", overflow_ms / 1000.0)
        event = {
            "id": req.id,
            "tenant": req.tenant,
            "ts": time.time(),
            "via": via,
            "happened": _happened(via, resp, local_status),
            "status": resp.status,
            "error": resp.error,
            "reason": local_reason or resp.reason,
            "local_ms": round(local_ms, 3),
            "total_ms": round(total_ms, 3),
            **(decision or {}),
        }
        if local_status is not None:
            event["local_status"] = local_status
        if overflow_ms is not None:
            event["overflow_ms"] = round(overflow_ms, 3)
        if backend and overflow_ms is not None:
            event["backend"] = backend
        if overflow_status is not None:
            event["happened"] = "overflow_error"
            event["overflow_status"] = overflow_status
        event.update(_outcome(resp.body))
        if isinstance(resp.body.get("kv_hop"), dict):
            event["kv_hop"] = resp.body["kv_hop"]
        TRACES.record(event)
        return resp

def send(req: Request, local: Any, backup: OverflowPort | None = None) -> Response:
    return Overflow(local=local, backup=backup).send(req)

def _limit() -> int:
    """A total for the life of this gateway, which is stricter than a rate."""
    try:
        return int(os.environ.get("OVERFLOW_MAX_REQS", "").strip() or DEFAULT_MAX_REQS)
    except ValueError:
        return 0

def _ms(start: float) -> float:
    return (time.perf_counter() - start) * 1000.0

def _happened(via: str, resp: Response, local_status: int | None) -> str:
    if via == "overflow":
        return "overflow_ok" if resp.status == 200 else "overflow_error"
    if resp.status == 200:
        return "served_local"
    if resp.status == 429:
        return "tenant_refuse"
    if resp.status == 499:
        return "cancelled"
    if resp.error == "slice_oom":
        return "refuse"
    if (local_status or resp.status) in (503, 529):
        return "shed_no_leave"
    return "local_error"

def _outcome(body: dict) -> dict:
    usage = body.get("usage") if isinstance(body.get("usage"), dict) else {}
    text = ""
    choices = body.get("choices")
    if isinstance(choices, list) and choices:
        first = choices[0] if isinstance(choices[0], dict) else {}
        msg = first.get("message") if isinstance(first.get("message"), dict) else {}
        text = msg.get("content") or first.get("text") or ""
    out: dict = {}
    if body.get("model"):
        out["model"] = body["model"]
    if body.get("id") and body["id"] != "overflow-fake":
        out["completion_id"] = body["id"]
    if usage.get("prompt_tokens") is not None:
        out["prompt_tokens"] = usage["prompt_tokens"]
    if usage.get("completion_tokens") is not None:
        out["completion_tokens"] = usage["completion_tokens"]
    if usage.get("total_tokens") is not None:
        out["total_tokens"] = usage["total_tokens"]
    if isinstance(text, str) and text:
        out["text"] = text[:160]
    return out

def _watch_first_piece(req: Request) -> threading.Event:
    """Set as soon as any part of an answer goes to the caller."""
    begun = threading.Event()

    def marked(send: Any) -> Any:
        def forward(piece: Any) -> None:
            begun.set()
            send(piece)
        return forward

    if req.on_token is not None:
        req.on_token = marked(req.on_token)
    if req.on_tool_delta is not None:
        req.on_tool_delta = marked(req.on_tool_delta)
    return begun

def _remaining_s(req: Request, t0: float) -> float:
    return float(req.timeout_s) - (time.perf_counter() - t0)

def _max_tokens(req: Request) -> int:
    """What the caller asked for. An answer cut short looks like a bad answer.

    OVERFLOW_MAX_TOKENS can still set a lower limit, to cap the bill.
    """
    asked = max(1, int(req.max_new_tokens))
    try:
        cap = int(os.environ.get("OVERFLOW_MAX_TOKENS", "").strip() or asked)
    except ValueError:
        cap = asked
    return max(1, min(asked, cap))

def _backup_http(req: Request, timeout_s: float) -> Response:
    base = os.environ.get("OVERFLOW_BASE_URL", "").rstrip("/")
    model = os.environ.get("OVERFLOW_MODEL", "")
    key = os.environ.get("OVERFLOW_API_KEY", "")
    try:
        return _chat_completions(base, req, model=model, api_key=key, max_tokens=_max_tokens(req),
                                 timeout_s=timeout_s)
    except Exception as exc:
        return Response(status=502, error="overloaded_error", body={"error": {"type": "overloaded_error", "message": str(exc)}})

def _same_request(req: Request) -> dict:
    """Tools and sampling, or the overflow target answers another question."""
    keep = ("temperature", "top_p", "seed", "stop")
    out = {k: v for k, v in (req.sampling or {}).items() if k in keep}
    if req.tools:
        out["tools"] = req.tools
        if req.tool_choice is not None:
            out["tool_choice"] = req.tool_choice
    return out


def _chat_completions(
    base: str,
    req: Request,
    *,
    model: str,
    api_key: str,
    max_tokens: int,
    timeout_s: float | None = None,
) -> Response:
    timeout_s = float(req.timeout_s) if timeout_s is None else timeout_s

    try:
        from openai import OpenAI

        # The client retries twice by default: three calls for one from the
        # budget, and up to three times the caller's deadline.
        client = OpenAI(base_url=base, api_key=api_key or "not-needed", timeout=timeout_s,
                        max_retries=0)
        out = client.chat.completions.create(
            model=model or "lab",
            messages=request_messages(req),
            max_tokens=max_tokens,
            **_same_request(req),
        )
        return Response(status=200, body=out.model_dump() if hasattr(out, "model_dump") else {"id": getattr(out, "id", "")})
    except ImportError:
        pass

    payload = {
        "model": model or "lab",
        "messages": request_messages(req),
        "max_tokens": max_tokens,
        **_same_request(req),
    }
    data = json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    http_req = urllib.request.Request(
        f"{base}/chat/completions",
        data=data,
        headers=headers,
        method="POST",
    )
    try:
        with urllib.request.urlopen(http_req, timeout=timeout_s) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        return Response(status=200, body=body)
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8")
        try:
            body = json.loads(raw)
        except json.JSONDecodeError:
            body = {"error": {"message": raw}}
        return Response(status=int(exc.code), body=body)
