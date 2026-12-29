from __future__ import annotations

import http.client
import os
import socket
import time
import urllib.error
import urllib.request
from typing import Any

from control.router.kvbus import KVBus
from control.gateway.signals import STALE_S, ReplicaSample
from control.gateway.types import (
    KV_SATURATION,
    Cancelled,
    Request,
    SliceOOM,
    Snapshot,
    prefix_messages,
    request_messages,
)
from control.store.cache import get_store

PREFILL_CHUNK = 64
DECODE_PACK = 8

SCRAPE_INTERVAL_S = 1.0

# Longest silence between streamed chunks before a generation is treated as
# stuck. This is NOT the request budget: that is req.timeout_s, and a long but
# healthy generation must never be cut short by a constant.
STALL_S = 60.0

_GAUGE_FIRST = {
    "vllm:kv_cache_usage_perc": "kv_cache_usage",
    "vllm:gpu_cache_usage_perc": "gpu_cache_usage",
    "vllm:num_requests_waiting": "waiting",
    "vllm:num_requests_running": "running",
    # From the Prometheus client library, not from vLLM. Present on Linux.
    "process_start_time_seconds": "started_at",
}
_COUNTER_SUM = {
    "vllm:num_requests_waiting_by_reason": "waiting_by_reason",
    "vllm:prefix_cache_queries_total": "prefix_queries",
    "vllm:prefix_cache_hits_total": "prefix_hits",
    "vllm:request_queue_time_seconds_sum": "queue_time_sum",
    "vllm:request_queue_time_seconds_count": "queue_time_count",
    "vllm:time_to_first_token_seconds_sum": "ttft_sum",
    "vllm:time_to_first_token_seconds_count": "ttft_count",
    "vllm:inter_token_latency_seconds_sum": "itl_sum",
    "vllm:inter_token_latency_seconds_count": "itl_count",
}


def _kv_capacity_from_cache_config(line: str) -> float | None:
    """KV pool size in tokens, from vllm:cache_config_info's labels.

    The engine publishes num_gpu_blocks and block_size there. Their product is
    the only honest capacity figure available over /metrics; max_model_len is
    the length of one sequence, not the size of the pool.
    """
    labels = line[line.find("{") + 1 : line.rfind("}")]
    found: dict[str, float] = {}
    for part in labels.split(","):
        key, _, val = part.partition("=")
        key = key.strip()
        if key in ("num_gpu_blocks", "block_size"):
            try:
                found[key] = float(val.strip().strip('"'))
            except ValueError:
                return None
    if len(found) != 2 or found["num_gpu_blocks"] <= 0 or found["block_size"] <= 0:
        return None
    return found["num_gpu_blocks"] * found["block_size"]


def merge_tool_calls(deltas: list[dict]) -> list[dict]:
    """Whole tool calls from their streamed pieces, keyed by index."""
    calls: dict[int, dict] = {}
    for delta in deltas:
        i = int(delta.get("index") or 0)
        call = calls.setdefault(
            i, {"index": i, "id": "", "type": "function", "function": {"name": "", "arguments": ""}}
        )
        if delta.get("id"):
            call["id"] = delta["id"]
        fn = delta.get("function") or {}
        if fn.get("name"):
            call["function"]["name"] = fn["name"]
        call["function"]["arguments"] += fn.get("arguments") or ""
    return [calls[i] for i in sorted(calls)]


def _lines(resp: Any, req: Request):
    """The response's lines. A read broken by our own hang-up is just the end."""
    try:
        yield from resp
    except (OSError, ValueError, http.client.HTTPException) as exc:
        if req.cancel.cancelled():
            return
        if isinstance(exc, TimeoutError):
            raise
        raise ConnectionError(str(exc)) from exc


def _hang_up(resp: Any) -> None:
    """Close the socket under a response another thread is reading.

    `resp.close()` waits for that reader, so the socket is shut down instead:
    the read returns at once and the engine sees the disconnect.
    """
    raw = getattr(getattr(resp, "fp", None), "raw", None)
    sock = getattr(raw, "_sock", None)
    if sock is not None:
        try:
            sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass


def parse_vllm_metrics(text: str) -> dict[str, float]:
    first: dict[str, float] = {}
    totals: dict[str, float] = {}
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        name = line.split("{", 1)[0].split(" ", 1)[0]
        if name == "vllm:cache_config_info" and "{" in line:
            cap = _kv_capacity_from_cache_config(line)
            if cap:
                first.setdefault("__kv_capacity_tokens", cap)
            continue
        try:
            value = float(line.rsplit(None, 1)[-1])
        except ValueError:
            continue
        if name in _GAUGE_FIRST and name not in first:
            first[name] = value
        elif name in _COUNTER_SUM:
            totals[name] = totals.get(name, 0.0) + value
    out: dict[str, float] = {}
    for src, dest in _GAUGE_FIRST.items():
        if src in first:
            out[dest] = first[src]
    for src, dest in _COUNTER_SUM.items():
        if src in totals:
            out[dest] = totals[src]
    if "__kv_capacity_tokens" in first:
        out["kv_capacity_tokens"] = first["__kv_capacity_tokens"]
    usage = out.get("kv_cache_usage", out.get("gpu_cache_usage"))
    if usage is not None and usage > 1.0:
        usage = usage / 100.0
        if "kv_cache_usage" in out:
            out["kv_cache_usage"] = usage
        if "gpu_cache_usage" in out:
            out["gpu_cache_usage"] = usage
    if "gpu_cache_usage" not in out and usage is not None:
        out["gpu_cache_usage"] = usage
    if "kv_cache_usage" not in out and usage is not None:
        out["kv_cache_usage"] = usage
    return out

class FakeWorker:

    def __init__(
        self,
        id: str,
        *,
        kv_capacity: int = 50_000,
        bus: KVBus | None = None,
    ) -> None:
        self.id = id
        self.kv_capacity = kv_capacity
        self.bus = bus or KVBus()
        self.healthy = True
        self.saturating = False
        self.age_override: float | None = None
        self.soak_weight = 1.0
        self.preempted = False
        self.last_error: str | None = None
        self.decode_tokens_emitted = 0
        self._kv_by_req: dict[str, int] = {}
        self._phase_by_req: dict[str, str] = {}
        self._prefill_left: dict[str, int] = {}
        self._decode_left: dict[str, int] = {}
        self._reqs: dict[str, Request] = {}

    @property
    def kv_used(self) -> int:
        return int(sum(self._kv_by_req.values()))

    def enqueue(self, req: Request, phase: str = "both") -> dict | None:
        if req.aborted:
            return
        cached = self.bus.cached(self.id, req.prefix_hash)
        need = 0
        if phase in ("prefill", "both"):
            need += max(0, int(req.prompt_tokens) - int(cached))
        if phase in ("decode", "both"):
            need += int(req.max_new_tokens)
        if self.kv_used + need > self.kv_capacity:
            self.last_error = "slice_oom"
            raise SliceOOM("slice_oom")
        self._reqs[req.id] = req
        self._phase_by_req[req.id] = phase
        if phase in ("prefill", "both"):
            uncached = max(0, int(req.prompt_tokens) - int(cached))
            self._prefill_left[req.id] = uncached

            self._kv_by_req[req.id] = 0
            self.bus.record(
                self.id,
                req.prefix_hash,
                req.prompt_tokens,
                capacity_tokens=self.kv_capacity,
            )
            self._drain_prefill(req.id)
        else:
            self._kv_by_req.setdefault(req.id, 0)
        if phase in ("decode", "both"):
            self._decode_left[req.id] = int(req.max_new_tokens)
        return None

    def step(self) -> None:
        ready = [
            rid
            for rid, left in self._decode_left.items()
            if left > 0 and rid not in self._prefill_left
        ]
        packed = 0
        for rid in ready:
            if packed >= DECODE_PACK:
                break
            take = min(DECODE_PACK - packed, self._decode_left[rid])
            self._decode_left[rid] -= take
            self._kv_by_req[rid] = self._kv_by_req.get(rid, 0) + take
            self.decode_tokens_emitted += take
            packed += take
            if self._decode_left[rid] == 0:
                del self._decode_left[rid]

    def run_until_idle(self) -> None:
        while self._prefill_left or self._decode_left:
            if self._prefill_left:
                for rid in list(self._prefill_left):
                    self._drain_prefill(rid)
            if self._decode_left:
                self.step()

    def abort(self, req_id: str) -> None:
        self._kv_by_req.pop(req_id, None)
        self._prefill_left.pop(req_id, None)
        self._decode_left.pop(req_id, None)
        self._phase_by_req.pop(req_id, None)
        req = self._reqs.pop(req_id, None)
        if req is not None:
            req.aborted = True

    def snapshot(self) -> Snapshot:
        used = self.kv_used
        free = 1.0 - (used / self.kv_capacity) if self.kv_capacity else 0.0
        free = max(0.0, min(1.0, free))
        n = len(self._reqs)
        in_flight = used
        uncached = int(sum(self._prefill_left.values()))
        saturating = self.saturating or (free < (1.0 - KV_SATURATION))
        return Snapshot(
            pod_id=self.id,
            age_s=0.0 if self.age_override is None else float(self.age_override),
            healthy=self.healthy,
            saturating=saturating,
            kv_free_ratio=free,
            tokens_in_flight=in_flight,
            uncached_prefill_tokens=uncached,
            active_requests=n,
            queue_depth=len(self._prefill_left) + len(self._decode_left),
            waiting=len(self._prefill_left),
            running=n,
            prefix_tokens=self.bus.prefixes_for(self.id),
            kv_capacity_tokens=int(self.kv_capacity),
            soak_weight=self.soak_weight,
        )

    def _drain_prefill(self, req_id: str) -> None:
        left = self._prefill_left.get(req_id, 0)
        while left > 0:
            take = min(PREFILL_CHUNK, left)
            self._kv_by_req[req_id] = self._kv_by_req.get(req_id, 0) + take
            left -= take
        self._prefill_left.pop(req_id, None)

class VLLMWorker:

    def __init__(
        self,
        id: str,
        base_url: str,
        *,
        timeout_s: float = 8.0,
        bus: KVBus | None = None,
        model: str = "",
    ) -> None:
        self.id = id
        self.base_url = base_url.rstrip("/")
        # Control-plane timeout only: /metrics scrapes and health. Generation
        # uses req.timeout_s, because the caller owns its own deadline.
        self.timeout_s = timeout_s
        self.bus = bus or KVBus()
        self.model = model or os.environ.get("LOCAL_MODEL", "lab")
        self._last: Snapshot | None = None
        self.healthy = True
        self.saturating = False
        self.kv_capacity = 0
        self._skip_until = 0.0

    def enqueue(self, req: Request, phase: str = "both") -> dict | None:
        """Run one phase of a request on this engine.

        phase="prefill" warms THIS engine's prefix cache with the shared
        prefix and returns None, because a warm is not an answer and must
        never be mistaken for one.

        phase="decode" / "both" streams the full generation and returns an
        OpenAI-shaped completion.
        """
        if phase == "prefill":
            self._warm_prefix(req)
            return None
        return self._generate(req)

    def _chat_payload(
        self,
        req: Request,
        messages: list,
        max_tokens: int,
        *,
        include_tool_choice: bool = True,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "max_tokens": max(1, int(max_tokens)),
            # The engine schedules by this when started with
            # --scheduling-policy priority. Without it the gateway and the
            # engine disagree about what matters.
            "priority": int(req.priority),
        }
        # A coding agent's tools are part of its prompt. The chat template
        # renders them ahead of the messages, so they belong in the warm as
        # well as the generation: a warm without them caches a DIFFERENT
        # prefix, and the hit the router counted on never happens.
        if req.tools:
            payload["tools"] = req.tools
        # tool_choice is a decoding constraint, not prompt text. It is left
        # out of the warm, where max_tokens is 1 and a forced call would
        # either error or waste the slot.
        if include_tool_choice and req.tool_choice is not None:
            payload["tool_choice"] = req.tool_choice
        # Sampling the caller pinned has to reach the engine, or the run is
        # not pinned at all.
        if req.sampling:
            payload.update(req.sampling)
        return payload

    def _warm_prefix(self, req: Request) -> int:
        """Populate this engine's prefix cache. Output is discarded."""
        msgs = prefix_messages(req)
        payload = self._chat_payload(
            req, msgs, max_tokens=1, include_tool_choice=False
        )
        payload["temperature"] = 0
        try:
            self._post("/v1/chat/completions", payload, timeout_s=float(req.timeout_s))
        except (urllib.error.URLError, TimeoutError, OSError):
            # A failed warm is a missed optimisation, never a failed request.
            return 0
        return sum(len(str(m.get("content", ""))) for m in msgs if isinstance(m, dict))

    def _generate(self, req: Request) -> dict | None:
        import json

        payload = self._chat_payload(
            req, request_messages(req), max_tokens=int(req.max_new_tokens)
        )
        payload["stream"] = True
        payload["stream_options"] = {"include_usage": True}

        budget = max(1.0, float(req.timeout_s))
        deadline = time.monotonic() + budget
        started = time.monotonic()
        ttft_s: float | None = None
        parts: list[str] = []
        finish: str | None = None
        usage: dict | None = None
        tool_calls: list = []
        last_s: float | None = None
        model = self.model
        completion_id = ""

        url = self.base_url + "/v1/chat/completions"
        request = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
            method="POST",
        )
        try:
            resp = urllib.request.urlopen(request, timeout=min(STALL_S, budget))
        except urllib.error.HTTPError as exc:
            raw = exc.read().decode("utf-8", "replace")
            if exc.code >= 500:
                raise
            return {"choices": [{"message": {"content": raw[:240]}}], "error_status": exc.code}

        def first_token() -> None:
            nonlocal ttft_s
            if ttft_s is None:
                ttft_s = time.monotonic() - started
                req.engine_ttft_s = ttft_s
                if req.on_first_token is not None:
                    req.on_first_token()

        req.cancel.on_cancel(lambda: _hang_up(resp))
        done = False
        with resp:
            for raw_line in _lines(resp, req):
                if req.cancel.cancelled():
                    break
                if time.monotonic() > deadline:
                    raise TimeoutError(f"{self.id}: exceeded req.timeout_s={budget:.1f}s")
                line = raw_line.decode("utf-8", "replace").strip()
                if not line.startswith("data:"):
                    continue
                blob = line[5:].strip()
                if blob == "[DONE]":
                    done = True
                    break
                try:
                    chunk = json.loads(blob)
                except json.JSONDecodeError:
                    continue
                if not isinstance(chunk, dict):
                    continue
                model = chunk.get("model") or model
                completion_id = chunk.get("id") or completion_id
                if chunk.get("usage"):
                    usage = chunk["usage"]
                for choice in chunk.get("choices") or []:
                    if not isinstance(choice, dict):
                        continue
                    delta = choice.get("delta") or {}
                    piece = delta.get("content")
                    if delta.get("tool_calls"):
                        first_token()
                        last_s = time.monotonic() - started
                        tool_calls.extend(delta["tool_calls"])
                        if req.on_tool_delta is not None:
                            req.on_tool_delta(delta["tool_calls"])
                    if piece:
                        first_token()
                        last_s = time.monotonic() - started
                        parts.append(piece)
                        # Hand the delta on at once, so the HTTP layer can put
                        # it on the wire. Buffering the whole answer and then
                        # replaying it as a stream makes the caller's measured
                        # TTFT equal to the full generation time.
                        if req.on_token is not None:
                            try:
                                req.on_token(piece)
                            except Exception:
                                # A broken client socket must not fail the
                                # generation or the metrics around it.
                                req.on_token = None
                    if choice.get("finish_reason"):
                        finish = choice["finish_reason"]

        if req.cancel.cancelled():
            raise Cancelled(req.id)
        if not done and finish is None:
            # The engine died mid-answer. A plain end of stream looks the same
            # as a short answer, and used to be returned as one.
            raise ConnectionError(f"{self.id}: the stream ended before the answer did")
        message: dict[str, Any] = {"role": "assistant", "content": "".join(parts)}
        if tool_calls:
            message["tool_calls"] = merge_tool_calls(tool_calls)
        out: dict[str, Any] = {
            "id": completion_id,
            "model": model,
            "choices": [
                {"index": 0, "message": message, "finish_reason": finish}
            ],
            "ttft_s": ttft_s,
            "total_s": time.monotonic() - started,
        }
        if usage:
            out["usage"] = usage
            req.output_tokens = usage.get("completion_tokens")
            # Only with --enable-prompt-tokens-details.
            details = usage.get("prompt_tokens_details")
            if isinstance(details, dict) and details.get("cached_tokens") is not None:
                req.cached_tokens = int(details["cached_tokens"])
        n = req.output_tokens or 0
        if n > 1 and ttft_s is not None and last_s is not None:
            out["tpot_s"] = (last_s - ttft_s) / (n - 1)
        return out

    def snapshot(self) -> Snapshot:
        store = get_store()
        now = time.time()
        cached = store.get_replica(self.id)
        if cached is not None and cached.from_engine and now - cached.scraped_at <= SCRAPE_INTERVAL_S:
            snap = _snapshot_from_sample(cached, store.prefix_map(self.id), self.saturating)
            self._last = snap
            return snap
        if now < self._skip_until:
            return Snapshot(pod_id=self.id, age_s=0.0, healthy=False, saturating=self.saturating)
        try:
            raw = self._get("/metrics", timeout_s=3.0)
        except urllib.error.HTTPError:
            return Snapshot(pod_id=self.id, age_s=0.0, healthy=self.healthy, saturating=self.saturating)
        except (urllib.error.URLError, TimeoutError, OSError):
            if time.time() - now > 1.0:
                # A frozen engine takes the whole timeout, and every caller
                # and our own /metrics would pay it again. A dead one refuses
                # at once, so a restart is still noticed immediately.
                self._skip_until = time.time() + STALE_S
            return Snapshot(pod_id=self.id, age_s=0.0, healthy=False, saturating=self.saturating)
        sample = _sample_from_parsed(self.id, parse_vllm_metrics(raw), now)
        store.put_replica(sample)
        snap = _snapshot_from_sample(sample, store.prefix_map(self.id), self.saturating)
        self._last = snap
        return snap

    def abort(self, req_id: str) -> None:
        """Nothing to do here: `Request.cancel` closes the stream, and vLLM
        aborts a request when its client disconnects."""
        return None

    def _get(self, path: str, timeout_s: float | None = None) -> str:
        url = self.base_url + path
        with urllib.request.urlopen(url, timeout=timeout_s or self.timeout_s) as resp:
            return resp.read().decode("utf-8")

    def _post(self, path: str, payload: dict[str, Any], timeout_s: float | None = None) -> str:
        import json

        url = self.base_url + path
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout_s or self.timeout_s) as resp:
                return resp.read().decode("utf-8")
        except urllib.error.HTTPError as exc:
            raw = exc.read().decode("utf-8")
            if exc.code >= 500:
                raise
            return raw

def _rewrite_url(url: str) -> str:
    return url.replace("YOUR_LAMBDA_IP", "127.0.0.1")

def _urls(env_name: str) -> list[str]:
    raw = os.environ.get(env_name, "").strip()
    if not raw:
        return []
    return [_rewrite_url(u.strip()) for u in raw.split(",") if u.strip()]

def build_pools(n_fake: int = 2, bus: KVBus | None = None) -> tuple[list[Any], list[Any]]:

    prefill_urls = _urls("PREFILL_URLS")
    if not prefill_urls:
        bus = bus or KVBus()
        prefill = [FakeWorker(f"prefill-{i}", bus=bus) for i in range(n_fake)]
        decode = [FakeWorker(f"decode-{i}", bus=bus) for i in range(n_fake)]
        return prefill, decode

    decode_urls = _urls("DECODE_URLS")
    topology = os.environ.get("LAB_TOPOLOGY", "disaggregated")
    same = (not decode_urls) or decode_urls == prefill_urls or topology == "aggregated"
    bus = bus or KVBus()
    text_model = os.environ.get("TEXT_MODEL", os.environ.get("LOCAL_MODEL", "Qwen/Qwen2.5-3B-Instruct"))
    vision_model = os.environ.get("VISION_MODEL", "Qwen/Qwen2.5-VL-3B-Instruct")
    if same:
        engines = [VLLMWorker(f"engine-{i}", url, bus=bus, model=text_model) for i, url in enumerate(prefill_urls)]
        return engines, engines

    text = [VLLMWorker(f"text-{i}", url, bus=bus, model=text_model) for i, url in enumerate(prefill_urls)]
    vision = [VLLMWorker(f"vision-{i}", url, bus=bus, model=vision_model) for i, url in enumerate(decode_urls)]
    return text, vision


def _sample_from_parsed(pod_id: str, parsed: dict[str, float], now: float) -> ReplicaSample:
    usage = parsed.get("kv_cache_usage", parsed.get("gpu_cache_usage"))
    return ReplicaSample(
        pod_id=pod_id,
        scraped_at=now,
        running=float(parsed.get("running") or 0),
        waiting=float(parsed.get("waiting") or 0),
        waiting_by_reason=float(parsed.get("waiting_by_reason") or 0),
        kv_cache_usage=None if usage is None else float(usage),
        prefix_queries=float(parsed.get("prefix_queries") or 0),
        prefix_hits=float(parsed.get("prefix_hits") or 0),
        queue_time_sum=float(parsed.get("queue_time_sum") or 0),
        queue_time_count=float(parsed.get("queue_time_count") or 0),
        ttft_sum=float(parsed.get("ttft_sum") or 0),
        ttft_count=float(parsed.get("ttft_count") or 0),
        itl_sum=float(parsed.get("itl_sum") or 0),
        itl_count=float(parsed.get("itl_count") or 0),
        kv_capacity_tokens=(
            int(parsed["kv_capacity_tokens"]) if parsed.get("kv_capacity_tokens") else None
        ),
        healthy=True,
        from_engine=True,
        started_at=parsed.get("started_at"),
    )


def _snapshot_from_sample(sample: ReplicaSample, prefixes: dict[str, int], saturating: bool) -> Snapshot:
    usage = sample.kv_cache_usage
    kv_free = None if usage is None else max(0.0, 1.0 - usage)
    waiting_i = int(sample.waiting)
    running_i = int(sample.running)
    active = waiting_i + running_i
    age = max(0.0, time.time() - sample.scraped_at)
    return Snapshot(
        pod_id=sample.pod_id,
        age_s=age,
        healthy=sample.healthy,
        saturating=saturating or bool(kv_free is not None and kv_free < (1.0 - KV_SATURATION)),
        kv_free_ratio=kv_free,
        tokens_in_flight=active,
        uncached_prefill_tokens=None,
        active_requests=active,
        queue_depth=waiting_i,
        waiting=waiting_i,
        running=running_i,
        prefix_tokens=dict(prefixes) if prefixes else None,
        kv_capacity_tokens=sample.kv_capacity_tokens,
        soak_weight=1.0,
    )
