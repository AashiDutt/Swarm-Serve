"""What a request is expected to cost, and the reservation that holds it.

Two levels, because the two workers share one chip but not one KV pool:

* **the GPU**: prompt tokens that still have to be computed. Compute is shared,
  so this is one budget for both workers. It is released at the first token,
  when the prefill is over.
* **the worker**: KV tokens for the prompt plus the expected output. Released
  when the request ends, however it ends.

Both are leases in the signal store, so check-and-take is one atomic step and
two agents reading the same free space cannot both be given it. A request that
does not fit WAITS in the gateway queue, up to its own deadline. A GPU at 100%
utilisation is not a reason to refuse; a full pool or a missed deadline is.
"""

from __future__ import annotations

import os
import threading
import time
from collections import deque
from dataclasses import dataclass, field

from control.gateway.leases import IN_FLIGHT
from control.gateway.signals import KV_PRESSURE, PREFILL_TOKENS_PER_S
from control.store.cache import get_store

RESERVE_MODES = ("adaptive", "max")

GPU = "gpu-0"
#: Seconds of prefill work allowed to be outstanding on the shared chip.
GPU_PREFILL_WINDOW_S = 2.0

#: Below this many finished answers of a kind, reserve the caller's maximum.
MIN_SAMPLES = 20
WINDOW = 200
QUANTILE = 0.95
SAFETY = 1.2
FLOOR = 64


def env_float(name: str, default: float) -> float:
    raw = os.environ.get(name, "").strip()
    return float(raw) if raw else default


def quantile(values, q: float) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(q * len(ordered)))]


class OutputEstimator:
    """Rolling p95 of real output length, per agent role and task type."""

    def __init__(self, mode: str = "adaptive") -> None:
        if mode not in RESERVE_MODES:
            raise ValueError(f"ORCH_RESERVE={mode!r}; expected one of {RESERVE_MODES}")
        self.mode = mode
        self._seen: dict[tuple[str, str], deque] = {}
        self._lock = threading.Lock()

    @staticmethod
    def key(req) -> tuple[str, str]:
        who = getattr(req, "identity", None)
        return (getattr(who, "role", "") or "", getattr(who, "task", "") or "")

    def reserve(self, req) -> int:
        ceiling = int(req.max_new_tokens)
        if self.mode == "max":
            return ceiling
        with self._lock:
            seen = self._seen.get(self.key(req))
            if seen is None or len(seen) < MIN_SAMPLES:
                return ceiling
            guess = quantile(seen, QUANTILE)
        return max(1, min(ceiling, max(FLOOR, int(guess * SAFETY + 0.999))))

    def expect(self, req) -> int:
        """How long the answer will probably be: the median seen so far.

        For deadline checks, in either reserve mode. 0 until there is
        evidence. Assuming the caller's maximum instead refused every request
        whose worst case was over its deadline, so no answer was ever seen
        and the guess could never improve.
        """
        with self._lock:
            seen = self._seen.get(self.key(req))
            if seen is None or len(seen) < MIN_SAMPLES:
                return 0
            return min(int(req.max_new_tokens), int(quantile(seen, 0.5)))

    def observe(self, req, output_tokens: int) -> None:
        with self._lock:
            self._seen.setdefault(self.key(req), deque(maxlen=WINDOW)).append(int(output_tokens))


@dataclass
class Grant:
    """The two leases of one request. Every release is safe to repeat."""

    kv_id: str | None = None
    gpu_id: str | None = None
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def _take(self, name: str) -> str | None:
        with self._lock:
            value = getattr(self, name)
            setattr(self, name, None)
            return value

    def prefill_done(self) -> None:
        if (lease := self._take("gpu_id")) is not None:
            get_store().release_lease(lease, time.time())

    def release(self) -> None:
        self.prefill_done()
        if (lease := self._take("kv_id")) is not None:
            get_store().release_lease(lease, time.time())


class Ledger:
    def __init__(self, max_model_len: int) -> None:
        rate = env_float("ORCH_PREFILL_TOKENS_PER_S", PREFILL_TOKENS_PER_S)
        # Never below one full context, or the largest legal request could
        # wait forever for a budget that cannot hold it.
        self.gpu_budget = int(max(rate * GPU_PREFILL_WINDOW_S, max_model_len))

    def take(self, worker_id: str, kv_tokens: int, prefill_tokens: int,
             short: list[str] | None = None) -> Grant | None:
        """Both leases, or neither. None means wait, and `short` says for what."""
        store = get_store()
        now = time.time()
        sample = store.get_replica(worker_id)
        capacity = None if sample is None else sample.kv_capacity_tokens
        grant = Grant()
        gpu = store.reserve(GPU, prefill_tokens, self.gpu_budget, 30.0, now)
        if gpu is None:
            if short is not None:
                short[:] = ["prefill"]
            return None
        grant.gpu_id = gpu.id
        if capacity:
            held = sum(store.held_tokens(worker_id).values())
            full = (sample.kv_cache_usage or 0.0) > KV_PRESSURE
            kv = None
            # The engine's own reading wins over our sum when it says the pool
            # is full. Not on an idle worker: a reading can be a second old.
            if not (full and held):
                budget = max(int(capacity * KV_PRESSURE), kv_tokens if not held else 0)
                kv = store.reserve(worker_id, kv_tokens, budget, 30.0, now)
            if kv is None:
                if short is not None:
                    short[:] = ["kv"]
                grant.release()
                return None
            grant.kv_id = kv.id
            store.advance_lease(kv.id, IN_FLIGHT, now)
        store.advance_lease(gpu.id, IN_FLIGHT, now)
        return grant


class SLOGate:
    """Refuses background work while live users miss their latency target.

    The signal is a rolling p95 of our own TTFT. A p99 over one minute at this
    scale is one or two requests, so p99 is reported and never acted on. The
    target is absolute, from calibration. Without one the gate never fires.
    """

    MIN_SAMPLES = 30
    WINDOW_S = 60.0
    #: Closes above the target and opens again only below 80% of it, or a p95
    #: that sits on the line would switch the gate at every request.
    REOPEN = 0.8

    def __init__(self, target_s: float) -> None:
        self.target_s = target_s
        self.closed = False
        self._seen: deque[tuple[float, float]] = deque()
        self._lock = threading.Lock()

    def observe(self, ttft_s: float, now: float) -> None:
        with self._lock:
            self._seen.append((now, ttft_s))

    def p95(self, now: float) -> float | None:
        with self._lock:
            while self._seen and self._seen[0][0] < now - self.WINDOW_S:
                self._seen.popleft()
            if len(self._seen) < self.MIN_SAMPLES:
                return None
            return quantile([v for _, v in self._seen], 0.95)

    def refuses(self, now: float) -> bool:
        if self.target_s <= 0:
            return False
        p95 = self.p95(now)
        if p95 is None:
            # Too few samples to judge. Open, or a gate that closed on the
            # last live request would never see the evidence to reopen.
            self.closed = False
        elif p95 > self.target_s:
            self.closed = True
        elif p95 < self.target_s * self.REOPEN:
            self.closed = False
        return self.closed


class DrainRate:
    """Requests finished per second, for turning queue depth into a wait."""

    WINDOW_S = 30.0
    MIN_SAMPLES = 5

    def __init__(self) -> None:
        self._done: deque[float] = deque()
        self._lock = threading.Lock()

    def note(self, now: float) -> None:
        with self._lock:
            self._done.append(now)

    def wait_s(self, ahead: int, now: float) -> float:
        """0 when nothing is ahead, or when there is too little to judge by."""
        with self._lock:
            while self._done and self._done[0] < now - self.WINDOW_S:
                self._done.popleft()
            n = len(self._done)
            if ahead <= 0 or n < self.MIN_SAMPLES:
                return 0.0
            return ahead * max(1e-3, now - self._done[0]) / n
