"""One queue per engine worker, with seats, priority and a deadline.

Before this there was no gateway queue. `_queue_gate` pushed a bookkeeping
row into the store so that `queue_bound` could count it, and the request went
straight on to the engine. Everything that was called queueing happened
inside vLLM, where the control plane can neither order it nor refuse it.

A queue has to hold something back to be a queue. This one holds a request
until a seat on its chosen worker is free, and the order it releases them in
is the project's scheduling policy:

* Live users before batch work. The optimizer runs as `batch` so that this
  project's own slow loop cannot starve an agent turn.
* Within that, earliest deadline first.
* Aging, so batch work is delayed and not starved. A batch request that has
  waited BATCH_PENALTY_S longer than a live one overtakes it.

Two rules it does NOT break:

* It never bounces. A request that waited and then ran out of time is
  refused with `timeout_queue`. Sending it back to Place would throw away
  the prefix the placement was chosen for, and would hide the wait in a
  retry rather than report it.
* It never admits past the seat count. The seat count is the engine's
  `max_num_seqs`. Queueing in front of a full engine is the point: a request
  waiting here is visible, orderable and refusable, and the same request
  waiting inside vLLM is none of those things.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from control.gateway.signals import (
    AGING_GAIN,
    BATCH_PENALTY_S,
    queue_key,
)

# A wait never sleeps longer than this, so a seat freed by another thread is
# noticed even if its notify is missed.
POLL_S = 0.05

#: `priority` is the policy above. `fifo` is first come, first served, kept so
#: a run can show what the policy buys.
DISCIPLINES = ("priority", "fifo")


@dataclass
class _Item:
    request_id: str
    tenant: str
    deadline: float
    enqueued_at: float


class WorkerQueue:
    """The gateway's own queue in front of ONE worker."""

    def __init__(
        self,
        worker_id: str,
        seats: int,
        *,
        gain: float = AGING_GAIN,
        batch_penalty_s: float = BATCH_PENALTY_S,
        discipline: str = "priority",
    ) -> None:
        if discipline not in DISCIPLINES:
            raise ValueError(f"ORCH_QUEUE={discipline!r}; expected one of {DISCIPLINES}")
        self.discipline = discipline
        self.worker_id = worker_id
        self.seats = max(1, int(seats))
        self.gain = gain
        self.batch_penalty_s = batch_penalty_s
        self._held = 0
        # Keyed by the item and not by the request id: ids come from clients,
        # and two that chose the same one would push each other out.
        self._waiting: dict[int, _Item] = {}
        self._cv = threading.Condition()
        # Counters the metrics page reads. Owned here because this is the
        # only place that knows a request waited rather than arriving to an
        # empty engine.
        self.admitted_total = 0
        self.expired_total = 0
        self.wait_seconds_total = 0.0

    # ------------------------------------------------------------ ordering

    def key(self, item: _Item, now: float) -> float:
        """Lower sorts first. The rule itself lives in signals.queue_key, so
        this queue and the store's own ordering cannot drift apart."""
        if self.discipline == "fifo":
            return item.enqueued_at
        return queue_key(
            deadline=item.deadline,
            now=now,
            enqueued_at=item.enqueued_at,
            tenant=item.tenant,
            gain=self.gain,
            batch_penalty_s=self.batch_penalty_s,
        )

    def _first_locked(self, now: float) -> _Item | None:
        if not self._waiting:
            return None
        return min(
            self._waiting.values(), key=lambda item: (self.key(item, now), item.request_id)
        )

    # -------------------------------------------------------------- the wait

    @property
    def depth(self) -> int:
        with self._cv:
            return len(self._waiting)

    @property
    def held(self) -> int:
        with self._cv:
            return self._held

    def acquire(
        self,
        *,
        request_id: str,
        tenant: str,
        timeout_s: float,
        now: float | None = None,
        service_s: float = 0.0,
        try_take: Callable[[], Any | None] | None = None,
        cancelled: Callable[[], bool] = lambda: False,
    ) -> str | None:
        """Hold the caller until a seat is free, or its deadline passes.

        `try_take` reserves the memory the request needs. It runs only for the
        request at the head, so a small one cannot keep overtaking a large one
        that is waiting for room. None from it means "not yet".

        `service_s` is how long the work should take once it starts. A request
        that can no longer finish in time is refused here and not dispatched.

        Returns None once a seat is held - the caller must call `release`.
        Returns "timeout_queue" if the deadline passed while waiting, in
        which case no seat is held and the caller must refuse the request.
        """
        start = time.time() if now is None else float(now)
        item = _Item(
            request_id=request_id,
            tenant=tenant,
            deadline=start + max(0.0, float(timeout_s)),
            enqueued_at=start,
        )
        with self._cv:
            self._waiting[id(item)] = item
            try:
                while True:
                    current = time.time()
                    if cancelled():
                        return "cancelled"
                    if item.deadline - current < service_s and current > start + POLL_S:
                        self.expired_total += 1
                        return "timeout_queue"
                    if (
                        self._held < self.seats
                        and self._first_locked(current) is item
                        and (try_take is None or try_take() is not None)
                    ):
                        self._held += 1
                        self.admitted_total += 1
                        self.wait_seconds_total += max(0.0, current - start)
                        return None
                    if current >= item.deadline:
                        self.expired_total += 1
                        return "timeout_queue"
                    self._cv.wait(timeout=min(POLL_S, max(0.001, item.deadline - current)))
            finally:
                self._waiting.pop(id(item), None)
                self._cv.notify_all()

    def release(self) -> None:
        with self._cv:
            self._held = max(0, self._held - 1)
            self._cv.notify_all()


class QueueSet:
    """The gateway's queues, one per worker, made on first use."""

    def __init__(self, seats: int, discipline: str = "priority") -> None:
        if discipline not in DISCIPLINES:
            raise ValueError(f"ORCH_QUEUE={discipline!r}; expected one of {DISCIPLINES}")
        self.discipline = discipline
        self.seats = max(1, int(seats))
        self._queues: dict[str, WorkerQueue] = {}
        self._lock = threading.Lock()

    def for_worker(self, worker_id: str) -> WorkerQueue:
        with self._lock:
            queue = self._queues.get(worker_id)
            if queue is None:
                queue = WorkerQueue(worker_id, self.seats, discipline=self.discipline)
                self._queues[worker_id] = queue
            return queue

    def items(self) -> list[WorkerQueue]:
        with self._lock:
            return list(self._queues.values())
