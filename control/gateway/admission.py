from __future__ import annotations

import time
import urllib.error

import os

from control.gateway.queue import enqueue
from control.gateway.workerqueue import QueueSet
from control.gateway.metrics import METRICS
from control.gateway.signals import (
    MAX_MODEL_LEN,
    QUEUE_BUDGET_S,
    QUEUE_FLOOR,
    ReplicaSample,
    estimate_total,
    queue_bound,
    shed_status,
    should_shed,
)
from control.router.router import Router
from control.observability.joinlog import JoinLog, from_env as joinlog_from_env
from control.gateway.types import Request, Response, Shed, SliceOOM, Snapshot
from control.store.cache import get_store

# One bucket for the whole fleet is not a fairness policy. At an agent turn of
# 3,500 + 512 tokens a single 10,000/min cap refused the third request inside
# nine seconds, which looks like admission working and is really a bug.
#
# The optimizer runs as `batch`. That is how the control plane stops this
# project's own slow loop from starving a live user turn.
DEFAULT_TENANT_TOKENS: dict[str, int] = {
    "interactive": 150_000,
    "batch": 80_000,
}
# A tenant not named above. 20,000 was too small to survive the first round
# of a single swarm: five agents at the agent mix's mean of about 5,000
# tokens a turn is 25,000, so the fifth agent of the first minute was refused
# before the GPU had been asked anything. A dry run against the real workload
# refused 59 of 75 turns as rate_limit_error, and an earlier run that sent
# 341-token requests served 75 of 75 and looked like a pass.
#
# That is the same bug the comment above describes, one level up, and the
# lesson is the one this project keeps relearning: a constant that was never
# checked against the workload is not a policy.
#
# This number is NOT measured. It is four turns per agent per minute for a
# five-agent swarm at the mix's mean, which is a guess about arrival rate and
# nothing more. In a capacity run it must not be the first limiter: the
# experiment is about where KV and seats bind, and a bucket that fires first
# turns every result into a measurement of the bucket. Set
# ORCH_TENANT_TOKENS_PER_MIN per run, and read the refusal reasons before
# believing any capacity figure.
DEFAULT_TOKENS_PER_MIN = 100_000

# Seats per worker: the engine's own max_num_seqs. The gateway holds a
# request in its own queue rather than handing it to a full engine, because a
# request waiting here can be ordered and refused and one waiting inside vLLM
# cannot. Kept in step with cluster/profiles.toml by ORCH_SEATS.
DEFAULT_SEATS = 32

#: What the control plane is allowed to do, set by ORCH_CONTROLS.
#:
#: The experiment compares the plane against no plane, and until this existed
#: there was no way to run the comparison: should_shed, the deadline check and
#: the seat queue had no switch, so every arm was a controls-on arm. A result
#: with nothing to compare it against says nothing about whether the plane
#: helps.
#:
#: Three settings rather than two, because "on" and "off" together cannot
#: attribute the difference. With admission and placement both off and both
#: on, a win could come from either, and the artefact would not say which.
#:
#: * "off"    - never refuse, never queue, pick round robin. A plain reverse
#:              proxy, which is what the plane has to beat.
#: * "admit"  - admission and the seat queue, but still round robin. Isolates
#:              what admission alone buys.
#: * "on"     - everything, including prefix-aware placement. The default.
CONTROL_MODES = ("off", "admit", "on")


class _NoQueue:
    """Stands in for a WorkerQueue when controls are off.

    Every release() call site stays as it is. Guarding each one instead is
    how one of them comes to be missed, and a missed release holds a seat for
    the life of the process.
    """

    def release(self) -> None:
        return None


_NO_QUEUE = _NoQueue()


class Gateway:

    def __init__(
        self,
        router: Router,
        tokens_per_min: int | None = None,
        tenant_tokens: dict[str, int] | None = None,
        join_log: JoinLog | None = None,
        seats: int | None = None,
        max_model_len: int | None = None,
    ) -> None:
        self.router = router
        # Must match the engine's --max-model-len. Kept here rather than read
        # from /metrics because vLLM does not export it, so the two are held
        # in step by the pin and by ORCH_MAX_MODEL_LEN, not by guesswork.
        mode = str(os.environ.get("ORCH_CONTROLS", "on")).strip().lower()
        if mode not in CONTROL_MODES:
            raise ValueError(
                f"ORCH_CONTROLS={mode!r}; expected one of {CONTROL_MODES}. "
                "A typo here would silently run a controls-on arm and label "
                "it as something else."
            )
        #: See CONTROL_MODES. Recorded on every join-log row, so an artefact
        #: cannot be read as the wrong arm.
        self.controls = mode
        self.max_model_len = int(
            os.environ.get("ORCH_MAX_MODEL_LEN", MAX_MODEL_LEN)
            if max_model_len is None
            else max_model_len
        )
        self.queues = QueueSet(
            int(os.environ.get("ORCH_SEATS", DEFAULT_SEATS)) if seats is None else seats
        )
        # Off unless a run asks for it (ORCH_JOIN_LOG). A unit test must not
        # append to a run's artefact.
        self.join_log = join_log if join_log is not None else joinlog_from_env()
        if tokens_per_min is None and os.environ.get("ORCH_TENANT_TOKENS_PER_MIN"):
            tokens_per_min = int(os.environ["ORCH_TENANT_TOKENS_PER_MIN"])
        if tokens_per_min is None:
            # Per-tenant policy, with a default for anyone unlisted.
            self.tokens_per_min = DEFAULT_TOKENS_PER_MIN
            self.tenant_tokens = dict(
                DEFAULT_TENANT_TOKENS if tenant_tokens is None else tenant_tokens
            )
        else:
            # An explicit int still means one cap for every tenant, so existing
            # callers keep meaning what they meant.
            self.tokens_per_min = int(tokens_per_min)
            self.tenant_tokens = dict(tenant_tokens or {})

    def limit_for(self, tenant: str) -> int:
        """Tokens per minute this tenant may spend."""
        return int(self.tenant_tokens.get(tenant, self.tokens_per_min))

    def refresh_metrics(self) -> None:
        METRICS.refresh_from_router(self.router)
        METRICS.observe_queues(self.queues)

    def handle(self, req: Request) -> Response:
        """Admit, place and queue one request, recording the join line once.

        The decision logic is `_decide`. This wrapper exists so that the
        request-level record is written on **every** path - admitted, shed,
        queued out, worker unreachable - from one place. Threading the write
        through six return statements is how one of them silently stops being
        recorded, and then "every inference call provably passed guard, admit,
        place and queue" becomes a claim rather than a check.
        """
        t0 = time.perf_counter()
        req.estimate_s = None
        resp = self._decide(req, t0)
        if self.join_log is not None:
            handoff = getattr(resp, "handoff", None)
            pod = None
            if handoff is not None:
                pod = getattr(getattr(handoff, "decode", None), "id", None) or getattr(
                    getattr(handoff, "prefill", None), "id", None
                )
            self.join_log.record(
                req,
                status=resp.status,
                reason=getattr(resp, "reason", None),
                pod=pod,
                gateway_s=time.perf_counter() - t0,
                estimate_s=req.estimate_s,
                controls=self.controls,
            )
        if getattr(req, "identity", None) is None:
            METRICS.inc_unattributed()
        return resp

    def _decide(self, req: Request, t0: float) -> Response:
        now = time.time()
        METRICS.inc_requests()
        if not req.tokens_measured:
            METRICS.inc_token_estimate_fallback()
        # Length first. A request that cannot fit the context window will not
        # fit at any load, so nothing is learned by measuring the fleet for
        # it, and a queue slot spent on it is a queue slot wasted.
        #
        # max_tokens counts: it is a RESERVATION the engine must honour, not
        # a hint. A 7,000-token prompt asking for 2,000 more does not fit an
        # 8,192 window even though the prompt alone would.
        want = int(req.prompt_tokens) + int(req.max_new_tokens)
        if self.max_model_len and want > self.max_model_len:
            return self._refused(
                req,
                "over_model_len",
                t0,
                now,
                f"{req.prompt_tokens} prompt + {req.max_new_tokens} reserved"
                f" exceeds the {self.max_model_len} token context window",
            )
        # over_model_len above this line is not a control. A request that
        # cannot fit the context window is refused by the engine too, so
        # letting it through would measure the engine's error path rather
        # than the absence of a control plane.
        admitting = self.controls != "off"
        if admitting and self._over_cap(req, now):
            return self._refused(req, "tenant_tokens", t0, now, "tenant tokens/min cap")

        fleet = self._publish_fleet(now)
        estimate = estimate_total(fleet, req.prompt_tokens, req.max_new_tokens) if fleet.replicas else None
        req.estimate_s = estimate
        if fleet.replicas and admitting:
            reason = should_shed(fleet, req.prompt_tokens + req.max_new_tokens)
            if reason is None and estimate is not None and estimate > req.timeout_s:
                reason = "deadline_unmeetable"
            if reason:
                return self._refused(req, reason, t0, now, reason, estimate)
        # Everything above this line is admission: the tenant cap, the fleet
        # publish, should_shed and the deadline check. Below it the request is
        # going to be served, so the clock changes meaning.
        admit_s = time.perf_counter() - t0

        if admitting:
            queued = self._queue_gate(req, now)
            if queued:
                return self._refused(req, queued, t0, now, queued, estimate)

        result = self.router.place(req)
        if isinstance(result, Shed):
            self._drop_queue(req.id)
            METRICS.inc_shed(result.reason, result.status)
            self._log(req, result.reason, result.status, now, result.retry_after_s)
            self.refresh_metrics()
            METRICS.observe_duration("gateway", time.perf_counter() - t0)
            return result.to_response()
        # Our own queue, in front of the worker Place chose. The request
        # waits here until a seat is free. It is never sent back to Place:
        # a bounce would throw away the prefix the placement was made for and
        # would hide the wait inside a retry.
        # With controls off there is no seat queue: the request goes straight
        # at the engine and waits in vLLM's own waiting set instead, which is
        # the behaviour the plane exists to improve on. A request waiting
        # there cannot be ordered, cannot be refused and cannot be reported.
        queue = self.queues.for_worker(result.decode.id) if admitting else _NO_QUEUE
        if admitting:
            expired = queue.acquire(
                request_id=req.id, tenant=req.tenant, timeout_s=req.timeout_s
            )
            if expired:
                self._drop_queue(req.id)
                return self._refused(
                    req, expired, t0, now, "waited past its own deadline", estimate
                )

        # The queue gate, the placement decision and the wait for a seat.
        # This is everything the gateway costs before the engine sees
        # anything at all.
        queue_s = max(0.0, (time.perf_counter() - t0) - admit_s)

        try:
            hop, completion = enqueue(result, req)
        except SliceOOM:
            queue.release()
            self._drop_queue(req.id)
            self._log(req, "slice_oom", 503, now, None)
            METRICS.observe_duration("gateway", time.perf_counter() - t0)
            return Response(
                status=503,
                error="slice_oom",
                body={"error": {"type": "slice_oom", "message": "gpumem slice exceeded"}},
            )
        except (OSError, TimeoutError, urllib.error.URLError):
            queue.release()
            self._drop_queue(req.id)
            METRICS.inc_shed("no_eligible_pod", 503)
            self._log(req, "no_eligible_pod", 503, now, 1)
            METRICS.observe_duration("gateway", time.perf_counter() - t0)
            return Shed(
                status=503,
                error="server_is_overloaded",
                reason="no_eligible_pod",
                message="worker unreachable",
            ).to_response()
        queue.release()
        self._drop_queue(req.id)
        self._remember(result, req)
        if req.evict_after and hop:
            bus = getattr(result.prefill, "bus", None) or getattr(result.decode, "bus", None)
            if bus is not None and hasattr(bus, "evict"):
                bus.evict(hop.get("src") or result.prefill.id, req.prefix_hash)
                bus.evict(hop.get("dst") or result.decode.id, req.prefix_hash)
        self._observe_ttft(req, completion, admit_s, queue_s)
        METRICS.inc_completed()
        METRICS.inc_place(req.capability or "text")
        self.refresh_metrics()
        METRICS.observe_duration("gateway", time.perf_counter() - t0)
        body: dict = {"id": req.id}
        if hop:
            body["kv_hop"] = hop
        if isinstance(completion, dict):
            for key in ("choices", "model", "usage"):
                if key in completion:
                    body[key] = completion[key]
            if completion.get("id"):
                body["completion_id"] = completion["id"]
        return Response(status=200, handoff=result, body=body)

    @staticmethod
    def _observe_ttft(
        req: Request,
        completion: dict | None,
        admit_s: float,
        queue_s: float,
    ) -> None:
        """Record our own TTFT, split three ways.

        `admit` and `queue` are always recorded, because the gateway always
        spends them. `engine` is recorded only when a first token actually
        arrived: a FakeWorker produces none, and a zero there would read as a
        fast engine rather than as no measurement.

        `total` is only meaningful with all three, so it follows `engine`.
        """
        METRICS.observe_ttft("admit", admit_s)
        METRICS.observe_ttft("queue", queue_s)
        engine_s = req.engine_ttft_s
        if engine_s is None and isinstance(completion, dict):
            engine_s = completion.get("ttft_s")
        if engine_s is None:
            return
        engine_s = float(engine_s)
        METRICS.observe_ttft("engine", engine_s)
        METRICS.observe_ttft("total", admit_s + queue_s + engine_s)

    def _over_cap(self, req: Request, now: float) -> bool:
        cost = int(req.prompt_tokens) + int(req.max_new_tokens)
        limit = self.limit_for(req.tenant)
        refill = limit / 60.0
        return not get_store().try_take(req.tenant, cost, limit, refill, now)

    def _publish_fleet(self, now: float):
        store = get_store()
        seen: set[str] = set()
        for worker in [*self.router.prefill, *self.router.decode]:
            if worker.id in seen:
                continue
            seen.add(worker.id)
            snap = worker.snapshot()
            current = store.get_replica(worker.id)
            if current is not None and current.from_engine:
                continue
            store.put_replica(_sample_from_snapshot(snap, now))
        store.retain(seen)
        return store.fleet(now)

    def _queue_gate(self, req: Request, now: float) -> str | None:
        store = get_store()
        # Sweep anything whose deadline has already passed. Each expiry is
        # logged under ITS OWN request id: it used to be recorded against
        # whichever request happened to trigger the sweep, which made the
        # error log name the wrong caller.
        for item in store.queue_items():
            if float(item["deadline"]) <= now:
                store.drop_queue(str(item["request_id"]))
                self._log_row(
                    request_id=str(item["request_id"]),
                    tenant=str(item.get("tenant") or "lab"),
                    reason="deadline_unmeetable",
                    status=429,
                    now=now,
                    retry=None,
                    estimate=float(item.get("estimate_s") or 0),
                )
        rate = store.note_arrival(now)
        if store.queue_items() and len(store.queue_items()) + 1 > queue_bound(rate, QUEUE_BUDGET_S, QUEUE_FLOOR):
            return "queue_depth"
        store.push_queue(
            {
                "request_id": req.id,
                "tenant": req.tenant,
                "deadline": now + req.timeout_s,
                "enqueued_at": now,
                "n_in": req.prompt_tokens,
                "n_out": req.max_new_tokens,
                "prefix_hash": req.prefix_hash,
            }
        )
        return None

    def _drop_queue(self, request_id: str) -> None:
        get_store().drop_queue(request_id)

    def _remember(self, result, req: Request) -> None:
        if not req.prefix_hash:
            return
        store = get_store()
        for worker in (result.prefill, result.decode):
            # The measured pool size, so the belief cannot claim more cached
            # tokens than the card can physically hold. None means the pool
            # was never measured, and nothing is trimmed on a guess.
            sample = store.get_replica(worker.id)
            store.remember_prefix(
                worker.id,
                req.prefix_hash,
                req.prompt_tokens,
                capacity_tokens=None if sample is None else sample.kv_capacity_tokens,
            )

    def _refused(
        self,
        req: Request,
        reason: str,
        t0: float,
        now: float,
        message: str,
        estimate: float | None = None,
    ) -> Response:
        status, retry, error = shed_status(reason)
        METRICS.inc_shed(reason, status)
        self._log(req, reason, status, now, retry, estimate)
        METRICS.observe_duration("gateway", time.perf_counter() - t0)
        # `type` is the OpenAI-shaped category that several reasons share;
        # `code` is which reason it actually was. Without `code` a client
        # counting refusals sees one invalid_request_error where the gateway
        # distinguishes over_model_len, bad_max_tokens and empty_prompt, and
        # one server_is_overloaded where it distinguishes no_headroom,
        # p99_spread and timeout_queue. Having reasons and not reporting
        # them is the same as not having them.
        body: dict = {"error": {"type": error, "code": reason, "message": message}}
        if estimate is not None:
            body["error"]["estimate_s"] = round(estimate, 4)
        headers: dict[str, str] = {}
        if retry is not None:
            headers["Retry-After"] = str(int(retry))
        return Response(status=status, error=error, reason=reason, headers=headers, body=body)

    def _log(
        self,
        req: Request,
        reason: str,
        status: int,
        now: float,
        retry: float | None,
        estimate: float | None = None,
    ) -> None:
        self._log_row(
            request_id=req.id,
            tenant=req.tenant,
            reason=reason,
            status=status,
            now=now,
            retry=retry,
            estimate=estimate,
        )

    @staticmethod
    def _log_row(
        *,
        request_id: str,
        tenant: str,
        reason: str,
        status: int,
        now: float,
        retry: float | None,
        estimate: float | None = None,
    ) -> None:
        event = {
            "ts": now,
            "status": int(status),
            "reason": reason,
            "tenant": tenant,
            "request_id": request_id,
            "retry_after": retry,
        }
        if estimate is not None:
            event["estimate_s"] = round(float(estimate), 4)
        get_store().log_error(event)


def _sample_from_snapshot(snap: Snapshot, now: float) -> ReplicaSample:
    age = max(0.0, float(snap.age_s))
    usage = None if snap.kv_free_ratio is None else max(0.0, 1.0 - float(snap.kv_free_ratio))
    return ReplicaSample(
        pod_id=snap.pod_id,
        scraped_at=now - age,
        running=float(snap.running or 0),
        waiting=float(snap.waiting or 0),
        kv_cache_usage=usage,
        kv_capacity_tokens=snap.kv_capacity_tokens,
        healthy=bool(snap.healthy) and age <= 5.0,
    )
