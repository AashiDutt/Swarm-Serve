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
    slow_workers,
)
from control.gateway.reserve import (
    DrainRate, Grant, Ledger, OutputEstimator, SLOGate, env_float,
)
from control.gateway.signals import PREFILL_TOKENS_PER_S, is_batch
from control.router.prefix_index import PrefixIndex
from control.router.router import Router, routing_mode
from control.observability.joinlog import JoinLog, from_env as joinlog_from_env
from control.gateway.types import Cancelled, Request, Response, Shed, SliceOOM, Snapshot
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
        self.discipline = os.environ.get("ORCH_QUEUE", "").strip().lower() or "priority"
        self.queues = QueueSet(
            int(os.environ.get("ORCH_SEATS", DEFAULT_SEATS)) if seats is None else seats,
            self.discipline,
        )
        #: Slow start of a worker that came back. Off: on the GPU (A7) it made
        #: the wait after a restart longer in both pairs of runs.
        self.slow_start = str(os.environ.get("ORCH_SLOW_START", "off")).strip().lower() == "on"
        self.routing = routing_mode()
        #: See reserve.py. One switch per technique, so a run can turn off
        #: exactly one of them.
        self.estimator = OutputEstimator(
            os.environ.get("ORCH_RESERVE", "").strip().lower() or "adaptive"
        )
        self.ledger = Ledger(self.max_model_len)
        self.prefill_rate = env_float("ORCH_PREFILL_TOKENS_PER_S", PREFILL_TOKENS_PER_S)
        self.slo = SLOGate(env_float("ORCH_TTFT_TARGET_S", 0.0))
        self.drain = DrainRate()
        self.prefixes = PrefixIndex()
        self.router.queue_for_full = self.controls != "off"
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
        METRICS.prefix_index = self.prefixes.snapshot()
        METRICS.slo_gate_closed = self.slo.refuses(time.time())
        METRICS.live_ttft_p95_s = self.slo.p95(time.time())
        METRICS.ttft_target_s = self.slo.target_s

    def arm(self) -> dict:
        """Every switch this gateway runs with, for the join log."""
        admitting = self.controls != "off"
        return {
            "routing": self.routing,
            "queue": self.discipline if admitting else "none",
            "reserve": self.estimator.mode if admitting else "none",
        }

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
        total_s = time.perf_counter() - t0
        if resp.status == 200:
            METRICS.observe_done(total_s, late=total_s > req.timeout_s)
        elif resp.reason in ("timeout_queue", "deadline_unmeetable"):
            METRICS.deadline_violations_total += 1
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
                arm=self.arm(),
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
        self._watch_restarts(fleet)
        # What the answer should take, not the most it may take. The tenant's
        # quota above still charges the maximum: a quota is a price, and this
        # is a prediction about memory.
        req.reserved_output = self.estimator.reserve(req) if admitting else req.max_new_tokens
        service = estimate = None
        if fleet.replicas:
            service = estimate = estimate_total(
                fleet, req.prompt_tokens, self.estimator.expect(req),
                prefill_rate=self.prefill_rate,
            )
            if admitting:
                queues = self.queues.items()
                ahead = min((q.depth for q in queues), default=0)
                estimate += self.drain.wait_s(ahead * max(1, len(queues)), now)
        req.estimate_s = estimate
        if fleet.replicas and admitting:
            reason = should_shed(
                fleet, req.prompt_tokens + req.reserved_output, reserving=True
            )
            req.avoid = slow_workers(fleet)
            if reason is None and is_batch(req.tenant):
                if self.slo.refuses(now):
                    reason = "ttft_slo"
                elif req.avoid:
                    reason = "p99_spread"
            # A worker in its slow start with no free seat. Only Place reads
            # this, and it still uses the worker if there is no other.
            req.avoid = {*req.avoid, *(q.worker_id for q in self.queues.items() if q.busy_ramp)}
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

        if not admitting or self.discipline == "fifo":
            # The engine schedules by priority too. An arm without the
            # priority queue must not get the same effect from the engine.
            req.priority = 0
        req.backlog = {q.worker_id: q.depth + q.held for q in self.queues.items()}
        if req.prefix_chain:
            req.matched = {
                w.id: min(self.prefixes.expected(w.id, req.prefix_chain), req.prompt_tokens)
                for w in {*self.router.prefill, *self.router.decode}
            }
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
        grant = Grant()
        expected = int((req.matched or {}).get(result.decode.id, 0))
        if admitting:
            short = ["kv"]

            def try_take() -> Grant | None:
                nonlocal grant
                got = self.ledger.take(
                    result.decode.id,
                    # The whole prompt, cached part included. Shared blocks
                    # are then counted once per request, which can only err
                    # towards waiting.
                    req.prompt_tokens + int(req.reserved_output or 0),
                    max(0, req.prompt_tokens - expected),
                    short,
                )
                if got is not None:
                    grant = got
                return got

            expired = queue.acquire(
                request_id=req.id,
                tenant=req.tenant,
                timeout_s=max(0.0, req.timeout_s - (time.time() - now)),
                service_s=min(service or 0.0, req.timeout_s / 2),
                try_take=try_take,
                cancelled=req.cancel.cancelled,
                short_of=lambda: short[0],
                waited=req.waited_on,
            )
            if expired == "cancelled":
                return self._cancelled(req, "queue", t0)
            if expired:
                self._drop_queue(req.id)
                return self._refused(
                    req, expired, t0, now, "waited past its own deadline", estimate
                )

        # The queue gate, the placement decision and the wait for a seat.
        # This is everything the gateway costs before the engine sees
        # anything at all.
        queue_s = max(0.0, (time.perf_counter() - t0) - admit_s)
        req.queue_s = queue_s
        req.on_first_token = grant.prefill_done
        METRICS.inc_dispatch(result.decode.id, self.routing, sticky=expected > 0)

        try:
            hop, completion = enqueue(result, req)
        except Cancelled:
            return self._cancelled(req, "engine", t0, result)
        except SliceOOM:
            self._drop_queue(req.id)
            self._log(req, "slice_oom", 503, now, None)
            METRICS.observe_duration("gateway", time.perf_counter() - t0)
            return Response(
                status=503,
                error="slice_oom",
                body={"error": {"type": "slice_oom", "message": "gpumem slice exceeded"}},
            )
        except (OSError, TimeoutError, urllib.error.URLError):
            if req.cancel.cancelled():
                return self._cancelled(req, "engine", t0, result)
            self._drop_queue(req.id)
            if admitting:
                queue.note(ok=False)
            METRICS.inc_shed("no_eligible_pod", 503)
            self._log(req, "no_eligible_pod", 503, now, 1)
            METRICS.observe_duration("gateway", time.perf_counter() - t0)
            return Shed(
                status=503,
                error="server_is_overloaded",
                reason="no_eligible_pod",
                message="worker unreachable",
            ).to_response()
        finally:
            # One place, so no way of ending can keep a seat or a lease.
            grant.release()
            queue.release()
        self._drop_queue(req.id)
        status = completion.get("error_status") if isinstance(completion, dict) else None
        if status:
            # The engine refused it. It used to come back as a 200 with the
            # error text as the answer, and count as a served request.
            message = completion["choices"][0]["message"]["content"]
            self._log(req, "engine_rejected", status, now, None)
            METRICS.inc_shed("engine_rejected", status)
            return Response(
                status=status, error="invalid_request_error", reason="engine_rejected",
                body={"error": {"type": "invalid_request_error",
                                "code": "engine_rejected", "message": message}},
            )
        self.drain.note(time.time())
        if admitting:
            queue.note(ok=True, slow=0 < self.slo.target_s < (req.engine_ttft_s or 0.0))
        self._remember(result, req, expected)
        if req.evict_after and hop:
            bus = getattr(result.prefill, "bus", None) or getattr(result.decode, "bus", None)
            if bus is not None and hasattr(bus, "evict"):
                bus.evict(hop.get("src") or result.prefill.id, req.prefix_hash)
                bus.evict(hop.get("dst") or result.decode.id, req.prefix_hash)
        self._observe_ttft(req, completion, admit_s, queue_s)
        if req.engine_ttft_s is not None and not is_batch(req.tenant):
            self.slo.observe(admit_s + queue_s + req.engine_ttft_s, time.time())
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
        if completion.get("tpot_s") is not None:
            METRICS.observe_tpot(completion["tpot_s"])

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

    def _watch_restarts(self, fleet) -> None:
        for r in fleet.replicas:
            if r.from_engine and self.prefixes.observe_process(
                r.pod_id, started=r.started_at, counter=r.ttft_count, healthy=r.healthy
            ):
                METRICS.worker_restarts_total += 1
                if self.slow_start:
                    self.queues.for_worker(r.pod_id).slow_start()

    def _cancelled(self, req: Request, stage: str, t0: float, handoff=None) -> Response:
        """The caller left. 499 is nginx's code for it; nobody receives it, but
        the join log must not file it as served, refused or failed."""
        self._drop_queue(req.id)
        METRICS.cancelled_total[stage] += 1
        METRICS.observe_duration("gateway", time.perf_counter() - t0)
        return Response(status=499, error="client_closed_request", reason="cancelled",
                        handoff=handoff, body={"error": {"type": "client_closed_request"}})

    def _remember(self, result, req: Request, expected: int = 0) -> None:
        if req.output_tokens is not None:
            self.estimator.observe(req, req.output_tokens)
            METRICS.observe_reservation(
                asked=req.max_new_tokens, held=req.reserved_output or req.max_new_tokens,
                used=req.output_tokens,
            )
        if req.matched is not None:
            wid = result.decode.id
            sample = get_store().get_replica(wid)
            capacity = None if sample is None else sample.kv_capacity_tokens
            self.prefixes.record(wid, req.prefix_chain, capacity)
            if req.cached_tokens is not None:
                ghost = self.prefixes.verify(
                    wid, req.prefix_chain, expected, req.cached_tokens, time.time()
                )
                # Correcting the record drops blocks this request has just
                # prefilled again, so put them back.
                self.prefixes.record(wid, req.prefix_chain, capacity)
                METRICS.observe_prefix(expected, req.cached_tokens, req.prompt_tokens, ghost)
            return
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
