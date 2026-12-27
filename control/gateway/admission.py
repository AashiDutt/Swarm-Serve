from __future__ import annotations

import time
import urllib.error

from control.gateway.queue import enqueue
from control.gateway.metrics import METRICS
from control.gateway.signals import (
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
DEFAULT_TOKENS_PER_MIN = 20_000


class Gateway:

    def __init__(
        self,
        router: Router,
        tokens_per_min: int | None = None,
        tenant_tokens: dict[str, int] | None = None,
        join_log: JoinLog | None = None,
    ) -> None:
        self.router = router
        # Off unless a run asks for it (ORCH_JOIN_LOG). A unit test must not
        # append to a run's artefact.
        self.join_log = join_log if join_log is not None else joinlog_from_env()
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
            )
        if getattr(req, "identity", None) is None:
            METRICS.inc_unattributed()
        return resp

    def _decide(self, req: Request, t0: float) -> Response:
        now = time.time()
        METRICS.inc_requests()
        if not req.tokens_measured:
            METRICS.inc_token_estimate_fallback()
        if self._over_cap(req, now):
            return self._refused(req, "tenant_tokens", t0, now, "tenant tokens/min cap")

        fleet = self._publish_fleet(now)
        estimate = estimate_total(fleet, req.prompt_tokens, req.max_new_tokens) if fleet.replicas else None
        req.estimate_s = estimate
        if fleet.replicas:
            reason = should_shed(fleet, req.prompt_tokens + req.max_new_tokens)
            if reason is None and estimate is not None and estimate > req.timeout_s:
                reason = "deadline_unmeetable"
            if reason:
                return self._refused(req, reason, t0, now, reason, estimate)
        # Everything above this line is admission: the tenant cap, the fleet
        # publish, should_shed and the deadline check. Below it the request is
        # going to be served, so the clock changes meaning.
        admit_s = time.perf_counter() - t0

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
        # The queue gate and the placement decision. This is the wait the
        # gateway imposes before the engine has seen anything at all.
        queue_s = max(0.0, (time.perf_counter() - t0) - admit_s)

        try:
            hop, completion = enqueue(result, req)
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
        for item in store.queue_items():
            if float(item["deadline"]) <= now:
                store.drop_queue(str(item["request_id"]))
                self._log(req, "deadline_unmeetable", 429, now, None, float(item.get("estimate_s") or 0))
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
        body: dict = {"error": {"type": error, "message": message}}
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
        event = {
            "ts": now,
            "status": int(status),
            "reason": reason,
            "tenant": req.tenant,
            "request_id": req.id,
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
