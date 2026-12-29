from __future__ import annotations

from collections import defaultdict, deque
from typing import Iterable

from control.gateway.types import Snapshot

SHED_REASONS = frozenset(
    {
        "tenant_tokens",
        "timeout_queue",
        "kv_free",
        "kv_pressure",
        "queue_depth",
        "no_headroom",
        "no_signal",
        "deadline_unmeetable",
        "over_model_len",
        "p99_spread",
        "ttft_slo",
        "engine_rejected",
        "no_eligible_pod",
        "slice_oom",
    }
)

LATENCY_BUCKETS = (
    0.005,
    0.01,
    0.025,
    0.05,
    0.1,
    0.25,
    0.5,
    1.0,
    2.5,
    5.0,
    10.0,
    30.0,
)

#: How many recent TTFT samples back orch_ttft_cv2. Wide enough that one
#: slow turn does not move it, narrow enough that it follows the phase being
#: run rather than averaging a whole session together.
CV2_WINDOW = 512

STAGES = ("gateway", "pick", "local", "overflow", "e2e")

# Our own TTFT, split into the three spans the gateway can be held to.
#
# `vllm:time_to_first_token_seconds` starts when the ENGINE accepts the
# request. Everything this project does - guard, admit, place, queue - has
# already happened by then, so the engine's own histogram cannot show whether
# admission control helped or hurt. These four series can.
#
#   admit   t0 -> the shed decisions are made
#   queue   that point -> the request is handed to a worker
#   engine  the worker's first token, as the stream reports it
#   total   the three added together, which is what a user waits
TTFT_STAGES = ("admit", "queue", "engine", "total")

# TTFT lives in the tens of milliseconds for admit and queue, and in the
# hundreds for the engine. LATENCY_BUCKETS starts at 5 ms, which puts every
# admit decision in one bucket and makes a p99 of them meaningless.
TTFT_BUCKETS = (
    0.0005,
    0.001,
    0.0025,
    0.005,
    0.01,
    0.025,
    0.05,
    0.1,
    0.25,
    0.5,
    1.0,
    2.5,
    5.0,
    10.0,
)

TTLC_BUCKETS = (0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 15.0, 30.0, 60.0, 120.0)

LEASE_STATES = ("reserved", "admitted", "in_flight", "released", "expired")


def lease_lines() -> list[str]:
    """The three lease series §7 of the plan requires.

    Read from the store at scrape time rather than mirrored in this process:
    there can be more than one gateway worker, and a per-process mirror would
    report a fraction of the fleet's leases as the whole of it.

    `orch_capacity_reserved_tokens` and `orch_capacity_inflight_tokens` are
    separate series on purpose. Admission subtracts both from headroom, and
    acceptance criterion 6 is that they are counted once each; two gauges that
    sum to the held total is what makes double accounting visible rather than
    plausible.
    """
    from control.store.cache import get_store

    store = get_store()
    counts = store.lease_transitions() if hasattr(store, "lease_transitions") else {}
    workers = store.lease_workers() if hasattr(store, "lease_workers") else []
    lines = [
        "# HELP orch_capacity_lease_total Capacity lease transitions by the state"
        " entered",
        "# TYPE orch_capacity_lease_total counter",
    ]
    for state in LEASE_STATES:
        lines.append(
            f'orch_capacity_lease_total{{state="{state}"}} {int(counts.get(state, 0))}'
        )
    reserved = [
        "# HELP orch_capacity_reserved_tokens Tokens held by leases not yet in"
        " flight (reserved plus admitted)",
        "# TYPE orch_capacity_reserved_tokens gauge",
    ]
    inflight = [
        "# HELP orch_capacity_inflight_tokens Tokens held by requests now"
        " generating. A TTL never reclaims these",
        "# TYPE orch_capacity_inflight_tokens gauge",
    ]
    if not workers:
        # A metric with no series looks like a broken exporter. Say zero.
        reserved.append('orch_capacity_reserved_tokens{pod=""} 0')
        inflight.append('orch_capacity_inflight_tokens{pod=""} 0')
    for worker in workers:
        held = store.held_tokens(worker)
        waiting = int(held.get("reserved", 0)) + int(held.get("admitted", 0))
        reserved.append(f'orch_capacity_reserved_tokens{{pod="{worker}"}} {waiting}')
        inflight.append(
            f'orch_capacity_inflight_tokens{{pod="{worker}"}} '
            f'{int(held.get("in_flight", 0))}'
        )
    return lines + reserved + inflight


class Histogram:
    def __init__(self, buckets: tuple[float, ...] = LATENCY_BUCKETS) -> None:
        self.buckets = buckets
        self.counts = [0] * len(buckets)
        self.inf = 0
        self.sum = 0.0
        self.count = 0

    def observe(self, seconds: float) -> None:
        value = max(0.0, float(seconds))
        self.sum += value
        self.count += 1
        for i, bound in enumerate(self.buckets):
            if value <= bound:
                self.counts[i] += 1
                return
        self.inf += 1

    def render(self, name: str, labels: str = "", *, include_type: bool = True) -> list[str]:
        prefix = f"{labels}," if labels else ""
        lines = [f"# TYPE {name} histogram"] if include_type else []
        cumulative = 0
        for bound, n in zip(self.buckets, self.counts):
            cumulative += n
            lines.append(f'{name}_bucket{{{prefix}le="{bound}"}} {cumulative}')
        cumulative += self.inf
        lines.append(f'{name}_bucket{{{prefix}le="+Inf"}} {cumulative}')
        if labels:
            lines.append(f"{name}_sum{{{labels}}} {self.sum}")
            lines.append(f"{name}_count{{{labels}}} {self.count}")
        else:
            lines.append(f"{name}_sum {self.sum}")
            lines.append(f"{name}_count {self.count}")
        return lines

class Metrics:
    def __init__(self) -> None:
        self.requests_total = 0
        self.shed_total: dict[tuple[str, int], int] = defaultdict(int)
        self.guard_refused_total: dict[str, int] = defaultdict(int)
        self.pick_total = 0
        self.pick_unknown_snapshot_total = 0
        self.sticky_total = 0
        self.tokens_in_flight = {"prefill": 0, "decode": 0}
        self.kv_free_ratio = 0.0
        self.planner_desired = {"prefill": 0, "decode": 0}
        self.overflow_total = 0
        self.overflow_failed_total = 0
        self.overflow_would_total = 0
        self.completed_total = 0
        self.kv_transfer_total = 0
        self.kv_transfer_tokens = 0
        self.kv_evict_total = 0
        # Prefix records dropped because the pool cannot physically hold what
        # we believed was cached. Each one is a hit the router would have
        # scored on data the engine had already evicted.
        self.prefix_ghost_total = 0
        # The two booleans nobody logs. A 200 with prose where a patch was
        # asked for is a served request and a failed turn, and every other
        # series on this page counts it as a success.
        self.answers_total = 0
        self.parse_ok_total = 0
        self.needs_human_total = 0
        # How often a gate fired on the len//4 character heuristic rather
        # than a token count the caller measured. Every admission decision
        # rests on this number, so its provenance has to be visible.
        self.token_estimate_fallback_total = 0
        # Requests that arrived with no X-Agent-ID. They cannot be joined to
        # any agent trace, so this is the honest denominator for acceptance
        # criterion 1 rather than a number that is assumed to be zero.
        self.requests_unattributed_total = 0
        self.place_total: dict[str, int] = defaultdict(int)
        #: Requests handed to an engine. A refused request must not be here.
        self.dispatch_total: dict[tuple[str, str], int] = defaultdict(int)
        self.dispatch_warm_total = 0
        self.cancelled_total: dict[str, int] = {"queue": 0, "engine": 0}
        self.deadline_violations_total = 0
        self.worker_restarts_total = 0
        self.slo_gate_closed = False
        # Output tokens: what callers allowed, what was reserved, what came.
        self.reserve_tokens = {"asked": 0, "held": 0, "used": 0}
        self.reserve_overrun_total = 0
        # Prompt tokens: expected in cache, really cached, and in total.
        self.prefix_tokens = {"expected": 0, "cached": 0, "prompt": 0}
        self.prefix_ghost_tokens = 0
        self.prefix_index: dict[str, dict] = {}
        self.tpot = Histogram(TTFT_BUCKETS)
        self.ttlc = Histogram(TTLC_BUCKETS)
        self.latency: dict[str, Histogram] = {stage: Histogram() for stage in STAGES}
        self.ttft: dict[str, Histogram] = {
            stage: Histogram(TTFT_BUCKETS) for stage in TTFT_STAGES
        }
        # Raw total-TTFT samples, kept so that Cv2 can be computed at all:
        # a histogram cannot give it back, because the bucket edges have
        # already thrown the spread away.
        #
        # A SLIDING WINDOW, not the whole run. A dry run that drove three
        # load levels through one gateway read Cv2 = 3.45 from the lifetime
        # list while each phase on its own was between 0.3 and 1.3. That
        # number was measuring the difference between the phases, not the
        # burstiness within any of them. The authoritative per-phase figure
        # comes from control.observability.analyse over that phase's own
        # artefact; this gauge is for watching one phase as it runs.
        self.ttft_samples: deque[float] = deque(maxlen=CV2_WINDOW)
        self.replicas: dict[str, list[Snapshot]] = {"prefill": [], "decode": []}
        # Our queues, one row per worker: (depth, held, admitted, expired,
        # wait_seconds). Read from the gateway's QueueSet at scrape time.
        self.queues: dict[str, tuple[int, int, int, int, float]] = {}
        # Per worker: (seats open now, seconds waited by reason).
        self.queue_limits: dict[str, tuple[int, dict[str, float]]] = {}
        # The rolling p95 that the SLO gate acts on. None: too few answers.
        self.live_ttft_p95_s: float | None = None
        self.ttft_target_s = 0.0

    def inc_requests(self) -> None:
        self.requests_total += 1

    def inc_token_estimate_fallback(self) -> None:
        self.token_estimate_fallback_total += 1

    def inc_unattributed(self) -> None:
        self.requests_unattributed_total += 1

    def inc_shed(self, reason: str, code: int) -> None:
        if reason not in SHED_REASONS:
            reason = "no_eligible_pod"
        self.shed_total[(reason, int(code))] += 1

    def inc_guard_refused(self, reason: str) -> None:
        self.guard_refused_total[reason] += 1

    def inc_pick(self) -> None:
        self.pick_total += 1

    def inc_unknown_snapshot(self) -> None:
        self.pick_unknown_snapshot_total += 1

    def inc_sticky(self) -> None:
        self.sticky_total += 1

    def inc_place(self, capability: str) -> None:
        self.place_total[capability or "text"] += 1

    def set_in_flight(self, phase: str, n: int) -> None:
        self.tokens_in_flight[phase] = int(n)

    def set_kv_free(self, ratio: float) -> None:
        self.kv_free_ratio = float(ratio)

    def set_desired(self, pool: str, n: int) -> None:
        self.planner_desired[pool] = int(n)

    def inc_overflow(self) -> None:
        self.overflow_total += 1

    def inc_completed(self) -> None:
        self.completed_total += 1

    def inc_kv_transfer(self, tokens: int) -> None:
        self.kv_transfer_total += 1
        self.kv_transfer_tokens += int(tokens)

    def inc_kv_evict(self, n: int = 1) -> None:
        self.kv_evict_total += int(n)

    def inc_prefix_ghost(self, n: int = 1) -> None:
        self.prefix_ghost_total += int(n)

    def inc_dispatch(self, pod: str, routing: str, *, sticky: bool) -> None:
        self.dispatch_total[(pod, routing)] += 1
        if sticky:
            self.dispatch_warm_total += 1

    def observe_done(self, seconds: float, *, late: bool) -> None:
        self.ttlc.observe(seconds)
        if late:
            self.deadline_violations_total += 1

    def observe_tpot(self, seconds: float) -> None:
        self.tpot.observe(seconds)

    def observe_reservation(self, *, asked: int, held: int, used: int) -> None:
        self.reserve_tokens["asked"] += int(asked)
        self.reserve_tokens["held"] += int(held)
        self.reserve_tokens["used"] += int(used)
        if used > held:
            self.reserve_overrun_total += 1

    def observe_prefix(self, expected: int, cached: int, prompt: int, ghost: int) -> None:
        self.prefix_tokens["expected"] += int(expected)
        self.prefix_tokens["cached"] += int(cached)
        self.prefix_tokens["prompt"] += int(prompt)
        if ghost:
            self.prefix_ghost_total += 1
            self.prefix_ghost_tokens += int(ghost)

    def _control_lines(self) -> list[str]:
        lines = ["# TYPE orch_dispatch_total counter"]
        if not self.dispatch_total:
            lines.append('orch_dispatch_total{pod="",routing=""} 0')
        for (pod, routing), n in sorted(self.dispatch_total.items()):
            lines.append(f'orch_dispatch_total{{pod="{pod}",routing="{routing}"}} {n}')
        lines += [
            # No labels, so it is there from zero. A labelled series starts at its
            # first request, and rate() does not see that one.
            "# TYPE orch_dispatch_all_total counter",
            f"orch_dispatch_all_total {sum(self.dispatch_total.values())}",
            "# HELP orch_dispatch_warm_total Dispatches to a worker that should"
            " already hold part of the prompt",
            "# TYPE orch_dispatch_warm_total counter",
            f"orch_dispatch_warm_total {self.dispatch_warm_total}",
            "# TYPE orch_cancelled_total counter",
        ]
        for stage, n in self.cancelled_total.items():
            lines.append(f'orch_cancelled_total{{stage="{stage}"}} {n}')
        lines += [
            "# TYPE orch_deadline_violations_total counter",
            f"orch_deadline_violations_total {self.deadline_violations_total}",
            "# TYPE orch_worker_restarts_total counter",
            f"orch_worker_restarts_total {self.worker_restarts_total}",
            "# HELP orch_slo_gate_closed 1 while background work is refused"
            " because live users miss their TTFT target",
            "# TYPE orch_slo_gate_closed gauge",
            f"orch_slo_gate_closed {int(self.slo_gate_closed)}",
            "# HELP orch_live_ttft_p95_seconds p95 over the last minute, live"
            " users only. NaN with fewer than 30 answers",
            "# TYPE orch_live_ttft_p95_seconds gauge",
            f"orch_live_ttft_p95_seconds "
            f"{'NaN' if self.live_ttft_p95_s is None else self.live_ttft_p95_s}",
            "# TYPE orch_ttft_target_seconds gauge",
            f"orch_ttft_target_seconds {self.ttft_target_s}",
            "# HELP orch_output_tokens_total Output tokens callers allowed"
            " (asked), the gateway reserved (held) and the engine wrote (used)",
            "# TYPE orch_output_tokens_total counter",
        ]
        for kind, n in self.reserve_tokens.items():
            lines.append(f'orch_output_tokens_total{{kind="{kind}"}} {n}')
        lines += [
            "# TYPE orch_reserve_overrun_total counter",
            f"orch_reserve_overrun_total {self.reserve_overrun_total}",
            "# HELP orch_prefix_tokens_total Prompt tokens we expected the"
            " engine to have cached, that it had cached, and in total",
            "# TYPE orch_prefix_tokens_total counter",
        ]
        for kind, n in self.prefix_tokens.items():
            lines.append(f'orch_prefix_tokens_total{{kind="{kind}"}} {n}')
        lines += [
            "# TYPE orch_prefix_ghost_tokens_total counter",
            f"orch_prefix_ghost_tokens_total {self.prefix_ghost_tokens}",
            "# TYPE orch_prefix_index_tokens gauge",
            "# TYPE orch_worker_generation gauge",
        ]
        for pod, row in sorted(self.prefix_index.items()):
            lines.append(f'orch_prefix_index_tokens{{pod="{pod}"}} {row["tokens"]}')
            lines.append(f'orch_worker_generation{{pod="{pod}"}} {row["generation"]}')
        lines += self.tpot.render("orch_tpot_seconds")
        lines += self.ttlc.render("orch_ttlc_seconds")
        return lines

    def inc_answer(self, *, parse_ok: bool, needs_human: bool) -> None:
        self.answers_total += 1
        if parse_ok:
            self.parse_ok_total += 1
        if needs_human:
            self.needs_human_total += 1

    def observe_duration(self, stage: str, seconds: float) -> None:
        if stage not in self.latency:
            self.latency[stage] = Histogram()
        self.latency[stage].observe(seconds)

    def observe_ttft(self, stage: str, seconds: float) -> None:
        if stage not in self.ttft:
            self.ttft[stage] = Histogram(TTFT_BUCKETS)
        self.ttft[stage].observe(seconds)
        if stage == "total":
            self.ttft_samples.append(max(0.0, float(seconds)))

    def ttft_cv2(self) -> float:
        """Squared coefficient of variation of total TTFT.

        Cv2 = variance / mean^2. The queueing deck's point is that the latency
        multiplier at utilisation rho is not 1/(1-rho) but
        1 + rho/(1-rho) x (Ca2+Cs2)/2, which is why a cluster at 80% can be
        14x rather than 5x. This number is neither Ca2 nor Cs2: TTFT contains
        the waiting. It shows spread and must not go into that formula.

        Returns 0.0 with fewer than two samples, because one sample has no
        spread and reporting a number for it would be a fabrication.
        """
        n = len(self.ttft_samples)
        if n < 2:
            return 0.0
        mean = sum(self.ttft_samples) / n
        if mean <= 0:
            return 0.0
        var = sum((x - mean) ** 2 for x in self.ttft_samples) / (n - 1)
        return var / (mean * mean)

    def observe_replicas(self, pool: str, workers: Iterable[object]) -> None:
        snaps: list[Snapshot] = []
        for worker in workers:
            try:
                snap = worker.snapshot()
            except Exception:
                snap = Snapshot(pod_id=getattr(worker, "id", "unknown"), age_s=0.0, healthy=False)
            snaps.append(snap)
        key = "decode" if pool in ("decode", "vision") else "prefill"
        self.replicas[key] = snaps
        self.set_in_flight(key, sum(int(s.tokens_in_flight or 0) for s in snaps))
        frees = [float(s.kv_free_ratio) for s in snaps if s.kv_free_ratio is not None]
        if frees:
            self.set_kv_free(min(frees))

    def observe_queues(self, queue_set: object) -> None:
        rows: dict[str, tuple[int, int, int, int, float]] = {}
        for queue in getattr(queue_set, "items", lambda: [])():
            rows[queue.worker_id] = (
                queue.depth,
                queue.held,
                queue.admitted_total,
                queue.expired_total,
                queue.wait_seconds_total,
            )
        self.queues = rows
        self.queue_limits = {
            q.worker_id: (q.limit, dict(q.waited_on))
            for q in getattr(queue_set, "items", lambda: [])()
        }

    def refresh_from_router(self, router: object) -> None:
        prefill = getattr(router, "prefill", ())
        decode = getattr(router, "decode", ())
        self.observe_replicas("prefill", prefill)
        self.observe_replicas("decode", decode)

    def profile_summary(self) -> list[str]:
        lines = [
            f"{'stage':<10} {'count':>7} {'sum_s':>10} {'avg_ms':>10}",
            f"{'-'*10} {'-'*7} {'-'*10} {'-'*10}",
        ]
        for stage in STAGES:
            hist = self.latency.get(stage) or Histogram()
            avg_ms = (hist.sum / hist.count * 1000.0) if hist.count else 0.0
            lines.append(f"{stage:<10} {hist.count:>7} {hist.sum:>10.3f} {avg_ms:>10.1f}")
        lines.append("")
        lines.append(
            f"requests={self.requests_total} completed={self.completed_total} "
            f"picks={self.pick_total} sticky={self.sticky_total} overflow={self.overflow_total}"
        )
        return lines

    def reset(self) -> None:
        self.__init__()
        from control.router.trace import TRACES

        TRACES.reset()

    def render(self) -> str:
        lines = [
            "# TYPE orch_requests_total counter",
            f"orch_requests_total {self.requests_total}",
            "# TYPE orch_shed_total counter",
        ]
        if not self.shed_total:
            lines.append('orch_shed_total{reason="no_eligible_pod",code="503"} 0')
        for (reason, code), n in sorted(self.shed_total.items()):
            lines.append(f'orch_shed_total{{reason="{reason}",code="{code}"}} {n}')
        lines += ["# HELP orch_guard_rejected_total Refused before admission. Not in orch_requests_total",
                  "# TYPE orch_guard_rejected_total counter"]
        for reason, n in sorted(self.guard_refused_total.items()):
            lines.append(f'orch_guard_rejected_total{{reason="{reason}"}} {n}')
        lines += [
            "# TYPE orch_pick_total counter",
            f"orch_pick_total {self.pick_total}",
            "# TYPE orch_pick_unknown_snapshot_total counter",
            f"orch_pick_unknown_snapshot_total {self.pick_unknown_snapshot_total}",
            "# TYPE orch_sticky_total counter",
            f"orch_sticky_total {self.sticky_total}",
            "# TYPE orch_tokens_in_flight gauge",
            f'orch_tokens_in_flight{{phase="prefill"}} {self.tokens_in_flight["prefill"]}',
            f'orch_tokens_in_flight{{phase="decode"}} {self.tokens_in_flight["decode"]}',
            "# TYPE orch_kv_free_ratio gauge",
            f"orch_kv_free_ratio {self.kv_free_ratio}",
            "# TYPE orch_planner_desired_replicas gauge",
            f'orch_planner_desired_replicas{{pool="prefill"}} {self.planner_desired["prefill"]}',
            f'orch_planner_desired_replicas{{pool="decode"}} {self.planner_desired["decode"]}',
            "# TYPE orch_overflow_total counter",
            f"orch_overflow_total {self.overflow_total}",
            "# HELP orch_overflow_failed_total Sent out, but the remote endpoint gave no answer",
            "# TYPE orch_overflow_failed_total counter",
            f"orch_overflow_failed_total {self.overflow_failed_total}",
            "# HELP orch_overflow_would_total Would have left. No endpoint is set, so nothing was sent",
            "# TYPE orch_overflow_would_total counter",
            f"orch_overflow_would_total {self.overflow_would_total}",
            "# TYPE orch_completed_total counter",
            f"orch_completed_total {self.completed_total}",
            "# TYPE orch_kv_transfer_total counter",
            f"orch_kv_transfer_total {self.kv_transfer_total}",
            "# TYPE orch_kv_transfer_tokens counter",
            f"orch_kv_transfer_tokens {self.kv_transfer_tokens}",
            "# TYPE orch_kv_evict_total counter",
            f"orch_kv_evict_total {self.kv_evict_total}",
            "# HELP orch_prefix_ghost_total Prefix records dropped because the"
            " believed cache exceeded the measured KV pool. Each is a hit the"
            " router would have scored on data the engine had already evicted",
            "# TYPE orch_prefix_ghost_total counter",
            f"orch_prefix_ghost_total {self.prefix_ghost_total}",
            "# HELP orch_answers_total Agent replies the application judged."
            " The denominator for the two series below",
            "# TYPE orch_answers_total counter",
            f"orch_answers_total {self.answers_total}",
            "# HELP orch_parse_ok_total Replies that had the shape the caller"
            " asked for. A 200 carrying prose where a patch was wanted counts"
            " here as a failure and everywhere else as a success",
            "# TYPE orch_parse_ok_total counter",
            f"orch_parse_ok_total {self.parse_ok_total}",
            "# HELP orch_needs_human_total Replies where the agent gave up,"
            " asked a question or refused. Well-formed prose, and a failed turn",
            "# TYPE orch_needs_human_total counter",
            f"orch_needs_human_total {self.needs_human_total}",
            "# HELP orch_token_estimate_fallback_total Gate decisions made on the"
            " len//4 character heuristic because the caller sent no token count",
            "# TYPE orch_token_estimate_fallback_total counter",
            f"orch_token_estimate_fallback_total {self.token_estimate_fallback_total}",
            "# HELP orch_requests_unattributed_total Requests with no X-Agent-ID,"
            " which cannot be joined to any agent trace",
            "# TYPE orch_requests_unattributed_total counter",
            f"orch_requests_unattributed_total {self.requests_unattributed_total}",
            "# TYPE orch_place_total counter",
        ]
        if not self.place_total:
            lines.append('orch_place_total{capability="text"} 0')
        for cap, n in sorted(self.place_total.items()):
            lines.append(f'orch_place_total{{capability="{cap}"}} {n}')
        first = True
        for stage in STAGES:
            hist = self.latency.get(stage) or Histogram()
            lines += hist.render(
                "orch_request_duration_seconds",
                f'stage="{stage}"',
                include_type=first,
            )
            first = False
        lines += [
            "# HELP orch_ttft_seconds Our own time to first token, split by the"
            " span that produced it. The engine's own histogram starts after"
            " admit, place and queue, so it cannot show their cost",
        ]
        first = True
        for stage in TTFT_STAGES:
            hist = self.ttft.get(stage) or Histogram(TTFT_BUCKETS)
            lines += hist.render(
                "orch_ttft_seconds",
                f'stage="{stage}"',
                include_type=first,
            )
            first = False
        lines += [
            "# HELP orch_ttft_cv2 Squared coefficient of variation of total"
            " TTFT over the last 512 requests. Above 1 the queue is burstier"
            " than Poisson and the latency multiplier at a given utilisation"
            " is worse than 1/(1-p). A sliding window: across a phase change"
            " a lifetime figure measures the change, not the burstiness",
            "# TYPE orch_ttft_cv2 gauge",
            f"orch_ttft_cv2 {self.ttft_cv2()}",
            "# TYPE orch_replica_healthy gauge",
            "# TYPE orch_replica_saturating gauge",
            "# TYPE orch_replica_kv_free_ratio gauge",
            "# TYPE orch_replica_tokens_in_flight gauge",
            "# TYPE orch_replica_waiting gauge",
            "# TYPE orch_replica_running gauge",
            "# TYPE orch_replica_queue_depth gauge",
            "# TYPE orch_replica_active_requests gauge",
        ]
        any_replica = False
        for pool, snaps in (("prefill", self.replicas["prefill"]), ("decode", self.replicas["decode"])):
            for snap in snaps:
                any_replica = True
                labels = f'pool="{pool}",pod="{snap.pod_id}"'
                lines.append(f'orch_replica_healthy{{{labels}}} {1 if snap.healthy else 0}')
                lines.append(f'orch_replica_saturating{{{labels}}} {1 if snap.saturating else 0}')
                if snap.kv_free_ratio is not None:
                    lines.append(f'orch_replica_kv_free_ratio{{{labels}}} {snap.kv_free_ratio}')
                if snap.kv_capacity_tokens:
                    lines.append(
                        f'orch_replica_kv_capacity_tokens{{{labels}}} {snap.kv_capacity_tokens}'
                    )
                if snap.tokens_in_flight is not None:
                    lines.append(f'orch_replica_tokens_in_flight{{{labels}}} {snap.tokens_in_flight}')
                if snap.waiting is not None:
                    lines.append(f'orch_replica_waiting{{{labels}}} {snap.waiting}')
                if snap.running is not None:
                    lines.append(f'orch_replica_running{{{labels}}} {snap.running}')
                if snap.queue_depth is not None:
                    lines.append(f'orch_replica_queue_depth{{{labels}}} {snap.queue_depth}')
                if snap.active_requests is not None:
                    lines.append(f'orch_replica_active_requests{{{labels}}} {snap.active_requests}')
        if not any_replica:
            lines.append('orch_replica_healthy{pool="prefill",pod="none"} 0')
        lines += [
            "# HELP orch_gateway_queue_depth Requests waiting in OUR queue for"
            " a seat on this worker. vllm:num_requests_waiting counts the"
            " engine's own waiting set, which is a different queue",
            "# TYPE orch_gateway_queue_depth gauge",
            "# TYPE orch_gateway_queue_seats_held gauge",
            "# TYPE orch_gateway_queue_admitted_total counter",
            "# TYPE orch_gateway_queue_expired_total counter",
            "# TYPE orch_gateway_queue_wait_seconds_total counter",
        ]
        if not self.queues:
            lines.append('orch_gateway_queue_depth{pod=""} 0')
        for pod, (depth, held, admitted, expired, waited) in sorted(self.queues.items()):
            lines.append(f'orch_gateway_queue_depth{{pod="{pod}"}} {depth}')
            lines.append(f'orch_gateway_queue_seats_held{{pod="{pod}"}} {held}')
            lines.append(f'orch_gateway_queue_admitted_total{{pod="{pod}"}} {admitted}')
            lines.append(f'orch_gateway_queue_expired_total{{pod="{pod}"}} {expired}')
            lines.append(
                f'orch_gateway_queue_wait_seconds_total{{pod="{pod}"}} {waited}'
            )
        lines += [
            "# HELP orch_gateway_queue_seats Seats open now. Fewer than the"
            " maximum during the slow start of a worker that came back",
            "# TYPE orch_gateway_queue_seats gauge",
            "# HELP orch_gateway_queue_wait_reason_seconds_total Time in our"
            " queue by what was missing: seat, ramp, kv, prefill budget, or"
            " behind another request",
            "# TYPE orch_gateway_queue_wait_reason_seconds_total counter",
        ]
        for pod, (limit, waited_on) in sorted(self.queue_limits.items()):
            lines.append(f'orch_gateway_queue_seats{{pod="{pod}"}} {limit}')
            lines += [
                f'orch_gateway_queue_wait_reason_seconds_total{{pod="{pod}",reason="{reason}"}}'
                f" {seconds:.6f}" for reason, seconds in waited_on.items()
            ]
        lines += lease_lines()
        lines += self._control_lines()
        return "\n".join(lines) + "\n"

METRICS = Metrics()
