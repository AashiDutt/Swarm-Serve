from __future__ import annotations

from dataclasses import dataclass, field

WAITING_CEILING = 8
KV_PRESSURE = 0.90
STALE_S = 5.0
# A guess until calibration measures it. ORCH_PREFILL_TOKENS_PER_S overrides.
PREFILL_TOKENS_PER_S = 4000.0
INTER_TOKEN_S = 0.008
QUEUE_WAIT_PER_REQUEST = 0.2
AGING_GAIN = 1.0
MAX_NUM_SEQS = 8
QUEUE_BUDGET_S = 1.0
QUEUE_FLOOR = 32
# How far one replica's recent mean TTFT may sit above the fleet median
# before admission treats it as a straggler rather than as noise.
#
# 3.0 is a decision, not a measurement. Two co-located workers on one card
# share compute, so a 2x difference is ordinary contention. A worker three
# times slower than its twin is doing something else: a gray failure, a
# long-sequence hostage, or an ECC-throttled SM.
TAIL_SPREAD_RATIO = 3.0
# Below this many first tokens in the interval the ratio is noise.
TAIL_SPREAD_MIN_SAMPLES = 5
# The engine's context window. A request whose prompt plus its max_tokens
# RESERVATION cannot fit has no chance at any load, so it belongs at the
# door and not in the queue.
#
# This constant was defined and used nowhere, so an over-length request went
# all the way to vLLM and came back as a 400 from the engine. That costs a
# queue slot, a placement, and a round trip, and the refusal carries the
# engine's wording rather than a reason this project can count.
#
# It must match the engine's own --max-model-len. ORCH_MAX_MODEL_LEN is how
# a run keeps the two in step; cluster/pins.toml holds the value the engine
# was actually launched with.
MAX_MODEL_LEN = 16384
# How much later a batch request's effective deadline is treated as being,
# and so how long it must out-wait a live request to overtake it.
BATCH_PENALTY_S = 10.0
BATCH_TENANT = "batch"
W_PREFIX = 2.0
W_LOAD = 1.0

SHED_HTTP: dict[str, tuple[int, int | None, str]] = {
    "tenant_tokens": (429, 2, "rate_limit_error"),
    "deadline_unmeetable": (429, None, "deadline_unmeetable"),
    "no_signal": (503, 1, "server_is_overloaded"),
    "kv_pressure": (503, 5, "server_is_overloaded"),
    "queue_depth": (503, 5, "server_is_overloaded"),
    "no_headroom": (503, 5, "server_is_overloaded"),
    # The caller's, not the fleet's. Retrying unchanged cannot help, so no
    # Retry-After is offered.
    "over_model_len": (400, None, "invalid_request_error"),
    # A straggler is not a capacity problem, so the retry is short: the
    # fleet still has healthy replicas and the router will avoid the slow one.
    "p99_spread": (503, 2, "server_is_overloaded"),
    "timeout_queue": (503, 2, "server_is_overloaded"),
    # Background work only, while live users miss their latency target.
    "ttft_slo": (503, 10, "server_is_overloaded"),
}


def is_batch(tenant: str) -> bool:
    """Background work: the `batch` tenant, and any `batch-...` swarm."""
    return tenant == BATCH_TENANT or tenant.startswith(BATCH_TENANT + "-")



@dataclass
class ReplicaSample:
    pod_id: str
    scraped_at: float
    running: float = 0.0
    waiting: float = 0.0
    waiting_by_reason: float = 0.0
    kv_cache_usage: float | None = None
    prefix_queries: float = 0.0
    prefix_hits: float = 0.0
    queue_time_sum: float = 0.0
    queue_time_count: float = 0.0
    ttft_sum: float = 0.0
    ttft_count: float = 0.0
    itl_sum: float = 0.0
    itl_count: float = 0.0
    # Measured KV capacity of this replica, in tokens. None means "not
    # measured yet" and is never silently replaced by a constant: max_model_len
    # is the longest ONE sequence may be, not how many tokens the pool holds.
    kv_capacity_tokens: int | None = None
    healthy: bool = True
    from_engine: bool = False
    # When the engine process started, where it says so. A new value means an
    # empty prefix cache.
    started_at: float | None = None
    # The ttft counters as they stood when this replica was last sampled.
    # vLLM exports a running sum and count, so a lifetime mean would lag by
    # the whole run. Carrying the previous pair lets the interval be read
    # instead, which is what a straggler shows up in.
    prev_ttft_sum: float = 0.0
    prev_ttft_count: float = 0.0
    # The same for the time requests waited inside the engine.
    prev_queue_time_sum: float = 0.0
    prev_queue_time_count: float = 0.0

    @property
    def interval_ttft_s(self) -> float | None:
        """Mean TTFT over the tokens produced since the previous sample.

        None when no first token was produced in the interval. That is not
        the same as a fast replica, and must not be read as one.
        """
        d_count = self.ttft_count - self.prev_ttft_count
        if d_count <= 0:
            return None
        d_sum = self.ttft_sum - self.prev_ttft_sum
        if d_sum < 0:
            # The engine restarted and its counters went back to zero.
            return None
        return d_sum / d_count

    @property
    def interval_ttft_count(self) -> float:
        return max(0.0, self.ttft_count - self.prev_ttft_count)

    def carry_from(self, previous: "ReplicaSample | None") -> "ReplicaSample":
        """Copy the previous sample's counters onto this one.

        Called where a sample replaces an older one, so every reader of a
        stored sample can see an interval without holding history itself.
        """
        if previous is None:
            # A gateway that starts beside a running engine. What the engine
            # did before is history, and must not be read as the present.
            previous = self
        if previous.ttft_count > self.ttft_count:
            # Counters went backwards: the engine restarted. Start again.
            return self
        self.prev_ttft_sum = previous.ttft_sum
        self.prev_ttft_count = previous.ttft_count
        self.prev_queue_time_sum = previous.queue_time_sum
        self.prev_queue_time_count = previous.queue_time_count
        return self

    def to_dict(self) -> dict:
        return {
            "pod_id": self.pod_id,
            "scraped_at": self.scraped_at,
            "running": self.running,
            "waiting": self.waiting,
            "waiting_by_reason": self.waiting_by_reason,
            "kv_cache_usage": self.kv_cache_usage,
            "prefix_queries": self.prefix_queries,
            "prefix_hits": self.prefix_hits,
            "queue_time_sum": self.queue_time_sum,
            "queue_time_count": self.queue_time_count,
            "ttft_sum": self.ttft_sum,
            "ttft_count": self.ttft_count,
            "itl_sum": self.itl_sum,
            "itl_count": self.itl_count,
            "kv_capacity_tokens": self.kv_capacity_tokens,
            "healthy": self.healthy,
            "from_engine": self.from_engine,
            "started_at": self.started_at,
            "prev_ttft_sum": self.prev_ttft_sum,
            "prev_ttft_count": self.prev_ttft_count,
            "prev_queue_time_sum": self.prev_queue_time_sum,
            "prev_queue_time_count": self.prev_queue_time_count,
        }

    @classmethod
    def from_dict(cls, raw: dict) -> ReplicaSample:
        usage = raw.get("kv_cache_usage")
        return cls(
            pod_id=str(raw["pod_id"]),
            scraped_at=float(raw["scraped_at"]),
            running=float(raw.get("running") or 0),
            waiting=float(raw.get("waiting") or 0),
            waiting_by_reason=float(raw.get("waiting_by_reason") or 0),
            kv_cache_usage=None if usage is None else float(usage),
            prefix_queries=float(raw.get("prefix_queries") or 0),
            prefix_hits=float(raw.get("prefix_hits") or 0),
            queue_time_sum=float(raw.get("queue_time_sum") or 0),
            queue_time_count=float(raw.get("queue_time_count") or 0),
            ttft_sum=float(raw.get("ttft_sum") or 0),
            ttft_count=float(raw.get("ttft_count") or 0),
            itl_sum=float(raw.get("itl_sum") or 0),
            itl_count=float(raw.get("itl_count") or 0),
            kv_capacity_tokens=(
                int(raw["kv_capacity_tokens"])
                if raw.get("kv_capacity_tokens") is not None
                else None
            ),
            healthy=bool(raw.get("healthy", True)),
            from_engine=bool(raw.get("from_engine", False)),
            started_at=(
                float(raw["started_at"]) if raw.get("started_at") is not None else None
            ),
            prev_ttft_sum=float(raw.get("prev_ttft_sum") or 0),
            prev_ttft_count=float(raw.get("prev_ttft_count") or 0),
            prev_queue_time_sum=float(raw.get("prev_queue_time_sum") or 0),
            prev_queue_time_count=float(raw.get("prev_queue_time_count") or 0),
        )


@dataclass
class Fleet:
    replicas: list[ReplicaSample] = field(default_factory=list)
    now: float = 0.0

    def stale_for(self) -> float:
        fresh = [r.scraped_at for r in self.replicas if r.healthy]
        if not fresh:
            return STALE_S + 1.0
        return max(0.0, self.now - max(fresh))

    @property
    def kv_usage_max(self) -> float:
        usages = [r.kv_cache_usage for r in self.replicas if r.kv_cache_usage is not None]
        return max(usages) if usages else 0.0

    @property
    def waiting_total(self) -> float:
        return sum(r.waiting for r in self.replicas)

    @property
    def capacity_unknown(self) -> bool:
        """True when usage is reported but NO healthy replica knows its pool size.

        A free *fraction* without a pool *size* says nothing about how many
        tokens fit, so admitting on it is guessing and should_shed refuses.

        One replica failing to report must not take the fleet down, though:
        while any replica knows its capacity, headroom_tokens simply counts
        that one and the silent replica contributes nothing, which errs in the
        safe direction.
        """
        healthy = [r for r in self.replicas if r.healthy]
        reports_usage = any(r.kv_cache_usage is not None for r in healthy)
        knows_capacity = any(r.kv_capacity_tokens for r in healthy)
        return reports_usage and not knows_capacity

    @property
    def headroom_tokens(self) -> float:
        total = 0.0
        for replica in self.replicas:
            if replica.kv_cache_usage is None or not replica.kv_capacity_tokens:
                continue
            free = max(0.0, 1.0 - replica.kv_cache_usage)
            total += free * replica.kv_capacity_tokens
        return total

    @property
    def queue_wait_s(self) -> float:
        """The wait inside the engines, for a request that arrives now.

        It used to be the engines' average since they started. One bad
        overload kept that high, every call was then refused for its deadline,
        and refused calls add nothing that could bring the average down.
        """
        if self.waiting_total <= 0:
            return 0.0
        count = sum(r.queue_time_count - r.prev_queue_time_count for r in self.replicas)
        total = sum(r.queue_time_sum - r.prev_queue_time_sum for r in self.replicas)
        if count > 0 and total >= 0:
            return total / count
        return self.waiting_total * QUEUE_WAIT_PER_REQUEST

    @property
    def inter_token_s(self) -> float:
        count = sum(r.itl_count for r in self.replicas)
        if count > 0:
            return sum(r.itl_sum for r in self.replicas) / count
        return INTER_TOKEN_S


def slow_workers(fleet: Fleet) -> set[str]:
    """The worker whose recent TTFT is far above the others'. At most one:
    `tail_spread` compares the slowest with the rest."""
    spread = tail_spread(fleet)
    if spread is None or spread <= TAIL_SPREAD_RATIO:
        return set()
    slowest = max(
        (r for r in fleet.replicas
         if r.healthy and r.interval_ttft_count >= TAIL_SPREAD_MIN_SAMPLES),
        key=lambda r: r.interval_ttft_s or 0.0,
    )
    return {slowest.pod_id}


def tail_spread(fleet: Fleet) -> float | None:
    """How far the slowest replica sits above the fleet's median.

    This is NOT a true p99. vLLM exports `time_to_first_token_seconds` as a
    sum and a count, not as quantiles, so the finest honest reading is a mean
    per replica over one scrape interval. What the ratio catches is the
    straggler case from the failure-modes deck: one rank slow, the fleet
    average still fine, and the tail of every request routed to it ruined.

    None when there are fewer than two replicas with enough first tokens in
    the interval to compare. Returning 1.0 there would claim a healthy fleet
    on no evidence.
    """
    means = [
        value
        for replica in fleet.replicas
        if replica.healthy
        and replica.interval_ttft_count >= TAIL_SPREAD_MIN_SAMPLES
        and (value := replica.interval_ttft_s) is not None
        and value > 0
    ]
    if len(means) < 2:
        return None
    means.sort()
    slowest = means[-1]
    # The baseline is the median of the OTHERS, not of the whole fleet.
    #
    # With an even number of replicas the straggler sits in the half that
    # sets the median and drags it up with itself. At two replicas - which is
    # this project's own shape, two workers on one card - max/median can
    # never exceed 2.0 however slow one of them is, so a threshold above 2
    # would never fire. Dropping the slowest from the baseline is what makes
    # the ratio mean "slower than the rest" at every fleet size.
    rest = means[:-1]
    mid = len(rest) // 2
    baseline = rest[mid] if len(rest) % 2 else (rest[mid - 1] + rest[mid]) / 2.0
    if baseline <= 0:
        return None
    return slowest / baseline


def should_shed(fleet: Fleet, est_tokens: int, *, reserving: bool = False) -> str | None:
    """Why this request must be refused now, or None.

    `reserving` says the gateway holds KV reservations. Then a request that
    does not fit yet waits in our queue, and lack of room is a refusal only
    when the engines report that EVERY worker is full.
    """
    if not fleet.replicas or fleet.stale_for() > STALE_S:
        return "no_signal"
    # Fail loudly rather than guess. Unknown capacity means the control plane
    # cannot judge headroom, which is what no_signal already means.
    if fleet.capacity_unknown:
        return "no_signal"
    usages = [r.kv_cache_usage for r in fleet.replicas if r.kv_cache_usage is not None]
    if usages and (min(usages) if reserving else max(usages)) > KV_PRESSURE:
        return "kv_pressure"
    if fleet.waiting_total > len(fleet.replicas) * WAITING_CEILING:
        return "queue_depth"
    if not reserving and fleet.headroom_tokens < est_tokens:
        return "no_headroom"
    if reserving:
        # One slow worker is not a full fleet. The gateway then refuses only
        # background work, and Place sends live work to the other workers.
        return None
    # Checked last. A straggler is a reason to refuse only once the ordinary
    # capacity gates are satisfied; otherwise the more specific reason is the
    # one worth recording.
    spread = tail_spread(fleet)
    if spread is not None and spread > TAIL_SPREAD_RATIO:
        return "p99_spread"
    return None


def estimate_total(
    fleet: Fleet, n_in: int, n_out: int, *, prefill_rate: float = PREFILL_TOKENS_PER_S
) -> float:
    est_ttft = fleet.queue_wait_s + (n_in / prefill_rate)
    return est_ttft + n_out * fleet.inter_token_s


def score_load(waiting: float, running: float, kv_usage: float, max_num_seqs: int = MAX_NUM_SEQS) -> float:
    return (waiting + running) / max(max_num_seqs, 1) + kv_usage


def place_score(
    matched: int,
    prompt: int,
    load: float,
    *,
    w_prefix: float = W_PREFIX,
    w_load: float = W_LOAD,
) -> float:
    prefix = 0.0 if prompt <= 0 else matched / prompt
    return w_prefix * prefix - w_load * load


def effective_deadline(deadline: float, now: float, enqueued_at: float, gain: float = AGING_GAIN) -> float:
    return deadline - (now - enqueued_at) * gain


def queue_key(
    *,
    deadline: float,
    now: float,
    enqueued_at: float,
    tenant: str,
    gain: float = AGING_GAIN,
    batch_penalty_s: float = BATCH_PENALTY_S,
) -> float:
    """The gateway's scheduling policy, as one number. Lower runs first.

    Earliest deadline first, aged so that waiting makes a request more
    urgent, with live users ahead of batch work. The optimizer runs as
    `batch`, so this is what stops the project's own slow loop from starving
    an agent turn.

    The penalty is a delay and not a ban. A batch request that has waited
    BATCH_PENALTY_S longer than a live one overtakes it, because aging moves
    both at one second per second. That is the difference between a priority
    queue and starvation.
    """
    aged = effective_deadline(deadline, now, enqueued_at, gain)
    return aged + (batch_penalty_s if is_batch(tenant) else 0.0)


def queue_bound(arrival_rate: float, budget_s: float = QUEUE_BUDGET_S, floor: int = QUEUE_FLOOR) -> int:
    return max(floor, int(arrival_rate * budget_s + 0.999999))


def shed_status(reason: str) -> tuple[int, int | None, str]:
    return SHED_HTTP.get(reason, (503, 1, "server_is_overloaded"))
