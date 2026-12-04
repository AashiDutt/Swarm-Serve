from __future__ import annotations

from dataclasses import dataclass, field

WAITING_CEILING = 8
KV_PRESSURE = 0.90
STALE_S = 5.0
PREFILL_TOKENS_PER_S = 4000.0
INTER_TOKEN_S = 0.008
QUEUE_WAIT_PER_REQUEST = 0.2
AGING_GAIN = 1.0
MAX_NUM_SEQS = 8
QUEUE_BUDGET_S = 1.0
QUEUE_FLOOR = 32
MAX_MODEL_LEN = 16384
W_PREFIX = 2.0
W_LOAD = 1.0

SHED_HTTP: dict[str, tuple[int, int | None, str]] = {
    "tenant_tokens": (429, 2, "rate_limit_error"),
    "deadline_unmeetable": (429, None, "deadline_unmeetable"),
    "no_signal": (503, 1, "server_is_overloaded"),
    "kv_pressure": (503, 5, "server_is_overloaded"),
    "queue_depth": (503, 5, "server_is_overloaded"),
    "no_headroom": (503, 5, "server_is_overloaded"),
}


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
        count = sum(r.queue_time_count for r in self.replicas)
        if count > 0:
            return sum(r.queue_time_sum for r in self.replicas) / count
        return self.waiting_total * QUEUE_WAIT_PER_REQUEST

    @property
    def inter_token_s(self) -> float:
        count = sum(r.itl_count for r in self.replicas)
        if count > 0:
            return sum(r.itl_sum for r in self.replicas) / count
        return INTER_TOKEN_S


def should_shed(fleet: Fleet, est_tokens: int) -> str | None:
    if not fleet.replicas or fleet.stale_for() > STALE_S:
        return "no_signal"
    # Fail loudly rather than guess. Unknown capacity means the control plane
    # cannot judge headroom, which is what no_signal already means.
    if fleet.capacity_unknown:
        return "no_signal"
    if fleet.kv_usage_max > KV_PRESSURE:
        return "kv_pressure"
    if fleet.waiting_total > len(fleet.replicas) * WAITING_CEILING:
        return "queue_depth"
    if fleet.headroom_tokens < est_tokens:
        return "no_headroom"
    return None


def estimate_total(fleet: Fleet, n_in: int, n_out: int) -> float:
    est_ttft = fleet.queue_wait_s + (n_in / PREFILL_TOKENS_PER_S)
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


def queue_bound(arrival_rate: float, budget_s: float = QUEUE_BUDGET_S, floor: int = QUEUE_FLOOR) -> int:
    return max(floor, int(arrival_rate * budget_s + 0.999999))


def shed_status(reason: str) -> tuple[int, int | None, str]:
    return SHED_HTTP.get(reason, (503, 1, "server_is_overloaded"))
