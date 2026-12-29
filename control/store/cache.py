from __future__ import annotations

import json
import os
import threading
import time
import uuid
from typing import Protocol

from control.gateway.leases import (
    ADMITTED,
    EXPIRABLE,
    EXPIRED,
    HOLDING,
    IN_FLIGHT,
    RELEASED,
    RESERVED,
    Lease,
)
from control.gateway.metrics import METRICS
from control.gateway.signals import (
    Fleet,
    ReplicaSample,
    effective_deadline,
    queue_key,
)
from control.router.prefix_belief import over_capacity

FLEET = "class6:fleet"
ERRORS = "class6:logs:errors"
QUEUE = "class6:queue"
ARRIVALS = "class6:arrivals"
PREFIX = "class6:prefix:"
PREFIX_TS = "class6:prefix_ts:"
BUCKET = "class6:bucket:"
LEASE = "class6:lease:"
CAP = "class6:cap:"
LEASE_COUNTS = "class6:lease:counts"
ERROR_CAP = 500
ARRIVAL_WINDOW_S = 60.0


class SignalStore(Protocol):
    def replace_fleet(self, samples: list[ReplicaSample]) -> None: ...
    def put_replica(self, sample: ReplicaSample) -> None: ...
    def retain(self, pod_ids: set[str]) -> None: ...
    def get_replica(self, pod_id: str) -> ReplicaSample | None: ...
    def fleet(self, now: float | None = None) -> Fleet: ...
    def remember_prefix(
        self,
        pod_id: str,
        prefix_hash: str,
        tokens: int,
        *,
        capacity_tokens: int | None = None,
        now: float | None = None,
    ) -> None: ...
    def prefix_map(self, pod_id: str) -> dict[str, int]: ...
    def try_take(self, tenant: str, n: int, capacity: int, refill_per_s: float, now: float) -> bool: ...
    def push_queue(self, item: dict) -> None: ...
    def queue_items(self) -> list[dict]: ...
    def drop_queue(self, request_id: str) -> None: ...
    def pop_next(self, now: float) -> dict | None: ...
    def note_arrival(self, now: float) -> float: ...
    def log_error(self, event: dict) -> None: ...
    def recent_errors(self, n: int = 50) -> list[dict]: ...
    def reserve(self, worker_id: str, tokens: int, budget: int, ttl_s: float,
                now: float) -> Lease | None: ...
    def advance_lease(self, lease_id: str, to_state: str, now: float) -> Lease | None: ...
    def release_lease(self, lease_id: str, now: float) -> bool: ...
    def sweep_leases(self, now: float) -> int: ...
    def held_tokens(self, worker_id: str) -> dict[str, int]: ...
    def lease_transitions(self) -> dict[str, int]: ...
    def lease_workers(self) -> list[str]: ...
    def reset(self) -> None: ...


class MemoryStore:
    def __init__(self) -> None:
        self._fleet: dict[str, ReplicaSample] = {}
        self._prefix: dict[str, dict[str, int]] = {}
        # When each prefix record was last written, for the capacity bound.
        self._prefix_ts: dict[str, dict[str, float]] = {}
        self._buckets: dict[str, tuple[float, float]] = {}
        self._queue: dict[str, dict] = {}
        self._arrivals: list[float] = []
        self._errors: list[dict] = []
        self._leases: dict[str, dict] = {}
        self._lease_counts: dict[str, int] = {}
        self._lease_seen: set[str] = set()
        self._lease_lock = threading.Lock()
        # Every request thread reads and changes the queue. Without a lock, a
        # copy fails when another thread changes the queue at the same time.
        self._queue_lock = threading.Lock()

    def replace_fleet(self, samples: list[ReplicaSample]) -> None:
        self._fleet = {sample.pod_id: sample for sample in samples}

    def put_replica(self, sample: ReplicaSample) -> None:
        # Carry the previous counters forward, so every reader can see the
        # interval rather than the lifetime average.
        self._fleet[sample.pod_id] = sample.carry_from(self._fleet.get(sample.pod_id))

    def retain(self, pod_ids: set[str]) -> None:
        self._fleet = {pod_id: sample for pod_id, sample in self._fleet.items() if pod_id in pod_ids}

    def get_replica(self, pod_id: str) -> ReplicaSample | None:
        return self._fleet.get(pod_id)

    def fleet(self, now: float | None = None) -> Fleet:
        return Fleet(replicas=list(self._fleet.values()), now=time.time() if now is None else now)

    def remember_prefix(
        self,
        pod_id: str,
        prefix_hash: str,
        tokens: int,
        *,
        capacity_tokens: int | None = None,
        now: float | None = None,
    ) -> None:
        if not prefix_hash:
            return
        held = self._prefix.setdefault(pod_id, {})
        held[prefix_hash] = max(int(tokens), held.get(prefix_hash, 0))
        seen = self._prefix_ts.setdefault(pod_id, {})
        seen[prefix_hash] = time.time() if now is None else float(now)
        for ghost in over_capacity(held, seen, capacity_tokens):
            held.pop(ghost, None)
            seen.pop(ghost, None)
            METRICS.inc_prefix_ghost()

    def prefix_map(self, pod_id: str) -> dict[str, int]:
        return dict(self._prefix.get(pod_id, {}))

    def try_take(self, tenant: str, n: int, capacity: int, refill_per_s: float, now: float) -> bool:
        # Read-refill-write is one step or it is not a cap: without the lock,
        # two threads both read the same balance and both pass. Same reason the
        # leases hold it.
        with self._lease_lock:
            tokens, ts = self._buckets.get(tenant, (float(capacity), now))
            tokens = min(float(capacity), tokens + max(0.0, now - ts) * refill_per_s)
            if tokens < n:
                self._buckets[tenant] = (tokens, now)
                return False
            self._buckets[tenant] = (tokens - n, now)
            return True

    def push_queue(self, item: dict) -> None:
        with self._queue_lock:
            self._queue[str(item["request_id"])] = dict(item)

    def queue_items(self) -> list[dict]:
        with self._queue_lock:
            return [dict(item) for item in self._queue.values()]

    def drop_queue(self, request_id: str) -> None:
        with self._queue_lock:
            self._queue.pop(str(request_id), None)

    def pop_next(self, now: float) -> dict | None:
        # Choose and remove under one lock, so two threads never get the same item.
        with self._queue_lock:
            if not self._queue:
                return None
            nxt = min(self._queue.values(), key=lambda item: _order(item, now))
            return self._queue.pop(str(nxt["request_id"]))

    def note_arrival(self, now: float) -> float:
        self._arrivals = [ts for ts in self._arrivals if now - ts <= ARRIVAL_WINDOW_S]
        self._arrivals.append(now)
        return len(self._arrivals) / ARRIVAL_WINDOW_S

    def log_error(self, event: dict) -> None:
        self._errors.insert(0, dict(event))
        del self._errors[ERROR_CAP:]

    def recent_errors(self, n: int = 50) -> list[dict]:
        return [dict(event) for event in self._errors[:n]]


    # ---- capacity leases (see control/gateway/leases.py) ----

    def _count(self, state: str) -> None:
        """Cumulative transition count, incremented under the lease lock.

        In memory this is exact, because it happens inside the same critical
        section as the transition it counts.
        """
        self._lease_counts[state] = self._lease_counts.get(state, 0) + 1

    def _held_locked(self, worker_id: str) -> dict[str, int]:
        out = {RESERVED: 0, ADMITTED: 0, IN_FLIGHT: 0}
        for row in self._leases.values():
            if row["worker_id"] == worker_id and row["state"] in HOLDING:
                out[row["state"]] += int(row["tokens"])
        return out

    def reserve(self, worker_id: str, tokens: int, budget: int, ttl_s: float,
                now: float) -> Lease | None:
        tokens = max(0, int(tokens))
        # Check and reserve under one lock. Two agents reading the same
        # snapshot cannot both be told yes.
        with self._lease_lock:
            held = sum(self._held_locked(worker_id).values())
            if held + tokens > int(budget):
                return None
            lease_id = uuid.uuid4().hex
            row = {
                "id": lease_id,
                "worker_id": worker_id,
                "tokens": tokens,
                "state": RESERVED,
                "expires_at": now + float(ttl_s),
            }
            self._leases[lease_id] = row
            self._lease_seen.add(worker_id)
            self._count(RESERVED)
            return Lease(**row)

    def advance_lease(self, lease_id: str, to_state: str, now: float) -> Lease | None:
        with self._lease_lock:
            row = self._leases.get(lease_id)
            if row is None or row["state"] not in HOLDING:
                return None
            row["state"] = to_state
            self._count(to_state)
            if to_state == IN_FLIGHT:
                # Beyond the reach of the sweeper from here on.
                row["expires_at"] = float("inf")
            return Lease(**row)

    def release_lease(self, lease_id: str, now: float) -> bool:
        with self._lease_lock:
            row = self._leases.get(lease_id)
            if row is None or row["state"] not in HOLDING:
                return False          # idempotent: already released or expired
            row["state"] = RELEASED
            # Forgotten, not kept. Every waiting request sums the held rows
            # many times a second, and a run makes thousands of leases.
            del self._leases[lease_id]
            self._count(RELEASED)
            return True

    def sweep_leases(self, now: float) -> int:
        with self._lease_lock:
            n = 0
            for row in self._leases.values():
                if row["state"] in EXPIRABLE and float(row["expires_at"]) <= now:
                    row["state"] = EXPIRED
                    self._count(EXPIRED)
                    n += 1
            return n

    def held_tokens(self, worker_id: str) -> dict[str, int]:
        with self._lease_lock:
            return self._held_locked(worker_id)

    def lease_transitions(self) -> dict[str, int]:
        with self._lease_lock:
            return dict(self._lease_counts)

    def lease_workers(self) -> list[str]:
        """Workers that hold, or have held, a lease.

        Every worker seen, not only those holding tokens now, so a gauge that
        has fallen to zero keeps being reported. A series that disappears looks
        like a scrape failure.
        """
        with self._lease_lock:
            return sorted(self._lease_seen)

    def reset(self) -> None:
        self.__init__()


class RedisStore:
    def __init__(self, url: str) -> None:
        import redis

        self.redis = redis.Redis.from_url(url, decode_responses=True)

    def ping(self) -> None:
        self.redis.ping()

    def replace_fleet(self, samples: list[ReplicaSample]) -> None:
        pipe = self.redis.pipeline()
        pipe.delete(FLEET)
        if samples:
            pipe.hset(FLEET, mapping={sample.pod_id: json.dumps(sample.to_dict()) for sample in samples})
        pipe.execute()

    def put_replica(self, sample: ReplicaSample) -> None:
        sample = sample.carry_from(self.get_replica(sample.pod_id))
        self.redis.hset(FLEET, sample.pod_id, json.dumps(sample.to_dict()))

    def retain(self, pod_ids: set[str]) -> None:
        current = set(self.redis.hkeys(FLEET))
        stale = [pod_id for pod_id in current if pod_id not in pod_ids]
        if stale:
            self.redis.hdel(FLEET, *stale)

    def get_replica(self, pod_id: str) -> ReplicaSample | None:
        raw = self.redis.hget(FLEET, pod_id)
        if not raw:
            return None
        return ReplicaSample.from_dict(json.loads(raw))

    def fleet(self, now: float | None = None) -> Fleet:
        raw = self.redis.hgetall(FLEET)
        samples = [ReplicaSample.from_dict(json.loads(value)) for value in raw.values()]
        return Fleet(replicas=samples, now=time.time() if now is None else now)

    def remember_prefix(
        self,
        pod_id: str,
        prefix_hash: str,
        tokens: int,
        *,
        capacity_tokens: int | None = None,
        now: float | None = None,
    ) -> None:
        if not prefix_hash:
            return
        key = PREFIX + pod_id
        ts_key = PREFIX_TS + pod_id
        current = int(self.redis.hget(key, prefix_hash) or 0)
        self.redis.hset(key, prefix_hash, max(int(tokens), current))
        self.redis.hset(ts_key, prefix_hash, time.time() if now is None else float(now))
        if not capacity_tokens:
            return
        held = {k: int(v) for k, v in self.redis.hgetall(key).items()}
        seen = {k: float(v) for k, v in self.redis.hgetall(ts_key).items()}
        ghosts = over_capacity(held, seen, capacity_tokens)
        if ghosts:
            self.redis.hdel(key, *ghosts)
            self.redis.hdel(ts_key, *ghosts)
            METRICS.inc_prefix_ghost(len(ghosts))

    def prefix_map(self, pod_id: str) -> dict[str, int]:
        raw = self.redis.hgetall(PREFIX + pod_id)
        return {prefix: int(tokens) for prefix, tokens in raw.items()}

    _TAKE_LUA = """
    local key = KEYS[1]
    local n, capacity, refill, now =
        tonumber(ARGV[1]), tonumber(ARGV[2]), tonumber(ARGV[3]), tonumber(ARGV[4])
    local tokens = tonumber(redis.call('HGET', key, 'tokens'))
    local ts = tonumber(redis.call('HGET', key, 'ts'))
    if tokens == nil then tokens = capacity end
    if ts == nil then ts = now end
    local elapsed = now - ts
    if elapsed < 0 then elapsed = 0 end
    tokens = math.min(capacity, tokens + elapsed * refill)
    if tokens < n then
        redis.call('HSET', key, 'tokens', tokens, 'ts', now)
        return 0
    end
    redis.call('HSET', key, 'tokens', tokens - n, 'ts', now)
    return 1
    """

    def try_take(self, tenant: str, n: int, capacity: int, refill_per_s: float, now: float) -> bool:
        # HGETALL then HSET is not a cap. Two gateway replicas serving the same
        # tenant both read the same balance, both find room and both pass, so
        # the per-tenant budget holds only while one replica runs. Redis runs a
        # script to completion, which is why every lease transition is one too.
        return bool(
            self._lua(self._TAKE_LUA)(
                keys=[BUCKET + tenant],
                args=[int(n), float(capacity), float(refill_per_s), float(now)],
            )
        )

    def push_queue(self, item: dict) -> None:
        self.redis.hset(QUEUE, str(item["request_id"]), json.dumps(item))

    def queue_items(self) -> list[dict]:
        raw = self.redis.hgetall(QUEUE)
        return [json.loads(value) for value in raw.values()]

    def drop_queue(self, request_id: str) -> None:
        self.redis.hdel(QUEUE, str(request_id))

    def pop_next(self, now: float) -> dict | None:
        items = self.queue_items()
        if not items:
            return None
        nxt = min(items, key=lambda item: _order(item, now))
        self.drop_queue(str(nxt["request_id"]))
        return nxt

    def note_arrival(self, now: float) -> float:
        self.redis.lpush(ARRIVALS, str(now))
        self.redis.ltrim(ARRIVALS, 0, 999)
        stamps = [float(value) for value in self.redis.lrange(ARRIVALS, 0, -1)]
        live = [ts for ts in stamps if now - ts <= ARRIVAL_WINDOW_S]
        return len(live) / ARRIVAL_WINDOW_S

    def log_error(self, event: dict) -> None:
        self.redis.lpush(ERRORS, json.dumps(event, sort_keys=True))
        self.redis.ltrim(ERRORS, 0, ERROR_CAP - 1)

    def recent_errors(self, n: int = 50) -> list[dict]:
        raw = self.redis.lrange(ERRORS, 0, max(0, n - 1))
        return [json.loads(line) for line in raw]


    # ---- capacity leases (see control/gateway/leases.py) ----
    #
    # These run as Lua because check-and-reserve must be one step. A
    # read-then-write would let two gateway workers both pass the same budget,
    # which is the exact overbooking leases exist to prevent.

    _RESERVE_LUA = """
    local cap_key, lease_key_pre = KEYS[1], KEYS[2]
    local worker, tokens, budget, expires, lease_id =
        ARGV[1], tonumber(ARGV[2]), tonumber(ARGV[3]), tonumber(ARGV[4]), ARGV[5]
    local held = 0
    for _, v in ipairs(redis.call('HVALS', cap_key)) do held = held + tonumber(v) end
    if held + tokens > budget then return nil end
    redis.call('HSET', cap_key, lease_id, tokens)
    redis.call('HSET', lease_key_pre .. lease_id,
               'id', lease_id, 'worker_id', worker, 'tokens', tokens,
               'state', 'reserved', 'expires_at', expires)
    return lease_id
    """

    _ADVANCE_LUA = """
    local lease_key = KEYS[1]
    local to_state, expires = ARGV[1], ARGV[2]
    local state = redis.call('HGET', lease_key, 'state')
    if not state then return nil end
    if state ~= 'reserved' and state ~= 'admitted' and state ~= 'in_flight' then
        return nil
    end
    redis.call('HSET', lease_key, 'state', to_state)
    if to_state == 'in_flight' then
        redis.call('HSET', lease_key, 'expires_at', expires)
    end
    return redis.call('HGET', lease_key, 'tokens')
    """

    _RELEASE_LUA = """
    local lease_key, cap_key = KEYS[1], KEYS[2]
    local lease_id = ARGV[1]
    local state = redis.call('HGET', lease_key, 'state')
    if not state then return 0 end
    if state ~= 'reserved' and state ~= 'admitted' and state ~= 'in_flight' then
        return 0
    end
    redis.call('HSET', lease_key, 'state', 'released')
    redis.call('HDEL', cap_key, lease_id)
    return 1
    """

    def _lua(self, body: str):
        cached = getattr(self, "_lua_cache", None)
        if cached is None:
            cached = {}
            self._lua_cache = cached
        if body not in cached:
            cached[body] = self.redis.register_script(body)
        return cached[body]

    def _count(self, state: str) -> None:
        """Cumulative transition count.

        Counted in Python, after the Lua returned, rather than inside the
        script. The script is the thing that must be atomic and it is the
        thing that cannot be tested without a real Redis; a monitoring counter
        does not need to be atomic with the transition it counts, and getting
        one line of Lua wrong would break reservations outright. The cost is a
        one-count under-report if the process dies between the transition and
        this call, which is acceptable for a counter and would not be
        acceptable for the lease itself.
        """
        self.redis.hincrby(LEASE_COUNTS, state, 1)

    def reserve(self, worker_id: str, tokens: int, budget: int, ttl_s: float,
                now: float) -> Lease | None:
        tokens = max(0, int(tokens))
        lease_id = uuid.uuid4().hex
        got = self._lua(self._RESERVE_LUA)(
            keys=[CAP + worker_id, LEASE],
            args=[worker_id, tokens, int(budget), now + float(ttl_s), lease_id],
        )
        if not got:
            return None
        self._count(RESERVED)
        return Lease(lease_id, worker_id, tokens, RESERVED, now + float(ttl_s))

    def advance_lease(self, lease_id: str, to_state: str, now: float) -> Lease | None:
        expires = "inf" if to_state == IN_FLIGHT else ""
        got = self._lua(self._ADVANCE_LUA)(
            keys=[LEASE + lease_id], args=[to_state, expires or "0"]
        )
        if got is None:
            return None
        self._count(to_state)
        row = self.redis.hgetall(LEASE + lease_id)
        return Lease(
            lease_id, row.get("worker_id", ""), int(float(row.get("tokens", 0))),
            row.get("state", to_state), float(row.get("expires_at", 0) or 0),
        )

    def release_lease(self, lease_id: str, now: float) -> bool:
        row = self.redis.hget(LEASE + lease_id, "worker_id")
        if row is None:
            return False
        got = self._lua(self._RELEASE_LUA)(
            keys=[LEASE + lease_id, CAP + row], args=[lease_id]
        )
        if got:
            self._count(RELEASED)
        return bool(got)

    def sweep_leases(self, now: float) -> int:
        n = 0
        for key in self.redis.scan_iter(LEASE + "*"):
            row = self.redis.hgetall(key)
            if row.get("state") not in EXPIRABLE:
                continue
            raw = row.get("expires_at", "0")
            try:
                expires = float(raw)
            except ValueError:
                continue
            if expires <= now:
                self.redis.hset(key, "state", EXPIRED)
                self.redis.hdel(CAP + row.get("worker_id", ""), row.get("id", ""))
                self._count(EXPIRED)
                n += 1
        return n

    def held_tokens(self, worker_id: str) -> dict[str, int]:
        out = {RESERVED: 0, ADMITTED: 0, IN_FLIGHT: 0}
        for lease_id, tokens in self.redis.hgetall(CAP + worker_id).items():
            state = self.redis.hget(LEASE + lease_id, "state")
            if state in out:
                out[state] += int(float(tokens))
        return out

    def lease_transitions(self) -> dict[str, int]:
        raw = self.redis.hgetall(LEASE_COUNTS) or {}
        return {str(k): int(v) for k, v in raw.items()}

    def lease_workers(self) -> list[str]:
        return sorted(
            str(key)[len(CAP):] for key in self.redis.scan_iter(CAP + "*")
        )

    def reset(self) -> None:
        keys = [FLEET, ERRORS, QUEUE, ARRIVALS, LEASE_COUNTS]
        prefix_keys = list(self.redis.scan_iter(PREFIX + "*"))
        prefix_keys += list(self.redis.scan_iter(PREFIX_TS + "*"))
        bucket_keys = list(self.redis.scan_iter(BUCKET + "*"))
        lease_keys = list(self.redis.scan_iter(LEASE + "*"))
        cap_keys = list(self.redis.scan_iter(CAP + "*"))
        self.redis.delete(*(keys + prefix_keys + bucket_keys + lease_keys + cap_keys))


def _order(item: dict, now: float) -> float:
    """The gateway's scheduling policy applied to a stored queue row."""
    return queue_key(
        deadline=float(item["deadline"]),
        now=now,
        enqueued_at=float(item["enqueued_at"]),
        tenant=str(item.get("tenant") or "lab"),
    )


_STORE: SignalStore | None = None


def get_store() -> SignalStore:
    global _STORE
    if _STORE is not None:
        return _STORE
    url = os.environ.get("REDIS_URL", "").strip()
    if url:
        try:
            store = RedisStore(url)
            store.ping()
            _STORE = store
            return store
        except Exception:
            _STORE = MemoryStore()
            return _STORE
    _STORE = MemoryStore()
    return _STORE


def reset_store() -> None:
    global _STORE
    if _STORE is not None:
        try:
            _STORE.reset()
        except Exception:
            pass
    _STORE = None
