"""Capacity leases: a grant with a lifecycle, not an opinion.

Without this, N agents of one swarm read the same one-second snapshot, all see
free capacity, and all spawn. The snapshot was true for each of them and wrong
for the group.

A lease moves through explicit states and is bound to one worker, because
reservations are per-replica:

    reserved --admit--> admitted --dispatch--> in_flight --+--> released
        |                   |                              |
        +---expire---> expired <---expire---+              |
                                                           |
            (expiry NEVER applies to in_flight) -----------+

Four rules the backends must honour:

1.  Bound to a worker. Headroom is per-replica, so a reservation is too.
2.  No double accounting. A request's tokens are counted as reserved OR as
    in-flight, never both. The transition is a single atomic step.
3.  Release is idempotent. Completion, cancellation and the sweeper can all
    fire for the same lease; the second and third must be no-ops.
4.  A TTL never reclaims active capacity. Expiry applies in `reserved` and
    `admitted` only. An `in_flight` lease is held until the request completes
    or is cancelled, however long the generation runs. A slow generation is
    not a leak, and reclaiming it would double-book a live request.
"""

from __future__ import annotations

from dataclasses import dataclass

RESERVED = "reserved"
ADMITTED = "admitted"
IN_FLIGHT = "in_flight"
RELEASED = "released"
EXPIRED = "expired"

#: States whose tokens are still counted against the worker.
HOLDING = (RESERVED, ADMITTED, IN_FLIGHT)
#: States a TTL may reclaim. in_flight is deliberately absent.
EXPIRABLE = (RESERVED, ADMITTED)

DEFAULT_TTL_S = 30.0


@dataclass(frozen=True)
class Lease:
    id: str
    worker_id: str
    tokens: int
    state: str
    expires_at: float

    @property
    def holding(self) -> bool:
        return self.state in HOLDING


@dataclass(frozen=True)
class Denied:
    reason: str
    worker_id: str = ""
    shortfall: int = 0
