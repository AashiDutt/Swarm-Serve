"""What the control plane BELIEVES each engine holds in its prefix cache.

The router scores a worker partly on how much of this request's prefix that
worker already has. Nothing tells the control plane when vLLM evicts a block,
so the belief only ever grew: a record written once was scored on for the
rest of the run, and the router kept sending work to a worker that no longer
held the data. A ghost.

The engine's internal eviction order cannot be read from outside. What CAN be
said is that the belief must not claim more tokens than the pool physically
holds. When it does, the oldest records are the ones the engine most likely
dropped, so they go first and are counted.

`recency` is last-WRITE, not last-read. The router reads every record on
every pick, so a read-based order would mark the whole map as fresh. A
coding agent re-sends its shared prefix each turn, which rewrites the record,
so last-write tracks real use closely enough to order evictions by - and the
counter says how often the guess had to be made.
"""

from __future__ import annotations


def over_capacity(
    tokens: dict[str, int],
    recency: dict[str, float],
    capacity_tokens: int | None,
    *,
    headroom: float = 1.0,
) -> list[str]:
    """Hashes to drop so the believed cache fits the pool.

    `capacity_tokens` of None or 0 means the pool size was never measured.
    Nothing is dropped then: guessing a size and evicting against it would
    be worse than admitting that the belief is unbounded.

    `headroom` scales the budget. The default 1.0 trusts the measured pool.
    A value below 1 reserves room for the sequences themselves, which share
    the same pool as the cached prefixes.
    """
    if not capacity_tokens or capacity_tokens <= 0:
        return []
    budget = capacity_tokens * headroom
    total = sum(tokens.values())
    if total <= budget:
        return []
    # Oldest write first. A hash with no timestamp is treated as oldest,
    # because it was written before this bound existed.
    order = sorted(tokens, key=lambda h: recency.get(h, float("-inf")))
    dropped: list[str] = []
    for prefix_hash in order:
        if total <= budget:
            break
        total -= tokens[prefix_hash]
        dropped.append(prefix_hash)
    return dropped
