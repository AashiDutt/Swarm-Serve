"""Which token blocks each engine should still hold, and proof when it does not.

The older record was one hash per request over "every message but the last".
In a multi-turn agent that set grows every turn, so no turn ever had the same
key as the one before it and prefix routing could not hit on a real
conversation. This index works the way the engine does: the rendered prompt is
cut into fixed blocks of tokens and each block's hash covers everything before
it. Two prompts share exactly as many blocks as they share leading tokens.

Three ways a record goes away:

* **capacity** - a worker cannot hold more blocks than its KV pool, so the
  least recently used go first;
* **ghosts** - the engine reports `cached_tokens` for every request. Fewer
  than expected means it evicted something, and the record is corrected;
* **restart** - a new engine process has an empty cache, so its records go.

The chain is salted with the tenant, so one team's record is never evidence
about another team's data. vLLM itself shares blocks between tenants, so the
index can expect too little across tenants and never too much.
"""

from __future__ import annotations

import hashlib
import threading
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Sequence

#: Tokens per block. Coarser than vLLM's 16: routing needs to know "most of
#: the conversation" and not the exact token.
BLOCK_TOKENS = 256


def chain_of(units: Sequence[object], salt: str, block: int = BLOCK_TOKENS) -> list[str]:
    """One hash per full block. Block i's hash covers blocks 0..i."""
    out: list[str] = []
    digest = hashlib.sha256(salt.encode("utf-8")).digest()
    for start in range(0, len(units) - block + 1, block):
        body = "\x1f".join(map(str, units[start:start + block])).encode("utf-8")
        digest = hashlib.sha256(digest + body).digest()
        out.append(digest.hex()[:20])
    return out


@dataclass
class _Held:
    blocks: OrderedDict = field(default_factory=OrderedDict)
    #: Engine process identity: its start time, or None when not exported.
    started: float | None = None
    #: A counter that only a restart can lower.
    counter: float = 0.0
    generation: int = 0
    last_verified_at: float | None = None


class PrefixIndex:
    def __init__(self, block: int = BLOCK_TOKENS) -> None:
        self.block = block
        self._held: dict[str, _Held] = {}
        self._lock = threading.Lock()

    def expected(self, worker_id: str, chain: Sequence[str]) -> int:
        """Leading tokens of this prompt the worker should have cached."""
        with self._lock:
            held = self._held.get(worker_id)
            if held is None:
                return 0
            n = 0
            for key in chain:
                if key not in held.blocks:
                    break
                held.blocks.move_to_end(key)
                n += 1
            return n * self.block

    def record(self, worker_id: str, chain: Sequence[str], capacity_tokens: int | None) -> int:
        """The worker has now prefilled this prompt. Returns blocks dropped."""
        with self._lock:
            held = self._held.setdefault(worker_id, _Held())
            for key in chain:
                held.blocks[key] = True
                held.blocks.move_to_end(key)
            if not capacity_tokens:
                return 0
            room = max(1, int(capacity_tokens) // self.block)
            dropped = 0
            while len(held.blocks) > room:
                held.blocks.popitem(last=False)
                dropped += 1
            return dropped

    def verify(
        self, worker_id: str, chain: Sequence[str], expected: int, actual: int, now: float
    ) -> int:
        """Compare with the engine's own `cached_tokens`. Returns ghost tokens.

        One block of slack: the engine never serves a prompt wholly from
        cache, because it must compute at least the last token.
        """
        with self._lock:
            held = self._held.setdefault(worker_id, _Held())
            held.last_verified_at = now
            if actual + self.block >= expected:
                return 0
            for key in chain[actual // self.block:]:
                held.blocks.pop(key, None)
            return expected - actual

    def observe_process(
        self, worker_id: str, *, started: float | None, counter: float, healthy: bool = True
    ) -> bool:
        """Clear a worker's records if its process is new. True on a restart."""
        with self._lock:
            held = self._held.setdefault(worker_id, _Held())
            if not healthy:
                return False          # its counters read as zero; wait for it to return
            restarted = counter < held.counter or (
                started is not None and held.started is not None and started > held.started + 1.0
            )
            held.counter = counter
            if started is not None:
                held.started = started
            if restarted:
                held.blocks.clear()
                held.generation += 1
                held.last_verified_at = None
            return restarted

    def snapshot(self) -> dict[str, dict]:
        with self._lock:
            return {
                wid: {
                    "tokens": len(h.blocks) * self.block,
                    "generation": h.generation,
                    "last_verified_at": h.last_verified_at,
                }
                for wid, h in self._held.items()
            }
