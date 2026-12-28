"""Part 1 of the final: how many sequences fit, and what runs out first.

    python -m control.capacity
    python -m control.capacity --workers 1
    python -m control.capacity --agent-tokens 8000

Every figure here is a PREDICTION. The measurement is the engine's own
`GPU KV cache size: N tokens` line, and `app.harness.pins.derive()` accepts
only that. This module exists so the prediction can be recomputed and argued
with, rather than read off a table somebody typed.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass

GIB = 1024**3
MIB = 1024**2


@dataclass(frozen=True)
class Model:
    """Shape figures from the model's config.json; weights from its index."""

    name: str
    kv_layers: int
    kv_heads: int
    head_dim: int
    weight_bytes: int
    dtype_bytes: int = 2

    @property
    def kv_bytes_per_token(self) -> int:
        # The leading 2 is K and V. Q is used once and never cached.
        return 2 * self.kv_layers * self.kv_heads * self.head_dim * self.dtype_bytes


QWEN3_4B = Model("Qwen3-4B-Instruct-2507", 36, 8, 128, 8_045_591_552)
QWEN25_3B = Model("Qwen2.5-3B-Instruct", 36, 2, 128, 6_171_877_376)
MODELS = {"qwen3-4b": QWEN3_4B, "qwen2.5-3b": QWEN25_3B}


@dataclass(frozen=True)
class Gpu:
    name: str
    memory_bytes: int
    #: Share of the card given to vLLM, across all of its workers.
    utilization: float
    #: Activations, CUDA context and graphs, paid by EACH worker. An assumption
    #: until the engine reports its real pool, so it is a visible field.
    overhead_bytes: int


#: What nvidia-smi reported on the rented card. The advertised 48 GiB is 49,152
#: MiB; the first version of this file used 49,140 and was too high.
A6000 = Gpu("RTX A6000", 46_068 * MIB, 0.85, int(1.55 * GIB))


def kv_pool_tokens(gpu: Gpu, model: Model, workers: int = 1) -> int:
    """KV tokens in ONE worker's pool, when `workers` share the card equally.

    (HBM x utilization / workers - weights - overhead) / kv_bytes_per_token.
    Every worker loads its own weights, so two workers hold less KV in total
    than one worker would.
    """
    if workers < 1:
        raise ValueError("workers must be at least 1")
    share = gpu.memory_bytes * gpu.utilization / workers
    left = share - model.weight_bytes - gpu.overhead_bytes
    if left <= 0:
        raise ValueError(f"{model.name} leaves no room for KV on {gpu.name}: weights bind first")
    return int(left // model.kv_bytes_per_token)


def kv_seqs(pool_tokens: int, seq_tokens: int, shared_tokens: int = 0) -> int:
    """Sequences the pool holds when `shared_tokens` of each are one cached prefix.

    The shared prefix is stored once per replica, so the pool holds
    S + n x (L - S) tokens rather than n x L.
    """
    if not 0 <= shared_tokens < seq_tokens:
        raise ValueError("shared_tokens must be at least 0 and less than seq_tokens")
    return max(0, (pool_tokens - shared_tokens) // (seq_tokens - shared_tokens))


def break_even_tokens(pool_tokens: int, seats: int) -> int:
    """The unshared sequence length at which KV and decode slots run out together."""
    return pool_tokens // seats


def first_limiter(fits: int, seats: int, margin: float = 0.15) -> str:
    """Which runs out first, or `too_close` when the paper cannot tell.

    The overhead is an estimate, so a gap inside `margin` is not a prediction.
    """
    if abs(fits - seats) <= margin * seats:
        return "too_close"
    return "kv" if fits < seats else "decode_slots"


def report(gpu: Gpu, model: Model, *, agent_tokens: int, shared_tokens: int,
           max_len: int, seats: int, workers: int) -> str:
    full = kv_pool_tokens(gpu, model, workers)
    lines = [
        "PREDICTION, not a measurement.",
        f"{model.name} on {gpu.name}: {model.kv_bytes_per_token:,} KV bytes/token "
        f"({model.kv_bytes_per_token / 1024:.0f} KiB)",
        f"{workers} worker(s), {gpu.utilization / workers:.3f} of the card each; "
        f"KV pool {full:,} tokens ({full * model.kv_bytes_per_token / GIB:.1f} GiB) per worker",
        f"{seats} seats per worker, app length {agent_tokens}, shared prefix {shared_tokens}",
        "Sequences are PER WORKER; `fleet` is all workers, without / with the shared prefix.",
        "",
        f"{'pool':>6} {'tokens':>9} {'@max_len':>9} {'@app':>6} {'@app+prefix':>12} "
        f"{'fleet':>9} {'break-even':>11}  first limiter (no prefix / prefix)",
    ]
    for fraction in (1.0, 0.40, 0.15):
        pool = int(full * fraction)
        plain = kv_seqs(pool, agent_tokens)
        cached = kv_seqs(pool, agent_tokens, shared_tokens)
        lines.append(
            f"{fraction:>6.0%} {pool:>9,} {kv_seqs(pool, max_len):>9} {plain:>6} {cached:>12} "
            f"{f'{plain * workers} / {cached * workers}':>9} "
            f"{break_even_tokens(pool, seats):>11,}  "
            f"{first_limiter(plain, seats)} / {first_limiter(cached, seats)}"
        )
    return "\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", choices=sorted(MODELS), default="qwen3-4b")
    p.add_argument("--agent-tokens", type=int, default=4500, help="ASSUMED until real traces exist")
    p.add_argument("--shared-tokens", type=int, default=1500, help="ASSUMED system prompt + tool schema")
    p.add_argument("--max-len", type=int, default=8192)
    p.add_argument("--seats", type=int, default=32, help="--max-num-seqs, per worker")
    p.add_argument("--workers", type=int, default=2, help="vLLM processes sharing the card")
    a = p.parse_args()
    print(report(A6000, MODELS[a.model], agent_tokens=a.agent_tokens,
                 shared_tokens=a.shared_tokens, max_len=a.max_len, seats=a.seats,
                 workers=a.workers))


if __name__ == "__main__":
    main()
