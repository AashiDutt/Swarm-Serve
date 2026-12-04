"""One engine interface, two implementations: a real vLLM, and a fake.

Every measurement script talks to this, so each one can be dry-run on a
laptop before a GPU is rented. That is the P0 gate, and it is also the only
way to find out that a script's own arithmetic is wrong while it is still
free to find out.

**The fake is not a measurement and is never allowed to look like one.**
`FakeEngine` generates timings from a declared model, so a dry run checks
that a script *recovers the parameters it was given* -- an honest test of
the fitter rather than a pretend experiment. Every artefact a fake run
writes carries `synthetic: true`, and `_artefact.require_measured` refuses
to read one where a real number is needed.
"""

from __future__ import annotations

import json
import random
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Protocol


@dataclass(frozen=True)
class Sample:
    """One completion, as a measurement script sees it."""

    prompt_tokens: int
    output_tokens: int
    ttft_s: float
    total_s: float
    #: Requests the engine had waiting when this one arrived, if it says.
    waiting_on_arrival: float | None = None
    error: str | None = None

    @property
    def ok(self) -> bool:
        return self.error is None

    @property
    def decode_s(self) -> float:
        return max(0.0, self.total_s - self.ttft_s)

    @property
    def itl_s(self) -> float | None:
        """Mean inter-token latency. Needs at least two output tokens."""
        if self.output_tokens < 2:
            return None
        return self.decode_s / (self.output_tokens - 1)


class Engine(Protocol):
    kind: str
    name: str

    def capabilities(self) -> dict[str, Any]: ...

    def complete(
        self,
        prompt_tokens: int,
        max_new_tokens: int,
        *,
        priority: int = 0,
        seed: int = 0,
        prefix_hash: str | None = None,
    ) -> Sample: ...

    def metrics(self) -> dict[str, float]: ...



def cache_config(text: str) -> dict[str, int]:
    """num_gpu_blocks and block_size, from vllm:cache_config_info's labels.

    `control.router.pools` already turns these into a token count, which is
    what the gateway needs. The block count itself is needed separately here,
    because `--num-gpu-blocks-override` is expressed in blocks and the only
    way to know it was honoured is to compare blocks with blocks.
    """
    out: dict[str, int] = {}
    for line in text.splitlines():
        if not line.startswith("vllm:cache_config_info"):
            continue
        labels = line[line.find("{") + 1 : line.rfind("}")]
        for part in labels.split(","):
            key, _, value = part.partition("=")
            key = key.strip()
            if key in ("num_gpu_blocks", "block_size"):
                try:
                    out[key] = int(float(value.strip().strip('"')))
                except ValueError:
                    pass
    return out


# ---- the real thing ------------------------------------------------------


class HttpEngine:
    """A vLLM OpenAI-compatible server."""

    kind = "http"

    def __init__(self, base_url: str, model: str = "", timeout_s: float = 600.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.name = self.base_url
        self.model = model
        self.timeout_s = timeout_s

    def _get(self, path: str) -> str:
        with urllib.request.urlopen(f"{self.base_url}{path}", timeout=10) as response:
            return response.read().decode("utf-8", "replace")

    def metrics(self) -> dict[str, float]:
        from control.router.pools import parse_vllm_metrics

        try:
            return parse_vllm_metrics(self._get("/metrics"))
        except (OSError, urllib.error.URLError):
            return {}

    def capabilities(self) -> dict[str, Any]:
        """What the engine says about itself. Read, never assumed."""
        out: dict[str, Any] = {"base_url": self.base_url}
        try:
            models = json.loads(self._get("/v1/models"))
            served = [m.get("id") for m in models.get("data", [])]
            out["models"] = served
            out["model"] = self.model or (served[0] if served else "")
        except (OSError, urllib.error.URLError, json.JSONDecodeError) as exc:
            out["models_error"] = str(exc)
        parsed = self.metrics()
        out["metrics_reachable"] = bool(parsed)
        out["reports_kv_capacity"] = "kv_capacity_tokens" in parsed
        out["kv_capacity_tokens"] = parsed.get("kv_capacity_tokens")
        out["reports_kv_usage"] = "kv_cache_usage" in parsed
        out["reports_prefix_cache"] = "prefix_hit_rate" in parsed or "prefix_queries" in parsed
        config = self.cache_config()
        out["num_gpu_blocks"] = config.get("num_gpu_blocks")
        out["block_size"] = config.get("block_size")
        return out

    def cache_config(self) -> dict[str, int]:
        try:
            return cache_config(self._get("/metrics"))
        except (OSError, urllib.error.URLError):
            return {}

    def kv_blocks(self) -> int | None:
        """The engine's own GPU block count, or None if it does not say."""
        return self.cache_config().get("num_gpu_blocks")

    def complete(
        self,
        prompt_tokens: int,
        max_new_tokens: int,
        *,
        priority: int = 0,
        seed: int = 0,
        prefix_hash: str | None = None,
    ) -> Sample:
        # The prompt is built from prompt_tokens alone, so the same length is
        # the same text and a real engine's prefix cache hits on its own.
        from control.gateway.types import Request
        from control.router.pools import VLLMWorker

        worker = VLLMWorker("probe", self.base_url, timeout_s=self.timeout_s)
        waiting = self.metrics().get("waiting")
        req = Request(
            id=f"probe-{seed}-{prompt_tokens}-{max_new_tokens}",
            arrival_t=time.time(),
            priority=priority,
            prompt_tokens=prompt_tokens,
            max_new_tokens=max_new_tokens,
            prefix_hash=prefix_hash,
            timeout_s=self.timeout_s,
            tenant="calibration",
            tokens_measured=True,
            sampling={"temperature": 0.0, "seed": seed},
            messages=[{"role": "user", "content": "x " * prompt_tokens}],
        )
        try:
            out = worker.enqueue(req, phase="both")
        except (OSError, TimeoutError, urllib.error.URLError) as exc:
            return Sample(prompt_tokens, 0, 0.0, 0.0, waiting, error=type(exc).__name__)
        if not isinstance(out, dict):
            return Sample(prompt_tokens, 0, 0.0, 0.0, waiting, error="no_response")
        usage = out.get("usage") or {}
        return Sample(
            prompt_tokens=int(usage.get("prompt_tokens") or prompt_tokens),
            output_tokens=int(usage.get("completion_tokens") or 0),
            ttft_s=float(out.get("ttft_s") or 0.0),
            total_s=float(out.get("total_s") or 0.0),
            waiting_on_arrival=waiting,
        )


# ---- the fake ------------------------------------------------------------


@dataclass(frozen=True)
class SyntheticTiming:
    """The timing model a dry run is measured against.

    A script that recovers these numbers from `FakeEngine` has arithmetic
    that works. A script that recovers something else has a bug, and finding
    that out costs nothing here.
    """

    #: TTFT = `ttft_intercept_s` + prompt_tokens / `prefill_rate_tok_s`
    ttft_intercept_s: float = 0.040
    prefill_rate_tok_s: float = 4_000.0
    #: Seconds between output tokens.
    itl_s: float = 0.012
    #: Added to TTFT per request already waiting.
    queue_s_per_waiting: float = 0.25
    #: Relative noise on every duration. Zero makes a dry run exact.
    jitter: float = 0.0


@dataclass
class FakeEngine:
    """Synthetic timings over a `FakeWorker`'s real KV accounting.

    The KV budget, the slice-OOM behaviour and the prefix cache are the
    genuine article, because they come from `FakeWorker`. Only the clock is
    invented.
    """

    timing: SyntheticTiming = field(default_factory=SyntheticTiming)
    kv_capacity: int = 211_000
    name: str = "fake-gpu-0"
    waiting: float = 0.0
    kind: str = "fake"
    seed: int = 0

    def __post_init__(self) -> None:
        from control.router.pools import FakeWorker

        self.worker = FakeWorker(self.name, kv_capacity=self.kv_capacity)
        self._rng = random.Random(self.seed)
        self.completed = 0

    def _jitter(self, value: float) -> float:
        if not self.timing.jitter:
            return value
        return value * (1.0 + self._rng.uniform(-self.timing.jitter, self.timing.jitter))

    def kv_blocks(self) -> int | None:
        """None, deliberately.

        FakeWorker has a KV ceiling but no block table, and reporting a number
        here would let the override probe pass in a dry run while saying
        nothing about whether vLLM honours the flag. Unknown is the true
        answer on the laptop.
        """
        return None

    def capabilities(self) -> dict[str, Any]:
        return {
            "base_url": "fake://",
            "model": "fake-model",
            "models": ["fake-model"],
            "metrics_reachable": True,
            "reports_kv_capacity": True,
            "kv_capacity_tokens": self.kv_capacity,
            "reports_kv_usage": True,
            "reports_prefix_cache": True,
        }

    def metrics(self) -> dict[str, float]:
        return {
            "running": float(len(self.worker._decode_left)),
            "waiting": float(self.waiting),
            "kv_cache_usage": self.worker.kv_used / max(1, self.kv_capacity),
            "kv_capacity_tokens": float(self.kv_capacity),
        }

    def complete(
        self,
        prompt_tokens: int,
        max_new_tokens: int,
        *,
        priority: int = 0,
        seed: int = 0,
        prefix_hash: str | None = None,
    ) -> Sample:
        from control.gateway.types import Request
        from control.router.pools import SliceOOM

        t = self.timing
        waiting = float(self.waiting)
        # Prefill is charged for the tokens the cache does not already hold, so
        # a second identical prompt really is faster here. Without this a dry
        # run of declare_warm reports the same number twice and could not catch
        # cold and warm being swapped.
        cached = int(self.worker.bus.cached(self.name, prefix_hash)) if prefix_hash else 0
        to_prefill = max(0, int(prompt_tokens) - cached)
        req = Request(
            id=f"fake-{self.completed}",
            arrival_t=0.0,
            priority=priority,
            prompt_tokens=prompt_tokens,
            max_new_tokens=max_new_tokens,
            prefix_hash=prefix_hash,
            timeout_s=600.0,
            tenant="calibration",
            tokens_measured=True,
        )
        self.completed += 1
        try:
            self.worker.enqueue(req, phase="both")
        except SliceOOM:
            return Sample(prompt_tokens, 0, 0.0, 0.0, waiting, error="slice_oom")
        self.worker.run_until_idle()

        ttft = self._jitter(
            t.ttft_intercept_s + to_prefill / t.prefill_rate_tok_s
        ) + waiting * t.queue_s_per_waiting
        out_tokens = max(1, int(max_new_tokens))
        decode = self._jitter(t.itl_s * (out_tokens - 1))
        self.worker.abort(req.id)                 # release the KV, as a finish would
        return Sample(prompt_tokens, out_tokens, ttft, ttft + decode, waiting)


def engine_from_arg(value: str, **kw) -> Engine:
    """`fake` or a base URL. One flag, so every script dry-runs the same way."""
    if value in ("fake", "fake://"):
        return FakeEngine(**kw)
    return HttpEngine(value)
