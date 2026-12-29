"""Requests that look like agent steps, and the numbers one client sees.

Used by the follow-up experiments and by `app/locustfile.py`, so both send the
same traffic. The code in the prompts is the code that the real agents read.
"""

from __future__ import annotations

import asyncio
import json
import random
import time
import uuid
from functools import lru_cache
from pathlib import Path

import httpx

from app.harness.agent import RULES

REPOS = Path(__file__).resolve().parents[1] / "app/repos"
#: kind -> (characters of new code, output limit). Code is about 3.3
#: characters a token, so `long` is about 6,000 new tokens.
KINDS = {"short": (1_500, 200), "step": (6_000, 200), "long": (20_000, 64)}
ASK = "Read this code. Then explain, function by function, what it does and what could fail."


@lru_cache(maxsize=1)
def _code() -> str:
    return "\n".join(p.read_text() for p in sorted(REPOS.glob("*/**/*.py")))


def turn(kind: str = "step", *, tenant: str = "swarm-0", timeout_s: float = 30.0,
         rng: random.Random | None = None, max_tokens: int | None = None) -> dict:
    """One streamed agent step. The rules are the same in each one, and can come
    from the prefix cache. The code after them starts at a random place."""
    rng = rng or random
    size, limit = KINDS[kind]
    code = _code()
    at = rng.randrange(len(code) - size)
    return {
        "model": "text", "stream": True, "stream_options": {"include_usage": True},
        "id": uuid.uuid4().hex, "tenant": tenant, "timeout_s": timeout_s,
        "max_tokens": max_tokens or limit,
        "messages": [{"role": "system", "content": RULES},
                     {"role": "user", "content": f"{uuid.uuid4().hex}\n{ASK}\n\n{code[at:at + size]}"}],
    }


def headers(agent: str, kind: str) -> dict[str, str]:
    return {"X-Session-ID": "load", "X-Agent-ID": agent, "X-Agent-Role": "coder", "X-Task": kind}


class Reading:
    """What a client learns from the lines of one stream."""

    def __init__(self) -> None:
        self.began = self.last = time.monotonic()
        self.ttft_s: float | None = None
        self.gaps: list[float] = []
        self.output = 0
        self.error: str | None = None

    def line(self, text: str) -> None:
        if not text.startswith("data:") or text[5:].strip() == "[DONE]":
            return
        chunk = json.loads(text[5:])
        if error := chunk.get("error"):
            self.error = error.get("code") or error.get("type") or "error"
        if usage := chunk.get("usage"):
            self.output = usage.get("completion_tokens") or 0
        if any((c.get("delta") or {}).get("content") for c in chunk.get("choices") or []):
            now = time.monotonic()
            if self.ttft_s is None:
                self.ttft_s = now - self.began
            else:
                self.gaps.append(now - self.last)
            self.last = now


async def send(client: httpx.AsyncClient, url: str, body: dict, agent: str, kind: str, zero: float) -> dict:
    read, status, reason = Reading(), 0, None
    try:
        async with client.stream("POST", f"{url}/v1/chat/completions", json=body,
                                 headers=headers(agent, kind)) as resp:
            status = resp.status_code
            if status != 200:
                error = json.loads(await resp.aread() or b"{}").get("error") or {}
                reason = error.get("code") or error.get("type")
            else:
                async for text in resp.aiter_lines():
                    read.line(text)
                if read.error:
                    status, reason = 502, read.error
    except (httpx.HTTPError, ValueError) as exc:
        status, reason = 0, type(exc).__name__
    return {"at": read.began - zero, "kind": kind, "tenant": body["tenant"], "status": status,
            "reason": reason, "ttft_s": read.ttft_s, "gaps": read.gaps, "output": read.output,
            "total_s": time.monotonic() - read.began}


class Users:
    """Users that each send, wait for the answer, and send again."""

    def __init__(self, url: str, *, model: str = "text", seed: int = 7) -> None:
        self.url, self.model, self.zero = url, model, time.monotonic()
        self.rows: list[dict] = []
        self.rng = random.Random(seed)
        self.client = httpx.AsyncClient(timeout=httpx.Timeout(90, connect=10), limits=httpx.Limits(
            max_connections=None, max_keepalive_connections=0))
        self.tasks: list[asyncio.Task] = []
        self.open: dict[str, float] = {}      # requests on their way, and when they began
        self.leaving: set[str] = set()        # tenants that send nothing new

    @property
    def now(self) -> float:
        return time.monotonic() - self.zero

    def add(self, count: int, kind: str, tenant: str, *, pause_s: float = 0.0, **options) -> None:
        self.tasks += [asyncio.create_task(self._user(f"{tenant}-{i}", kind, tenant, pause_s, options),
                                           name=tenant) for i in range(count)]

    async def _user(self, name: str, kind: str, tenant: str, pause_s: float, options: dict) -> None:
        while tenant not in self.leaving:
            body = turn(kind, tenant=tenant, rng=self.rng, **options) | {"model": self.model}
            self.open[name] = self.now
            row = await send(self.client, self.url, body, name, kind, self.zero)
            self.rows.append(row)
            del self.open[name]
            # A refused client waits before it asks again, as our agents do.
            await asyncio.sleep(pause_s if row["status"] == 200 else 1.0)

    async def settle(self, before: float, limit_s: float = 60.0) -> None:
        """Wait for every request that began before this moment. Without it the
        slowest ones are missing from the numbers."""
        end = self.now + limit_s
        while self.now < end and any(began < before for began in self.open.values()):
            await asyncio.sleep(0.05)

    async def leave(self, *tenants: str) -> None:
        """These users finish what they sent, and send nothing new."""
        self.leaving |= set(tenants)
        gone = [t for t in self.tasks if t.get_name() in tenants]
        await asyncio.wait(gone, timeout=60)
        self.leaving -= set(tenants)
        self.tasks = [t for t in self.tasks if t not in gone]
        for task in gone:
            task.cancel()

    async def stop(self) -> None:
        for task in self.tasks:
            task.cancel()
        await asyncio.gather(*self.tasks, return_exceptions=True)
        self.tasks = []

    async def __aenter__(self) -> "Users":
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.stop()
        await self.client.aclose()


def quant(values: list[float], q: float) -> float | None:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(q * len(ordered)))] if ordered else None


def summary(rows: list[dict]) -> dict:
    """Latency of the answers, and every request that got none."""
    good = [r for r in rows if r["status"] == 200]
    ttft = [r["ttft_s"] for r in good if r["ttft_s"] is not None]
    gaps = [g for r in good for g in r["gaps"]]
    refused = [r for r in rows if r["status"] in (429, 503, 529) and r["reason"] != "no_eligible_pod"]
    reasons: dict[str, int] = {}
    for r in rows:
        if r["status"] != 200:
            reasons[f"{r['status']} {r['reason']}"] = reasons.get(f"{r['status']} {r['reason']}", 0) + 1
    return {"sent": len(rows), "served": len(good), "refused": len(refused),
            "errors": len(rows) - len(good) - len(refused), "reasons": reasons,
            "ttft_p50_s": quant(ttft, .5), "ttft_p95_s": quant(ttft, .95), "ttft_p99_s": quant(ttft, .99),
            "gap_p50_s": quant(gaps, .5), "gap_p99_s": quant(gaps, .99), "gap_max_s": max(gaps, default=None),
            "output_tokens": sum(r["output"] for r in good)}
