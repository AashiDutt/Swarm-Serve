"""Trigger each guardrail and each admission rule, through the real gateway.

    python -m benchmarks.rules --output results/rules            # the GPU
    python -m benchmarks.rules --stub --output /tmp/rules        # a laptop

The 15 runs never met most of these rules. Here each one gets the condition it
exists for. Load that must fill an engine goes around the gateway, so that the
gateway sees a full worker that it did not fill itself.

A rule whose condition could not be made is "not tested", and not a failure.
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import sys
import threading
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import httpx  # noqa: E402

from benchmarks.proofs import Proof, ask, metric, model_of, prose, until  # noqa: E402
from benchmarks.stack import GATEWAY, Engines, Gateway  # noqa: E402
from control.gateway.signals import KV_PRESSURE, STALE_S, WAITING_CEILING, shed_status  # noqa: E402

SETUP = {"profile": "constrained", "workers": 2, "prefix_caching": True}
OPTIONS = {"controls": "on", "routing": "kv", "reserve": "adaptive", "queue": "priority"}
#: The same model, so an answer or a tool call has the same format wherever it
#: was made, and a task can go on with it.
FALLBACK = "Qwen/Qwen3-4B-Instruct-2507"
COUNT = "Count from 1 to 5000 in words. Write every number.\n"
#: The gateway reads each engine about once a second.
SEEN_S = 1.5


class Load:
    """Requests that hold a place until the block ends. Closing the stream is
    how vLLM learns that it can stop."""

    def __init__(self) -> None:
        self.stop, self.threads = threading.Event(), []

    def __enter__(self) -> "Load":
        return self

    def __exit__(self, *exc: object) -> None:
        self.stop.set()
        for thread in self.threads:
            thread.join(30)

    def add(self, work, *args, **kw) -> None:
        self.threads.append(threading.Thread(target=work, args=args, kwargs=kw, daemon=True))
        self.threads[-1].start()

    def hold(self, url: str, words: int, max_tokens: int) -> None:
        body = {"model": model_of(url) if url != GATEWAY else "text", "stream": True,
                "max_tokens": max_tokens, "ignore_eos": True,
                "messages": [{"role": "user", "content": COUNT + prose(words)}]}
        if url == GATEWAY:
            body |= {"tenant": "load", "timeout_s": 120}
        try:
            with httpx.stream("POST", f"{url}/v1/chat/completions", json=body, timeout=120) as resp:
                for _ in resp.iter_lines():
                    if self.stop.is_set():
                        return
        except httpx.HTTPError:
            pass

    def repeat(self, url: str, words: int) -> None:
        model = model_of(url)
        while not self.stop.is_set():
            ask(url, prose(words), max_tokens=1, model=model)


class Rules:
    def __init__(self, proof: Proof, engines: Engines, out: Path) -> None:
        self.proof, self.engines, self.out = proof, engines, out

    def each(self, name: str) -> list[float]:
        return [metric(u, name) for u in self.engines.urls]

    def refused(self, claim: str, reason: str, send=None, *, ready: bool = True, extra: str = "") -> None:
        """This call must get this reason, with its status and its Retry-After,
        and no engine may see it."""
        if not ready:
            self.proof.check(claim, None, f"the condition was not reached; {extra}")
            return
        before = metric(GATEWAY, "orch_dispatch_total")
        counted = metric(GATEWAY, "orch_shed_total", reason=reason)
        got = (send or (lambda: ask(GATEWAY, prose(50))))()
        sent = metric(GATEWAY, "orch_dispatch_total") - before
        counted = metric(GATEWAY, "orch_shed_total", reason=reason) - counted
        status, retry, _ = shed_status(reason)
        self.proof.check(
            claim,
            (got["status"], got["reason"], got["retry_after"]) ==
            (status, reason, None if retry is None else str(retry)) and sent == 0 and counted == 1,
            f"{got['status']} {got['reason']}, Retry-After {got['retry_after']}, "
            f"{sent:g} engine calls{'; ' + extra if extra else ''}")

    def recovers(self, after: str) -> None:
        took = until(20, lambda: ask(GATEWAY, prose(50))["status"] == 200)
        self.proof.check(f"A normal call is served again after {after}", took is not None,
                         "not in 20 s" if took is None else f"after {took:.1f} s")

    # --- the rules

    def guardrails(self) -> None:
        def post(change: dict) -> tuple[int, str]:
            body = {"model": "text", "max_tokens": 8, "messages": [{"role": "user", "content": "hi"}]}
            resp = httpx.post(f"{GATEWAY}/v1/chat/completions", json=body | change, timeout=30)
            return resp.status_code, (resp.json().get("error") or {}).get("type")

        for reason, change in {
            "model_not_allowed": {"model": "gpt-x"},
            "empty_prompt": {"messages": [{"role": "user", "content": " "}]},
            "bad_max_tokens": {"max_tokens": 0},
            "max_tokens_too_large": {"max_tokens": 9000},
            "prompt_too_long": {"messages": [{"role": "user", "content": "a" * 41_000}]},
            "workflow_budget_exhausted": {"workflow_tokens_spent": 10**9},
        }.items():
            arrived = metric(GATEWAY, "orch_requests_total")
            got = post(change)
            arrived = metric(GATEWAY, "orch_requests_total") - arrived
            counted = metric(GATEWAY, "orch_guard_rejected_total", reason=reason)
            self.proof.check(f"Guardrail {reason}", got == (400, reason) and not arrived and counted == 1,
                             f"{got[0]} {got[1]}; {arrived:g} calls reached admission")

        got = httpx.post(f"{GATEWAY}/v1/chat/completions", content=b"{not json", timeout=30)
        code = (got.json().get("error") or {}).get("code")
        counted = metric(GATEWAY, "orch_guard_rejected_total", reason="bad_json")
        self.proof.check("Guardrail bad_json", (got.status_code, code, counted) == (400, "bad_json", 1),
                         f"{got.status_code} {code}")

    def at_the_door(self) -> None:
        self.refused("A request that cannot fit the context window is refused", "over_model_len",
                     # One token per word: 6,000 + 4,096 is over 8,192 with the real
                     # tokenizer too, and the text stays under the guardrail limit.
                     lambda: ask(GATEWAY, prose(6000), max_tokens=4096))
        self.refused("A deadline that cannot be met is refused", "deadline_unmeetable",
                     lambda: ask(GATEWAY, prose(600), timeout_s=0.01))

    def fill(self, load: Load, workers: list[int]) -> bool:
        """Add requests until these pools are over the limit. Small steps: a
        pool that is too full makes vLLM preempt, and its use then falls."""
        urls = [self.engines.urls[i] for i in workers]
        end = time.monotonic() + 45
        while time.monotonic() < end:
            low = [u for u in urls if metric(u, "vllm:kv_cache_usage_perc") <= KV_PRESSURE + 0.01]
            if not low:
                return True
            for url in low:
                load.add(load.hold, url, 1500, 1500)
            time.sleep(0.5)
        return False

    def kv(self) -> None:
        with Load() as load:
            ready = self.fill(load, [0])
            time.sleep(SEEN_S)
            use = [round(x, 2) for x in self.each("vllm:kv_cache_usage_perc")]
            before = [metric(GATEWAY, "orch_dispatch_total", pod=p) for p in self.pods()]
            got = ask(GATEWAY, prose(50))
            sent = [metric(GATEWAY, "orch_dispatch_total", pod=p) - b
                    for p, b in zip(self.pods(), before)]
            ready = ready and use[0] > KV_PRESSURE
            self.proof.check("One worker over the KV limit: the call goes to the other one",
                             (got["status"] == 200 and sent == [0, 1]) if ready else None,
                             f"KV use {use}; status {got['status']}; dispatches {sent}")
            ready = self.fill(load, [0, 1])
            time.sleep(SEEN_S)
            use = [round(x, 2) for x in self.each("vllm:kv_cache_usage_perc")]
            self.refused("Both workers over the KV limit: the call is refused", "kv_pressure",
                         ready=ready and min(use) > KV_PRESSURE, extra=f"KV use {use}")
        self.recovers("the KV load ended")

    def pods(self) -> list[str]:
        """Pod names, in the order of the engine urls."""
        from control.router.pools import build_pools

        old = {k: os.environ.get(k) for k in ("PREFILL_URLS", "DECODE_URLS", "LAB_TOPOLOGY")}
        os.environ |= {"PREFILL_URLS": ",".join(self.engines.urls),
                       "DECODE_URLS": ",".join(self.engines.urls), "LAB_TOPOLOGY": "aggregated"}
        try:
            return [w.id for w in build_pools()[1]]
        finally:
            for key, value in old.items():
                os.environ.pop(key) if value is None else os.environ.__setitem__(key, value)

    def engine_queue(self) -> None:
        with Load() as load:
            for url in self.engines.urls:
                for _ in range(32 + 2 * WAITING_CEILING):
                    load.add(load.hold, url, 20, 500)
            limit = WAITING_CEILING * len(self.engines.urls)
            ready = until(15, lambda: sum(self.each("vllm:num_requests_waiting")) > limit) is not None
            time.sleep(SEEN_S)
            waiting = self.each("vllm:num_requests_waiting")
            self.refused("Too many requests wait inside vLLM: the call is refused", "queue_depth",
                         ready=ready and sum(waiting) > limit,
                         extra=f"waiting in vLLM {waiting}, limit {limit}")
        self.recovers("the vLLM queue emptied")

    def stale(self) -> None:
        """A frozen engine: the process lives, and its metrics stop."""
        def send(sig: int, workers) -> None:
            for worker in workers:
                os.killpg(worker.proc.pid, sig)

        workers = self.engines.workers
        try:
            send(signal.SIGSTOP, workers[:1])
            time.sleep(STALE_S + SEEN_S)
            got = ask(GATEWAY, prose(50))
            self.proof.check("One worker has no fresh metrics: the other one serves the call",
                             got["status"] == 200, f"{got['status']} {got['reason'] or ''}")
            send(signal.SIGSTOP, workers[1:])
            time.sleep(STALE_S + SEEN_S)
            began = time.monotonic()
            ask(GATEWAY, prose(50))      # this one finds out, and waits for both timeouts
            print(f"   the first call was answered after {time.monotonic() - began:.1f} s", flush=True)
            self.refused("No worker has fresh metrics: the call is refused", "no_signal")
        finally:
            send(signal.SIGCONT, workers)
        self.recovers("the engines came back")

    def tenant(self) -> None:
        for _ in range(4):
            got = ask(GATEWAY, prose(500), tenant="noisy")
        self.refused("A tenant over its token limit is refused", "tenant_tokens",
                     # Larger than the others: the limit refills all the time.
                     lambda: ask(GATEWAY, prose(850), tenant="noisy"),
                     ready=got["reason"] == "tenant_tokens")
        other = ask(GATEWAY, prose(20), tenant="quiet")
        self.proof.check("Another tenant is still served", other["status"] == 200, f"{other['status']}")

    def slo(self) -> None:
        for _ in range(40):
            ask(GATEWAY, prose(20), tenant="live")
        self.refused("Live TTFT is over its target: background work is refused", "ttft_slo",
                     lambda: ask(GATEWAY, prose(20), tenant="batch-1"))
        live = ask(GATEWAY, prose(20), tenant="live")
        self.proof.check("A live call is served at the same time", live["status"] == 200, f"{live['status']}")

    def expired(self) -> None:
        with Load() as load:
            for _ in self.engines.urls:
                load.add(load.hold, GATEWAY, 20, 900)
            ready = until(15, lambda: min(self.each("vllm:num_requests_running")) >= 1) is not None
            self.refused("A request whose deadline passes in our queue is refused", "timeout_queue",
                         lambda: ask(GATEWAY, prose(20), timeout_s=2.5), ready=ready,
                         extra=f"running {self.each('vllm:num_requests_running')}, one seat each")
        self.recovers("the seats became free")

    def straggler(self) -> None:
        """Long new prompts on one worker, very short ones on the other."""
        fast, slow = self.pods()
        refused, live = [], []
        before = metric(GATEWAY, "orch_dispatch_total", pod=slow)
        with Load() as load:
            for _ in range(2):
                load.add(load.repeat, self.engines.urls[0], 10)
            for _ in range(6):
                load.add(load.repeat, self.engines.urls[1], 800)
            end = time.monotonic() + 12
            while time.monotonic() < end:
                got = ask(GATEWAY, prose(20), tenant="batch-1")
                if got["reason"] == "p99_spread":
                    refused.append(got)
                    was = metric(GATEWAY, "orch_dispatch_total", pod=slow)
                    answer = ask(GATEWAY, prose(20), tenant="live")
                    moved = metric(GATEWAY, "orch_dispatch_total", pod=slow) - was
                    live.append((answer["status"], moved))
                time.sleep(0.1)
        seen = f"{len(refused)} background calls refused"
        self.proof.check("One worker is much slower: background work is refused",
                         all((h["status"], h["retry_after"]) == (503, "2") for h in refused)
                         if refused else None, seen)
        served = sum(s == 200 for s, _ in live)
        away = sum(not m for _, m in live)
        # The state can end between the two calls, so not every one must match.
        self.proof.check("Live work is served at the same time, by the other worker",
                         served == len(live) and away >= 0.9 * len(live) if live else None,
                         f"{served} of {len(live)} served, {away} of them not on the slow worker {slow}")
        self.recovers("the slow worker recovered")

    def overflow(self) -> None:
        """The decision only. No endpoint is set, so nothing leaves this machine."""
        trace = self.out / "overflow" / "trace.jsonl"
        with Load() as load:
            for url in self.engines.urls:
                for _ in range(32 + 2 * WAITING_CEILING):
                    load.add(load.hold, url, 20, 500)
            limit = WAITING_CEILING * len(self.engines.urls)
            ready = until(15, lambda: sum(self.each("vllm:num_requests_waiting")) > limit) is not None
            time.sleep(SEEN_S)
            background = ask(GATEWAY, prose(50), tenant="batch-1")
            answers = [ask(GATEWAY, prose(50), tenant="live") for _ in range(5)]
        rows = [json.loads(line) for line in trace.read_text().splitlines()][-6:]
        ready = ready and [a["status"] for a in [background, *answers]] == [503] * 6
        did = [r.get("stay") or r["happened"] for r in rows]
        self.proof.check("A 503 for live work is recorded as overflow, up to the limit",
                         did[1:6] == ["would_overflow"] * 3 + ["budget_spent"] * 2 if ready else None,
                         f"{did[1:6]}, limit 3, model {rows[1].get('overflow_model')}")
        self.proof.check("The app still gets the 503 and its retry time",
                         all(a["retry_after"] for a in answers) if ready else None,
                         f"{[(a['status'], a['reason'], a['retry_after']) for a in answers[:1]]}")
        self.proof.check("Background work stays", did[0] == "background" if ready else None, did[0])
        sent = metric(GATEWAY, "orch_overflow_total")
        would = metric(GATEWAY, "orch_overflow_would_total")
        self.proof.check("Nothing was sent out", sent == 0 and (would == 3 or not ready),
                         f"{sent:g} sent, {would:g} recorded")
        self.recovers("the vLLM queue emptied")
        late = ask(GATEWAY, prose(600), timeout_s=0.01)
        last = json.loads(trace.read_text().splitlines()[-1])
        self.proof.check("A 429 stays, and is not an overflow decision",
                         late["status"] == last["status"] == 429 and "overflow_model" not in last,
                         f"{late['status']} {late['reason']}")


def run(engines: Engines, out: Path, env: dict, only: str | None = None) -> Proof:
    proof = Proof("Each guardrail and admission rule")
    engines.use(SETUP)
    rules = Rules(proof, engines, out)
    for name, change, steps in (
        ("rules", {}, (rules.guardrails, rules.at_the_door, rules.kv, rules.engine_queue,
                       rules.stale)),
        ("straggler", {}, (rules.straggler,)),
        # The model is named and no endpoint is set: decide, record, send nothing.
        ("overflow", {"OVERFLOW_MODEL": FALLBACK, "OVERFLOW_MAX_REQS": "3"}, (rules.overflow,)),
        ("tenant", {"ORCH_TENANT_TOKENS_PER_MIN": "1500"}, (rules.tenant,)),
        ("slo", {"ORCH_TTFT_TARGET_S": "0.001"}, (rules.slo,)),
        ("seats", {"ORCH_SEATS": "1"}, (rules.expired,)),
    ):
        if only and name != only:
            continue
        (out / name / "trace.jsonl").unlink(missing_ok=True)
        with Gateway(out / name, engines.urls, OPTIONS, **{**env, **change}):
            for step in steps:
                print(f"== {step.__name__}", flush=True)
                try:
                    step()
                except Exception as exc:   # one broken step must not hide the others
                    proof.check(f"{step.__name__} ran to its end", False, f"{type(exc).__name__}: {exc}")
    return proof


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", default="results/rules")
    parser.add_argument("--stub", action="store_true")
    parser.add_argument("--only", choices=("rules", "straggler", "overflow", "tenant", "slo", "seats"))
    args = parser.parse_args()
    out, env = Path(args.output).resolve(), {}
    if not args.stub:
        from app.harness.pins import read, require, require_profile

        require()
        require_profile(SETUP["profile"])
        pin = read()["tokenizer"]
        env = {"ORCH_TOKENIZER": pin["repo"], "ORCH_TOKENIZER_REVISION": pin["revision"]}
    out.mkdir(parents=True, exist_ok=True)
    engines = Engines(out / "logs", stub=args.stub)
    try:
        proof = run(engines, out, env, args.only)
    finally:
        engines.stop()
    (out / (f"rules-{args.only}.json" if args.only else "rules.json")).write_text(json.dumps(
        {"name": proof.name, "stub": args.stub, "checks": proof.checks}, indent=2) + "\n")
    count = Counter(c["passed"] for c in proof.checks)
    print(f"{count[True]} passed, {count[False]} failed, {count[None]} not tested")
    return 1 if count[False] else 0


if __name__ == "__main__":
    raise SystemExit(main())
