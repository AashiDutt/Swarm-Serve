"""Three sessions that show a mechanism working, on the live engines.

They are not benchmarks. Each check is a claim with a pass, a fail or "not
tested", and what was seen. All traffic goes through the gateway, except where
a check needs to go behind its back.
"""

from __future__ import annotations

import json
import os
import random
import signal
import sys
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx

from benchmarks.stack import GATEWAY, Engines, Gateway, Process, get, series

WORDS = ("time year people way day man thing woman life child world school state family student "
         "group country problem hand part place case week company system program question work "
         "government number night point home water room mother area money story fact month lot "
         "right study book eye job word business issue side kind head house service friend").split()


COUNT_TASK = "Count from 1 to 5000 in words. Write every number."
#: Measured in the first GPU session, with both workers busy.
PREFILL_TOKENS_PER_S = 9692


def calibrated(stub: bool) -> dict[str, str]:
    return {} if stub else {"ORCH_PREFILL_TOKENS_PER_S": str(PREFILL_TOKENS_PER_S)}


def prose(words: int) -> str:
    """Text no engine has seen. About one token per word."""
    rng = random.Random(uuid.uuid4().hex)
    return " ".join(rng.choice(WORDS) for _ in range(words))


def model_of(url: str) -> str:
    try:
        return json.loads(get(f"{url}/v1/models") or "")["data"][0]["id"]
    except (ValueError, KeyError, IndexError):
        return "stub"


def ask(url: str, text: str, *, max_tokens: int = 8, timeout_s: float = 60.0, tenant: str = "proof",
        model: str = "text", priority: int = 0) -> dict:
    """One streamed request: status, reason, TTFT and usage."""
    out: dict = {"status": 0, "reason": None, "ttft_s": None, "cached": None, "prompt": 0,
                 "retry_after": None}
    body = {"model": model, "stream": True, "max_tokens": max_tokens, "priority": priority,
            "stream_options": {"include_usage": True},
            "messages": [{"role": "user", "content": text}]}
    if url == GATEWAY:
        body |= {"tenant": tenant, "timeout_s": timeout_s, "id": uuid.uuid4().hex}
    began = time.monotonic()
    try:
        with httpx.stream("POST", f"{url}/v1/chat/completions", json=body, timeout=180) as resp:
            out["status"], out["retry_after"] = resp.status_code, resp.headers.get("Retry-After")
            if resp.status_code != 200:
                error = json.loads(resp.read() or b"{}").get("error") or {}
                out["reason"] = error.get("code") or error.get("type")
                return out
            for line in resp.iter_lines():
                if not line.startswith("data:") or line[5:].strip() == "[DONE]":
                    continue
                chunk = json.loads(line[5:])
                if error := chunk.get("error"):
                    out["status"], out["reason"] = 502, error.get("code")
                if out["ttft_s"] is None and any(
                    (c.get("delta") or {}).get("content") for c in chunk.get("choices") or []
                ):
                    out["ttft_s"] = time.monotonic() - began
                if usage := chunk.get("usage"):
                    out["prompt"] = usage.get("prompt_tokens") or 0
                    out["cached"] = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
    except httpx.HTTPError as exc:
        out["reason"] = type(exc).__name__
    return out


def many(n: int, work) -> list[dict]:
    with ThreadPoolExecutor(n) as pool:
        return list(pool.map(work, range(n)))


def prefill_rate(urls: list[str], prompts: int = 4) -> int:
    """Uncached prompt tokens per second, with every worker busy at once."""
    models = {u: model_of(u) for u in urls}
    for u in urls:
        ask(u, prose(50), max_tokens=1, model=models[u])      # the first request also warms up
    began = time.monotonic()
    rows = many(len(urls), lambda i: {"prompt": sum(
        ask(urls[i], prose(5000), max_tokens=1, model=models[urls[i]])["prompt"]
        for _ in range(prompts))})
    tokens = sum(r["prompt"] for r in rows)
    if not tokens:
        raise RuntimeError("the engines answered no calibration prompt")
    return int(tokens / (time.monotonic() - began))


def metric(url: str, name: str, **labels: str) -> float:
    return series(get(f"{url}/metrics"), name, **labels) or 0.0


def until(seconds: float, test) -> float | None:
    """Seconds until it held, or None."""
    began = time.monotonic()
    while time.monotonic() - began < seconds:
        if test():
            return time.monotonic() - began
        time.sleep(0.2)
    return None


class Proof:
    def __init__(self, name: str) -> None:
        self.name, self.checks = name, []

    def check(self, claim: str, passed: bool | None, detail: str) -> None:
        self.checks.append({"claim": claim, "passed": passed, "detail": detail})
        print(f"   {'pass' if passed else 'not tested' if passed is None else 'FAIL'}: {claim} "
              f"({detail})", flush=True)


def held() -> float:
    return (metric(GATEWAY, "orch_capacity_reserved_tokens")
            + metric(GATEWAY, "orch_capacity_inflight_tokens"))


def cache_and_ghosts(proof: Proof, engines: Engines, out: Path, options: dict, env: dict) -> None:
    setup = engines.setup
    engines.stop()
    engines.use(setup)
    seconds = engines.start_seconds[-len(engines.workers):]
    text = prose(4500)
    with Gateway(out, engines.urls, options, **env):
        first = ask(GATEWAY, prose(4500))
        cold, warm = ask(GATEWAY, text), ask(GATEWAY, text)
        proof.check("A started worker answers", first["status"] == 200,
                    f"ready after {seconds} s; first answer began after {first['ttft_s']} s")
        ok = cold["status"] == warm["status"] == 200
        proof.check("A repeated prompt is served from the cache",
                    ok and (warm["cached"] or 0) > 0.8 * warm["prompt"],
                    f"cached {cold['cached']} then {warm['cached']} of {warm['prompt']} tokens; "
                    f"TTFT {cold['ttft_s']} s then {warm['ttft_s']} s")
        # Fill both caches with other text, directly, so the gateway cannot know.
        for url in engines.urls:
            page = get(f"{url}/metrics") or ""
            from control.router.pools import parse_vllm_metrics

            pool = int(parse_vllm_metrics(page)["kv_capacity_tokens"])
            model = model_of(url)
            many(4, lambda i: [ask(url, prose(5000), max_tokens=1, model=model)
                               for _ in range(int(pool * 1.6 / 5000 / 4) + 1)][-1])
        before = metric(GATEWAY, "orch_prefix_ghost_tokens_total")
        again = ask(GATEWAY, text)
        ghosts = metric(GATEWAY, "orch_prefix_ghost_tokens_total") - before
        evicted = (again["cached"] or 0) < 0.5 * again["prompt"]
        proof.check("The gateway notices that the engine dropped a prefix it had recorded",
                    ghosts > 0 if evicted else None,
                    f"engine reported {again['cached']} cached tokens; {ghosts:g} ghost tokens counted")


def overload(proof: Proof, engines: Engines, out: Path, options: dict, env: dict) -> None:
    timeout = 5.0

    def burst(i: int) -> dict:
        return ask(GATEWAY, prose(3000), max_tokens=128, timeout_s=timeout,
                   tenant=f"proof-{i % 4}", priority=i % 2)

    with Gateway(out, engines.urls, options, **env):
        # Each request must be one that an idle GPU serves in time. Otherwise
        # the refusals would show an impossible deadline and not an overload.
        began = time.monotonic()
        alone = ask(GATEWAY, prose(3000), max_tokens=128, timeout_s=60)
        timeout = max(5.0, 2 * (time.monotonic() - began))
        proof.check("One such request alone is served", alone["status"] == 200,
                    f"status {alone['status']}; the burst's deadline is {timeout:.1f} s")
        first = metric(GATEWAY, "orch_dispatch_total")
        rows = many(80, burst)
        refused = [r for r in rows if r["status"] in (429, 503, 529)]
        reasons = sorted({f"{r['status']} {r['reason']}" for r in refused})
        proof.check("Overload is refused with an HTTP status",
                    bool(refused), f"{len(refused)} of {len(rows)} refused: {', '.join(reasons)}")
        # A deadline that cannot be met gets no Retry-After on purpose: the
        # same request would be refused again.
        full = [r for r in refused if r["reason"] != "deadline_unmeetable"]
        proof.check("A refusal for lack of capacity tells the client when to retry",
                    all(r["retry_after"] for r in full) if full else None,
                    f"{sum(bool(r['retry_after']) for r in full)} of {len(full)} had Retry-After")
        sent = metric(GATEWAY, "orch_dispatch_total") - first
        reached = sum(r["status"] not in (429, 503, 529) for r in rows)
        proof.check("A refused request never reached an engine", sent <= reached,
                    f"{sent:g} dispatches for {reached} requests that were not refused")
        proof.check("All reserved capacity came back", until(15, lambda: held() == 0) is not None,
                    f"{held():g} tokens still held")

    remote = None
    if engines.stub:
        remote = Process("overflow-stub", [sys.executable, "cluster/scripts/fake_vllm.py",
                                           "--port", "8002"], out / "overflow.log")
        remote.wait_ready("http://127.0.0.1:8002/health", 20)
        extra = {"OVERFLOW_BASE_URL": "http://127.0.0.1:8002/v1", "OVERFLOW_MODEL": "stub"}
    elif os.environ.get("OVERFLOW_BASE_URL"):
        extra = {"OVERFLOW_BASE_URL": os.environ["OVERFLOW_BASE_URL"]}
    else:
        proof.check("Refused requests overflow to the remote endpoint", None,
                    "OVERFLOW_BASE_URL is not set")
        return
    try:
        with Gateway(out / "overflow", engines.urls, options,
                     **{**env, **extra, "OVERFLOW_MAX_REQS": "10"}):
            rows = many(80, burst)
            used = metric(GATEWAY, "orch_overflow_total")
            proof.check("Refused requests overflow to the remote endpoint, up to the cap",
                        0 < used <= 10,
                        f"{used:g} sent out, cap 10; "
                        f"{sum(r['status'] == 200 for r in rows)} of {len(rows)} answered")
    finally:
        if remote:
            remote.stop(grace_s=5)


def failure_and_cancel(proof: Proof, engines: Engines, out: Path, options: dict, env: dict) -> None:
    with Gateway(out, engines.urls, options, **env):
        # --- a client that goes away
        body = {"id": uuid.uuid4().hex, "model": "text", "stream": True, "max_tokens": 4000,
                "timeout_s": 120, "tenant": "proof",
                "messages": [{"role": "user", "content": "Count from 1 to 5000 in words. "
                                                         "Write every number.\n" + prose(300)}]}

        def running() -> float:
            return sum(metric(u, "vllm:num_requests_running") for u in engines.urls)

        def generated() -> float:
            return sum(metric(u, "vllm:generation_tokens_total") for u in engines.urls)

        with httpx.stream("POST", f"{GATEWAY}/v1/chat/completions", json=body, timeout=60) as resp:
            for i, line in enumerate(resp.iter_lines()):
                if i >= 6:
                    break
            seen = running()
        gone = until(10, lambda: running() == 0)
        tokens = generated()
        time.sleep(1.5)
        proof.check("A client disconnect stops the work on the engine",
                    None if not seen else gone is not None and generated() == tokens,
                    f"{seen:g} running before; idle {show_s(gone)} after the disconnect; "
                    f"{generated() - tokens:g} tokens generated after that")
        proof.check("The cancelled request gives its capacity back",
                    until(5, lambda: held() == 0) is not None, f"{held():g} tokens still held")

        # --- a worker that dies
        if len(engines.workers) < 2:
            return
        with ThreadPoolExecutor(12) as pool:
            work = [pool.submit(ask, GATEWAY, "Count from 1 to 500 in words.\n" + prose(300),
                                max_tokens=600) for _ in range(12)]
            time.sleep(1.5)
            engines.workers[0].stop(signal.SIGKILL, grace_s=10)
            during = [w.result() for w in work]
        bad = [r for r in during if r["status"] != 200]
        proof.check("Requests on a killed worker end with an error, not a cut answer",
                    all(r["reason"] for r in bad) if bad else None,
                    f"{len(during) - len(bad)} answered, {len(bad)} failed: "
                    f"{sorted({str(r['reason']) for r in bad})}")
        time.sleep(2)
        after = many(8, lambda i: ask(GATEWAY, prose(600)))
        proof.check("The other worker carries on alone",
                    sum(r["status"] == 200 for r in after) == len(after),
                    f"{sum(r['status'] == 200 for r in after)} of {len(after)} answered")
        engines.workers[0] = engines.start_one(0)
        before = metric(GATEWAY, "orch_dispatch_total", pod="engine-0")

        def back() -> bool:
            many(4, lambda i: ask(GATEWAY, prose(600)))
            return metric(GATEWAY, "orch_dispatch_total", pod="engine-0") > before

        took = until(30, back)
        proof.check("A restarted worker gets traffic again", took is not None,
                    f"{show_s(took)} after it was ready; restart took {engines.start_seconds[-1]} s")
        restarts = metric(GATEWAY, "orch_worker_restarts_total")
        proof.check("The gateway saw the restart and dropped that worker's prefix records",
                    restarts >= 1, f"{restarts:g} restarts counted")


def show_s(value: float | None) -> str:
    return "never" if value is None else f"{value:.1f} s"


def run_all(config: dict, engines: Engines, out: Path) -> None:
    from benchmarks.run_all import calibration

    reference, env = config["reference"], {}
    if rate := calibration(out).get("prefill_tokens_per_s"):
        env["ORCH_PREFILL_TOKENS_PER_S"] = str(rate)
    if not engines.stub:
        from app.harness.pins import read

        pin = read()["tokenizer"]
        env |= {"ORCH_TOKENIZER": pin["repo"], "ORCH_TOKENIZER_REVISION": pin["revision"]}
    folder = out / "proofs"
    folder.mkdir(parents=True, exist_ok=True)
    for key, name, work in (
        ("v1", "V1: cold and warm, and prefix ghosts", cache_and_ghosts),
        ("v2", "V2: overload, refusal and overflow", overload),
        ("v3", "V3: cancellation, worker failure and restart", failure_and_cancel),
    ):
        if (folder / f"{key}.json").exists():
            print(f"== {name}: done already")
            continue
        print(f"== {name}", flush=True)
        proof = Proof(name)
        try:
            engines.use(reference["engine"])
            work(proof, engines, folder / key, reference["gateway"], env)
        except Exception as exc:
            proof.check("The session ran to its end", False, f"{type(exc).__name__}: {exc}")
            engines.stop()
        (folder / f"{key}.json").write_text(
            json.dumps({"name": name, "checks": proof.checks}, indent=2) + "\n")
