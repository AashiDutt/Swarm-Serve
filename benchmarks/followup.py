"""The three experiments of session A that are not a run of the task list.

    python -m benchmarks.followup --output results/followup          # GPU, about 40 min
    python -m benchmarks.followup --stub --output /tmp/followup      # laptop

A3  Long new prompts beside live answers. Then load in steps, and back.
A5  Which request starts first. Then the first answers after ten restarts.
A7  A worker dies and returns, with and without the slow start.

Each part writes its own file, and a part that has one is not done again.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import signal
import statistics
import time
from functools import partial
from pathlib import Path

import httpx

from benchmarks.load import Users, send, summary, turn
from benchmarks.proofs import COUNT_TASK, ask, calibrated, metric, model_of, prose
from benchmarks.smoke import OPTIONS, prepare
from benchmarks.stack import GATEWAY, Engines, Gateway, Scraper, get, series

TARGET_S = 1.793
FULL = {"profile": "normal", "workers": 2, "prefix_caching": True}
#: The pool of the 15 runs.
SMALL = {"profile": "constrained", "workers": 2, "prefix_caching": True}
LONG_BESIDE = (0, 1, 2, 4, 8)
STEPS = (8, 16, 32, 64, 96, 128, 160)


def show(value: object, digits: int = 3) -> str:
    return "n/a" if value is None else f"{value:.{digits}f}" if isinstance(value, float) else str(value)


class Watch:
    """The engine and gateway numbers of one step, read every second."""

    def __init__(self, engines: Engines) -> None:
        self.urls, self.kv, self.waiting, self.running, self.queue = engines.urls, [], [], [], []

    def _count(self) -> dict[str, float]:
        page = get(f"{GATEWAY}/metrics")
        out = {"preemptions": sum(metric(u, "vllm:num_preemptions_total") for u in self.urls)}
        for reason in ("seat", "ramp", "kv", "prefill", "behind"):
            out[f"wait_{reason}"] = series(page, "orch_gateway_queue_wait_reason_seconds_total", reason=reason) or 0.0
        return out

    async def during(self, seconds: float) -> dict:
        first = await asyncio.to_thread(self._count)
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            pages = [await asyncio.to_thread(get, f"{u}/metrics") for u in self.urls]
            gateway = await asyncio.to_thread(get, f"{GATEWAY}/metrics")
            self.kv.append(max(series(p, "vllm:kv_cache_usage_perc") or 0.0 for p in pages))
            self.waiting.append(sum(series(p, "vllm:num_requests_waiting") or 0.0 for p in pages))
            self.running.append(sum(series(p, "vllm:num_requests_running") or 0.0 for p in pages))
            self.queue.append(series(gateway, "orch_gateway_queue_depth") or 0.0)
            await asyncio.sleep(min(1.0, seconds / 8))
        last = await asyncio.to_thread(self._count)
        return {"kv_max": max(self.kv), "engine_waiting_max": max(self.waiting),
                "running_max": max(self.running), "gateway_queue_max": max(self.queue),
                **{k: round(last[k] - first[k], 3) for k in first}}


# --- A3


async def long_beside(engines: Engines, seconds: float) -> list[dict]:
    out = []
    async with Users(GATEWAY) as users:
        users.add(8, "short", "live")
        await asyncio.sleep(seconds / 5)
        for count in LONG_BESIDE:
            users.add(count, "long", "long")
            await asyncio.sleep(min(3.0, seconds / 5))      # the first long prompts have started
            began = users.now
            seen = await Watch(engines).during(seconds)
            ended = users.now
            if count:
                await users.leave("long")
            await users.settle(ended)
            rows = [r for r in users.rows if began <= r["at"] < ended]
            live = summary([r for r in rows if r["tenant"] == "live"])
            out.append({"long_users": count, **live, **seen,
                        "long": summary([r for r in rows if r["tenant"] == "long"])})
            print(f"   {count} long users: live gap p99 {show(live['gap_p99_s'])} s, "
                  f"TTFT p95 {show(live['ttft_p95_s'])} s", flush=True)
    return out


async def steps(engines: Engines, seconds: float) -> list[dict]:
    out = []
    async with Users(GATEWAY) as users:
        for total in (*STEPS, STEPS[0]):
            # One long prompt in eight, and one background user in eight.
            for kind, tenant, share in (("step", "live", .75), ("long", "long", .125), ("step", "batch-1", .125)):
                users.add(max(1, int(total * share)), kind, tenant)
            await asyncio.sleep(seconds / 5)
            began = users.now
            seen = await Watch(engines).during(seconds)
            ended = users.now
            await users.leave("live", "long", "batch-1")
            rows = [r for r in users.rows if began <= r["at"] < ended]
            live = summary([r for r in rows if r["tenant"] == "live"])
            every = summary(rows)
            out.append({"users": total, **live, **seen, "all_reasons": every["reasons"],
                        "served_per_s": every["served"] / seconds,
                        "output_tokens_per_s": every["output_tokens"] / seconds})
            print(f"   {total} users: live TTFT p95 {show(live['ttft_p95_s'])} s, KV {seen['kv_max']:.2f}, "
                  f"{every['refused']} refused, {every['errors']} errors", flush=True)
    return out


LIMITS = {
    "live TTFT p95 over the target": lambda r: (r["ttft_p95_s"] or 0) > TARGET_S,
    "KV pool over 90%": lambda r: r["kv_max"] > 0.9,
    "vLLM preempts": lambda r: r["preemptions"] > 0,
    "requests wait for a seat": lambda r: r["wait_seat"] > 1,
    "requests wait for KV": lambda r: r["wait_kv"] > 1,
    "requests wait for the prefill budget": lambda r: r["wait_prefill"] > 1,
    "live requests are refused": lambda r: r["refused"] > 0,
    "live requests fail": lambda r: r["errors"] > 0,
}


def a3(engines: Engines, out: Path, env: dict, stub: bool) -> dict:
    engines.use(FULL)
    with Gateway(out, engines.urls, OPTIONS, **env), Scraper(out, engines.urls, 2.0):
        beside = asyncio.run(long_beside(engines, 3 if stub else 30))
        time.sleep(1 if stub else 5)
        climb = asyncio.run(steps(engines, 3 if stub else 40))
    first = {name: next((r["users"] for r in climb[:-1] if test(r)), None) for name, test in LIMITS.items()}
    return {"long_beside": beside, "steps": climb, "first_at_users": first}


# --- A5


async def order(cases: int) -> list[dict]:
    """One seat, and it is busy. Two requests wait. Which one starts first?"""
    pairs = {
        "long prompt first, then a short agent step with less time":
            (("long", "live", 60.0), ("short", "live", 25.0)),
        "the same time limit: the older one": (("step", "live", 60.0), ("step", "live", 60.0)),
        "background first, then live": (("step", "batch-1", 60.0), ("step", "live", 60.0)),
    }
    out = []
    async with httpx.AsyncClient(timeout=120) as client:
        for name, (one, two) in pairs.items():
            won, refused = [], []
            for _ in range(cases):
                zero = time.monotonic()
                busy = asyncio.create_task(send(client, GATEWAY, {
                    **turn("short", tenant="live", timeout_s=90, max_tokens=250),
                    "messages": [{"role": "user", "content": COUNT_TASK}]}, "busy", "busy", zero))
                await asyncio.sleep(0.5)
                tasks = []
                for kind, tenant, limit in (one, two):
                    tasks.append(asyncio.create_task(send(
                        client, GATEWAY, turn(kind, tenant=tenant, timeout_s=limit, max_tokens=32),
                        "a", kind, zero)))
                    await asyncio.sleep(0.2)
                rows = await asyncio.gather(*tasks)
                await busy
                began = [r["at"] + r["ttft_s"] if r["ttft_s"] is not None else None for r in rows]
                won.append(None if None in began else 1 if began[0] < began[1] else 2)
                refused += [r["reason"] for r in rows if r["reason"]]
            out.append({"case": name, "started_first": won, "refused": refused})
            print(f"   {name}: started first {won}{f', refused {refused}' if refused else ''}", flush=True)
    return out


def restarts(engines: Engines, count: int) -> dict:
    """Straight to the engine: the first answers of a new process."""
    rows = []
    url = engines.urls[0]
    for i in range(count):
        engines.workers[0].stop()
        if not engines.stub:
            time.sleep(3)
        engines.workers[0] = engines.start_one(0)
        model = model_of(url)
        text = prose(2000)
        ttft = [ask(url, prose(2000), max_tokens=4, model=model)["ttft_s"] for _ in range(5)]
        again = [ask(url, text, max_tokens=4, model=model) for _ in range(2)][-1]
        rows.append({"start_s": engines.start_seconds[-1], "ttft_s": ttft,
                     "same_prompt_again_s": again["ttft_s"], "cached": again["cached"]})
        print(f"   restart {i + 1}: ready after {rows[-1]['start_s']} s, TTFT "
              f"{', '.join(show(t) for t in ttft)} s", flush=True)

    def middle(values: list) -> float | None:
        values = [v for v in values if v is not None]
        return statistics.median(values) if values else None

    return {"restarts": rows, "median_ttft_s": [middle([r["ttft_s"][k] for r in rows]) for k in range(5)],
            "median_same_prompt_again_s": middle([r["same_prompt_again_s"] for r in rows])}


def a5(engines: Engines, out: Path, env: dict, stub: bool, warm_up: bool = True) -> dict:
    engines.use(SMALL)
    # No latency target: the live requests wait here on purpose. After 30 of
    # them the gateway would refuse the background request, and not queue it.
    env = {**env, "ORCH_TTFT_TARGET_S": "0"}
    result: dict = {"order": {}}
    for discipline in ("priority", "fifo"):
        print(f"   queue: {discipline}")
        with Gateway(out / discipline, engines.urls[:1], OPTIONS | {"queue": discipline},
                     **{**env, "ORCH_SEATS": "1"}):
            result["order"][discipline] = asyncio.run(order(1 if stub else 5))
    if warm_up:
        result["warm_up"] = restarts(engines, 2 if stub else 10)
    return result


# --- A7


#: `at_the_kill`: on their way when the worker died, so half of them are lost.
WINDOWS = ("before", "at_the_kill", "down", "after")


async def lose_a_worker(engines: Engines, before_s: float, after_s: float, users_n: int) -> dict:
    async with Users(GATEWAY) as users:
        users.add(users_n, "step", "live")
        await asyncio.sleep(before_s / 3)
        began = users.now
        await asyncio.sleep(before_s)
        killed = users.now
        await asyncio.to_thread(engines.workers[0].stop, signal.SIGKILL, 10)
        await asyncio.sleep(1 if engines.stub else 3)
        engines.workers[0] = await asyncio.to_thread(engines.start_one, 0)
        ready, seats = users.now, []
        while users.now < ready + after_s:
            page = await asyncio.to_thread(get, f"{GATEWAY}/metrics")
            seats.append([round(users.now - ready, 1), series(page, "orch_gateway_queue_seats", pod="engine-0"),
                          series(page, "orch_gateway_queue_seats_held", pod="engine-0")])
            await asyncio.sleep(1)
        end = users.now
        await users.leave("live")
        rows = users.rows
    def window(row: dict) -> str | None:
        if not began <= row["at"] < end:
            return None
        if row["at"] < killed:
            return "before" if row["at"] + row["total_s"] < killed else "at_the_kill"
        return "down" if row["at"] < ready else "after"

    return {"seats": seats, "restart_s": engines.start_seconds[-1],
            **{name: summary([r for r in rows if window(r) == name]) for name in WINDOWS}}


def a7(engines: Engines, out: Path, env: dict, stub: bool) -> dict:
    rows = []
    # on, off, off, on: a slow drift then favours neither.
    for i, switch in enumerate(("on", "off") if stub else ("on", "off", "off", "on")):
        engines.use(SMALL)
        where = out / f"{i + 1}-slow-start-{switch}"
        with Gateway(where, engines.urls, OPTIONS, **{**env, "ORCH_SLOW_START": switch}), \
                Scraper(where, engines.urls, 1.0):
            row = asyncio.run(lose_a_worker(engines, *((3, 8, 24) if stub else (20, 60, 40))))
            restarts_seen = metric(GATEWAY, "orch_worker_restarts_total")
        rows.append({"slow_start": switch, "restarts_seen": restarts_seen, **row})
        print(f"   slow start {switch}: after the return, TTFT p95 {show(row['after']['ttft_p95_s'])} s, "
              f"p99 {show(row['after']['ttft_p99_s'])} s, {row['after']['errors']} errors", flush=True)
    return {"runs": rows}


# --- the report


def table(head: list[str], rows: list[list[object]]) -> list[str]:
    return ["| " + " | ".join(head) + " |", "|" + "---|" * len(head),
            *("| " + " | ".join(show(c) for c in r) + " |" for r in rows), ""]


def words(reasons: dict[str, int]) -> str:
    return ", ".join(f"{n}x {k}" for k, n in reasons.items()) or "none"


def report(out: Path, stub: bool) -> None:
    text = ["# Follow-up experiments", ""]
    if stub:
        text += ["> **REHEARSAL ON STUB ENGINES. These numbers say nothing about any model or GPU.**", ""]
    read = {k: json.loads((out / f"{k}.json").read_text()) for k in ("a3", "a5", "a7") if (out / f"{k}.json").exists()}
    if r := read.get("a3"):
        text += ["## A3. Long prompts beside live answers", "", "Eight live users, and users that send "
                 "new prompts of about 6,000 tokens without a pause. A gap is the time between two pieces "
                 "of a live answer.", ""]
        text += table(["Long users", "Gap p50 s", "Gap p99 s", "Longest gap s", "Live TTFT p95 s", "Highest KV use"],
                      [[x["long_users"], x["gap_p50_s"], x["gap_p99_s"], x["gap_max_s"], x["ttft_p95_s"], x["kv_max"]]
                       for x in r["long_beside"]])
        text += ["## A3. Load in steps", "", "The last row is the first load again. It shows the recovery.", ""]
        text += table(["Users", "Live TTFT p50 s", "p95 s", "Gap p99 s", "Served/s", "Output tokens/s", "KV",
                       "Running", "Waiting in vLLM", "In our queue", "Preemptions", "Not served"],
                      [[x["users"], x["ttft_p50_s"], x["ttft_p95_s"], x["gap_p99_s"], x["served_per_s"],
                        x["output_tokens_per_s"], x["kv_max"], x["running_max"], x["engine_waiting_max"],
                        x["gateway_queue_max"], x["preemptions"], words(x["all_reasons"])] for x in r["steps"]])
        text += table(["What happens", "First at this number of users"],
                      [[k, v if v is not None else "never"] for k, v in r["first_at_users"].items()])
    if r := read.get("a5"):
        text += ["## A5. Which request starts first", "", "One seat, and it is busy. The number says which "
                 "request got its first token first: 1 is the one that came first.", ""]
        text += table(["Case", "Priority queue", "First come, first served"],
                      [[a["case"], str(a["started_first"]), str(b["started_first"])]
                       for a, b in zip(r["order"]["priority"], r["order"]["fifo"])])
        if not (w := r.get("warm_up")):
            w = {"restarts": [], "median_ttft_s": [None] * 5, "median_same_prompt_again_s": None}
        text += ["## A5. After a restart", "", f"Medians of {len(w['restarts'])} restarts. Each request has "
                 "a new prompt of 2,000 words, except the last column.", ""]
        text += table(["Request 1 s", "2 s", "3 s", "4 s", "5 s", "The same prompt again s"],
                      [[*w["median_ttft_s"], w["median_same_prompt_again_s"]]])
    if r := read.get("a7"):
        text += ["## A7. A worker returns", "", "The time after the worker is ready again.", ""]
        text += table(["Slow start", "Window", "TTFT p50 s", "p95 s", "p99 s", "Served", "Refused", "Errors", "Why"],
                      [[x["slow_start"], w, *(x[w][k] for k in ("ttft_p50_s", "ttft_p95_s", "ttft_p99_s",
                                                              "served", "refused", "errors")), words(x[w]["reasons"])]
                       for x in r["runs"] for w in WINDOWS])
    (out / "followup.md").write_text("\n".join(text))


def main() -> int:
    parts: dict = {"a3": a3, "a5": a5, "a7": a7}
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", default="results/followup")
    parser.add_argument("--stub", action="store_true")
    parser.add_argument("--only", choices=tuple(parts), nargs="*")
    parser.add_argument("--no-restarts", action="store_true", help="a5: the queue order alone")
    args = parser.parse_args()
    if args.no_restarts:
        parts["a5"] = partial(a5, warm_up=False)
    out, env = prepare(args.output, args.stub, ("normal", "constrained"))
    env |= {"ORCH_TTFT_TARGET_S": str(TARGET_S), **calibrated(args.stub)}
    engines, failed = Engines(out / "logs", stub=args.stub), 0
    try:
        for name, work in parts.items():
            file = out / f"{name}.json"
            if args.only and name not in args.only or file.exists():
                continue
            print(f"== {name}", flush=True)
            try:
                result = work(engines, out / name, env, args.stub)
                file.write_text(json.dumps({"stub": args.stub, **result}, indent=2) + "\n")
            except Exception as exc:       # the other parts must still run
                failed += 1
                print(f"   FAILED: {type(exc).__name__}: {exc}", flush=True)
                engines.stop()
            report(out, args.stub)
    finally:
        engines.stop()
    print(f"== report {out / 'followup.md'}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
