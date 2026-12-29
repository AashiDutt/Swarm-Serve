"""A stub that speaks enough vLLM to exercise the whole stack on a laptop.

The gate before any GPU is a full dry run: every request must pass guard,
admit, place and queue, stream a first token, and be judged, with no card in
the machine. That needs something at the other end that behaves like vLLM in
the three ways the control plane depends on:

* `/v1/chat/completions` with `stream: true`, emitting content deltas one at
  a time, so OUR time to first token is a real measurement.
* `/metrics` in Prometheus text format, carrying the exact series
  `control.router.pools.parse_vllm_metrics` reads, including the
  `cache_config_info` line the KV pool size is taken from.
* Back pressure: a bounded number of concurrent generations, so that a
  queue forms and `num_requests_waiting` rises, which is the whole point.

* **Memory**: a prefix cache of 16-token blocks, a KV pool that really fills,
  a waiting set when it is full, and preemption with recompute when running
  requests outgrow it.
* **Disconnects**: a closed client stops the generation and frees its memory.

With `--oracle P` it also plays a coding agent: it calls the tools and, for a
share P of the bug tasks, writes the known fix. The share is a dial for
testing the scoring. It says nothing about any model.

It is NOT a model. It returns a fixed patch, slowly. Nothing measured
through it says anything about answer quality, and the only latency numbers
it produces are the ones the stub was told to produce.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import select
import socket
import sys
import threading
import time
from collections import OrderedDict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

BLOCK = 16

PATCH = """diff --git a/tabby/table.py b/tabby/table.py
--- a/tabby/table.py
+++ b/tabby/table.py
@@ -10,7 +10,7 @@
-    return rows[start:end - 1]
+    return rows[start:end]
"""


class Gone(Exception):
    """The client closed the connection."""


class Engine:
    """Seats, a KV pool, a prefix cache and counters shaped like vLLM's."""

    def __init__(
        self,
        *,
        seats: int,
        kv_pool_tokens: int,
        prefill_s: float,
        inter_token_s: float,
        prefix_caching: bool = True,
        oracle: float | None = None,
    ) -> None:
        self.seats = seats
        self.kv_pool_tokens = kv_pool_tokens
        self.prefill_s = prefill_s
        self.inter_token_s = inter_token_s
        self.prefix_caching = prefix_caching
        self.oracle = Oracle(oracle) if oracle is not None else None
        self.started_at = time.time()
        self._cv = threading.Condition()
        #: Prefill is one shared resource, so it is done one prompt at a time.
        self.compute = threading.Lock()
        self.running = 0
        self.waiting = 0
        self.kv_used = 0
        self.preemptions = 0
        self.aborted = 0
        self.generation_tokens = 0
        self.prompt_tokens = 0
        self.ttft: list[float] = []
        self.itl_sum = 0.0
        self.itl_count = 0
        self.queue_sum = 0.0
        self.prefill_sum = 0.0
        self.prefix_queries = 0
        self.prefix_hits = 0
        self._blocks: OrderedDict[str, None] = OrderedDict()

    def enter(self, tokens: int, gone) -> None:
        began = time.monotonic()
        with self._cv:
            self.waiting += 1
            try:
                while not (
                    self.running < self.seats
                    and (self.kv_used + tokens <= self.kv_pool_tokens or not self.running)
                ):
                    self._cv.wait(0.05)
                    if gone():
                        self.aborted += 1
                        raise Gone
            finally:
                self.waiting -= 1
            self.running += 1
            self.kv_used += tokens
            self.queue_sum += time.monotonic() - began

    def leave(self, tokens: int) -> None:
        with self._cv:
            self.running -= 1
            self.kv_used -= tokens
            self._cv.notify_all()

    def grow(self) -> bool:
        """One more output token. False: the pool is full, so this request is
        preempted and must compute its prompt again."""
        with self._cv:
            self.generation_tokens += 1
            if self.kv_used + 1 > self.kv_pool_tokens and self.running > 1:
                self.preemptions += 1
                return False
            self.kv_used += 1
            return True

    def cached(self, text: str) -> int:
        """Leading prompt tokens already in the cache; then cache the rest."""
        chars = BLOCK * 4
        digest, keys = b"", []
        for i in range(0, len(text) - chars + 1, chars):
            digest = hashlib.sha256(digest + text[i:i + chars].encode()).digest()
            keys.append(digest.hex())
        with self._cv:
            self.prefix_queries += len(keys) * BLOCK
            if not self.prefix_caching:
                return 0
            n = 0
            while n < len(keys) and keys[n] in self._blocks:
                n += 1
            self.prefix_hits += n * BLOCK
            for key in keys:
                self._blocks[key] = None
                self._blocks.move_to_end(key)
            while len(self._blocks) * BLOCK > self.kv_pool_tokens:
                self._blocks.popitem(last=False)
            return n * BLOCK

    def observe(self, ttft_s: float, itl_s: float, n: int, prompt: int) -> None:
        with self._cv:
            self.ttft.append(ttft_s)
            self.prefill_sum += ttft_s
            self.prompt_tokens += prompt
            self.itl_sum += itl_s * max(0, n - 1)
            self.itl_count += max(0, n - 1)

    def metrics(self, model: str) -> str:
        with self._cv:
            label = f'{{model_name="{model}"}}'
            n = len(self.ttft)
            values = [
                ("num_requests_running", self.running),
                ("num_requests_waiting", self.waiting),
                ("kv_cache_usage_perc", round(self.kv_used / max(1, self.kv_pool_tokens), 6)),
                ("num_preemptions_total", self.preemptions),
                ("prefix_cache_queries_total", self.prefix_queries),
                ("prefix_cache_hits_total", self.prefix_hits),
                ("prompt_tokens_total", self.prompt_tokens),
                ("generation_tokens_total", self.generation_tokens),
                ("time_to_first_token_seconds_sum", sum(self.ttft)),
                ("time_to_first_token_seconds_count", n),
                ("inter_token_latency_seconds_sum", self.itl_sum),
                ("inter_token_latency_seconds_count", self.itl_count),
                ("request_queue_time_seconds_sum", self.queue_sum),
                ("request_queue_time_seconds_count", n),
                ("request_prefill_time_seconds_sum", self.prefill_sum),
                ("request_prefill_time_seconds_count", n),
                ("request_decode_time_seconds_sum", self.itl_sum),
                ("request_decode_time_seconds_count", n),
            ]
            lines = [f"vllm:{name}{label} {value}" for name, value in values]
            for bound in (0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, "+Inf"):
                k = n if bound == "+Inf" else sum(t <= bound for t in self.ttft)
                lines.append(
                    f'vllm:time_to_first_token_seconds_bucket{{model_name="{model}",le="{bound}"}} {k}'
                )
            lines += [
                f"process_start_time_seconds {self.started_at}",
                # The pool size. pools.parse_vllm_metrics reads it from here,
                # because max_model_len is the longest ONE sequence may be and
                # says nothing about how many tokens the pool holds.
                "vllm:cache_config_info{"
                f'num_gpu_blocks="{max(1, self.kv_pool_tokens // BLOCK)}",block_size="{BLOCK}"'
                "} 1",
            ]
        return "\n".join(lines) + "\n"


class Oracle:
    """Plays an agent on this project's own tasks, with a known success rate."""

    def __init__(self, rate: float) -> None:
        sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
        from app.tasks.dataset import load_tasks
        from app.tasks.larger import load_larger

        self.rate = rate
        # Tasks with parts first: their text holds the text of each part.
        self.tasks = sorted([*load_larger(), *load_tasks()], key=lambda t: -len(t.parts))

    def turn(self, messages: list[dict]) -> tuple[str, dict] | None:
        opening = str(messages[1].get("content", "")) if len(messages) > 1 else ""
        task = next((t for t in self.tasks if t.prompt in opening), None)
        if task is None:
            return None
        step = sum(m.get("role") == "assistant" for m in messages)
        parts = task.parts or (task,)
        if "Call `plan` once" in str(messages[0].get("content", "")):
            return "plan", {"parts": [
                {"goal": p.title, "files": list(p.files),
                 "after": [i for i, q in enumerate(parts, 1) if q.id in p.after]} for p in parts]}
        if "Your part is ONLY this" in opening:
            goal = opening.rsplit("Your part is ONLY this: ", 1)[1]
            task = next((p for p in parts if goal.startswith(p.title)), task)
        elif task.parts:
            wins = [p for p in parts if random.Random(p.id).random() < self.rate]
            plan = [("read_file", {"path": f}) for f in task.files]
            plan += [("replace", {"path": b.file, "old": b.new, "new": b.old})
                     for p in wins for b in p.breaks]
            plan += [("run_tests", {}), ("finish", {"answer": "done"})]
            return plan[min(step, len(plan) - 1)]
        lucky = random.Random(task.id).random() < self.rate
        plan: list[tuple[str, dict]] = [("read_file", {"path": f}) for f in task.files[:2]]
        if task.family == "repo_qa":
            answer = task.answer if lucky else "unknown"
            if isinstance(answer, list):
                # An empty item is a legal answer that a comma list cannot carry.
                answer = ", ".join(map(str, answer))
            plan.append(("finish", {"answer": str(answer)}))
        elif task.breaks and lucky:
            plan += [("replace", {"path": b.file, "old": b.new, "new": b.old}) for b in task.breaks]
        else:
            path = task.files[0]
            first = (task.repo_path / path).read_text().splitlines()[0]
            plan.append(("replace", {"path": path, "old": first, "new": first + " "}))
        plan += [("run_tests", {}), ("finish", {"answer": "done"})]
        return plan[min(step, len(plan) - 1)]


class Handler(BaseHTTPRequestHandler):
    engine: Engine
    model: str

    def log_message(self, fmt: str, *args: object) -> None:
        return

    def do_GET(self) -> None:
        path = self.path.split("?", 1)[0]
        if path not in ("/metrics", "/health"):
            self.send_error(404)
            return
        body = b"" if path == "/health" else self.engine.metrics(self.model).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/plain; version=0.0.4")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self) -> None:
        if self.path.split("?", 1)[0] != "/v1/chat/completions":
            self.send_error(404)
            return
        n = int(self.headers.get("Content-Length", "0"))
        payload = json.loads(self.rfile.read(n) or b"{}")
        messages = payload.get("messages") or []
        max_tokens = max(1, int(payload.get("max_tokens") or 16))
        text = json.dumps(payload.get("tools") or []) + "".join(
            json.dumps(m, default=str) for m in messages
        )
        prompt_tokens = max(1, len(text) // 4)
        engine = self.engine
        action = engine.oracle.turn(messages) if engine.oracle and payload.get("tools") else None
        try:
            engine.enter(prompt_tokens, self._gone)
        except Gone:
            return
        held = prompt_tokens
        began = time.monotonic()
        try:
            cached = engine.cached(text)
            self._compute(prompt_tokens - cached)
            ttft = time.monotonic() - began
            deltas = self._deltas(action, max_tokens, "Count from 1" in text)
            stream = bool(payload.get("stream"))
            if stream:
                self._open()
            for i, delta in enumerate(deltas):
                if i:
                    time.sleep(engine.inter_token_s)
                if self._gone():
                    engine.aborted += 1
                    return
                if engine.grow():
                    held += 1
                else:
                    self._compute(prompt_tokens)      # preempted: recompute
                if stream:
                    self._event({"index": 0, "delta": delta})
            usage = {
                "prompt_tokens": prompt_tokens, "completion_tokens": len(deltas),
                "total_tokens": prompt_tokens + len(deltas),
                "prompt_tokens_details": {"cached_tokens": cached},
            }
            finish = "tool_calls" if action else "stop"
            engine.observe(ttft, engine.inter_token_s, len(deltas), prompt_tokens)
            if stream:
                self._event({"index": 0, "delta": {}, "finish_reason": finish})
                self._raw("data: " + json.dumps({
                    "id": "stub", "object": "chat.completion.chunk", "model": self.model,
                    "choices": [], "usage": usage}) + "\n\n")
                self._raw("data: [DONE]\n\n")
            else:
                content = "".join(d.get("content") or "" for d in deltas)
                self._whole(content, usage, finish)
        finally:
            engine.leave(held)

    # -------------------------------------------------------------- replies

    def _compute(self, tokens: int) -> None:
        with self.engine.compute:
            time.sleep(self.engine.prefill_s * max(1, tokens) / 1000.0)

    def _gone(self) -> bool:
        try:
            ready, _, _ = select.select([self.connection], [], [], 0)
            return bool(ready) and self.connection.recv(1, socket.MSG_PEEK) == b""
        except OSError:
            return True

    def _deltas(self, action: tuple[str, dict] | None, max_tokens: int, long: bool = False) -> list[dict]:
        """One item per output token, near enough."""
        if action is None:
            text = PATCH if max_tokens > 8 else "ok"
            if long:                       # asked to count: use the whole allowance
                text = "one two three four five " * max_tokens
            pieces = [text[i:i + 24] for i in range(0, len(text), 24)][:max_tokens]
            return [{"content": p} for p in pieces]
        name, arguments = action
        raw = json.dumps(arguments)
        head = {"index": 0, "id": f"call_{time.monotonic_ns()}", "type": "function",
                "function": {"name": name, "arguments": ""}}
        return [{"tool_calls": [head]}] + [
            {"tool_calls": [{"index": 0, "function": {"arguments": raw[i:i + 4]}}]}
            for i in range(0, len(raw), 4)
        ]

    def _open(self) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.end_headers()

    def _whole(self, text: str, usage: dict, finish: str) -> None:
        body = json.dumps(
            {
                "id": "stub", "object": "chat.completion", "model": self.model,
                "choices": [{"index": 0, "finish_reason": finish,
                             "message": {"role": "assistant", "content": text}}],
                "usage": usage,
            }
        ).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _event(self, choice: dict) -> None:
        self._raw(
            "data: "
            + json.dumps(
                {
                    "id": "stub",
                    "object": "chat.completion.chunk",
                    "model": self.model,
                    "choices": [choice],
                }
            )
            + "\n\n"
        )

    def _raw(self, text: str) -> None:
        try:
            self.wfile.write(text.encode("utf-8"))
            self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, OSError):
            return


class Server(ThreadingHTTPServer):
    request_queue_size = 1024        # the default 5 drops a burst of agents


def serve(
    *,
    host: str = "127.0.0.1",
    port: int = 8000,
    seats: int = 8,
    kv_pool_tokens: int = 82_662,
    prefill_ms_per_1k: float = 40.0,
    inter_token_s: float = 0.01,
    model: str = "stub",
    prefix_caching: bool = True,
    oracle: float | None = None,
) -> ThreadingHTTPServer:
    engine = Engine(
        seats=seats,
        kv_pool_tokens=kv_pool_tokens,
        prefill_s=prefill_ms_per_1k / 1000.0,
        inter_token_s=inter_token_s,
        prefix_caching=prefix_caching,
        oracle=oracle,
    )
    # A class per server. The engine used to sit on Handler itself, so two
    # stubs in one process were one engine with two ports.
    handler = type("StubHandler", (Handler,), {"engine": engine, "model": model})
    server = Server((host, port), handler)
    server.engine = engine
    return server


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--seats", type=int, default=8,
                        help="max_num_seqs: how many generate at once")
    parser.add_argument("--kv-pool-tokens", type=int, default=82_662,
                        help="the measured pool size, per worker")
    parser.add_argument("--prefill-ms-per-1k", type=float, default=40.0)
    parser.add_argument("--inter-token-s", type=float, default=0.01)
    parser.add_argument("--model", default="stub")
    parser.add_argument("--no-prefix-caching", action="store_true")
    parser.add_argument("--oracle", type=float, default=None,
                        help="play a coding agent that fixes this share of the bug tasks")
    args = parser.parse_args(argv)

    server = serve(
        host=args.host, port=args.port, seats=args.seats,
        kv_pool_tokens=args.kv_pool_tokens,
        prefill_ms_per_1k=args.prefill_ms_per_1k,
        inter_token_s=args.inter_token_s, model=args.model,
        prefix_caching=not args.no_prefix_caching, oracle=args.oracle,
    )
    print(f"fake vllm on http://{args.host}:{args.port} "
          f"(seats={args.seats}, pool={args.kv_pool_tokens} tokens)", flush=True)
    server.serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
