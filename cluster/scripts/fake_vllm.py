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

It is NOT a model. It returns a fixed patch, slowly. Nothing measured
through it says anything about answer quality, and the only latency numbers
it produces are the ones the stub was told to produce.
"""

from __future__ import annotations

import argparse
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PATCH = """diff --git a/tabby/table.py b/tabby/table.py
--- a/tabby/table.py
+++ b/tabby/table.py
@@ -10,7 +10,7 @@
-    return rows[start:end - 1]
+    return rows[start:end]
"""


class Engine:
    """Seats, a waiting count, and counters shaped like vLLM's."""

    def __init__(
        self,
        *,
        seats: int,
        kv_pool_tokens: int,
        prefill_s: float,
        inter_token_s: float,
    ) -> None:
        self.seats = seats
        self.kv_pool_tokens = kv_pool_tokens
        self.prefill_s = prefill_s
        self.inter_token_s = inter_token_s
        self._lock = threading.Lock()
        self._sem = threading.Semaphore(seats)
        self.running = 0
        self.waiting = 0
        self.kv_used = 0
        self.ttft_sum = 0.0
        self.ttft_count = 0
        self.itl_sum = 0.0
        self.itl_count = 0
        self.prefix_queries = 0
        self.prefix_hits = 0
        self._prefixes: set[str] = set()

    def enter(self) -> None:
        with self._lock:
            self.waiting += 1
        self._sem.acquire()
        with self._lock:
            self.waiting -= 1
            self.running += 1

    def leave(self, tokens: int) -> None:
        with self._lock:
            self.running -= 1
            self.kv_used = max(0, self.kv_used - tokens)
        self._sem.release()

    def note_prefix(self, key: str, tokens: int) -> float:
        """Returns the share of the prompt that was already cached."""
        with self._lock:
            self.prefix_queries += 1
            if key in self._prefixes:
                self.prefix_hits += 1
                return 0.9
            self._prefixes.add(key)
            return 0.0

    def hold(self, tokens: int) -> None:
        with self._lock:
            self.kv_used = min(self.kv_pool_tokens, self.kv_used + tokens)

    def observe(self, ttft_s: float, itl_s: float, n: int) -> None:
        with self._lock:
            self.ttft_sum += ttft_s
            self.ttft_count += 1
            self.itl_sum += itl_s * max(0, n - 1)
            self.itl_count += max(0, n - 1)

    def metrics(self, model: str) -> str:
        with self._lock:
            usage = self.kv_used / self.kv_pool_tokens if self.kv_pool_tokens else 0.0
            lines = [
                "# TYPE vllm:num_requests_running gauge",
                f'vllm:num_requests_running{{model_name="{model}"}} {self.running}',
                "# TYPE vllm:num_requests_waiting gauge",
                f'vllm:num_requests_waiting{{model_name="{model}"}} {self.waiting}',
                "# TYPE vllm:gpu_cache_usage_perc gauge",
                f'vllm:gpu_cache_usage_perc{{model_name="{model}"}} {usage:.6f}',
                "# TYPE vllm:gpu_prefix_cache_queries counter",
                f'vllm:gpu_prefix_cache_queries{{model_name="{model}"}} {self.prefix_queries}',
                "# TYPE vllm:gpu_prefix_cache_hits counter",
                f'vllm:gpu_prefix_cache_hits{{model_name="{model}"}} {self.prefix_hits}',
                "# TYPE vllm:time_to_first_token_seconds histogram",
                f'vllm:time_to_first_token_seconds_sum{{model_name="{model}"}} {self.ttft_sum}',
                f'vllm:time_to_first_token_seconds_count{{model_name="{model}"}} {self.ttft_count}',
                "# TYPE vllm:time_per_output_token_seconds histogram",
                f'vllm:time_per_output_token_seconds_sum{{model_name="{model}"}} {self.itl_sum}',
                f'vllm:time_per_output_token_seconds_count{{model_name="{model}"}} {self.itl_count}',
                # The pool size. pools.parse_vllm_metrics reads it from here,
                # because max_model_len is the longest ONE sequence may be and
                # says nothing about how many tokens the pool holds.
                "# TYPE vllm:cache_config_info gauge",
                'vllm:cache_config_info{'
                f'num_gpu_blocks="{max(1, self.kv_pool_tokens // 16)}",block_size="16"'
                "} 1",
            ]
        return "\n".join(lines) + "\n"


class Handler(BaseHTTPRequestHandler):
    engine: Engine
    model: str

    def log_message(self, fmt: str, *args: object) -> None:
        return

    def do_GET(self) -> None:
        if self.path.split("?", 1)[0] != "/metrics":
            self.send_error(404)
            return
        body = self.engine.metrics(self.model).encode("utf-8")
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
        prompt_chars = sum(len(str(m.get("content", ""))) for m in messages)
        prompt_tokens = max(1, prompt_chars // 4)
        # The shared prefix is everything but the last message, as the
        # gateway's own prefix key defines it.
        key = json.dumps(messages[:-1], sort_keys=True, default=str)[:4096]

        engine = self.engine
        engine.enter()
        try:
            cached = engine.note_prefix(key, prompt_tokens)
            engine.hold(prompt_tokens + max_tokens)
            # Prefill is compute bound and scales with the UNCACHED tokens.
            uncached = int(prompt_tokens * (1.0 - cached))
            prefill_s = engine.prefill_s * max(1, uncached) / 1000.0
            if payload.get("stream"):
                self._stream(prefill_s, max_tokens, prompt_tokens)
            else:
                self._whole(prefill_s, max_tokens, prompt_tokens)
        finally:
            engine.leave(prompt_tokens + max_tokens)

    # -------------------------------------------------------------- replies

    def _text(self, max_tokens: int) -> str:
        return PATCH if max_tokens > 8 else "ok"

    def _stream(self, prefill_s: float, max_tokens: int, prompt_tokens: int) -> None:
        text = self._text(max_tokens)
        pieces = [text[i : i + 24] for i in range(0, len(text), 24)][:max_tokens] or ["ok"]
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.end_headers()

        started = time.monotonic()
        time.sleep(prefill_s)
        ttft = time.monotonic() - started
        for i, piece in enumerate(pieces):
            if i:
                time.sleep(self.engine.inter_token_s)
            self._event({"index": 0, "delta": {"content": piece}})
        self._event({"index": 0, "delta": {}, "finish_reason": "stop"})
        self._raw(
            "data: "
            + json.dumps(
                {
                    "id": "stub",
                    "object": "chat.completion.chunk",
                    "model": self.model,
                    "choices": [],
                    "usage": {
                        "prompt_tokens": prompt_tokens,
                        "completion_tokens": len(pieces),
                        "total_tokens": prompt_tokens + len(pieces),
                    },
                }
            )
            + "\n\n"
        )
        self._raw("data: [DONE]\n\n")
        self.engine.observe(ttft, self.engine.inter_token_s, len(pieces))

    def _whole(self, prefill_s: float, max_tokens: int, prompt_tokens: int) -> None:
        time.sleep(prefill_s)
        text = self._text(max_tokens)
        body = json.dumps(
            {
                "id": "stub",
                "object": "chat.completion",
                "model": self.model,
                "choices": [
                    {"index": 0, "message": {"role": "assistant", "content": text},
                     "finish_reason": "stop"}
                ],
                "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": 8,
                          "total_tokens": prompt_tokens + 8},
            }
        ).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)
        self.engine.observe(prefill_s, self.engine.inter_token_s, 8)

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
) -> ThreadingHTTPServer:
    Handler.engine = Engine(
        seats=seats,
        kv_pool_tokens=kv_pool_tokens,
        prefill_s=prefill_ms_per_1k / 1000.0,
        inter_token_s=inter_token_s,
    )
    Handler.model = model
    return Server((host, port), Handler)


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
    args = parser.parse_args(argv)

    server = serve(
        host=args.host, port=args.port, seats=args.seats,
        kv_pool_tokens=args.kv_pool_tokens,
        prefill_ms_per_1k=args.prefill_ms_per_1k,
        inter_token_s=args.inter_token_s, model=args.model,
    )
    print(f"fake vllm on http://{args.host}:{args.port} "
          f"(seats={args.seats}, pool={args.kv_pool_tokens} tokens)", flush=True)
    server.serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
