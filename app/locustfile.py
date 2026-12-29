"""Load from outside, for the dashboards: streamed agent steps.

    make locust                                  # then http://127.0.0.1:8089
    locust -f app/locustfile.py --headless -u 40 -r 4 -t 3m

Three kinds of user: live agents, a live user with long prompts, and background
work. The start page lists the time to the first token as its own row. A
refusal is an answer of the system, so it is a row too, and not a failure. A
refused user waits as long as `Retry-After` asks.

Do not quote the Aggregated row: it counts a call and its result as two.
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from locust import HttpUser, between, events, task  # noqa: E402

from app.retry import retry_wait  # noqa: E402
from benchmarks.load import Reading, headers, turn  # noqa: E402

REFUSED = (429, 503, 529)


class AgentStep(HttpUser):
    abstract = True
    host = os.environ.get("LOCUST_HOST", "http://127.0.0.1:8080")
    wait_time = between(0.2, 1.0)
    kind, tenant = "step", "locust-live"

    @task
    def step(self) -> None:
        wait = self._ask()
        if wait:
            time.sleep(wait)        # only this user waits: Locust makes sleep cooperative

    def _ask(self) -> float:
        """One call. The time to wait before the next one, when it was refused."""
        with self.client.post(
            "/v1/chat/completions", json=turn(self.kind, tenant=self.tenant),
            headers=headers(f"{self.tenant}-{id(self) % 10_000}", self.kind),
            name=f"{self.tenant} {self.kind}", stream=True, catch_response=True,
        ) as resp:
            if resp.status_code in REFUSED:
                code = ((resp.json() or {}).get("error") or {}).get("code")
                self._row(f"{resp.status_code} {code}", 0.0)
                resp.success()
                return retry_wait(resp.headers.get("Retry-After"))
            if resp.status_code != 200:
                resp.failure(f"{resp.status_code} {resp.text[:160]}")
                return 0.0
            read = Reading()
            for line in resp.iter_lines(decode_unicode=True):
                read.line(line or "")
            if read.error or read.ttft_s is None:
                resp.failure(read.error or "no token")
                return 0.0
            # The stream is open when `read` starts, so add the wait before it.
            self._row("first token", resp.elapsed.total_seconds() + read.ttft_s)
            resp.success()
            return 0.0

    def _row(self, what: str, seconds: float) -> None:
        events.request.fire(request_type=what, name=self.tenant, response_time=seconds * 1000,
                            response_length=0, exception=None, context={})


class LiveAgent(AgentStep):
    weight = 7


class LongPrompt(AgentStep):
    weight, kind, tenant = 1, "long", "locust-long"


class Background(AgentStep):
    weight, tenant = 2, "batch-locust"
