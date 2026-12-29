"""The request-level half of the trace join.

§12 of the plan is explicit: **do not build a trace system.** TinyHarness
already writes an append-only JSONL trace per session with
session/turn/step/agent/model_call correlation, `ttft_ms` and `duration_ms`
measured. This file adds the one thing that trace cannot know - which replica
served the call, what the gateway decided, and why - keyed by the same
`X-Agent-ID`.

What it deliberately does **not** do:

* It does not carry GPU utilisation or any per-request GPU figure. Per-request
  GPU attribution is never claimed (acceptance criterion 15). Infrastructure
  stays in Prometheus, where it is a fleet-level time series.
* It does not go into Prometheus. One label per request would be unbounded
  cardinality, and a counter cannot answer "which agent asked".
* It does not reconstruct the agent trace. A line here is useless on its own
  and is meant to be joined.

One line per request, flushed as it is written, so a killed run loses at most
the line in flight.
"""

from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path
from typing import Any

#: Schema version. A reader that does not recognise it should refuse to join
#: rather than silently mis-key.
SCHEMA = "orch-join-1"


class JoinLog:
    """Append-only JSONL. One instance per process; writes are serialised."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._header_written = self.path.exists() and self.path.stat().st_size > 0
        self.unattributed = 0

    def _write(self, event: dict[str, Any]) -> None:
        line = json.dumps(event, sort_keys=True, default=str)
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")
            handle.flush()
            os.fsync(handle.fileno())

    def record(
        self,
        req: Any,
        *,
        status: int,
        reason: str | None,
        pod: str | None,
        gateway_s: float,
        estimate_s: float | None = None,
        controls: str | None = None,
        arm: dict | None = None,
    ) -> None:
        """Record one gateway decision.

        Called for every request on every path, admitted or shed, so that
        "every inference call provably passed guard, admit, place and queue"
        can be checked from the artefact instead of asserted in prose.
        """
        with self._lock:
            if not self._header_written:
                self._write({"schema": SCHEMA, "header": True, "join_key": "agent_id",
                             "note": "Join to the TinyHarness agent trace on agent_id. "
                                     "No per-request GPU attribution is recorded or claimed."})
                self._header_written = True

            identity = getattr(req, "identity", None)
            # Which arm produced this row. Without it, a controls-off file
            # and a controls-on file are told apart only by their name, and a
            # mislabelled artefact is worse than a missing one.
            event: dict[str, Any] = {
                "request_id": getattr(req, "id", None),
                "tenant": getattr(req, "tenant", None),
                "priority": getattr(req, "priority", None),
                "prompt_tokens": getattr(req, "prompt_tokens", None),
                "tokens_measured": getattr(req, "tokens_measured", None),
                "max_new_tokens": getattr(req, "max_new_tokens", None),
                "prefix_hash": getattr(req, "prefix_hash", None),
                "status": int(status),
                "reason": reason,
                "pod": pod,
                "gateway_s": round(float(gateway_s), 6),
                "estimate_s": None if estimate_s is None else round(float(estimate_s), 4),
                "attributed": identity is not None,
                "controls": controls,
                "at": round(time.time(), 3),
                "reserved_output": getattr(req, "reserved_output", None),
                "output_tokens": getattr(req, "output_tokens", None),
                "cached_tokens": getattr(req, "cached_tokens", None),
                "expected_cached": (getattr(req, "matched", None) or {}).get(pod),
                "queue_s": getattr(req, "queue_s", None),
                "waited_on": {k: round(v, 4) for k, v in (getattr(req, "waited_on", None) or {}).items()},
                "engine_ttft_s": getattr(req, "engine_ttft_s", None),
                **(arm or {}),
            }
            if identity is not None:
                event.update(identity.to_event())
            else:
                self.unattributed += 1
                event["agent_id"] = None
                event["unattributable"] = "no X-Agent-ID header; this call cannot be joined"
            self._write(event)


    def record_outcome(
        self,
        *,
        request_id: str | None,
        agent_id: str | None,
        parse_ok: bool,
        needs_human: bool,
        task_id: str | None = None,
        reason: str | None = None,
    ) -> None:
        """Record what the APPLICATION made of a reply.

        The gateway cannot know this. It sees a 200 and a token count; only
        the caller knows whether the answer had the shape it asked for and
        whether the agent gave up. The line joins to the request line on
        `request_id` and to the agent trace on `agent_id`, so a run can be
        read as "served, and usable" rather than only "served".
        """
        with self._lock:
            self._write(
                {
                    "kind": "outcome",
                    "request_id": request_id,
                    "agent_id": agent_id,
                    "task_id": task_id,
                    "parse_ok": bool(parse_ok),
                    "needs_human": bool(needs_human),
                    "reason": reason,
                }
            )


def from_env() -> JoinLog | None:
    """Build a join log when `ORCH_JOIN_LOG` names one. Otherwise None.

    Off by default: a unit test must not append to a run's artefact.
    """
    path = os.environ.get("ORCH_JOIN_LOG", "").strip()
    return JoinLog(path) if path else None
