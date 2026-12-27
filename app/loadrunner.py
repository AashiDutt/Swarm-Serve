"""Drive N coding-agent swarms at one gateway, and record what came back.

This is the experiment harness for Part 5. It is NOT a benchmark of the
model: it never asks whether the answer was right, only whether the serving
stack held up and whether the reply was usable.

Two arrival modes, because they measure different things:

* `closed` - every swarm sends its next turn as soon as its last one
  returns. Concurrency is fixed, so this measures throughput at a known
  load, and latency cannot run away: a slow system simply makes fewer
  requests. Most load tests are accidentally this, and it is why they never
  find a queueing problem.

* `open` - turns arrive on a timer whatever the system is doing. This is
  what a real fleet of agents does, and it is the only mode where a queue
  can grow, where Cv2 can exceed 1, and where the latency multiplier at high
  utilisation shows up at all.

Run `open` for the overload showcase. `closed` is for the warm-up and for
the throughput number.
"""

from __future__ import annotations

import argparse
import json
import random
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field, asdict
from pathlib import Path

from app.harness.reply import PATCH, TEXT, check_reply

DEFAULT_URL = "http://127.0.0.1:8080"
#: Agents per swarm. The policy cap in the plan.
AGENTS_PER_SWARM = 5


@dataclass
class Turn:
    swarm: int
    agent: int
    index: int
    request_id: str
    #: When it was meant to be sent, and when it actually was. The gap is
    #: coordinated omission: a runner that cannot keep up stops measuring
    #: the queue it is causing.
    #: When the turn was DUE, under a timetable fixed before the run. None in
    #: closed mode, which has no timetable: its next turn is due whenever the
    #: last one came back, so "late" there would always read as zero and would
    #: say nothing about whether the runner kept up.
    due_s: float | None
    sent_s: float
    status: int = 0
    reason: str | None = None
    ttft_s: float | None = None
    total_s: float = 0.0
    parse_ok: bool | None = None
    needs_human: bool | None = None
    note: str = ""

    @property
    def late_by_s(self) -> float | None:
        if self.due_s is None:
            return None
        return max(0.0, self.sent_s - self.due_s)


@dataclass
class RunResult:
    swarms: int
    mode: str
    turns: list[Turn] = field(default_factory=list)

    def rows(self) -> list[dict]:
        out = []
        for turn in self.turns:
            row = asdict(turn)
            late = turn.late_by_s
            row["late_by_s"] = None if late is None else round(late, 6)
            out.append(row)
        return out


SHARED_PREFIX = (
    "You are a coding agent working in a Python repository. "
    "Follow the repository's own style. Reply with a unified diff and "
    "nothing else. "
) * 8

SUBGOALS = [
    "Fix the off-by-one in the row slicer.",
    "Add a test for the empty-table case.",
    "Rename the misspelt keyword argument.",
    "Make the CSV reader accept a trailing newline.",
    "Guard the divide in the mean aggregate.",
]


def _payload(swarm: int, agent: int, index: int, request_id: str, *, max_tokens: int) -> dict:
    return {
        "id": request_id,
        # One tenant per swarm, so the prefix key is namespaced per swarm and
        # one team's cache record cannot be read as evidence about another's.
        "tenant": f"swarm-{swarm}",
        "model": "text",
        "max_tokens": max_tokens,
        "timeout_s": 30,
        "stream": True,
        "messages": [
            {"role": "system", "content": SHARED_PREFIX},
            {"role": "user", "content": SUBGOALS[index % len(SUBGOALS)]},
        ],
    }


def _headers(swarm: int, agent: int) -> dict[str, str]:
    return {
        "Content-Type": "application/json",
        "X-Session-Id": f"swarm-{swarm}",
        "X-Agent-Id": f"swarm-{swarm}-agent-{agent}",
        "X-Agent-Role": "coder",
        "X-Task": "patch",
    }


def _send(url: str, turn: Turn, payload: dict, headers: dict[str, str], expect: str) -> None:
    """One turn. Measures OUR ttft: first byte of content off the wire."""
    started = time.monotonic()
    request = urllib.request.Request(
        url + "/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    text_parts: list[str] = []
    try:
        with urllib.request.urlopen(request, timeout=60) as resp:
            turn.status = resp.status
            for raw in resp:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:"):
                    continue
                blob = line[5:].strip()
                if blob == "[DONE]":
                    break
                try:
                    chunk = json.loads(blob)
                except json.JSONDecodeError:
                    continue
                for choice in chunk.get("choices") or []:
                    piece = (choice.get("delta") or {}).get("content")
                    if piece:
                        if turn.ttft_s is None:
                            turn.ttft_s = time.monotonic() - started
                        text_parts.append(piece)
    except urllib.error.HTTPError as exc:
        turn.status = exc.code
        body = exc.read().decode("utf-8", "replace")
        try:
            turn.reason = (json.loads(body).get("error") or {}).get("type")
        except json.JSONDecodeError:
            turn.reason = "http_error"
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        turn.status = 0
        turn.reason = type(exc).__name__
    turn.total_s = time.monotonic() - started

    if turn.status == 200:
        check = check_reply("".join(text_parts), expect=expect)
        turn.parse_ok = check.parse_ok
        turn.needs_human = check.needs_human
        turn.note = check.reason
        _report(url, turn, headers)


def _report(url: str, turn: Turn, headers: dict[str, str]) -> None:
    """Tell the gateway what the application made of the reply."""
    body = json.dumps(
        {
            "request_id": turn.request_id,
            "task_id": f"s{turn.swarm}-a{turn.agent}-t{turn.index}",
            "parse_ok": turn.parse_ok,
            "needs_human": turn.needs_human,
            "reason": turn.note,
        }
    ).encode("utf-8")
    request = urllib.request.Request(
        url + "/v1/outcome", data=body, headers=headers, method="POST"
    )
    try:
        urllib.request.urlopen(request, timeout=5).close()
    except (urllib.error.URLError, TimeoutError, OSError):
        # Losing an outcome line must not fail the turn it describes.
        return


def run(
    *,
    url: str = DEFAULT_URL,
    swarms: int = 1,
    turns: int = 4,
    mode: str = "closed",
    rate_per_agent: float = 0.5,
    max_tokens: int = 128,
    expect: str = PATCH,
    seed: int = 7,
) -> RunResult:
    """Drive `swarms` teams of AGENTS_PER_SWARM agents, `turns` turns each."""
    result = RunResult(swarms=swarms, mode=mode)
    lock = threading.Lock()
    rng = random.Random(seed)
    t0 = time.monotonic()

    def agent_loop(swarm: int, agent: int) -> None:
        for index in range(turns):
            if mode == "open":
                # A timetable fixed before the run. It does not slip when the
                # system is slow, which is the only way a queue can be seen.
                due = (index + 1) / max(rate_per_agent, 1e-6)
                wait = due - (time.monotonic() - t0)
                if wait > 0:
                    time.sleep(wait)
            else:
                due = None
            request_id = f"s{swarm}-a{agent}-t{index}"
            turn = Turn(
                swarm=swarm,
                agent=agent,
                index=index,
                request_id=request_id,
                due_s=due,
                sent_s=time.monotonic() - t0,
            )
            _send(url, turn, _payload(swarm, agent, index, request_id, max_tokens=max_tokens),
                  _headers(swarm, agent), expect)
            with lock:
                result.turns.append(turn)

    threads = [
        threading.Thread(target=agent_loop, args=(s, a), daemon=True)
        for s in range(swarms)
        for a in range(AGENTS_PER_SWARM)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    del rng
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default=DEFAULT_URL)
    parser.add_argument("--swarms", type=int, default=1)
    parser.add_argument("--turns", type=int, default=4)
    parser.add_argument("--mode", choices=("closed", "open"), default="closed")
    parser.add_argument("--rate-per-agent", type=float, default=0.5,
                        help="turns per second per agent, open mode only")
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--expect", choices=(PATCH, TEXT), default=PATCH)
    parser.add_argument("--out", default="results/load.jsonl")
    args = parser.parse_args(argv)

    result = run(
        url=args.url,
        swarms=args.swarms,
        turns=args.turns,
        mode=args.mode,
        rate_per_agent=args.rate_per_agent,
        max_tokens=args.max_tokens,
        expect=args.expect,
    )
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as handle:
        for row in result.rows():
            handle.write(json.dumps(row, sort_keys=True) + "\n")
    print(f"{len(result.turns)} turns -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
