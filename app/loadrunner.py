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
import uuid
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
    #: Which workload class this turn was drawn from. Without it a mixed run
    #: cannot be broken down, and a p99 over three classes at once is a
    #: number about the mix rather than about the system.
    workload: str = "uniform"
    #: What was asked for, so the analyser does not have to trust the class
    #: name: a class whose size is changed later must not silently rewrite
    #: what an old artefact says was sent.
    prompt_tokens: int = 0
    max_tokens: int = 0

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


# ---------------------------------------------------------------- workloads
#
# Coding agents do not all ask for the same thing. One turn is "rename this
# variable"; the next pastes a 400-line file and asks for a refactor. The
# difference is not cosmetic, and three things in this project cannot be
# measured without it:
#
# * **Cv2.** A run of identical requests has a workload Cv2 of exactly zero,
#   so any spread measured is scheduling noise. The queueing result the
#   project is built on - that the latency multiplier is
#   1 + rho/(1-rho) x (Ca2+Cs2)/2 - needs the variance to come from the WORK, and it is the rare
#   long request among many short ones that pushes Cv2 past 1. An even split
#   of two sizes cannot: it tops out at 1 however wide the gap.
# * **KV pressure.** 341 tokens against an 82,662-token pool never binds. The
#   capacity predictions in DESIGN.md are about 4,500-token agents.
# * **The long-sequence hostage.** One 9,000-token request holding a seat
#   while short turns queue behind it is a named failure mode, and it cannot
#   happen if every request is the same size.
#
# `prompt_tokens` here EXCLUDES the shared prefix, which every class carries
# so that prefix reuse still works. `weight` is the share of turns.

SHARED_PREFIX_TOKENS = 1_500          # DESIGN.md Part 1's assumption

WORKLOADS: list[dict] = [
    # Rename a symbol, answer a question about a file, fix a typo.
    {"name": "quick", "prompt_tokens": 1_200, "max_tokens": 128, "weight": 0.55},
    # The DESIGN.md assumption: a few files in context, a real edit.
    {"name": "standard", "prompt_tokens": 4_500, "max_tokens": 512, "weight": 0.35},
    # A large file pasted in, or a long tool transcript. With the shared
    # prefix this is 8,500 tokens in and 1,024 reserved, so at max_model_len
    # 8192 it does not fit, and finding that out is the point: the gateway
    # should refuse it as over_model_len.
    #
    # 9,000 was the first size tried. It came to 42,000 characters, which
    # crosses app/guardrails.py's 40,000-character sanity bound first, so the
    # refusal arrived as prompt_too_long and the context-window check was
    # never reached. Both refusals are correct, but one of them is a crude
    # proxy and the other is the constraint that actually exists.
    {"name": "deep", "prompt_tokens": 7_000, "max_tokens": 1_024, "weight": 0.10},
]

#: Every turn the same shape. Kept so a run can be compared against one where
#: the only thing that varies is the scheduler.
UNIFORM: list[dict] = [
    {"name": "uniform", "prompt_tokens": 1_200, "max_tokens": 128, "weight": 1.0},
]

MIXES = {"agent": WORKLOADS, "uniform": UNIFORM}

#: Characters per token, for building a prompt of a given size. The gateway
#: counts with a real tokenizer when ORCH_TOKENIZER is pinned and with
#: len//4 otherwise, and 4 is that fallback. A run that pins a tokenizer will
#: see slightly different counts, which the join log records as measured.
CHARS_PER_TOKEN = 4

_FILLER = (
    "def slice_rows(rows, start, end):\n"
    "    # the repository's own style: explicit, no cleverness\n"
    "    return rows[start:end]\n"
)

SHARED_PREFIX = (
    "You are a coding agent working in a Python repository. "
    "Follow the repository's own style. Reply with a unified diff and "
    "nothing else.\n\n"
    "Repository conventions:\n" + _FILLER
)
SHARED_PREFIX += "# " + "context " * (
    max(0, SHARED_PREFIX_TOKENS * CHARS_PER_TOKEN - len(SHARED_PREFIX)) // 8
)

SUBGOALS = [
    "Fix the off-by-one in the row slicer.",
    "Add a test for the empty-table case.",
    "Rename the misspelt keyword argument.",
    "Make the CSV reader accept a trailing newline.",
    "Guard the divide in the mean aggregate.",
]


def _body(target_tokens: int, subgoal: str, unique: str = "") -> str:
    """A user message of roughly `target_tokens`, ending in the sub-goal.

    The sub-goal goes last so that the shared prefix stays a prefix: the
    engine caches from the front, and a varying middle would break every
    class's reuse.

    `unique` goes FIRST. Without it every prompt was the same filler at a
    different length, so the engine cached nearly all of every request, across
    agents, classes and even runs, and the KV pool never came under pressure.
    DESIGN.md Part 0 says the conversation is unique, and this makes it so.
    """
    want = max(0, target_tokens * CHARS_PER_TOKEN - len(subgoal) - len(unique) - 32)
    repeats = max(1, want // len(_FILLER))
    head = f"# {unique}\n" if unique else ""
    return f"{head}Here is the file:\n\n{_FILLER * repeats}\nTask: {subgoal}"


def pick_workload(rng: random.Random, mix: list[dict]) -> dict:
    return rng.choices(mix, weights=[w["weight"] for w in mix], k=1)[0]


def _payload(
    swarm: int,
    agent: int,
    index: int,
    request_id: str,
    *,
    workload: dict,
    timeout_s: float = 60.0,
    run_id: str = "",
) -> dict:
    return {
        "id": request_id,
        # One tenant per swarm, so the prefix key is namespaced per swarm and
        # one team's cache record cannot be read as evidence about another's.
        "tenant": f"swarm-{swarm}",
        "model": "text",
        "max_tokens": workload["max_tokens"],
        "timeout_s": timeout_s,
        "stream": True,
        # The values cluster/pins.toml labels every result with.
        "temperature": 0.2,
        "top_p": 0.9,
        "seed": 0,
        "messages": [
            {"role": "system", "content": SHARED_PREFIX},
            {
                "role": "user",
                "content": _body(
                    workload["prompt_tokens"],
                    SUBGOALS[index % len(SUBGOALS)],
                    unique=f"{run_id} {request_id}".strip(),
                ),
            },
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
            err = json.loads(body).get("error") or {}
            # `code` is the gateway's own reason (over_model_len,
            # timeout_queue, p99_spread); `type` is the OpenAI-shaped
            # category several reasons share. Recording only the type made
            # five different refusals read as one invalid_request_error,
            # which is the opposite of the point of having reasons.
            turn.reason = err.get("code") or err.get("type")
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
    max_tokens: int | None = None,
    expect: str = PATCH,
    seed: int = 7,
    mix: str = "agent",
    run_id: str | None = None,
) -> RunResult:
    """Drive `swarms` teams of AGENTS_PER_SWARM agents, `turns` turns each.

    `mix` names a workload mix from MIXES. `max_tokens`, when given,
    overrides every class's reservation, which makes a mixed run uniform in
    output length and is almost never what is wanted; it is kept so an older
    command line still means what it did.
    """
    classes = MIXES.get(mix)
    if classes is None:
        raise ValueError(f"unknown mix {mix!r}; try one of {sorted(MIXES)}")
    # New for every run, or a repeat would be served from the last run's cache.
    run_id = uuid.uuid4().hex[:12] if run_id is None else run_id
    result = RunResult(swarms=swarms, mode=mode)
    lock = threading.Lock()
    t0 = time.monotonic()

    def agent_loop(swarm: int, agent: int) -> None:
        # One generator per agent, seeded from its identity. A single shared
        # Random would make the mix depend on thread interleaving, so the
        # same command would not draw the same run twice.
        rng = random.Random((seed, swarm, agent).__hash__())
        # Each agent starts at its own point in the interval. Without this,
        # every agent sent at the same instant and the run measured one burst
        # per interval. Seeded, so every arm gets the same timetable.
        phase = random.Random((seed, swarm, agent, 1).__hash__()).random()
        for index in range(turns):
            if mode == "open":
                # A timetable fixed before the run. It does not slip when the
                # system is slow, which is the only way a queue can be seen.
                due = (index + phase) / max(rate_per_agent, 1e-6)
                wait = due - (time.monotonic() - t0)
                if wait > 0:
                    time.sleep(wait)
            else:
                due = None
            request_id = f"s{swarm}-a{agent}-t{index}"
            workload = dict(pick_workload(rng, classes))
            if max_tokens is not None:
                workload["max_tokens"] = max_tokens
            turn = Turn(
                swarm=swarm,
                agent=agent,
                index=index,
                request_id=request_id,
                due_s=due,
                sent_s=time.monotonic() - t0,
                workload=workload["name"],
                prompt_tokens=workload["prompt_tokens"] + SHARED_PREFIX_TOKENS,
                max_tokens=workload["max_tokens"],
            )
            _send(url, turn,
                  _payload(swarm, agent, index, request_id, workload=workload,
                           run_id=run_id),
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
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default=DEFAULT_URL)
    parser.add_argument("--swarms", type=int, default=1)
    parser.add_argument("--turns", type=int, default=4)
    parser.add_argument("--mode", choices=("closed", "open"), default="closed")
    parser.add_argument("--rate-per-agent", type=float, default=0.5,
                        help="turns per second per agent, open mode only")
    parser.add_argument(
        "--mix",
        choices=sorted(MIXES),
        default="agent",
        help="workload mix: 'agent' draws quick/standard/deep by weight,"
             " 'uniform' sends the same shape every turn (workload Cv2 = 0,"
             " so any spread measured is the scheduler's, not the work's)",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=None,
        help="override every class's reservation. Makes a mixed run uniform"
             " in output length; normally leave it alone and let the mix"
             " decide.",
    )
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
        mix=args.mix,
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
