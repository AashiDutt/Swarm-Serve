"""Collaborative swarms (V2): several agents, one task, no copy of any work.

The race in `run_job` gives a task to several agents and keeps one answer, so
most of what it computes is thrown away. Here a manager reads the task once
and lists its parts, and which part needs which. Code checks the list.

* Each part gets ONE agent with a clean, short context.
* A part starts when the parts it needs are done. It starts from their code
  and from their results on the board.
* The first agent to change a file owns it, so the changes always fit.
* A part that breaks a passing test is not used.
* A task that cannot be divided gets one agent. So does a question, and a task
  with a bad plan: that costs one short call.
* If a visible test still fails at the end, one more agent repairs it. Nobody
  ever looks at a hidden test.

`adaptive=True` adds the scheduler that decides which work to start, and when:

* It asks the gateway for the load before each start, and starts an agent only
  when there is room. One agent of a task always runs.
* Of the parts that are ready, the one that most other parts wait for is first.
* It does not start a part when a part it needs has failed.
* It stops an agent that repeats the same call with the same result.
* It starts the repair only if the GPU has room, and never for batch work.

Every decision goes into the task's record: what was done, what was not, why.
"""

from __future__ import annotations

import asyncio
import json
import shutil
import tempfile
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import httpx

from app.harness.agent import (
    MAX_STEPS,
    Agent,
    Call,
    Claims,
    Result,
    failing_tests,
    file_list,
    newly_broken,
)
from app.harness.policy import SwarmPolicy, WorkItem
from app.harness.swarm import SwarmController
from app.tasks.dataset import Task, materialise
from app.tasks.sandbox import run_pytest
from app.workload import Job, Outcome, _Granted, failed_at_start, grade, read_load, swarm_size
from tinyharness.subagents import AgentSpec
from tinyharness.tools.base import ToolContext

MAX_PARTS = 5
PLAN_TOKENS = 512
#: A second try needs this share of the task's time to be left.
TIME_FOR_A_RETRY = 0.25
MANAGER, SECOND_TRY = 9, 8
POLL_S = 0.5

PLAN_RULES = """You divide work for coding agents in a Python repository. Call `plan` once.
- One part for each separate problem. Two agents must never need to change the same file.
- Changes that only work together are ONE part. If the whole task is one problem, give one part.
- In `after`, put the numbers of the parts that must be finished first, because this part uses their code. The first part is number 1. Most parts need none.
- In `goal`, name the problem in one line. In `files`, put the files the agent will probably change."""

PLAN_TOOL = {
    "type": "function",
    "function": {
        "name": "plan",
        "description": "The separate parts of the task.",
        "parameters": {
            "type": "object",
            "properties": {"parts": {"type": "array", "items": {
                "type": "object",
                "properties": {"goal": {"type": "string"},
                               "files": {"type": "array", "items": {"type": "string"}},
                               "after": {"type": "array", "items": {"type": "integer"}}},
                "required": ["goal", "files", "after"],
            }}},
            "required": ["parts"],
        },
    },
}


# ------------------------------------------------------------------ the plan

@dataclass(frozen=True)
class Part:
    goal: str
    files: tuple[str, ...] = ()
    #: Positions of the parts this one needs. Always earlier in the list.
    after: tuple[int, ...] = ()


def check_plan(raw: object, known: set[str]) -> tuple[list[Part], str]:
    """(parts, what the plan was): divided | one_part | bad_plan.

    Parts that name the same file become one part: they would wait for each
    other or undo each other. Parts that need each other in a circle too.
    """
    if not isinstance(raw, list) or not raw:
        return [], "bad_plan"
    goals, files, needs = [], [], []
    for n, item in enumerate(raw):
        if not isinstance(item, dict) or not str(item.get("goal") or "").strip():
            return [], "bad_plan"
        names, after = item.get("files"), item.get("after")
        goals.append(str(item["goal"]).strip())
        files.append({f for f in names if isinstance(f, str) and f in known}
                     if isinstance(names, list) else set())
        needs.append({d - 1 for d in after if type(d) is int and 0 < d <= len(raw) and d - 1 != n}
                     if isinstance(after, list) else set())

    group = list(range(len(raw)))           # the group each item is in

    def join(a: int, b: int) -> None:
        low, high = sorted((group[a], group[b]))
        group[:] = [low if g == high else g for g in group]

    for a in range(len(raw)):
        for b in range(a):
            if files[a] & files[b] or goals[a] == goals[b]:
                join(a, b)
    while True:
        want = {g: {group[d] for i, d_ in enumerate(needs) if group[i] == g for d in d_} - {g}
                for g in set(group)}
        order: list[int] = []
        while ready := sorted(g for g in want if g not in order and want[g] <= set(order)):
            order.append(ready[0])
        circle = [g for g in want if g not in order]
        if circle:                          # everything in or behind a circle
            for other in circle[1:]:
                join(group.index(circle[0]), group.index(other))
        elif len(order) > MAX_PARTS:
            join(group.index(order[-1]), group.index(order[-2]))
        else:
            break
    parts = []
    for g in order:
        mine = [i for i in range(len(raw)) if group[i] == g]
        parts.append(Part(
            "; ".join(dict.fromkeys(goals[i] for i in mine))[:600],
            tuple(sorted(set().union(*(files[i] for i in mine)))),
            tuple(sorted(order.index(d) for d in want[g]))))
    return parts, "divided" if len(parts) > 1 else "one_part"


def waiting_on(parts: list[Part]) -> list[int]:
    """For each part, how many others cannot start before it is done."""
    behind = [set() for _ in parts]
    for i in reversed(range(len(parts))):
        for d in parts[i].after:
            behind[d] |= {i} | behind[i]
    return [len(b) for b in behind]


@dataclass
class Manager(Agent):
    """One call. It sees the task and the size of each file, and no code."""

    role = "manager"
    required = {"plan": ["parts"]}

    def opening(self) -> list[dict]:
        sizes = (f"{f} ({len((self.tree / f).read_text(errors='replace').splitlines())} lines)"
                 for f in file_list(self.tree)[:150] if not f.startswith("tests/"))
        return [
            {"role": "system", "content": f"Run {self.run_id}.\n{PLAN_RULES}"},
            {"role": "user", "content": f"Task: {self.task.prompt}\n\nFiles:\n" + "\n".join(sizes)},
        ]

    def _payload(self, call: Call) -> dict[str, Any]:
        call.max_tokens = PLAN_TOKENS
        return super()._payload(call) | {
            "max_tokens": PLAN_TOKENS, "temperature": 0, "tools": [PLAN_TOOL],
            "tool_choice": "required",
        }

    async def plan(self) -> tuple[list[Part], str]:
        self.messages = self.opening()
        message = await self._ask(0)
        if message is None:
            return [], "no_plan"
        calls = message.get("tool_calls") or []
        try:
            raw = json.loads(calls[0]["function"]["arguments"]).get("parts")
        except (IndexError, ValueError, AttributeError):
            raw = None
        return check_plan(raw, set(file_list(self.tree)))


# ------------------------------------------------------------------ one task

def copy_files(names: list[str], source: Path, target: Path) -> None:
    for name in names:
        (target / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source / name, target / name)


def visible_failures(tree: Path) -> frozenset[str]:
    ok, out = run_pytest(tree / "tests", tree, every_failure=True)
    # A run that died before its summary is a failure without a name.
    return frozenset() if ok else failing_tests(out) or frozenset({"the test run"})


def second_try(
    *, failing: frozenset[str], left: float, slo_s: float,
    background: bool = False, room: bool = True,
) -> str:
    """`run`, or the reason there is no second try."""
    if not failing:
        return "tests_pass"
    if background:
        return "background"
    if left < TIME_FOR_A_RETRY * slo_s:
        return "no_time"
    return "run" if room else "no_room"


@dataclass
class Posted:
    """What one part left on the board."""

    part: int
    #: used | no_change | broke_tests | failed | not_started
    state: str
    files: list[str]
    report: str = ""

    @property
    def ok(self) -> bool:
        return self.state in ("used", "no_change")


def part_note(number: int, parts: list[Part], board: dict[int, Posted]) -> str:
    part = parts[number]
    where = f" Probably in: {', '.join(part.files)}." if part.files else ""
    lines = [f"Several agents share this task. Your part is ONLY this: {part.goal}.{where} "
             "Others do the rest, so tests of the other parts can still fail. "
             "Call `finish` when your part is done, and say in one line what you changed."]
    if part.after:
        lines.append("Finished work that your part needs. It is in your files already:")
        for d in part.after:
            post = board[d]
            changed = ", ".join(post.files) or "no file"
            lines.append(f"- {parts[d].goal[:150]}: {post.state}, {changed}. {post.report[:300]}")
    return "\n".join(lines)


async def run_team_job(
    job: Job, *, adaptive: bool, url: str, run_id: str, client: httpx.AsyncClient,
    record: Callable[[dict], None], clock: Callable[[], float], slo_s: float, seed: int,
    active: Callable[[int], None] = lambda change: None,
    emit: Callable[[dict], None] = lambda event: None, keep: Path | None = None,
) -> Outcome:
    task = job.task
    out = Outcome(job.index, job.swarm, task.id, task.family, job.background, job.due_s,
                  started_s=clock(), parts_total=max(1, len(task.parts)))
    work = keep or Path(tempfile.mkdtemp(prefix=f"job-{job.index}-"))
    merged = work / "merged"
    results: dict[int, Result] = {}
    decision: dict = {"plan": "question", "parts": 1, "needs": 0, "second_try": "question"}
    out.decision = decision
    before: frozenset[str] = frozenset()

    def agent(kind: type[Agent], number: int, tree: Path, **more: object) -> Agent:
        return kind(task, tree, url, job.swarm, number, run_id, client, record, clock=clock,
                    background=job.background, emit=emit, seed=seed * 100 + number, patient=job.background, **more)

    async def start(number: int, tree: Path, **more: object) -> Result:
        out.agents += 1
        active(1)
        try:
            result = await agent(Agent, number, tree, stop_when_stuck=adaptive, **more).run()
        finally:
            active(-1)
        results[number] = result
        out.agent_ends[str(number)] = result.ended
        return result

    async def room() -> int:
        """How many agents of one task the load allows now."""
        return swarm_size(await asyncio.to_thread(read_load, url))

    async def solve() -> Result | None:
        nonlocal before
        await asyncio.to_thread(materialise, task, merged)
        if task.family == "repo_qa":
            result = await start(0, merged, note="You work alone.")
            return result if result.usable else None

        before = await asyncio.to_thread(failed_at_start, task, work)
        parts, decision["plan"] = await agent(Manager, MANAGER, merged).plan()
        decision["planned_s"] = round(clock() - out.started_s, 2)
        if len(parts) < 2:
            await start(0, merged, note="You work alone.", failed_before=before,
                        max_steps=MAX_STEPS * max(1, len(task.parts)))
        else:
            decision.update(parts=len(parts), needs=sum(len(p.after) for p in parts))
            await divide(parts)

        failing = await asyncio.to_thread(visible_failures, merged)
        limits = {"background": job.background, "room": await room() > 1} if adaptive else {}
        decision["second_try"] = second_try(
            failing=failing, left=job.due_s + slo_s - clock(), slo_s=slo_s, **limits)
        if decision["second_try"] == "run":
            await start(SECOND_TRY, merged, failed_before=failing, note=(
                "Other agents did a part of this task already. These tests still fail: "
                f"{', '.join(sorted(failing)[:10])}. Repair only what is still wrong."))
        edits = sum(r.edits for r in results.values())
        return Result(0, edits=edits, ended="finish") if edits else None

    async def divide(parts: list[Part]) -> None:
        claims, board, merging = Claims(), {}, asyncio.Lock()
        running, queue = 0, set()
        behind = waiting_on(parts)
        waited = decision["waited_s"] = {}
        decision["board"] = []

        def post(entry: Posted) -> str:
            board[entry.part] = entry
            decision["board"].append(asdict(entry))
            return f"{entry.state}: {entry.report}"

        async def turn(number: int) -> None:
            """Wait until this part may start. The part that the most others
            wait for goes first, and one agent of the task always runs."""
            began = clock()
            queue.add(number)
            await asyncio.sleep(0.01)       # so that all ready parts are in the queue
            try:
                while True:
                    first = min(queue, key=lambda n: (-behind[n], n))
                    if number == first:
                        wide = 1 if job.background or not running else await room()
                        if running < wide:
                            return
                    await asyncio.sleep(POLL_S if running else 0.01)
            finally:
                queue.discard(number)
                waited[str(number)] = round(clock() - began, 2)

        async def spawn(spec, prompt, ctx, /, *, label, extra_tools, inbox) -> str:
            nonlocal running
            number = int(label.split(":", 1)[0].rsplit("-", 1)[1])
            part = parts[number]
            if adaptive:
                if any(not board[d].ok for d in part.after):
                    return post(Posted(number, "not_started", [], "a part it needs has failed"))
                await turn(number)
            running += 1
            try:
                return post(await one_part(number, part))
            finally:
                running -= 1

        async def one_part(number: int, part: Part) -> Posted:
            claims.builds_on[number] = set(part.after).union(
                *(claims.builds_on[d] for d in part.after if d in claims.builds_on))
            tree = work / f"agent-{number}"
            async with merging:             # nobody writes to it while it is copied
                await asyncio.to_thread(shutil.copytree, merged, tree)
            failed = await asyncio.to_thread(visible_failures, tree) if part.after else before
            result = await start(number, tree, claims=claims, failed_before=failed,
                                 note=part_note(number, parts, board))
            report = (result.answer or "").strip()
            files = sorted(f for f, owner in claims.owner.items() if owner == number)
            if not result.edits:
                return Posted(number, "no_change" if result.usable else "failed", [], report)
            if newly_broken(await asyncio.to_thread(visible_failures, tree), failed):
                return Posted(number, "broke_tests", files, report)
            async with merging:
                await asyncio.to_thread(copy_files, files, tree, merged)
            return Posted(number, "used", files, report)

        items = [WorkItem(f"part {i}", p.goal, "coder", p.after) for i, p in enumerate(parts, 1)]
        controller = SwarmController(
            SwarmPolicy(topology="graph", size=len(parts), max_concurrent=len(parts),
                        defer_timeout_s=slo_s),
            {"coder": AgentSpec(name="coder", description="one coding agent")}, spawn, _Granted())
        ctx = ToolContext(workspace=None, config=None, scratch=None)  # type: ignore[arg-type]
        try:
            await controller.run(task.title, items, ctx)
        finally:
            decision["file_conflicts"] = claims.refused

    try:
        best = await asyncio.wait_for(solve(), max(0.1, job.due_s + slo_s - clock()))
    except TimeoutError:
        pass
    else:
        for key, value in (await asyncio.to_thread(grade, task, merged, best, work)).items():
            setattr(out, key, value)
        out.finished_s = clock()
        out.in_slo = out.latency_s <= slo_s
    out.steps = sum(r.steps for r in results.values())
    emit({"kind": "task", "best": 0, "outcome": out.outcome, "decision": decision})
    if keep is None:
        await asyncio.to_thread(shutil.rmtree, work, True)
    return out
