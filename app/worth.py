"""Which agent work is worth its GPU time.

The race in `run_job` gives a task to several agents and keeps one answer, so
most of what it computes is thrown away. This policy never starts a copy. An
agent starts only for work that nobody else does, and only when it can help:

1. A question, or a task that cannot be divided, gets ONE agent.
2. A manager reads the task once and lists its separate parts. Code checks the
   list. A bad list costs one short call, and the task gets one agent.
3. Each part gets one agent with a clean, short context. The load decides how
   many run at the same time, never how much work there is.
4. An agent that repeats the same call with the same result is stopped.
5. A part that breaks a passing test is not used.
6. A second try starts only when a visible test still fails, and only when
   there is time and the GPU has room. Nobody looks at a hidden test.

Every decision goes into the task's record, so a run can show what was done,
what was not done, and why.
"""

from __future__ import annotations

import asyncio
import json
import shutil
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

from app.harness.agent import MAX_STEPS, Agent, Call, Claims, Result, failing_tests, file_list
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

PLAN_RULES = """You divide work for coding agents in a Python repository. Call `plan` once.
- One part for each separate problem. Two agents must never need to change the same file.
- Changes that only work together are ONE part. If the whole task is one problem, give one part.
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
                               "files": {"type": "array", "items": {"type": "string"}}},
                "required": ["goal", "files"],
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


def check_plan(raw: object, known: set[str]) -> tuple[list[Part], str]:
    """(parts, what the plan was): divided | one_part | bad_plan.

    Parts that name the same file become one part. They would wait for each
    other or undo each other, so they are not separate work.
    """
    if not isinstance(raw, list) or not raw:
        return [], "bad_plan"
    groups: list[tuple[list[str], set[str]]] = []
    for item in raw:
        if not isinstance(item, dict) or not str(item.get("goal") or "").strip():
            return [], "bad_plan"
        names = item.get("files")
        files = {f for f in names if isinstance(f, str) and f in known} \
            if isinstance(names, list) else set()
        goals = [str(item["goal"]).strip()]
        apart = []
        for old_goals, old_files in groups:
            if old_files & files or old_goals == goals:
                goals = old_goals + [g for g in goals if g not in old_goals]
                files |= old_files
            else:
                apart.append((old_goals, old_files))
        groups = [*apart, (goals, files)]
    while len(groups) > MAX_PARTS:
        goals, files = groups.pop()
        groups[-1] = (groups[-1][0] + goals, groups[-1][1] | files)
    parts = [Part("; ".join(goals)[:600], tuple(sorted(files))) for goals, files in groups]
    return parts, "divided" if len(parts) > 1 else "one_part"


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

def copy_owned(claims: Claims, agent: int, source: Path, target: Path) -> None:
    for name, owner in claims.owner.items():
        if owner == agent:
            (target / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source / name, target / name)


def visible_failures(tree: Path) -> frozenset[str]:
    ok, out = run_pytest(tree / "tests", tree, every_failure=True)
    # A run that died before its summary is a failure without a name.
    return frozenset() if ok else failing_tests(out) or frozenset({"the test run"})


def second_try(
    *, failing: frozenset[str], background: bool, left: float, slo_s: float, room: bool,
) -> str:
    """`run`, or the reason there is no second try."""
    if not failing:
        return "tests_pass"
    if background:
        return "background"
    if left < TIME_FOR_A_RETRY * slo_s:
        return "no_time"
    return "run" if room else "no_room"


async def run_worth(
    job: Job, *, url: str, run_id: str, client: httpx.AsyncClient,
    record: Callable[[dict], None], clock: Callable[[], float], slo_s: float, seed: int,
    active: Callable[[int], None] = lambda change: None,
    emit: Callable[[dict], None] = lambda event: None, keep: Path | None = None,
) -> Outcome:
    task = job.task
    out = Outcome(job.index, job.swarm, task.id, task.family, job.background, job.due_s,
                  started_s=clock(), parts_total=max(1, len(task.parts)))
    work = keep or Path(tempfile.mkdtemp(prefix=f"job-{job.index}-"))
    results: dict[int, Result] = {}
    decision: dict = {"plan": "question", "parts": 1, "width": 1, "not_used": [],
                      "second_try": "question"}
    out.decision = decision

    def agent(kind: type[Agent], number: int, tree: Path, **more: object) -> Agent:
        return kind(task, tree, url, job.swarm, number, run_id, client, record, clock=clock,
                    background=job.background, emit=emit, seed=seed * 100 + number, **more)

    async def start(number: int, tree: Path, **more: object) -> Result:
        out.agents += 1
        active(1)
        try:
            result = await agent(Agent, number, tree, stop_when_stuck=True,
                                 failed_before=before, **more).run()
        finally:
            active(-1)
        results[number] = result
        out.agent_ends[str(number)] = result.ended
        return result

    before: frozenset[str] = frozenset()

    async def solve() -> tuple[Path, Result | None]:
        nonlocal before
        merged = await asyncio.to_thread(materialise, task, work / "merged")
        if task.family == "repo_qa":
            result = await start(0, merged, note="You work alone.")
            return merged, result if result.usable else None

        before = await asyncio.to_thread(failed_at_start, task, work)
        parts, decision["plan"] = await agent(Manager, MANAGER, merged).plan()
        load = await asyncio.to_thread(read_load, url)
        if len(parts) < 2:
            await start(0, merged, note="You work alone.",
                        max_steps=MAX_STEPS * max(1, len(task.parts)))
        else:
            width = 1 if job.background else min(len(parts), swarm_size(load))
            decision.update(parts=len(parts), width=width)
            await divide(parts, width, merged)

        failing = await asyncio.to_thread(visible_failures, merged)
        load = await asyncio.to_thread(read_load, url)
        decision["second_try"] = second_try(
            failing=failing, background=job.background, left=job.due_s + slo_s - clock(),
            slo_s=slo_s, room=swarm_size(load) > 1)
        if decision["second_try"] == "run":
            await start(SECOND_TRY, merged, note=(
                "Other agents did a part of this task already. These tests still fail: "
                f"{', '.join(sorted(failing)[:10])}. Repair only what is still wrong."))
        edits = sum(r.edits for r in results.values())
        return merged, Result(0, edits=edits, ended="finish") if edits else None

    async def divide(parts: list[Part], width: int, merged: Path) -> None:
        claims = Claims()
        trees: dict[int, Path] = {}

        async def spawn(spec, prompt, ctx, /, *, label, extra_tools, inbox) -> str:
            number = int(label.split(":", 1)[0].rsplit("-", 1)[1])
            trees[number] = await asyncio.to_thread(materialise, task, work / f"agent-{number}")
            result = await start(number, trees[number], claims=claims, note=prompt)
            return result.ended

        items = [WorkItem(f"part {i}", part_note(p), "coder") for i, p in enumerate(parts, 1)]
        controller = SwarmController(
            SwarmPolicy(topology="parallel", size=len(parts), max_concurrent=width,
                        defer_timeout_s=slo_s),
            {"coder": AgentSpec(name="coder", description="one coding agent")}, spawn, _Granted())
        ctx = ToolContext(workspace=None, config=None, scratch=None)  # type: ignore[arg-type]
        await controller.run(task.title, items, ctx)
        for number, result in sorted(results.items()):
            if not result.edits:
                continue
            broken = await asyncio.to_thread(visible_failures, trees[number]) - before
            if broken:
                decision["not_used"].append(number)
            else:
                copy_owned(claims, number, trees[number], merged)
        decision["file_conflicts"] = claims.refused

    try:
        merged, best = await asyncio.wait_for(solve(), max(0.1, job.due_s + slo_s - clock()))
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


def part_note(part: Part) -> str:
    where = f" Probably in: {', '.join(part.files)}." if part.files else ""
    return (f"Several agents share this task. Your part is ONLY this: {part.goal}.{where} "
            "Others do the rest, so tests of the other parts can still fail. "
            "Call `finish` when your part is done.")
