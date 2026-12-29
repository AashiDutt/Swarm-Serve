"""The experiment's workload: swarms of coding agents on tasks with hidden tests.

Every run gets the same tasks, in the same order, due at the same moments. A
task's clock starts when it is DUE, not when its swarm gets to it, so a slow
system cannot hide work by starting it late. A task counts only if the hidden
test passes, the repository's own suite still passes, and both within the SLO.
Refused, expired, wrong and unfinished tasks are all failures, in one
denominator that is fixed before the run.

    python -m app.workload --swarms 5 --out results/demo
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import shutil
import tempfile
import threading
import time
import urllib.request
import uuid
from collections import Counter
from collections.abc import Callable
from dataclasses import asdict, dataclass, field, replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import httpx

# The agents need no key. Point TinyHarness at an empty home, so that nothing
# in this process can open the user's own credentials.
os.environ["TINYHARNESS_HOME"] = tempfile.mkdtemp(prefix="tinyharness-empty-")

from tinyharness.subagents import AgentSpec  # noqa: E402
from tinyharness.tools.base import ToolContext  # noqa: E402

from app.harness.agent import MAX_STEPS, Agent, Result, failing_tests  # noqa: E402
from app.harness.policy import SwarmPolicy, WorkItem  # noqa: E402
from app.harness.swarm import SwarmController  # noqa: E402
from app.tasks.dataset import Task, grade_qa, load_splits, load_tasks, materialise, write_acceptance  # noqa: E402
from app.tasks.sandbox import isolation, run_pytest  # noqa: E402
from control.gateway.leases import Lease  # noqa: E402

AGENTS_PER_SWARM = 5


# --------------------------------------------------------------- swarm size

@dataclass(frozen=True)
class Load:
    queued: float
    #: Share of the KV pools that is already promised, 0 to 1.
    reserved: float


def read_load(url: str) -> Load | None:
    """Ask the gateway. None when it cannot say."""
    try:
        with urllib.request.urlopen(f"{url}/metrics", timeout=2) as resp:
            text = resp.read().decode()
    except OSError:
        return None
    total: Counter = Counter()
    for line in text.splitlines():
        if line.startswith("orch_") and "gpu-0" not in line and 'pool="decode"' not in line:
            name, _, value = line.rpartition(" ")
            total[name.split("{", 1)[0]] += float(value)
    capacity = total["orch_replica_kv_capacity_tokens"]
    held = total["orch_capacity_reserved_tokens"] + total["orch_capacity_inflight_tokens"]
    return Load(total["orch_gateway_queue_depth"], held / capacity if capacity else 0.0)


def swarm_size(load: Load | None) -> int:
    """More agents on a task raise its chance and cost memory and compute. So
    a swarm is wide when there is room and narrow when others are waiting."""
    if load is None or load.queued > 0 or load.reserved > 0.75:
        return 1
    if load.reserved > 0.5:
        return 2
    if load.reserved > 0.25:
        return 3
    return AGENTS_PER_SWARM


class _Granted:
    """The gateway owns the capacity decision. A second ledger in the client
    could only disagree with it."""

    def request(self, tokens: int) -> Lease:
        return Lease(uuid.uuid4().hex, "gateway", tokens, "admitted", float("inf"))

    def release(self, lease: Lease) -> None:
        return None


# ---------------------------------------------------------------- one task

@dataclass
class Job:
    index: int
    swarm: int
    task: Task
    due_s: float
    background: bool


@dataclass
class Outcome:
    job: int
    swarm: int
    task_id: str
    family: str
    background: bool
    due_s: float
    started_s: float | None = None
    finished_s: float | None = None
    agents: int = 0
    #: solved | wrong | no_answer | expired, or ungraded for a task from the UI
    outcome: str = "expired"
    in_slo: bool = False
    acceptance_passed: bool | None = None
    regression_passed: bool | None = None
    patch_applied: bool | None = None
    steps: int = 0
    agent_ends: dict = field(default_factory=dict)
    #: A wide task has several separate bugs. Every other task has one part.
    parts_total: int = 1
    parts_fixed: int = 0
    #: What the policy decided and why. See app/collaborate.py.
    decision: dict = field(default_factory=dict)

    @property
    def latency_s(self) -> float | None:
        return None if self.finished_s is None else self.finished_s - self.due_s


def grade(task: Task, tree: Path, best: Result | None, work: Path) -> dict:
    """The hidden test, then the repository's own tests from a clean copy."""
    if best is None:
        return {"outcome": "no_answer"}
    if task.family == "repo_qa":
        return {"outcome": "solved" if grade_qa(task, best.answer) else "wrong"}
    if not best.edits:
        return {"outcome": "no_answer", "patch_applied": False}
    # The tests the agent could see are replaced before they judge it.
    shutil.rmtree(tree / "tests", ignore_errors=True)
    if (task.repo_path / "tests").is_dir():
        shutil.copytree(task.repo_path / "tests", tree / "tests",
                        ignore=shutil.ignore_patterns("__pycache__"))
    if not (task.acceptance or task.parts):
        # A task typed into the UI has no hidden test. Its own suite is all
        # there is to go by, and that cannot show the task was solved.
        passed, _ = run_pytest(tree / "tests", tree)
        return {"outcome": "ungraded", "regression_passed": passed, "patch_applied": True}
    fixed = sum(run_pytest(write_acceptance(part, work / "hidden"), tree)[0]
                for part in task.parts or (task,))
    accepted = fixed == max(1, len(task.parts))
    regressed, _ = run_pytest(tree / "tests", tree)
    return {
        "outcome": "solved" if accepted and regressed else "wrong",
        "acceptance_passed": accepted, "regression_passed": regressed, "patch_applied": True,
        "parts_fixed": fixed,
    }


def failed_at_start(task: Task, work: Path) -> frozenset[str]:
    """The tests an agent can see that fail before anyone changes anything."""
    if task.family == "repo_qa":
        return frozenset()
    tree = materialise(task, work / "start")
    return failing_tests(run_pytest(tree / "tests", tree, every_failure=True)[1])


async def run_job(
    job: Job, *, url: str, run_id: str, size: int, client: httpx.AsyncClient,
    record: Callable[[dict], None], clock: Callable[[], float], slo_s: float,
    emit: Callable[[dict], None] = lambda event: None, keep: Path | None = None,
    seed: int | None = None,
) -> Outcome:
    """A swarm's race on one task: the first agent to finish with work ends it."""
    out = Outcome(job.index, job.swarm, job.task.id, job.task.family, job.background, job.due_s,
                  started_s=clock(), agents=size, parts_total=max(1, len(job.task.parts)))
    work = keep or Path(tempfile.mkdtemp(prefix=f"job-{job.index}-"))
    results: dict[int, Result] = {}
    order: list[int] = []
    # `seed` marks the second experiment. Its tasks show every failing test,
    # and a wide task gets more turns, whatever the policy.
    larger = {} if seed is None else {
        "failed_before": await asyncio.to_thread(failed_at_start, job.task, work),
        "max_steps": MAX_STEPS * max(1, len(job.task.parts)),
        "patient": job.background,
    }

    async def spawn(spec, prompt, ctx, /, *, label, extra_tools, inbox) -> str:
        number = 0 if size == 1 else int(label.split(":", 1)[0].rsplit("-", 1)[1])
        tree = await asyncio.to_thread(materialise, job.task, work / f"agent-{number}")
        agent = Agent(job.task, tree, url, job.swarm, number, run_id, client, record,
                      clock=clock, background=job.background, emit=emit,
                      seed=None if seed is None else seed * 100 + number, **larger)
        result = await agent.run()
        results[number] = result
        out.agent_ends[str(number)] = result.ended
        # "Finished" with nothing changed must not stop agents still at work.
        if result.usable and (result.edits or job.task.family == "repo_qa"):
            order.append(number)
            for other in controller.run_state.board.tasks:
                if other != label.split(":", 1)[0]:
                    controller.cancel(other, "another agent finished")
        return result.ended

    policy = SwarmPolicy(topology="single" if size == 1 else "parallel", size=size,
                         max_concurrent=size, defer_timeout_s=slo_s)
    controller = SwarmController(
        policy, {"coder": AgentSpec(name="coder", description="one coding agent")},
        spawn, _Granted(),
    )
    ctx = ToolContext(workspace=None, config=None, scratch=None)  # type: ignore[arg-type]
    left = job.due_s + slo_s - clock()
    try:
        await asyncio.wait_for(
            controller.run(job.task.title, [WorkItem(job.task.title, job.task.prompt, "coder")],
                           ctx),
            timeout=max(0.1, left),
        )
        timed_out = False
    except TimeoutError:
        timed_out = True
    best = order[0] if order else None
    if best is None and not timed_out:
        # Nobody called `finish`. Take work that at least passes the tests the
        # agents can see, and never the hidden ones.
        best = next((n for n, r in sorted(results.items()) if r.edits and r.tests_passed), None)
    out.steps = sum(r.steps for r in results.values())
    if not timed_out:
        verdict = await asyncio.to_thread(
            grade, job.task, work / f"agent-{best}", results.get(best), work)
        for key, value in verdict.items():
            setattr(out, key, value)
        out.finished_s = clock()
        out.in_slo = out.latency_s <= slo_s
    emit({"kind": "task", "best": best, **asdict(out)})
    if keep is None:
        await asyncio.to_thread(shutil.rmtree, work, True)
    return out


# ------------------------------------------------------------- the schedule

def schedule(
    tasks: list[Task], *, swarms: int, background: int, every_s: float, arrivals_s: float, seed: int
) -> list[Job]:
    """Who gets which task, and when. Depends on the seed and nothing else."""
    rng = random.Random(seed)
    pool = list(tasks)
    rng.shuffle(pool)
    jobs: list[Job] = []
    phases = [rng.random() * every_s for _ in range(swarms)]
    slots = sorted(
        (phase + k * every_s, swarm)
        for swarm, phase in enumerate(phases)
        for k in range(int(arrivals_s // every_s) + 1)
        if phase + k * every_s < arrivals_s
    )
    for i, (due, swarm) in enumerate(slots):
        jobs.append(Job(i, swarm, pool[i % len(pool)], round(due, 3), swarm >= swarms - background))
    return jobs


def fixed_list(tasks: list[Task], *, seed: int, background_every: int = 8) -> list[Job]:
    """Every task once. A free swarm takes the next one, and the run ends when
    all are done. So each policy gets exactly the same work, which the first
    experiment did not give: there, a faster run was handed more tasks."""
    pool = list(tasks)
    random.Random(seed).shuffle(pool)
    return [Job(i, -1, t, 0.0, i % background_every == background_every - 1)
            for i, t in enumerate(pool)]


def experiment_tasks(split: str = "") -> list[Task]:
    """All tasks but the pilot ones, which the trial uses to set the load."""
    pilot = set(load_splits()["pilot"])
    return [t for t in load_tasks() if (t.id in pilot) == (split == "pilot")]


class Stats:
    """What the application dashboard shows, as Prometheus text."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.count: Counter = Counter()
        self.active = 0

    def agents(self, change: int) -> None:
        self.active += change

    def add(self, name: str, n: float = 1, **labels: str) -> None:
        key = name + ("{" + ",".join(f'{k}="{v}"' for k, v in sorted(labels.items())) + "}"
                      if labels else "")
        with self.lock:
            self.count[key] += n

    def call(self, row: dict) -> None:
        self.add("swarm_calls_total", status=str(row["status"]))
        self.add("swarm_tokens_total", row["prompt_tokens"], kind="prompt")
        self.add("swarm_tokens_total", row["output_tokens"], kind="output")
        if row["parse_ok"] is not None:
            self.add("swarm_tool_calls_total", valid=str(row["parse_ok"]).lower())

    def render(self) -> str:
        with self.lock:
            lines = [f"{k} {v}" for k, v in sorted(self.count.items())]
        return "\n".join([f"swarm_active_agents {self.active}", *lines]) + "\n"

    def serve(self, port: int) -> ThreadingHTTPServer:
        stats = self

        class Page(BaseHTTPRequestHandler):
            def log_message(self, *args: object) -> None:
                return

            def do_GET(self) -> None:
                body = stats.render().encode()
                self.send_response(200)
                self.send_header("Content-Type", "text/plain; version=0.0.4")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        server = ThreadingHTTPServer(("127.0.0.1", port), Page)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        return server


async def run(
    *, url: str, out: Path, swarms: int = 5, background: int = 1, adaptive: bool = True,
    team: int = AGENTS_PER_SWARM,
    every_s: float = 45.0, arrivals_s: float = 300.0, slo_s: float = 120.0, seed: int = 7,
    split: str = "", metrics_port: int = 0, tasks: str = "first", mode: str = "race",
) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    run_id = uuid.uuid4().hex[:8]
    larger = tasks == "larger"
    if larger:
        from app.tasks.larger import load_larger

        # The trial (split "pilot") uses the same tasks in another order, and hands
        # out no new one after `arrivals_s`. A run does every task.
        jobs = fixed_list(load_larger(), seed=seed + 1000 if split else seed)
        if not split:
            arrivals_s = float("inf")
    else:
        jobs = schedule(experiment_tasks(split), swarms=swarms, background=background,
                        every_s=every_s, arrivals_s=arrivals_s, seed=seed)
    waiting = iter(jobs)
    stats = Stats()
    server = stats.serve(metrics_port) if metrics_port else None
    began = time.monotonic()
    clock = lambda: time.monotonic() - began  # noqa: E731
    outcomes: list[Outcome] = []
    limits = httpx.Limits(max_connections=None, max_keepalive_connections=0)

    with (out / "calls.jsonl").open("w") as calls, (out / "tasks.jsonl").open("w") as done:

        def record(row: dict) -> None:
            stats.call(row)
            calls.write(json.dumps(row) + "\n")
            calls.flush()

        def finished(result: Outcome) -> None:
            outcomes.append(result)
            good = result.outcome == "solved" and result.in_slo
            stats.add("swarm_tasks_total", outcome="solved_in_slo" if good else result.outcome)
            done.write(json.dumps(asdict(result)) + "\n")
            done.flush()

        async def swarm(number: int, client: httpx.AsyncClient) -> None:
            for job in waiting if larger else (j for j in jobs if j.swarm == number):
                await asyncio.sleep(max(0.0, job.due_s - clock()))
                if clock() >= arrivals_s:
                    break
                # A swarm works on one task at a time, so the clock of a task
                # starts when the swarm takes it. Counted from the planned
                # time, one slow task left the ones behind it 20 of their 120 s.
                job = replace(job, due_s=clock(), swarm=number)
                if mode != "race":
                    from app.collaborate import run_team_job

                    result = await run_team_job(job, adaptive=mode == "adaptive", url=url, run_id=run_id, client=client,
                                             record=record, clock=clock, slo_s=slo_s, seed=seed,
                                             active=stats.agents)
                    finished(result)
                    continue
                size = team
                if adaptive:
                    size = swarm_size(await asyncio.to_thread(read_load, url))
                stats.active += size
                try:
                    result = await run_job(job, url=url, run_id=run_id, size=size,
                                           client=client, record=record, clock=clock,
                                           slo_s=slo_s, seed=seed if larger else None)
                finally:
                    stats.active -= size
                finished(result)

        async with httpx.AsyncClient(limits=limits) as client:
            await asyncio.gather(*(swarm(n, client) for n in range(swarms)))

    if server:
        server.shutdown()
    solved = sum(o.outcome == "solved" and o.in_slo for o in outcomes)
    meta = {
        "run_id": run_id, "jobs": len(outcomes), "solved_in_slo": solved, "duration_s": clock(),
        "swarms": swarms, "background_swarms": background, "adaptive": adaptive,
        "team": team,
        "tasks": tasks, "mode": mode,
        "task_every_s": every_s, "arrivals_s": None if arrivals_s == float("inf") else arrivals_s, "slo_s": slo_s, "seed": seed,
        "split": split or ("all" if larger else "all but pilot"), "sandbox": isolation(),
    }
    (out / "workload.json").write_text(json.dumps(meta, indent=2) + "\n")
    return meta


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--url", default="http://127.0.0.1:8080")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--swarms", type=int, default=5)
    ap.add_argument("--background", type=int, default=1, help="how many swarms are batch work")
    ap.add_argument("--fixed", action="store_true", help="always five agents per task")
    ap.add_argument("--every", type=float, default=45.0, help="seconds between a swarm's tasks")
    ap.add_argument("--arrivals", type=float, default=300.0)
    ap.add_argument("--slo", type=float, default=120.0)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--split", default="", choices=("", "pilot"))
    ap.add_argument("--metrics-port", type=int, default=0)
    a = ap.parse_args(argv)
    meta = asyncio.run(run(
        url=a.url, out=a.out, swarms=a.swarms, background=a.background, adaptive=not a.fixed,
        every_s=a.every, arrivals_s=a.arrivals, slo_s=a.slo, seed=a.seed, split=a.split,
        metrics_port=a.metrics_port,
    ))
    print(f"{meta['solved_in_slo']} of {meta['jobs']} tasks solved within {meta['slo_s']:g}s "
          f"-> {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
