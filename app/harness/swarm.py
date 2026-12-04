"""Policy-driven swarm control over TinyHarness's `run_team`.

What this adds to TinyHarness, and nothing more:

1. **The policy sets team size**, not the model. `run_team` takes a `Board`
   directly, so the board is built from `SwarmPolicy` and handed over. The
   model never names a team size.
2. **Deferral** — a teammate waits for a capacity lease before it spawns,
   instead of spawning on the strength of a snapshot that was true for it and
   wrong for the group.
3. **Cancellation** — one teammate can be stopped without taking the team
   with it.

Three notes where the obvious implementation is wrong, each found by reading
`run_team` rather than assumed:

*Deferral cannot be a task status.* Both ways of parking a teammate in the
scheduler loop are broken, and both were measured against `run_team` rather
than reasoned about:

* left in `"waiting"`, it is **dispatched again** on the loop's next pass,
  because that is precisely the status the loop starts work from. A board of
  three teammates with room for two leases spawned the third twice.
* given a new `"deferred"` status, its dependents are marked **`"skipped"`**:
  the loop skips a task whose dependencies are neither waiting nor running
  and none of which reached `"done"`. Measured on an `a -> b` board,
  parking `a` as `"deferred"` gave `{"a": "deferred", "b": "skipped"}`.

So deferral lives in the spawner, *after* dispatch, where the teammate is
already `"running"` from the scheduler's point of view and its dependents
correctly wait. The capacity state is kept beside the board, not in it.

*Per-teammate cancellation cannot cancel the scheduler's task.*
`asyncio.Task.exception()` re-raises `CancelledError`, so cancelling one of
`run_team`'s jobs escapes its `for job in finished` loop into its
`except asyncio.CancelledError` handler, which cancels every other teammate
and re-raises. Cancellation is therefore cooperative: the spawner owns an
inner future, cancels that, and returns a result instead of propagating.

*A deferred teammate holds a concurrency slot.* `run_team`'s `work()` takes
`slots.hold(wait=True)` **before** calling the spawner, so waiting for
capacity happens inside the slot. If every active slot is held by a deferred
teammate and none holds a lease, nothing frees until `defer_timeout_s`
expires. That is why the timeout is finite and required. The alternative —
acquiring capacity outside the slot — would mean reimplementing the
scheduler, which is not worth it.
"""

from __future__ import annotations

import asyncio
import contextlib
import time
from collections.abc import Awaitable, Callable, Iterable
from dataclasses import dataclass, field
from typing import Any, Protocol

from tinyharness.subagents import AgentSpec
from tinyharness.tools.agent import AgentSlots
from tinyharness.tools.base import Tool, ToolContext
from tinyharness.tools.team import Board, TaskState, report, run_team

from app.harness.budget import BudgetedUsageMeter
from app.harness.policy import PlannedTask, SwarmPolicy, WorkItem, plan_tasks
from app.harness.versioning import HarnessPolicy
from control.gateway.leases import DEFAULT_TTL_S, Denied, Lease
from control.store.cache import get_store

#: How often a deferred teammate asks again. Short enough that a freed lease
#: is taken promptly, long enough not to spin.
POLL_S = 0.05

#: Controller-side states. The board keeps its own ("waiting", "running",
#: "done", "failed", "skipped"); these say what the *capacity* layer did, and
#: `SwarmController.status_of` merges the two.
PENDING = "pending"
DEFERRED = "deferred"
SPAWNED = "spawned"
CANCELLED = "cancelled"
TIMED_OUT = "capacity_timeout"
#: Refused for want of budget. Distinct from DEFERRED on purpose: waiting
#: frees capacity, but nothing refills a budget, so there is nothing to wait
#: for and the teammate is never started.
BUDGET_REFUSED = "budget_refused"


class CapacityTimeout(RuntimeError):
    """A teammate waited out `defer_timeout_s` without ever getting a lease."""


class Capacity(Protocol):
    """Where a teammate gets permission to make inference calls.

    The gateway fills this in for real, choosing the worker. The controller
    deliberately does not: placement belongs to the router.
    """

    def request(self, tokens: int) -> Lease | Denied: ...

    def release(self, lease: Lease) -> None: ...


class StoreCapacity:
    """`Capacity` over the signal store, against one worker and one budget.

    Enough for the local harness and the `FakeWorker` dry runs. Real
    placement replaces it without the controller changing.
    """

    def __init__(
        self,
        worker_id: str,
        budget_tokens: int,
        ttl_s: float = DEFAULT_TTL_S,
        store: Any | None = None,
    ) -> None:
        self.worker_id = worker_id
        self.budget_tokens = int(budget_tokens)
        self.ttl_s = float(ttl_s)
        self._store = store

    @property
    def store(self) -> Any:
        return self._store if self._store is not None else get_store()

    def request(self, tokens: int) -> Lease | Denied:
        now = time.time()
        lease = self.store.reserve(
            self.worker_id, int(tokens), self.budget_tokens, self.ttl_s, now
        )
        if lease is None:
            held = sum(self.store.held_tokens(self.worker_id).values())
            return Denied(
                reason="no_headroom",
                worker_id=self.worker_id,
                shortfall=max(0, int(tokens) - (self.budget_tokens - held)),
            )
        return lease

    def release(self, lease: Lease) -> None:
        self.store.release_lease(lease.id, time.time())


@dataclass
class SwarmStats:
    """Counters the dashboard reads. Totals, not gauges."""

    spawned_total: int = 0
    deferred_total: int = 0
    deferral_seconds: float = 0.0
    cancelled_total: int = 0
    capacity_timeout_total: int = 0
    budget_refused_total: int = 0
    token_estimate_fallback_total: int = 0


@dataclass
class SwarmRun:
    """One team run, as the controller sees it."""

    policy: SwarmPolicy
    board: Board
    tasks: list[PlannedTask]
    capacity_state: dict[str, str] = field(default_factory=dict)
    leases: dict[str, Lease] = field(default_factory=dict)

    @property
    def total_agents(self) -> int:
        return len(self.tasks)

    def status_of(self, task_id: str) -> str:
        """The board's status, except where the capacity layer knows better.

        Cancellation always wins: the scheduler records a cancelled teammate
        as `"done"`, because the spawner returned a result rather than
        raising, and `"done"` is not the truth. Otherwise a settled board
        status wins, and while the board says `"running"` the capacity state
        is the more informative answer.
        """
        cap = self.capacity_state.get(task_id, PENDING)
        if cap in (CANCELLED, BUDGET_REFUSED):
            return cap
        board_status = self.board.tasks[task_id].status
        if board_status in ("done", "failed", "skipped"):
            return board_status
        if board_status == "running" and cap in (PENDING, DEFERRED, TIMED_OUT):
            return cap
        return board_status


class SwarmController:
    """Runs a team at a policy's size, with leases, deferral and cancellation.

    `slots` is shared on purpose: `AgentSlots` is constructed per tool, so a
    5-agent cap set here must be passed to `AgentTool` as well or
    TinyHarness's default of 20 quietly wins.
    """

    def __init__(
        self,
        policy: SwarmPolicy,
        agents: dict[str, AgentSpec],
        spawner: Callable[..., Awaitable[str]],
        capacity: Capacity,
        *,
        estimate_tokens: Callable[[str], int] | None = None,
        poll_s: float = POLL_S,
        stats: SwarmStats | None = None,
        budget: BudgetedUsageMeter | None = None,
        trace: HarnessPolicy | None = None,
    ) -> None:
        self.policy = policy
        self.agents = agents
        self.spawner = spawner
        self.capacity = capacity
        self.poll_s = poll_s
        self.stats = stats or SwarmStats()
        self.budget = budget
        # Names the policy in every trace record the run writes. TinyHarness's
        # transcript does the writing; this only says which policy caused it.
        self.trace = trace
        self.slots = AgentSlots(limit=policy.active_cap)
        self._estimate_tokens = estimate_tokens
        self._live: dict[str, asyncio.Future[str]] = {}
        self._cancelled: dict[str, str] = {}
        self.run_state: SwarmRun | None = None

    # ---- planning ---------------------------------------------------------

    def plan(self, goal: str, work: list[WorkItem], *, context: str = "", request: str = "") -> SwarmRun:
        planned = plan_tasks(self.policy, goal, work)
        for p in planned:
            if p.agent not in self.agents:
                raise KeyError(
                    f"task {p.id}: unknown agent {p.agent!r}; have {', '.join(self.agents)}"
                )
        board = Board(
            goal,
            {
                p.id: TaskState(p.id, p.title, p.prompt, p.agent, list(p.depends_on))
                for p in planned
            },
        )
        board.context = context.strip()
        board.request = request
        run = SwarmRun(self.policy, board, planned)
        run.capacity_state = {p.id: PENDING for p in planned}
        self.run_state = run
        return run

    # ---- running ----------------------------------------------------------

    async def run(
        self,
        goal: str,
        work: list[WorkItem],
        ctx: ToolContext,
        *,
        context: str = "",
        request: str = "",
    ) -> str:
        run = self.plan(goal, work, context=context, request=request)
        traced = self.trace.traced() if self.trace is not None else contextlib.nullcontext()
        try:
            with traced:
                await run_team(run.board, self.agents, self._spawn, ctx, slots=self.slots)
        finally:
            self._release_all(run)
        return report(run.board)

    def _spawn(
        self,
        spec: AgentSpec,
        prompt: str,
        ctx: ToolContext,
        /,
        *,
        label: str,
        extra_tools: Iterable[Tool[Any]],
        inbox: Callable[[], list[str]],
    ) -> Awaitable[str]:
        """The `TeammateSpawner` seam: lease, then spawn, then release."""
        return self._leased_spawn(
            task_id=label.split(":", 1)[0],
            spec=spec,
            prompt=prompt,
            ctx=ctx,
            label=label,
            extra_tools=extra_tools,
            inbox=inbox,
        )

    async def _leased_spawn(
        self,
        *,
        task_id: str,
        spec: AgentSpec,
        prompt: str,
        ctx: ToolContext,
        label: str,
        extra_tools: Iterable[Tool[Any]],
        inbox: Callable[[], list[str]],
    ) -> str:
        run = self.run_state
        if task_id in self._cancelled:
            return self._cancel_result(task_id)
        if (refusal := self._budget_refusal(task_id, prompt)) is not None:
            return refusal

        lease = await self._acquire(task_id, prompt)
        if run is not None:
            run.leases[task_id] = lease
            run.capacity_state[task_id] = SPAWNED
        self.stats.spawned_total += 1

        inner: asyncio.Future[str] = asyncio.ensure_future(
            self.spawner(
                spec,
                prompt,
                ctx,
                label=label,
                extra_tools=list(extra_tools),
                inbox=inbox,
            )
        )
        self._live[task_id] = inner
        try:
            return await inner
        except asyncio.CancelledError:
            if task_id in self._cancelled:
                # Cancelled by policy, not by the team being torn down. Swallow
                # it: re-raising would escape run_team's result loop through
                # Task.exception() and cancel every other teammate.
                return self._cancel_result(task_id)
            raise
        finally:
            self._live.pop(task_id, None)
            self._release(run, task_id)

    async def _acquire(self, task_id: str, prompt: str) -> Lease:
        run = self.run_state
        tokens = self.estimate_tokens(prompt)
        loop = asyncio.get_running_loop()
        deadline = loop.time() + self.policy.defer_timeout_s
        waited_from: float | None = None

        while True:
            grant = self.capacity.request(tokens)
            if isinstance(grant, Lease):
                if waited_from is not None:
                    self.stats.deferral_seconds += loop.time() - waited_from
                return grant

            if waited_from is None:
                waited_from = loop.time()
                self.stats.deferred_total += 1
                if run is not None:
                    run.capacity_state[task_id] = DEFERRED
            if loop.time() >= deadline:
                self.stats.deferral_seconds += loop.time() - waited_from
                self.stats.capacity_timeout_total += 1
                if run is not None:
                    run.capacity_state[task_id] = TIMED_OUT
                raise CapacityTimeout(
                    f"{task_id}: no capacity on {grant.worker_id or 'the fleet'} after "
                    f"{self.policy.defer_timeout_s:g}s (short {grant.shortfall} tokens)"
                )
            await asyncio.sleep(self.poll_s)

    def _budget_refusal(self, task_id: str, prompt: str) -> str | None:
        """Refuse a teammate the budget cannot pay for, before it spawns.

        Reported as a result rather than raised, so the run says what it did
        not do instead of looking as though it finished the whole task.
        """
        if self.budget is None:
            return None
        estimate = self.estimate_tokens(prompt)
        if not (self.budget.exhausted or self.budget.would_exceed(estimate)):
            return None
        event = self.budget.refuse(task_id, estimate)
        self.stats.budget_refused_total += 1
        if (run := self.run_state) is not None:
            run.capacity_state[task_id] = BUDGET_REFUSED
        return (
            f"not started: the {event['scope']} token budget has "
            f"{event['remaining_tokens']} left and this teammate needs about "
            f"{estimate}"
        )

    # ---- cancellation -----------------------------------------------------

    def cancel(self, task_id: str, reason: str = "cancelled by policy") -> bool:
        """Stop one teammate. The rest of the team runs on.

        Returns True if a live teammate was stopped. A teammate not yet
        spawned is marked so that it never spawns, which also returns True;
        a finished one returns False.
        """
        run = self.run_state
        if run is not None and task_id not in run.board.tasks:
            raise KeyError(f"no task {task_id!r}")
        if task_id in self._cancelled:
            return False

        live = self._live.get(task_id)
        if live is not None and live.done():
            return False
        self._cancelled[task_id] = reason
        self.stats.cancelled_total += 1
        if run is not None:
            run.capacity_state[task_id] = CANCELLED
        if live is not None:
            live.cancel()
        return True

    def _cancel_result(self, task_id: str) -> str:
        return f"cancelled: {self._cancelled.get(task_id, 'cancelled by policy')}"

    # ---- bookkeeping ------------------------------------------------------

    def estimate_tokens(self, prompt: str) -> int:
        """Tokens one teammate's turn will cost, prompt plus its output cap.

        A measured count is right; the character heuristic is a fallback and
        is counted as one, because every gate downstream rests on this number.
        """
        if self._estimate_tokens is not None:
            return int(self._estimate_tokens(prompt))
        self.stats.token_estimate_fallback_total += 1
        return len(prompt) // 4 + self.policy.max_output_tokens

    def _release(self, run: SwarmRun | None, task_id: str) -> None:
        if run is None:
            return
        lease = run.leases.pop(task_id, None)
        if lease is not None:
            self.capacity.release(lease)

    def _release_all(self, run: SwarmRun) -> None:
        for task_id in list(run.leases):
            self._release(run, task_id)

    def snapshot(self) -> dict[str, Any]:
        """Totals and the three distinct counts, for the dashboard."""
        run = self.run_state
        return {
            "policy_version": self.trace.version if self.trace else self.policy.version,
            "topology": self.policy.topology,
            "total_agents": run.total_agents if run else 0,
            "active_cap": self.policy.active_cap,
            "active_agents": self.slots.running,
            "concurrent_leases": len(run.leases) if run else 0,
            "states": {t: run.status_of(t) for t in run.board.tasks} if run else {},
            "spawned_total": self.stats.spawned_total,
            "deferred_total": self.stats.deferred_total,
            "deferral_seconds": round(self.stats.deferral_seconds, 4),
            "cancelled_total": self.stats.cancelled_total,
            "capacity_timeout_total": self.stats.capacity_timeout_total,
            "budget_refused_total": self.stats.budget_refused_total,
            "budget": self.budget.snapshot() if self.budget else None,
            "token_estimate_fallback_total": self.stats.token_estimate_fallback_total,
        }


def shared_slots(policy: SwarmPolicy) -> AgentSlots:
    """One `AgentSlots` to pass to every tool in a session.

    `AgentTool` and `TeamTool` each build their own by default, so a cap set
    on one leaves the other at TinyHarness's 20. Build it once, here, and
    hand the same object to both.
    """
    return AgentSlots(limit=policy.active_cap)
