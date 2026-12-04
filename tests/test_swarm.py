"""The swarm control surface: the policy sets the size, not the model.

Plus the two behaviours the plan asks for and TinyHarness does not have:
a teammate that waits for capacity instead of spawning on a stale snapshot,
and a teammate that can be stopped without taking the team with it.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field

import pytest

from app.harness.policy import (
    MAX_SWARM,
    TINYHARNESS_DEFAULT_SLOTS,
    PolicyError,
    SwarmPolicy,
    WorkItem,
    plan_tasks,
)
from app.harness.swarm import (
    CANCELLED,
    DEFERRED,
    CapacityTimeout,
    StoreCapacity,
    SwarmController,
    shared_slots,
)
from control.store.cache import MemoryStore
from tinyharness.subagents import AgentSpec
from tinyharness.tools.base import ToolContext

TOKENS = 100  # every teammate costs the same, so budgets are easy to read


@pytest.fixture()
def ctx() -> ToolContext:
    # run_team touches only ctx.scratch (and bails when it is None) and
    # passes ctx through to the spawner.
    return ToolContext(workspace=None, config=None, scratch=None)  # type: ignore[arg-type]


@pytest.fixture()
def agents() -> dict[str, AgentSpec]:
    return {"general-purpose": AgentSpec(name="general-purpose", description="test agent")}


WORK = [WorkItem("alpha", "do alpha"), WorkItem("beta", "do beta")]


@dataclass
class FakeSpawner:
    """Records every spawn and lets a test hold one teammate open."""

    delay_s: float = 0.0
    calls: list[str] = field(default_factory=list)
    started: dict[str, asyncio.Event] = field(default_factory=dict)
    hold: set[str] = field(default_factory=set)
    on_start: dict[str, object] = field(default_factory=dict)

    async def __call__(self, spec, prompt, ctx, /, *, label, extra_tools, inbox) -> str:
        task_id = label.split(":", 1)[0]
        self.calls.append(task_id)
        self.started.setdefault(task_id, asyncio.Event()).set()
        if (hook := self.on_start.get(task_id)) is not None:
            hook()  # type: ignore[operator]
        if task_id in self.hold:
            await asyncio.Event().wait()      # never returns; only a cancel ends it
        if self.delay_s:
            await asyncio.sleep(self.delay_s)
        return f"{task_id} done"

    def event(self, task_id: str) -> asyncio.Event:
        return self.started.setdefault(task_id, asyncio.Event())


def _controller(policy: SwarmPolicy, agents, spawner, budget_tokens: int) -> SwarmController:
    store = MemoryStore()
    return SwarmController(
        policy,
        agents,
        spawner,
        StoreCapacity("gpu-0", budget_tokens, ttl_s=30.0, store=store),
        estimate_tokens=lambda _p: TOKENS,
        poll_s=0.005,
    )


# ---- 1. the policy owns the size ----------------------------------------

def test_the_policy_sets_team_size_not_the_work_list() -> None:
    """Today TinyHarness tells the model '3-5 teammates suit most goals' and
    lets it decide. The optimizer cannot search a dimension the model picks
    per turn, so the size comes from the policy and nothing else."""
    wide = plan_tasks(SwarmPolicy("parallel", size=5), "g", WORK)       # 2 items
    narrow = plan_tasks(SwarmPolicy("parallel", size=2), "g", WORK * 4)  # 8 items
    assert len(wide) == 5
    assert len(narrow) == 2


def test_each_template_has_the_shape_it_claims() -> None:
    solo = plan_tasks(SwarmPolicy("single", size=1), "g", WORK)
    assert [t.id for t in solo] == ["solo"]
    assert solo[0].depends_on == []

    sv = plan_tasks(SwarmPolicy("solver_verifier", size=2), "g", WORK)
    assert [t.id for t in sv] == ["solve", "verify"]
    assert sv[1].depends_on == ["solve"]

    par = plan_tasks(SwarmPolicy("parallel", size=3), "g", WORK)
    assert all(t.depends_on == [] for t in par)

    hier = plan_tasks(SwarmPolicy("hierarchical", size=4), "g", WORK)
    assert [t.id for t in hier] == ["plan", "work-0", "work-1", "integrate"]
    assert hier[-1].depends_on == ["work-0", "work-1"]


def test_an_unrealisable_policy_fails_at_construction() -> None:
    with pytest.raises(PolicyError):
        SwarmPolicy("single", size=2)
    with pytest.raises(PolicyError):
        SwarmPolicy("parallel", size=MAX_SWARM + 1)
    with pytest.raises(PolicyError):
        SwarmPolicy("hierarchical", size=2)
    with pytest.raises(PolicyError):
        SwarmPolicy("nonsense", size=1)
    with pytest.raises(PolicyError):
        SwarmPolicy("single", size=1, defer_timeout_s=0)


def test_the_slot_cap_comes_from_the_policy_not_tinyharness() -> None:
    """`AgentSlots` is built per tool, so a cap set on one tool leaves the
    other at TinyHarness's default of 20. One object, handed to both."""
    policy = SwarmPolicy("parallel", size=5, max_concurrent=2)
    assert shared_slots(policy).limit == 2
    assert shared_slots(policy).limit < TINYHARNESS_DEFAULT_SLOTS
    # Active can never exceed total, or slots sit idle.
    assert SwarmPolicy("parallel", size=2, max_concurrent=5).active_cap == 2


def test_total_active_and_leased_are_three_different_counts(ctx, agents) -> None:
    policy = SwarmPolicy("parallel", size=5, max_concurrent=2)
    c = _controller(policy, agents, FakeSpawner(), budget_tokens=TOKENS)
    c.plan("g", WORK)
    snap = c.snapshot()
    assert snap["total_agents"] == 5
    assert snap["active_cap"] == 2
    assert snap["concurrent_leases"] == 0


# ---- 2. deferral ---------------------------------------------------------

def test_a_teammate_without_capacity_defers_instead_of_spawning(ctx, agents) -> None:
    """Three teammates, room for two leases. The third waits for one to free
    rather than spawning on a snapshot that was true when it read it."""
    spawner = FakeSpawner(delay_s=0.02)
    policy = SwarmPolicy("parallel", size=3, max_concurrent=3)
    c = _controller(policy, agents, spawner, budget_tokens=2 * TOKENS)

    asyncio.run(c.run("g", WORK, ctx))

    assert sorted(spawner.calls) == ["work-0", "work-1", "work-2"]
    assert c.stats.deferred_total >= 1
    assert c.stats.deferral_seconds > 0
    assert all(c.run_state.status_of(t) == "done" for t in c.run_state.board.tasks)
    # Every lease released; the budget is whole again.
    assert sum(c.capacity.store.held_tokens("gpu-0").values()) == 0


def test_deferral_never_exceeds_the_budget(ctx, agents) -> None:
    """The point of the lease: concurrent leases never pass the budget, even
    though all five teammates are ready at the same instant."""
    seen: list[int] = []
    spawner = FakeSpawner(delay_s=0.02)
    policy = SwarmPolicy("parallel", size=5, max_concurrent=5)
    c = _controller(policy, agents, spawner, budget_tokens=2 * TOKENS)

    async def watch() -> None:
        task = asyncio.ensure_future(c.run("g", WORK, ctx))
        while not task.done():
            seen.append(sum(c.capacity.store.held_tokens("gpu-0").values()))
            await asyncio.sleep(0.003)
        await task

    asyncio.run(watch())
    assert max(seen) <= 2 * TOKENS, seen
    assert len(spawner.calls) == 5


def test_a_deferred_teammate_does_not_skip_its_dependents(ctx, agents) -> None:
    """The failure parking a deferred teammate in the scheduler would cause.

    Measured, not assumed: on an `a -> b` board, parking `a` as `"deferred"`
    before dispatch gives `{"a": "deferred", "b": "skipped"}`, and leaving it
    `"waiting"` dispatches it twice. Deferral therefore happens in the
    spawner, after dispatch, where dependents still wait correctly.

    Four teammates, room for one lease, a DAG three levels deep: if deferral
    disturbed the DAG, something here would be skipped.
    """
    spawner = FakeSpawner(delay_s=0.01)
    policy = SwarmPolicy("hierarchical", size=4, max_concurrent=2)
    c = _controller(policy, agents, spawner, budget_tokens=TOKENS)  # room for one

    asyncio.run(c.run("g", WORK, ctx))

    states = {t: c.run_state.status_of(t) for t in c.run_state.board.tasks}
    assert states == {k: "done" for k in ("plan", "work-0", "work-1", "integrate")}, states
    assert "skipped" not in states.values()
    assert c.stats.deferred_total >= 1


def test_waiting_out_the_defer_timeout_fails_the_task_and_not_the_team(ctx, agents) -> None:
    """Capacity that can never be granted must not hang the run.

    `run_team` gives a failed task one more attempt (`MAX_ATTEMPTS = 2`), so
    a timeout is recorded twice before the task is marked failed. A second
    chance after a timeout is reasonable; an unbounded wait is not, which is
    why `defer_timeout_s` is finite and required.
    """
    spawner = FakeSpawner()
    policy = SwarmPolicy("single", size=1, defer_timeout_s=0.05)
    c = _controller(policy, agents, spawner, budget_tokens=TOKENS - 1)

    asyncio.run(c.run("g", WORK, ctx))

    assert spawner.calls == []                      # it never spawned
    assert c.run_state.status_of("solo") == "failed"
    assert "CapacityTimeout" in c.run_state.board.tasks["solo"].result
    assert c.stats.capacity_timeout_total == 2
    assert c.stats.spawned_total == 0


def test_capacity_timeout_names_the_shortfall(ctx, agents) -> None:
    policy = SwarmPolicy("single", size=1, defer_timeout_s=0.02)
    c = _controller(policy, agents, FakeSpawner(), budget_tokens=40)
    with pytest.raises(CapacityTimeout, match="short 60 tokens"):
        asyncio.run(c._acquire("solo", "prompt"))


# ---- 3. cancellation -----------------------------------------------------

def test_cancelling_one_teammate_leaves_the_team_running(ctx, agents) -> None:
    """Why this is cooperative rather than `job.cancel()`.

    `asyncio.Task.exception()` re-raises `CancelledError`, so cancelling one
    of `run_team`'s own jobs escapes its result loop into the handler that
    cancels every other teammate. The spawner owns an inner future instead
    and returns a result, which the scheduler can read.
    """
    spawner = FakeSpawner(delay_s=0.01)
    spawner.hold.add("work-1")
    policy = SwarmPolicy("parallel", size=3, max_concurrent=3)
    c = _controller(policy, agents, spawner, budget_tokens=3 * TOKENS)

    async def go() -> str:
        task = asyncio.ensure_future(c.run("g", WORK, ctx))
        await asyncio.wait_for(spawner.event("work-1").wait(), 2.0)
        assert c.cancel("work-1", "no longer needed") is True
        return await asyncio.wait_for(task, 2.0)

    out = asyncio.run(go())

    assert c.run_state.status_of("work-1") == CANCELLED
    assert c.run_state.status_of("work-0") == "done"
    assert c.run_state.status_of("work-2") == "done"
    assert "no longer needed" in out
    assert c.stats.cancelled_total == 1


def test_a_cancelled_teammate_is_not_retried(ctx, agents) -> None:
    """A deliberate cancel is not a failure, so `MAX_ATTEMPTS` must not give
    it a second life."""
    spawner = FakeSpawner()
    spawner.hold.add("work-1")
    policy = SwarmPolicy("parallel", size=2, max_concurrent=2)
    c = _controller(policy, agents, spawner, budget_tokens=2 * TOKENS)

    async def go() -> None:
        task = asyncio.ensure_future(c.run("g", WORK, ctx))
        await asyncio.wait_for(spawner.event("work-1").wait(), 2.0)
        c.cancel("work-1")
        await asyncio.wait_for(task, 2.0)

    asyncio.run(go())
    assert spawner.calls.count("work-1") == 1


def test_cancelling_releases_the_lease(ctx, agents) -> None:
    """Rule 4 of the lease contract, from the swarm's side: the capacity a
    cancelled teammate held becomes available, and the release is not
    repeated when the run tears down."""
    spawner = FakeSpawner()
    spawner.hold.add("work-1")
    policy = SwarmPolicy("parallel", size=2, max_concurrent=2)
    c = _controller(policy, agents, spawner, budget_tokens=2 * TOKENS)
    held: list[int] = []

    async def go() -> None:
        task = asyncio.ensure_future(c.run("g", WORK, ctx))
        await asyncio.wait_for(spawner.event("work-1").wait(), 2.0)
        held.append(sum(c.capacity.store.held_tokens("gpu-0").values()))
        c.cancel("work-1")
        await asyncio.wait_for(task, 2.0)

    asyncio.run(go())
    assert held[0] > 0                                           # it did hold capacity
    assert sum(c.capacity.store.held_tokens("gpu-0").values()) == 0
    assert c.run_state.leases == {}


def test_a_teammate_cancelled_before_it_spawns_never_spawns(ctx, agents) -> None:
    """Cancel reaches a teammate still waiting on its dependency."""
    spawner = FakeSpawner(delay_s=0.01)
    policy = SwarmPolicy("hierarchical", size=3, max_concurrent=2)
    c = _controller(policy, agents, spawner, budget_tokens=2 * TOKENS)
    # Cancel the integrator the moment the planner starts, long before the
    # integrator's dependencies are met.
    spawner.on_start["plan"] = lambda: c.cancel("integrate", "not wanted")

    asyncio.run(c.run("g", WORK, ctx))

    assert "integrate" not in spawner.calls
    assert c.run_state.status_of("integrate") == CANCELLED
    assert c.run_state.status_of("work-0") == "done"
    assert c.stats.spawned_total == 2            # plan and work-0 only


def test_cancel_is_reported_honestly_and_only_once(ctx, agents) -> None:
    spawner = FakeSpawner(delay_s=0.01)
    policy = SwarmPolicy("parallel", size=2, max_concurrent=2)
    c = _controller(policy, agents, spawner, budget_tokens=2 * TOKENS)
    c.plan("g", WORK)

    assert c.cancel("work-0") is True
    assert c.cancel("work-0") is False           # not counted twice
    assert c.stats.cancelled_total == 1
    with pytest.raises(KeyError):
        c.cancel("no-such-task")


# ---- 4. the estimate is a fallback, and says so --------------------------

def test_the_character_estimate_is_counted_as_a_fallback(agents) -> None:
    """Defect 5's lesson: every gate downstream rests on this number, so a
    guess must be visible as a guess."""
    policy = SwarmPolicy("single", size=1, max_output_tokens=512)
    c = SwarmController(
        policy, agents, FakeSpawner(), StoreCapacity("gpu-0", 10_000, store=MemoryStore())
    )
    assert c.estimate_tokens("x" * 400) == 100 + 512
    assert c.stats.token_estimate_fallback_total == 1

    measured = _controller(policy, agents, FakeSpawner(), budget_tokens=10_000)
    assert measured.estimate_tokens("x" * 400) == TOKENS
    assert measured.stats.token_estimate_fallback_total == 0


def test_the_snapshot_reports_deferral_while_it_is_happening(ctx, agents) -> None:
    spawner = FakeSpawner()
    spawner.hold.add("work-0")
    policy = SwarmPolicy("parallel", size=2, max_concurrent=2, defer_timeout_s=5.0)
    c = _controller(policy, agents, spawner, budget_tokens=TOKENS)
    states: list[str] = []

    async def go() -> None:
        task = asyncio.ensure_future(c.run("g", WORK, ctx))
        await asyncio.wait_for(spawner.event("work-0").wait(), 2.0)
        await asyncio.sleep(0.05)
        states.append(c.snapshot()["states"]["work-1"])
        c.cancel("work-0")
        c.cancel("work-1")
        await asyncio.wait_for(task, 2.0)

    asyncio.run(go())
    assert states == [DEFERRED]
