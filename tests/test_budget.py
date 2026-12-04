"""Budget enforcement: the thing TinyHarness measures but does not stop.

`record_usage` prices a call, adds it to `ctx.usage` and logs it. Nothing
refuses the next one. These tests cover the subclass that does, and the one
honest limitation it cannot escape.
"""

from __future__ import annotations

import asyncio

import pytest

from app.guardrails import MAX_WORKFLOW_TOKENS
from app.harness.budget import (
    DEFAULT_WORKFLOW_TOKENS,
    Budget,
    BudgetedUsageMeter,
    BudgetExceeded,
)
from app.harness.policy import SwarmPolicy, WorkItem
from app.harness.swarm import BUDGET_REFUSED, StoreCapacity, SwarmController
from control.store.cache import MemoryStore
from tinyharness.llm.usage import Usage, UsageMeter
from tinyharness.subagents import AgentSpec
from tinyharness.tools.base import ToolContext

from test_swarm import WORK, FakeSpawner


def _usage(n: int) -> Usage:
    return Usage(input=n, output=0)


def _meter(**kw) -> BudgetedUsageMeter:
    return BudgetedUsageMeter(Budget(**kw))


# ---- it is still a UsageMeter -------------------------------------------

def test_it_measures_exactly_as_before() -> None:
    """Substituting it for `ctx.usage` must not change the session's own
    accounting: `record_usage` and the status line read these."""
    plain, budgeted = UsageMeter(), _meter(workflow_tokens=10_000)
    for n in (100, 250, 400):
        plain.add(_usage(n))
        budgeted.add(_usage(n))
    assert budgeted.total.tokens == plain.total.tokens == 750
    assert budgeted.calls == plain.calls == 3
    assert budgeted.contexts == plain.contexts
    assert budgeted.largest_context() == plain.largest_context() == 400


def test_the_two_workflow_caps_do_not_drift() -> None:
    """The gateway refuses a workflow's next request at this figure; the
    harness stops spawning at it. Two gates, one number."""
    assert DEFAULT_WORKFLOW_TOKENS == MAX_WORKFLOW_TOKENS


# ---- the soft cap stops new work ----------------------------------------

def test_the_soft_cap_is_reached_and_reported() -> None:
    m = _meter(workflow_tokens=1_000)
    m.start_workflow("task-7")
    assert not m.exhausted and m.remaining() == 1_000

    m.add(_usage(600))
    assert not m.exhausted and m.remaining() == 400
    assert m.would_exceed(500) and not m.would_exceed(400)

    m.add(_usage(400))
    assert m.exhausted and m.exhausted_scope == "workflow"
    assert m.remaining() == 0


def test_a_new_workflow_starts_fresh_but_the_session_total_does_not() -> None:
    m = _meter(workflow_tokens=1_000, session_tokens=5_000)
    m.start_workflow("one")
    m.add(_usage(900))
    m.start_workflow("two")
    assert m.remaining("workflow") == 1_000
    assert m.total.tokens == 900              # the session remembers
    assert m.remaining("session") == 4_100


def test_no_session_cap_is_not_the_same_as_no_budget_left() -> None:
    m = _meter(workflow_tokens=1_000)
    assert m.budget.session_tokens is None
    assert m.remaining("session") == -1
    assert not m.would_exceed(10**9, "session")


# ---- the hard ceiling stops the run -------------------------------------

def test_the_hard_ceiling_raises_where_the_soft_cap_only_flags() -> None:
    """Work in flight keeps spending after the soft cap, so a ceiling above
    it is what bounds the overshoot."""
    m = _meter(workflow_tokens=1_000, hard_multiple=1.25)
    m.add(_usage(1_000))
    assert m.exhausted                        # soft: flagged, not raised

    m.add(_usage(200))                        # 1,200 < 1,250: still only flagged
    with pytest.raises(BudgetExceeded) as caught:
        m.add(_usage(100))                    # 1,300 >= 1,250
    assert caught.value.scope == "workflow"
    assert caught.value.limit == 1_250
    assert caught.value.spent == 1_300


def test_the_session_ceiling_fires_too() -> None:
    m = _meter(workflow_tokens=10**9, session_tokens=1_000, hard_multiple=1.0)
    with pytest.raises(BudgetExceeded, match="session"):
        m.add(_usage(1_000))


def test_a_budget_cannot_refund_the_call_that_crossed_it() -> None:
    """The limitation, stated rather than hidden. `add` runs after a call
    completes, so the crossing call is paid for; enforcement lands on the
    next one."""
    m = _meter(workflow_tokens=100)
    with pytest.raises(BudgetExceeded):
        m.add(_usage(100_000))                # one enormous call
    # It raised, and the 100,000 tokens were still generated and billed. The
    # spend is recorded rather than discarded, because pretending otherwise
    # would understate what the run cost.
    assert m.workflow.tokens == 100_000
    assert m.total.tokens == 100_000
    assert m.exhausted
    # What a budget can actually do is refuse what comes next.
    assert m.would_exceed(1)


def test_an_unpriced_call_is_counted_as_unpriced() -> None:
    """Self-hosted traffic reports no price, which is why the dollar ceiling
    lives in budget_guard.sh and this module counts tokens."""
    m = _meter(workflow_tokens=10_000)
    m.add(Usage(input=10, output=5))                      # no cost
    m.add(Usage(input=10, output=5, cost=0.02))
    assert m.snapshot()["unpriced_calls"] == 1
    assert m.total.cost == pytest.approx(0.02)


def test_an_impossible_budget_is_refused_at_construction() -> None:
    with pytest.raises(ValueError):
        Budget(workflow_tokens=0)
    with pytest.raises(ValueError):
        Budget(session_tokens=0)
    with pytest.raises(ValueError):
        Budget(hard_multiple=0.9)


# ---- the swarm honours it ------------------------------------------------

@pytest.fixture()
def ctx() -> ToolContext:
    return ToolContext(workspace=None, config=None, scratch=None)  # type: ignore[arg-type]


@pytest.fixture()
def agents() -> dict[str, AgentSpec]:
    return {"general-purpose": AgentSpec(name="general-purpose", description="test agent")}


def test_a_teammate_the_budget_cannot_pay_for_is_never_spawned(ctx, agents) -> None:
    """And it is refused, not deferred: waiting frees capacity, but nothing
    refills a budget, so there is nothing to wait for."""
    spawner = FakeSpawner(delay_s=0.005)
    budget = _meter(workflow_tokens=250)
    budget.start_workflow("t")
    c = SwarmController(
        SwarmPolicy("parallel", size=3, max_concurrent=1, defer_timeout_s=0.5),
        agents,
        spawner,
        StoreCapacity("gpu-0", 10_000, store=MemoryStore()),
        estimate_tokens=lambda _p: 100,
        budget=budget,
    )
    # Each teammate reports its spend, as a real one would through record_usage.
    spawner.on_start["work-0"] = lambda: budget.add(_usage(100))
    spawner.on_start["work-1"] = lambda: budget.add(_usage(100))

    asyncio.run(c.run("g", WORK, ctx))

    assert spawner.calls == ["work-0", "work-1"]
    assert c.run_state.status_of("work-2") == BUDGET_REFUSED
    assert c.stats.budget_refused_total == 1
    assert c.stats.deferred_total == 0            # refused, not deferred
    assert budget.refusals[0]["what"] == "work-2"


def test_the_run_says_what_it_did_not_do(ctx, agents) -> None:
    spawner = FakeSpawner()
    budget = _meter(workflow_tokens=10)
    budget.start_workflow("t")
    c = SwarmController(
        SwarmPolicy("single", size=1),
        agents,
        spawner,
        StoreCapacity("gpu-0", 10_000, store=MemoryStore()),
        estimate_tokens=lambda _p: 5_000,
        budget=budget,
    )
    out = asyncio.run(c.run("g", [WorkItem("a", "do a")], ctx))
    assert spawner.calls == []
    assert "not started" in out and "budget" in out
    assert c.snapshot()["budget"]["refusals"] == 1


def test_without_a_budget_nothing_changes(ctx, agents) -> None:
    spawner = FakeSpawner()
    c = SwarmController(
        SwarmPolicy("parallel", size=2, max_concurrent=2),
        agents,
        spawner,
        StoreCapacity("gpu-0", 10_000, store=MemoryStore()),
        estimate_tokens=lambda _p: 100,
    )
    asyncio.run(c.run("g", WORK, ctx))
    assert sorted(spawner.calls) == ["work-0", "work-1"]
    assert c.snapshot()["budget"] is None
