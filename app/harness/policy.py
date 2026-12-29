"""The swarm slice of the policy object.

Three counts are different things, and §7 of the plan keeps them apart in
every metric:

* **total agents** — how many teammates the board holds. Set by `topology`
  and `size`.
* **active agents** — how many are alive at one moment. Bounded by
  `max_concurrent`, which is TinyHarness's `AgentSlots` limit.
* **concurrent inference requests** — how many model calls are in flight.
  Only this drives KV and decode slots, and only this takes a capacity lease.

Today TinyHarness lets the **model** pick team size, from prose in the Team
tool description ("3-5 teammates suit most goals"). The optimizer cannot
search a dimension the model chooses turn by turn, so the choice moves here.
"""

from __future__ import annotations

from dataclasses import dataclass, field

#: Templates and the total agent counts each admits.
#:
#: `size` is the total number of teammates, never a concurrency figure and
#: never a tier mapping from task difficulty. The optimizer sets it.
TEMPLATES: dict[str, tuple[int, int]] = {
    "single": (1, 1),
    "solver_verifier": (2, 2),
    "hierarchical": (3, 5),
    "parallel": (2, 5),
    "graph": (2, 5),
}

MAX_SWARM = 5
#: The ceiling TinyHarness ships (`Config.max_parallel_agents`). A 5-agent cap
#: must reach both `AgentTool` and `TeamTool`, or this default quietly wins.
TINYHARNESS_DEFAULT_SLOTS = 20

VERIFICATION = ("off", "verify_once", "verify_and_retry")
CONTEXT_ORGANIZATION = ("conventional", "cache_aware")


class PolicyError(ValueError):
    """A policy that cannot be realised. Raised at construction, not at run time."""


@dataclass(frozen=True)
class SwarmPolicy:
    """One point in the optimizer's search space, as the swarm sees it."""

    topology: str = "single"
    size: int = 1
    max_concurrent: int = 2
    max_output_tokens: int = 512
    verification: str = "off"
    context_organization: str = "conventional"
    #: Longest a teammate may wait for capacity before its task fails. Finite
    #: on purpose: see the deadlock note in `swarm.SwarmController`.
    defer_timeout_s: float = 120.0
    version: str = "v1"

    def __post_init__(self) -> None:
        if self.topology not in TEMPLATES:
            raise PolicyError(
                f"unknown topology {self.topology!r}; have {', '.join(TEMPLATES)}"
            )
        lo, hi = TEMPLATES[self.topology]
        if not lo <= self.size <= hi:
            raise PolicyError(
                f"topology {self.topology!r} admits {lo}-{hi} agents, not {self.size}"
            )
        if self.size > MAX_SWARM:
            raise PolicyError(f"size {self.size} is above the {MAX_SWARM}-agent ceiling")
        if self.max_concurrent < 1:
            raise PolicyError("max_concurrent must be at least 1")
        if self.verification not in VERIFICATION:
            raise PolicyError(f"unknown verification {self.verification!r}")
        if self.context_organization not in CONTEXT_ORGANIZATION:
            raise PolicyError(f"unknown context_organization {self.context_organization!r}")
        if self.defer_timeout_s <= 0:
            raise PolicyError("defer_timeout_s must be positive and finite")

    @property
    def active_cap(self) -> int:
        """Agents alive at once. Never above the total, or slots sit idle."""
        return min(self.max_concurrent, self.size)


@dataclass
class WorkItem:
    """One unit of work the policy may hand to a teammate.

    The caller supplies the work; the policy decides how many teammates see
    it and in what shape. `agent` names a TinyHarness `AgentSpec`.
    """

    title: str
    prompt: str
    agent: str = "general-purpose"
    #: `graph` only: the positions of the items this one needs first.
    after: tuple[int, ...] = ()


@dataclass(frozen=True)
class PlannedTask:
    id: str
    title: str
    prompt: str
    agent: str
    depends_on: list[str] = field(default_factory=list)


def plan_tasks(policy: SwarmPolicy, goal: str, work: list[WorkItem]) -> list[PlannedTask]:
    """Expand a policy and a work list into a task DAG.

    The shapes, and the sizes each admits:

    * `single` — one teammate, no dependencies.
    * `solver_verifier` — `solve`, then `verify` on its result.
    * `parallel(n)` — n independent teammates. The report is the merge.
    * `graph(n)` — one teammate for each of n items, never a copy, each
      after the items it needs.
    * `hierarchical(n)` — `plan`, then n-2 workers on the plan, then
      `integrate` on all of them.

    Work items are reused cyclically when the size exceeds the list, so the
    optimizer can widen a swarm without the caller rewriting the work.
    """
    if not work:
        raise PolicyError("no work items to plan")

    def item(i: int) -> WorkItem:
        return work[i % len(work)]

    n = policy.size
    if policy.topology == "single":
        w = item(0)
        return [PlannedTask("solo", w.title, w.prompt, w.agent)]

    if policy.topology == "solver_verifier":
        w = item(0)
        return [
            PlannedTask("solve", w.title, w.prompt, w.agent),
            PlannedTask(
                "verify",
                f"verify: {w.title}",
                _verify_prompt(goal, w),
                w.agent,
                ["solve"],
            ),
        ]

    if policy.topology == "parallel":
        return [
            PlannedTask(f"work-{i}", item(i).title, item(i).prompt, item(i).agent)
            for i in range(n)
        ]

    if policy.topology == "graph":
        if len(work) != n:
            raise PolicyError(f"a graph of {n} needs {n} work items, not {len(work)}")
        return [
            PlannedTask(f"work-{i}", w.title, w.prompt, w.agent, [f"work-{d}" for d in w.after])
            for i, w in enumerate(work)
        ]

    # hierarchical
    workers = n - 2
    tasks = [PlannedTask("plan", f"plan: {goal}", _plan_prompt(goal, work), item(0).agent)]
    tasks += [
        PlannedTask(
            f"work-{i}", item(i).title, item(i).prompt, item(i).agent, ["plan"]
        )
        for i in range(workers)
    ]
    tasks.append(
        PlannedTask(
            "integrate",
            f"integrate: {goal}",
            _integrate_prompt(goal),
            item(0).agent,
            [f"work-{i}" for i in range(workers)],
        )
    )
    return tasks


def _verify_prompt(goal: str, w: WorkItem) -> str:
    return (
        f"Check the work done toward this goal: {goal}\n\n"
        f"The task was:\n{w.prompt}\n\n"
        "Its result is in the dependency result above. Run the checks that would "
        "catch a wrong answer and report what you found. Do not redo the work."
    )


def _plan_prompt(goal: str, work: list[WorkItem]) -> str:
    titles = "\n".join(f"- {w.title}" for w in work)
    return (
        f"Break this goal into the steps the team will take: {goal}\n\n"
        f"The work in hand:\n{titles}\n\n"
        "Deliver a short plan naming what each worker should produce."
    )


def _integrate_prompt(goal: str) -> str:
    return (
        f"Combine the workers' results into one answer to this goal: {goal}\n\n"
        "Their results are in the dependency results above. Reconcile any "
        "disagreement explicitly rather than picking one silently."
    )
