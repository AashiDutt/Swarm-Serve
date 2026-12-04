"""Token budgets with teeth.

TinyHarness's `UsageMeter` measures and nothing enforces: `record_usage`
(`agent/loop.py`) prices a call, adds it to the meter and writes the log.
A swarm that loops can spend without limit and the meter will report it
faithfully afterwards.

`ctx.usage` is a plain attribute on `ToolContext`, and every model call in the
session — subagents included, since they share the tool context — reaches
`ctx.usage.add(usage)`. So a subclass of `UsageMeter` is the one place that
sees every call, and needs no patch to TinyHarness.

**Enforcement is always on the next call.** `add` runs after a call has
completed, so the call that crosses a cap is paid for; what a budget can do
is refuse the one after it. Pre-flight checks (`would_exceed`) are how a
caller avoids starting work it cannot finish.

Dollars are deliberately not enforced here. A self-hosted gateway reports no
price, so `Usage.cost` is `None` for this project's own traffic and a dollar
cap would silently never fire. The GPU spend ceiling is enforced on instance
time by `cluster/scripts/budget_guard.sh`; this module enforces tokens.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from tinyharness.llm.usage import Usage, UsageMeter

#: Matches `app.guardrails.MAX_WORKFLOW_TOKENS`, which refuses a request at
#: the gateway once a workflow has spent this much. Kept in step so the two
#: gates do not disagree about what a workflow is allowed.
DEFAULT_WORKFLOW_TOKENS = 120_000


class BudgetExceeded(RuntimeError):
    """A hard ceiling was passed. The run stops."""

    def __init__(self, scope: str, spent: int, limit: int) -> None:
        super().__init__(
            f"{scope} budget exhausted: {spent:,} tokens spent against a hard "
            f"ceiling of {limit:,}"
        )
        self.scope = scope
        self.spent = spent
        self.limit = limit


@dataclass(frozen=True)
class Budget:
    """Two thresholds, because one is not enough.

    The soft cap stops *new* work: no further teammate spawns, and the
    gateway refuses the workflow's next request. Work already in flight
    finishes, which is why a hard ceiling exists above it — without one, a
    swarm that is already wide can overshoot the soft cap by the cost of
    every teammate still running.
    """

    workflow_tokens: int = DEFAULT_WORKFLOW_TOKENS
    session_tokens: int | None = None
    #: The hard ceiling, as a multiple of the soft cap.
    hard_multiple: float = 1.25

    def __post_init__(self) -> None:
        if self.workflow_tokens <= 0:
            raise ValueError("workflow_tokens must be positive")
        if self.session_tokens is not None and self.session_tokens <= 0:
            raise ValueError("session_tokens must be positive when set")
        if self.hard_multiple < 1.0:
            raise ValueError("hard_multiple must be at least 1.0")

    def hard(self, soft: int) -> int:
        return int(soft * self.hard_multiple)


@dataclass
class Spend:
    """What one scope has spent. Tokens, and cost where any was known."""

    usage: Usage = field(default_factory=Usage)
    calls: int = 0
    unpriced_calls: int = 0

    @property
    def tokens(self) -> int:
        return self.usage.tokens

    def add(self, usage: Usage) -> None:
        self.usage = self.usage + usage
        self.calls += 1
        if usage.cost is None:
            self.unpriced_calls += 1


class BudgetedUsageMeter(UsageMeter):
    """A `UsageMeter` that enforces, at the point every model call reaches.

    Substitute it for `ToolContext.usage` and nothing else changes: the
    session's own totals, cost accounting and context history behave exactly
    as before, because `super().add` still runs first.
    """

    def __init__(self, budget: Budget | None = None) -> None:
        super().__init__()
        self.budget = budget or Budget()
        self.workflow = Spend()
        self.workflow_label = ""
        self.refusals: list[dict[str, object]] = []

    # ---- scope -----------------------------------------------------------

    def start_workflow(self, label: str) -> None:
        """Begin a new workflow scope. The session total is never reset."""
        self.workflow = Spend()
        self.workflow_label = label

    # ---- the enforcement point ------------------------------------------

    def add(self, usage: Usage) -> None:
        super().add(usage)          # the session's own accounting, unchanged
        self.workflow.add(usage)
        scope, spent, soft = self._breached()
        if scope is None:
            return
        hard = self.budget.hard(soft)
        if spent >= hard:
            raise BudgetExceeded(scope, spent, hard)

    def _breached(self) -> tuple[str | None, int, int]:
        if self.workflow.tokens >= self.budget.workflow_tokens:
            return "workflow", self.workflow.tokens, self.budget.workflow_tokens
        session_cap = self.budget.session_tokens
        if session_cap is not None and self.total.tokens >= session_cap:
            return "session", self.total.tokens, session_cap
        return None, 0, 0

    # ---- what callers ask before starting work --------------------------

    @property
    def exhausted(self) -> bool:
        """True once a soft cap is reached: start no new work."""
        return self._breached()[0] is not None

    @property
    def exhausted_scope(self) -> str:
        return self._breached()[0] or ""

    def remaining(self, scope: str = "workflow") -> int:
        if scope == "workflow":
            return max(0, self.budget.workflow_tokens - self.workflow.tokens)
        if self.budget.session_tokens is None:
            return -1          # no session cap set; not the same as zero left
        return max(0, self.budget.session_tokens - self.total.tokens)

    def would_exceed(self, estimate: int, scope: str = "workflow") -> bool:
        """Whether work costing `estimate` tokens should be started at all."""
        left = self.remaining(scope)
        return left != -1 and estimate > left

    def refuse(self, what: str, estimate: int) -> dict[str, object]:
        """Record that work was not started for want of budget.

        A refusal is a result, not an error: the run reports what it did not
        do rather than appearing to have finished the whole task.
        """
        event = {
            "what": what,
            "scope": self.exhausted_scope or "workflow",
            "estimate_tokens": int(estimate),
            "remaining_tokens": self.remaining(),
            "workflow": self.workflow_label,
        }
        self.refusals.append(event)
        return event

    def snapshot(self) -> dict[str, object]:
        return {
            "workflow": self.workflow_label,
            "workflow_tokens": self.workflow.tokens,
            "workflow_cap": self.budget.workflow_tokens,
            "workflow_hard": self.budget.hard(self.budget.workflow_tokens),
            "session_tokens": self.total.tokens,
            "session_cap": self.budget.session_tokens,
            "calls": self.calls,
            "unpriced_calls": self.unpriced,
            "exhausted": self.exhausted,
            "refusals": len(self.refusals),
        }
