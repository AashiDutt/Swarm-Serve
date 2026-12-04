"""Running one task: set it up, let something attempt it, judge the result.

Judging is the whole point, and it has two halves, both required by the
plan: the hidden acceptance test must pass **and** the repository's own
suite must still pass. A fix that satisfies the acceptance test by breaking
something else is not a fix, and a runner that only checked the first half
would score it as one.

The attempt is injected. That keeps the runner testable without a model and
gives two solvers worth having:

* `NoSolver` changes nothing. Every coding task must fail, which is the
  floor every later number is measured against.
* `OracleSolver` reverses a bug task's substitutions. Every bug task must
  pass, which is what proves the **runner** works rather than the agent.
  It cannot do feature tasks -- there is nothing to reverse -- and says so
  rather than pretending.

Neither is an agent. A real run passes a solver that drives the harness.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

from app.tasks.dataset import (
    BUG_FAMILIES,
    Task,
    grade_qa,
    materialise,
    write_acceptance,
)

#: A suite that hangs is a failed task, not a stuck run.
SUITE_TIMEOUT_S = 300.0


@dataclass
class Outcome:
    task_id: str
    family: str
    solved: bool
    seconds: float
    #: None where a check does not apply to this family.
    acceptance_passed: bool | None = None
    regression_passed: bool | None = None
    answer_correct: bool | None = None
    notes: list[str] = field(default_factory=list)
    error: str | None = None

    def to_dict(self) -> dict:
        return {
            "task_id": self.task_id,
            "family": self.family,
            "solved": self.solved,
            "seconds": round(self.seconds, 3),
            "acceptance_passed": self.acceptance_passed,
            "regression_passed": self.regression_passed,
            "answer_correct": self.answer_correct,
            "notes": list(self.notes),
            "error": self.error,
        }


class Solver(Protocol):
    name: str

    def attempt(self, task: Task, worktree: Path) -> None:
        """Edit `worktree` in place. May do nothing."""

    def answer(self, task: Task) -> object:
        """The reply to a repo_qa task."""


class NoSolver:
    """Changes nothing. The floor."""

    name = "none"

    def attempt(self, task: Task, worktree: Path) -> None:
        return None

    def answer(self, task: Task) -> object:
        return ""


class OracleSolver:
    """Reverses a bug task's substitutions. Tests the runner, not an agent."""

    name = "oracle"

    def attempt(self, task: Task, worktree: Path) -> None:
        if task.family not in BUG_FAMILIES:
            return None                      # nothing to reverse
        for sub in task.breaks:
            path = worktree / sub.file
            text = path.read_text(encoding="utf-8")
            if sub.new not in text:
                raise RuntimeError(
                    f"{task.id}: cannot reverse {sub.file}; the broken text is absent"
                )
            path.write_text(text.replace(sub.new, sub.old, 1), encoding="utf-8")

    def answer(self, task: Task) -> object:
        return task.answer


def _run_pytest(target: Path, worktree: Path) -> tuple[bool, str]:
    try:
        result = subprocess.run(
            [sys.executable, "-m", "pytest", str(target), "-q", "-p", "no:cacheprovider"],
            cwd=worktree,
            env={"PYTHONPATH": str(worktree), "PATH": "/usr/bin:/bin", "HOME": str(worktree)},
            capture_output=True,
            text=True,
            timeout=SUITE_TIMEOUT_S,
        )
    except subprocess.TimeoutExpired:
        return False, f"timed out after {SUITE_TIMEOUT_S:g}s"
    tail = (result.stdout or result.stderr).strip().splitlines()
    return result.returncode == 0, tail[-1] if tail else ""


def run_task(task: Task, solver: Solver, workdir: Path | None = None) -> Outcome:
    """Set the task up, let `solver` attempt it, and judge what came back."""
    started = time.monotonic()

    if task.family == "repo_qa":
        given = solver.answer(task)
        correct = grade_qa(task, given)
        return Outcome(
            task.id, task.family, solved=correct,
            seconds=time.monotonic() - started, answer_correct=correct,
            notes=[f"graded by exact match on a {task.answer_kind}"],
        )

    temporary = workdir is None
    root = Path(workdir) if workdir else Path(tempfile.mkdtemp(prefix=f"task-{task.id}-"))
    try:
        worktree = materialise(task, root / "repo")
        hidden = write_acceptance(task, root / "hidden")

        notes: list[str] = []
        try:
            solver.attempt(task, worktree)
        except Exception as exc:                 # a solver that blows up is a failure
            return Outcome(
                task.id, task.family, solved=False, seconds=time.monotonic() - started,
                error=f"{type(exc).__name__}: {exc}",
                notes=[f"solver {solver.name} raised"],
            )

        acceptance_ok, acceptance_tail = _run_pytest(hidden, worktree)
        regression_ok, regression_tail = _run_pytest(worktree / "tests", worktree)
        notes.append(f"acceptance: {acceptance_tail}")
        notes.append(f"regression: {regression_tail}")
        if acceptance_ok and not regression_ok:
            notes.append(
                "the acceptance test passed but the repository's own suite broke, "
                "so this is not a fix"
            )

        return Outcome(
            task.id, task.family,
            solved=acceptance_ok and regression_ok,
            seconds=time.monotonic() - started,
            acceptance_passed=acceptance_ok,
            regression_passed=regression_ok,
            notes=notes,
        )
    finally:
        if temporary:
            shutil.rmtree(root, ignore_errors=True)
