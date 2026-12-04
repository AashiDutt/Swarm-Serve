"""Check that every task in the dataset is a real task.

This is the script that makes the dataset trustworthy rather than merely
present. For each task it asserts the thing that would otherwise be assumed:

| family | checked |
|---|---|
| `repo_qa` | the recorded answer grades as correct, and a wrong one does not |
| `local_bug`, `multi_file_bug` | the break applies exactly once per file; **with** the break the acceptance test fails and the repository's own suite fails; **without** it both pass |
| `feature` | on the pristine repository the acceptance test **fails**, and the repository's own suite passes |

A feature whose acceptance test already passes is a free mark, and a bug
whose acceptance test passes unbroken measures nothing. Either would inflate
every number downstream, so both are errors here.

    python app/tasks/verify.py            # every task
    python app/tasks/verify.py alpha-bug  # ids containing this
"""

from __future__ import annotations

import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from app.tasks.dataset import (  # noqa: E402
    BUG_FAMILIES,
    Task,
    grade_qa,
    load_tasks,
    materialise,
    write_acceptance,
)

PASS, FAIL = "pass", "fail"


@dataclass
class Outcome:
    task: str
    problems: list[str]

    @property
    def ok(self) -> bool:
        return not self.problems


def _pytest(target: Path, worktree: Path) -> str:
    """Run pytest on `target` with `worktree` importable. pass or fail."""
    result = subprocess.run(
        [sys.executable, "-m", "pytest", str(target), "-q", "-p", "no:cacheprovider"],
        cwd=worktree,
        env={"PYTHONPATH": str(worktree), "PATH": "/usr/bin:/bin", "HOME": str(worktree)},
        capture_output=True,
        text=True,
    )
    return PASS if result.returncode == 0 else FAIL


def _check_bug(task: Task, tmp: Path) -> list[str]:
    problems = []
    hidden = write_acceptance(task, tmp / "hidden")

    broken = materialise(task, tmp / "broken")          # raises if a break is not unique
    if _pytest(hidden, broken) != FAIL:
        problems.append("the acceptance test passes with the bug in place")
    if _pytest(broken / "tests", broken) != FAIL:
        problems.append("the repository's own suite passes with the bug in place")

    clean = materialise(Task(**{**task.__dict__, "breaks": ()}), tmp / "clean")
    if _pytest(hidden, clean) != PASS:
        problems.append("the acceptance test fails on the pristine repository")
    if _pytest(clean / "tests", clean) != PASS:
        problems.append("the repository's own suite fails on the pristine repository")
    return problems


def _check_feature(task: Task, tmp: Path) -> list[str]:
    problems = []
    hidden = write_acceptance(task, tmp / "hidden")
    clean = materialise(task, tmp / "clean")
    if _pytest(hidden, clean) != FAIL:
        problems.append("the acceptance test already passes: the feature is not absent")
    if _pytest(clean / "tests", clean) != PASS:
        problems.append("the repository's own suite fails on the pristine repository")
    return problems


def _check_qa(task: Task) -> list[str]:
    problems = []
    if not grade_qa(task, task.answer):
        problems.append("the recorded answer does not grade as correct")
    if grade_qa(task, "definitely not the answer at all"):
        problems.append("a wrong answer grades as correct")
    return problems


def check(task: Task) -> Outcome:
    if task.family == "repo_qa":
        return Outcome(task.id, _check_qa(task))
    with tempfile.TemporaryDirectory(prefix=f"verify-{task.id}-") as raw:
        tmp = Path(raw)
        if task.family in BUG_FAMILIES:
            return Outcome(task.id, _check_bug(task, tmp))
        return Outcome(task.id, _check_feature(task, tmp))


def main(argv: list[str]) -> int:
    wanted = argv[1] if len(argv) > 1 else ""
    tasks = [t for t in load_tasks() if wanted in t.id]
    if not tasks:
        print(f"no task matches {wanted!r}")
        return 2

    bad = []
    for task in tasks:
        outcome = check(task)
        mark = "ok  " if outcome.ok else "BAD "
        print(f"{mark}{task.id:22} {task.family}")
        for problem in outcome.problems:
            print(f"      - {problem}")
        if not outcome.ok:
            bad.append(outcome)

    print(f"\n{len(tasks) - len(bad)}/{len(tasks)} tasks verified")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
