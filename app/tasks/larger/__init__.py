"""The second task set: larger code, and tasks that differ in their shape.

The first 60 tasks are one small job each, so more agents could only repeat
the same work. Here some tasks can be divided and some must not be, and the
true division is known. A policy is good when it finds which is which.

The first set, its splits and its manifest do not change.
"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

import yaml

from app.tasks.dataset import REPOS, Substitution, Task, TaskError, load_tasks

HERE = Path(__file__).resolve().parent
SHAPES = ("small", "coupled", "wide")


def load_parts() -> dict[str, Task]:
    """Every bug a task can hold, by id: the new ones and the first set's."""
    parts = {t.id: t for t in load_tasks() if t.breaks}
    for raw in yaml.safe_load((HERE / "parts.yaml").read_text(encoding="utf-8")):
        if raw["id"] in parts:
            raise TaskError(f"duplicate task id: {raw['id']}")
        parts[raw["id"]] = Task(
            id=raw["id"], repo=raw["repo"], family="local_bug", title=raw["title"],
            prompt=raw["prompt"].strip(), files=tuple(raw["files"]),
            breaks=tuple(Substitution(**b) for b in raw["breaks"]),
            acceptance=raw["acceptance"].strip(),
        )
    return parts


def wide(task_id: str, parts: Iterable[Task]) -> Task:
    """One task from separate bugs. Their files must not overlap: that is what
    makes the parts independent, and not only different."""
    parts = tuple(parts)
    files = [f for p in parts for f in p.broken_files]
    if len({p.repo for p in parts}) != 1:
        raise TaskError(f"{task_id}: its parts are in different repositories")
    if len(files) != len(set(files)):
        raise TaskError(f"{task_id}: two parts change the same file")
    listed = "\n".join(f"{i}. {p.prompt}" for i, p in enumerate(parts, 1))
    return Task(
        id=task_id, repo=parts[0].repo, family="wide", title=f"{len(parts)} bug reports",
        prompt=f"Fix all of these bug reports.\n{listed}",
        breaks=tuple(b for p in parts for b in p.breaks),
        files=tuple(files), parts=parts,
    )


def load_larger() -> list[Task]:
    """The second experiment's tasks, in the order of tasks.yaml."""
    parts = load_parts()
    shape = yaml.safe_load((HERE / "tasks.yaml").read_text(encoding="utf-8"))
    tasks = [parts[i] for kind in ("small", "coupled") for i in shape[kind]]
    return tasks + [wide(i, (parts[p] for p in ids)) for i, ids in shape["wide"].items()]


def shape_of(task: Task) -> str:
    if task.parts:
        return "wide"
    return "coupled" if len(task.broken_files) > 1 else "small"


def code_lines(repo: str) -> int:
    """Lines of Python in a repository, without its tests."""
    root = REPOS / repo
    return sum(
        len(p.read_text(encoding="utf-8").splitlines())
        for p in root.rglob("*.py") if p.relative_to(root).parts[0] != "tests"
    )
