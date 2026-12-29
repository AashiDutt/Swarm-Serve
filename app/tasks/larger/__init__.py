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
SHAPES = ("small", "coupled", "wide", "ordered")


def load_parts() -> dict[str, Task]:
    """Every part a task can hold, by id: the new ones and the first set's bugs."""
    parts = {t.id: t for t in load_tasks() if t.breaks}
    new = [raw for name in ("parts.yaml", "ordered.yaml")
           for raw in yaml.safe_load((HERE / name).read_text(encoding="utf-8"))]
    for raw in new:
        if raw["id"] in parts:
            raise TaskError(f"duplicate task id: {raw['id']}")
        parts[raw["id"]] = Task(
            id=raw["id"], repo=raw["repo"], family="local_bug", title=raw["title"],
            prompt=raw["prompt"].strip(), files=tuple(raw["files"]),
            breaks=tuple(Substitution(**b) for b in raw["breaks"]),
            acceptance=raw["acceptance"].strip(), after=tuple(raw.get("after", ())),
        )
    return parts


def divisible(task_id: str, parts: Iterable[Task]) -> Task:
    """One task from several parts. Their files must not overlap, so that two
    agents can never need to change the same file."""
    parts = tuple(parts)
    files = [f for p in parts for f in p.broken_files]
    if len({p.repo for p in parts}) != 1:
        raise TaskError(f"{task_id}: its parts are in different repositories")
    if len(files) != len(set(files)):
        raise TaskError(f"{task_id}: two parts change the same file")
    ids = [p.id for p in parts]
    for i, p in enumerate(parts):
        if not set(p.after) <= set(ids[:i]):
            raise TaskError(f"{task_id}: {p.id} needs a part that is not before it")
    ordered = any(p.after for p in parts)
    listed = "\n".join(f"{i}. {p.prompt}" for i, p in enumerate(parts, 1))
    return Task(
        id=task_id, repo=parts[0].repo, family="ordered" if ordered else "wide",
        title=f"{len(parts)} {'steps' if ordered else 'bug reports'}",
        prompt=("Make all of these changes. A later one can need an earlier one.\n" if ordered
                else "Fix all of these bug reports.\n") + listed,
        breaks=tuple(b for p in parts for b in p.breaks),
        files=tuple(files), parts=parts,
    )


def load_larger() -> list[Task]:
    """The second experiment's tasks, in the order of tasks.yaml."""
    parts = load_parts()
    shape = yaml.safe_load((HERE / "tasks.yaml").read_text(encoding="utf-8"))
    tasks = [parts[i] for kind in ("small", "coupled") for i in shape[kind]]
    return tasks + [divisible(i, (parts[p] for p in ids))
                    for kind in ("wide", "ordered") for i, ids in shape[kind].items()]


def shape_of(task: Task) -> str:
    if task.parts:
        return task.family
    return "coupled" if len(task.broken_files) > 1 else "small"


def code_lines(repo: str) -> int:
    """Lines of Python in a repository, without its tests."""
    root = REPOS / repo
    return sum(
        len(p.read_text(encoding="utf-8").splitlines())
        for p in root.rglob("*.py") if p.relative_to(root).parts[0] != "tests"
    )
