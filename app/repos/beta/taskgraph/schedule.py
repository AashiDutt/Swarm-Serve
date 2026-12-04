"""Assign builds to a fixed number of workers.

Greedy list scheduling. A package becomes ready when every package it
depends on has finished; of the ready ones, the **longest** build starts
first, because starting a long build late is what makes a schedule drag.
Ties break on the name, so the schedule is deterministic.

`makespan` is when the last build finishes. The **critical path** is the
longest chain of dependencies by build time: the floor no number of workers
can get below. Reporting a makespan without it hides whether a slow schedule
wants more workers or a shorter chain.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from taskgraph.graph import Graph


class ScheduleError(ValueError):
    """A schedule that cannot be built."""


@dataclass(frozen=True)
class Slot:
    name: str
    worker: int
    start: float
    finish: float


@dataclass
class Schedule:
    slots: list[Slot] = field(default_factory=list)
    workers: int = 1

    @property
    def makespan(self) -> float:
        return max((s.finish for s in self.slots), default=0.0)

    def slot_of(self, name: str) -> Slot:
        for slot in self.slots:
            if slot.name == name:
                return slot
        raise ScheduleError(f"{name} is not in this schedule")

    def order(self) -> list[str]:
        return [s.name for s in sorted(self.slots, key=lambda s: (s.start, s.name))]

    def on_worker(self, worker: int) -> list[str]:
        return [s.name for s in sorted(self.slots, key=lambda s: s.start) if s.worker == worker]


def critical_path(graph: Graph, durations: dict[str, float]) -> tuple[list[str], float]:
    """The longest chain of dependencies by build time, and its length."""
    best: dict[str, tuple[list[str], float]] = {}

    def longest(node: str) -> tuple[list[str], float]:
        if node in best:
            return best[node]
        own = float(durations.get(node, 0.0))
        deps = graph.edges[node]
        if not deps:
            best[node] = ([node], own)
        else:
            path, length = max(
                (longest(d) for d in sorted(deps)), key=lambda pair: (pair[1], pair[0])
            )
            best[node] = (path + [node], length + own)
        return best[node]

    if not graph.edges:
        return [], 0.0
    paths = [longest(node) for node in graph.nodes]
    path, length = max(paths, key=lambda pair: (pair[1], pair[0]))
    return path, length


def schedule(graph: Graph, durations: dict[str, float], workers: int = 1) -> Schedule:
    """Schedule every package in `graph` across `workers` workers."""
    if workers < 1:
        raise ScheduleError("a schedule needs at least one worker")
    graph.levels()                       # raises on a cycle, with the cycle named

    finished: dict[str, float] = {}
    free_at = [0.0] * workers
    slots: list[Slot] = []
    remaining = set(graph.nodes)

    while remaining:
        ready = [
            name for name in sorted(remaining)
            if all(dep in finished for dep in graph.edges[name])
        ]
        if not ready:
            raise ScheduleError(f"nothing is ready but {len(remaining)} remain: {sorted(remaining)}")
        # The longest build of those ready goes first.
        ready.sort(key=lambda name: (-float(durations.get(name, 0.0)), name))
        name = ready[0]

        worker = min(range(workers), key=lambda w: (free_at[w], w))
        earliest = max(
            [free_at[worker]] + [finished[dep] for dep in graph.edges[name]], default=0.0
        )
        length = float(durations.get(name, 0.0))
        if length < 0:
            raise ScheduleError(f"{name} has a negative build time")
        slots.append(Slot(name, worker, earliest, earliest + length))
        free_at[worker] = earliest + length
        finished[name] = earliest + length
        remaining.discard(name)

    return Schedule(slots, workers)
