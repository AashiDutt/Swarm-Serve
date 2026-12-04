"""Render a resolution or a schedule as text."""

from __future__ import annotations

from taskgraph.graph import Graph
from taskgraph.resolve import Resolution
from taskgraph.schedule import Schedule, critical_path


def resolution_lines(resolution: Resolution) -> list[str]:
    lines = []
    for name in resolution.names:
        release = resolution.chosen[name]
        requirers = resolution.requirers_of(name)
        who = f"  (for {', '.join(requirers)})" if requirers else ""
        lines.append(f"{name} {release.version}{who}")
    return lines


def level_lines(graph: Graph) -> list[str]:
    return [
        f"level {i}: {', '.join(level)}"
        for i, level in enumerate(graph.levels())
    ]


def schedule_lines(schedule: Schedule, graph: Graph, durations: dict[str, float]) -> list[str]:
    path, length = critical_path(graph, durations)
    lines = [f"{schedule.workers} worker(s), makespan {schedule.makespan:g}s"]
    for slot in sorted(schedule.slots, key=lambda s: (s.start, s.name)):
        lines.append(f"  [{slot.worker}] {slot.start:g}-{slot.finish:g} {slot.name}")
    lines.append(f"critical path ({length:g}s): {' -> '.join(path)}")
    return lines
