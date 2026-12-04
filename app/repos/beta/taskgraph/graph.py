"""The dependency DAG of a resolution: cycles, order, and levels.

A **level** is a set of packages that can be built at the same time: level 0
depends on nothing, level n depends only on levels below n. A package sits at
one more than the deepest of its dependencies, not at one more than the
first one found — a package with a shallow dependency and a deep one belongs
below both.

A cycle is an error, and the error names the cycle. "A cycle was detected" in
a graph of forty packages is not a diagnosis.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from taskgraph.resolve import Resolution


class GraphError(ValueError):
    """A graph that cannot be ordered."""


@dataclass
class Graph:
    #: `name -> the names it depends on directly`
    edges: dict[str, set[str]] = field(default_factory=dict)

    @classmethod
    def from_resolution(cls, resolution: Resolution) -> Graph:
        edges = {
            name: {r.name for r in release.requires if r.name in resolution.chosen}
            for name, release in resolution.chosen.items()
        }
        return cls(edges)

    @classmethod
    def from_edges(cls, edges: dict[str, list[str]]) -> Graph:
        known = set(edges)
        for name, deps in edges.items():
            unknown = [d for d in deps if d not in known]
            if unknown:
                raise GraphError(f"{name} depends on unknown node(s): {', '.join(sorted(unknown))}")
        return cls({name: set(deps) for name, deps in edges.items()})

    @property
    def nodes(self) -> list[str]:
        return sorted(self.edges)

    def dependents_of(self, name: str) -> list[str]:
        """Everything that depends on `name`, directly."""
        if name not in self.edges:
            raise GraphError(f"no node {name!r}")
        return sorted(n for n, deps in self.edges.items() if name in deps)

    def find_cycle(self) -> list[str] | None:
        """One cycle, as the path around it, or None."""
        WHITE, GREY, BLACK = 0, 1, 2
        colour = dict.fromkeys(self.edges, WHITE)
        path: list[str] = []

        def walk(node: str) -> list[str] | None:
            colour[node] = GREY
            path.append(node)
            for nxt in sorted(self.edges[node]):
                if colour[nxt] == GREY:
                    return path[path.index(nxt):] + [nxt]
                if colour[nxt] == WHITE and (found := walk(nxt)) is not None:
                    return found
            path.pop()
            colour[node] = BLACK
            return None

        for node in self.nodes:
            if colour[node] == WHITE and (found := walk(node)) is not None:
                return found
        return None

    def levels(self) -> list[list[str]]:
        """Packages grouped into the rounds in which they can be built."""
        if (cycle := self.find_cycle()) is not None:
            raise GraphError(f"the dependencies form a cycle: {' -> '.join(cycle)}")

        depth: dict[str, int] = {}

        def depth_of(node: str) -> int:
            if node in depth:
                return depth[node]
            deps = self.edges[node]
            # One more than the DEEPEST dependency, not the first found.
            depth[node] = 0 if not deps else 1 + max(depth_of(d) for d in deps)
            return depth[node]

        for node in self.nodes:
            depth_of(node)

        out: list[list[str]] = [[] for _ in range(max(depth.values(), default=-1) + 1)]
        for node, d in depth.items():
            out[d].append(node)
        return [sorted(level) for level in out]

    def build_order(self) -> list[str]:
        """A flat order in which every package follows its dependencies."""
        return [node for level in self.levels() for node in level]
