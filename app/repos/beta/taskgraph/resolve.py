"""Pick one version of every package, transitively.

The rule is **highest first**: of the versions that satisfy every constraint
gathered so far, take the newest. One version per package, because two
versions of one package in one build is not a thing this tool supports.

Constraints accumulate. If `app` wants `core>=1.2.0` and `tool` wants
`core<1.2.0`, there is no version of `core` that satisfies both, and the
error names **both requirers** rather than only the one that happened to
arrive second. An error that blames the last arrival sends the reader to the
wrong file.

Resolution is deterministic: requirements are visited in the order written,
so the same inputs always give the same answer and the same error.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from taskgraph.registry import Registry, Release, UnknownPackage
from taskgraph.spec import Constraint, Requirement


class ResolutionError(ValueError):
    """No set of versions satisfies the requirements."""


@dataclass
class Resolution:
    #: `name -> the chosen release`
    chosen: dict[str, Release] = field(default_factory=dict)
    #: `name -> [(requirer, constraint)]`, in the order they were gathered.
    demands: dict[str, list[tuple[str, Constraint]]] = field(default_factory=dict)

    @property
    def names(self) -> list[str]:
        return sorted(self.chosen)

    def version_of(self, name: str) -> str:
        return str(self.chosen[name].version)

    def requirers_of(self, name: str) -> list[str]:
        return [who for who, _c in self.demands.get(name, [])]


def _best(registry: Registry, name: str, constraints: list[tuple[str, Constraint]]) -> Release:
    try:
        candidates = registry.versions(name)
    except UnknownPackage as exc:
        who = ", ".join(w for w, _c in constraints) or "the root"
        raise ResolutionError(f"{name} is required by {who} but is not in the registry") from exc

    for release in candidates:                       # newest first
        if all(c.allows(release.version) for _w, c in constraints):
            return release

    wanted = ", ".join(f"{w} wants {c}" for w, c in constraints)
    have = ", ".join(str(r.version) for r in candidates)
    raise ResolutionError(f"no version of {name} satisfies all of: {wanted} (have {have})")


def resolve(registry: Registry, roots: list[Requirement]) -> Resolution:
    """Resolve `roots` and everything they need."""
    resolution = Resolution()
    queue: list[tuple[str, Requirement]] = [("the root", r) for r in roots]

    while queue:
        requirer, requirement = queue.pop(0)
        name = requirement.name
        gathered = resolution.demands.setdefault(name, [])
        if (requirer, requirement.constraint) not in gathered:
            gathered.append((requirer, requirement.constraint))

        already = resolution.chosen.get(name)
        if already is not None and requirement.constraint.allows(already.version):
            continue                                  # the choice still holds

        release = _best(registry, name, gathered)
        if already is not None and release.version == already.version:
            continue
        resolution.chosen[name] = release
        # Its requirements enter the queue, and so do the requirements of
        # anything that had already been resolved against the old choice.
        for nested in release.requires:
            queue.append((str(release), nested))

    return resolution
