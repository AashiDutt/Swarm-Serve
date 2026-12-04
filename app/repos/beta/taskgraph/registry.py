"""What versions exist, what each needs, and how long each takes to build."""

from __future__ import annotations

from dataclasses import dataclass, field

from taskgraph.spec import Requirement, Version, parse_requirement, parse_version


class UnknownPackage(KeyError):
    """A package the registry has never heard of."""


@dataclass(frozen=True)
class Release:
    name: str
    version: Version
    requires: tuple[Requirement, ...] = ()
    #: Seconds this release takes to build. Used by the scheduler.
    build_seconds: float = 1.0

    def __str__(self) -> str:
        return f"{self.name} {self.version}"


@dataclass
class Registry:
    releases: dict[str, list[Release]] = field(default_factory=dict)

    def add(
        self,
        name: str,
        version: str,
        requires: list[str] | None = None,
        build_seconds: float = 1.0,
    ) -> Release:
        release = Release(
            name,
            parse_version(version),
            tuple(parse_requirement(r) for r in (requires or [])),
            float(build_seconds),
        )
        self.releases.setdefault(name, []).append(release)
        return release

    def __contains__(self, name: object) -> bool:
        return name in self.releases

    def versions(self, name: str) -> list[Release]:
        """Every release of `name`, newest first."""
        if name not in self.releases:
            raise UnknownPackage(f"no package named {name!r}")
        return sorted(self.releases[name], key=lambda r: r.version, reverse=True)

    def get(self, name: str, version: Version) -> Release:
        for release in self.releases.get(name, []):
            if release.version == version:
                return release
        raise UnknownPackage(f"no {name} {version}")

    @classmethod
    def from_rows(cls, rows: list[tuple]) -> Registry:
        """Build from `(name, version, [requirements], build_seconds)` rows."""
        registry = cls()
        for row in rows:
            name, version = row[0], row[1]
            requires = list(row[2]) if len(row) > 2 and row[2] else []
            seconds = float(row[3]) if len(row) > 3 else 1.0
            registry.add(name, version, requires, seconds)
        return registry
