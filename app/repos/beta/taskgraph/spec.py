"""Versions, constraints, and the requirement strings that carry them.

A version is `major.minor.patch`, all three required. Ordering is by each
part in turn, numerically, so `1.10.0` is above `1.9.0` — which a string
comparison would get backwards.

Constraints:

    ==1.2.3   exactly that version
    !=1.2.3   anything else
    >=1.2.3   that version or above
    >1.2.3    strictly above
    <=1.2.3   that version or below
    <1.2.3    strictly below
    ^1.2.3    compatible: >=1.2.3 and <2.0.0 (the next major)
    ~1.2.3    approximate: >=1.2.3 and <1.3.0 (the next minor)
    *         anything

`^0.x.y` is special, and deliberately so: below 1.0.0 the minor part carries
breaking changes, so `^0.2.3` means `>=0.2.3, <0.3.0` rather than `<1.0.0`.
Treating it as `<1.0.0` would let a resolver pick a release that is free to
break everything.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import total_ordering

_VERSION = re.compile(r"^(\d+)\.(\d+)\.(\d+)$")
_REQUIREMENT = re.compile(r"^([A-Za-z][\w.-]*)\s*(.*)$")

OPERATORS = ("==", "!=", ">=", "<=", ">", "<", "^", "~")


class ConstraintError(ValueError):
    """A version, constraint or requirement that cannot be parsed."""


@total_ordering
@dataclass(frozen=True)
class Version:
    major: int
    minor: int
    patch: int

    def __str__(self) -> str:
        return f"{self.major}.{self.minor}.{self.patch}"

    @property
    def parts(self) -> tuple[int, int, int]:
        return (self.major, self.minor, self.patch)

    def __lt__(self, other: object) -> bool:
        if not isinstance(other, Version):
            return NotImplemented
        return self.parts < other.parts

    def next_major(self) -> Version:
        return Version(self.major + 1, 0, 0)

    def next_minor(self) -> Version:
        return Version(self.major, self.minor + 1, 0)


def parse_version(text: str) -> Version:
    match = _VERSION.match(text.strip())
    if match is None:
        raise ConstraintError(f"{text!r} is not a version like 1.2.3")
    return Version(*(int(part) for part in match.groups()))


@dataclass(frozen=True)
class Constraint:
    """A predicate over versions, kept as its parts so it can be explained."""

    operator: str
    version: Version | None = None

    def __str__(self) -> str:
        if self.operator == "*":
            return "*"
        return f"{self.operator}{self.version}"

    def allows(self, version: Version) -> bool:
        if self.operator == "*":
            return True
        assert self.version is not None
        if self.operator == "==":
            return version == self.version
        if self.operator == "!=":
            return version != self.version
        if self.operator == ">=":
            return version >= self.version
        if self.operator == ">":
            return version > self.version
        if self.operator == "<=":
            return version <= self.version
        if self.operator == "<":
            return version < self.version
        if self.operator == "^":
            # Below 1.0.0 the minor part carries breaking changes.
            upper = (
                self.version.next_minor()
                if self.version.major == 0
                else self.version.next_major()
            )
            return self.version <= version < upper
        if self.operator == "~":
            return self.version <= version < self.version.next_minor()
        raise ConstraintError(f"unknown operator {self.operator!r}")


def parse_constraint(text: str) -> Constraint:
    stripped = text.strip()
    if stripped in ("", "*"):
        return Constraint("*")
    for operator in OPERATORS:
        if stripped.startswith(operator):
            return Constraint(operator, parse_version(stripped[len(operator):]))
    # A bare version means exactly that version.
    return Constraint("==", parse_version(stripped))


def satisfies(version: Version, constraint: Constraint) -> bool:
    return constraint.allows(version)


@dataclass(frozen=True)
class Requirement:
    name: str
    constraint: Constraint

    def __str__(self) -> str:
        return f"{self.name}{self.constraint}" if str(self.constraint) != "*" else self.name


def parse_requirement(text: str) -> Requirement:
    match = _REQUIREMENT.match(text.strip())
    if match is None:
        raise ConstraintError(f"{text!r} is not a requirement like 'core>=1.2.3'")
    name, rest = match.groups()
    return Requirement(name, parse_constraint(rest))
