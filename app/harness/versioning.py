"""The versioned policy object, and the one line that puts it in the traces.

Two rules from the plan, and the reason for each:

**Do not version `Config`.** `Config` is TinyHarness's own loaded settings:
it carries the user's provider, API key, working directory and a hundred
fields this project never searches. Versioning it would make every policy
file a snapshot of somebody's machine, and a diff between two policies
unreadable. The policy is the versioned artifact; `Config` and
`SessionOptions` are what it *projects onto*.

**Projection is one-way and recorded.** `project` returns a
`SessionOptions`, and `apply_to_config` mutates a `Config` and returns the
list of fields it touched. Nothing reads a policy back out of a `Config`,
because a value there may have come from the user's TOML instead.

The trace envelope needs no new machinery. `agent/transcript.py` already
writes append-only JSONL with session, turn, step, agent and model-call
correlation, and `trace_scope` attaches fields to every record in an async
context. `policy_version` goes in there.
"""

from __future__ import annotations

import contextlib
import json
from collections.abc import Iterator
from dataclasses import asdict, dataclass, field, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

from app.harness.budget import Budget
from app.harness.policy import SwarmPolicy
from tinyharness.agent.transcript import trace_scope

#: Fields of `Config` a policy is allowed to set. Anything outside this list
#: belongs to the user, not the optimizer.
CONFIG_FIELDS = ("max_parallel_agents",)


@dataclass(frozen=True)
class HarnessPolicy:
    """One version of everything the optimizer may change.

    `version` is the identity of this object and appears in every trace
    record, so an outcome can always be attributed to the policy that
    produced it.
    """

    version: str = "v1"
    swarm: SwarmPolicy = field(default_factory=SwarmPolicy)
    budget: Budget = field(default_factory=Budget)
    #: The provider stanza the harness points at, from `pins.toml`.
    provider: str = "gateway"
    #: Sampling, pinned through the provider's `extra_body` deep-merge
    #: (`llm/client.py`) rather than by patching TinyHarness.
    sampling: dict[str, Any] = field(default_factory=lambda: {"temperature": 0.2, "top_p": 0.9, "seed": 0})
    max_steps: int = 200
    #: Why this version exists. Written by the optimizer, read by a human.
    rationale: str = ""

    def __post_init__(self) -> None:
        if not self.version:
            raise ValueError("a policy must have a version")
        if self.max_steps < 1:
            raise ValueError("max_steps must be at least 1")

    def bump(self, version: str, **changes: Any) -> HarnessPolicy:
        """A new version with some dimensions changed. The old one is intact."""
        return replace(self, version=version, **changes)

    # ---- projection ------------------------------------------------------

    def project(self, base: Any = None) -> Any:
        """A `SessionOptions` carrying this policy.

        `base` is copied rather than mutated, so a caller's options object is
        never changed behind its back.
        """
        from tinyharness.session import SessionOptions

        options = replace(base) if base is not None else SessionOptions()
        options.provider = self.provider
        options.max_steps = self.max_steps
        return options

    def apply_to_config(self, cfg: Any) -> dict[str, Any]:
        """Set the `Config` fields this policy owns. Returns what changed.

        `max_parallel_agents` is the one that matters and the one most easily
        missed: `AgentSlots` is built per tool from this value, so a swarm cap
        that does not reach here leaves TinyHarness's default of 20 in force
        for any tool built without the shared slots object.
        """
        changed: dict[str, Any] = {}
        want = {"max_parallel_agents": self.swarm.active_cap}
        for name in CONFIG_FIELDS:
            new = want[name]
            if getattr(cfg, name, None) != new:
                changed[name] = {"from": getattr(cfg, name, None), "to": new}
                setattr(cfg, name, new)
        return changed

    def extra_body(self) -> dict[str, Any]:
        """What the provider stanza should merge into every request."""
        return {**self.sampling, "max_tokens": self.swarm.max_output_tokens}

    # ---- the trace envelope ---------------------------------------------

    def trace_fields(self) -> dict[str, Any]:
        return {
            "policy_version": self.version,
            "topology": self.swarm.topology,
            "swarm_size": self.swarm.size,
            "max_concurrent": self.swarm.max_concurrent,
            "max_output_tokens": self.swarm.max_output_tokens,
            "verification": self.swarm.verification,
            "context_organization": self.swarm.context_organization,
        }

    @contextlib.contextmanager
    def traced(self) -> Iterator[None]:
        """Attach this policy to every trace record written inside.

        TinyHarness's own transcript does the writing; this only names the
        policy, so an outcome is never orphaned from the policy that caused
        it.
        """
        with trace_scope(**self.trace_fields()):
            yield

    # ---- on disk ---------------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "provider": self.provider,
            "max_steps": self.max_steps,
            "rationale": self.rationale,
            "swarm": asdict(self.swarm),
            "budget": asdict(self.budget),
            "sampling": dict(self.sampling),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> HarnessPolicy:
        return cls(
            version=data["version"],
            swarm=SwarmPolicy(**data.get("swarm", {})),
            budget=Budget(**data.get("budget", {})),
            provider=data.get("provider", "gateway"),
            sampling=dict(data.get("sampling", {})),
            max_steps=int(data.get("max_steps", 200)),
            rationale=data.get("rationale", ""),
        )

    def write(self, directory: Path) -> Path:
        path = Path(directory) / f"{self.version}.yaml"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(yaml.safe_dump(self.to_dict(), sort_keys=False), encoding="utf-8")
        return path

    @classmethod
    def read(cls, path: Path) -> HarnessPolicy:
        return cls.from_dict(yaml.safe_load(Path(path).read_text(encoding="utf-8")))


@dataclass(frozen=True)
class DecisionRecord:
    """Why a candidate was promoted or rejected.

    Written for **both** outcomes. A rejected candidate that leaves no record
    is indistinguishable from one that was never tried, and the plan's
    promotion rule is an engineering rule on a small sample, which only means
    anything if the rejections are visible too.
    """

    candidate: str
    incumbent: str
    dimension: str
    promoted: bool
    reason: str
    #: Paired per-task outcomes, the unit the promotion rule is applied to.
    paired: list[dict[str, Any]] = field(default_factory=list)
    n: int = 0
    repetitions: int = 0
    observed_difference: float | None = None
    ci95: tuple[float, float] | None = None
    #: The smallest difference this design could have detected. Stated
    #: because non-significance at this sample size is not equivalence.
    minimum_detectable_difference: float | None = None
    at: str = ""

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["at"] = self.at or datetime.now(UTC).isoformat(timespec="seconds")
        data["note"] = (
            "An engineering promotion rule on a small sample, not a test of "
            "equivalence. No equivalence is claimed."
        )
        return data

    def write(self, directory: Path) -> Path:
        stem = self.candidate if self.promoted else f"{self.incumbent}-rejected-{self.dimension}"
        path = Path(directory) / f"{stem}.decision.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")
        return path
