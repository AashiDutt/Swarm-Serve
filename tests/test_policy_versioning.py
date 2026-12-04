"""The versioned policy, and the one line that names it in every trace.

The plan is explicit that `Config` must not be versioned. These tests pin
what that means in practice: the policy owns a named, short list of `Config`
fields, reports what it changed, and leaves everything else alone.
"""

from __future__ import annotations

import pytest
import yaml

from app.harness.budget import Budget
from app.harness.policy import PolicyError, SwarmPolicy
from app.harness.versioning import (
    CONFIG_FIELDS,
    DecisionRecord,
    HarnessPolicy,
)
from tinyharness.agent.transcript import _TRACE, trace_scope
from tinyharness.config import Config
from tinyharness.session import SessionOptions


def _policy(**kw) -> HarnessPolicy:
    return HarnessPolicy(**kw)


# ---- Config is projected onto, never versioned --------------------------

def test_the_policy_owns_a_short_named_list_of_config_fields() -> None:
    """`Config` carries the user's provider, key, working directory and a
    hundred fields the optimizer never searches. Versioning it would make a
    policy file a snapshot of somebody's machine."""
    assert CONFIG_FIELDS == ("max_parallel_agents",)
    assert "api_key" not in CONFIG_FIELDS
    assert "working_dir" not in CONFIG_FIELDS


def test_the_swarm_cap_reaches_config() -> None:
    """The caution the plan singles out. `AgentSlots` is built per tool from
    `Config.max_parallel_agents`, so a cap that stops short of here leaves
    TinyHarness's default of 20 in force for any tool built without the
    shared slots object."""
    cfg = Config()
    assert cfg.max_parallel_agents == 20

    p = _policy(swarm=SwarmPolicy("parallel", size=5, max_concurrent=3))
    changed = p.apply_to_config(cfg)

    assert cfg.max_parallel_agents == 3
    assert changed == {"max_parallel_agents": {"from": 20, "to": 3}}


def test_applying_the_same_policy_twice_changes_nothing_the_second_time() -> None:
    cfg = Config()
    p = _policy(swarm=SwarmPolicy("parallel", size=2, max_concurrent=2))
    assert p.apply_to_config(cfg)          # the first application changes it
    assert p.apply_to_config(cfg) == {}    # the second is a no-op, and says so


def test_everything_else_in_config_is_left_alone() -> None:
    cfg = Config()
    before = {k: v for k, v in cfg.__dict__.items() if k not in CONFIG_FIELDS}
    _policy(swarm=SwarmPolicy("parallel", size=4, max_concurrent=2)).apply_to_config(cfg)
    after = {k: v for k, v in cfg.__dict__.items() if k not in CONFIG_FIELDS}
    assert before == after


def test_projection_does_not_mutate_the_caller_s_options() -> None:
    base = SessionOptions(provider="anthropic", max_steps=12)
    out = _policy(provider="gateway", max_steps=50).project(base)

    assert out.provider == "gateway" and out.max_steps == 50
    assert base.provider == "anthropic" and base.max_steps == 12   # untouched
    assert out is not base


def test_sampling_is_pinned_through_extra_body_not_a_patch() -> None:
    """`llm/client.py` deep-merges a provider's `extra_body` into every
    request, so sampling is pinned without patching TinyHarness."""
    p = _policy(
        swarm=SwarmPolicy("single", size=1, max_output_tokens=1024),
        sampling={"temperature": 0.0, "seed": 7},
    )
    assert p.extra_body() == {"temperature": 0.0, "seed": 7, "max_tokens": 1024}


# ---- versions are immutable ---------------------------------------------

def test_a_bump_leaves_the_previous_version_intact() -> None:
    v1 = _policy(version="v1", swarm=SwarmPolicy("single", size=1))
    v2 = v1.bump("v2", swarm=SwarmPolicy("parallel", size=3))

    assert v1.version == "v1" and v1.swarm.topology == "single"
    assert v2.version == "v2" and v2.swarm.topology == "parallel"
    assert v1.swarm.size == 1          # the incumbent is not edited in place


def test_a_policy_without_a_version_is_refused() -> None:
    with pytest.raises(ValueError):
        _policy(version="")
    with pytest.raises(ValueError):
        _policy(max_steps=0)


# ---- the trace envelope -------------------------------------------------

def test_policy_version_reaches_the_trace_envelope() -> None:
    """No trace system is built. TinyHarness's transcript already correlates
    session, turn, step, agent and model call; this only names the policy, so
    an outcome is never orphaned from the policy that produced it."""
    p = _policy(version="v4", swarm=SwarmPolicy("parallel", size=3, max_concurrent=2))
    assert _TRACE.get() is None

    with p.traced():
        # _TRACE is what Transcript.write reads for every record it writes.
        fields = _TRACE.get()
        assert fields["policy_version"] == "v4"
        assert fields["topology"] == "parallel"
        assert fields["swarm_size"] == 3
        assert fields["max_output_tokens"] == 512

    assert _TRACE.get() is None            # the scope closed


def test_the_policy_scope_nests_inside_the_session_s_own_trace() -> None:
    """It must add to the envelope, not replace it: `X-Agent-ID` is the join
    key between agent-level and request-level traces."""
    with trace_scope(session_id="s1", agent_id="a1"):
        with _policy(version="v9").traced():
            fields = _TRACE.get()
            assert fields["session_id"] == "s1"
            assert fields["agent_id"] == "a1"
            assert fields["policy_version"] == "v9"


# ---- on disk ------------------------------------------------------------

def test_a_policy_round_trips_through_yaml(tmp_path) -> None:
    p = _policy(
        version="v3",
        swarm=SwarmPolicy("hierarchical", size=4, max_concurrent=2,
                          max_output_tokens=1024, verification="verify_once",
                          context_organization="cache_aware"),
        budget=Budget(workflow_tokens=90_000, session_tokens=400_000),
        rationale="round 2 swept verification",
    )
    path = p.write(tmp_path)
    assert path.name == "v3.yaml"

    back = HarnessPolicy.read(path)
    assert back == p
    assert back.swarm.verification == "verify_once"
    assert back.budget.workflow_tokens == 90_000
    assert back.rationale == "round 2 swept verification"


def test_a_policy_file_with_an_impossible_combination_fails_loudly(tmp_path) -> None:
    """A bad file must not load as a silently different policy."""
    path = tmp_path / "bad.yaml"
    path.write_text(yaml.safe_dump({
        "version": "vX",
        "swarm": {"topology": "single", "size": 4},     # single admits 1
    }), encoding="utf-8")
    with pytest.raises(PolicyError):
        HarnessPolicy.read(path)


# ---- decisions, both ways -----------------------------------------------

def test_a_rejection_is_recorded_as_fully_as_a_promotion(tmp_path) -> None:
    """A rejected candidate that leaves no record is indistinguishable from
    one that was never tried."""
    rejected = DecisionRecord(
        candidate="v3", incumbent="v2", dimension="verification",
        promoted=False, reason="tasks per GPU-hour improved 4%, under the 10% rule",
        paired=[{"task": "t1", "incumbent": 1, "candidate": 0}],
        n=12, repetitions=3, observed_difference=-0.083,
        ci95=(-0.33, 0.17), minimum_detectable_difference=0.28,
    )
    path = rejected.write(tmp_path)
    assert path.name == "v2-rejected-verification.decision.json"

    promoted = DecisionRecord(
        candidate="v4", incumbent="v3", dimension="topology",
        promoted=True, reason="18% more tasks per GPU-hour, quality unchanged",
        n=12, repetitions=3,
    )
    assert promoted.write(tmp_path).name == "v4.decision.json"


def test_every_decision_carries_the_sample_size_and_refuses_to_claim_equivalence(tmp_path) -> None:
    import json

    d = DecisionRecord(
        candidate="v3", incumbent="v2", dimension="max_output_tokens",
        promoted=False, reason="no improvement", n=12, repetitions=3,
        minimum_detectable_difference=0.28,
    )
    data = json.loads(d.write(tmp_path).read_text())

    assert data["n"] == 12 and data["repetitions"] == 3
    assert data["minimum_detectable_difference"] == 0.28
    assert "No equivalence is claimed" in data["note"]
    assert data["at"]                                   # stamped, not blank


# ---- end to end ---------------------------------------------------------

def test_a_teammate_s_work_is_traced_to_the_policy_that_caused_it() -> None:
    """Available is not the same as wired in. The fields must be live at the
    moment a teammate runs, which is when the model calls are made."""
    import asyncio

    from app.harness.swarm import StoreCapacity, SwarmController
    from control.store.cache import MemoryStore
    from tinyharness.subagents import AgentSpec
    from tinyharness.tools.base import ToolContext

    from test_swarm import WORK, FakeSpawner

    seen: list[dict] = []

    class Recording(FakeSpawner):
        async def __call__(self, spec, prompt, ctx, /, **kw):
            seen.append(dict(_TRACE.get() or {}))
            return await super().__call__(spec, prompt, ctx, **kw)

    hp = HarnessPolicy(version="v7", swarm=SwarmPolicy("parallel", size=2, max_concurrent=2))
    c = SwarmController(
        hp.swarm,
        {"general-purpose": AgentSpec(name="general-purpose", description="d")},
        Recording(),
        StoreCapacity("gpu-0", 10_000, store=MemoryStore()),
        estimate_tokens=lambda _p: 100,
        trace=hp,
    )
    asyncio.run(c.run("g", WORK, ToolContext(workspace=None, config=None, scratch=None)))

    assert len(seen) == 2
    assert all(f["policy_version"] == "v7" for f in seen), seen
    assert all(f["topology"] == "parallel" for f in seen)
    assert c.snapshot()["policy_version"] == "v7"
