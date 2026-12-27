"""Step 4: the scorer that never ran, the leaking key, and the ghosts."""

from __future__ import annotations

import pytest

from control.gateway.metrics import METRICS
from control.gateway.types import Snapshot, prefix_key, request_from_openai
from control.router import router as R
from control.router.kvbus import KVBus
from control.router.prefix_belief import over_capacity
from control.store.cache import get_store, reset_store


def _req(**kw):
    from control.gateway.types import Request

    base = dict(
        id="r1",
        arrival_t=0.0,
        priority=1,
        prompt_tokens=1_000,
        max_new_tokens=64,
        prefix_hash=None,
        timeout_s=30.0,
        tenant="lab",
    )
    base.update(kw)
    return Request(**base)


def _snap(pod: str, *, waiting: int, running: int) -> Snapshot:
    """A vLLM-shaped snapshot: in_flight and active are waiting + running."""
    active = waiting + running
    return Snapshot(
        pod_id=pod,
        age_s=0.0,
        kv_free_ratio=0.6,
        tokens_in_flight=active,
        active_requests=active,
        queue_depth=waiting,
        waiting=waiting,
        running=running,
        kv_capacity_tokens=80_000,
    )


# -------------------------------------------------- the scorer that was dead

def test_queue_depth_is_in_both_scorer_lists():
    assert R.score_queue_depth in R.PREFILL_SCORERS
    assert R.score_queue_depth in R.DECODE_SCORERS


def test_waiting_now_outweighs_running():
    """Eight queued and eight in flight used to score the same.

    A running request is being served. A waiting one is pure queue, so it
    should count twice.
    """
    router = R.Router([], [])
    req = _req()
    queued = router._score(_snap("a", waiting=8, running=0), req, R.PREFILL_SCORERS)
    busy = router._score(_snap("b", waiting=0, running=8), req, R.PREFILL_SCORERS)
    assert queued < busy


def test_the_same_pair_scored_equal_without_the_scorer():
    """Shows the old behaviour, so the fix is not mistaken for noise."""
    router = R.Router([], [])
    req = _req()
    old = [R.score_prefix_cache, R.score_token_load, R.score_kv_utilisation]
    assert router._score(_snap("a", waiting=8, running=0), req, old) == router._score(
        _snap("b", waiting=0, running=8), req, old
    )


def test_an_engine_that_reports_no_queue_is_skipped_not_scored_zero():
    snap = _snap("a", waiting=0, running=0)
    snap.queue_depth = None
    assert R.score_queue_depth(snap, _req()) is None


# ------------------------------------------------------ the namespaced key

SYSTEM = {"role": "system", "content": "You are a coding agent. " * 40}


def _payload(tenant: str, tail: str, **extra) -> dict:
    return dict(
        {
            "tenant": tenant,
            "messages": [SYSTEM, {"role": "user", "content": tail}],
        },
        **extra,
    )


def test_two_tenants_do_not_share_a_prefix_record():
    """The leak: agents of the same kind share a system prompt."""
    a = prefix_key(_payload("team-a", "fix the parser"), "team-a")
    b = prefix_key(_payload("team-b", "fix the parser"), "team-b")
    assert a != b


def test_the_key_says_whose_it_is():
    key = prefix_key(_payload("team-a", "x"), "team-a")
    assert key.startswith("team-a:")


def test_one_tenant_still_reuses_its_own_prefix():
    """Namespacing must not destroy the reuse the project depends on."""
    first = prefix_key(_payload("team-a", "fix the parser"), "team-a")
    second = prefix_key(_payload("team-a", "write the test"), "team-a")
    assert first == second


def test_prompts_differing_past_256_characters_no_longer_collide():
    shared = "x" * 400
    one = prefix_key(
        {"tenant": "t", "messages": [{"role": "system", "content": shared + "A"},
                                     {"role": "user", "content": "go"}]}, "t")
    two = prefix_key(
        {"tenant": "t", "messages": [{"role": "system", "content": shared + "B"},
                                     {"role": "user", "content": "go"}]}, "t")
    assert one != two


def test_different_tools_are_a_different_prefix():
    """A chat template renders tools ahead of the messages."""
    bare = prefix_key(_payload("t", "go"), "t")
    armed = prefix_key(
        _payload("t", "go", tools=[{"type": "function",
                                    "function": {"name": "read_file"}}]),
        "t",
    )
    assert bare != armed


def test_an_explicit_hash_is_namespaced_too():
    key = prefix_key({"tenant": "t", "prefix_hash": "abc123"}, "t")
    assert key == "t:abc123"


def test_the_door_applies_the_namespace():
    req = request_from_openai(_payload("team-a", "go"))
    assert req.prefix_hash.startswith("team-a:")


def test_no_messages_means_no_key():
    assert prefix_key({"tenant": "t"}, "t") is None


# ------------------------------------------------------------- the ghosts

def test_an_unmeasured_pool_drops_nothing():
    """Guessing a pool size and evicting against it is worse than not knowing."""
    assert over_capacity({"a": 10_000}, {"a": 1.0}, None) == []
    assert over_capacity({"a": 10_000}, {"a": 1.0}, 0) == []


def test_a_belief_inside_the_pool_is_left_alone():
    assert over_capacity({"a": 10, "b": 20}, {"a": 1.0, "b": 2.0}, 100) == []


def test_the_oldest_record_goes_first():
    dropped = over_capacity(
        {"old": 60, "new": 60}, {"old": 1.0, "new": 2.0}, 100
    )
    assert dropped == ["old"]


def test_it_drops_only_as_much_as_it_must():
    dropped = over_capacity(
        {"a": 40, "b": 40, "c": 40}, {"a": 1.0, "b": 2.0, "c": 3.0}, 100
    )
    assert dropped == ["a"]


def test_a_record_with_no_timestamp_is_treated_as_oldest():
    dropped = over_capacity({"stale": 60, "fresh": 60}, {"fresh": 5.0}, 100)
    assert dropped == ["stale"]


def test_the_bus_stops_believing_more_than_the_card_holds():
    METRICS.reset()
    bus = KVBus()
    for i in range(5):
        bus.record("w0", f"p{i}", 3_000, capacity_tokens=10_000, now=float(i))
    believed = sum(bus.prefixes_for("w0").values())
    assert believed <= 10_000
    assert METRICS.prefix_ghost_total > 0
    # The oldest went, the newest stayed.
    assert bus.cached("w0", "p4") == 3_000
    assert bus.cached("w0", "p0") == 0
    METRICS.reset()


def test_the_bus_without_a_capacity_keeps_growing():
    """Unbounded is still the behaviour when the pool was never measured."""
    METRICS.reset()
    bus = KVBus()
    for i in range(5):
        bus.record("w0", f"p{i}", 3_000, now=float(i))
    assert sum(bus.prefixes_for("w0").values()) == 15_000
    assert METRICS.prefix_ghost_total == 0
    METRICS.reset()


def test_the_store_bounds_its_belief_too():
    reset_store()
    METRICS.reset()
    store = get_store()
    for i in range(5):
        store.remember_prefix(
            "w0", f"p{i}", 3_000, capacity_tokens=10_000, now=float(i)
        )
    assert sum(store.prefix_map("w0").values()) <= 10_000
    assert METRICS.prefix_ghost_total > 0
    METRICS.reset()
    reset_store()


def test_the_ghost_counter_is_exported():
    METRICS.reset()
    METRICS.inc_prefix_ghost(3)
    assert "orch_prefix_ghost_total 3" in METRICS.render()
    METRICS.reset()


# ------------------------------------------- one worker, or two sets of them

def _pool(*ids):
    from control.router.pools import FakeWorker

    return [FakeWorker(i, kv_capacity=1_000_000) for i in ids]


def test_two_workers_on_one_card_are_not_a_disaggregated_pair():
    shared = _pool("a", "b")
    assert R.Router(shared, shared).colocated()
    assert R.Router(shared, list(reversed(shared))).colocated()


def test_two_separate_fleets_are():
    assert not R.Router(_pool("a", "b"), _pool("c", "d")).colocated()


def test_a_colocated_request_uses_one_worker_for_both_phases():
    """Picking each phase separately sent half of all requests to a warm on
    one worker and a generation on the other: the warm thrown away, the
    prompt prefilled twice. A dry run measured 56% extra engine calls."""
    shared = _pool("a", "b")
    router = R.Router(shared, shared)
    for i in range(20):
        handoff = router.place(_req(id=f"r{i}", prefix_hash=None))
        assert handoff.prefill is handoff.decode


def test_a_disaggregated_fleet_still_splits():
    """The split path is right when the pools really are different machines."""
    router = R.Router(_pool("p0"), _pool("d0"))
    handoff = router.place(_req())
    assert handoff.prefill.id == "p0"
    assert handoff.decode.id == "d0"


def test_a_forced_hop_still_splits():
    """force_phase means the caller is exercising the KV hop on purpose."""
    shared = _pool("a", "b")
    router = R.Router(shared, shared)
    seen = {
        (h.prefill.id, h.decode.id)
        for h in (router.place(_req(id=f"r{i}", force_phase=True)) for i in range(30))
    }
    assert any(p != d for p, d in seen)


# ------------------------------------------------- sticky, without the pin

def test_sticky_picks_the_least_loaded_holder_not_the_first_one():
    """It used to return the first match in pool order, which is a list
    index and not a decision. A dry run put 82% of requests on one of two
    engines with every tenant pinned to it."""
    from control.gateway.types import Snapshot

    router = R.Router([], [])
    busy = Snapshot(pod_id="a", age_s=0.0, prefix_tokens={"t:p": 1_000},
                    tokens_in_flight=4, waiting=4, running=0, kv_free_ratio=0.5)
    idle = Snapshot(pod_id="b", age_s=0.0, prefix_tokens={"t:p": 1_000},
                    tokens_in_flight=0, waiting=0, running=0, kv_free_ratio=0.9)
    workers = _pool("a", "b")
    eligible = [(workers[0], busy), (workers[1], idle)]
    assert router._sticky(eligible, _req(prefix_hash="t:p")).id == "b"


def test_affinity_still_beats_an_idle_worker_that_lacks_the_prefix():
    """Spreading load is not the goal; spreading it among HOLDERS is."""
    from control.gateway.types import Snapshot

    router = R.Router([], [])
    holder = Snapshot(pod_id="a", age_s=0.0, prefix_tokens={"t:p": 1_000},
                      tokens_in_flight=4, waiting=4, running=0, kv_free_ratio=0.5)
    stranger = Snapshot(pod_id="b", age_s=0.0, prefix_tokens={},
                        tokens_in_flight=0, waiting=0, running=0, kv_free_ratio=0.9)
    workers = _pool("a", "b")
    assert router._sticky(
        [(workers[0], holder), (workers[1], stranger)], _req(prefix_hash="t:p")
    ).id == "a"


def test_a_busy_holder_releases_the_pin():
    """Above tau the escape valve opens and the ordinary scorers decide."""
    from control.gateway.types import Snapshot

    router = R.Router([], [])
    swamped = Snapshot(pod_id="a", age_s=0.0, prefix_tokens={"t:p": 1_000},
                       tokens_in_flight=99, waiting=99, running=0, kv_free_ratio=0.2)
    workers = _pool("a")
    assert router._sticky([(workers[0], swamped)], _req(prefix_hash="t:p")) is None


# --------------------------------------------- the arms the experiment needs

def test_controls_off_never_refuses_and_never_queues(monkeypatch):
    """Until ORCH_CONTROLS existed there was no controls-off arm at all.

    should_shed, the deadline check and the seat queue had no switch, so
    every arm was a controls-on arm and the experiment had nothing to
    compare its result against.
    """
    import control.gateway.admission as A
    from control.router.pools import FakeWorker

    monkeypatch.setenv("ORCH_CONTROLS", "off")
    w = FakeWorker("w0", kv_capacity=1_000)        # tiny, so controls WOULD shed
    gw = A.Gateway(A.Router([w], [w]), tokens_per_min=1)
    req = _req(id="big", prompt_tokens=900, max_new_tokens=64)
    assert gw.controls == "off"
    # A 1 token/min bucket would refuse this instantly with controls on.
    assert gw.handle(req).status == 200


def test_controls_on_does_refuse_the_same_request(monkeypatch):
    """The companion to the test above: the arms must actually differ."""
    import control.gateway.admission as A
    from control.router.pools import FakeWorker

    monkeypatch.setenv("ORCH_CONTROLS", "on")
    w = FakeWorker("w0", kv_capacity=1_000)
    gw = A.Gateway(A.Router([w], [w]), tokens_per_min=1)
    assert gw.handle(_req(id="big", prompt_tokens=900, max_new_tokens=64)).status != 200


def test_an_unknown_controls_value_is_refused(monkeypatch):
    """A typo must not silently run a controls-on arm under another label."""
    import control.gateway.admission as A
    from control.router.pools import FakeWorker

    monkeypatch.setenv("ORCH_CONTROLS", "offf")
    w = FakeWorker("w0", kv_capacity=1_000)
    with pytest.raises(ValueError, match="ORCH_CONTROLS"):
        A.Gateway(A.Router([w], [w]))


def test_placement_is_round_robin_unless_controls_are_fully_on(monkeypatch):
    """Otherwise a win could come from placement or from admission, and the
    artefact would not say which."""
    monkeypatch.setenv("ORCH_CONTROLS", "admit")
    shared = _pool("a", "b")
    router = R.Router(shared, shared)
    picked = [router.place(_req(id=f"r{i}")).decode.id for i in range(6)]
    assert picked == ["a", "b", "a", "b", "a", "b"]


def test_over_model_len_is_refused_even_with_controls_off(monkeypatch):
    """Not a control. The engine refuses it too, so letting it through would
    measure the engine's error path rather than the absence of a plane."""
    import control.gateway.admission as A
    from control.router.pools import FakeWorker

    monkeypatch.setenv("ORCH_CONTROLS", "off")
    monkeypatch.setenv("ORCH_MAX_MODEL_LEN", "8192")
    w = FakeWorker("w0", kv_capacity=1_000_000)
    gw = A.Gateway(A.Router([w], [w]))
    resp = gw.handle(_req(id="long", prompt_tokens=8_000, max_new_tokens=512))
    assert resp.status == 400
    assert resp.reason == "over_model_len"
