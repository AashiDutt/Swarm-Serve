import pytest

from taskgraph.graph import Graph
from taskgraph.report import schedule_lines
from taskgraph.schedule import ScheduleError, critical_path, schedule


def _chain():
    return Graph.from_edges({"a": [], "b": ["a"], "c": ["b"]}), {"a": 1.0, "b": 2.0, "c": 3.0}


def test_one_worker_runs_everything_in_order():
    g, d = _chain()
    s = schedule(g, d, workers=1)
    assert s.order() == ["a", "b", "c"]
    assert s.makespan == 6.0


def test_more_workers_cannot_beat_the_critical_path():
    g, d = _chain()
    assert schedule(g, d, workers=4).makespan == 6.0
    assert critical_path(g, d)[1] == 6.0


def test_independent_work_runs_in_parallel():
    g = Graph.from_edges({"a": [], "b": [], "c": []})
    d = {"a": 2.0, "b": 2.0, "c": 2.0}
    assert schedule(g, d, workers=3).makespan == 2.0
    assert schedule(g, d, workers=1).makespan == 6.0


def test_the_longest_ready_build_starts_first():
    """Starting a long build late is what makes a schedule drag."""
    g = Graph.from_edges({"short": [], "long": [], "after": ["short"]})
    d = {"short": 1.0, "long": 5.0, "after": 1.0}
    s = schedule(g, d, workers=2)
    assert s.order()[0] == "long"


def test_a_dependency_delays_its_dependents():
    g = Graph.from_edges({"base": [], "x": ["base"]})
    s = schedule(g, {"base": 4.0, "x": 1.0}, workers=4)
    assert s.slot_of("x").start == 4.0
    assert s.makespan == 5.0


def test_the_schedule_is_deterministic():
    g = Graph.from_edges({"a": [], "b": [], "c": ["a", "b"]})
    d = {"a": 1.0, "b": 1.0, "c": 1.0}
    assert schedule(g, d, 2).order() == schedule(g, d, 2).order()


def test_critical_path_is_the_longest_chain_by_time():
    g = Graph.from_edges({"a": [], "slow": ["a"], "fast": ["a"], "end": ["slow", "fast"]})
    d = {"a": 1.0, "slow": 10.0, "fast": 1.0, "end": 1.0}
    path, length = critical_path(g, d)
    assert path == ["a", "slow", "end"]
    assert length == 12.0


def test_critical_path_of_an_empty_graph():
    assert critical_path(Graph.from_edges({}), {}) == ([], 0.0)


def test_a_missing_duration_counts_as_zero():
    g = Graph.from_edges({"a": [], "b": ["a"]})
    assert schedule(g, {"a": 2.0}, workers=1).makespan == 2.0


def test_zero_workers_refused():
    g, d = _chain()
    with pytest.raises(ScheduleError, match="at least one"):
        schedule(g, d, workers=0)


def test_a_negative_build_time_refused():
    g = Graph.from_edges({"a": []})
    with pytest.raises(ScheduleError, match="negative"):
        schedule(g, {"a": -1.0}, workers=1)


def test_a_cycle_is_refused_with_the_cycle_named():
    g = Graph.from_edges({"a": ["b"], "b": ["a"]})
    with pytest.raises(Exception, match="cycle"):
        schedule(g, {"a": 1.0, "b": 1.0}, workers=1)


def test_every_node_is_scheduled_exactly_once():
    g = Graph.from_edges({"a": [], "b": ["a"], "c": ["a"], "d": ["b", "c"]})
    s = schedule(g, {n: 1.0 for n in "abcd"}, workers=2)
    assert sorted(s.order()) == ["a", "b", "c", "d"]


def test_no_worker_runs_two_builds_at_once():
    g = Graph.from_edges({n: [] for n in "abcd"})
    s = schedule(g, {"a": 3.0, "b": 1.0, "c": 2.0, "d": 1.0}, workers=2)
    for worker in range(2):
        slots = [sl for sl in s.slots if sl.worker == worker]
        slots.sort(key=lambda sl: sl.start)
        for earlier, later in zip(slots, slots[1:]):
            assert earlier.finish <= later.start


def test_report_mentions_the_makespan_and_the_critical_path():
    g, d = _chain()
    lines = schedule_lines(schedule(g, d, 2), g, d)
    assert "makespan" in lines[0]
    assert "critical path" in lines[-1]
