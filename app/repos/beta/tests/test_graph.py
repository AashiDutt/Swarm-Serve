import pytest

from taskgraph.graph import Graph, GraphError
from taskgraph.resolve import resolve
from taskgraph.spec import parse_requirement as req


def test_levels_of_a_chain():
    g = Graph.from_edges({"a": [], "b": ["a"], "c": ["b"]})
    assert g.levels() == [["a"], ["b"], ["c"]]


def test_independent_nodes_share_a_level():
    g = Graph.from_edges({"a": [], "b": [], "c": ["a", "b"]})
    assert g.levels() == [["a", "b"], ["c"]]


def test_a_node_sits_below_its_deepest_dependency():
    """`d` depends on a shallow node and a deep one, so it belongs below
    both -- not at one more than the first dependency found."""
    g = Graph.from_edges({"a": [], "b": ["a"], "c": ["b"], "d": ["a", "c"]})
    assert g.levels() == [["a"], ["b"], ["c"], ["d"]]


def test_build_order_follows_dependencies():
    g = Graph.from_edges({"a": [], "b": ["a"], "c": ["b"], "d": ["a", "c"]})
    order = g.build_order()
    for node, deps in g.edges.items():
        for dep in deps:
            assert order.index(dep) < order.index(node)


def test_a_cycle_is_named_not_merely_detected():
    g = Graph.from_edges({"a": ["c"], "b": ["a"], "c": ["b"]})
    with pytest.raises(GraphError) as caught:
        g.levels()
    message = str(caught.value)
    assert "cycle" in message
    for node in ("a", "b", "c"):
        assert node in message


def test_find_cycle_returns_the_path():
    g = Graph.from_edges({"a": ["b"], "b": ["a"]})
    cycle = g.find_cycle()
    assert cycle is not None
    assert cycle[0] == cycle[-1]


def test_an_acyclic_graph_finds_no_cycle():
    assert Graph.from_edges({"a": [], "b": ["a"]}).find_cycle() is None


def test_a_self_loop_is_a_cycle():
    assert Graph.from_edges({"a": ["a"]}).find_cycle() is not None


def test_unknown_dependency_refused():
    with pytest.raises(GraphError, match="unknown"):
        Graph.from_edges({"a": ["ghost"]})


def test_dependents_of():
    g = Graph.from_edges({"a": [], "b": ["a"], "c": ["a"]})
    assert g.dependents_of("a") == ["b", "c"]
    assert g.dependents_of("b") == []


def test_dependents_of_an_unknown_node_refused():
    with pytest.raises(GraphError):
        Graph.from_edges({"a": []}).dependents_of("z")


def test_an_empty_graph_has_no_levels():
    assert Graph.from_edges({}).levels() == []


def test_from_a_resolution(registry):
    out = resolve(registry, [req("app==1.0.0")])
    g = Graph.from_resolution(out)
    assert set(g.nodes) == {"app", "core", "tool", "base"}
    assert g.levels()[0] == ["base"]
    assert g.levels()[-1] == ["app"]
