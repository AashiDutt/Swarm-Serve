from taskgraph.graph import Graph
from taskgraph.report import level_lines, resolution_lines
from taskgraph.resolve import resolve
from taskgraph.spec import parse_requirement as req


def test_resolution_lines_name_the_requirers(registry):
    lines = resolution_lines(resolve(registry, [req("app==1.0.0")]))
    assert any(line.startswith("app 1.0.0") for line in lines)
    assert any("for" in line for line in lines)


def test_level_lines(registry):
    g = Graph.from_resolution(resolve(registry, [req("app==1.0.0")]))
    lines = level_lines(g)
    assert lines[0].startswith("level 0:")
    assert len(lines) == len(g.levels())
