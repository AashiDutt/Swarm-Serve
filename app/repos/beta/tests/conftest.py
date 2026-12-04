import pytest

from taskgraph.registry import Registry


@pytest.fixture()
def registry():
    return Registry.from_rows([
        ("app",   "1.0.0", ["core>=1.2.0", "tool^2.0.0"], 3.0),
        ("core",  "1.1.0", [],                            2.0),
        ("core",  "1.2.0", ["base~1.0.0"],                2.0),
        ("core",  "1.3.0", ["base~1.0.0"],                2.0),
        ("tool",  "2.0.0", ["core>=1.1.0"],               1.0),
        ("tool",  "2.1.0", ["core>=1.3.0"],               1.0),
        ("tool",  "3.0.0", ["core>=2.0.0"],               1.0),
        ("base",  "1.0.0", [],                            4.0),
        ("base",  "1.1.0", [],                            4.0),
    ])
