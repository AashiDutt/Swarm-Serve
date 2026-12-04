import pytest

from taskgraph.registry import Registry
from taskgraph.resolve import ResolutionError, resolve
from taskgraph.spec import parse_requirement as req


def test_highest_satisfying_version_wins(registry):
    out = resolve(registry, [req("core>=1.1.0")])
    assert out.version_of("core") == "1.3.0"


def test_a_constraint_caps_the_choice(registry):
    out = resolve(registry, [req("core<1.3.0")])
    assert out.version_of("core") == "1.2.0"


def test_transitive_requirements_are_resolved(registry):
    out = resolve(registry, [req("core>=1.2.0")])
    assert out.names == ["base", "core"]
    assert out.version_of("base") == "1.0.0"      # core wants ~1.0.0


def test_constraints_from_several_requirers_accumulate(registry):
    out = resolve(registry, [req("app==1.0.0")])
    # app wants tool^2.0.0, so tool 3.0.0 is out; tool 2.1.0 wants core>=1.3.0.
    assert out.version_of("tool") == "2.1.0"
    assert out.version_of("core") == "1.3.0"


def test_an_impossible_pair_names_both_requirers():
    """An error that blames only the last arrival sends the reader to the
    wrong file."""
    r = Registry.from_rows([
        ("a", "1.0.0", ["c>=2.0.0"]),
        ("b", "1.0.0", ["c<2.0.0"]),
        ("c", "1.0.0", []),
        ("c", "2.0.0", []),
    ])
    with pytest.raises(ResolutionError) as caught:
        resolve(r, [req("a"), req("b")])
    message = str(caught.value)
    assert "a 1.0.0 wants >=2.0.0" in message
    assert "b 1.0.0 wants <2.0.0" in message


def test_a_missing_package_says_who_wanted_it():
    r = Registry.from_rows([("a", "1.0.0", ["ghost>=1.0.0"])])
    with pytest.raises(ResolutionError, match="ghost is required by a 1.0.0"):
        resolve(r, [req("a")])


def test_a_missing_root_says_the_root_wanted_it():
    with pytest.raises(ResolutionError, match="required by the root"):
        resolve(Registry(), [req("nope")])


def test_no_version_satisfies_lists_what_exists(registry):
    with pytest.raises(ResolutionError, match=r"have .*1\.3\.0"):
        resolve(registry, [req("core>=9.0.0")])


def test_resolution_is_deterministic(registry):
    first = resolve(registry, [req("app==1.0.0")])
    second = resolve(registry, [req("app==1.0.0")])
    assert {n: first.version_of(n) for n in first.names} == {
        n: second.version_of(n) for n in second.names
    }


def test_requirers_are_recorded(registry):
    out = resolve(registry, [req("app==1.0.0")])
    assert "the root" in out.requirers_of("app")
    assert any("app" in who for who in out.requirers_of("core"))
