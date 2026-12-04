import pytest

from taskgraph.spec import (
    ConstraintError,
    Version,
    parse_constraint,
    parse_requirement,
    parse_version,
    satisfies,
)


def test_parse_version():
    assert parse_version(" 1.2.3 ") == Version(1, 2, 3)


@pytest.mark.parametrize("bad", ["1.2", "1.2.3.4", "v1.2.3", "", "a.b.c", "1.2.x"])
def test_bad_versions_refused(bad):
    with pytest.raises(ConstraintError):
        parse_version(bad)


def test_ordering_is_numeric_not_lexical():
    """1.10.0 is above 1.9.0, which a string comparison gets backwards."""
    assert parse_version("1.10.0") > parse_version("1.9.0")
    assert parse_version("2.0.0") > parse_version("1.99.99")
    assert sorted([parse_version(v) for v in ("1.10.0", "1.2.0", "1.9.0")])[0] == Version(1, 2, 0)


def test_str_round_trip():
    assert str(parse_version("0.0.1")) == "0.0.1"


@pytest.mark.parametrize("text,yes,no", [
    ("==1.2.3", "1.2.3", "1.2.4"),
    ("!=1.2.3", "1.2.4", "1.2.3"),
    (">=1.2.3", "1.2.3", "1.2.2"),
    (">1.2.3",  "1.2.4", "1.2.3"),
    ("<=1.2.3", "1.2.3", "1.2.4"),
    ("<1.2.3",  "1.2.2", "1.2.3"),
])
def test_simple_operators(text, yes, no):
    c = parse_constraint(text)
    assert satisfies(parse_version(yes), c) is True
    assert satisfies(parse_version(no), c) is False


def test_caret_is_up_to_the_next_major():
    c = parse_constraint("^1.2.3")
    assert satisfies(parse_version("1.9.9"), c) is True
    assert satisfies(parse_version("2.0.0"), c) is False
    assert satisfies(parse_version("1.2.2"), c) is False


def test_caret_below_one_is_up_to_the_next_minor():
    """Below 1.0.0 the minor part carries breaking changes, so ^0.2.3 must
    not admit 0.3.0."""
    c = parse_constraint("^0.2.3")
    assert satisfies(parse_version("0.2.9"), c) is True
    assert satisfies(parse_version("0.3.0"), c) is False


def test_tilde_is_up_to_the_next_minor():
    c = parse_constraint("~1.2.3")
    assert satisfies(parse_version("1.2.99"), c) is True
    assert satisfies(parse_version("1.3.0"), c) is False


def test_star_and_empty_allow_anything():
    for text in ("*", "", "   "):
        assert satisfies(parse_version("9.9.9"), parse_constraint(text)) is True


def test_a_bare_version_means_exactly_it():
    c = parse_constraint("1.2.3")
    assert c.operator == "=="
    assert satisfies(parse_version("1.2.4"), c) is False


def test_parse_requirement():
    r = parse_requirement("core>=1.2.0")
    assert r.name == "core"
    assert str(r.constraint) == ">=1.2.0"


def test_requirement_without_a_constraint_allows_anything():
    r = parse_requirement("core")
    assert str(r) == "core"
    assert satisfies(parse_version("5.0.0"), r.constraint) is True


def test_requirement_with_a_dotted_name():
    assert parse_requirement("my.pkg-name^1.0.0").name == "my.pkg-name"


def test_bad_requirement_refused():
    with pytest.raises(ConstraintError):
        parse_requirement(">=1.0.0")
