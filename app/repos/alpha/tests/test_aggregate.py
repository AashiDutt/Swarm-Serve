import pytest

from tabby.aggregate import AggregateError, aggregate, apply_one
from tabby.table import Table


def _t():
    return Table.build(
        ["team", "score"],
        [
            {"team": "red", "score": 10},
            {"team": "red", "score": None},
            {"team": "red", "score": 20},
            {"team": "blue", "score": 5},
        ],
        {"team": "str", "score": "int"},
    )


def test_count_counts_rows_including_nulls():
    """It answers 'how many', and a row with a missing value is still a row."""
    out = aggregate(_t(), ["team"], [("count", "score", "n")])
    assert out.to_dicts() == [{"team": "red", "n": 3}, {"team": "blue", "n": 1}]


def test_other_aggregates_skip_nulls():
    out = aggregate(_t(), ["team"], [("mean", "score", "avg"), ("sum", "score", "total")])
    red = out.to_dicts()[0]
    assert red["avg"] == 15.0            # not 10.0, which a null counted as zero would give
    assert red["total"] == 30


def test_an_aggregate_over_nothing_is_none_not_zero():
    """A sum of zero would be indistinguishable from a sum of zeros."""
    t = Table.build(["g", "v"], [{"g": "a", "v": None}], {"g": "str", "v": "int"})
    out = aggregate(t, ["g"], [("sum", "v", "s"), ("count", "v", "n")])
    assert out.to_dicts() == [{"g": "a", "s": None, "n": 1}]


def test_groups_come_back_in_first_appearance_order():
    out = aggregate(_t(), ["team"], [("count", "score", "n")])
    assert out.column("team") == ["red", "blue"]


def test_no_grouping_columns_aggregates_the_whole_table():
    out = aggregate(_t(), [], [("max", "score", "best")])
    assert out.to_dicts() == [{"best": 20}]


def test_nunique_ignores_nulls():
    t = Table.build(
        ["g", "v"],
        [{"g": "a", "v": 1}, {"g": "a", "v": 1}, {"g": "a", "v": None}],
        {"g": "str", "v": "int"},
    )
    assert aggregate(t, ["g"], [("nunique", "v", "u")]).to_dicts() == [{"g": "a", "u": 1}]


def test_median_and_min_and_max():
    assert apply_one("median", [1, 3, 2]) == 2
    assert apply_one("min", [3, 1]) == 1
    assert apply_one("max", [3, 1]) == 3


def test_result_types():
    out = aggregate(_t(), ["team"], [
        ("count", "score", "n"), ("mean", "score", "avg"), ("max", "score", "best"),
    ])
    assert out.schema == {"team": "str", "n": "int", "avg": "float", "best": "int"}


def test_unknown_aggregate_names_the_alternatives():
    with pytest.raises(AggregateError, match="median"):
        aggregate(_t(), ["team"], [("avg", "score", "x")])


def test_duplicate_alias_refused():
    with pytest.raises(AggregateError, match="alias"):
        aggregate(_t(), ["team"], [("sum", "score", "x"), ("max", "score", "x")])


def test_alias_colliding_with_a_grouping_column_refused():
    with pytest.raises(AggregateError, match="collides"):
        aggregate(_t(), ["team"], [("sum", "score", "team")])


def test_grouping_by_a_column_with_nulls_keeps_one_group_per_value():
    t = Table.build(
        ["g", "v"],
        [{"g": None, "v": 1}, {"g": None, "v": 2}, {"g": "a", "v": 3}],
        {"g": "str", "v": "int"},
    )
    out = aggregate(t, ["g"], [("sum", "v", "s")])
    assert out.to_dicts() == [{"g": None, "s": 3}, {"g": "a", "s": 3}]
