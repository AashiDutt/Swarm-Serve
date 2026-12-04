import pytest

from tabby.table import ColumnError, Table


def _t():
    return Table.build(
        ["a", "b"],
        [{"a": 3, "b": "x"}, {"a": 1, "b": "y"}, {"a": None, "b": "z"}, {"a": 2, "b": "w"}],
        {"a": "int", "b": "str"},
    )


def test_len_and_column():
    assert len(_t()) == 4
    assert _t().column("a") == [3, 1, None, 2]


def test_missing_column_names_what_is_there():
    with pytest.raises(ColumnError, match="have a, b"):
        _t().column("c")


def test_duplicate_columns_refused():
    with pytest.raises(ValueError):
        Table.build(["a", "a"], [])


def test_select_keeps_order_and_schema():
    out = _t().select(["b"])
    assert out.columns == ("b",)
    assert out.schema == {"b": "str"}
    assert out.column("b") == ["x", "y", "z", "w"]


def test_where_keeps_the_rows_that_match():
    """Asserted by identity, not by count. Counting alone passed an inverted
    filter: of four rows, two matched and two did not."""
    out = _t().where(lambda row: row["a"] is not None and row["a"] > 1)
    assert out.column("b") == ["x", "w"]
    assert out.column("a") == [3, 2]


def test_where_is_not_destructive():
    original = _t()
    out = original.where(lambda row: row["a"] is not None and row["a"] > 1)
    assert len(out) == 2
    assert len(original) == 4


def test_order_by_puts_nulls_last_ascending():
    assert _t().order_by("a").column("a") == [1, 2, 3, None]


def test_order_by_puts_nulls_last_descending_too():
    """A null is not the smallest value; it is the absence of one."""
    assert _t().order_by("a", descending=True).column("a") == [3, 2, 1, None]


def test_limit():
    assert len(_t().limit(2)) == 2
    assert len(_t().limit(99)) == 4
    with pytest.raises(ValueError):
        _t().limit(-1)


def test_rename():
    out = _t().rename("a", "n")
    assert out.columns == ("n", "b")
    assert out.schema["n"] == "int"
    assert out.column("n") == [3, 1, None, 2]


def test_rename_onto_an_existing_column_refused():
    with pytest.raises(ValueError):
        _t().rename("a", "b")


def test_with_column():
    out = _t().with_column("double", lambda r: None if r["a"] is None else r["a"] * 2, "int")
    assert out.column("double") == [6, 2, None, 4]
    assert out.columns == ("a", "b", "double")


def test_with_column_onto_an_existing_name_refused():
    with pytest.raises(ValueError):
        _t().with_column("a", lambda r: 1)
