import datetime as dt

import pytest

from tabby.schema import coerce, infer_schema, infer_type, is_null


@pytest.mark.parametrize("raw", ["", " ", "NA", "n/a", "NULL", "none", "-", None, "Nil"])
def test_null_spellings(raw):
    assert is_null(raw) is True


@pytest.mark.parametrize("raw", ["0", "false", "x", "none of it", "--"])
def test_not_null(raw):
    assert is_null(raw) is False


def test_int_column():
    assert infer_type(["1", "2", "-3", ""]) == "int"


def test_float_column():
    assert infer_type(["1", "2.5", ""]) == "float"


def test_digits_are_ints_not_booleans():
    """A column of flags written as 0/1 must stay numeric, so it can be summed."""
    assert infer_type(["0", "1", "1"]) == "int"


def test_spelled_booleans():
    assert infer_type(["yes", "no", "YES"]) == "bool"
    assert infer_type(["true", "f", ""]) == "bool"


def test_date_column():
    assert infer_type(["2020-01-01", "1999-12-31"]) == "date"


def test_a_near_date_is_a_string():
    assert infer_type(["2020-01-01", "2020-13-45"]) == "str"


def test_mixed_falls_back_to_str():
    assert infer_type(["1", "x"]) == "str"


def test_all_null_column_is_str():
    assert infer_type(["", "NA", None]) == "str"


def test_inf_and_nan_are_not_floats():
    assert infer_type(["inf"]) == "str"
    assert infer_type(["nan"]) == "str"


def test_coerce_each_type():
    assert coerce(" 7 ", "int") == 7
    assert coerce("7.5", "float") == 7.5
    assert coerce("YES", "bool") is True
    assert coerce("n", "bool") is False
    assert coerce("2020-02-29", "date") == dt.date(2020, 2, 29)
    assert coerce(" hi ", "str") == "hi"


def test_coerce_null_is_none_whatever_the_type():
    for name in ("int", "float", "bool", "date", "str"):
        assert coerce("NA", name) is None


def test_coerce_rejects_an_unknown_type():
    with pytest.raises(ValueError):
        coerce("1", "integer")


def test_infer_schema_over_rows():
    rows = [{"a": "1", "b": "x"}, {"a": "2", "b": ""}]
    assert infer_schema(rows, ["a", "b"]) == {"a": "int", "b": "str"}
