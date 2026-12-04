"""Null handling, type inference and coercion.

A column's type is the narrowest that fits every value in it which is not
null. The order is int, float, bool, date, then str as the fallback that
always fits. A column of nothing but nulls is `str`, because there is no
evidence for anything narrower.

`"0"` and `"1"` are ints, not booleans: the boolean words are spelled out
(`true`, `yes`, `t`, `y` and their negatives), so a column of flags written
as digits stays numeric and can be summed.
"""

from __future__ import annotations

import datetime as dt

#: Spellings that mean "no value". Compared case-insensitively, after
#: stripping surrounding whitespace.
NULL_WORDS = frozenset({"", "na", "n/a", "null", "none", "nil", "-"})

TRUE_WORDS = frozenset({"true", "yes", "t", "y"})
FALSE_WORDS = frozenset({"false", "no", "f", "n"})

#: Narrowest first. `str` is last because it always fits.
TYPE_ORDER = ("int", "float", "bool", "date", "str")

DATE_FORMAT = "%Y-%m-%d"


def is_null(raw: object) -> bool:
    """Whether a raw cell means "no value"."""
    if raw is None:
        return True
    return str(raw).strip().lower() in NULL_WORDS


def _fits_int(text: str) -> bool:
    try:
        int(text)
    except ValueError:
        return False
    return True


def _fits_float(text: str) -> bool:
    try:
        value = float(text)
    except ValueError:
        return False
    return value == value and value not in (float("inf"), float("-inf"))


def _fits_bool(text: str) -> bool:
    return text.lower() in TRUE_WORDS or text.lower() in FALSE_WORDS


def _fits_date(text: str) -> bool:
    try:
        dt.datetime.strptime(text, DATE_FORMAT)
    except ValueError:
        return False
    return True


FITS = {
    "int": _fits_int,
    "float": _fits_float,
    "bool": _fits_bool,
    "date": _fits_date,
    "str": lambda _text: True,
}


def infer_type(values: list[object]) -> str:
    """The narrowest type that every non-null value in `values` fits."""
    present = [str(v).strip() for v in values if not is_null(v)]
    if not present:
        return "str"
    for name in TYPE_ORDER:
        fits = FITS[name]
        if all(fits(text) for text in present):
            return name
    return "str"


def coerce(raw: object, type_name: str) -> object | None:
    """One cell, as its column's type. A null cell is always `None`."""
    if type_name not in FITS:
        raise ValueError(f"unknown type {type_name!r}")
    if is_null(raw):
        return None
    text = str(raw).strip()
    if type_name == "int":
        return int(text)
    if type_name == "float":
        return float(text)
    if type_name == "bool":
        return text.lower() in TRUE_WORDS
    if type_name == "date":
        return dt.datetime.strptime(text, DATE_FORMAT).date()
    return text


def infer_schema(rows: list[dict[str, object]], columns: list[str]) -> dict[str, str]:
    """Each column's type, inferred over every row."""
    return {name: infer_type([row.get(name) for row in rows]) for name in columns}
