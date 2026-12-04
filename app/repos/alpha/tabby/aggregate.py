"""Group-by aggregation.

Two null rules, different on purpose:

* `count` counts **rows** in the group, nulls included. It answers "how
  many", and a row with a missing value is still a row.
* every other aggregate **skips** nulls. A mean over three values, one of
  them missing, is the mean of the two that are there, not a mean over three.

An aggregate with nothing left to work on after skipping nulls is `None`,
not zero. A sum of no values being zero would be indistinguishable from a
sum of zeros.

Groups come back in the order their first row appeared, so the output of a
grouped query is stable without an explicit sort.
"""

from __future__ import annotations

import statistics
from collections.abc import Iterable, Sequence

from tabby.table import Table

#: `name -> (function over non-null values, whether it skips nulls)`
AGGREGATES = {
    "count": (len, False),
    "sum": (sum, True),
    "mean": (statistics.fmean, True),
    "median": (statistics.median, True),
    "min": (min, True),
    "max": (max, True),
    "nunique": (lambda values: len(set(values)), True),
}

#: Aggregates whose result is numeric whatever the input column's type.
COUNTING = ("count", "nunique")


class AggregateError(ValueError):
    """An aggregate that cannot be applied as asked."""


def apply_one(name: str, values: Sequence[object]) -> object | None:
    """One aggregate over one column's values for one group."""
    if name not in AGGREGATES:
        raise AggregateError(
            f"unknown aggregate {name!r}; have {', '.join(sorted(AGGREGATES))}"
        )
    function, skips_nulls = AGGREGATES[name]
    working = [v for v in values if v is not None] if skips_nulls else list(values)
    if skips_nulls and not working:
        return None
    return function(working)


def _result_type(name: str, column_type: str) -> str:
    if name in COUNTING:
        return "int"
    if name in ("mean", "median"):
        return "float"
    return column_type


def aggregate(
    table: Table,
    by: Iterable[str],
    aggregates: Iterable[tuple[str, str, str]],
) -> Table:
    """Group `table` by `by` and compute `(function, column, alias)` for each.

    `by` may be empty, which aggregates the whole table into one row.
    """
    keys = tuple(by)
    specs = tuple(aggregates)
    table.require(*keys)
    for function, column, _alias in specs:
        if function not in AGGREGATES:
            raise AggregateError(
                f"unknown aggregate {function!r}; have {', '.join(sorted(AGGREGATES))}"
            )
        table.require(column)

    aliases = [alias for _f, _c, alias in specs]
    if len(set(aliases)) != len(aliases):
        raise AggregateError(f"two aggregates share one alias: {aliases}")
    clash = set(aliases) & set(keys)
    if clash:
        raise AggregateError(f"alias {sorted(clash)} collides with a grouping column")

    groups: dict[tuple, list[dict[str, object]]] = {}
    for row in table.rows:
        groups.setdefault(tuple(row.get(k) for k in keys), []).append(row)

    out_columns = keys + tuple(aliases)
    out_rows = []
    for key, members in groups.items():
        row: dict[str, object] = dict(zip(keys, key, strict=True))
        for function, column, alias in specs:
            row[alias] = apply_one(function, [m.get(column) for m in members])
        out_rows.append(row)

    schema = {k: table.schema.get(k, "str") for k in keys}
    for function, column, alias in specs:
        schema[alias] = _result_type(function, table.schema.get(column, "str"))
    return Table.build(out_columns, out_rows, schema)
