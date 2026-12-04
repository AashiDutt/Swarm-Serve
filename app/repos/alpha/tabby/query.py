"""A one-line query language over Table.

    select name, score where score >= 50 and team == "red" order by score desc limit 3
    select * where note is null
    group by team agg mean(score) as avg, count(score) as n order by avg desc

The clauses are fixed in this order, and each is optional except the first:

    (select <cols> | group by <cols> agg <aggs>) [where <cond>] [order by <col> [asc|desc]] [limit <n>]

`where` is applied to the rows **before** grouping, which is the only order
that lets a condition mention a column that grouping drops.

`and` binds tighter than `or`, as it does everywhere else. There are no
parentheses: a query that needs them has outgrown this language.

Any comparison against a null cell is false, `!=` included. A missing value
is not unequal to 5; it is unknown. `is null` and `is not null` are the only
way to ask about it.
"""

from __future__ import annotations

import re
from collections.abc import Callable

from tabby.aggregate import aggregate
from tabby.schema import coerce
from tabby.table import Table

COMPARISONS = ("==", "!=", ">=", "<=", ">", "<", "contains")

_TOKEN = re.compile(r'''"[^"]*"|'[^']*'|>=|<=|==|!=|[<>,()]|[^\s,()<>=!]+''')


class QueryError(ValueError):
    """A query that cannot be parsed, or that names something absent."""


def tokenise(text: str) -> list[str]:
    return _TOKEN.findall(text)


def _unquote(token: str) -> str:
    if len(token) >= 2 and token[0] == token[-1] and token[0] in "\"'":
        return token[1:-1]
    return token


def _literal(token: str, type_name: str) -> object | None:
    """A literal from the query, as the column it is compared against."""
    if token.lower() == "null":
        return None
    raw = _unquote(token)
    try:
        return coerce(raw, type_name)
    except (ValueError, TypeError) as exc:
        raise QueryError(f"{raw!r} is not a valid {type_name}") from exc


def _compare(op: str, cell: object, wanted: object) -> bool:
    if cell is None:
        return False            # unknown, not unequal
    if op == "==":
        return bool(cell == wanted)
    if op == "!=":
        return bool(cell != wanted)
    if op == "contains":
        return str(wanted) in str(cell)
    try:
        if op == ">":
            return bool(cell > wanted)
        if op == ">=":
            return bool(cell >= wanted)
        if op == "<":
            return bool(cell < wanted)
        return bool(cell <= wanted)
    except TypeError as exc:
        raise QueryError(f"cannot compare {cell!r} with {wanted!r}") from exc


def _parse_term(tokens: list[str], table: Table) -> Callable[[dict[str, object]], bool]:
    if not tokens:
        raise QueryError("empty condition")
    name = tokens.pop(0)
    table.require(name)
    type_name = table.schema.get(name, "str")

    if tokens[:1] and tokens[0].lower() == "is":
        tokens.pop(0)
        negated = bool(tokens[:1]) and tokens[0].lower() == "not"
        if negated:
            tokens.pop(0)
        if not tokens or tokens.pop(0).lower() != "null":
            raise QueryError("expected 'is null' or 'is not null'")
        if negated:
            return lambda row: row.get(name) is not None
        return lambda row: row.get(name) is None

    if not tokens:
        raise QueryError(f"expected a comparison after {name!r}")
    op = tokens.pop(0)
    if op not in COMPARISONS:
        raise QueryError(f"unknown comparison {op!r}; have {', '.join(COMPARISONS)}")
    if not tokens:
        raise QueryError(f"expected a value after {op!r}")
    wanted = _literal(tokens.pop(0), "str" if op == "contains" else type_name)
    return lambda row: _compare(op, row.get(name), wanted)


def _parse_condition(tokens: list[str], table: Table) -> Callable[[dict[str, object]], bool]:
    """`or` of `and` of terms. `and` binds tighter."""
    or_groups: list[list[Callable[[dict[str, object]], bool]]] = [[]]
    while True:
        or_groups[-1].append(_parse_term(tokens, table))
        if not tokens:
            break
        joiner = tokens[0].lower()
        if joiner == "and":
            tokens.pop(0)
        elif joiner == "or":
            tokens.pop(0)
            or_groups.append([])
        else:
            break
    return lambda row: any(all(term(row) for term in group) for group in or_groups)


def _take_until(tokens: list[str], stops: set[str]) -> list[str]:
    taken = []
    while tokens and tokens[0].lower() not in stops:
        taken.append(tokens.pop(0))
    return taken


def _parse_aggs(tokens: list[str]) -> list[tuple[str, str, str]]:
    specs: list[tuple[str, str, str]] = []
    while tokens:
        function = tokens.pop(0).lower()
        if not tokens or tokens.pop(0) != "(":
            raise QueryError(f"expected '(' after {function!r}")
        if not tokens:
            raise QueryError(f"expected a column inside {function}()")
        column = tokens.pop(0)
        if not tokens or tokens.pop(0) != ")":
            raise QueryError(f"expected ')' after {function}({column}")
        alias = f"{function}_{column}"
        if tokens[:1] and tokens[0].lower() == "as":
            tokens.pop(0)
            if not tokens:
                raise QueryError("expected a name after 'as'")
            alias = _unquote(tokens.pop(0))
        specs.append((function, column, alias))
        if tokens[:1] and tokens[0] == ",":
            tokens.pop(0)
            continue
        break
    if not specs:
        raise QueryError("'agg' needs at least one aggregate")
    return specs


CLAUSES = {"select", "where", "group", "agg", "order", "limit", "by"}


def run_query(table: Table, text: str) -> Table:
    """Run one query against `table` and return the resulting table."""
    tokens = tokenise(text)
    if not tokens:
        raise QueryError("empty query")

    head = tokens.pop(0).lower()
    group_keys: list[str] | None = None
    wanted: list[str] | None = None

    if head == "select":
        names = [t for t in _take_until(tokens, CLAUSES) if t != ","]
        if not names:
            raise QueryError("'select' needs at least one column, or '*'")
        wanted = None if names == ["*"] else names
    elif head == "group":
        if not tokens or tokens.pop(0).lower() != "by":
            raise QueryError("expected 'group by'")
        group_keys = [t for t in _take_until(tokens, CLAUSES) if t != ","]
        if not group_keys:
            raise QueryError("'group by' needs at least one column")
    else:
        raise QueryError(f"a query starts with 'select' or 'group by', not {head!r}")

    # `agg` belongs to the `group by` head, so it is read before `where`.
    agg_specs = None
    if tokens[:1] and tokens[0].lower() == "agg":
        tokens.pop(0)
        agg_specs = _parse_aggs(_take_until(tokens, {"order", "limit", "where"}))
    if group_keys is not None and agg_specs is None:
        raise QueryError("'group by' needs an 'agg' clause")
    if agg_specs is not None and group_keys is None:
        raise QueryError("'agg' needs a 'group by' clause")

    condition = None
    if tokens[:1] and tokens[0].lower() == "where":
        tokens.pop(0)
        condition = _parse_condition(_take_until(tokens, {"order", "limit"}), table)

    order: tuple[str, bool] | None = None
    if tokens[:1] and tokens[0].lower() == "order":
        tokens.pop(0)
        if not tokens or tokens.pop(0).lower() != "by":
            raise QueryError("expected 'order by'")
        rest = _take_until(tokens, {"limit"})
        if not rest:
            raise QueryError("'order by' needs a column")
        name = rest.pop(0)
        descending = bool(rest) and rest[0].lower() in ("desc", "descending")
        order = (name, descending)

    cap: int | None = None
    if tokens[:1] and tokens[0].lower() == "limit":
        tokens.pop(0)
        if not tokens:
            raise QueryError("'limit' needs a number")
        try:
            cap = int(tokens.pop(0))
        except ValueError as exc:
            raise QueryError("'limit' needs a whole number") from exc

    if tokens:
        raise QueryError(f"unexpected trailing text: {' '.join(tokens)}")

    result = table
    if condition is not None:
        result = result.where(condition)
    if group_keys is not None:
        result = aggregate(result, group_keys, agg_specs)
    elif wanted is not None:
        result = result.select(wanted)
    if order is not None:
        result = result.order_by(order[0], order[1])
    if cap is not None:
        result = result.limit(cap)
    return result
