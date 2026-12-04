"""The Table: columns, typed rows, and the operations that return new tables.

Every operation returns a new `Table` and leaves the original alone, so a
pipeline can be built up without a caller losing what it started from.

Nulls sort last, under every ordering, ascending or descending. A null is
not smaller than every value; it is the absence of one, and burying it at
the end is the only answer that does not change with the direction.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass, field, replace


class ColumnError(KeyError):
    """A column that is not in the table."""


@dataclass(frozen=True)
class Table:
    columns: tuple[str, ...]
    rows: tuple[dict[str, object], ...] = ()
    schema: dict[str, str] = field(default_factory=dict)

    @classmethod
    def build(
        cls,
        columns: Iterable[str],
        rows: Iterable[dict[str, object]],
        schema: dict[str, str] | None = None,
    ) -> Table:
        cols = tuple(columns)
        if len(set(cols)) != len(cols):
            raise ValueError(f"duplicate column names: {cols}")
        return cls(cols, tuple(dict(r) for r in rows), dict(schema or {}))

    def __len__(self) -> int:
        return len(self.rows)

    def require(self, *names: str) -> None:
        missing = [n for n in names if n not in self.columns]
        if missing:
            raise ColumnError(
                f"no column {', '.join(repr(m) for m in missing)}; "
                f"have {', '.join(self.columns)}"
            )

    def column(self, name: str) -> list[object]:
        """One column's values, in row order, nulls included."""
        self.require(name)
        return [row.get(name) for row in self.rows]

    def select(self, names: Iterable[str]) -> Table:
        wanted = tuple(names)
        self.require(*wanted)
        rows = tuple({n: row.get(n) for n in wanted} for row in self.rows)
        return Table(wanted, rows, {n: self.schema[n] for n in wanted if n in self.schema})

    def where(self, predicate: Callable[[dict[str, object]], bool]) -> Table:
        return replace(self, rows=tuple(row for row in self.rows if predicate(row)))

    def order_by(self, name: str, descending: bool = False) -> Table:
        """Sort by one column. Nulls go last either way."""
        self.require(name)
        present = [row for row in self.rows if row.get(name) is not None]
        absent = [row for row in self.rows if row.get(name) is None]
        present.sort(key=lambda row: row[name], reverse=descending)
        return replace(self, rows=tuple(present + absent))

    def limit(self, n: int) -> Table:
        if n < 0:
            raise ValueError("limit cannot be negative")
        return replace(self, rows=self.rows[:n])

    def rename(self, old: str, new: str) -> Table:
        self.require(old)
        if new in self.columns and new != old:
            raise ValueError(f"column {new!r} already exists")
        columns = tuple(new if c == old else c for c in self.columns)
        rows = tuple(
            {(new if k == old else k): v for k, v in row.items()} for row in self.rows
        )
        schema = {(new if k == old else k): v for k, v in self.schema.items()}
        return Table(columns, rows, schema)

    def with_column(
        self, name: str, value_of: Callable[[dict[str, object]], object], type_name: str = "str"
    ) -> Table:
        if name in self.columns:
            raise ValueError(f"column {name!r} already exists")
        rows = tuple({**row, name: value_of(row)} for row in self.rows)
        return Table(self.columns + (name,), rows, {**self.schema, name: type_name})

    def to_dicts(self) -> list[dict[str, object]]:
        return [dict(row) for row in self.rows]
