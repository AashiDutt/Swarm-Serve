"""Reading and writing CSV, with the column types inferred on the way in."""

from __future__ import annotations

import csv
import datetime as dt
import io
from pathlib import Path

from tabby.schema import coerce, infer_schema
from tabby.table import Table


class CSVError(ValueError):
    """A CSV that cannot be read as a table."""


def read_csv_text(text: str) -> Table:
    reader = csv.DictReader(io.StringIO(text))
    if reader.fieldnames is None:
        raise CSVError("the CSV has no header row")
    columns = [name.strip() for name in reader.fieldnames]
    if len(set(columns)) != len(columns):
        raise CSVError(f"duplicate column names in the header: {columns}")
    raw_rows = [dict(zip(columns, row.values(), strict=False)) for row in reader]
    schema = infer_schema(raw_rows, columns)
    rows = [{name: coerce(row.get(name), schema[name]) for name in columns} for row in raw_rows]
    return Table.build(columns, rows, schema)


def read_csv(path: str | Path) -> Table:
    return read_csv_text(Path(path).read_text(encoding="utf-8"))


def _render(value: object) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, dt.date):
        return value.isoformat()
    return str(value)


def write_csv_text(table: Table) -> str:
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(table.columns)
    for row in table.rows:
        writer.writerow([_render(row.get(name)) for name in table.columns])
    return out.getvalue()
