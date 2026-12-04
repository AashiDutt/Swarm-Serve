# tabby

A very small tabular toolkit: read a CSV, infer each column's type, filter,
sort, group and aggregate, and run a tiny query string over the result.

    tabby/
      schema.py     null handling, type inference, coercion
      table.py      the Table itself: select, where, order_by, limit
      aggregate.py  group-by aggregation
      query.py      a one-line query language over the above
      csvio.py      reading and writing CSV

No dependencies outside the standard library. Run the tests with
`python -m pytest tests` from this directory.
