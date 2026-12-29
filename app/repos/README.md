# The task repositories

Both are small, dependency-free Python packages with their own pytest suite.
That suite is the **regression suite**: a task succeeds only when its hidden
acceptance test passes *and* nothing that passed here before still passes.

| repo | what it is | source | tests |
|---|---|---|---|
| `alpha` | `tabby`, a tabular toolkit: type inference, filtering, group-by, a one-line query language | ~620 lines | 76 |
| `beta` | `taskgraph`, a dependency resolver and build scheduler: versions, constraints, DAG levels, worker scheduling | ~590 lines | 64 |

They are deliberately different domains, so a policy that happens to suit
one kind of code does not quietly set the result for all 60 tasks.

Each is pristine. A task that needs a bug introduces it by substitution at
run time; the checked-in state always passes its own suite.

    cd alpha && PYTHONPATH=. python -m pytest tests -q
    cd beta  && PYTHONPATH=. python -m pytest tests -q

## The larger two (second experiment only)

| repo | what it is | source | tests |
|---|---|---|---|
| `gamma` | `mistune` 3.1.3, a Markdown parser with plugins and renderers | 4,812 lines | 14 |
| `delta` | `sqlparse` 0.5.3, an SQL parser and formatter | 4,024 lines | 16 |

These are real libraries, copied without a change, under the BSD-3-Clause
licence (`LICENSE` in each folder). The small test suites are ours. The model
has probably seen both libraries in its training. Every policy gets the same
advantage from that, but a success rate here says nothing about unseen code.
