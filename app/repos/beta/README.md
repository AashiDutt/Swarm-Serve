# taskgraph

Resolve package versions, build the dependency graph, and schedule the builds
across a fixed number of workers.

    taskgraph/
      spec.py       versions, constraints and requirement strings
      registry.py   what versions exist and what each one needs
      resolve.py    pick a version for every requirement, transitively
      graph.py      the dependency DAG: cycles and topological levels
      schedule.py   assign builds to workers; makespan and critical path
      report.py     render a resolution or a schedule as text

No dependencies outside the standard library. Run the tests with
`python -m pytest tests` from this directory.
