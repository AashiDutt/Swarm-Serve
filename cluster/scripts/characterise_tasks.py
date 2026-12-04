#!/usr/bin/env python3
"""Run a split and write down how each task went.

Its purpose, and its limit, from the plan: calibration **characterises
difficulty and informs how tasks are written**. It does *not* remove tasks
from any split. Dropping the tasks a model fails would inflate every number
downstream, so this script reports and never filters.

The 40-80% success band is a target for how tasks are **written**, not a
pass condition and not a filter. A split landing outside it is reported as a
property of the dataset.

Two solvers, neither of them an agent:

    --solver none     changes nothing. Every coding task must fail. The floor.
    --solver oracle   reverses each bug. Every bug task must pass, which is
                      what proves the runner works. It cannot do features.

    python cluster/scripts/characterise_tasks.py --split calibration --solver oracle
"""

from __future__ import annotations

import argparse
import statistics
import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parents[2]), str(Path(__file__).resolve().parent)]

import _artefact
from app.tasks.dataset import FAMILIES, load_splits, load_tasks
from app.tasks.runner import NoSolver, OracleSolver, run_task

SOLVERS = {"none": NoSolver, "oracle": OracleSolver}
TARGET_BAND = (0.40, 0.80)


class _SolverEngine:
    """Provenance for a run that never touched an engine."""

    kind = "fake"

    def __init__(self, solver_name: str) -> None:
        self.name = f"solver:{solver_name}"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", default="calibration")
    parser.add_argument("--solver", default="oracle", choices=sorted(SOLVERS))
    parser.add_argument("--repetitions", type=int, default=1)
    parser.add_argument("--out", default="task_difficulty.json")
    args = parser.parse_args(argv)

    tasks = {t.id: t for t in load_tasks()}
    splits = load_splits()
    if args.split not in splits:
        print(f"no split {args.split!r}; have {', '.join(splits)}")
        return 2
    wanted = [tasks[i] for i in splits[args.split]]
    solver = SOLVERS[args.solver]()

    rows = []
    for task in wanted:
        attempts = [run_task(task, solver) for _ in range(args.repetitions)]
        solved = sum(1 for a in attempts if a.solved)
        rows.append({
            "task_id": task.id,
            "family": task.family,
            "repo": task.repo,
            "attempts": args.repetitions,
            "solved": solved,
            # The paired unit for every later comparison is the per-task mean.
            "rate": solved / args.repetitions,
            "mean_seconds": round(statistics.fmean(a.seconds for a in attempts), 3),
            "outcomes": [a.to_dict() for a in attempts],
        })

    overall = statistics.fmean(r["rate"] for r in rows) if rows else 0.0
    by_family = {
        family: round(statistics.fmean(
            [r["rate"] for r in rows if r["family"] == family] or [0.0]
        ), 4)
        for family in FAMILIES
    }
    in_band = TARGET_BAND[0] <= overall <= TARGET_BAND[1]

    body = {
        "split": args.split,
        "solver": args.solver,
        "repetitions": args.repetitions,
        "n_tasks": len(rows),
        "overall_rate": round(overall, 4),
        "by_family": by_family,
        "target_band": list(TARGET_BAND),
        "in_target_band": in_band,
        "band_is_not_a_filter": (
            "The 40-80% band is a target for how tasks are written, not a pass "
            "condition and not a filter. No task is removed from any split for "
            "being too hard or too easy: that would inflate every number "
            "downstream. A split outside the band is a property of the dataset, "
            "reported as one."
        ),
        "tasks": rows,
    }
    path = _artefact.write(args.out, body, _SolverEngine(args.solver), split=args.split)

    print(f"wrote {path}")
    print(f"  {args.split}: {len(rows)} tasks, solver {args.solver}, "
          f"overall {overall:.0%}")
    for family, rate in by_family.items():
        print(f"    {family:16} {rate:.0%}")
    if not in_band:
        print(f"  outside the {TARGET_BAND[0]:.0%}-{TARGET_BAND[1]:.0%} band. "
              "Reported, not corrected by dropping tasks.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
