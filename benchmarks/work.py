"""The second experiment's report: what the agent work cost and what it gave.

Every run does the same tasks, so a task can be compared with itself. The
tokens come from the engines' own counters. They include the work of agents
that were cancelled, which no client sees and which is the waste in question.
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from math import comb
from pathlib import Path

from app.tasks.larger import SHAPES, load_larger, shape_of


def sign_test(wins: int, losses: int) -> float:
    """Two-sided. The chance of a split this uneven if there is no difference."""
    n = wins + losses
    if not n:
        return 1.0
    tail = sum(comb(n, k) for k in range(min(wins, losses) + 1)) / 2**n
    return min(1.0, 2 * tail)


def section(config: dict, folders: dict[int, Path], measured: dict[int, dict]) -> list[str]:
    from benchmarks.report import _table, show

    shape = {t.id: shape_of(t) for t in load_larger()}
    tasks = {i: [json.loads(line) for line in (folder / "tasks.jsonl").read_text().splitlines()]
             for i, folder in folders.items() if i in measured}
    runs = [r for r in config["runs"] if r["id"] in tasks]

    def good(t: dict) -> bool:
        return t["outcome"] == "solved" and t["in_slo"]

    text = ["## Agent work and its value", ""]
    body = []
    for run in sorted(runs, key=lambda r: (r["arm"], r["id"])):
        rows, m = tasks[run["id"]], measured[run["id"]]
        per_shape = [f"{sum(good(t) for t in rows if shape[t['task_id']] == s)}/"
                     f"{sum(shape[t['task_id']] == s for t in rows)}" for s in SHAPES]
        parts = f"{sum(t['parts_fixed'] for t in rows if t['in_slo'])}/{sum(t['parts_total'] for t in rows)}"
        minutes = max((t["finished_s"] or t["due_s"]) for t in rows) / 60
        body.append([f"{run['id']} {run['arm']}", f"{sum(map(good, rows))}/{len(rows)}", *per_shape,
                     parts, str(sum(t["agents"] for t in rows)), show(m["tokens_per_solved"], 0),
                     show(m["solved_per_gpu_hour"], 1), show(minutes, 1), show(m["ttft_p95_s"])])
    text += _table(["Run", "Solved", *SHAPES, "Bugs fixed", "Agents started", "Tokens per solved task",
                    "Solved per GPU-hour", "Minutes", "Live TTFT p95 s"], body)

    # One row for each task: in how many runs of a policy it was solved.
    times: dict[str, Counter] = defaultdict(Counter)
    for run in runs:
        for t in tasks[run["id"]]:
            times[run["arm"]][t["task_id"]] += good(t)
    arms = list(times)
    if "worth" in arms:
        body = []
        for other in (a for a in arms if a != "worth"):
            count = {a: sum(r["arm"] == a for r in runs) for a in ("worth", other)}
            if count["worth"] != count[other]:
                body.append([f"worth / {other}", "", "", "", "runs are missing"])
                continue
            better = sum(times["worth"][i] > times[other][i] for i in shape)
            worse = sum(times["worth"][i] < times[other][i] for i in shape)
            body.append([f"worth / {other}", str(better), str(worse),
                         str(len(shape) - better - worse), f"{sign_test(better, worse):.2f}"])
        text += ["Each task against itself. A p above 0.05 is no proof of a difference.", ""]
        text += _table(["Policies", "Solved more often", "Less often", "Same", "p"], body)

    chosen = [t for run in runs if run["arm"] == "worth" for t in tasks[run["id"]]]
    if chosen:
        body = []
        for s in SHAPES:
            rows = [t for t in chosen if shape[t["task_id"]] == s]
            plans = Counter(t["decision"].get("plan") for t in rows)
            ends = Counter(e for t in rows for e in t["agent_ends"].values())
            again = Counter(t["decision"].get("second_try") for t in rows)
            body.append([s, str(len(rows)), str(plans["divided"]), str(plans["one_part"]),
                         str(plans["bad_plan"] + plans["no_plan"]), str(ends["stuck"]),
                         str(sum(len(t["decision"].get("not_used", [])) for t in rows)),
                         str(again["run"]),
                         str(sum(again[k] for k in ("no_room", "no_time", "background")))])
        text += ["What the worth policy decided. Only wide tasks can be divided, so a divided "
                 "small or coupled task is a mistake of the manager.", ""]
        text += _table(["Shape", "Tasks", "Divided", "One agent", "No usable plan", "Stopped as stuck",
                        "Changes not used", "Second tries", "Second tries not started"], body)
    return text
