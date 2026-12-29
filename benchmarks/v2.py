"""The V2 report: what the agent work cost and what it gave.

Every run does the same tasks, so a task can be compared with itself. The
token totals come from the engines' own counters. They include the work of
agents that were cancelled, which no client sees.
"""

from __future__ import annotations

import json
from collections import Counter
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


def _read(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _good(t: dict) -> bool:
    return t["outcome"] == "solved" and t["in_slo"]


def manager(calls: list[dict]) -> dict:
    mine = [c for c in calls if c.get("role") == "manager"]
    served = [c for c in mine if c["status"] == 200]
    return {"calls": len(mine), "tokens": sum(c["prompt_tokens"] + c["output_tokens"] for c in served),
            "seconds": sum(c["total_s"] for c in served) / len(served) if served else None}


def section(config: dict, folders: dict[int, Path], measured: dict[int, dict]) -> list[str]:
    from benchmarks.report import _table, show

    shape = {t.id: shape_of(t) for t in load_larger()}
    tasks = {i: _read(folder / "tasks.jsonl") for i, folder in folders.items() if i in measured}
    lead = {i: manager(_read(folders[i] / "calls.jsonl")) for i in tasks}
    runs = [r for r in config["runs"] if r["id"] in tasks]
    total = {i: (m["prompt_tokens"] or 0) + (m["output_tokens"] or 0) for i, m in measured.items()}
    minutes = {i: measured[i]["duration_s"] / 60 for i in tasks}

    text = ["## Correctness", "", "Solved means: every hidden test passes, no old test breaks, "
            "in time. A wide or an ordered task needs all of its parts.", ""]
    text += _table(["Run", "Solved", *SHAPES, "Parts right", "Too late or no answer"], [
        [r["arm"], f"{sum(map(_good, rows))}/{len(rows)}",
         *(f"{sum(_good(t) for t in rows if shape[t['task_id']] == s)}/"
           f"{sum(shape[t['task_id']] == s for t in rows)}" for s in SHAPES),
         f"{sum(t['parts_fixed'] for t in rows if t['in_slo'])}/{sum(t['parts_total'] for t in rows)}",
         str(sum(t["outcome"] in ("expired", "no_answer") for t in rows))]
        for r in runs for rows in (tasks[r["id"]],)])

    text += ["## Cost", "", "Total tokens: what the engines read and wrote, cancelled work "
             "included. New tokens: without the prompt tokens from the prefix cache. GPU time: "
             "from the first task to the end of the last one.", ""]
    text += _table(["Run", "Agents", "Total tokens", "New tokens", "Per solved task",
                    "Manager tokens", "Manager share", "Manager s per task", "GPU min",
                    "Solved per GPU-hour", "Live TTFT p95 s"], [
        [r["arm"], str(sum(t["agents"] for t in tasks[i])), f"{total[i]:.0f}",
         show(_new(measured[i]), 0), show(measured[i]["tokens_per_solved"], 0),
         str(lead[i]["tokens"]), f"{lead[i]['tokens'] / total[i]:.1%}" if total[i] else "n/a",
         show(lead[i]["seconds"]), f"{minutes[i]:.1f}", show(measured[i]["solved_per_gpu_hour"], 1),
         show(measured[i]["ttft_p95_s"])]
        for r in runs for i in (r["id"],)])

    text += ["## What each step adds", "", "A task is compared with itself: its share of solved "
             "runs in both groups. A p above 0.05 is no proof of a difference. A single run has "
             "no error bar, so read it with the two noise rows.", ""]
    body = []
    for pair in config.get("compare", []):
        base, other = pair["base"], pair["other"]
        if not {*base, *other} <= set(tasks):
            body.append([pair["title"], "", "", "", "", "runs are missing", "", ""])
            continue

        def share(ids: list[int], task: str) -> float:
            return sum(_good(t) for i in ids for t in tasks[i] if t["task_id"] == task) / len(ids)

        def change(value: dict) -> str:
            a, b = (sum(value[i] for i in ids) / len(ids) for ids in (base, other))
            return f"{(b - a) / a:+.0%}" if a else "n/a"

        better = sum(share(other, t) > share(base, t) for t in shape)
        worse = sum(share(other, t) < share(base, t) for t in shape)
        names = [", ".join(f"S{i}" for i in ids) for ids in (base, other)]
        body.append([pair["title"], " -> ".join(names),
                     " -> ".join(f"{sum(share(ids, t) for t in shape):.1f}" for ids in (base, other)),
                     str(better), str(worse), f"{sign_test(better, worse):.2f}",
                     change(total), change(minutes)])
    text += _table(["Question", "Runs", "Solved of 32", "Better", "Worse", "p", "Tokens", "GPU time"],
                   body)

    body = []
    for run in runs:
        rows = tasks[run["id"]]
        if not any(t["decision"] for t in rows):
            continue
        for s in SHAPES:
            mine = [t["decision"] | {"ends": t["agent_ends"]} for t in rows if shape[t["task_id"]] == s]
            plans = Counter(d["plan"] for d in mine)
            posts = Counter(p["state"] for d in mine for p in d.get("board", []))
            again = Counter(d["second_try"] for d in mine)
            body.append([run["arm"].split()[0], s, str(len(mine)), str(plans["divided"]),
                         str(plans["one_part"]), str(plans["bad_plan"] + plans["no_plan"]),
                         str(sum(d["needs"] > 0 for d in mine)), str(posts["not_started"]),
                         str(sum(e == "stuck" for d in mine for e in d["ends"].values())),
                         str(posts["broke_tests"]), str(again["run"]),
                         str(sum(again[k] for k in ("no_room", "no_time", "background")))])
    if body:
        text += ["## What the manager and the scheduler decided", "",
                 "Only wide and ordered tasks can be divided. A divided small or coupled task is a "
                 "mistake of the manager, and so is an ordered task without an order.", ""]
        text += _table(["Run", "Shape", "Tasks", "Divided", "One agent", "No usable plan",
                        "With an order", "Parts not started", "Stopped as stuck", "Changes not used",
                        "Second tries", "Second tries not started"], body)
    return text


def _new(m: dict) -> float | None:
    if m.get("prompt_tokens") is None or m.get("prefix_hit_rate") is None:
        return None
    return m["prompt_tokens"] * (1 - m["prefix_hit_rate"]) + (m["output_tokens"] or 0)
