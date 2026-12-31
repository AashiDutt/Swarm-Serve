"""Build replay/index.html from the saved GPU runs.

    python replay/build.py

Every request, task and memory value comes from results/. Nothing is simulated.
The build stops when the events do not give the same totals as measured.json.
"""

from __future__ import annotations

import gzip
import json
import statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent
RUNS = HERE.parent / "results" / "capstone"
SHOWN = {
    "3": "run-03-overload-no-controls-a",
    "5": "run-05-overload-controls-a",
    "11": "run-11-fixed-swarm",
}
OK, CANCELLED, REFUSED, FAILED, TOO_LONG = range(5)


def lines(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines()]


def metric(text: str, name: str) -> float:
    return sum(float(x.rsplit(" ", 1)[1]) for x in text.splitlines() if x.startswith(name + "{"))


def end_state(status: int, reason: str | None) -> int:
    if status == 200:
        return OK
    if reason == "cancelled":
        return CANCELLED
    if reason == "over_model_len":
        return TOO_LONG
    return FAILED if reason == "no_eligible_pod" else REFUSED


def load(folder: Path) -> dict:
    calls = lines(folder / "calls.jsonl")
    joined = {row["request_id"]: row for row in lines(folder / "join.jsonl") if "request_id" in row}
    tasks = lines(folder / "tasks.jsonl")
    measured = json.loads((folder / "measured.json").read_text())

    # The gateway stamps a call when it ends. The client knows when it was sent
    # and how long it took. The difference is the start of the run.
    offsets = [joined[c["request_id"]]["at"] - c["sent_s"] - c["total_s"] for c in calls]
    zero = statistics.median(offsets)
    assert max(abs(o - zero) for o in offsets) < 0.5, "the clocks do not match"

    requests = []
    for c in calls:
        j = joined[c["request_id"]]
        start, end = c["sent_s"], c["sent_s"] + c["total_s"]
        state = end_state(c["status"], c["reason"])
        # A failed call has a "first token" time too, but it is the time of the error.
        first = None if c["ttft_s"] is None or state == FAILED else round(start + c["ttft_s"], 1)
        leaves_queue = None if j["queue_s"] is None else round(min(start + j["queue_s"], end), 1)
        worker = -1 if j["pod"] is None else int(j["pod"].rsplit("-", 1)[1])
        requests.append([
            round(start, 1), leaves_queue, first, round(end, 1), worker, c["swarm"], c["agent"],
            state, c["prompt_tokens"], c["output_tokens"], int(c["background"]),
        ])
    requests.sort(key=lambda r: r[0])

    jobs = [[round(t["started_s"], 1), None if t["finished_s"] is None else round(t["finished_s"], 1),
             t["swarm"], t["agents"], int(t["outcome"] == "solved" and bool(t["in_slo"])), int(t["background"])]
            for t in tasks if t["started_s"] is not None]

    memory: list[list] = [[], []]
    base: dict[int, float] = {}
    with gzip.open(folder / "scrapes.jsonl.gz", "rt") as file:
        for line in file:
            row = json.loads(line)
            if not row["page"].startswith("engine-") or not row["text"]:
                continue
            w, text = int(row["page"][-1]), row["text"]
            stopped = metric(text, "vllm:num_preemptions_total")
            base.setdefault(w, stopped)
            memory[w].append([
                round(row["at"] - zero, 1), round(metric(text, "vllm:kv_cache_usage_perc"), 3),
                int(metric(text, "vllm:num_requests_running")), int(metric(text, "vllm:num_requests_waiting")),
                int(stopped - base[w]),
            ])

    solved = sum(j[4] for j in jobs)
    stopped = sum(m[-1][4] for m in memory)
    assert solved == measured["solved_in_slo"], (folder.name, solved, measured["solved_in_slo"])
    assert stopped == measured["preemptions"], (folder.name, stopped, measured["preemptions"])
    assert len(requests) == len(calls)
    return {
        "requests": requests, "jobs": jobs, "memory": memory,
        "length": round(max(max(r[3] for r in requests), max(m[-1][0] for m in memory)), 1),
        "total": {"solved": solved, "tried": len(tasks), "stopped": int(stopped),
                  "wait": round(measured["ttft_p95_s"], 1), "kv": round(measured["kv_peak"], 3),
                  "tokens": round(measured["tokens_per_solved"])},
    }


def main() -> None:
    data = {key: load(RUNS / name) for key, name in SHOWN.items()}
    page = (HERE / "page.html").read_text()
    assert page.count("/*DATA*/null") == 1
    (HERE / "index.html").write_text(page.replace("/*DATA*/null", json.dumps(data, separators=(",", ":"))))
    for key, run in data.items():
        print(key, len(run["requests"]), "requests", run["length"], "s", run["total"])


if __name__ == "__main__":
    main()
