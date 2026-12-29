"""What a run measured, and what the set of runs shows.

Reads the files in the results folder and nothing else, so it can be repeated
on the laptop after the GPU box is gone:

    python -m benchmarks.report --config experiments/capstone.yaml --output results/capstone

A run that is missing is listed as missing. One repeat has no spread, so the
report states the difference and does not call it significant.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
from collections import Counter, defaultdict
from pathlib import Path

from benchmarks.stack import series
from control.observability.analyse import cv2, percentile


def _rows(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def show(value: object, digits: int = 2) -> str:
    if value is None:
        return "n/a"
    return f"{value:.{digits}f}" if isinstance(value, float) else str(value)


def turns(calls: list[dict]) -> list[dict]:
    """One row per model turn, whatever number of tries it took.

    The wait runs from the FIRST try. Otherwise a refusal followed by a quick
    answer would look faster than an answer that waited in the queue.
    """
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for c in calls:
        groups[(c["swarm"], c["agent"], c["task_id"], c["index"])].append(c)
    out = []
    for tries in groups.values():
        tries.sort(key=lambda c: c["sent_s"])
        last = tries[-1]
        ok = last["status"] == 200
        lead = last["sent_s"] - tries[0]["sent_s"]
        out.append({
            "background": last["background"], "served": ok,
            "cancelled": last["status"] == 499, "tries": len(tries),
            "ttft_s": lead + last["ttft_s"] if ok and last["ttft_s"] is not None else None,
            "ttlc_s": lead + last["total_s"] if ok else None,
        })
    return out


def _scrapes(path: Path) -> dict[str, list[tuple[float, str | None]]]:
    pages: dict[str, list] = defaultdict(list)
    if path.exists():
        with gzip.open(path, "rt") as lines:
            for line in lines:
                row = json.loads(line)
                pages[row["page"]].append((row["at"], row["text"]))
    return pages


def _delta(pages: list[tuple[float, str | None]], name: str) -> float | None:
    """Growth of an engine counter during the run. The engine outlives a run,
    so its totals belong to every run before this one too."""
    seen = [v for _, text in pages if (v := series(text, name)) is not None]
    return seen[-1] - seen[0] if len(seen) > 1 else None


def _sum(values: list[float | None]) -> float | None:
    known = [v for v in values if v is not None]
    return sum(known) if known else None


def _ratio(a: float | None, b: float | None) -> float | None:
    return a / b if a is not None and b else None


def engine_numbers(pages: dict[str, list]) -> dict:
    engines = {k: v for k, v in pages.items() if k.startswith("engine-")}

    def total(name: str) -> float | None:
        return _sum([_delta(p, name) for p in engines.values()])

    def mean(name: str) -> float | None:
        return _ratio(total(f"{name}_sum"), total(f"{name}_count"))

    waiting: dict[int, bool] = {}
    peak = None
    for scrapes in engines.values():
        for i, (_, text) in enumerate(scrapes):
            if text is None:
                continue
            waiting[i] = waiting.get(i, False) or bool(series(text, "vllm:num_requests_waiting"))
            kv = series(text, "vllm:kv_cache_usage_perc")
            peak = kv if peak is None else max(peak, kv or 0.0)
    return {
        "waiting_share": sum(waiting.values()) / len(waiting) if waiting else None,
        "kv_peak": peak,
        "preemptions": total("vllm:num_preemptions_total"),
        "prefix_hit_rate": _ratio(total("vllm:prefix_cache_hits_total"),
                                  total("vllm:prefix_cache_queries_total")),
        "prompt_tokens": total("vllm:prompt_tokens_total"),
        "output_tokens": total("vllm:generation_tokens_total"),
        "engine_prefill_s": mean("vllm:request_prefill_time_seconds"),
        "engine_decode_s": mean("vllm:request_decode_time_seconds"),
        "engine_queue_s": mean("vllm:request_queue_time_seconds"),
        "itl_mean_s": mean("vllm:inter_token_latency_seconds"),
    }


def gpu_numbers(path: Path) -> dict:
    util, memory, power = [], [], []
    if path.exists():
        for row in csv.reader(path.open()):
            try:
                u, m, p = (float(x) for x in row[1:4])
            except ValueError:
                continue
            util.append(u), memory.append(m), power.append(p)
    n = len(util)
    return {"gpu_util_mean": sum(util) / n if n else None,
            "gpu_memory_peak_mib": max(memory) if n else None,
            "gpu_power_mean_w": sum(power) / n if n else None}


def measure(out: Path) -> dict:
    done = json.loads((out / "done.json").read_text())
    calls, tasks = _rows(out / "calls.jsonl"), _rows(out / "tasks.jsonl")
    every = turns(calls)
    live = [t for t in every if not t["background"]]
    ttft = [t["ttft_s"] for t in live if t["ttft_s"] is not None]
    ttlc = [t["ttlc_s"] for t in live if t["ttlc_s"] is not None]
    tpot = [c["tpot_s"] for c in calls if c["tpot_s"] is not None and not c["background"]]
    solved = [t for t in tasks if t["outcome"] == "solved" and t["in_slo"]]
    live_tasks = [t for t in tasks if not t["background"]]
    hours = done["duration_s"] / 3600
    tokens = sum(c["prompt_tokens"] + c["output_tokens"] for c in calls)
    # Token use of calls that were cancelled or broke off is not reported to
    # the client. The engine's own counter has it.
    engine = engine_numbers(_scrapes(out / "scrapes.jsonl.gz"))
    spent = _sum([engine["prompt_tokens"], engine["output_tokens"]])
    page = (out / "gateway-metrics.txt").read_text() if (out / "gateway-metrics.txt").exists() else ""
    join = _rows(out / "join.jsonl")
    queue = [r["queue_s"] for r in join if r.get("queue_s") is not None]
    service = [r["gateway_s"] - (r.get("queue_s") or 0) for r in join
               if r.get("status") == 200 and r.get("gateway_s") is not None]
    sent = sorted(c["sent_s"] for c in calls)
    gaps = [b - a for a, b in zip(sent, sent[1:])]
    parsed = [c["parse_ok"] for c in calls if c["parse_ok"] is not None]
    target = done.get("ttft_target_s") or None
    row = {
        "jobs": done["jobs"], "duration_s": done["duration_s"],
        "solved_in_slo": len(solved),
        "live_solved": sum(not t["background"] for t in solved),
        "live_jobs": len(live_tasks),
        "solved_per_gpu_hour": len(solved) / hours if hours else None,
        "outcomes": dict(Counter(t["outcome"] for t in tasks)),
        "mean_agents": sum(t["agents"] for t in tasks) / len(tasks) if tasks else None,
        "live_turns": len(live),
        "live_unserved": sum(not t["served"] and not t["cancelled"] for t in live),
        "ttft_p50_s": percentile(ttft, 0.50), "ttft_p95_s": percentile(ttft, 0.95),
        "ttft_p99_s": percentile(ttft, 0.99),
        # Turns that were never answered count as late.
        "ttft_in_target": (
            sum(t["ttft_s"] is not None and t["ttft_s"] <= target
                for t in live if not t["cancelled"])
            / max(1, sum(not t["cancelled"] for t in live)) if target and live else None),
        "ttlc_p95_s": percentile(ttlc, 0.95), "tpot_p95_s": percentile(tpot, 0.95),
        "queue_p95_s": percentile(queue, 0.95),
        "arrival_cv2": cv2(gaps), "service_cv2": cv2(service),
        "refusals": sum(c["status"] in (429, 503, 529) for c in calls),
        "refusal_reasons": dict(Counter(
            c["reason"] or "?" for c in calls if c["status"] not in (200, 499))),
        "cancelled": sum(c["status"] == 499 for c in calls),
        "tool_calls_valid": sum(parsed) / len(parsed) if parsed else None,
        "client_tokens": tokens,
        "tokens_per_solved": spent / len(solved) if spent and solved else None,
        "ghost_tokens": series(page, "orch_prefix_ghost_tokens_total"),
        "reserve_overruns": series(page, "orch_reserve_overrun_total"),
        **engine, **gpu_numbers(out / "gpu.csv"),
    }
    (out / "measured.json").write_text(json.dumps(row, indent=2) + "\n")
    return row


COLUMNS = [
    ("Solved in SLO", "solved_in_slo", 0), ("Per GPU-hour", "solved_per_gpu_hour", 1),
    ("TTFT p50 s", "ttft_p50_s", 2), ("TTFT p95 s", "ttft_p95_s", 2), ("TTFT p99 s", "ttft_p99_s", 2),
    ("TPOT p95 s", "tpot_p95_s", 3), ("TTLC p95 s", "ttlc_p95_s", 2),
    ("Unserved turns", "live_unserved", 0), ("Refusals", "refusals", 0),
    ("Preemptions", "preemptions", 0), ("KV peak", "kv_peak", 2),
    ("Prefix hits", "prefix_hit_rate", 2), ("Agents/task", "mean_agents", 1),
    ("GPU util %", "gpu_util_mean", 0),
]
COMPARED = [
    ("Tasks solved in the SLO", "solved_in_slo"), ("Live tasks solved", "live_solved"),
    ("Live TTFT p95 (s)", "ttft_p95_s"), ("Live turns never served", "live_unserved"),
    ("Preemptions", "preemptions"), ("Prefix hit rate", "prefix_hit_rate"),
    ("Tokens per solved task", "tokens_per_solved"),
]


def _table(head: list[str], rows: list[list[str]]) -> list[str]:
    return ["| " + " | ".join(head) + " |", "|" + "---|" * len(head),
            *("| " + " | ".join(r) + " |" for r in rows), ""]


def _span(values: list[object]) -> str:
    """Every repeat, in full. Two numbers do not need a summary."""
    return ", ".join(show(v) for v in values) or "missing"


def write(config: dict, out: Path) -> Path:
    from benchmarks.run_all import folder

    rows: dict[int, dict] = {}
    for run in config["runs"]:
        if (out / folder(run) / "done.json").exists():
            rows[run["id"]] = measure(out / folder(run))
    stub = any(json.loads(p.read_text())["stub"] for p in out.glob("*/done.json"))
    text = [f"# Results: {config['name']}", ""]
    if stub:
        text += ["> **REHEARSAL ON STUB ENGINES. These numbers say nothing about any model or GPU.**", ""]
    path = out / "calibration.json"
    if path.exists():
        c = json.loads(path.read_text())
        text += [
            f"Load: {c['swarms']} swarms of up to 5 agents. TTFT target: {c['ttft_target_s']} s. "
            f"Prefill rate: {c['prefill_tokens_per_s']} tokens/s. "
            + ("The overload rule was met in the trial." if c["overloaded"] else
               "**The overload rule was NOT met in the trial. Read the runs as moderate load.**"), ""]
    text += ["## All runs", ""]
    text += _table(
        ["Run", *(c[0] for c in COLUMNS)],
        [[f"{r['id']} {r['name']}", *(
            [f"{rows[r['id']]['solved_in_slo']}/{rows[r['id']]['jobs']}"]
            + [show(rows[r["id"]][key], d) if not isinstance(rows[r["id"]][key], float)
               else f"{rows[r['id']][key]:.{d}f}" for _, key, d in COLUMNS[1:]]
            if r["id"] in rows else ["missing"] + [""] * (len(COLUMNS) - 1))]
         for r in sorted(config["runs"], key=lambda r: r["id"])])
    text += ["TTFT counts from the first try of a turn, so a refusal and its retry are inside it. "
             "Refused, expired, wrong and unfinished tasks are all in the denominator.", ""]

    if any("arm" in r for r in config["runs"]):
        from benchmarks import v2

        text += v2.section(config, {r["id"]: out / folder(r) for r in config["runs"]}, rows)
    groups = config["groups"]
    pairs = [("All controls against no controls", groups["no-controls"], groups["controls"])] \
        if "controls" in groups else []
    pairs += [(f"Run {r['id']}, {r['name']} ({r['proves']})", groups[r["against"]], [r["id"]])
              for r in config["runs"] if r.get("against")]
    if pairs:
        text += ["## Comparisons", "",
                 "Each cell lists every repeat. No significance is claimed: there are at most two.", ""]
    for title, base, other in pairs:
        text += [f"### {title}", ""]
        body = []
        for label, key in COMPARED:
            a = [rows[i][key] for i in base if i in rows]
            b = [rows[i][key] for i in other if i in rows]
            ka, kb = [v for v in a if v is not None], [v for v in b if v is not None]
            verdict = "n/a"
            if ka and kb:
                # Inside the spread of the repeats is no visible difference.
                apart = min(kb) > max(ka) or max(kb) < min(ka)
                verdict = f"{sum(kb) / len(kb) - sum(ka) / len(ka):+.2f}" if apart \
                    else "inside the repeats' range"
            body.append([label, _span(a), _span(b), verdict])
        text += _table(["Measure", f"Runs {', '.join(map(str, base))}",
                        f"Run {', '.join(map(str, other))}", "Difference of means"], body)

    text += ["## Proofs", ""]
    found = sorted((out / "proofs").glob("*.json"))
    if not found:
        text += ["Not run.", ""]
    for file in found:
        proof = json.loads(file.read_text())
        text += [f"### {proof['name']}", ""]
        text += _table(["Claim", "Result", "What was seen"], [
            [c["claim"], {True: "pass", False: "**FAIL**", None: "not tested"}[c["passed"]],
             c["detail"].replace("|", "/").replace("\n", " ")] for c in proof["checks"]])
    target = out / "report.md"
    target.write_text("\n".join(text))
    (out / "summary.json").write_text(json.dumps(rows, indent=2) + "\n")
    return target


if __name__ == "__main__":
    from benchmarks.run_all import load

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    a = ap.parse_args()
    print(write(load(a.config), a.output))
