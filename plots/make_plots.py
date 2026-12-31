"""Draw queue_depth.png and prefix_kv.png from the saved scrapes of the GPU runs.

`results/` is not in git, so the first call copies the few series that the plots
need to plots/series.json. Without `results/`, the plots come from that file.
"""

import gzip
import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).parent
RUNS = HERE.parent / "results" / "capstone"
SERIES = HERE / "series.json"
INK, MUTED, GRID = "#191919", "#666666", "#e7e7e7"
ORANGE, BLUE = "#f47230", "#257de0"
ENGINES = ("engine-0", "engine-1")


def value(text: str, name: str) -> float | None:
    """The sum over all labels, or None when the page does not have the metric."""
    found = re.findall(rf"^{re.escape(name)}(?:\{{.*\}})? (\S+)$", text, re.M)
    return sum(map(float, found)) if found else None


def collect() -> dict:
    out = {}
    for run in (3, 5, 6, 8, 11):
        folder = next(RUNS.glob(f"run-{run:02d}-*"))
        pages: dict[str, list] = {}
        with gzip.open(folder / "scrapes.jsonl.gz", "rt") as lines:
            for row in map(json.loads, lines):
                if row["text"]:
                    pages.setdefault(row["page"], []).append((row["at"], row["text"]))
        start = min(rows[0][0] for rows in pages.values())

        def series(page: str, name: str) -> list:
            return [[round(at - start, 1), v] for at, text in pages[page]
                    if (v := value(text, name)) is not None]

        last = pages["gateway"][-1][1]
        out[str(run)] = {
            "folder": folder.name,
            "our_queue": series("gateway", "orch_gateway_queue_depth"),
            "vllm_waiting": {e: series(e, "vllm:num_requests_waiting") for e in ENGINES},
            "kv_use": {e: series(e, "vllm:kv_cache_usage_perc") for e in ENGINES},
            "prompt_tokens": {
                kind: float(re.search(rf'^orch_prefix_tokens_total\{{kind="{kind}"\}} (\S+)$', last, re.M)[1])
                for kind in ("prompt", "cached")},
        }
    return out


def both(series: dict, how) -> tuple[list, list]:
    """Scrape n of one worker with scrape n of the other one."""
    pairs = list(zip(series[ENGINES[0]], series[ENGINES[1]]))
    return [a[0] for a, _ in pairs], [how(a[1], b[1]) for a, b in pairs]


def clean(ax, title: str) -> None:
    ax.set_title(title, loc="left", fontsize=11.5, color=INK, pad=10)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0, labelcolor=MUTED)
    ax.spines[["top", "right", "left"]].set_visible(False)


def head(fig, title: str, note: str) -> None:
    fig.suptitle(title, x=0.012, y=0.985, ha="left", fontsize=14.5, fontweight="bold", color=INK)
    fig.text(0.012, 0.015, note, color=MUTED, fontsize=9.5)


def queue_depth(data: dict) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.9), sharey=True, sharex=True)
    for ax, run, title in zip(axes, ("3", "11", "5"), (
            "Run 3: rules off, 5 agents per task", "Run 11: rules on, 5 agents per task",
            "Run 5: rules on, adaptive team size")):
        ax.plot(*both(data[run]["vllm_waiting"], lambda a, b: a + b), color=ORANGE, lw=2)
        if data[run]["our_queue"] and run != "3":       # no queue of ours with the rules off
            ax.plot(*zip(*data[run]["our_queue"]), color=BLUE, lw=2)
        clean(ax, title)
        ax.set_xlabel("Seconds since the first scrape", color=MUTED)
        ax.set_ylim(bottom=0)
    axes[0].set_ylabel("Waiting requests, both workers", color=MUTED)
    fig.legend([plt.Line2D([], [], color=c, lw=2) for c in (ORANGE, BLUE)],
               ["Waiting inside vLLM", "Waiting in our queue"], loc="upper left",
               bbox_to_anchor=(0.006, 0.925), ncols=2, frameon=False)
    head(fig, "With the rules on, requests wait at the gateway and not inside vLLM",
         "Scrapes about 5 s apart, so shorter peaks are not visible. Runs 3 and 11 have the same team size. One run each.")
    fig.subplots_adjust(left=0.055, right=0.985, top=0.77, bottom=0.17, wspace=0.08)
    fig.savefig(HERE / "queue_depth.png", dpi=160, facecolor="white")


def prefix_kv(data: dict) -> None:
    fig, (left, right) = plt.subplots(1, 2, figsize=(13, 4.9), gridspec_kw={"width_ratios": [1.5, 1]})
    for run, colour in (("8", ORANGE), ("5", BLUE)):
        left.plot(*both(data[run]["kv_use"], lambda a, b: 100 * max(a, b)), color=colour, lw=2)
    clean(left, "KV use of the fuller worker, %")
    left.set_ylim(0, 100)
    left.set_xlabel("Seconds since the first scrape", color=MUTED)

    names = {"8": "Run 8", "5": "Run 5", "6": "Run 6"}
    for at, run in enumerate(names):
        t = data[run]["prompt_tokens"]
        new = (t["prompt"] - t["cached"]) / 1e6
        right.bar(at, new, width=0.5, color=ORANGE if run == "8" else BLUE)
        right.text(at, new + 0.03, f"{new:.2f} M", ha="center", color=INK)
    right.set_xticks(range(3), names.values())
    clean(right, "Prompt tokens that vLLM had to compute, millions")
    right.set_ylim(0, 1.75)
    right.grid(False)
    right.set_yticks([])
    fig.legend([plt.Line2D([], [], color=c, lw=5) for c in (ORANGE, BLUE)],
               ["Prefix cache off (run 8)", "Prefix cache on (runs 5 and 6)"], loc="upper left",
               bbox_to_anchor=(0.006, 0.925), ncols=2, frameon=False)
    head(fig, "The shared prefix removed most of the prompt work",
         "The three runs have the same settings, except for the prefix cache. Run 8 ran once.")
    fig.subplots_adjust(left=0.04, right=0.985, top=0.77, bottom=0.17, wspace=0.12)
    fig.savefig(HERE / "prefix_kv.png", dpi=160, facecolor="white")


def main() -> None:
    if RUNS.is_dir():
        SERIES.write_text(json.dumps(collect(), separators=(",", ":")) + "\n")
    data = json.loads(SERIES.read_text())
    plt.rcParams.update({"font.family": ["Helvetica Neue", "Arial", "sans-serif"], "font.size": 10.5})
    queue_depth(data)
    prefix_kv(data)


if __name__ == "__main__":
    main()
