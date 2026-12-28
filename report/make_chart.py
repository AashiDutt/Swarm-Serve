"""Draw report/images/summary.png from report/summary.json (a copy of the run's own file)."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).parent
INK, MUTED, GRID, BASE = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
LARGE, SMALL = "#f47230", "#257de0"
LABELS = {
    12: "12  Very little memory, controls off", 3: "3  Controls off", 4: "4  Controls off (repeat)",
    11: "11  All gateway rules, teams of 5", 2: "2  One large worker, controls off",
    8: "8  Full system, no prefix cache", 9: "9  Full system, maximum reservation", 13: "13  Teams of 2, controls off",
    15: "15  One agent, controls off", 10: "10  Full system, first come first served",
    14: "14  Teams of 2, controls on", 7: "7  Full system, simple routing",
    5: "5  Full system", 6: "6  Full system (repeat)",
}


def main() -> None:
    raw = json.loads((HERE / "summary.json").read_text())
    rows = raw.get("runs", raw) if isinstance(raw, dict) else raw
    rows = {int(k): v for k, v in rows.items()} if isinstance(rows, dict) else {r["id"]: r for r in rows}
    order = list(LABELS)[::-1]
    y = range(len(order))
    colour = [LARGE if rows[i]["mean_agents"] == 5 else SMALL for i in order]
    plt.rcParams.update({"font.family": ["Helvetica Neue", "Arial", "sans-serif"], "font.size": 11})
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 6.6), sharey=True, gridspec_kw={"wspace": 0.08})
    for ax, key, title, fmt in (
        (axes[0], "solved_in_slo", "Tasks solved in time (more is better)", "{:.0f}"),
        (axes[1], "ttft_p95_s", "Live p95 wait for the first word, seconds (less is better)", "{:.1f}"),
    ):
        values = [rows[i][key] for i in order]
        ax.barh(y, values, height=0.62, color=colour, zorder=2)
        for at, value in zip(y, values):
            ax.text(value + max(values) * 0.012, at, fmt.format(value), va="center", color=INK,
                    zorder=4, bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.2})
        ax.set_title(title, loc="left", fontsize=12, color=INK, pad=10)
        ax.set_xlim(0, max(values) * 1.1)
        ax.grid(axis="x", color=GRID, linewidth=0.8, zorder=0)
        ax.tick_params(length=0, labelcolor=MUTED)
        for side in ("top", "right", "bottom"):
            ax.spines[side].set_visible(False)
        ax.spines["left"].set_color(BASE)
    axes[0].set_yticks(list(y), [LABELS[i] for i in order], color=INK)
    axes[1].axvline(1.793, color=MUTED, linewidth=1, linestyle=(0, (4, 3)), zorder=3)
    axes[1].text(2.3, len(order) - 0.42, "target 1.79 s", color=MUTED, fontsize=10, va="bottom")
    fig.legend([plt.Rectangle((0, 0), 1, 1, color=c) for c in (LARGE, SMALL)],
               ["Teams of 5 agents", "Small teams (mean 1 to 2 agents)"],
               loc="upper left", bbox_to_anchor=(0.012, 0.935), ncols=2, frameon=False)
    fig.suptitle("Small teams solved more tasks and waited less, with or without the gateway rules",
                 x=0.016, y=0.985, ha="left", fontsize=15, fontweight="bold", color=INK)
    fig.text(0.016, 0.012, "Nine teams on one RTX A6000. Run 1 (one team) is not shown. Each bar is one run.",
             color=MUTED, fontsize=10)
    fig.subplots_adjust(left=0.265, right=0.985, top=0.83, bottom=0.085)
    fig.savefig(HERE / "images/summary.png", dpi=170, facecolor="white")


if __name__ == "__main__":
    main()
