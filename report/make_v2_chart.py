"""Draw report/images/v2.png from report/session2/v2-summary.json."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).parent
INK, MUTED, GRID, BASE = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
V2, OTHER = "#257de0", "#a9a9a9"
LABELS = {1: "S1  One agent, controls off", 2: "S2  One agent, controls on", 7: "S7  S2 again",
          3: "S3  Five agents, same work", 4: "S4  Divided work, controls off",
          5: "S5  Divided work, controls on", 6: "S6  S5 and adaptive scheduler", 8: "S8  S6 again"}
#: Total tokens in millions, from the cost table of session2/v2.md.
TOKENS = {1: 2.950, 2: 2.657, 3: 4.516, 4: 3.194, 5: 3.343, 6: 2.075, 7: 2.775, 8: 2.279}


def main() -> None:
    raw = json.loads((HERE / "session2/v2-summary.json").read_text())
    rows = raw.get("runs", raw) if isinstance(raw, dict) else raw
    solved = ({int(k): v for k, v in rows.items()} if isinstance(rows, dict) else {r["id"]: r for r in rows})
    order = list(LABELS)[::-1]
    plt.rcParams.update({"font.family": ["Helvetica Neue", "Arial", "sans-serif"], "font.size": 11})
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.9), sharey=True, gridspec_kw={"wspace": 0.08})
    for ax, values, title, fmt in (
        (axes[0], [solved[i]["solved_in_slo"] for i in order], "Tasks solved in time, of 32 (more is better)", "{:.0f}"),
        (axes[1], [TOKENS[i] for i in order], "Total tokens, millions (less is better)", "{:.2f}"),
    ):
        ax.barh(range(len(order)), values, height=0.62, zorder=2, color=[V2 if i in (6, 8) else OTHER for i in order])
        for at, value in enumerate(values):
            ax.text(value + max(values) * 0.012, at, fmt.format(value), va="center", color=INK)
        ax.set_title(title, loc="left", fontsize=12, color=INK, pad=10)
        ax.set_xlim(0, max(values) * 1.12)
        ax.grid(axis="x", color=GRID, linewidth=0.8, zorder=0)
        ax.tick_params(length=0, labelcolor=MUTED)
        for side in ("top", "right", "bottom"):
            ax.spines[side].set_visible(False)
        ax.spines["left"].set_color(BASE)
    axes[0].set_yticks(range(len(order)), [LABELS[i] for i in order], color=INK)
    fig.suptitle("Divided work with the adaptive scheduler used the fewest tokens", x=0.016, y=0.975,
                 ha="left", fontsize=15, fontweight="bold", color=INK)
    fig.text(0.016, 0.02, "Blue: the full V2 system. Each bar is one run. The same setup differs by up to 4 tasks "
             "between runs.", color=MUTED, fontsize=10)
    fig.subplots_adjust(left=0.235, right=0.985, top=0.83, bottom=0.13)
    fig.savefig(HERE / "images/v2.png", dpi=170, facecolor="white")


if __name__ == "__main__":
    main()
