# Part C: report figure for the error analysis.
# Left: test RMSLE by trip length for two configurations.
# Right: share of test trips vs share of total squared error, by trip length (after model).
# Usage: python partC_plots.py chrono clean wx "Part A baseline" "Best model"
#
# Written with the help of Claude (Anthropic's AI assistant).
# Experiments chosen and results checked by Jason Kaminski.

import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RESULTS = "results"
BLUE, ORANGE = "#257de0", "#f47230"          # categorical slots 1 and 2 (validated)
INK, INK2, GRID = "#191919", "#666666", "#e5e5e5"
BUCKETS = [0, 300, 600, 1200, 2400, 3600, np.inf]
LABELS = ["<5", "5-10", "10-20", "20-40", "40-60", ">60"]


def load(split, name):
    z = np.load(f"{RESULTS}/pred_{split}_{name}.npz", allow_pickle=True)
    return z["y"], z["pred"]


def by_bucket(y, pred):
    dur = np.expm1(y)
    b = pd.cut(dur, BUCKETS, labels=LABELS, right=False)
    e2 = (pred - y) ** 2
    df = pd.DataFrame({"b": b, "e2": e2})
    g = df.groupby("b", observed=False)
    return (np.sqrt(g.e2.mean()), g.size() / len(df), g.e2.sum() / e2.sum())


def style(ax):
    for s in ["top", "right", "left"]:
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(INK2)
    ax.tick_params(colors=INK2, length=0)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def bars(ax, x, vals, offset, color, label, fmt):
    rects = ax.bar(x + offset, vals, width=0.38, color=color, label=label,
                   edgecolor="white", linewidth=1.5)
    for r, v in zip(rects, vals):
        ax.annotate(fmt(v), (r.get_x() + r.get_width() / 2, r.get_height()),
                    xytext=(0, 2), textcoords="offset points", ha="center", va="bottom",
                    fontsize=7, color=INK2)


def main(split, before, after, before_label, after_label):
    y0, p0 = load(split, before)
    y1, p1 = load(split, after)
    r0, _, _ = by_bucket(y0, p0)
    r1, trip_share, err_share = by_bucket(y1, p1)
    x = np.arange(len(LABELS))

    fig, (a, b) = plt.subplots(1, 2, figsize=(9, 3.4), dpi=200)
    style(a)
    style(b)
    bars(a, x, r0.values, -0.2, BLUE, before_label, lambda v: f"{v:.2f}")
    bars(a, x, r1.values, 0.2, ORANGE, after_label, lambda v: f"{v:.2f}")
    a.set_title("Test RMSLE by actual trip length", loc="left", fontsize=10, color=INK)
    a.set_xticks(x, LABELS)
    a.set_xlabel("trip length (minutes)", color=INK2, fontsize=8)
    a.set_ylabel("RMSLE", color=INK2, fontsize=8)
    a.legend(frameon=False, fontsize=8, labelcolor=INK)

    bars(b, x, 100 * trip_share.values, -0.2, BLUE, "share of test trips", lambda v: f"{v:.0f}%")
    bars(b, x, 100 * err_share.values, 0.2, ORANGE, "share of squared error", lambda v: f"{v:.0f}%")
    b.set_title(f"Where the error comes from ({after_label.lower()})", loc="left", fontsize=10, color=INK)
    b.set_xticks(x, LABELS)
    b.set_xlabel("trip length (minutes)", color=INK2, fontsize=8)
    b.set_ylabel("percent", color=INK2, fontsize=8)
    b.legend(frameon=False, fontsize=8, labelcolor=INK)

    fig.tight_layout()
    out = f"{RESULTS}/fig_errors_{split}_{before}_vs_{after}.png"
    fig.savefig(out, facecolor="white")
    print(out)


if __name__ == "__main__":
    main(*sys.argv[1:6])
