"""Draw the comparison in Part E(b) from the measured totals."""

import csv
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FixedLocator, NullLocator

METHODS = [
    ("Revised simplex", "northwest", "Revised simplex", "#243d73", "o"),
    ("MODI", "northwest", "MODI (NW)", "#ad5611", "s"),
    ("Accelerated MODI", "northwest", "Accelerated MODI", "#7448a1", "^"),
    ("MODI", "least_cost", "MODI (LC)", "#007866", "D"),
    ("CVXPY / HiGHS", "solver", "CVXPY / HiGHS", "#af3451", "P"),
]


def plot_scalability(folder="."):
    folder = Path(folder)
    with (folder / "scalability_summary.csv").open(newline="", encoding="utf-8") as file:
        summary = list(csv.DictReader(file))

    fig, ax = plt.subplots(figsize=(7.6, 3.8))
    fig.subplots_adjust(left=.115, right=.743, top=.945, bottom=.16)
    sizes = sorted({int(row["n"]) for row in summary})
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(min(sizes) / 1.07, max(sizes) * 1.06)
    ax.xaxis.set_major_locator(FixedLocator(sizes))
    ax.set_xticklabels(sizes)
    ax.xaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_major_formatter(lambda y, pos: f"{y:,.0f}" if y >= 1 else f"{y:g}")
    ax.set_xlabel("Problem size n (n factories and n retailers)", labelpad=6)
    ax.set_ylabel("Median total time (ms)", labelpad=6)
    ax.grid(axis="y", color="#dce1e6", lw=.65)
    ax.set_axisbelow(True)
    ax.spines[["top", "right", "left", "bottom"]].set_visible(False)
    ax.tick_params(length=0, pad=5, labelsize=10)
    labels = []
    for name, start, label, color, marker in METHODS:
        points = {int(r["n"]): r["total_ms_median"] for r in summary
                  if r["method"] == name and r["start"] == start}
        y = np.array([float(points[n]) if points.get(n) else np.nan for n in sizes])
        ax.plot(sizes, y, color=color, marker=marker, markersize=6.4, lw=1.8,
                markeredgecolor="white", markeredgewidth=.7)
        if np.isfinite(y[-1]):
            labels.append((y[-1], label, color))
    # I moved the labels apart where two methods finished close to each other.
    ax.margins(y=.085)
    fig.canvas.draw()
    bottom = 0
    for value, label, color in sorted(labels):
        y = ax.transAxes.inverted().transform(ax.transData.transform((sizes[-1], value)))[1]
        height = max(y, bottom)
        ax.annotate(label, xy=(sizes[-1], value), xycoords="data",
                    xytext=(1.04, height), textcoords="axes fraction",
                    color=color, fontsize=10, va="center", ha="left",
                    arrowprops=dict(arrowstyle="-", lw=.9, color=color, shrinkB=4))
        bottom = height + .075
    fig.savefig(folder / "scalability.pdf", bbox_inches="tight", pad_inches=.06)
    return fig


if __name__ == "__main__":
    plt.close(plot_scalability())
