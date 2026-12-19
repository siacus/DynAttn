"""Figures for the Proposition 99 Jackknife+ analysis, independent of LaTeX."""

from pathlib import Path


import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator
import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent / "jackknife"
INK = "#122c42"
TEXT = "#39566b"
GRAY = "#647a8a"
PALE = "#e7edf1"
ACCENT = "#b24422"
COLORS = {"DynAttn": "#006c80", "SCM": "#684994"}
LABELS = {"DynAttn": "DynAttn", "SCM": "Synthetic control"}
plt.rcParams.update(
    {
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.spines.bottom": False,
        "pdf.fonttype": 42,
        "axes.axisbelow": True,
        "text.color": INK,
        "axes.labelcolor": TEXT,
        "xtick.color": TEXT,
        "ytick.color": INK,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "font.family": "DejaVu Sans",
    }
)


def number(x):
    return f"{x:.2f}".replace("-", "−")


def save(fig, folder, name):
    for ext in ("png", "pdf"):
        fig.savefig(folder / f"{name}.{ext}", dpi=190, facecolor="white")
    plt.close(fig)


def overview(summary, pairs, folder):
    fig = plt.figure(figsize=(11.8, 8.3))
    fig.text(
        0.06,
        0.935,
        "Proposition 99  /  California cigarette sales",
        fontsize=18,
        weight="bold",
    )
    fig.text(
        0.06,
        0.891,
        "Average annual effect over 1989–2000, in packs per capita. Negative estimates indicate lower sales.",
        color=TEXT,
        fontsize=11,
    )
    fig.text(
        0.06,
        0.818,
        "A    Sensitivity to omitting one donor",
        weight="bold",
        fontsize=13,
    )
    fig.text(
        0.06,
        0.777,
        "Each dot omits one of 38 donors. Diamonds show the estimate using all 38 donors.",
        color=TEXT,
    )
    ax = fig.add_axes([0.206, 0.557, 0.54, 0.175])
    ax.set(
        xlim=(-21, -7),
        ylim=(-0.55, 1.55),
        yticks=[1, 0],
        yticklabels=list(LABELS.values()),
    )
    ax.xaxis.set_major_locator(MultipleLocator(2))
    ax.grid(axis="x", color=PALE)
    for i, (model, color) in enumerate(COLORS.items()):
        row = summary.loc[model]
        y = 1 - i
        vals = pairs[pairs.method == model].ca_gap.to_numpy()
        ax.scatter(
            vals,
            y + np.random.default_rng(31).uniform(-0.17, 0.17, len(vals)),
            color=color,
            alpha=0.58,
            s=21,
            lw=0,
        )
        ax.scatter(
            row.full_pool_estimate,
            y,
            marker="D",
            color=INK,
            s=68,
            edgecolors="white",
            linewidth=1.1,
            zorder=4,
        )
        ax.text(
            1.055,
            y + 0.105,
            f"Full pool   {number(row.full_pool_estimate)}",
            transform=ax.get_yaxis_transform(),
            weight="bold",
            va="center",
            color=color,
        )
        ax.text(
            1.055,
            y - 0.17,
            f"Range   {number(vals.min())} to {number(vals.max())}",
            transform=ax.get_yaxis_transform(),
            va="center",
            color=TEXT,
        )
    fig.add_artist(
        Line2D([0.06, 0.95], [0.49, 0.49], color=PALE, transform=fig.transFigure)
    )
    fig.text(
        0.06,
        0.438,
        "B    Jackknife+ intervals for the average effect",
        weight="bold",
        fontsize=13,
    )
    fig.text(
        0.06,
        0.396,
        "The intervals also use prediction errors for the held-out controls. The horizontal scale changes between panels.",
        color=TEXT,
    )
    ax = fig.add_axes([0.206, 0.159, 0.54, 0.196])
    ax.set(
        xlim=(-100, 80),
        ylim=(-0.59, 1.59),
        yticks=[1, 0],
        yticklabels=list(LABELS.values()),
    )
    ax.xaxis.set_major_locator(MultipleLocator(20))
    ax.grid(axis="x", color=PALE)
    ax.axvline(0, color=ACCENT, lw=1.15, ls="--")
    for i, (model, color) in enumerate(COLORS.items()):
        row = summary.loc[model]
        y = 1 - i
        for level, width in [(95, 1.5), (90, 6)]:
            lo, hi = row[f"lower_{level}"], row[f"upper_{level}"]
            ax.plot([lo, hi], [y, y], lw=width, solid_capstyle="butt", color=color)
            if level == 95:
                ax.vlines([lo, hi], y - 0.07, y + 0.07, color=color, lw=1.45)
            ax.text(
                1.055,
                y + (0.135 if level == 95 else -0.135),
                f"{level}%   [{number(lo)}, {number(hi)}]",
                transform=ax.get_yaxis_transform(),
                color=color,
                va="center",
            )
        ax.scatter(
            row.full_pool_estimate,
            y,
            marker="D",
            color=INK,
            s=68,
            edgecolors="white",
            linewidth=1.1,
            zorder=4,
        )
    fig.text(
        0.06,
        0.079,
        "Heavy lines show nominal 90% intervals, thin lines show 95% intervals. The dashed line marks zero.",
        color=TEXT,
        fontsize=9.4,
    )
    fig.text(
        0.06,
        0.046,
        "Both targets in each pair use the same 37 donors. Coverage depends on joint exchangeability of the paired errors across states.",
        color=TEXT,
        fontsize=9.4,
    )
    save(fig, folder, "tobacco_jackknife")


def by_state(pairs, folder):
    states = (
        pairs[pairs.method == "DynAttn"].sort_values("radius", ascending=False).held_out
    )
    fig, axes = plt.subplots(1, 2, figsize=(12, 12.5), sharey=True)
    fig.subplots_adjust(left=0.194, right=0.96, top=0.865, bottom=0.094, wspace=0.12)
    fig.text(
        0.06, 0.948, "California and each held-out control", fontsize=18, weight="bold"
    )
    fig.text(
        0.06,
        0.911,
        "Each dot estimates the average annual effect in California. The line extends by the absolute average error for the paired state.",
        color=TEXT,
    )
    for ax, (model, color) in zip(axes, COLORS.items()):
        t = pairs[pairs.method == model].set_index("held_out").loc[states]
        y = np.arange(len(t))
        for j in y[::2]:
            ax.axhspan(j - 0.5, j + 0.5, color="#f3f7f9", lw=0, zorder=-2)
        ax.hlines(y, t.lower, t.upper, color=color, alpha=0.86, lw=1.55)
        ax.axvline(0, color=ACCENT, lw=1, ls="--")
        ax.scatter(t.ca_gap, y, s=22, color=INK, edgecolors="white", lw=0.6, zorder=4)
        ax.set(
            xlim=(-95, 80),
            xticks=np.arange(-80, 81, 20),
            yticks=y,
            yticklabels=states,
            ylim=(len(t) - 0.5, -0.5),
            xlabel="Packs per capita per year",
        )
        ax.set_title(LABELS[model], color=color, weight="bold", loc="left", pad=12)
        ax.set_title(
            f"{(t.upper < 0).sum()} of 38 entirely below zero",
            color=TEXT,
            loc="right",
            fontsize=9.2,
            pad=12,
        )
        ax.grid(axis="x", color=PALE, lw=0.7)
    fig.text(
        0.06,
        0.035,
        "Rows are ordered by the absolute average error for DynAttn, 1989–2000. Each line contributes a pair of endpoints to Jackknife+.",
        color=TEXT,
        fontsize=9.6,
    )
    save(fig, folder, "tobacco_jackknife_pairs")


if __name__ == "__main__":
    summary = pd.read_csv(OUT / "summary.csv").set_index("method")
    pairs = pd.read_csv(OUT / "paired_results.csv")
    overview(summary, pairs, OUT)
    by_state(pairs, OUT)
