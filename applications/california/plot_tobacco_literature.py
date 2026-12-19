"""Annual Proposition 99 sales gaps from fitted trajectories and two source tables."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "donors"
YEARS = np.arange(1989, 2001)


def annual_gaps():
    dyn = pd.read_csv(
        ROOT / "donors/effects_independent.csv",
        index_col="year",
    ).loc[YEARS]
    scm = pd.read_csv(
        ROOT / "donors/scm_1988_California.csv",
        index_col="year",
    ).loc[YEARS]
    np.testing.assert_allclose(dyn.actual, scm.actual)
    np.testing.assert_allclose(dyn.effect, dyn.actual - dyn.counterfactual)

    # Hsiao and Zhou, Louisiana State University WP 2018-02, Table 8, "Actual" and "CCE".
    # https://www.lsu.edu/business/economics/files/workingpapers/pap18_02.pdf#page=30
    actual = np.array(
        [82.4, 77.8, 68.7, 67.5, 63.4, 58.6, 56.4, 54.5, 53.8, 52.3, 47.2, 41.6]
    )
    cce = np.array(
        [84.6, 79.9, 71.9, 70.1, 67.5, 62.6, 62.4, 62.8, 62.3, 60.7, 58.9, 54.8]
    )
    np.testing.assert_array_equal(actual, dyn.actual.round(1))

    # Cao and Dowd, arXiv:1902.07343v4, Table S.6, "CA" (annual effects).
    # https://arxiv.org/pdf/1902.07343v4#page=80
    ca = [
        0.08,
        3.72,
        -3.76,
        -3.42,
        -7.61,
        -10.91,
        -12.83,
        -13.08,
        -14.91,
        -16.08,
        -18.96,
        -15.49,
    ]
    gaps = pd.DataFrame(
        {
            "DynAttn": dyn.effect,
            "Hsiao & Zhou (CCE)": actual - cce,
            "Cao & Dowd": ca,
            "Refitted SCM": scm.actual - scm["mean"],
        },
        index=YEARS,
    )

    return gaps


def main():
    gaps = annual_gaps()
    print(pd.DataFrame({"1989–2000 mean": gaps.mean(), "2000": gaps.loc[2000]}))
    plt.rcParams.update(
        {"font.size": 10, "pdf.fonttype": 42, "axes.unicode_minus": True}
    )
    fig, ax = plt.subplots(figsize=(9.4, 3.65))
    fig.subplots_adjust(left=0.076, right=0.710, bottom=0.102, top=0.985)
    ax.set(
        xlim=(1988.86, 2000.12),
        ylim=(-27.6, 5.1),
        xticks=YEARS,
        yticks=np.arange(-25, 6, 5),
        ylabel="Annual effect (packs per capita)",
    )
    ax.spines[:].set_visible(False)
    ax.tick_params(axis="both", length=0, pad=5, labelsize=9.5, colors="#34475a")
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#dce3ea", linewidth=0.65)
    ax.axhline(0, color="#718393", lw=1)
    styles = [
        ("#163e72", "o", "-", -10.3),
        ("#007970", "D", (0, (3, 2)), -13.6),
        ("#b34b06", "^", (0, (6, 2)), -16.9),
        ("#775299", "s", (0, (4, 1.5, 1, 1.5)), -25.43),
    ]
    for i, (label, (color, marker, ls, ypos)) in enumerate(zip(gaps, styles)):
        series = gaps[label]
        ax.plot(
            YEARS,
            series,
            color=color,
            ls=ls,
            marker=marker,
            lw=2 if i == 0 else 1.45,
            mew=0.7,
            mec="white",
            ms=5.4 if i == 0 else 4.9,
            zorder=6 - i,
        )
        last = series.loc[2000]
        ax.plot(
            [2000, 2000.4, 2000.6],
            [last, ypos, ypos],
            color=color,
            lw=0.95,
            clip_on=False,
        )
        kw = dict(
            va="center",
            color=color,
            weight="bold" if i == 0 else "normal",
            transform=ax.get_yaxis_transform(),
            fontsize=10,
        )
        ax.text(1.052, ypos, label, **kw)
        ax.text(
            1.445,
            ypos,
            f"−{abs(last):.2f}" if last < 0 else f"{last:.2f}",
            ha="right",
            **kw,
        )
    OUTPUT.mkdir(exist_ok=True, parents=True)
    fig.savefig(
        OUTPUT / "tobacco_effects_literature.pdf",
        bbox_inches="tight",
        pad_inches=0.04,
        metadata={
            "Title": "Annual estimates of the effect of Proposition 99 on California cigarette sales"
        },
    )
    plt.close(fig)


if __name__ == "__main__":
    main()
