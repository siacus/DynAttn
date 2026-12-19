"""Original pooled autoregressive what-if: covariate specification only."""

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator, PercentFormatter
import numpy as np
import pandas as pd

from fifty_seeds import OUT, BASELINE, run

DEST = OUT
OBSERVED, SYNTHETIC, SALES = "#222831", "#886a44", "#4d6980"
COLORS = {
    BASELINE: "#176ba0",
    "1 pre-period SD": "#b44b20",
    "1.5 pre-period SD": "#743a76",
}
mpl.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.labelcolor": "#2f3c4c",
        "axes.titlecolor": "#182434",
        "axes.titleweight": "bold",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#a6b0bf",
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": "#e1e6ed",
        "grid.linewidth": 0.65,
        "legend.frameon": False,
        "pdf.fonttype": 42,
    }
)
control = pd.read_csv(run.ROOT / "synthetic_control.csv")
fitted = (
    pd.read_csv(OUT / "fitted.csv")
    .groupby(["model", "year"], as_index=False)["mean"]
    .mean()
)
holdout = pd.read_csv(OUT / "validation_by_seed.csv")
holdout = holdout.loc[
    holdout.origin.eq(1984)
    & holdout.state.eq("California")
    & holdout.protocol.eq("rolling one-step")
]
holdout = holdout.groupby(["model", "year"], as_index=False)[["mean", "actual"]].mean()
paths = pd.read_csv(OUT / "by_year.csv")
fig, panels = plt.subplots(2, 2, figsize=(12, 8.3), layout="constrained")
fig.supxlabel("Year", color="#2f3c4c")
ax, val = panels[0]
ax.set_title("Pre-intervention fit and synthetic control", loc="left")
pre = control[control.year.le(1988)]
ax.plot(pre.year, pre.california, color=OBSERVED, lw=2, label="Observed California")
ax.plot(
    pre.year,
    pre.synthetic,
    color=SYNTHETIC,
    lw=1.6,
    ls="-.",
    label="Synthetic California",
)
for arm, color, ls, name in (("DynAttn", COLORS[BASELINE], "-", "DynAttn"),):
    f = fitted[fitted.model.eq(arm)]
    ax.plot(f.year, f["mean"], color=color, ls=ls, lw=1.6, label=name)
ax.set_xticks([1970, 1975, 1980, 1985, 1988])
ax.set_ylabel("Packs per capita")
ax.legend(loc="lower left", fontsize=9)

val.set_title("Pre-intervention holdout", loc="left")
h = holdout[holdout.model.eq("DynAttn")]
val.plot(
    h.year,
    h.actual,
    "o-",
    color=OBSERVED,
    lw=1.6,
    ms=4,
    mfc="white",
    label="Observed California",
)
for arm, color, ls, name in (("DynAttn", COLORS[BASELINE], "-", "DynAttn"),):
    h = holdout[holdout.model.eq(arm)]
    val.plot(
        h.year, h["mean"], color=color, ls=ls, lw=1.8, marker="o", ms=3, label=name
    )
val.set_xticks([1985, 1986, 1987, 1988])
val.set_ylabel("Packs per capita")
val.legend(loc="lower left", fontsize=9)

ax, risk = panels[1]
ax.set_title("Post-1988 predictive means", loc="left")
risk.set_title("Probability of falling below 50 packs by year", loc="left")
observed = control.query("year >= 1988")
ax.plot(
    observed.year,
    observed.california,
    "o-",
    mfc="white",
    ms=3.1,
    color=OBSERVED,
    lw=1.55,
    label="Observed California",
    zorder=4,
)
ax.plot(
    observed.year,
    observed.synthetic,
    color=SYNTHETIC,
    ls="-.",
    lw=1.55,
    label="Synthetic California",
    zorder=3,
)
origin = observed.california.iloc[0]
for scenario, color in COLORS.items():
    p = paths[paths.model.eq("DynAttn") & paths.scenario.eq(scenario)]
    label = "Baseline, DynAttn" if scenario == BASELINE else scenario
    ax.plot(
        np.r_[1988, p.year], np.r_[origin, p["mean"]], color=color, lw=2, label=label
    )
    risk.plot(p.year, p.prob_ever_below, color=color, lw=2, label=label)
ax.axhline(50, color="#8295a5", ls=":", lw=1)
ax.set_ylabel("Packs per capita")
ax.legend(loc="lower left", fontsize=8, ncol=2, columnspacing=0.8, handlelength=1.9)
risk.set_ylabel("Cumulative probability")
risk.set_ylim(-0.03, 1.04)
risk.yaxis.set_major_formatter(PercentFormatter(1))
risk.yaxis.set_major_locator(MultipleLocator(0.25))
risk.legend(loc="upper left", fontsize=9)
for a in (ax, risk):
    a.set_xticks([1988, 1991, 1994, 1997, 2000])
for ext in ("pdf", "png"):
    fig.savefig(
        DEST / f"tobacco_prop99_covariates_fifty.{ext}", dpi=220, facecolor="white"
    )
