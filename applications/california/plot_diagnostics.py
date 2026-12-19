from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

output = Path(__file__).resolve().parent
root = output / "donors"
pre = pd.read_csv(root / "pre_paths.csv").set_index("year")
scmv = pd.read_csv(root / "scm_1984_California.csv").set_index("year")
pre_years = pre.index.to_numpy()
holdout = np.arange(1985, 1989)
anchor = pre.loc[1984, "actual"]
forecast = []
for f in sorted((root / "fits/1984/California").glob("*.csv")):
    y = pd.read_csv(f).set_index("year").loc[holdout]
    forecast.append(
        anchor * np.exp(np.cumsum(y.mu.to_numpy() + 0.5 * y.sigma.to_numpy() ** 2))
    )
assert len(forecast) == 10
val_mean = np.mean(forecast, axis=0)
ma = pd.read_csv(root / "pre_validation.csv")
for i, err in enumerate(
    [
        pre.actual - pre.dynattn,
        pre.actual - pre.scm,
        pre.loc[holdout, "actual"] - val_mean,
        pre.loc[holdout, "actual"] - scmv.loc[holdout, "mean"],
    ]
):
    np.testing.assert_allclose(
        [np.sqrt(np.mean(err**2)), np.mean(np.abs(err))],
        ma.loc[i, ["rmse", "mae"]].astype(float),
        atol=1e-10,
        rtol=1e-10,
    )
print("All 4 RMSE and MAE values retained")
rows = pd.read_csv(root / "uncertainty_sensitivity.csv").to_dict("records")
rho = rows[1]["rho"]

plt.rcParams.update({"font.size": 10})
fig, axes = plt.subplot_mosaic(
    [["pre", "val"], ["bands", "bands"]],
    figsize=(12, 7.4),
    height_ratios=[1.13, 0.87],
    layout="constrained",
)
for key, years, estimate, control, label, title in [
    (
        "pre",
        pre_years,
        pre.dynattn,
        pre.scm,
        "DynAttn: anchored in 1974",
        "Pre-intervention reconstruction",
    ),
    (
        "val",
        holdout,
        val_mean,
        scmv.loc[holdout, "mean"],
        "DynAttn",
        "Pre holdout: both fitted through 1984",
    ),
]:
    ax = axes[key]
    ax.plot(years, pre.loc[years, "actual"], "o-", color="black", label="Observed")
    ax.plot(years, estimate, color="#0072b2", label=label)
    ax.plot(years, control, "--", color="#009e73", label="SCM")
    ax.set(title=title, ylabel="Packs per capita")
    ax.legend(fontsize=8)
axes["val"].set_xticks(holdout)
ax = axes["bands"]
for i, row in enumerate(rows):
    ax.errorbar(
        row["average_effect"],
        i,
        xerr=[
            [row["average_effect"] - row["average_lower"]],
            [row["average_upper"] - row["average_effect"]],
        ],
        fmt="o",
        capsize=4,
    )
ax.axvline(0, color="black", lw=0.8)
ax.set(
    yticks=range(3),
    yticklabels=[
        "Independent innovations",
        f"Pre-estimated AR(1): {rho:.2f}",
        "AR(1) sensitivity: 0.50",
    ],
    xlabel="Mean post effect (packs per capita)",
    title="95% conditional bands: dependence sensitivity",
)
ax.margins(y=0.15)
for ax in axes.values():
    ax.grid(alpha=0.2)
fig.suptitle("Counterfactual diagnostics and uncertainty", fontsize=14)
fig.savefig(output / "tobacco_causal_diagnostics.pdf", dpi=170)
plt.close(fig)
