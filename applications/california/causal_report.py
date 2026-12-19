"""Observed-minus-counterfactual effects; no post outcome used to fit the base."""

import json

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import run
from fifty_seeds import SEEDS

ROOT = run.ROOT / "donors"
CA = "California"
POST = np.arange(1989, 2001)


def read(target, origin, seeds):
    return pd.concat(
        [
            pd.read_csv(ROOT / f"fits/{origin}/{target.replace(' ', '_')}/{s}.csv")
            for s in seeds
        ],
        ignore_index=True,
    )


def mean_path(g, base):
    return base * np.exp(np.cumsum(g.mu.to_numpy() + 0.5 * g.sigma.to_numpy() ** 2))


def rms(x):
    return float(np.sqrt(np.mean(np.asarray(x) ** 2)))


def main():
    sales = run.load_data()
    d = read(CA, 1988, SEEDS)
    d.to_csv(ROOT / "california_parameters.csv", index=False)
    post = d[d.year > 1988]
    pre = d[d.year <= 1988]
    z = (pre.actual_growth - pre.mu) / pre.sigma
    pre_avg = pre.assign(z=z).groupby("year").z.mean().to_numpy()
    pc = pre_avg - pre_avg.mean()
    rho = float(np.clip(np.dot(pc[1:], pc[:-1]) / np.dot(pc[:-1], pc[:-1]), -0.8, 0.8))
    actual = sales.loc[POST, CA].to_numpy()
    base = sales.loc[1988, CA]
    rng = np.random.default_rng(98113)
    noise = rng.normal(size=(4096, 12))
    scenarios = {}
    rows = []
    for label, r in [
        ("independent", 0.0),
        ("pre_estimated_AR1", rho),
        ("positive_AR1_sensitivity", 0.5),
    ]:
        corr = r ** np.abs(np.arange(12)[:, None] - np.arange(12)[None, :])
        chol = np.linalg.cholesky(corr)
        eps = noise @ chol.T
        paths = []
        means = []
        for seed, g in post.groupby("seed"):
            g = g.sort_values("year")
            mu = g.mu.to_numpy()
            sd = g.sigma.to_numpy()
            cov = corr * np.outer(sd, sd)
            variances = np.array([cov[:h, :h].sum() for h in range(1, 13)])
            means.append(base * np.exp(np.cumsum(mu) + 0.5 * variances))
            paths.append(base * np.exp(np.cumsum(mu + sd * eps, axis=1)))
        paths = np.concatenate(paths)
        mean = np.mean(means, axis=0)
        effects = actual - paths
        avg = effects.mean(1)
        lower, upper = np.quantile(paths, [0.025, 0.975], axis=0)
        frame = pd.DataFrame(
            dict(
                year=POST,
                actual=actual,
                counterfactual=mean,
                lower=lower,
                upper=upper,
                effect=actual - mean,
                effect_lower=actual - upper,
                effect_upper=actual - lower,
                cumulative_effect=np.cumsum(actual - mean),
                cumulative_lower=np.quantile(np.cumsum(effects, axis=1), 0.025, axis=0),
                cumulative_upper=np.quantile(np.cumsum(effects, axis=1), 0.975, axis=0),
            )
        )
        frame.to_csv(ROOT / f"effects_{label}.csv", index=False)
        scenarios[label] = frame
        rows.append(
            dict(
                assumption=label,
                rho=r,
                average_effect=float(np.mean(actual - mean)),
                average_lower=float(np.quantile(avg, 0.025)),
                average_upper=float(np.quantile(avg, 0.975)),
                effect_2000=float(actual[-1] - mean[-1]),
                counterfactual_2000=float(mean[-1]),
                pointwise_excludes_zero=int(
                    ((frame.effect_lower > 0) | (frame.effect_upper < 0)).sum()
                ),
            )
        )
    pd.DataFrame(rows).to_csv(ROOT / "uncertainty_sensitivity.csv", index=False)
    # Same fixed-origin rollout protocol for pre reconstruction and pre holdout.
    pre_paths = np.array(
        [
            mean_path(g.sort_values("year"), sales.loc[1974, CA])
            for _, g in pre.groupby("seed")
        ]
    )
    pre_mean = pre_paths.mean(0)
    pre_years = np.arange(1975, 1989)
    val = read(CA, 1984, SEEDS[:10])
    v = val[val.year.between(1985, 1988)]
    val_mean = np.mean(
        [
            mean_path(g.sort_values("year"), sales.loc[1984, CA])
            for _, g in v.groupby("seed")
        ],
        axis=0,
    )
    scm = pd.read_csv(ROOT / "scm_1988_California.csv").set_index("year")
    scmv = pd.read_csv(ROOT / "scm_1984_California.csv").set_index("year")
    metrics = []
    for name, period, obs, pred in [
        ("DynAttn", "pre reconstruction 1975-1988", sales.loc[pre_years, CA], pre_mean),
        (
            "SCM",
            "pre reconstruction 1975-1988",
            sales.loc[pre_years, CA],
            scm.loc[pre_years, "mean"],
        ),
        ("DynAttn", "pre holdout 1985-1988", sales.loc[1985:1988, CA], val_mean),
        (
            "SCM",
            "pre holdout 1985-1988",
            sales.loc[1985:1988, CA],
            scmv.loc[1985:1988, "mean"],
        ),
    ]:
        metrics.append(
            dict(
                model=name,
                period=period,
                rmse=rms(np.asarray(obs) - pred),
                mae=float(np.mean(np.abs(np.asarray(obs) - pred))),
            )
        )
    pd.DataFrame(metrics).to_csv(ROOT / "pre_validation.csv", index=False)
    pd.DataFrame(
        dict(
            year=pre_years,
            actual=sales.loc[pre_years, CA].to_numpy(),
            dynattn=pre_mean,
            scm=scm.loc[pre_years, "mean"].to_numpy(),
        )
    ).to_csv(ROOT / "pre_paths.csv", index=False)
    info = dict(
        uncertainty=rows,
        pre_metrics=metrics,
        scm_average_effect=float((sales.loc[POST, CA] - scm.loc[POST, "mean"]).mean()),
        scm_effect_2000=float(sales.loc[2000, CA] - scm.loc[2000, "mean"]),
    )
    (ROOT / "summary.json").write_text(json.dumps(info, indent=2))
    print(json.dumps(info, indent=2))
    plt.rcParams.update({"font.size": 10})
    fig, axes = plt.subplots(3, 1, figsize=(10, 10), sharex=True, layout="constrained")
    f = scenarios["independent"]
    axes[0].plot(
        POST, f.counterfactual, color="#0072b2", label="DynAttn counterfactual"
    )
    axes[0].fill_between(
        POST,
        f.lower,
        f.upper,
        color="#0072b2",
        alpha=0.18,
        label="95% conditional predictive band",
    )
    axes[0].plot(POST, actual, "o-", color="black", label="Observed California")
    axes[0].plot(
        POST,
        scm.loc[POST, "mean"],
        "--",
        color="#009e73",
        label="SCM (refitted, pre covariates)",
    )
    axes[0].set(
        ylabel="Packs per capita", title="Observed sales and untreated counterfactual"
    )
    axes[0].legend(fontsize=8)
    axes[1].plot(POST, f.effect, color="#0072b2", label="Observed minus DynAttn")
    axes[1].fill_between(
        POST, f.effect_lower, f.effect_upper, color="#0072b2", alpha=0.18
    )
    axes[1].plot(
        POST,
        actual - scm.loc[POST, "mean"],
        "--",
        color="#009e73",
        label="Observed minus SCM",
    )
    axes[1].set(ylabel="Packs per capita", title="Annual treatment-effect estimate")
    axes[1].axhline(0, color="black", lw=0.8)
    axes[1].legend(fontsize=8)
    axes[2].plot(POST, f.cumulative_effect, color="#0072b2")
    axes[2].fill_between(
        POST, f.cumulative_lower, f.cumulative_upper, color="#0072b2", alpha=0.18
    )
    axes[2].plot(POST, np.cumsum(actual - scm.loc[POST, "mean"]), "--", color="#009e73")
    axes[2].axhline(0, color="black", lw=0.8)
    axes[2].set(
        xlabel="Year",
        ylabel="Cumulative packs per capita",
        title="Cumulative treatment-effect estimate",
    )
    for ax in axes:
        ax.grid(alpha=0.2)
    fig.suptitle("From what-if scenarios to causal inference", fontsize=15)
    for ext in ["pdf", "png"]:
        fig.savefig(ROOT / f"tobacco_causal_effects.{ext}", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    main()
