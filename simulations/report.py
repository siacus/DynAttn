"""Reproduce the simulation tables and graphics using the completed runs."""

import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t

from charts import ablation_plot, promotions_plot, rmse_plot, window_curves
from diagnostics import nb_kl
from paired_data import COUNTS, FAMILIES, benchmark_case, case
from promotion_data import SEEDS, data
from scoring import score_quantiles

DESIGNS = ("iid", "conditional")
WINDOWS = (32, 64, 128, 256)
ARMS = ("lambda0", "lambda1", "lambda10", "ungated0", "no_mean")
BASELINES = ("deepar", "tft", "timesfm", "timestral", "chronos3")


def ci(values):
    x = np.asarray(values, dtype=float)
    if x.ndim != 1 or x.size not in (10, 50) or not np.isfinite(x).all():
        raise ValueError(f"Invalid panel for paired interval: {x.shape}")
    avg = x.mean()
    delta = t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    return dict(estimate=avg, lo=avg - delta, hi=avg + delta)


def load(path):
    meta = json.loads((path / "DONE.json").read_text())
    with np.load(path / "predictions.npz", allow_pickle=False) as z:
        if meta["origins"] == 2494:
            targets = np.arange(763, 3257)
        else:
            targets = np.arange(1201, 1501)
        keep = z["t"] >= targets[0]
        np.testing.assert_array_equal(z["t"][keep], targets)
        values = {k: z[k][keep] for k in z.files}
    return meta, values


def gaussian(z):
    """Gaussian variance diagnostic holding the fitted conditional means fixed."""
    se = (z["true_mu"] - z["fitted_mu"]) ** 2
    v = z["fitted_sigma"] ** 2
    np.testing.assert_allclose(z["true_sigma"], 0.5)
    scale = 0.5 * (0.25 / v - 1 - np.log(0.25 / v))
    loc = 0.5 * se / v
    np.testing.assert_allclose(z["kl_exact"], scale + loc, atol=1e-12)
    return dict(
        location_mse=se.mean(),
        scale_mse=((np.sqrt(v) - 0.5) ** 2).mean(),
        fitted_variance=v.mean(),
        benchmark_variance=0.25 + se.mean(),
        kl_fitted=(scale + loc).mean(),
        kl_true_scale=2 * se.mean(),
        kl_location=loc.mean(),
        kl_scale=scale.mean(),
        mean_sigma=np.sqrt(v).mean(),
    )


def gaussian_summary(rows, out, prefix, group):
    frame = pd.DataFrame(rows)
    frame.to_csv(out / f"{prefix}_gaussian_by_replica.csv", index=False)
    avg = frame.groupby(group).mean(numeric_only=True).drop(columns="replica")
    for p in ["location", "scale"]:
        avg[p + "_rmse"] = np.sqrt(avg[p + "_mse"])
    avg.to_csv(out / f"{prefix}_gaussian.csv")
    return frame


def ar1(family, rep, windows, z):
    if windows == 256:
        y, _, _ = case("conditional", family, rep)
        start, stop, first = 250, 506, 762
    else:
        y, _, _ = benchmark_case(family, rep)
        start, stop, first = 100, 1200, 1200
    np.testing.assert_array_equal(y[first:], z["observed"])
    design = np.column_stack((np.ones(windows), y[start - 1 : stop - 1]))
    a, b = np.linalg.lstsq(design, y[start:stop], rcond=None)[0]
    prediction = a + b * y[first - 1 : -1]
    if family == "beta":
        prediction = np.clip(prediction, 0, 1)
    if family in COUNTS:
        prediction = np.maximum(prediction, 0)
    return dict(
        family=family,
        replica=rep,
        windows=windows,
        oracle=z["oracle_mse"].mean(),
        ar1=np.mean((prediction - y[first:]) ** 2),
        dynattn=z["mse"].mean(),
    )


def ar_summary(rows, out, name):
    pd.DataFrame(rows).groupby(["family", "windows"])[["oracle", "ar1", "dynattn"]].mean().to_csv(
        out / f"{name}_ar1_oracle.csv"
    )


def grid(root, out):
    scores, params, g, n, ar = [], [], [], [], []
    for d, f, rep, m in product(DESIGNS, FAMILIES, range(1, 11), WINDOWS):
        meta, z = load(root / "grid" / d / f / f"rep{rep:02d}" / f"K{m}" / "context50")
        assert meta["windows"] == m and meta["identity"]["training"] == [251, 250 + m]
        key = dict(design=d, family=f, replica=rep, windows=m)
        scores.append(
            dict(
                **key,
                mse=z["mse"].mean(),
                mae=z["mae"].mean(),
                kl=z.get("kl_exact", z["kl"]).mean(),
                crps=z["crps"].mean(),
            )
        )
        values = {
            k[7:]: (z["true_" + k[7:]], v)
            for k, v in z.items()
            if k.startswith("fitted_") and not (k == "fitted_alpha" and f == "nig")
        }
        values["mean"] = (z["true_mean"], z["mean"])
        if f == "beta":
            values["phi"] = tuple(a + b for a, b in zip(values["alpha"], values["beta"]))
        for p, (x, xhat) in values.items():
            params.append(dict(**key, parameter=p, mse=np.mean((x - xhat) ** 2)))
        if f == "gaussian":
            g.append(dict(**key, **gaussian(z)))
        if f == "nb":
            reset, fit = nb_kl(z["true_mu"], z["fitted_mu"], z["fitted_theta"])
            n.append(
                dict(**key, mean_size=z["fitted_theta"].mean(), kl_true_size=reset, kl_fitted=fit)
            )
        if m == 256 and d == "conditional":
            ar.append(ar1(f, rep, m, z))
    scores = pd.DataFrame(scores)
    scores.to_csv(out / "grid_by_replica.csv", index=False)
    scores.groupby(["design", "family", "windows"])[["mse", "mae", "kl", "crps"]].mean().to_csv(
        out / "grid.csv"
    )
    errors = pd.DataFrame(params).groupby(["design", "family", "parameter", "windows"]).mse.mean()
    errors = np.sqrt(errors.unstack("windows"))
    errors.to_csv(out / "recovery.csv")
    gaussian_summary(g, out, "grid", ["design", "windows"])
    nb = pd.DataFrame(n)
    nb.to_csv(out / "grid_nb_by_replica.csv", index=False)
    nb.groupby(["design", "windows"])[["mean_size", "kl_true_size", "kl_fitted"]].mean().to_csv(
        out / "grid_nb.csv"
    )
    ar_summary(ar, out, "grid")
    window_curves(scores, out)
    rmse_plot(errors.rename(columns={m: f"rmse{m}" for m in WINDOWS}), out)


def benchmark(root, out):
    rows, ar = [], []
    for f, rep in product(FAMILIES, range(1, 51)):
        path = root / "benchmark" / "conditional" / f / f"rep{rep:02d}"
        for model in ("current", *BASELINES):
            meta, z = load(path / model)
            if model == "current":
                actual = z["observed"]
                ar.append(ar1(f, rep, 1100, z))
                label = "dynattn"
            else:
                np.testing.assert_array_equal(z["observed"], actual)
                label = model
            scores = {k: z[k].mean() for k in ("mae", "crps", "mse", "kl", "kl_exact") if k in z}
            rows.append(
                dict(family=f, replica=rep, model=label, crossings=meta.get("crossings"), **scores)
            )
    frame = pd.DataFrame(rows)
    frame.to_csv(out / "benchmark_by_replica.csv", index=False)
    frame.groupby(["family", "model"])[["mae", "crps", "mse", "kl", "kl_exact"]].mean().to_csv(
        out / "benchmark.csv"
    )
    print("TFT crossing count", int(frame.loc[frame.model == "tft", "crossings"].sum()))
    paired = []
    for f, part in frame.groupby("family"):
        for metric in ("mae", "crps", "mse", "kl", "kl_exact"):
            values = part.pivot(index="replica", columns="model", values=metric)
            for name in BASELINES:
                if values[name].notna().any():
                    paired.append(
                        dict(
                            family=f,
                            model=name,
                            metric=metric,
                            **ci(values[name] - values["dynattn"]),
                        )
                    )
    pd.DataFrame(paired).to_csv(out / "benchmark_paired.csv", index=False)
    ar_summary(ar, out, "benchmark")


def ablation(root, out):
    rows, g = [], []
    for d, f, rep, arm in product(DESIGNS, FAMILIES, range(1, 11), ARMS):
        meta, z = load(root / "ablation" / d / f / f"rep{rep:02d}" / arm)
        if arm == "lambda1":
            ref = root / "grid" / d / f / f"rep{rep:02d}" / "K256" / "context50"
            _, grid_fit = load(ref)
            for key in ["observed", "mean", "mse"]:
                np.testing.assert_array_equal(z[key], grid_fit[key], err_msg=f"{d} {f} {rep} {key}")
        rows.append(dict(design=d, family=f, replica=rep, arm=arm, mse=meta["mse"]))
        if f == "gaussian" and d == "conditional":
            g.append(dict(arm=arm, replica=rep, **gaussian(z)))
    frame = pd.DataFrame(rows)
    frame.to_csv(out / "ablation_by_replica.csv", index=False)
    frame.groupby(["family", "design", "arm"]).mse.mean().to_csv(out / "ablation.csv")
    comparisons = []
    for f, part in frame.groupby("family"):
        values = part.pivot(index="replica", columns=["design", "arm"], values="mse")
        for arm in ARMS[1:]:
            ref = "lambda10" if arm == "no_mean" else "lambda0"
            effects = {}
            for d in DESIGNS:
                baseline = values[d, ref]
                effects[d] = values[d, arm] - baseline
                comparisons.append(
                    dict(
                        family=f,
                        design=d,
                        variant=arm,
                        reference=ref,
                        reference_mse=baseline.mean(),
                        **ci(effects[d]),
                    )
                )
            if arm in ("lambda1", "lambda10"):
                comparisons.append(
                    dict(
                        family=f,
                        design="interaction",
                        variant=arm,
                        reference=ref,
                        **ci(effects["conditional"] - effects["iid"]),
                    )
                )
    pd.DataFrame(comparisons).to_csv(out / "ablation_paired.csv", index=False)
    ablation_plot(comparisons, out)
    frame = gaussian_summary(g, out, "ablation", ["arm"])
    kl = frame.pivot(index="replica", columns="arm", values="kl_fitted")
    print("KL without minus with correction", ci(kl.no_mean - kl.lambda10))


def promotions(root, out):
    y, c = data()
    obs = y[2048:]
    rows = []
    lines = {}
    for cov, h in product((False, True), (1, 512)):
        key = "h1" if h == 1 else "fixed"
        for name in (*FAMILIES[:4], *BASELINES):
            dyn = name in FAMILIES
            model = "dynattn" if dyn else name
            label = (
                "DynAttn "
                + {"gaussian": "Gaussian", "student": "Student", "vg": "VG", "nig": "NIG"}[name]
                if dyn
                else {
                    "timesfm": "TimesFM",
                    "timestral": "Timestral",
                    "chronos3": "Chronos-3",
                    "tft": "TFT",
                    "deepar": "DeepAR",
                }[name]
            )
            seeds = SEEDS if dyn or model in ("deepar", "tft") else (None,)
            for seed in seeds:
                folder = (
                    root
                    / "promotions"
                    / (f"seed{seed}" if seed else "pretrained")
                    / f"{name}_cov{int(cov)}"
                )
                periods = ("fixed", "learned") if dyn else ("fixed",)
                for period in periods:
                    sub = (
                        f"seasonal_{period}_mean"
                        if dyn
                        else ("H512" if name == "deepar" else f"H{h}")
                    )
                    with np.load(folder / sub / "predictions.npz") as z:
                        q = z[key + "_quantiles"]
                        pred = z[key] if dyn else q[:, 4]
                    if cov and period == "fixed" and seed in (None, 123):
                        lines[h, name if dyn else label] = pred
                    crps, _ = score_quantiles(obs, q)
                    rows.append(
                        dict(
                            model=model,
                            label=label,
                            seed=seed,
                            period=period,
                            covariates=cov,
                            horizon=h,
                            mse=np.mean((obs - pred) ** 2),
                            mae=np.mean(abs(obs - pred)),
                            crps=crps.mean(),
                        )
                    )
    frame = pd.DataFrame(rows)
    frame.to_csv(out / "promotions_by_seed.csv", index=False)
    summary = frame.groupby(["model", "label", "period", "covariates", "horizon"], as_index=False)[
        ["mse", "mae", "crps"]
    ].mean()
    summary.to_csv(out / "promotions.csv", index=False)
    selected = frame.query("model=='dynattn' and horizon==512 and covariates==True")
    means = selected.groupby(["seed", "period"]).mse.mean().unstack()
    print(
        "Fixed vs estimated period, mean across heads",
        means.mean().to_dict(),
        ci(means.fixed - means.learned),
    )
    promotions_plot(summary[summary.period == "fixed"], lines, y, c, out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    steps = dict(grid=grid, benchmark=benchmark, ablation=ablation, promotions=promotions)
    parser.add_argument("study", choices=steps)
    parser.add_argument("--root", type=Path, default=Path("results"))
    args = parser.parse_args()
    output = args.root / "report"
    output.mkdir(parents=True, exist_ok=True)
    steps[args.study](args.root, output)
