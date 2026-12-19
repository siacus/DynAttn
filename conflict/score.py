"""Reproduce the two country tables and the inputs for both NB maps."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.stats import nbinom, poisson, pearsonr, spearmanr

from common import H, LEVELS, CUTOFF, MONTHS, load_panel

MODELS = {
    "poisson": "DynAttn Poisson",
    "nb": "DynAttn NB",
    "zinb": "DynAttn ZINB",
    "deepar": "DeepAR NB",
    "tft": "TFT",
    "timesfm": "TimesFM",
    "timestral": "Timestral",
    "chronos": "Chronos-3 Tiny",
}
HEADS = ("poisson", "nb", "zinb")


def read_fits(work, ids):
    """Require identical countries, inputs and forecast months across all models."""
    fits = {}
    split_hashes = {}
    for model in MODELS:
        records = []
        for i, cid in enumerate(ids):
            path = work / "results" / model / f"{i:05d}.npz"
            with np.load(path, allow_pickle=False) as f:
                if int(f["id"]) != cid or int(f["train_end"]) != CUTOFF:
                    raise ValueError(f"Incorrect country or cutoff in {path}")
                np.testing.assert_array_equal(f["test_months"], MONTHS[-H:])
                if split_hashes.setdefault(i, str(f["split_hash"])) != str(f["split_hash"]):
                    raise ValueError(f"Training histories differ in {path}")
                cols = ["q", "mean"] + (["mu", "theta", "zi"] if model in HEADS else [])
                records.append({k: f[k].astype(float) for k in cols})
        fit = {k: np.stack([r[k] for r in records]) for k in records[0]}
        if (
            fit["q"].shape != (len(ids), H, 9)
            or fit["mean"].shape != (len(ids), H)
            or not np.isfinite(fit["q"]).all()
            or not np.isfinite(fit["mean"]).all()
        ):
            raise ValueError(f"Invalid forecasts from {model}.")
        if model in HEADS:
            np.testing.assert_allclose(fit["mean"], expit(-fit["zi"]) * fit["mu"])
            np.testing.assert_array_equal(np.ptp(fit["theta"], axis=1), 0)
        fits[model] = fit
    return fits


def crps(y, q):
    error = y[..., None] - q
    return 2 * np.maximum(error * LEVELS, error * (LEVELS - 1)).mean(axis=-1)


def decile_probability(k, q):
    # np.interp selects the final probability at a tied quantile.
    return np.array(
        [
            [
                1 - np.interp(t - 0.5, row, LEVELS, left=0.0, right=1.0)
                for row in np.sort(block, axis=1)
            ]
            for t, block in zip(k, q, strict=True)
        ]
    )


def exact_probability(model, k, fit):
    mu, size = fit["mu"], fit["theta"]
    if model == "poisson":
        return poisson.sf(k[:, None] - 1, mu)
    return expit(-fit["zi"]) * nbinom.sf(k[:, None] - 1, size, size / (size + mu))


def dispersion_check(fit, y):
    """Change the forecast law at fixed ZINB mean, without refitting."""
    mean = fit["mean"][..., None]
    size = (expit(-fit["zi"]) / (1 / fit["theta"] + expit(fit["zi"])))[..., None]
    alternatives = {
        "Fitted ZINB": fit["q"],
        "Poisson at ZINB mean": poisson.ppf(LEVELS, mean),
        "NB at ZINB mean and variance": nbinom.ppf(LEVELS, size, size / (size + mean)),
    }
    return {name: float(crps(y, q).mean()) for name, q in alternatives.items()}


def risk_maps(work, ids, train, y, keep, k, mean, probability, event):
    """Create both map frames before applying any display-only mask."""
    d = pd.read_csv(work / "identifiers.csv").set_index("country_id").loc[ids[keep]].reset_index()
    before = train[keep, -36:].mean(axis=1)
    d["train_mean_36"] = before
    d["test_mean_12"] = y[keep].mean(axis=1)
    d["threshold"] = k[keep]
    d["predicted_exceedance_probability"] = probability[keep].mean(axis=1)
    d["observed_exceedance_fraction"] = event[keep].mean(axis=1)
    d["expected_total"] = mean[keep].sum(axis=1)
    d["observed_total"] = y[keep].sum(axis=1)
    d["grey_zero_before_after"] = (before == 0) & (d.observed_total == 0)
    cuts = np.quantile(12 * before[before > 0], [0.25, 0.5, 0.75])
    for key, column in [
        ("predicted_class", "expected_total"),
        ("observed_class", "observed_total"),
    ]:
        d[key] = np.where(d[column] == 0, 0, 1 + np.searchsorted(cuts, d[column], side="left"))
    labels = [
        "Zero",
        f"Low: >0–{cuts[0]:,.1f}",
        f"Moderate: >{cuts[0]:,.1f}–{cuts[1]:,.1f}",
        f"High: >{cuts[1]:,.1f}–{cuts[2]:,.1f}",
        f"Very high: >{cuts[2]:,.1f}",
    ]
    meta = dict(
        countries=len(d),
        cut_points=cuts.tolist(),
        labels=labels,
        training_reference_countries=int((before > 0).sum()),
        grey_zero_before_after=int(d.grey_zero_before_after.sum()),
        pearson=float(pearsonr(d.expected_total, d.observed_total).statistic),
        spearman=float(spearmanr(d.expected_total, d.observed_total).statistic),
        exact_class_agreement=float((d.predicted_class == d.observed_class).mean()),
        pearson_months=float(
            pearsonr(d.predicted_exceedance_probability, d.observed_exceedance_fraction).statistic
        ),
        expected_months=float(probability[keep].sum(axis=1).mean()),
        observed_months=float(event[keep].sum(axis=1).mean()),
    )
    out = work / "report"
    d.to_csv(out / "maps.csv", index=False)
    (out / "severity_summary.json").write_text(json.dumps(meta, indent=2))
    return meta


def score(work, ids, counts, fits):
    train, y = counts[:, :-H].astype(float), counts[:, -H:].astype(float)
    recent = train[:, -36:]
    k = np.floor(recent.mean(axis=1)).astype(int) + 1
    event = y >= k[:, None]
    history = recent >= k[:, None]
    keep = (train > 0).any(axis=1)
    out = work / "report"
    out.mkdir(exist_ok=True, parents=True)
    rows, by_horizon, direct = [], {}, {}
    forecasts = {
        "Country history": history.mean(axis=1, keepdims=True),
        "Pooled history": None,
        "July 2024": history[:, [-1]].astype(float),
    }

    for model, fit in fits.items():
        name = MODELS[model]
        q = fit["q"]
        q_prob = decile_probability(k, q)
        forecasts[name + " (deciles)"] = q_prob
        exact_bs = np.nan
        if model in HEADS:
            direct[model] = exact_probability(model, k, fit)
            forecasts[name + " (direct)"] = direct[model]
            exact_bs = np.square(direct[model] - event).mean()
        scores = crps(y, q)
        by_horizon[model] = scores.mean(axis=0)
        estimates = {"Median": q[:, :, 4]}
        if model in (*HEADS, "deepar"):
            estimates["Mean"] = fit["mean"]
        for estimate, point in estimates.items():
            error = point - y
            mse = np.mean(error**2)
            rows.append(
                dict(
                    model=name,
                    estimate=estimate,
                    mse=mse,
                    rmse=np.sqrt(mse),
                    mae=np.abs(error).mean(),
                    crps=scores.mean(),
                    pearson=pearsonr(point.sum(axis=1), y.sum(axis=1)).statistic,
                    brier_deciles=np.square(q_prob - event).mean(),
                    brier_parametric=exact_bs,
                )
            )
    table = pd.DataFrame(rows).sort_values("mse")
    table.to_csv(out / "country_scores.csv", index=False)
    print(table.to_string(index=False))
    pd.DataFrame(by_horizon, index=range(1, H + 1)).to_csv(out / "crps.csv", index_label="horizon")
    worst = np.argmax([by_horizon[k] for k in HEADS], axis=0)
    summary = {
        "Poisson worst CRPS horizons among DynAttn heads": int((worst == 0).sum()),
        "CRPS at fixed mean": dispersion_check(fits["zinb"], y),
    }

    skill = pd.DataFrame(index=list(forecasts))
    for mask in [np.ones_like(keep), keep]:
        n = int(mask.sum())
        forecasts["Pooled history"] = np.full((len(ids), 1), history[mask].mean())
        bs = pd.Series(
            {name: np.square(prob[mask] - event[mask]).mean() for name, prob in forecasts.items()}
        )
        skill[f"BS{n}"] = bs
        skill[f"skill{n}_pct"] = 100 * (1 - bs / bs["Country history"])
        summary[str(n)] = dict(
            history_events=int(history[mask].sum()),
            history_rate=float(history[mask].mean()),
            events=int(event[mask].sum()),
            observed_rate=float(event[mask].mean()),
            mean_nb_probability=float(direct["nb"][mask].mean()),
        )
    skill = skill.sort_values(f"BS{len(ids)}")
    skill.to_csv(out / "brier_models.csv", index_label="Method")
    print(skill.to_string())
    summary["maps"] = risk_maps(
        work, ids, train, y, keep, k, fits["nb"]["mean"], direct["nb"], event
    )
    print(json.dumps(summary, indent=2))
    (out / "summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, default=Path("work"))
    work = parser.parse_args().work
    ids, counts = load_panel(work)
    score(work, ids, counts, read_fits(work, ids))
