"""Build the state-specific predictor profiles used in the pooled scenario model."""

import numpy as np
import pandas as pd
import run
from run import DEVICE

CALIFORNIA = "California"
COVARIATES = {"lnincome": 1980, "age15to24": 1980, "retprice": 1980, "beer": 1984}
VALIDATION_ORIGINS = (1984, 1985)


def historical_profiles(sales):
    """Update Abadie-style averages using only observations visible at each origin."""
    source = pd.read_stata(
        run.ROOT / "smoking.dta", columns=["state", "year", *COVARIATES]
    )
    source["year"] = source.year.astype(int)
    source = source.loc[source.year.le(run.ORIGIN)]
    profiles = []
    for name, first in COVARIATES.items():
        wide = source.pivot(index="year", columns="state", values=name)
        wide = wide.reindex(index=sales.index, columns=sales.columns)
        profiles.append(
            wide.loc[first : run.ORIGIN]
            .expanding()
            .mean()
            .reindex(sales.index)
            .to_numpy()
        )
    return np.stack(profiles, axis=-1)


def normalize_profiles(profiles, train_slice):
    train = profiles[train_slice].reshape(-1, len(COVARIATES))
    observed = np.isfinite(train)
    n = observed.sum(axis=0)
    center = np.divide(np.nansum(train, axis=0), n, out=np.zeros(len(n)), where=n > 0)
    square = np.nansum((train - center) ** 2, axis=0)
    scale = np.sqrt(np.divide(square, n, out=np.zeros(len(n)), where=n > 0))
    active = scale > 1e-10
    normalized = np.zeros_like(profiles)
    np.divide(
        profiles - center, scale, out=normalized, where=active & np.isfinite(profiles)
    )
    assert np.isfinite(normalized).all()
    return normalized, n


def fit_covariates(sales, profiles, origin, seed):
    training = sales.loc[:origin]
    growth = np.diff(np.log(training.to_numpy().T), axis=1)
    target = growth[:, run.CONTEXT :].T.reshape(-1)
    standard, counts = normalize_profiles(
        profiles, slice(run.CONTEXT, len(training) - 1)
    )
    inputs = []
    for index in range(run.CONTEXT, growth.shape[1]):
        past = run.inputs(growth[:, :index])
        cov = np.broadcast_to(
            standard[index, :, None, :], (*past.shape[:2], len(COVARIATES))
        )
        inputs.append(np.concatenate((past, cov), axis=-1))
    x = np.concatenate(inputs)
    assert len(x) == len(target) and x.shape[-1] == len(COVARIATES) + 1
    fit = run.fit_windows(x, target, origin, DEVICE, seed)
    return fit, standard, counts


def rolling_predictions(sales, fit, origin, profiles):
    rows = []
    for year in range(origin + 1, run.ORIGIN + 1):
        history = sales.loc[: year - 1].to_numpy().T
        static = profiles[year - 1 - sales.index[0]].copy()
        mu, scale = run.parameters(
            *fit[:3], np.diff(np.log(history), axis=1), DEVICE, static
        )
        expected = history[:, -1] * np.exp(mu + 0.5 * scale**2)
        rows.extend(
            {"year": year, "state": state, "actual": actual, "mean": pred}
            for state, actual, pred in zip(
                sales.columns, sales.loc[year], expected, strict=True
            )
        )
    return pd.DataFrame(rows)


def validation(sales, profiles, seed):
    forecasts = []
    validation_shocks = np.random.default_rng(run.DRAW_SEED).standard_normal(
        (run.DRAWS, 4)
    )
    for origin in VALIDATION_ORIGINS:
        seasonal = validation_shocks[:, : run.ORIGIN - origin]
        fit, static, _ = fit_covariates(sales, profiles, origin, seed)
        label = "DynAttn"
        frame = rolling_predictions(sales, fit, origin, static)
        forecasts.append(
            frame.assign(
                seed=seed, origin=origin, model=label, protocol="rolling one-step"
            )
        )
        anchor = sales[CALIFORNIA].loc[:origin].to_numpy()
        state = sales.columns.get_loc(CALIFORNIA)
        frozen = static[origin - sales.index[0], state]
        val_paths = run.rollout(
            *fit[:3], anchor, seasonal, 0.0, DEVICE, features=frozen
        )
        realized = sales[CALIFORNIA].loc[origin + 1 : run.ORIGIN]
        fixed = pd.DataFrame(
            dict(
                year=realized.index,
                state=CALIFORNIA,
                actual=realized.values,
                mean=val_paths.mean(axis=0),
            )
        )
        forecasts.append(
            fixed.assign(seed=seed, origin=origin, model=label, protocol="fixed origin")
        )
    return pd.concat(forecasts, ignore_index=True)


def errors(frame, keys):
    return (
        frame.assign(
            se=lambda f: (f["mean"] - f.actual) ** 2,
            ae=lambda f: (f["mean"] - f.actual).abs(),
        )
        .groupby(keys, as_index=False)
        .agg(mse=("se", "mean"), mae=("ae", "mean"), targets=("se", "size"))
        .assign(rmse=lambda f: np.sqrt(f.mse))
    )
