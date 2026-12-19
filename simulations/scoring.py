"""Common nine-quantile score used in the existing empirical applications."""

import numpy as np
from scipy import stats

LEVELS = np.arange(1, 10) / 10
EXTENDED = np.r_[0, LEVELS, 1]


def score_quantiles(observed, forecasts):
    observed = np.asarray(observed, dtype=float)
    forecasts = np.asarray(forecasts, dtype=float)
    if forecasts.shape != (len(observed), len(LEVELS)) or not np.isfinite(forecasts).all():
        raise ValueError(f"Invalid quantile array: {forecasts.shape}")
    crossing = np.any(np.diff(forecasts, axis=1) < 0, axis=1)
    ordered = np.sort(forecasts, axis=1)
    extended = np.column_stack([ordered[:, 0], ordered, ordered[:, -1]])
    errors = observed[:, None] - extended
    losses = np.maximum(EXTENDED * errors, (EXTENDED - 1) * errors)
    scores = np.sum((losses[:, 1:] + losses[:, :-1]) * np.diff(EXTENDED), axis=1)
    return scores, crossing


def draws(parameters, family, rng, size=None):
    p = parameters
    if family == "gaussian":
        return p["mu"] + p["sigma"] * rng.standard_normal(size)
    if family == "student":
        return p["mu"] + p["sigma"] * rng.standard_t(p["df"], size=size)
    if family == "vg":
        g = rng.gamma(p["shape"], 1 / p["shape"], size=size)
        return p["mu"] + p["theta"] * g + p["sigma"] * np.sqrt(g) * rng.standard_normal(size)
    if family == "nig":
        g = rng.wald(p["delta"] / p["gamma"], p["delta"] ** 2, size=size)
        return p["mu"] + p["beta"] * g + np.sqrt(g) * rng.standard_normal(size)
    raise ValueError(f"Unsupported sampling family: {family}")


def head_quantiles(parameters, family, seed=9123):
    p = {key: np.asarray(value, dtype=float) for key, value in parameters.items()}
    q = LEVELS[:, None]
    if family == "gaussian":
        result = stats.norm.ppf(q, loc=p["mu"], scale=p["sigma"])
    elif family == "student":
        result = stats.t.ppf(q, p["df"], loc=p["mu"], scale=p["sigma"])
    elif family == "beta":
        result = stats.beta.ppf(q, p["alpha"], p["beta"])
    elif family == "poisson":
        result = stats.poisson.ppf(q, p["rate"])
    elif family in {"nb", "zinb"}:
        size = p["theta"]
        probability = size / (size + p["mu"])
        zero = p["pi"] if family == "zinb" else 0.0
        adjusted = (q - zero) / (1 - zero)
        result = np.where(
            adjusted > 0, stats.nbinom.ppf(np.maximum(adjusted, 1e-15), size, probability), 0
        )
    elif family in {"vg", "nig"}:
        rng = np.random.default_rng(seed)
        batches = []
        for start in range(0, len(p["mu"]), 128):
            batch = {key: value[start : start + 128] for key, value in p.items()}
            values = draws(batch, family, rng, size=(4096, len(batch["mu"])))
            batches.append(np.quantile(values, LEVELS, axis=0))
        result = np.concatenate(batches, axis=1)
    else:
        raise ValueError(f"Unsupported family: {family}")
    return result.T
