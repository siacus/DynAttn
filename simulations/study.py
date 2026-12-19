"""Building blocks for the paired one-step experiments."""

import hashlib
import json
from pathlib import Path

import DynAttn as core
import numpy as np
import torch
from scipy import special

import count_adapter as counts
import distributions as continuous
import laws
from model import Model
from paired_data import COUNTS

EPOCHS = 10
BATCH = 64
LR = 1e-4
SEED = 123
COMMON_FIRST = 763


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def write(p, v):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(v, indent=2, allow_nan=False) + "\n")
    tmp.replace(p)


def npz(p, **v):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.savez_compressed(f, **v)
    tmp.replace(p)


def checkpoint(p, v):
    tmp = p.with_suffix(".tmp")
    torch.save(v, tmp)
    tmp.replace(p)


class Single(core.NowcastZINB):
    def forward(self, x, H=1):
        assert H == 1
        p = super().forward(x)
        return {k: v.reshape(len(x), 1) for k, v in p.items() if k != "gates"}, p["gates"]


def model(family, device):
    if family in COUNTS + ("beta",):
        m = Single(1, family=family, input_layer_norm=False)
    else:
        m = Model(family, "recursive", n_features=1)
    return m.to(device)


def mean(p, f):
    if f == "beta":
        return p["alpha"] / (p["alpha"] + p["beta"])
    return (counts if f in COUNTS else continuous).mean(p, f)


def variance(p, f):
    if f == "beta":
        a, b = p["alpha"], p["beta"]
        return a * b / ((a + b) ** 2 * (a + b + 1))
    return (counts if f in COUNTS else continuous).variance(p, f)


def log_prob(y, p, f):
    if f == "beta":
        return -core._beta_nll_elem(p["alpha"], p["beta"], y)
    return (counts if f in COUNTS else continuous).log_prob(y, p, f)


def scores(y, indices, fitted, truth, family):
    observed = y[indices]
    true_params = {k: np.broadcast_to(v, y.shape)[indices] for k, v in truth.items()}
    true_mean, true_var = laws.moments(true_params, family)
    mean, variance = laws.moments(fitted, family)
    residual = observed - mean
    oracle_residual = observed - true_mean
    output = dict(
        t=indices + 1,
        observed=observed,
        mean=mean,
        variance=variance,
        true_mean=true_mean,
        true_variance=true_var,
        mse=residual**2,
        mae=np.abs(residual),
        oracle_mse=oracle_residual**2,
        oracle_mae=np.abs(oracle_residual),
        mean_mse=(mean - true_mean) ** 2,
        kl=laws.logpdf(observed, true_params, family) - laws.logpdf(observed, fitted, family),
        **{f"fitted_{k}": v for k, v in fitted.items()},
        **{f"true_{k}": v for k, v in true_params.items()},
    )
    if family == "gaussian":
        ratio = true_var / variance
        output["kl_exact"] = 0.5 * (ratio - 1 - np.log(ratio) + (mean - true_mean) ** 2 / variance)
    if family == "poisson":
        output["kl_exact"] = true_mean * np.log(true_mean / mean) + mean - true_mean
    if family == "beta":
        a, b = true_params["alpha"], true_params["beta"]
        c, d = fitted["alpha"], fitted["beta"]
        output["kl_exact"] = (
            special.betaln(c, d)
            - special.betaln(a, b)
            + (a - c) * (special.digamma(a) - special.digamma(a + b))
            + (b - d) * (special.digamma(b) - special.digamma(a + b))
        )
    assert all(np.isfinite(value).all() for value in output.values()), family
    assert (variance > 0).all()
    return output
