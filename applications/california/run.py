"""Replicate the published Proposition 99 path and simulate DynAttn scenarios."""

import math
import os
from pathlib import Path


import numpy as np
import pandas as pd
import torch

import DynAttn as core
from torch import nn
from torch.nn.functional import softplus

ROOT = Path(__file__).resolve().parent
DEVICE = os.environ.get("DYNATTN_DEVICE", "cpu")


class GaussianHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.parts = nn.ModuleList([core.MLP(256, 128, 1, p=0.1) for _ in range(2)])

    def forward(self, x):
        raw = torch.cat([part(x) for part in self.parts], dim=-1)
        return dict(mu=raw[..., 0], sigma=softplus(raw[..., 1]) + 1e-4)


class Model(core.MultiNowcastZINB):
    """Gaussian one-step fit with the same initialisation order used in the paper."""

    def __init__(self, n_features):
        super().__init__(n_features, family="gaussian", input_layer_norm=False)
        # Keep the original initialization RNG sequence before installing the
        # two-output Gaussian head. A one-step fit does not use a GRU.
        del self.mu_head, self.sigma_head, self.gru, self.init_h
        self.head = GaussianHead()

    def forward(self, x):
        g = self.gates()
        z = self.posenc(self.proj(self.input_norm(x * g.view(1, 1, -1))))
        h = torch.cat([self.cls.expand(len(x), 1, -1), z], dim=1)
        for _ in range(self.shared_passes):
            h = self.shared_layer(h)
        return self.head(h[:, 0, :][:, None, :]), g


ORIGIN = 1988
VALIDATE_ORIGIN = 1984
CONTEXT = 5
EPOCHS = 10
BATCH = 64
FORECAST_BATCH = 256

DRAW_SEED = 9123
DRAWS = 4096
THRESHOLD = 50
LAMBDA_MSE = 10
SOURCE = "https://raw.githubusercontent.com/j-hai/synth-stata/main/s/smoking.dta"
WEIGHTS = {
    "Colorado": 0.164,
    "Connecticut": 0.069,
    "Montana": 0.199,
    "Nevada": 0.234,
    "Utah": 0.334,
}


def load_data():
    raw = pd.read_stata(ROOT / "smoking.dta", columns=["state", "year", "cigsale"])
    raw["year"] = raw["year"].astype(int)
    series = (
        raw.pivot(index="year", columns="state", values="cigsale")
        .astype(float)
        .sort_index()
    )
    np.testing.assert_array_equal(series.index, np.arange(1970, 2001))
    assert (
        series.shape == (31, 39)
        and np.isfinite(series.to_numpy()).all()
        and (series > 0).all().all()
    )
    return series


def original_control(series):
    weights = pd.Series(WEIGHTS)
    assert math.isclose(weights.sum(), 1.0)
    synthetic = series[weights.index].dot(weights)
    california = series["California"]
    gap = california - synthetic
    return pd.DataFrame(dict(california=california, synthetic=synthetic, gap=gap))


def inputs(growth):
    """Normalize the encoder context with the complete available growth history."""
    center = growth.mean(axis=-1, keepdims=True)
    scale = np.maximum(growth.std(axis=-1, keepdims=True), 1e-6)
    window = (growth[..., -CONTEXT:] - center) / scale
    return window[..., None]


def fit_windows(windows, target, origin, device, fit_seed):
    center, scale = float(target.mean()), max(float(target.std()), 1e-6)
    normalized = (target - center) / scale
    x = torch.from_numpy(windows.astype(np.float32)).to(device)
    y = torch.from_numpy(normalized.astype(np.float32)).to(device)

    core.set_global_seed(fit_seed, device)
    model = Model(n_features=windows.shape[-1]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0.01)
    model.train()
    for epoch in range(1, EPOCHS + 1):
        losses = []
        for xb, yb in zip(x.split(BATCH), y.split(BATCH), strict=True):
            out, gates = model(xb)
            mu, sigma = out["mu"].flatten(), out["sigma"].flatten()
            nll = (
                torch.distributions.Normal(mu, sigma, validate_args=False)
                .log_prob(yb)
                .neg()
                .mean()
            )
            loss = (
                nll
                + LAMBDA_MSE * (mu - yb).square().mean()
                + core.elastic_net_penalty(gates, 0.001, 0.5)
            )
            if not torch.isfinite(loss).item():
                raise ArithmeticError(
                    f"Invalid loss for origin {origin} at epoch {epoch}"
                )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 1.0, error_if_nonfinite=True
            )
            optimizer.step()
            losses.append(loss.detach())
        if epoch in (1, EPOCHS):
            print(
                f"origin {origin} epoch {epoch}: objective={torch.stack(losses).mean().item():.5f}",
                flush=True,
            )
    model.eval()
    return model, center, scale, len(target)


def parameters(model, center, scale, growth, device, features=None):
    windows = inputs(growth)
    if features is not None:
        columns = np.broadcast_to(
            features[:, None, :], (*windows.shape[:2], features.shape[-1])
        )
        windows = np.concatenate((windows, columns), axis=-1)
    x = torch.from_numpy(windows.astype(np.float32)).to(device)
    with torch.inference_mode():
        parts = [model(batch)[0] for batch in x.split(FORECAST_BATCH)]
    mu = torch.cat([out["mu"].flatten() for out in parts]).cpu().numpy().astype(float)
    sigma = (
        torch.cat([out["sigma"].flatten() for out in parts]).cpu().numpy().astype(float)
    )
    return center + scale * mu, scale * sigma


def rollout(model, center, scale, levels, shocks, delta, device, features=None):
    log_history = np.broadcast_to(np.log(levels), (len(shocks), len(levels))).copy()
    log_paths = np.empty_like(shocks)
    if features is not None:
        features = np.broadcast_to(features, (len(shocks), len(features)))
    for t in range(shocks.shape[1]):
        location, sigma = parameters(
            model, center, scale, np.diff(log_history, axis=1), device, features
        )
        log_paths[:, t] = log_history[:, -1] + location + delta + sigma * shocks[:, t]
        log_history = np.column_stack((log_history, log_paths[:, t]))
    paths = np.exp(log_paths)
    assert np.isfinite(paths).all() and (paths > 0).all()
    return paths


def summaries(paths, years):
    lo, median, hi = np.quantile(paths, (0.1, 0.5, 0.9), axis=0)
    hit = np.minimum.accumulate(paths, axis=1) < THRESHOLD
    return pd.DataFrame(
        dict(
            year=years,
            mean=paths.mean(axis=0),
            median=median,
            p10=lo,
            p90=hi,
            prob_below=(paths < THRESHOLD).mean(axis=0),
            prob_ever_below=hit.mean(axis=0),
        )
    )
