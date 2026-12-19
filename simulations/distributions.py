"""Differentiable conditional laws, independent of the attention architecture.

VG uses shape>1 (nu<1): a smooth, finite-density VG subfamily, explicitly
restricted to avoid the unbounded location likelihood of singular VG densities.
All Bessel calculations are differentiable float64 torch quadrature on device.
"""

import math
from functools import lru_cache

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


@lru_cache(maxsize=8)
def nodes(device, n=128):
    x, w = np.polynomial.legendre.leggauss(n)
    return torch.tensor((x + 1) / 2, device=device, dtype=torch.float64), torch.tensor(
        w / 2, device=device, dtype=torch.float64
    )


def log_bessel_k(order, z):
    """K_v(z)=integral exp(-z*cosh(t))*cosh(v*t) dt, z>0."""
    z = z.double()
    order = torch.as_tensor(order, device=z.device, dtype=torch.float64) + torch.zeros_like(z)
    x, w = nodes(str(z.device))
    # Detach integration boundary; omitted tail is exponentially negligible.
    v = order.abs()
    curvature = torch.sqrt(z.square() + v.square())
    # Adapt both peak location and width, including very large z (narrow peak).
    end = (torch.asinh(v / z) + torch.acosh(1 + (60 + v) / curvature)).detach()
    t = end[..., None] * x
    a = order[..., None] * t
    logcosh = torch.logaddexp(a, -a) - math.log(2)
    return torch.logsumexp(-z[..., None] * torch.cosh(t) + logcosh + torch.log(w), -1) + torch.log(
        end
    )


def parameters(raw, family):
    mu = raw[..., 0]  # no mean clipping
    scale = F.softplus(raw[..., 1]) + 1e-4
    if family == "gaussian":
        return dict(mu=mu, sigma=scale)
    if family == "student":
        return dict(mu=mu, sigma=scale, df=2.01 + F.softplus(raw[..., 2]))
    if family == "vg":
        return dict(mu=mu, sigma=scale, theta=raw[..., 2], shape=1.01 + F.softplus(raw[..., 3]))
    if family == "nig":
        beta = raw[..., 2]
        gamma = F.softplus(raw[..., 3]) + 1e-4
        return dict(
            mu=mu,
            delta=scale,
            beta=beta,
            gamma=gamma,
            alpha=torch.sqrt(beta.square() + gamma.square()),
        )
    raise ValueError(family)


def mean(p, family):
    if family == "vg":
        return p["mu"] + p["theta"]
    if family == "nig":
        return p["mu"] + p["delta"] * p["beta"] / p["gamma"]
    return p["mu"]


def variance(p, family):
    if family == "gaussian":
        return p["sigma"] ** 2
    if family == "student":
        return p["sigma"] ** 2 * p["df"] / (p["df"] - 2)
    if family == "vg":
        return p["sigma"] ** 2 + p["theta"] ** 2 / p["shape"]
    return p["delta"] * p["alpha"] ** 2 / p["gamma"] ** 3


def log_prob(y, p, family):
    if family == "gaussian":
        return torch.distributions.Normal(p["mu"], p["sigma"]).log_prob(y)
    if family == "student":
        return torch.distributions.StudentT(p["df"], p["mu"], p["sigma"]).log_prob(y)
    p = {k: v.double() for k, v in p.items()}
    x = y.double() - p["mu"]
    if family == "nig":
        distance = torch.sqrt(p["delta"] ** 2 + x**2)
        return (
            torch.log(p["alpha"])
            + torch.log(p["delta"])
            - math.log(math.pi)
            - torch.log(distance)
            + p["delta"] * p["gamma"]
            + p["beta"] * x
            + log_bessel_k(1, p["alpha"] * distance)
        )
    r = p["shape"]
    sigma = p["sigma"]
    theta = p["theta"]
    order = r - 0.5
    rate = r + theta**2 / (2 * sigma**2)
    # Exact finite-density limit at x=0. Safe argument only in inactive branch.
    absolute = torch.where(x == 0, torch.ones_like(x), x.abs())
    z = absolute * torch.sqrt(2 * rate) / sigma
    constant = (
        r * torch.log(r)
        - torch.lgamma(r)
        - torch.log(sigma)
        - 0.5 * math.log(2 * math.pi)
        + theta * x / sigma**2
    )
    nonzero = (
        constant
        + math.log(2)
        + order * (torch.log(absolute) - 0.5 * torch.log(2 * sigma**2 * rate))
        + log_bessel_k(order, z)
    )
    zero = constant + torch.lgamma(order) - order * torch.log(rate)
    return torch.where(x == 0, zero, nonzero)


def sample(p, family, rng, size=None):
    p = {k: v.detach().cpu().numpy() if torch.is_tensor(v) else np.asarray(v) for k, v in p.items()}
    if size is None:
        size = p["mu"].shape
    if family == "gaussian":
        return p["mu"] + p["sigma"] * rng.standard_normal(size)
    if family == "student":
        return p["mu"] + p["sigma"] * rng.standard_t(p["df"], size=size)
    if family == "vg":
        g = rng.gamma(p["shape"], 1 / p["shape"], size=size)
        return p["mu"] + p["theta"] * g + p["sigma"] * np.sqrt(g) * rng.standard_normal(size)
    g = rng.wald(p["delta"] / p["gamma"], p["delta"] ** 2, size=size)
    return p["mu"] + p["beta"] * g + np.sqrt(g) * rng.standard_normal(size)


class Head(nn.Module):
    def __init__(self, core, family):
        super().__init__()
        self.family = family
        self.parts = nn.ModuleList(
            [
                core.MLP(256, 128, 1, p=0.1)
                for _ in range({"gaussian": 2, "student": 3, "vg": 4, "nig": 4}[family])
            ]
        )

    def forward(self, x):
        return parameters(torch.cat([part(x) for part in self.parts], dim=-1), self.family)
