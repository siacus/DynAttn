"""Independent SciPy evaluation of log scores and conditional moments."""

import numpy as np
from scipy import special, stats


def vg_logpdf(y, mu, sigma, theta, shape):
    x = np.asarray(y) - mu
    v = np.broadcast_to(np.asarray(shape) - 0.5, x.shape)
    rate = shape + theta**2 / (2 * sigma**2)
    ax = np.abs(x)
    z = np.maximum(ax, np.finfo(float).tiny) * np.sqrt(2 * rate) / sigma
    with np.errstate(all="ignore"):
        logk = np.log(special.kve(v, z)) - z
        bad = ~np.isfinite(logk)
        large = bad & (z > np.maximum(1000.0, 100 * v * v))
        if np.any(large):
            zz = z[large]
            vv = v[large]
            terms = np.ones_like(zz)
            total = terms.copy()
            for k in range(1, 9):
                terms *= (4 * vv * vv - (2 * k - 1) ** 2) / (8 * k * zz)
                total += terms
            logk[large] = 0.5 * (np.log(np.pi) - np.log(2 * zz)) - zz + np.log(total)
        small = bad & ~large & (v > 20) & (z * z / (4 * v) < 0.01)
        if np.any(small):
            zz = z[small]
            vv = v[small]
            terms = np.ones_like(zz)
            total = terms.copy()
            for k in range(1, 9):
                terms = terms * zz**2 / (4 * k * (k - vv))
                total += terms
            logk[small] = special.gammaln(vv) - np.log(2) - vv * np.log(zz / 2) + np.log(total)
        other = bad & ~large & ~small
        if np.any(other):
            import mpmath

            with mpmath.workdps(40):
                logk[other] = [
                    float(mpmath.log(mpmath.besselk(float(vv), float(zz))))
                    for vv, zz in zip(v[other], z[other])
                ]
        const = (
            shape * np.log(shape) - special.gammaln(shape) - np.log(sigma) - 0.5 * np.log(2 * np.pi)
        )
        out = (
            const
            + theta * x / sigma**2
            + np.log(2)
            + v * (np.log(np.maximum(ax, np.finfo(float).tiny)) - 0.5 * np.log(2 * sigma**2 * rate))
            + logk
        )
        out = np.where(ax == 0, const + special.gammaln(v) - v * np.log(rate), out)
    return out


def logpdf(y, p, f):
    if f == "gaussian":
        return stats.norm.logpdf(y, p["mu"], p["sigma"])
    if f == "student":
        return stats.t.logpdf(y, p["df"], loc=p["mu"], scale=p["sigma"])
    if f == "vg":
        return vg_logpdf(y, p["mu"], p["sigma"], p["theta"], p["shape"])
    if f == "nig":
        x = np.asarray(y) - p["mu"]
        a = np.hypot(p["beta"], p["gamma"])
        distance = np.hypot(p["delta"], x)
        z = a * distance
        return (
            np.log(a)
            + np.log(p["delta"])
            - np.log(np.pi)
            - np.log(distance)
            + p["delta"] * p["gamma"]
            + p["beta"] * x
            + np.log(special.k1e(z))
            - z
        )
    if f == "beta":
        return stats.beta.logpdf(y, p["alpha"], p["beta"])
    if f == "poisson":
        return stats.poisson.logpmf(y, p["rate"])
    nb = stats.nbinom.logpmf(y, p["theta"], p["theta"] / (p["theta"] + p["mu"]))
    if f == "nb":
        return nb
    pi = p["pi"]
    with np.errstate(divide="ignore"):
        return np.where(
            np.asarray(y) == 0, np.logaddexp(np.log(pi), np.log1p(-pi) + nb), np.log1p(-pi) + nb
        )


def moments(p, f):
    if f == "gaussian":
        return p["mu"], p["sigma"] ** 2
    if f == "student":
        return p["mu"], p["sigma"] ** 2 * p["df"] / (p["df"] - 2)
    if f == "vg":
        return p["mu"] + p["theta"], p["sigma"] ** 2 + p["theta"] ** 2 / p["shape"]
    if f == "nig":
        return p["mu"] + p["delta"] * p["beta"] / p["gamma"], p["delta"] * (
            p["gamma"] ** 2 + p["beta"] ** 2
        ) / p["gamma"] ** 3
    if f == "beta":
        a, b = p["alpha"], p["beta"]
        return a / (a + b), a * b / ((a + b) ** 2 * (a + b + 1))
    if f == "poisson":
        return p["rate"], p["rate"]
    mu, theta = p["mu"], p["theta"]
    pi = p.get("pi", 0.0)
    return (1 - pi) * mu, (1 - pi) * (mu + mu**2 / theta) + pi * (1 - pi) * mu**2
