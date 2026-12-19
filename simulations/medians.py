import math
from functools import lru_cache

import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.special import gammaln, ndtr, roots_legendre
from scipy.stats import invgauss


def vg_cdf_standard(z, skew, shape):
    logconstant = shape * math.log(shape) - gammaln(shape)

    def integrand(g):
        if g <= 0:
            return 0.0
        return math.exp(logconstant + (shape - 1) * math.log(g) - shape * g) * ndtr(
            (z - skew * g) / math.sqrt(g)
        )

    a, ea = quad(integrand, 0, 1, epsabs=2e-10, epsrel=2e-10, limit=250)
    b, eb = quad(integrand, 1, np.inf, epsabs=2e-10, epsrel=2e-10, limit=250)
    if ea + eb > 1e-7:
        raise RuntimeError("VG CDF quadrature did not converge")
    return a + b


def vg_median(p):
    mu, sigma, theta, shape = (float(p[k]) for k in ("mu", "sigma", "theta", "shape"))
    assert sigma > 0 and shape > 0
    skew = theta / sigma
    sd = math.sqrt(1 + skew**2 / shape)
    f = lambda z: vg_cdf_standard(z, skew, shape) - 0.5
    root = brentq(f, skew - 8 * sd, skew + 8 * sd, xtol=1e-10, rtol=1e-12)
    residual = abs(f(root))
    assert residual < 1e-7
    return mu + sigma * root, residual


@lru_cache(maxsize=8)
def probability_nodes(n):
    u, w = roots_legendre(n)
    return (u + 1) / 2, w / 2


def nig_median(p):
    # Invert the same normal/inverse-Gaussian mixture used by the sampler.
    # Avoid SciPy norminvgauss's PDF-integrating PPF, which can overflow.
    mu, delta, beta, gamma_ = (float(p[k]) for k in ("mu", "delta", "beta", "gamma"))
    center = mu + delta * beta / gamma_
    sd = math.sqrt(delta * (beta * beta + gamma_ * gamma_) / gamma_**3)
    previous = None
    for n in (256, 512, 1024, 2048, 4096, 8192):
        u, w = probability_nodes(n)
        g = invgauss.ppf(u, mu=1 / (delta * gamma_), scale=delta**2)
        loc = mu + beta * g
        scale = np.sqrt(g)
        f = lambda x: float(ndtr((x - loc) / scale) @ w) - 0.5
        m = brentq(f, center - 8 * sd, center + 8 * sd, xtol=1e-10, rtol=1e-12)
        if previous is not None and abs(m - previous) < 1e-7 * (1 + sd):
            return m, abs(f(m))
        previous = m
    raise RuntimeError("NIG conditional median quadrature not converged")


def conditional_median(p, family):
    if family in ("gaussian", "student"):
        return float(p["mu"]), 0.0
    if family == "vg":
        return vg_median(p)
    if family == "nig":
        return nig_median(p)
    raise ValueError(f"Unsupported Promotions family: {family}")
