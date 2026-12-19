"""Paired i.i.d. and conditional paths for the window study, ablation and benchmark."""

import hashlib
from functools import lru_cache

import numpy as np
from scipy import special, stats

import distributions
import laws

# Order follows the eight families in Supplementary Section S8.
TRUTH = {
    "gaussian": {"mu": 5.0, "sigma": 0.5},
    "student": {"mu": 5.0, "sigma": 0.5, "df": 5.0},
    "vg": {"mu": 5.0, "sigma": 0.5, "theta": 0.1, "shape": 3.0},
    "nig": {"mu": 5.0, "delta": 0.5, "beta": 0.1, "gamma": 1.0, "alpha": 1.004987562112089},
    "poisson": {"rate": 5.0},
    "nb": {"mu": 5.0, "theta": 0.5},
    "zinb": {"mu": 5.0, "theta": 0.5, "pi": 0.3},
    "beta": {"alpha": 4.0, "beta": 16.0},
}
SEEDS = [
    2325389028,
    3232962862,
    2071907148,
    4257489422,
    2254570635,
    1165633329,
    3759010458,
    1741020295,
    884414974,
    1913217057,
    46427251,
    2224708098,
    1693123541,
    581104974,
    4272915792,
    3295985854,
    3944921939,
    3158695486,
    2576765773,
    2458353562,
    1642110654,
    2309058070,
    2800105222,
    2502296549,
    3943801266,
    78019337,
    1514973326,
    4194922915,
    2436437269,
    3865650620,
    4223878404,
    2890732283,
    441803986,
    2680027246,
    1167940787,
    239751270,
    2021878485,
    1923993660,
    709936104,
    3881961399,
    1523601849,
    1001843521,
    303873428,
    666736890,
    782385085,
    1178783961,
    4212255972,
    1646130712,
    1364203029,
    374785689,
]
FAMILIES = ("gaussian", "student", "vg", "nig", "beta", "poisson", "nb", "zinb")
COUNTS = ("poisson", "nb", "zinb")

RHO_EULER = 0.9
RHO_BETA = 0.5
RHO_COUNT = 0.4


def count_parameters(p, family, mean):
    if family == "poisson":
        return {"rate": mean}
    return {**p, "mu": mean / (1 - p.get("pi", 0.0))}


def count_ppf(u, p, family):
    if family == "poisson":
        return stats.poisson.ppf(u, p["rate"])
    pi = p.get("pi", 0.0)
    rate = p["theta"] / (p["theta"] + p["mu"])
    if u <= pi:
        return 0
    return stats.nbinom.ppf((u - pi) / (1 - pi), p["theta"], rate)


def count_uniforms(iid, p, family, seed):
    if family == "poisson":
        lo = stats.poisson.cdf(iid - 1, p["rate"])
        width = stats.poisson.pmf(iid, p["rate"])
    else:
        pi = p.get("pi", 0.0)
        rate = p["theta"] / (p["theta"] + p["mu"])
        lo = (1 - pi) * stats.nbinom.cdf(iid - 1, p["theta"], rate) + pi * (iid > 0)
        width = (1 - pi) * stats.nbinom.pmf(iid, p["theta"], rate) + pi * (iid == 0)
    rng = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(3256, 1)))
    return clip_uniform(lo + width * rng.random(len(iid)))


def clip_uniform(u):
    return np.clip(u, np.finfo(float).eps, 1.0 - np.finfo(float).eps)


def trajectory(iid, p, family, seed):
    level, _ = laws.moments(p, family)
    y = np.empty_like(iid)
    state = level
    if family in ("gaussian", "student", "vg", "nig"):
        rho = RHO_EULER
        innovations = iid - level
        for i, innovation in enumerate(innovations):
            state = level + rho * (state - level) + innovation
            y[i] = state
        true_mean = level + rho * (np.r_[level, y[:-1]] - level)
        truth = {**p, "mu": p["mu"] + true_mean - level}
        np.testing.assert_allclose(y - true_mean, innovations, rtol=1e-12, atol=1e-12)
    elif family == "beta":
        rho = RHO_BETA
        phi = p["alpha"] + p["beta"]
        u = clip_uniform(special.betainc(p["alpha"], p["beta"], iid))
        np.testing.assert_allclose(special.betaincinv(p["alpha"], p["beta"], u), iid, atol=1e-9)
        for i, draw in enumerate(u):
            m = level + rho * (state - level)
            state = special.betaincinv(m * phi, (1 - m) * phi, draw)
            y[i] = state
        true_mean = level + rho * (np.r_[level, y[:-1]] - level)
        truth = {"alpha": true_mean * phi, "beta": (1 - true_mean) * phi}
        assert ((y > 0) & (y < 1)).all()
    else:
        rho = RHO_COUNT
        pi = p.get("pi", 0.0)
        # The conditional second-moment recursion must have coefficient below 1.
        second_moment_coefficient = rho**2 * (1 + 1 / p.get("theta", np.inf)) / (1 - pi)
        assert second_moment_coefficient < 1
        u = count_uniforms(iid, p, family, seed)
        np.testing.assert_array_equal([count_ppf(draw, p, family) for draw in u], iid)
        for i, draw in enumerate(u):
            m = level + rho * (state - level)
            state = count_ppf(draw, count_parameters(p, family, m), family)
            y[i] = state
        true_mean = level + rho * (np.r_[level, y[:-1]] - level)
        truth = count_parameters(p, family, true_mean)
        assert ((y >= 0) & (y == np.floor(y))).all()
    fitted_mean, variance = laws.moments(truth, family)
    np.testing.assert_allclose(fitted_mean, true_mean, rtol=1e-12)
    assert (np.asarray(variance) > 0).all() and np.isfinite(y).all()
    assert np.isfinite(laws.logpdf(y, truth, family)).all()
    return y, truth, float(np.corrcoef(y[:-1], y[1:])[0, 1])


def iid_draws(family, rng, size):
    p = TRUTH[family]
    if family in ("gaussian", "student", "vg", "nig"):
        return distributions.sample(p, family, rng, size=size)
    if family == "beta":
        return rng.beta(p["alpha"], p["beta"], size)
    if family == "poisson":
        return rng.poisson(p["rate"], size)
    draws = rng.negative_binomial(p["theta"], p["theta"] / (p["theta"] + p["mu"]), size)
    if family == "zinb":
        draws[rng.random(size) < p["pi"]] = 0
    return draws


def paired(family, seed, length=3256):
    initial = np.random.default_rng(seed)
    if family == "gaussian":
        iid = iid_draws(family, initial, length)
    else:
        suffix = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(300,)))
        # Reproduce the original 3256-point iid sampler before slicing.
        # In ZINB the Bernoulli mask is drawn after the entire NB vector.
        iid = np.r_[iid_draws(family, initial, 300), iid_draws(family, suffix, 3256 - 300)][:length]
    y, truth, _ = trajectory(iid.astype(float), TRUTH[family], family, seed)
    assert y.shape == (length,) and np.isfinite(y).all()
    return iid.astype(float), y, {k: np.broadcast_to(v, y.shape) for k, v in truth.items()}


@lru_cache(maxsize=32)
def case(mode, family, rep):
    """Return one path, its generating parameters and a digest of its numeric values."""
    if mode not in ("iid", "conditional") or not 1 <= rep <= (10 if mode == "iid" else 50):
        raise ValueError((mode, family, rep))
    iid, y, truth = paired(family, SEEDS[rep - 1], length=3256 if rep <= 10 else 1500)
    if mode == "iid":
        y, truth = iid, TRUTH[family]
    return y, truth, hashlib.sha256(y.astype("<f8").tobytes()).hexdigest()


def benchmark_case(family, rep):
    y, truth, digest = case("conditional", family, rep)
    return y[:1500], {k: v[:1500] for k, v in truth.items()}, digest
