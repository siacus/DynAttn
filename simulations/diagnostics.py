"""KL diagnostic for replacing the fitted NB size at fixed means."""

import numpy as np
from scipy.special import gammaln
from scipy.stats import nbinom


def nb_kl(mu, q, r):
    a = 0.5
    kl0 = a * np.log((a + q) / (a + mu)) + mu * np.log(mu * (a + q) / (q * (a + mu)))
    delta = (
        r * np.log1p(q / r)
        - a * np.log1p(q / a)
        + mu * (np.log(r + q) - np.log(a + q))
        + gammaln(r)
        - gammaln(a)
    )
    for v in np.unique(mu):
        k = np.arange(1 + int(nbinom.isf(1.0e-14, a, a / (a + v))))
        p = nbinom.pmf(k, a, a / (a + v))
        assert abs(p.sum() - 1) < 1.0e-11
        ix = np.where(mu == v)[0]
        for j in range(0, len(ix), 128):
            i = ix[j : j + 128]
            delta[i] += (gammaln(k + a) - gammaln(r[i, None] + k)) @ p
    assert (kl0 + delta > -1e-8).all()
    return kl0.mean(), (kl0 + delta).mean()
