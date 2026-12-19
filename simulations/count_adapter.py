"""Original discrete Nowcast heads, adapted only to the simulation API (B,H)."""

import torch
from scipy.special import expit


def mean(p, family):
    if family == "poisson":
        return p["rate"]
    if family == "nb":
        return p["mu"]
    pi = torch.sigmoid(p["zi"]) if torch.is_tensor(p["zi"]) else expit(p["zi"])
    return (1 - pi) * p["mu"]


def variance(p, family):
    if family == "poisson":
        return p["rate"]
    v = p["mu"] + p["mu"] ** 2 / p["theta"]
    if family == "nb":
        return v
    pi = torch.sigmoid(p["zi"]) if torch.is_tensor(p["zi"]) else expit(p["zi"])
    return (1 - pi) * v + pi * (1 - pi) * p["mu"] ** 2


def log_prob(y, p, family):
    # Exact Poisson factorial rather than Stirling approximation; same gradients.
    if family == "poisson":
        return torch.distributions.Poisson(p["rate"]).log_prob(y)
    mu, theta = p["mu"], p["theta"]
    nb = torch.distributions.NegativeBinomial(theta, logits=torch.log(mu) - torch.log(theta))
    log_nb = nb.log_prob(y)
    if family == "nb":
        return log_nb
    log_pi = torch.nn.functional.logsigmoid(p["zi"])
    log_keep = torch.nn.functional.logsigmoid(-p["zi"])
    return torch.where(y == 0, torch.logaddexp(log_pi, log_keep + log_nb), log_keep + log_nb)
