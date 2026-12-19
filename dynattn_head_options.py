"""Seasonal embeddings, response-mean reference and context-dependent count size."""

import math

import torch
from torch import nn
from torch.nn import functional as F


class SeasonalEmbedding(nn.Module):
    """Calendar phase embedding on absolute time, with fixed or trainable period."""

    def __init__(
        self, width, *, period=None, initial_period=None, period_bounds=(2.0, 512.0)
    ):
        super().__init__()
        low, high = period_bounds
        if not (1 < low < high) or (period is not None and not period > 1):
            raise ValueError("period and period bounds must exceed one step")
        self.log_min, self.log_max = math.log(low), math.log(high)
        self.fixed_period = period
        if period is None:
            initial = (
                math.sqrt(low * high) if initial_period is None else initial_period
            )
            if not low < initial < high:
                raise ValueError(
                    "initial period must lie strictly within period bounds"
                )
            fraction = (math.log(initial) - self.log_min) / (
                self.log_max - self.log_min
            )
            self.raw_period = nn.Parameter(
                torch.tensor(math.log(fraction / (1 - fraction)))
            )
        self.projection = nn.Parameter(torch.zeros(2, width))

    def period(self):
        if self.fixed_period is not None:
            return self.projection.new_tensor(self.fixed_period)
        return torch.exp(
            self.log_min + (self.log_max - self.log_min) * self.raw_period.sigmoid()
        )

    def forward(self, time_index):
        phase = time_index.to(self.projection) * (2 * math.pi / self.period())
        return torch.stack((phase.sin(), phase.cos()), dim=-1) @ self.projection


def correct_mean(parameters, family, reference):
    """Apply a residual on the identity, log, or logit scale of the mean."""
    p = dict(parameters)
    if family == "beta":
        concentration = p["alpha"] + p["beta"]
        logit = torch.log(p["alpha"]) - torch.log(p["beta"])
        mean = torch.sigmoid(logit + torch.logit(reference.clamp(1e-6, 1 - 1e-6)))
        mean = mean.clamp(1e-6, 1 - 1e-6)
        p["alpha"], p["beta"] = concentration * mean, concentration * (1 - mean)
    elif family in {"poisson", "nb", "zinb"}:
        key = "rate" if family == "poisson" else "mu"
        factor = p[key].clamp_min(1e-6) / math.log(2)
        mean = reference.clamp_min(1e-6) * factor
        if family == "zinb":
            # Anchor the mean of the full mixture, retaining its zero logit.
            mean = mean / torch.sigmoid(-p["zi"]).clamp_min(1e-6)
        p[key] = mean
    else:
        # Translating the location translates the mean, including for VG and NIG.
        p["mu"] = p["mu"] + reference
    return p


class HeadOptions(nn.Module):
    """Adapt either the native dict output or the benchmark's (parameters, gates)."""

    def __init__(
        self,
        model,
        family,
        *,
        dynamic_parameters=False,
        mean_correction=False,
        seasonal_embedding=False,
        seasonal_period=None,
        initial_seasonal_period=None,
        local_parameters=False,
    ):
        super().__init__()
        self.model = model
        self.family = family
        self.mean_correction = mean_correction
        self.seasonal = None
        if seasonal_embedding:
            self.seasonal = SeasonalEmbedding(
                model.proj.out_features,
                period=seasonal_period,
                initial_period=initial_seasonal_period,
            ).to(model.proj.weight)
        self.theta_adjustment = None
        if (dynamic_parameters or local_parameters) and family == "zinb":
            width = model.proj.out_features
            self.theta_adjustment = nn.Linear(
                width, 1, bias=local_parameters, device="meta"
            )
            self.theta_adjustment.weight = nn.Parameter(
                model.proj.weight.new_zeros(1, width)
            )
            if local_parameters:
                self.theta_adjustment.bias = nn.Parameter(
                    model.proj.weight.new_zeros(1)
                )
                del model.nb_log_theta
                # The base head reads this placeholder before the local size is assigned.
                model.register_buffer(
                    "nb_log_theta", model.proj.weight.new_zeros(1), persistent=False
                )

    def gates(self):
        return self.model.gates()

    def forward(self, x, *args, reference_mean=None, time_index=None, **kwargs):
        if self.mean_correction and reference_mean is None:
            raise ValueError(
                "mean correction requires a reference on the response scale"
            )

        hooks, states = [], []
        if self.seasonal is not None:
            if time_index is None or time_index.shape != x.shape[:2]:
                raise ValueError(
                    "seasonal embedding requires one absolute timestamp per input token"
                )
            hooks.append(
                self.model.posenc.register_forward_hook(
                    lambda _module, _inputs, output: output + self.seasonal(time_index)
                )
            )
        if self.theta_adjustment is not None:

            def capture(_module, inputs):
                states.append(inputs[0])

            hooks.append(self.model.zi_head.register_forward_pre_hook(capture))
        try:
            outputs = self.model(x, *args, **kwargs)
        finally:
            for hook in hooks:
                hook.remove()

        paired = isinstance(outputs, tuple)
        parameters = dict(outputs[0] if paired else outputs)
        if self.theta_adjustment is not None:
            adjustment = self.theta_adjustment(states[0]).reshape_as(
                parameters["theta"]
            )
            parameters["theta"] = F.softplus(
                self.model.nb_log_theta + adjustment
            ).clamp_min(1e-8)
        if self.mean_correction:
            reference = reference_mean.to(x).reshape(len(x), 1)
            if (
                parameters.get(
                    "rate", parameters.get("mu", parameters.get("alpha"))
                ).ndim
                == 3
            ):
                reference = reference.unsqueeze(-1)
            parameters = correct_mean(parameters, self.family, reference)
        return (parameters, outputs[1]) if paired else parameters


class DynAttnHead(HeadOptions):
    """Current specification, with a local ZINB size and a causal mean reference."""

    def __init__(self, model, family, *, mean_correction=True, **seasonal):
        super().__init__(
            model,
            family,
            mean_correction=mean_correction,
            local_parameters=True,
            **seasonal,
        )
