"""Shared attention, statistical heads and fitting routines for the paper.

The simulation drivers adapt the encoder to the continuous families.
The applications use these native count heads with the settings in S17.
"""

import os
import contextlib, random, math
from dataclasses import dataclass
from typing import Optional, Dict, List
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

_EPS = 1e-8


@dataclass
class Args:
    """Optimisation defaults shared by US births and COVID-19."""

    family: str
    seq_len: int
    max_windows_per_anchor: int
    lr: float
    rolling_epochs: int
    batch_size: int
    seed: int
    y_transform: str = "none"
    lambda_en: float = 1e-3
    alpha_en: float = 0.5
    lambda_mse: float = 1.0
    wmse_alpha: float = 3.0
    weight_decay: float = 1e-2
    grad_clip: float = 1.0
    deterministic: bool = False
    no_tf32: bool = False
    horizon_gamma: float = 0.94


class AmpPolicy:
    """
    - deterministic=True -> strict fp32, TF32 OFF, AMP OFF, deterministic kernels.
    - otherwise:
        * CUDA: bf16 if supported (no GradScaler), else fp16 + GradScaler. TF32 configurable.
        * MPS: fp16 AMP.
        * CPU: fp32.
    """

    def __init__(
        self, device: str, deterministic: bool = False, allow_tf32: bool = True
    ):
        self.device = device
        self.deterministic = deterministic
        self.enabled = False
        self.autocast_kwargs = {}
        self.scaler = None

        if deterministic:
            torch.use_deterministic_algorithms(True, warn_only=False)
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.deterministic = True
            try:
                torch.set_float32_matmul_precision("highest")
            except Exception:
                pass
            if torch.cuda.is_available():
                torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
            if self.device == "cuda" and "CUBLAS_WORKSPACE_CONFIG" not in os.environ:
                os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
            return

        if self.device == "cuda" and torch.cuda.is_available():
            torch.backends.cuda.matmul.allow_tf32 = bool(allow_tf32)
            torch.backends.cudnn.allow_tf32 = bool(allow_tf32)
            if torch.cuda.is_bf16_supported():
                self.enabled = True
                self.autocast_kwargs = dict(device_type="cuda", dtype=torch.bfloat16)
                self.scaler = None
            else:
                self.enabled = True
                self.autocast_kwargs = dict(device_type="cuda", dtype=torch.float16)
                self.scaler = torch.cuda.amp.GradScaler()
        elif (
            self.device == "mps"
            and getattr(torch.backends, "mps", None)
            and torch.backends.mps.is_available()
        ):
            # MPS fp16 autocast is numerically unstable for MultiheadAttention (no GradScaler
            # either), and Apple Silicon executes fp32 natively — run fp32 instead.
            self.enabled = False
            self.autocast_kwargs = {}
            self.scaler = None
        else:
            self.enabled = False
            self.autocast_kwargs = {}
            self.scaler = None

    @contextlib.contextmanager
    def autocast(self):
        if self.enabled:
            with torch.autocast(**self.autocast_kwargs):
                yield
        else:
            yield

    def backward_step(
        self,
        loss: torch.Tensor,
        optimizer: torch.optim.Optimizer,
        grad_clip: Optional[float] = None,
        params=None,
    ):
        if self.scaler is None:
            loss.backward()
            if grad_clip and grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(
                    params
                    if params is not None
                    else optimizer.param_groups[0]["params"],
                    grad_clip,
                )
            optimizer.step()
        else:
            self.scaler.scale(loss).backward()
            if grad_clip and grad_clip > 0:
                self.scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(
                    params
                    if params is not None
                    else optimizer.param_groups[0]["params"],
                    grad_clip,
                )
            self.scaler.step(optimizer)
            self.scaler.update()


def set_global_seed(seed: int, device: str):
    random.seed(seed)
    try:
        import numpy as _np

        _np.random.seed(seed)
    except Exception:
        pass
    torch.manual_seed(seed)
    if device == "cuda" and torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 16384):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len).unsqueeze(1).float()
        div = torch.exp(
            torch.arange(0, d_model, 2).float()
            * (-torch.log(torch.tensor(10000.0)) / d_model)
        )
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x):  # x:(B,S,d)
        return x + self.pe[:, : x.size(1), :]


def horizon_posenc(H: int, d: int, device: torch.device) -> torch.Tensor:
    """Sinusoidal encoding for horizon steps 1..H -> (1,H,d)"""
    pos = torch.arange(1, H + 1, device=device, dtype=torch.float32).unsqueeze(
        1
    )  # (H,1)
    div = torch.exp(
        torch.arange(0, d, 2, device=device, dtype=torch.float32)
        * (-math.log(10000.0) / d)
    )
    pe = torch.zeros(H, d, device=device)
    pe[:, 0::2] = torch.sin(pos * div)
    pe[:, 1::2] = torch.cos(pos * div)
    return pe.unsqueeze(0)  # (1,H,d)


class AttnEncoderLayer(nn.Module):
    def __init__(self, d_model: int, nhead: int, dim_ff: int, dropout: float):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(
            d_model, nhead, dropout=dropout, batch_first=True
        )
        self.linear1 = nn.Linear(d_model, dim_ff)
        self.linear2 = nn.Linear(dim_ff, d_model)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.dropout = nn.Dropout(dropout)
        self.act = nn.GELU()
        self.last_attn_weights = None

    def forward(self, src, src_key_padding_mask=None):
        x = self.norm1(src)
        attn_out, w = self.self_attn(
            x,
            x,
            x,
            key_padding_mask=src_key_padding_mask,
            need_weights=True,
            average_attn_weights=False,
        )
        self.last_attn_weights = w
        src = src + self.dropout1(attn_out)
        y = self.norm2(src)
        y = self.linear2(self.dropout(self.act(self.linear1(y))))
        return src + self.dropout2(y)


class MLP(nn.Module):
    def __init__(self, d_in, d_hid, d_out, p=0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_in, d_hid), nn.GELU(), nn.Dropout(p), nn.Linear(d_hid, d_out)
        )

    def forward(self, x):  # works with (..., d_in)
        orig = x.shape
        x = x.reshape(-1, orig[-1])
        y = self.net(x)
        return y.reshape(*orig[:-1], y.shape[-1])


class NowcastZINB(nn.Module):
    """
    Single-output nowcast model.
    Supported families: gaussian, student_t, beta, poisson, nb, zinb (default).
    """

    def __init__(
        self,
        feature_dim: int,
        hidden_size=256,
        shared_passes=4,
        n_heads=8,
        dropout=0.1,
        input_layer_norm=True,
        head_hidden=128,
        family: str = "zinb",
    ):
        super().__init__()
        self.family = family.lower()
        self.g_unconstrained = nn.Parameter(torch.zeros(feature_dim))
        nn.init.normal_(self.g_unconstrained, std=0.02)

        self.input_norm = (
            nn.LayerNorm(feature_dim) if input_layer_norm else nn.Identity()
        )
        self.proj = nn.Linear(feature_dim, hidden_size)
        self.posenc = PositionalEncoding(hidden_size)
        self.shared_layer = AttnEncoderLayer(
            hidden_size, n_heads, 4 * hidden_size, dropout
        )
        self.shared_passes = shared_passes
        self.cls = nn.Parameter(torch.zeros(1, 1, hidden_size))
        nn.init.trunc_normal_(self.cls, std=0.02)

        if self.family == "gaussian":
            self.mu_head = MLP(hidden_size, head_hidden, 1, p=dropout)
            self.sigma_head = MLP(hidden_size, head_hidden, 1, p=dropout)
        elif self.family == "student_t":
            self.mu_head = MLP(hidden_size, head_hidden, 1, p=dropout)
            self.sigma_head = MLP(hidden_size, head_hidden, 1, p=dropout)
            self.df_head = MLP(hidden_size, head_hidden, 1, p=dropout)
        elif self.family == "poisson":
            self.rate_head = MLP(hidden_size, head_hidden, 1, p=dropout)
        elif self.family == "beta":
            self.alpha_head = MLP(hidden_size, head_hidden, 1, p=dropout)
            self.beta_head = MLP(hidden_size, head_hidden, 1, p=dropout)
        elif self.family == "nb":
            self.mu_head = MLP(hidden_size, head_hidden, 1, p=dropout)
            self.theta_head = MLP(hidden_size, head_hidden, 1, p=dropout)
        elif self.family == "zinb":
            self.mu_head = MLP(hidden_size, head_hidden, 1, p=dropout)
            self.zi_head = MLP(hidden_size, head_hidden, 1, p=dropout)
            self.nb_log_theta = nn.Parameter(torch.zeros(1))  # global θ
        else:
            raise ValueError(f"Unsupported family: {family!r}")

    def gates(self):
        s = F.softplus(self.g_unconstrained)
        return F.relu(s - 1e-4)

    def forward(
        self,
        x: torch.Tensor,
        gate_mask: Optional[torch.Tensor] = None,
        return_attention: bool = False,
    ):
        B, S, Fdim = x.shape
        g = self.gates()
        if gate_mask is not None:
            g = g * gate_mask.view(-1)
        xg = x * g.view(1, 1, Fdim)

        z = self.proj(self.input_norm(xg))
        z = self.posenc(z)
        cls = self.cls.expand(B, 1, -1)
        z = torch.cat([cls, z], dim=1)

        attn_list = []
        h = z
        for _ in range(self.shared_passes):
            h = self.shared_layer(h)
            if return_attention and self.shared_layer.last_attn_weights is not None:
                attn_list.append(self.shared_layer.last_attn_weights)

        pooled = h[:, 0, :]  # (B,hidden)
        out: Dict[str, torch.Tensor] = {"gates": g}

        if self.family == "gaussian":
            out["mu"] = self.mu_head(pooled).clamp(-50, 50).view(B, 1, 1)
            out["sigma"] = (F.softplus(self.sigma_head(pooled)) + 1e-3).view(B, 1, 1)
        elif self.family == "student_t":
            out["mu"] = self.mu_head(pooled).clamp(-50, 50).view(B, 1, 1)
            out["sigma"] = (F.softplus(self.sigma_head(pooled)) + 1e-3).view(B, 1, 1)
            out["df"] = (F.softplus(self.df_head(pooled)) + 2.0).view(B, 1, 1)
        elif self.family == "poisson":
            out["rate"] = (F.softplus(self.rate_head(pooled)) + 1e-8).view(B, 1, 1)
        elif self.family == "beta":
            out["alpha"] = (F.softplus(self.alpha_head(pooled)) + 1e-4).view(B, 1, 1)
            out["beta"] = (F.softplus(self.beta_head(pooled)) + 1e-4).view(B, 1, 1)
        elif self.family == "nb":
            out["mu"] = (F.softplus(self.mu_head(pooled)) + 1e-8).view(B, 1, 1)
            out["theta"] = (F.softplus(self.theta_head(pooled)) + 1e-8).view(B, 1, 1)
        elif self.family == "zinb":
            out["mu"] = F.softplus(self.mu_head(pooled)).view(B, 1, 1)
            out["zi"] = self.zi_head(pooled).view(B, 1, 1)
            out["theta"] = F.softplus(self.nb_log_theta).view(1, 1).expand(B, 1, 1)

        if return_attention and len(attn_list) > 0:
            out["attn"] = attn_list
        return out


class MultiNowcastZINB(nn.Module):
    """
    Single model producing H-horizon outputs per window end.
    - Shared gated feature trunk.
    - Causal GRU decoder along horizon axis to induce autocorrelation.
    - Heads map each horizon state to distribution params for the chosen family.
    Supported families: gaussian, student_t, beta, poisson, nb, zinb (default).
    """

    def __init__(
        self,
        feature_dim: int,
        hidden_size=256,
        shared_passes=4,
        n_heads=8,
        dropout=0.1,
        input_layer_norm=True,
        head_hidden=128,
        decoder: str = "gru",
        family: str = "zinb",
    ):
        super().__init__()
        self.family = family.lower()
        self.g_unconstrained = nn.Parameter(torch.zeros(feature_dim))
        nn.init.normal_(self.g_unconstrained, std=0.02)

        self.input_norm = (
            nn.LayerNorm(feature_dim) if input_layer_norm else nn.Identity()
        )
        self.proj = nn.Linear(feature_dim, hidden_size)
        self.posenc = PositionalEncoding(hidden_size)
        self.shared_layer = AttnEncoderLayer(
            hidden_size, n_heads, 4 * hidden_size, dropout
        )
        self.shared_passes = shared_passes
        self.cls = nn.Parameter(torch.zeros(1, 1, hidden_size))
        nn.init.trunc_normal_(self.cls, std=0.02)

        # Horizon decoder (causal)
        assert decoder in ("gru",)
        self.decoder_type = decoder
        self.gru = nn.GRU(
            input_size=hidden_size,
            hidden_size=hidden_size,
            num_layers=1,
            batch_first=True,
        )
        self.init_h = nn.Linear(hidden_size, hidden_size)

        # Per-horizon heads (time-distributed)
        if self.family == "gaussian":
            self.mu_head = MLP(hidden_size, head_hidden, 1, p=dropout)
            self.sigma_head = MLP(hidden_size, head_hidden, 1, p=dropout)
        elif self.family == "student_t":
            self.mu_head = MLP(hidden_size, head_hidden, 1, p=dropout)
            self.sigma_head = MLP(hidden_size, head_hidden, 1, p=dropout)
            self.df_head = MLP(hidden_size, head_hidden, 1, p=dropout)
        elif self.family == "poisson":
            self.rate_head = MLP(hidden_size, head_hidden, 1, p=dropout)
        elif self.family == "beta":
            self.alpha_head = MLP(hidden_size, head_hidden, 1, p=dropout)
            self.beta_head = MLP(hidden_size, head_hidden, 1, p=dropout)
        elif self.family == "nb":
            self.mu_head = MLP(hidden_size, head_hidden, 1, p=dropout)
            self.theta_head = MLP(hidden_size, head_hidden, 1, p=dropout)
        elif self.family == "zinb":
            self.mu_head = MLP(hidden_size, head_hidden, 1, p=dropout)
            self.zi_head = MLP(hidden_size, head_hidden, 1, p=dropout)
            self.nb_log_theta = nn.Parameter(
                torch.zeros(1)
            )  # global θ shared across horizons
        else:
            raise ValueError(f"Unsupported family: {family!r}")

    def gates(self):
        s = F.softplus(self.g_unconstrained)
        return F.relu(s - 1e-4)

    def forward(
        self, x: torch.Tensor, H: int, gate_mask: Optional[torch.Tensor] = None
    ):
        """x: (B,S,F) -> returns dict with per-family params shaped (B,H), plus gates: (F,)"""
        B, S, Fdim = x.shape
        g = self.gates()
        if gate_mask is not None:
            g = g * gate_mask.view(-1)
        xg = x * g.view(1, 1, Fdim)

        z = self.proj(self.input_norm(xg))
        z = self.posenc(z)
        cls = self.cls.expand(B, 1, -1)
        z = torch.cat([cls, z], dim=1)
        h = z
        for _ in range(self.shared_passes):
            h = self.shared_layer(h)
        pooled = h[:, 0, :]  # (B,hidden)

        # Build causal horizon sequence input: repeat pooled + positional enc
        pos = horizon_posenc(H, pooled.size(-1), device=pooled.device)  # (1,H,d)
        dec_in = pooled.unsqueeze(1).repeat(1, H, 1) + pos  # (B,H,d)
        h0 = torch.tanh(self.init_h(pooled)).unsqueeze(0)  # (1,B,d)
        seq, _ = self.gru(dec_in, h0)  # (B,H,d)

        out: Dict[str, torch.Tensor] = {"gates": g}
        if self.family == "gaussian":
            out["mu"] = self.mu_head(seq).squeeze(-1).clamp(-50, 50)  # (B,H)
            out["sigma"] = F.softplus(self.sigma_head(seq).squeeze(-1)) + 1e-3
        elif self.family == "student_t":
            out["mu"] = self.mu_head(seq).squeeze(-1).clamp(-50, 50)
            out["sigma"] = F.softplus(self.sigma_head(seq).squeeze(-1)) + 1e-3
            out["df"] = F.softplus(self.df_head(seq).squeeze(-1)) + 2.0
        elif self.family == "poisson":
            out["rate"] = F.softplus(self.rate_head(seq).squeeze(-1)) + 1e-8
        elif self.family == "beta":
            out["alpha"] = F.softplus(self.alpha_head(seq).squeeze(-1)) + 1e-4
            out["beta"] = F.softplus(self.beta_head(seq).squeeze(-1)) + 1e-4
        elif self.family == "nb":
            out["mu"] = F.softplus(self.mu_head(seq).squeeze(-1)) + 1e-8
            out["theta"] = F.softplus(self.theta_head(seq).squeeze(-1)) + 1e-8
        elif self.family == "zinb":
            out["mu"] = F.softplus(self.mu_head(seq).squeeze(-1))
            out["zi"] = self.zi_head(seq).squeeze(-1)
            out["theta"] = F.softplus(self.nb_log_theta).view(1, 1).expand(B, H)
        return out


def _beta_nll_elem(
    alpha: torch.Tensor, beta: torch.Tensor, y: torch.Tensor
) -> torch.Tensor:
    """Native Beta likelihood on the open unit interval; never clip observations."""
    if not torch.isfinite(y).all() or torch.any((y <= 0) | (y >= 1)):
        raise ValueError("Beta targets must be finite and strictly between 0 and 1.")
    return -torch.distributions.Beta(alpha, beta).log_prob(y)


def _gaussian_nll_elem(
    mu: torch.Tensor, sigma: torch.Tensor, y: torch.Tensor
) -> torch.Tensor:
    sigma = sigma.clamp(min=1e-3)
    z = ((y - mu) / sigma).clamp(-1e3, 1e3)
    return 0.5 * (math.log(2 * math.pi) + 2 * torch.log(sigma) + z * z)


def _student_t_nll_elem(
    mu: torch.Tensor, sigma: torch.Tensor, df: torch.Tensor, y: torch.Tensor
) -> torch.Tensor:
    sigma = sigma.clamp(min=1e-3)
    z = ((y - mu) / sigma).clamp(-1e3, 1e3)
    return -(
        torch.lgamma((df + 1.0) / 2.0)
        - torch.lgamma(df / 2.0)
        - 0.5 * torch.log(df * math.pi)
        - torch.log(sigma)
        - ((df + 1.0) / 2.0) * torch.log1p((z * z) / df)
    )


def _nb_nll_elem(
    mu: torch.Tensor, theta: torch.Tensor, y: torch.Tensor
) -> torch.Tensor:
    y = torch.clamp(y, min=0.0)
    theta = torch.clamp(theta, min=_EPS)
    mu = torch.clamp(mu, min=_EPS)
    return -(
        torch.lgamma(y + theta)
        - torch.lgamma(theta)
        - torch.lgamma(y + 1.0)
        + theta * (torch.log(theta) - torch.log(theta + mu))
        + y * (torch.log(mu) - torch.log(theta + mu))
    )


def _poisson_nll_elem(rate: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    rate = torch.clamp(rate, min=_EPS)
    return F.poisson_nll_loss(
        torch.log(rate), y, log_input=True, full=True, reduction="none"
    )


def _zinb_nll_elem(
    y: torch.Tensor,
    mu: torch.Tensor,
    theta: torch.Tensor,
    logit_pi: torch.Tensor,
    eps: float = _EPS,
) -> torch.Tensor:
    pi = torch.clamp(torch.sigmoid(logit_pi), 1e-6, 1 - 1e-6)
    mu = (mu + eps).clamp_min(1e-6)
    theta = (theta + eps).clamp_min(1e-6)
    t1 = torch.lgamma(y + theta) - torch.lgamma(theta) - torch.lgamma(y + 1)
    t2 = theta * (torch.log(theta) - torch.log(theta + mu))
    t3 = y * (torch.log(mu) - torch.log(theta + mu))
    log_nb = t1 + t2 + t3
    is_zero = (y == 0).float()
    nb_zero_logp = theta * torch.log(theta / (theta + mu))
    log_prob_zero = torch.log(pi + (1 - pi) * torch.exp(nb_zero_logp) + eps)
    log_prob_pos = torch.log1p(-pi) + log_nb
    return -(is_zero * log_prob_zero + (1 - is_zero) * log_prob_pos)


def expected_value(out: Dict[str, torch.Tensor], family: str) -> torch.Tensor:
    """Family-aware expected value from a model output dict."""
    family = family.lower()
    if family in {"gaussian", "student_t", "nb"}:
        return out["mu"]
    if family == "poisson":
        return out["rate"]
    if family == "zinb":
        return (1.0 - torch.sigmoid(out["zi"])) * out["mu"]
    if family == "beta":
        return out["alpha"] / (out["alpha"] + out["beta"])
    raise ValueError(f"Unsupported family: {family!r}")


def elastic_net_penalty(g: torch.Tensor, lam: float, alpha: float):
    if lam <= 0:
        return g.new_tensor(0.0)
    l1 = g.sum()
    l2 = (g * g).sum()
    return lam * (alpha * l1 + (1.0 - alpha) * l2)


def loss_nowcast(
    out: Dict[str, torch.Tensor],
    tgt: Dict[str, torch.Tensor],
    family: str,
    y_transform: str,
    lambda_en: float,
    alpha_en: float,
    lambda_mse: float,
    wmse_alpha: float,
):
    """Single-horizon loss for any family + y_transform."""
    y = tgt["y"]  # (B,1,1) — in model (transformed) space
    family = family.lower()
    y_transform = (y_transform or "none").lower()

    if family == "gaussian":
        nll = _gaussian_nll_elem(out["mu"], out["sigma"], y).mean()
    elif family == "student_t":
        nll = _student_t_nll_elem(out["mu"], out["sigma"], out["df"], y).mean()
    elif family == "poisson":
        nll = _poisson_nll_elem(out["rate"], y).mean()
    elif family == "nb":
        nll = _nb_nll_elem(out["mu"], out["theta"], y).mean()
    elif family == "zinb":
        nll = _zinb_nll_elem(y, out["mu"], out["theta"], out["zi"]).mean()
    elif family == "beta":
        if y_transform != "none":
            raise ValueError("Beta requires y_transform='none'.")
        nll = _beta_nll_elem(out["alpha"], out["beta"], y).mean()
    else:
        raise ValueError(f"Unsupported family: {family!r}")

    ev = expected_value(out, family)
    w = 1.0 + wmse_alpha * (y > 0).float()
    if y_transform == "log1p":
        diff = ev - y
    else:
        diff = torch.log1p(ev.clamp_min(0.0)) - torch.log1p(y.clamp_min(0.0))
    wmse = (w * diff.pow(2)).mean()

    en = elastic_net_penalty(out["gates"], lambda_en, alpha_en)
    return nll + lambda_mse * wmse + en


def loss_nowcast_multi(
    out: Dict[str, torch.Tensor],
    Y: torch.Tensor,
    family: str,
    y_transform: str,
    lambda_en: float,
    alpha_en: float,
    lambda_mse: float,
    wmse_alpha: float,
    w_h: torch.Tensor,
):
    """
    Multi-horizon loss for any family + y_transform.
    out: per-family params shaped (B,H)
    Y:   (B,H) — in model (transformed) space
    w_h: (H,) normalized horizon weights
    """
    y = Y
    family = family.lower()
    y_transform = (y_transform or "none").lower()

    if family == "gaussian":
        elem_nll = _gaussian_nll_elem(out["mu"], out["sigma"], y)
    elif family == "student_t":
        elem_nll = _student_t_nll_elem(out["mu"], out["sigma"], out["df"], y)
    elif family == "poisson":
        elem_nll = _poisson_nll_elem(out["rate"], y)
    elif family == "nb":
        elem_nll = _nb_nll_elem(out["mu"], out["theta"], y)
    elif family == "zinb":
        elem_nll = _zinb_nll_elem(y, out["mu"], out["theta"], out["zi"])
    elif family == "beta":
        if y_transform != "none":
            raise ValueError("Beta requires y_transform='none'.")
        elem_nll = _beta_nll_elem(out["alpha"], out["beta"], y)
    else:
        raise ValueError(f"Unsupported family: {family!r}")

    ll_h = elem_nll.mean(dim=0)  # (H,)

    ev = expected_value(out, family)  # (B,H)
    wpos = 1.0 + wmse_alpha * (y > 0).float()
    if y_transform == "log1p":
        diff = ev - y
    else:
        diff = torch.log1p(ev.clamp_min(0.0)) - torch.log1p(y.clamp_min(0.0))
    wmse_h = (wpos * diff.pow(2)).mean(dim=0)  # (H,)

    Lh = ll_h + lambda_mse * wmse_h
    main = (w_h * Lh).sum()
    en = elastic_net_penalty(out["gates"], lambda_en, alpha_en)
    return main + en, ll_h.detach(), wmse_h.detach(), Lh.detach()


def train_one_shot(
    model: nn.Module,
    X: torch.Tensor,
    Y_dict_or_mat,
    a: "Args",
    device: str,
    epochs: int,
    multi: bool = False,
    w_h: Optional[torch.Tensor] = None,
):
    opt = getattr(model, "_opt", None)
    if opt is None:
        opt = torch.optim.AdamW(
            model.parameters(), lr=a.lr, weight_decay=a.weight_decay
        )
        model._opt = opt

    policy = AmpPolicy(
        device=device, deterministic=a.deterministic, allow_tf32=not a.no_tf32
    )
    fam = a.family
    ytrans = getattr(a, "y_transform", "none")
    B = X.shape[0]
    bs = max(1, int(getattr(a, "batch_size", 0) or B))

    for _ in range(epochs):
        for bi in range(0, B, bs):
            xb = X[bi : bi + bs]
            if multi:
                yb = Y_dict_or_mat[bi : bi + bs]
            else:
                yb = {k: v[bi : bi + bs] for k, v in Y_dict_or_mat.items()}

            opt.zero_grad(set_to_none=True)
            if policy.enabled:
                with policy.autocast():
                    if multi:
                        out = model(xb, H=yb.shape[1])
                    else:
                        out = model(xb)
                # upcast to fp32 for numerically stable loss under AMP
                out32 = {
                    k: (v.float() if torch.is_tensor(v) else v) for k, v in out.items()
                }
                with torch.autocast(device_type=device, enabled=False):
                    if multi:
                        y32 = yb.float()
                        loss, _, _, _ = loss_nowcast_multi(
                            out32,
                            y32,
                            fam,
                            ytrans,
                            a.lambda_en,
                            a.alpha_en,
                            a.lambda_mse,
                            a.wmse_alpha,
                            w_h
                            if w_h is not None
                            else torch.ones(y32.shape[1], device=xb.device)
                            / y32.shape[1],
                        )
                    else:
                        yb32 = {k: v.float() for k, v in yb.items()}
                        loss = loss_nowcast(
                            out32,
                            yb32,
                            fam,
                            ytrans,
                            a.lambda_en,
                            a.alpha_en,
                            a.lambda_mse,
                            a.wmse_alpha,
                        )
            else:
                if multi:
                    out = model(xb, H=yb.shape[1])
                    loss, _, _, _ = loss_nowcast_multi(
                        out,
                        yb,
                        fam,
                        ytrans,
                        a.lambda_en,
                        a.alpha_en,
                        a.lambda_mse,
                        a.wmse_alpha,
                        w_h
                        if w_h is not None
                        else torch.ones(yb.shape[1], device=xb.device) / yb.shape[1],
                    )
                else:
                    out = model(xb)
                    loss = loss_nowcast(
                        out,
                        yb,
                        fam,
                        ytrans,
                        a.lambda_en,
                        a.alpha_en,
                        a.lambda_mse,
                        a.wmse_alpha,
                    )

            if torch.isnan(loss) or torch.isinf(loss):
                raise RuntimeError(
                    "Loss became NaN/Inf — check inputs or run with --deterministic"
                )

            policy.backward_step(
                loss, opt, grad_clip=a.grad_clip, params=model.parameters()
            )


def compute_horizon_scales(
    y_multi_np: np.ndarray, train_anchors: List[int]
) -> np.ndarray:
    """
    y_multi_np: (T,H) numpy
    return s_h: (H,) std of log1p(y) over training anchors (finite only), fallback 1.0
    """
    idx = np.array(train_anchors, dtype=int)
    sub = y_multi_np[idx, :]  # (N,H)
    sub = np.where(np.isfinite(sub), sub, np.nan)
    logp = np.log1p(np.clip(sub, a_min=0, a_max=None))
    s = np.nanstd(logp, axis=0, ddof=0)
    s = np.where(np.isfinite(s) & (s > 0), s, 1.0)
    return s


def make_horizon_weights(
    H: int,
    gamma: float,
    s_h: Optional[np.ndarray],
    use_scale: bool,
    device: torch.device,
) -> torch.Tensor:
    idx = np.arange(H)
    w = gamma**idx
    if use_scale and s_h is not None:
        w = w / (s_h**2 + 1e-8)
    w = w / (w.sum() if w.sum() > 0 else 1.0)
    return torch.tensor(w, dtype=torch.float32, device=device)
