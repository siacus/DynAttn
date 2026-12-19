"""Country-specific DynAttn implementation shared by the three fitted count families."""

import contextlib
import math
import random
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from scipy.special import expit
from scipy.stats import nbinom, poisson

from common import H, LEVELS, features, fit_units, save_forecast


def _forward_fill_2d(arr: torch.Tensor) -> torch.Tensor:
    x = arr.clone()
    T, Fcols = x.shape
    finite = torch.isfinite(x)
    last = torch.zeros(Fcols, device=x.device, dtype=x.dtype)
    first_finite_idx = torch.argmax(finite.int(), dim=0)
    for j in range(Fcols):
        if finite[first_finite_idx[j], j]:
            last[j] = x[first_finite_idx[j], j]
        else:
            last[j] = 0.0
    for t in range(T):
        row = x[t]
        mask = finite[t]
        last = torch.where(mask, row, last)
        x[t] = torch.where(mask, row, last)
    return torch.nan_to_num(x, nan=0.0)


def _bfill_leading_with_first(arr: torch.Tensor) -> torch.Tensor:
    x = arr.clone()
    finite = torch.isfinite(x)
    first_finite_idx = torch.argmax(finite.int(), dim=0)
    for j in range(x.shape[1]):
        idx = int(first_finite_idx[j].item())
        if finite[idx, j] and idx > 0:
            x[:idx, j] = x[idx, j]
        elif not finite[idx, j]:
            x[:, j] = 0.0
    return x


def make_windows_nowcast_multi(
    feats_raw: torch.Tensor,  # (T,F)
    y_multi: torch.Tensor,  # (T,H)
    seq_len: int = 48,
) -> Tuple[torch.Tensor, torch.Tensor, List[int], torch.Tensor, torch.Tensor]:
    """
    Multi-target: returns X:(B,S,F), Y_multi:(B,H), ends, mu, sd
    """
    assert feats_raw.ndim == 2 and y_multi.ndim == 2
    T, Fdim = feats_raw.shape
    assert y_multi.shape[0] == T
    feats = _forward_fill_2d(_bfill_leading_with_first(feats_raw))
    mu = feats.mean(dim=0, keepdim=True)
    sd = feats.std(dim=0, unbiased=False, keepdim=True).clamp_min(1e-6)
    feats = (feats - mu) / sd

    X_list, Y_list, ends = [], [], []
    for end in range(seq_len - 1, T):
        if not torch.isfinite(y_multi[end]).all():
            # All horizon labels must be observed.
            continue
        start = end - (seq_len - 1)
        X_win = feats[start : end + 1, :]
        X_list.append(X_win)
        Y_list.append(y_multi[end].view(1, -1))  # (1,H)
        ends.append(end)

    if len(ends) == 0:
        X = torch.empty(0, seq_len, Fdim)
        Y = torch.empty(0, y_multi.shape[1])
    else:
        X = torch.stack(X_list, dim=0)
        Y = torch.cat(Y_list, dim=0)  # (B,H)
    return X, Y, ends, mu, sd


# ----------------------- Model blocks -----------------------


class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 16384):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len).unsqueeze(1).float()
        div = torch.exp(
            torch.arange(0, d_model, 2).float() * (-torch.log(torch.tensor(10000.0)) / d_model)
        )
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x):  # x:(B,S,d)
        return x + self.pe[:, : x.size(1), :]


def horizon_posenc(H: int, d: int, device: torch.device) -> torch.Tensor:
    """Sinusoidal encoding for horizon steps 1..H -> (1,H,d)"""
    pos = torch.arange(1, H + 1, device=device, dtype=torch.float32).unsqueeze(1)  # (H,1)
    div = torch.exp(
        torch.arange(0, d, 2, device=device, dtype=torch.float32) * (-math.log(10000.0) / d)
    )
    pe = torch.zeros(H, d, device=device)
    pe[:, 0::2] = torch.sin(pos * div)
    pe[:, 1::2] = torch.cos(pos * div)
    return pe.unsqueeze(0)  # (1,H,d)


class AttnEncoderLayer(nn.Module):
    def __init__(self, d_model: int, nhead: int, dim_ff: int, dropout: float):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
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


class MultiNowcastZINB(nn.Module):
    """
    Single model producing H-horizon outputs per window end.
    - Shared gated feature trunk.
    - Causal GRU decoder along horizon axis.
    - Heads map each horizon state to ZINB params.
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
    ):
        super().__init__()
        self.g_unconstrained = nn.Parameter(torch.zeros(feature_dim))
        nn.init.normal_(self.g_unconstrained, std=0.02)

        self.input_norm = nn.LayerNorm(feature_dim) if input_layer_norm else nn.Identity()
        self.proj = nn.Linear(feature_dim, hidden_size)
        self.posenc = PositionalEncoding(hidden_size)
        self.shared_layer = AttnEncoderLayer(hidden_size, n_heads, 4 * hidden_size, dropout)
        self.shared_passes = shared_passes
        self.cls = nn.Parameter(torch.zeros(1, 1, hidden_size))
        nn.init.trunc_normal_(self.cls, std=0.02)

        # Horizon decoder (causal)
        assert decoder in ("gru",)
        self.decoder_type = decoder
        self.gru = nn.GRU(
            input_size=hidden_size, hidden_size=hidden_size, num_layers=1, batch_first=True
        )
        self.init_h = nn.Linear(hidden_size, hidden_size)

        # Per-horizon heads
        self.mu_head = MLP(hidden_size, head_hidden, 1, p=dropout)  # time-distributed
        self.zi_head = MLP(hidden_size, head_hidden, 1, p=dropout)
        self.nb_log_theta = nn.Parameter(torch.zeros(1))  # global θ shared across horizons

    def gates(self):
        s = F.softplus(self.g_unconstrained)
        return F.relu(s - 1e-4)

    def forward(self, x: torch.Tensor, H: int):
        """
        x: (B,S,F) -> returns dict with
          mu: (B,H), zi: (B,H), theta: (B,H), gates: (F,)
        """
        B, S, Fdim = x.shape
        g = self.gates()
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

        # Initial hidden from pooled
        h0 = torch.tanh(self.init_h(pooled)).unsqueeze(0)  # (1,B,d)

        seq, _ = self.gru(dec_in, h0)  # (B,H,d)

        mu_pre = self.mu_head(seq).squeeze(-1)  # (B,H)
        zi_pre = self.zi_head(seq).squeeze(-1)  # (B,H)

        mu = F.softplus(mu_pre)
        logit_pi = zi_pre
        theta = F.softplus(self.nb_log_theta).view(1, 1).expand(B, H)

        return {
            "mu": mu,  # (B,H)
            "zi": logit_pi,  # (B,H)
            "theta": theta,  # (B,H)
            "gates": g,
        }


# ----------------------- Losses & utilities -----------------------

_EPS = 1e-8


def expected_counts(mu, logit_pi):
    return (1.0 - torch.sigmoid(logit_pi)) * mu


def elastic_net_penalty(g: torch.Tensor, lam: float, alpha: float):
    if lam <= 0:
        return g.new_tensor(0.0)
    l1 = g.sum()
    l2 = (g * g).sum()
    return lam * (alpha * l1 + (1.0 - alpha) * l2)


def loss_nowcast_zinb_multi(
    out: Dict[str, torch.Tensor],
    Y: torch.Tensor,
    lambda_en: float,
    alpha_en: float,
    lambda_mse: float,
    wmse_alpha: float,
    w_h: torch.Tensor,
):
    """
    out: mu, zi, theta -> (B,H)
    Y: (B,H)
    w_h: (H,) normalized weights
    """
    mu = out["mu"]
    logit_pi = out["zi"]
    theta = out["theta"]
    y = Y

    y_e = y
    mu_e = mu
    th_e = theta
    zi_e = logit_pi
    # compute elementwise loss then mean over batch per horizon
    pi = torch.clamp(torch.sigmoid(zi_e), 1e-6, 1 - 1e-6)
    mu_c = (mu_e + _EPS).clamp_min(1e-6)
    th_c = (th_e + _EPS).clamp_min(1e-6)
    t1 = torch.lgamma(y_e + th_c) - torch.lgamma(th_c) - torch.lgamma(y_e + 1)
    t2 = th_c * (torch.log(th_c) - torch.log(th_c + mu_c))
    t3 = y_e * (torch.log(mu_c) - torch.log(th_c + mu_c))
    log_nb = t1 + t2 + t3
    is_zero = (y_e == 0).float()
    nb_zero_logp = th_c * torch.log(th_c / (th_c + mu_c))
    log_prob_zero = torch.log(pi + (1 - pi) * torch.exp(nb_zero_logp) + _EPS)
    log_prob_pos = torch.log1p(-pi) + log_nb
    elem_nll = -(is_zero * log_prob_zero + (1 - is_zero) * log_prob_pos)  # (B,H)
    ll_h = elem_nll.mean(dim=0)  # (H,)

    # WMSE per horizon
    expc = expected_counts(mu, logit_pi)  # (B,H)
    wpos = 1.0 + wmse_alpha * (y > 0).float()
    diff = torch.log1p(expc.clamp_min(0.0)) - torch.log1p(y.clamp_min(0.0))
    wmse_elem = wpos * diff.pow(2)  # (B,H)
    wmse_h = wmse_elem.mean(dim=0)  # (H,)

    Lh = ll_h + lambda_mse * wmse_h  # (H,)
    # weighted sum over horizons
    main = (w_h * Lh).sum()

    en = elastic_net_penalty(out["gates"], lambda_en, alpha_en)
    return main + en, ll_h.detach(), wmse_h.detach(), Lh.detach()


def compute_horizon_scales(y_multi_np: np.ndarray, train_anchors: List[int]) -> np.ndarray:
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
    H: int, gamma: float, s_h: Optional[np.ndarray], use_scale: bool, device: torch.device
) -> torch.Tensor:
    idx = np.arange(H)
    w = gamma**idx
    if use_scale and s_h is not None:
        w = w / (s_h**2 + 1e-8)
    w = w / (w.sum() if w.sum() > 0 else 1.0)
    return torch.tensor(w, dtype=torch.float32, device=device)


def fit_country(df, family, make_model, loss_fn, device, smoke=False):
    """Expand the training set by one 48-month window per update."""
    random.seed(1337)
    np.random.seed(1337)
    torch.manual_seed(1337)
    if device == "cuda":
        torch.cuda.manual_seed_all(1337)

    cols = features(df)
    if len(cols) != 120:
        raise ValueError(f"Expected 120 input features, found {len(cols)}")
    x = torch.tensor(df[cols].values, dtype=torch.float32)
    y_np = df[[f"cas{h}" for h in range(1, H + 1)]].values
    y = torch.tensor(y_np, dtype=torch.float32)
    anchors = list(range(47, len(df) - H))
    if smoke:
        anchors = anchors[-2:]
    scales = compute_horizon_scales(y_np, anchors)
    weights = make_horizon_weights(H, 0.94, scales, True, torch.device(device))

    def windows(t):
        return make_windows_nowcast_multi(x[: t + 1], y[: t + 1], seq_len=48)[:2]

    model = make_model(len(cols)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.01)
    if device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16

    @torch.no_grad()
    def evaluate_at(t):
        X, _ = windows(t)
        return model(X[-1:].to(device), H=H)

    def update(t):
        X, Y = windows(t)
        X, Y = X.to(device), Y.to(device)
        scaler = (
            torch.cuda.amp.GradScaler() if device == "cuda" and dtype == torch.float16 else None
        )
        for _ in range(1 if smoke else 30):
            for start in range(0, len(X), 64):
                xb, yb = X[start : start + 64], Y[start : start + 64]
                optimizer.zero_grad(set_to_none=True)
                context = (
                    torch.autocast(device_type="cuda", dtype=dtype)
                    if device == "cuda"
                    else contextlib.nullcontext()
                )
                with context:
                    output = model(xb, H=H)
                output = {k: v.float() for k, v in output.items()}
                loss = loss_fn(output, yb, 1e-3, 0.5, 1.0, 3.0, weights)[0]
                if not torch.isfinite(loss):
                    raise ArithmeticError(f"Nonfinite loss at anchor {t}")
                if scaler is None:
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
                else:
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    scaler.step(optimizer)
                    scaler.update()
        with torch.no_grad():
            model(X[-1:].contiguous(), H=H)

    # These forward calls preserve the dropout stream from the fitting protocol.
    # No training data are discarded. The final 60 windows are inspected once
    # before inclusion, then enter the same sequence of expanding updates.
    split = len(anchors) - 60 if len(anchors) > 65 else len(anchors)
    for t in anchors[:split]:
        update(t)
    for t in anchors[split:]:
        evaluate_at(t)
    for t in anchors[split:]:
        update(t)
    for t in anchors:
        evaluate_at(t)

    # Dropout stays active for the single, direct forecast at the origin.
    output = evaluate_at(len(df) - 1)
    mu, theta, zi = [output[k][0].cpu().numpy().astype(float) for k in ("mu", "theta", "zi")]
    weight = expit(-zi)
    if family == "poisson":
        q = poisson.ppf(LEVELS[None, :], mu[:, None])
    else:
        level = np.clip((LEVELS[None, :] - expit(zi)[:, None]) / weight[:, None], 0.0, 1.0 - 1e-14)
        q = np.maximum(nbinom.ppf(level, theta[:, None], (theta / (theta + mu))[:, None]), 0.0)
    return dict(q=q, mean=weight * mu, mu=mu, theta=theta, zi=zi)


def fit_all(args, family, make_model, loss_fn):
    torch.set_num_threads(1)
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable. Use --device cpu for a smoke test.")
    for df, path, meta in fit_units(args, family):
        fitted = fit_country(df, family, make_model, loss_fn, args.device, args.smoke)
        save_forecast(path, **meta, **fitted)
