"""DynAttn Promotions experiment with fixed or estimated period and mean correction."""

import argparse
import json
import math
from itertools import product
from pathlib import Path

import DynAttn as core
import numpy as np
import torch
from dynattn_head_options import HeadOptions
from scipy.signal import periodogram

import distributions as law
from medians import conditional_median
from model import Model
from promotion_data import SEEDS, data, disk_gate
from promotion_data import inputs as make_inputs
from scoring import LEVELS, draws, head_quantiles, score_quantiles
from study import checkpoint as save_checkpoint
from study import npz as save_np
from study import sha, write

FAMILIES = ("gaussian", "student", "vg", "nig")
PROMOTIONS_ARMS = {
    "seasonal_learned_mean": ("learned", True),
    "seasonal_fixed_mean": ("fixed", True),
}
PROMOTIONS_LAGS = np.arange(-10, 0)


class PromotionsHead(HeadOptions):
    def __init__(self, native, family, center, scale, season, mean, period, initial):
        super().__init__(
            native,
            family,
            mean_correction=mean,
            seasonal_embedding=season is not None,
            seasonal_period=period if season == "fixed" else None,
            initial_seasonal_period=initial if season == "learned" else None,
        )
        self.center, self.scale = center, scale

    def forward(self, x, origins):
        reference = (
            x[..., 0].mean(dim=1) * self.scale + self.center if self.mean_correction else None
        )
        lags = torch.as_tensor(PROMOTIONS_LAGS, device=x.device)
        return super().forward(x, H=1, reference_mean=reference, time_index=origins[:, None] + lags)


def initial_period(train):
    freq, power = periodogram(train, window="hann", nfft=16 * len(train))
    allowed = (freq > 1 / 512) & (freq < 1 / 2)
    return float(1 / freq[allowed][np.argmax(power[allowed])])


def promotions_rollout(model, family, train, calendar, covariates, size, device, count=0):
    origin = len(train)
    history = np.repeat(train[None, -10:], count or 1, axis=0)
    paths = np.empty((size, len(history)))
    rng = np.random.default_rng(9123)
    model.eval()
    with torch.inference_mode():
        for lead in range(size):
            i = origin + lead
            x = ((history - model.center) / model.scale)[..., None]
            if covariates:
                known = np.broadcast_to(calendar[i - 9 : i + 1], history.shape)
                x = np.concatenate((x, known[..., None]), axis=-1)
            batch = torch.as_tensor(x, dtype=torch.float32, device=device)
            times = torch.full((len(batch),), i, device=device)
            parameters, _ = model(batch, times)
            p = {k: v.cpu().numpy().reshape(-1).astype(float) for k, v in parameters.items()}
            if count:
                values = draws(p, family, rng, size=count)
            else:
                values = np.asarray(
                    [conditional_median({k: float(v[0]) for k, v in p.items()}, family)[0]]
                )
            if not np.isfinite(values).all():
                raise ArithmeticError(f"{family} generated nonfinite values at lead {lead + 1}")
            paths[lead] = values
            history = np.column_stack((history[:, 1:], values))
    return np.quantile(paths, LEVELS, axis=1).T if count else paths[:, 0]


def promotions_fit(args, y, calendar, seed, family, cov, arm, folder):
    start, size, epochs, count = (160, 8, 1, 32) if args.smoke else (2048, 512, 10, 1000)
    train = y[:start]
    center, scale = float(train.mean()), float(train.std())
    indices = np.arange(10, start)
    test = np.arange(start, start + size)
    season, mean = PROMOTIONS_ARMS[arm]
    initial = initial_period(train) if season == "learned" else None
    config = dict(
        family=family,
        covariates=cov,
        fit_seed=seed,
        arm=arm,
        train=start,
        test=size,
        context=10,
        windows=len(indices),
        epochs=epochs,
        batch=64,
        lr=1e-4,
        weight_decay=0.01,
        lambda_mse=10,
        lambda_gate=0.001,
        prediction="conditional median",
        crps_paths=count,
        crps_seed=9123,
        known_period=args.known_period if season == "fixed" else None,
        initial_period=initial,
        data_sha256=sha(Path(__file__).with_name("promotion_data.py")),
        device=args.device,
    )
    folder.mkdir(parents=True, exist_ok=True)
    config_path = folder / "protocol.json"
    if config_path.exists() and json.loads(config_path.read_text()) != config:
        raise ValueError(f"Run settings changed for {folder}")
    write(config_path, config)
    if (folder / "DONE.json").exists():
        return
    device = args.device
    if device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    core.set_global_seed(seed, device)
    native = Model(family, "recursive", n_features=2 if cov else 1).to(device)
    model = PromotionsHead(native, family, center, scale, season, mean, args.known_period, initial)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0.01)

    def inputs(origins):
        features = make_inputs(y, calendar, origins, center, scale)
        return torch.as_tensor(
            features if cov else features[:, :, :1], dtype=torch.float32, device=device
        )

    x, test_x = inputs(indices), inputs(test)
    target = torch.as_tensor(y[indices, None], dtype=torch.float32, device=device)
    times, test_times = (torch.as_tensor(i, device=device) for i in (indices, test))
    checkpoint = folder / "fit.pt"
    epoch0 = 0
    if checkpoint.exists():
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        epoch0 = state["epoch"]
        torch.set_rng_state(state["rng"])
        if device == "cuda":
            torch.cuda.set_rng_state(state["cuda_rng"])
        del state
    for epoch in range(epoch0, epochs):
        model.train()
        for xb, tb, z in zip(x.split(64), times.split(64), target.split(64), strict=True):
            disk_gate(folder)
            p, gates = model(xb, tb)
            loss = (
                -law.log_prob(z, p, family).mean()
                + 10 * (law.mean(p, family) - z).square().mean()
                + core.elastic_net_penalty(gates, 0.001, 0.5)
            )
            if not torch.isfinite(loss):
                raise ArithmeticError(f"Nonfinite loss in {folder}")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
        save_checkpoint(
            checkpoint,
            dict(
                model=model.state_dict(),
                optimizer=opt.state_dict(),
                epoch=epoch + 1,
                rng=torch.get_rng_state(),
                cuda_rng=torch.cuda.get_rng_state() if device == "cuda" else None,
            ),
        )
        print(f"{seed} {family} calendar={cov} {arm} epoch {epoch + 1}/{epochs}", flush=True)

    model.eval()
    with torch.inference_mode():
        parts = [
            model(xb, tb)[0] for xb, tb in zip(test_x.split(64), test_times.split(64), strict=True)
        ]
        params = {
            k: torch.cat([part[k] for part in parts]).cpu().numpy().reshape(-1) for k in parts[0]
        }
    h1 = np.asarray(
        [
            conditional_median({k: float(v[j]) for k, v in params.items()}, family)[0]
            for j in range(size)
        ]
    )
    h1_quantiles = head_quantiles(params, family)
    fixed_quantiles = promotions_rollout(model, family, train, calendar, cov, size, device, count)
    fixed = promotions_rollout(model.cpu(), family, train, calendar, cov, size, "cpu")
    save_np(
        folder / "predictions.npz",
        h1=h1,
        fixed=fixed,
        h1_quantiles=h1_quantiles,
        fixed_quantiles=fixed_quantiles,
        **{f"h1_{k}": v for k, v in params.items()},
    )
    period = float(model.seasonal.period().detach()) if model.seasonal is not None else None
    actual = y[test]
    scores = []
    for protocol, point, quantiles in (
        ("rolling_H1", h1, h1_quantiles),
        ("fixed_H512", fixed, fixed_quantiles),
    ):
        crps, _ = score_quantiles(actual, quantiles)
        scores.append(
            dict(
                family=family,
                covariates=cov,
                fit_seed=seed,
                arm=arm,
                period=period,
                protocol=protocol,
                MSE=float(np.mean((point - actual) ** 2)),
                MAE=float(np.mean(np.abs(point - actual))),
                CRPS=float(crps.mean()),
            )
        )
    write(folder / "DONE.json", scores)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda", choices=("cpu", "cuda"))
    parser.add_argument("--task", type=int, choices=range(80), default=0)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    args.known_period = 40 * math.pi
    torch.set_num_threads(1)
    y, calendar = data()
    seed, family, cov = tuple(product(SEEDS, FAMILIES, (False, True)))[args.task]
    root = args.output or Path("smoke" if args.smoke else "results")
    dest = root / "promotions" / f"seed{seed}" / f"{family}_cov{int(cov)}"
    for arm in PROMOTIONS_ARMS:
        promotions_fit(args, y, calendar, seed, family, cov, arm, dest / arm)


if __name__ == "__main__":
    main()
