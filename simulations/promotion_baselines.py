"""Promotions baselines with and without a known calendar."""

import argparse
from itertools import product
from pathlib import Path

import numpy as np
import torch

from foundations import REVISIONS, evaluate, load_foundation, predict
from promotion_data import SEEDS, data
from scoring import LEVELS
from study import npz


def forecast(name, model, y, calendar, cov, horizon):
    origins = range(2048, 2560) if horizon == 1 else [2048]
    if name == "chronos3":
        inputs = []
        for t in origins:
            history = y[:t].astype(np.float32)
            if cov:
                history = {
                    "target": history,
                    "past_covariates": {"promotion": calendar[:t].astype(np.float32)},
                    "future_covariates": {
                        "promotion": calendar[t : t + horizon].astype(np.float32)
                    },
                }
            inputs.append(history)
        q = predict(model, inputs, horizon, 32)
        _, _, deciles = evaluate(model, q, y[2048:].reshape(-1, horizon))
        return deciles.reshape(-1, 9)
    rows = []
    with torch.inference_mode():
        for n in origins:
            ctx = y[:n].astype(np.float32)
            known = calendar[: n + horizon].astype(np.float32)[None, :]
            if name == "timesfm":
                result = list(
                    model.predict_batch(
                        [ctx],
                        horizon=horizon,
                        past_future_covariates=[known] if cov else None,
                        return_quantiles=True,
                        make_positive=False,
                    )
                )[0]
                qs = np.asarray(result.quantiles).reshape(horizon, 9)
            else:
                result = model.forecast(
                    ctx[None, None, :],
                    prediction_length=horizon,
                    known_covariates=known[None] if cov else None,
                    clip_nonnegative=False,
                )
                qs = np.asarray(
                    [
                        np.interp(LEVELS, result.quantile_levels, v)
                        for v in result.quantiles.cpu().numpy().reshape(horizon, -1)
                    ]
                )
            assert np.isfinite(qs).all()
            rows.append(qs)
    return np.concatenate(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=["deepar", "tft", *REVISIONS])
    parser.add_argument("--task", type=int, default=0)
    parser.add_argument("--chronos-device", default="mps", choices=("cpu", "mps", "cuda"))
    parser.add_argument("--smoke", action="store_true", help="Short native-model test")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    root = args.output or Path("smoke" if args.smoke else "results")
    name = args.model
    if name in ("deepar", "tft"):
        from promotion_native import native

        if not 0 <= args.task < 20:
            parser.error("Choose --task 0-19 for the fitted models")
        seed, cov = tuple(product(SEEDS, (False, True)))[args.task]
        for horizon in [512] if name == "deepar" else [1, 512]:
            dest = root / "promotions" / f"seed{seed}" / f"{name}_cov{int(cov)}" / f"H{horizon}"
            dest.mkdir(exist_ok=True, parents=True)
            native(dest, name, cov, horizon, seed, args.smoke)
    else:
        if args.task or args.smoke:
            parser.error("Pretrained models run once for both calendar settings")
        y, calendar = data()
        for horizon in (1, 512):
            device = args.chronos_device if name == "chronos3" else "cpu"
            if horizon == 1 or name == "timestral":
                model = load_foundation(
                    name, device, batch=1, max_context=2560 if horizon == 1 else 2048
                )
            for cov in (False, True):
                path = (
                    root
                    / "promotions"
                    / "pretrained"
                    / f"{name}_cov{int(cov)}"
                    / f"H{horizon}"
                    / "predictions.npz"
                )
                if not path.exists():
                    q = forecast(name, model, y, calendar, cov, horizon)
                    npz(path, **{("h1_quantiles" if horizon == 1 else "fixed_quantiles"): q})
                    print(path, flush=True)


if __name__ == "__main__":
    main()
