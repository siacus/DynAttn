"""Stationary one-step baselines at the common 300 held-out origins."""

import argparse
from itertools import groupby, product
from pathlib import Path

import numpy as np
import torch

import laws
import study as s
from foundations import REVISIONS, evaluate, load_foundation, predict
from paired_data import FAMILIES, benchmark_case
from scoring import LEVELS, head_quantiles, score_quantiles

TARGETS = np.arange(1200, 1500)
BATCH = 16


def deepar_kl(out, truth, family, selection, observed):
    p = {k[7:]: v for k, v in out.items() if k.startswith("fitted_")}
    true_params = {k: v[selection] for k, v in truth.items()}
    out["kl"] = laws.logpdf(observed, true_params, family) - laws.logpdf(
        observed, p, "nb" if family in s.COUNTS else "gaussian"
    )
    if family == "gaussian":
        ratio = (true_params["sigma"] / p["sigma"]) ** 2
        out["kl_exact"] = 0.5 * (
            ratio - 1 - np.log(ratio) + ((p["mu"] - true_params["mu"]) / p["sigma"]) ** 2
        )


def export_foundation(model, name, y):
    patch_size = model.config.input_patch_length if name == "timesfm" else model.patch_size
    quantiles, medians = [], []
    for _, group in groupby(TARGETS, key=lambda t: (t + patch_size - 1) // patch_size):
        group = list(group)
        for start in range(0, len(group), BATCH):
            origins = group[start : start + BATCH]
            if name == "timesfm":
                outputs = model.predict_batch(
                    [y[:origin] for origin in origins],
                    horizon=1,
                    return_quantiles=True,
                    make_positive=False,
                )
                q = np.stack([np.asarray(value.quantiles).reshape(-1, 9)[0] for value in outputs])
                median = q[:, 4]
            else:
                contexts = np.full((len(origins), max(origins)), np.nan, dtype=np.float32)
                for row, origin in enumerate(origins):
                    contexts[row, -origin:] = y[:origin]
                outputs = model.forecast(contexts, prediction_length=1, clip_nonnegative=False)
                raw = outputs.quantiles.detach().cpu().numpy().reshape(len(origins), -1)
                q = np.stack([np.interp(LEVELS, outputs.quantile_levels, row) for row in raw])
                median = outputs.median.reshape(-1).detach().cpu().numpy()
                np.testing.assert_allclose(q[:, 4], median, rtol=5e-5, atol=5e-5)
            quantiles.append(q)
            medians.append(median)
    return np.concatenate(quantiles), np.concatenate(medians)


def run(name, model, family, replica, out, device):
    dest = out / "benchmark" / "conditional" / family / f"rep{replica:02d}" / name
    marker = dest / "DONE.json"
    if marker.is_file():
        return
    y, truth, _ = benchmark_case(family, replica)
    obs = y[TARGETS]
    if name in ("deepar", "tft"):
        from native import native_forecast

        values = native_forecast(dest, y, TARGETS, name, family, device)
        if name == "deepar":
            deepar_kl(values, truth, family, TARGETS, obs)
            params = {k[7:]: v for k, v in values.items() if k.startswith("fitted_")}
            values["q"] = head_quantiles(params, "nb" if family in s.COUNTS else "gaussian")
    elif name == "chronos3":
        q = predict(model, [y[:i].astype(np.float32) for i in TARGETS], 1, 128)
        _, mean, q = evaluate(model, q, obs[:, None])
        values = dict(mean=mean[:, 0], median=q[:, 0, 4], q=q[:, 0])
    else:
        q, median = export_foundation(model, name, y)
        values = dict(median=median, q=q)
    q = values["q"]
    values["crps"], crossing = score_quantiles(obs, q)
    values["mae"] = np.abs(values["median"] - obs)
    if "mean" in values:
        values["mse"] = (values["mean"] - obs) ** 2
    fields = ("mse", "mae", "crps", "kl", "kl_exact")
    summary = {k: float(values[k].mean()) for k in fields if k in values}
    s.npz(dest / "predictions.npz", t=TARGETS + 1, observed=obs, **values)
    s.write(
        marker,
        dict(
            model=name,
            family=family,
            replica=replica,
            device=device,
            crossings=int(crossing.sum()),
            origins=len(obs),
            **summary,
        ),
    )
    print(name, family, replica, summary, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=["deepar", "tft", *REVISIONS])
    parser.add_argument("--task", type=int, choices=range(40), default=0)
    parser.add_argument("--device", choices=("cuda", "cpu", "mps"))
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    args.output = args.output or Path("smoke" if args.smoke else "results")
    device = args.device or ("mps" if args.model == "chronos3" else "cuda")
    torch.set_num_threads(1)
    if device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    family, block = tuple(product(FAMILIES, range(5)))[args.task]
    model = load_foundation(args.model, device) if args.model in REVISIONS else None
    for replica in range(10 * block + 1, 10 * block + (2 if args.smoke else 11)):
        run(args.model, model, family, replica, args.output, device)


if __name__ == "__main__":
    main()
