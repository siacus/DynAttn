"""Fit DynAttn on the matched window study, ablation and state-dependent benchmark."""

import argparse
import json
import shutil
import sys
from itertools import product
from pathlib import Path

import numpy as np
import torch
from dynattn_head_options import DynAttnHead
from scipy.special import expit

import study
from paired_data import FAMILIES, benchmark_case, case
from scoring import head_quantiles, score_quantiles


def fit(y, family, start, cutoff, context, device, weight, correction, gated):
    suite = study
    train, test = np.arange(start, cutoff), np.arange(cutoff, len(y))
    history = np.lib.stride_tricks.sliding_window_view(y, context)[:-1]
    center, scale = float(y[:cutoff].mean()), max(float(y[:cutoff].std()), 1e-6)
    x = (history[train - context] - center) / scale
    past = [y[:i] for i in test]
    test_x = np.stack([(h[-context:] - h.mean()) / max(float(h.std()), 1e-6) for h in past])
    to_input = lambda z: torch.as_tensor(z, dtype=torch.float32, device=device)
    x, test_x = to_input(x[..., None]), to_input(test_x[..., None])
    ref, test_ref = (to_input(history[indices - context].mean(axis=1)) for indices in (train, test))
    fallback = device == "mps" and family in (*suite.COUNTS, "beta", "vg", "nig")
    nll_device = "cpu" if fallback else device
    dtype = torch.float64 if family in ("beta", "vg", "nig") else torch.float32
    target = torch.as_tensor(y[train, None], dtype=dtype, device=nll_device)
    suite.core.set_global_seed(study.SEED, device)
    native = suite.model(family, device)
    if not gated:
        unit = torch.ones_like(native.g_unconstrained)
        del native.g_unconstrained
        native.register_buffer("unit_gate", unit, persistent=False)
        native.gates = lambda: native.unit_gate
    model = DynAttnHead(native, family, mean_correction=correction)
    opt = torch.optim.AdamW(model.parameters(), lr=study.LR, weight_decay=0.01)
    for _ in range(study.EPOCHS):
        model.train()
        for xb, rb, yb in zip(
            x.split(study.BATCH), ref.split(study.BATCH), target.split(study.BATCH), strict=True
        ):
            parameters, gates = model(xb, H=1, reference_mean=rb)
            parameters = {
                key: value.to(device=nll_device, dtype=dtype) for key, value in parameters.items()
            }
            nll = -suite.log_prob(yb, parameters, family).mean()
            mse = (suite.mean(parameters, family) - yb).square().mean()
            penalty = suite.core.elastic_net_penalty(
                gates.to(nll_device), 0.001 if gated else 0.0, 0.5
            )
            loss = nll + weight * mse + penalty
            if not torch.isfinite(loss):
                raise ArithmeticError(f"Nonfinite loss for {family}, {context=}, {cutoff=}")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
    model.eval()
    with torch.inference_mode():
        parts = [
            model(xb, H=1, reference_mean=rb)[0]
            for xb, rb in zip(test_x.split(study.BATCH), test_ref.split(study.BATCH), strict=True)
        ]
        parameters = {
            k: torch.cat([p[k] for p in parts]).ravel().cpu().numpy().astype(float)
            for k in parts[0]
        }
    if family == "zinb":
        parameters["pi"] = expit(parameters.pop("zi"))
    return test, parameters


def run_fit(
    args, mode, family, rep, arm, start, cutoff, context, weight, correction, gated, source
):
    folder = args.output / args.experiment / mode / family / f"rep{rep:02d}" / arm
    dest = folder / f"context{context}" if args.experiment == "grid" else folder
    dest.mkdir(parents=True, exist_ok=True)
    y, truth, digest = source
    identity = dict(
        data_sha256=digest,
        runner_sha256=study.sha(__file__),
        head_sha256=study.sha(Path(sys.modules["dynattn_head_options"].__file__)),
        training=[start + 1, cutoff],
        context=context,
        weight=weight,
        mean_correction=correction,
        local_parameters=True,
        gated=gated,
        device=args.device,
    )
    marker = dest / "DONE.json"
    if marker.exists():
        if json.loads(marker.read_text())["identity"] != identity:
            raise ValueError(f"Changed settings in {dest}")
        return

    if shutil.disk_usage(dest).free < 0.5 * 2**30:
        raise OSError("Less than 0.5 GiB free on the result filesystem")
    t, params = fit(y, family, start, cutoff, context, args.device, weight, correction, gated)
    values = study.scores(y, t, params, truth, family)
    first = cutoff + 1 if args.experiment == "benchmark" else study.COMMON_FIRST
    keep = values["t"] >= first
    if args.experiment == "grid":
        mask = np.ones(len(t), dtype=bool)
    else:
        mask = keep
    values = {key: value[mask] for key, value in values.items()}
    keep = values["t"] >= first
    if args.experiment != "ablation":
        params = {k[7:]: v for k, v in values.items() if k.startswith("fitted_")}
        deciles = head_quantiles(params, family, seed=9123 + rep)
        crps, _ = score_quantiles(values["observed"], deciles)
        values["crps"] = crps
        if args.experiment == "benchmark":
            values["mae"] = np.abs(deciles[:, 4] - values["observed"])
            values["median"] = deciles[:, 4]
    fields = ("mse", "mae", "mean_mse", "kl", "kl_exact", "crps")
    scores = {k: float(values[k][keep].mean()) for k in fields if k in values}
    study.npz(dest / "predictions.npz", **values)
    study.write(
        marker,
        dict(
            identity=identity,
            design=mode,
            family=family,
            replica=rep,
            arm=arm,
            windows=cutoff - start,
            context=context,
            origins=int(keep.sum()),
            **scores,
        ),
    )
    print(f"{args.experiment} {mode} {family} {rep:02d} {arm} MSE={scores['mse']:.5g}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", choices=("grid", "ablation", "benchmark"))
    parser.add_argument("--task", type=int, default=0)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--device", choices=("cuda", "mps", "cpu"), default="cuda")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    args.output = args.output or Path("smoke" if args.smoke else "results")
    torch.set_num_threads(1)
    if args.device == "cuda":
        assert torch.cuda.is_available()
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    if args.device == "mps":
        assert torch.backends.mps.is_available()
    families = FAMILIES
    if not 0 <= args.task < (40 if args.experiment == "benchmark" else 16):
        parser.error("Choose --task 0-39 for benchmark or 0-15 for grid and ablation")
    if args.experiment == "benchmark":
        family, block = tuple(product(families, range(5)))[args.task]
        reps = range(10 * block + 1, 10 * block + 11)
        for rep in reps[:1] if args.smoke else reps:
            run_fit(
                args,
                "conditional",
                family,
                rep,
                "current",
                100,
                1200,
                50,
                10,
                True,
                True,
                benchmark_case(family, rep),
            )
        return
    if args.experiment == "grid":
        mode, family = tuple(product(("iid", "conditional"), families))[args.task]
        context = 50
        counts = (32, 64, 128, 256)
        arms = [(f"K{k}", k, 1, True, True) for k in (counts[:1] if args.smoke else counts)]
    else:
        mode, family = tuple(product(("iid", "conditional"), families))[args.task]
        context = 50
        arms = [
            (name, 256, coefficient, correction, gated)
            for name, coefficient, correction, gated in (
                ("lambda0", 0, True, True),
                ("lambda1", 1, True, True),
                ("lambda10", 10, True, True),
                ("ungated0", 0, True, False),
                ("no_mean", 10, False, True),
            )
        ]
    for rep in (1,) if args.smoke else range(1, 11):
        source = case(mode, family, rep)
        for arm, windows, weight, correction, gated in arms:
            run_fit(
                args,
                mode,
                family,
                rep,
                arm,
                250,
                250 + windows,
                context,
                weight,
                correction,
                gated,
                source,
            )


if __name__ == "__main__":
    main()
