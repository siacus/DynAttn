"""Native PyTorch Forecasting fits using the common Promotions series."""

import copy
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from pytorch_forecasting import DeepAR, TemporalFusionTransformer, TimeSeriesDataSet
from pytorch_forecasting.data import TorchNormalizer
from pytorch_forecasting.metrics import NormalDistributionLoss, QuantileLoss
from scipy.stats import nbinom

from promotion_data import data, disk_gate
from scoring import LEVELS
from study import npz as save_np
from study import write


def frame(y, promo, start=0):
    return pd.DataFrame(
        dict(
            time_idx=np.arange(start, start + len(y)),
            series="series",
            target=np.asarray(y, dtype=np.float32),
            promotion=np.asarray(promo, dtype=np.float32),
        )
    )


def build(train, promo, model_name, cov, context, horizon):
    ds = TimeSeriesDataSet(
        frame(train, promo[: len(train)]),
        time_idx="time_idx",
        target="target",
        group_ids=["series"],
        min_encoder_length=context,
        max_encoder_length=context,
        min_prediction_length=horizon,
        max_prediction_length=horizon,
        time_varying_unknown_reals=["target"],
        time_varying_known_reals=["promotion"] if cov else [],
        add_relative_time_idx=model_name == "tft",
        target_normalizer=TorchNormalizer(method="standard"),
        randomize_length=False,
    )
    assert len(ds) == len(train) - context - horizon + 1
    if model_name == "deepar":
        model = DeepAR.from_dataset(
            ds,
            hidden_size=10,
            rnn_layers=2,
            dropout=0.1,
            loss=NormalDistributionLoss(),
            learning_rate=0.001,
        )
    else:
        model = TemporalFusionTransformer.from_dataset(
            ds,
            hidden_size=16,
            hidden_continuous_size=8,
            attention_head_size=4,
            lstm_layers=1,
            dropout=0.1,
            output_size=9,
            loss=QuantileLoss(quantiles=LEVELS.tolist()),
            learning_rate=0.001,
        )
        assert "target" not in model.decoder_variables
        assert ("promotion" in model.decoder_variables) == cov
    return ds, model.to("cpu")


def batch(ds, history, promo, context, horizon):
    n = len(history)
    assert len(promo) >= n + horizon
    f = frame(
        np.r_[history[-context:], np.zeros(horizon)], promo[n - context : n + horizon], n - context
    )
    pred = TimeSeriesDataSet.from_dataset(
        ds,
        f,
        predict=True,
        stop_randomization=True,
        min_prediction_length=horizon,
        max_prediction_length=horizon,
    )
    return next(iter(pred.to_dataloader(train=False, batch_size=1, num_workers=0)))[0]


def save_fit(path, model, optimizer, epoch, device):
    tmp = path.with_suffix(".tmp")
    torch.save(
        dict(
            model=model.state_dict(),
            optimizer=optimizer.state_dict(),
            epoch=epoch,
            rng=torch.get_rng_state(),
            mps_rng=torch.mps.get_rng_state() if device == "mps" else None,
        ),
        tmp,
    )
    tmp.replace(path)


def head_quantiles(model, prediction, discrete):
    p = prediction.detach().cpu()
    if discrete:
        dist = model.loss.map_x_to_distribution(p)
        r = dist.total_count.numpy().reshape(-1)[0]
        # scipy counts failures; torch's probs parametrizes the counted outcome.
        success = 1.0 - dist.probs.numpy().reshape(-1)[0]
        q = nbinom.ppf(LEVELS, r, success)
        mean = float(dist.mean.reshape(-1)[0])
    else:
        dist = model.loss.map_x_to_distribution(p)
        q = dist.icdf(torch.tensor(LEVELS, dtype=p.dtype)[:, None, None]).numpy().reshape(9)
        mean = float(q[4])
    assert np.isfinite(q).all() and np.isfinite(mean)
    return q, mean


def native(dest, model_name, cov, horizon, fit_seed, smoke=False):
    y, promo = data()
    start, context, epochs, paths = (160, 10, 1, 16) if smoke else (2048, 100, 10, 1000)
    actual = y[start : start + (8 if smoke else 512)]
    train = y[:start]
    train_h = 1 if model_name == "deepar" else (len(actual) if horizon > 1 else 1)
    cfg = dict(
        model=model_name,
        covariates=cov,
        device="cpu",
        train=start,
        test=len(actual),
        context=context,
        epochs=epochs,
        batch_size=64,
        fit_seed=fit_seed,
        prediction_seed=9123,
        paths=paths,
        training_horizon=train_h,
        optimizer="Adam",
        lr=0.001,
        likelihood="native Gaussian" if model_name == "deepar" else "native QuantileLoss",
        source_sha256=hashlib.sha256(y.tobytes()).hexdigest(),
        runner_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        helper_sha256=hashlib.sha256(
            Path(__file__).with_name("promotion_data.py").read_bytes()
        ).hexdigest(),
        smoke=smoke,
    )
    if (dest / "protocol.json").exists():
        assert json.loads((dest / "protocol.json").read_text()) == cfg
    else:
        write(dest / "protocol.json", cfg)
    if (dest / "DONE.json").exists():
        return
    torch.manual_seed(fit_seed)
    np.random.seed(fit_seed)
    ds, model = build(train, promo, model_name, cov, context, train_h)
    opt = torch.optim.Adam(model.parameters(), lr=0.001)
    cp = dest / "fit.pt"
    epoch0 = 0
    if cp.exists():
        state = torch.load(cp, map_location="cpu", weights_only=True)
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        torch.set_rng_state(state["rng"])
        epoch0 = state["epoch"]
        del state
    for epoch in range(epoch0, epochs):
        model.train()
        losses = []
        for xb, yb in ds.to_dataloader(train=False, batch_size=64, num_workers=0, shuffle=False):
            disk_gate(dest)
            loss = model.loss(model(xb)["prediction"], yb)
            assert torch.isfinite(loss)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            losses.append(float(loss.detach()))
        save_fit(cp, model, opt, epoch + 1, "cpu")
        write(
            dest / "status.json",
            dict(phase="fit", epoch=epoch + 1, epochs=epochs, loss=float(np.mean(losses))),
        )
        print(dest.name, "epoch", epoch + 1, flush=True)
    model.eval()
    with torch.inference_mode():
        check_h = 3 if model_name == "deepar" else train_h
        xb = batch(ds, train, promo, context, check_h)
        changed = copy.deepcopy(xb)
        changed["decoder_target"].fill_(9999)
        changed["decoder_cont"][:, :, model.hparams.x_reals.index("target")].fill_(9999)
        kwargs = {"n_samples": 4} if model_name == "deepar" else {}
        torch.manual_seed(7123)
        expected = model(xb, **kwargs)["prediction"]
        torch.manual_seed(7123)
        torch.testing.assert_close(expected, model(changed, **kwargs)["prediction"], rtol=0, atol=0)
        write(
            dest / "leakage_check.json",
            dict(
                future_target_perturbation_invariant=True,
                forecast_inputs="past Y and known promotion only; future Y placeholders",
                horizon_checked=check_h,
            ),
        )
        arrays = {}
        if model_name == "deepar" or train_h == 1:
            partial = dest / "h1_partial.npz"
            qs = []
            if partial.exists():
                with np.load(partial) as f:
                    qs = list(f["quantiles"])
            for j in range(len(qs), len(actual)):
                disk_gate(dest)
                p = model(batch(ds, y[: start + j], promo, context, 1))["prediction"]
                q = (
                    head_quantiles(model, p, False)[0]
                    if model_name == "deepar"
                    else p.numpy()[0, 0]
                )
                qs.append(q)
                if (j + 1) % 32 == 0 or j + 1 == len(actual):
                    save_np(partial, quantiles=np.asarray(qs))
                    write(
                        dest / "status.json",
                        dict(phase="rolling_H1", targets=j + 1, total=len(actual)),
                    )
            arrays["h1_quantiles"] = np.asarray(qs)
        if model_name == "deepar" or train_h > 1:
            disk_gate(dest)
            xb = batch(ds, train, promo, context, len(actual))
            if model_name == "deepar":
                torch.manual_seed(9123)
                draws = model(xb, n_samples=paths)["prediction"].numpy()[0]
                assert draws.shape == (len(actual), paths)
                arrays["fixed_quantiles"] = np.quantile(draws, LEVELS, axis=1).T
                arrays["fixed_mean"] = draws.mean(axis=1)
            else:
                arrays["fixed_quantiles"] = model(xb)["prediction"].numpy()[0]
        assert all(np.isfinite(v).all() for v in arrays.values())
        save_np(dest / "predictions.npz", **arrays)
    write(dest / "DONE.json", dict(complete=True))
    write(dest / "status.json", dict(phase="complete"))
