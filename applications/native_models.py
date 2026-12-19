"""Native TFT and DeepAR for COVID-19, and frozen DeepAR for USbirths."""

import copy
from pathlib import Path
import random
import time
import numpy as np
import pandas as pd
import torch
from pytorch_forecasting import TimeSeriesDataSet, TemporalFusionTransformer, DeepAR
from pytorch_forecasting.data import TorchNormalizer
from pytorch_forecasting.metrics import QuantileLoss, NegativeBinomialDistributionLoss
from counts import checkpoint, rng_state, restore_rng, write_json

Q = np.arange(1, 10) / 10


def move(x, device):
    if torch.is_tensor(x):
        return x.to(device)
    if isinstance(x, dict):
        return {k: move(v, device) for k, v in x.items()}
    if isinstance(x, (tuple, list)):
        return type(x)(move(v, device) for v in x)
    return x


def seed(value, device):
    random.seed(value)
    np.random.seed(value)
    torch.manual_seed(value)
    if device == "cuda":
        torch.cuda.manual_seed_all(value)


def build(y, name, H, device, context=None):
    n = len(y)
    full = context is None
    enc = n if full else context
    fitH = H if name == "tft" else 1
    frame = pd.DataFrame(
        dict(
            time_idx=np.arange(n),
            series="target",
            target=np.asarray(y, dtype=np.float32),
        )
    )
    ds = TimeSeriesDataSet(
        frame,
        time_idx="time_idx",
        target="target",
        group_ids=["series"],
        min_encoder_length=1 if full else enc,
        max_encoder_length=enc,
        min_prediction_length=fitH,
        max_prediction_length=fitH,
        time_varying_unknown_reals=["target"],
        add_relative_time_idx=name == "tft",
        target_normalizer=TorchNormalizer(
            method="standard", center=not (name == "deepar")
        ),
        randomize_length=False,
    )
    if full:
        ds = ds.filter(lambda ix: ix.time_idx_first == 0)
        order = np.argsort(ds.decoded_index.time_idx_first_prediction.to_numpy())
        ds.index = ds.index.iloc[order].reset_index(drop=True)
        ix = ds.decoded_index
        assert (ix.time_idx_first == 0).all()
        assert ix.time_idx_first_prediction.tolist() == list(range(1, n - fitH + 1))
        assert (ix.time_idx_last < n).all()
    if name == "tft":
        model = TemporalFusionTransformer.from_dataset(
            ds,
            hidden_size=16,
            hidden_continuous_size=8,
            attention_head_size=4,
            lstm_layers=1,
            dropout=0.1,
            output_size=9,
            loss=QuantileLoss(quantiles=Q.tolist()),
            learning_rate=0.001,
            log_interval=-1,
        )
        assert set(model.decoder_variables) == {"relative_time_idx"}
    else:
        model = DeepAR.from_dataset(
            ds,
            hidden_size=10,
            rnn_layers=2,
            dropout=0.1,
            loss=NegativeBinomialDistributionLoss(),
            learning_rate=0.001,
        )
    return ds, model.to(device)


def fit(y, name, H, device, dest, epochs=10, batch_size=64, smoke=False, context=None):
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    seed(123, device)
    ds, model = build(y, name, H, device, context)
    opt = torch.optim.Adam(model.parameters(), lr=0.001)
    cp = dest / "fit.pt"
    start = 0
    if cp.exists():
        saved = torch.load(cp, map_location="cpu", weights_only=False)
        model.load_state_dict(saved["model"])
        opt.load_state_dict(saved["optimizer"])
        start = saved["epoch"]
        restore_rng(saved["rng"], device)
    total = 1 if smoke else epochs
    began = time.monotonic()
    for epoch in range(start, total):
        model.train()
        losses = []
        for xb, yb in ds.to_dataloader(
            train=False, batch_size=batch_size, num_workers=0, shuffle=False
        ):
            xb, yb = move(xb, device), move(yb, device)
            pred = model(xb)["prediction"]
            loss = model.loss(pred, yb)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Nonfinite native {name} loss")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 1.0, error_if_nonfinite=True
            )
            opt.step()
            losses.append(float(loss.detach().cpu()))
            if smoke:
                break
        checkpoint(
            cp,
            dict(
                model=model.state_dict(),
                optimizer=opt.state_dict(),
                epoch=epoch + 1,
                rng=rng_state(device),
            ),
        )
        write_json(
            dest / "status.json",
            dict(
                phase="training",
                epoch=epoch + 1,
                epochs=total,
                loss=float(np.mean(losses)),
                seconds=time.monotonic() - began,
            ),
        )
    model.eval()
    model.requires_grad_(False)
    write_json(
        dest / "training_design.json",
        dict(
            training_rows=len(y),
            training_examples=len(ds),
            context="full observed prefix" if context is None else context,
            encoder_starts=sorted(map(int, ds.decoded_index.time_idx_first.unique())),
            epochs=total,
            batch_size=batch_size,
            likelihood=type(model.loss).__name__,
            parameters=sum(p.numel() for p in model.parameters()),
        ),
    )
    return ds, model


def batch(ds, history, H, device, context=None):
    n = len(history)
    enc = n if context is None else min(context, n)
    frame = pd.DataFrame(
        dict(
            time_idx=np.arange(n - enc, n + H),
            series="target",
            target=np.r_[
                np.asarray(history[-enc:], dtype=np.float32),
                np.zeros(H, dtype=np.float32),
            ],
        )
    )
    pred = TimeSeriesDataSet.from_dataset(
        ds,
        frame,
        predict=True,
        stop_randomization=True,
        min_encoder_length=enc,
        max_encoder_length=enc,
        min_prediction_length=H,
        max_prediction_length=H,
    )
    xb, _ = next(iter(pred.to_dataloader(train=False, batch_size=1, num_workers=0)))
    assert int(xb["encoder_lengths"][0]) == enc
    return move(xb, device)


def predict(
    ds,
    model,
    history,
    H,
    device,
    name,
    paths=1000,
    prediction_seed=9123,
    context=None,
    check=False,
):
    xb = batch(ds, history, H, device, context)
    model.eval()
    with torch.inference_mode():
        seed(prediction_seed, device)
        pred = (
            model(xb, n_samples=paths)["prediction"]
            if name == "deepar"
            else model(xb)["prediction"]
        )
        if check:
            changed = copy.deepcopy(xb)
            changed["decoder_target"].fill_(99999.0)
            changed["decoder_cont"][:, :, model.hparams.x_reals.index("target")].fill_(
                99999.0
            )
            seed(prediction_seed, device)
            other = (
                model(changed, n_samples=paths)["prediction"]
                if name == "deepar"
                else model(changed)["prediction"]
            )
            torch.testing.assert_close(pred, other, rtol=0, atol=0)
    values = pred.detach().cpu().numpy()[0]
    assert np.isfinite(values).all()
    q = np.quantile(values, Q, axis=1).T if name == "deepar" else values
    assert q.shape == (H, 9)
    return q, values if name == "deepar" else None
