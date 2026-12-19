"""Native PyTorch Forecasting models; training-only normalization and inputs."""

import numpy as np
import pandas as pd
import torch
from pytorch_forecasting import DeepAR, TemporalFusionTransformer, TimeSeriesDataSet
from pytorch_forecasting.data import TorchNormalizer
from pytorch_forecasting.metrics import (
    NegativeBinomialDistributionLoss,
    NormalDistributionLoss,
    QuantileLoss,
)
from scipy import stats

import study as s

LEVELS = np.arange(1, 10) / 10


def build(train, name, family, H, device):
    discrete = family in s.COUNTS and name == "deepar"
    frame = pd.DataFrame(
        dict(time_idx=np.arange(len(train)), series="series", target=train.astype(np.float32))
    )
    ds = TimeSeriesDataSet(
        frame,
        time_idx="time_idx",
        target="target",
        group_ids=["series"],
        min_encoder_length=100,
        max_encoder_length=100,
        min_prediction_length=H,
        max_prediction_length=H,
        time_varying_unknown_reals=["target"],
        add_relative_time_idx=name == "tft",
        target_normalizer=TorchNormalizer(method="standard", center=not discrete),
        randomize_length=False,
    )
    assert len(ds) == len(train) - 100 - H + 1
    if name == "deepar":
        m = DeepAR.from_dataset(
            ds,
            hidden_size=10,
            rnn_layers=2,
            dropout=0.1,
            loss=NegativeBinomialDistributionLoss() if discrete else NormalDistributionLoss(),
            learning_rate=0.001,
        )
    else:
        m = TemporalFusionTransformer.from_dataset(
            ds,
            hidden_size=16,
            hidden_continuous_size=8,
            attention_head_size=4,
            lstm_layers=1,
            dropout=0.1,
            output_size=9,
            loss=QuantileLoss(quantiles=LEVELS.tolist()),
            learning_rate=0.001,
            log_interval=-1,
        )
        assert set(m.decoder_variables) == {"relative_time_idx"}
    return ds, m.to(device)


def tree(v, device):
    if torch.is_tensor(v):
        return v.to(device)
    if isinstance(v, dict):
        return {k: tree(x, device) for k, x in v.items()}
    if isinstance(v, (tuple, list)):
        return type(v)(tree(x, device) for x in v)
    return v


def fit(dest, train, name, family, H, device="cpu", epochs=10):
    dest.mkdir(parents=True, exist_ok=True)
    s.core.set_global_seed(123, device)
    ds, m = build(train, name, family, H, device)
    opt = torch.optim.Adam(m.parameters(), lr=0.001)
    cp = dest / "fit.pt"
    start = 0
    if cp.exists():
        state = torch.load(cp, map_location=device, weights_only=True)
        m.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        start = state["epoch"]
        restore_rng(state["rng"], device)
    for epoch in range(start, epochs):
        m.train()
        losses = []
        for x, y in ds.to_dataloader(train=False, batch_size=64, num_workers=0, shuffle=False):
            x, y = tree(x, device), tree(y, device)
            loss = m.loss(m(x)["prediction"], y)
            if not torch.isfinite(loss):
                raise ArithmeticError("Nonfinite native loss")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            losses.append(float(loss.detach().cpu()))
        s.checkpoint(
            cp,
            dict(
                model=m.state_dict(),
                optimizer=opt.state_dict(),
                epoch=epoch + 1,
                rng=rng_state(device),
            ),
        )
        s.write(
            dest / "status.json", dict(epoch=epoch + 1, epochs=epochs, loss=float(np.mean(losses)))
        )
    m.eval()
    s.write(
        dest / "model_info.json",
        dict(
            parameters=sum(p.numel() for p in m.parameters()),
            context=100,
            horizon=H,
            training_windows=len(ds),
            loss=type(m.loss).__name__,
        ),
    )
    return ds, m


def rng_state(device):
    return dict(
        cpu=torch.get_rng_state(), cuda=torch.cuda.get_rng_state() if device == "cuda" else None
    )


def restore_rng(s, device):
    torch.set_rng_state(s["cpu"].cpu())
    if device == "cuda":
        torch.cuda.set_rng_state(s["cuda"].cpu())


def native_forward(model, x, name, family):
    prediction = model(x)["prediction"]
    if name == "tft":
        q = prediction.reshape(-1, 9).cpu().numpy().astype(float)
        return {"median": q[:, 4], "q": q}
    dist = model.loss.map_x_to_distribution(prediction)
    if family in s.COUNTS:
        mean = prediction[..., 0].reshape(-1).cpu().numpy().astype(float)
        size = dist.total_count.reshape(-1).cpu().numpy().astype(float)
        p = size / (size + mean)
        return dict(
            mean=mean, median=stats.nbinom.ppf(0.5, size, p), fitted_mu=mean, fitted_theta=size
        )
    # NormalDistributionLoss wraps a Normal in the fitted affine normalization.
    # Its TransformedDistribution does not expose mean or standard deviation.
    assert len(dist.transforms) == 1 and isinstance(
        dist.transforms[0], torch.distributions.AffineTransform
    )
    transform = dist.transforms[0]
    mean = transform(dist.base_dist.loc).reshape(-1).cpu().numpy().astype(float)
    scale = (dist.base_dist.scale * transform.scale.abs()).reshape(-1).cpu().numpy().astype(float)
    return dict(mean=mean, median=mean, fitted_mu=mean, fitted_sigma=scale)


def native_forecast(dst, y, targets, name, family, device):
    TRAIN = targets[0]
    dataset, model = fit(dst, y[:TRAIN], name, family, 1, device=device)
    frame = pd.DataFrame(
        dict(time_idx=np.arange(len(y)), series="series", target=y.astype(np.float32))
    )
    rolling = TimeSeriesDataSet.from_dataset(
        dataset, frame, predict=False, stop_randomization=True, min_prediction_idx=TRAIN
    )
    assert len(rolling) == len(targets)
    target_feature = model.hparams.x_reals.index("target")
    predictions, origins = [], []
    loader = rolling.to_dataloader(train=False, batch_size=128, num_workers=0, shuffle=False)
    first = True
    model.eval()
    with torch.inference_mode():
        for x, _ in loader:
            x = tree(x, device)
            t = x["decoder_time_idx"].reshape(-1).cpu().numpy()
            if not np.isin(t, targets).any():
                continue
            if first:
                reference = native_forward(model, x, name, family)
            x["decoder_target"].zero_()
            x["decoder_cont"][:, :, target_feature] = 0
            output = native_forward(model, x, name, family)
            if first:
                for k in reference:
                    np.testing.assert_allclose(output[k], reference[k], rtol=1e-6, atol=1e-6)
                # Rebuild just the first context to check rolling alignment.
                single = frame.iloc[t[0] - 100 : t[0] + 1].copy()
                single.loc[t[0], "target"] = 0.0
                trial = TimeSeriesDataSet.from_dataset(
                    dataset, single, predict=True, stop_randomization=True
                )
                xb, _ = next(iter(trial.to_dataloader(train=False, batch_size=1, num_workers=0)))
                pred = native_forward(model, tree(xb, device), name, family)
                np.testing.assert_allclose(
                    output["median"][0], pred["median"][0], rtol=1e-4, atol=1e-4
                )
                first = False
            use = np.isin(t, targets)
            predictions.append({k: v[use] for k, v in output.items()})
            origins.extend(t[use])
    np.testing.assert_array_equal(origins, targets)
    return {k: np.concatenate([entry[k] for entry in predictions]) for k in predictions[0]}
