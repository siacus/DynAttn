"""Fit the country-level TFT, DeepAR and frozen foundation benchmarks."""

from copy import deepcopy
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from common import H, LEVELS, features, fit_parser, fit_units, save_forecast

MODELS = ("deepar", "tft", "timesfm", "timestral", "chronos")
REFERENCES = {
    "timesfm": ("google/timesfm-3.0-pytorch", "43046b85ec22d584a13f8098c2ed39c889e129c2"),
    "timestral": ("mistralai/Timestral-209M", "9874d252ab0aae16f7f7c999f98f98d6ad7d8365"),
    "chronos": ("amazon/chronos-3-tiny", "2e83f1493447bff4ff28c9e810298afca3d52273"),
}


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


def observed_features(visible):
    cols = features(visible)
    filled = visible[cols].replace([np.inf, -np.inf], np.nan).ffill().bfill().fillna(0.0)
    varied = filled.nunique().gt(1)
    filled = filled.loc[:, varied]
    x = filled.to_numpy(dtype=np.float64)
    assert np.isfinite(x).all()
    return filled.columns.tolist(), x


def native_frame(y, x, name):
    n = len(y)
    columns = [f"covariate_{i}" for i in range(x.shape[1])]
    scaled = (x - x.mean(axis=0)) / x.std(axis=0) if columns else x
    cov = np.zeros((n + H, len(columns)), dtype=np.float32)
    if name == "deepar":
        # A decoder row at month t receives the covariates observed at t - H.
        # Initial unavailable lag rows carry the training-center value.
        cov[H:] = scaled
    else:
        cov[:n] = scaled
    frame = pd.DataFrame(cov, columns=columns).assign(
        time_idx=np.arange(n + H), series="target", target=np.r_[y, np.zeros(H, dtype=np.float32)]
    )
    return frame, columns


def native(y, x, name, device, smoke):
    from pytorch_forecasting import DeepAR, TemporalFusionTransformer, TimeSeriesDataSet
    from pytorch_forecasting.data import TorchNormalizer
    from pytorch_forecasting.metrics import NegativeBinomialDistributionLoss, QuantileLoss

    seed(123, device)
    n = len(y)
    frame, cols = native_frame(y, x, name)
    tft = name == "tft"
    fit_h = H if tft else 1
    dataset = TimeSeriesDataSet(
        frame.iloc[:n].copy(),
        time_idx="time_idx",
        target="target",
        group_ids=["series"],
        min_encoder_length=1,
        max_encoder_length=n,
        min_prediction_length=fit_h,
        max_prediction_length=fit_h,
        time_varying_unknown_reals=["target", *cols] if tft else ["target"],
        time_varying_known_reals=[] if tft else cols,
        add_relative_time_idx=tft,
        target_normalizer=TorchNormalizer(method="standard", center=tft),
        randomize_length=False,
    ).filter(lambda index: index.time_idx_first == 0)
    order = np.argsort(dataset.decoded_index.time_idx_first_prediction.to_numpy())
    dataset.index = dataset.index.iloc[order].reset_index(drop=True)
    ix = dataset.decoded_index
    assert ix.time_idx_first_prediction.tolist() == list(range(1, n - fit_h + 1))
    assert (ix.time_idx_first == 0).all() and (ix.time_idx_last < n).all()
    if tft:
        model = TemporalFusionTransformer.from_dataset(
            dataset,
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
        assert set(model.decoder_variables) == {"relative_time_idx"}
    else:
        model = DeepAR.from_dataset(
            dataset,
            hidden_size=10,
            rnn_layers=2,
            dropout=0.1,
            loss=NegativeBinomialDistributionLoss(),
            learning_rate=0.001,
        )
        assert set(model.decoder_variables) == set(cols)
    model.to(device)
    assert set(cols).issubset(model.encoder_variables)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    sampler = range(max(0, len(dataset) - 64), len(dataset)) if smoke else None
    loader = dataset.to_dataloader(
        train=False, batch_size=64, num_workers=0, shuffle=False, sampler=sampler
    )
    for _ in range(1 if smoke else 10):
        model.train()
        for xb, yb in loader:
            xb, yb = move(xb, device), move(yb, device)
            loss = model.loss(model(xb)["prediction"], yb)
            if not torch.isfinite(loss):
                raise ArithmeticError(f"Nonfinite native {name} loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()

    prediction = TimeSeriesDataSet.from_dataset(
        dataset,
        frame,
        predict=True,
        stop_randomization=True,
        min_encoder_length=n,
        max_encoder_length=n,
        min_prediction_length=H,
        max_prediction_length=H,
    )
    xb, _ = next(iter(prediction.to_dataloader(train=False, batch_size=1, num_workers=0)))
    assert int(xb["encoder_lengths"][0]) == n
    assert xb["decoder_time_idx"].tolist() == [list(range(n, n + H))]
    xb = move(xb, device)
    model.eval()
    sampling = {} if tft else {"n_samples": 32 if smoke else 1000}
    with torch.inference_mode():
        seed(9123, device)
        outputs = model(xb, **sampling)["prediction"]
        if smoke:
            changed = deepcopy(xb)
            changed["decoder_target"].fill_(99999.0)
            changed["decoder_cont"][:, :, model.hparams.x_reals.index("target")].fill_(99999.0)
            if tft:
                for column in cols:
                    changed["decoder_cont"][:, :, model.hparams.x_reals.index(column)].fill_(
                        99999.0
                    )
            seed(9123, device)
            torch.testing.assert_close(
                outputs, model(changed, **sampling)["prediction"], rtol=0, atol=0
            )
    values = outputs[0].cpu().numpy()
    return (
        (values, values[:, 4])
        if tft
        else (np.quantile(values, LEVELS, axis=1).T, values.mean(axis=1))
    )


def load_foundation(name, device):
    repo, revision = REFERENCES[name]
    from huggingface_hub import snapshot_download

    path = Path(snapshot_download(repo_id=repo, revision=revision, allow_patterns=["*.json", "*.safetensors"]))
    if name == "timesfm":
        from timesfm3 import TimesFM3Forecaster

        return TimesFM3Forecaster.from_pretrained(str(path), device=device, per_core_batch_size=1)
    if name == "timestral":
        from timestral import TimestralForecaster

        return TimestralForecaster.from_pretrained(path, device=device)
    from chronos import Chronos3Pipeline

    return Chronos3Pipeline.from_pretrained(
        str(path),
        device_map=device,
        dtype=torch.float32,
        local_files_only=True,
    )


@torch.inference_mode()
def forecast_foundation(model, name, y, cols, x):
    past = x.T.astype(np.float32) if cols else None
    if name == "timesfm":
        assert len(y) <= model.global_context
        out = model.predict(
            y, horizon=H, past_only_covariates=past, return_quantiles=True, make_positive=False
        )
        q = np.asarray(out.quantiles).reshape(H, 9)
    elif name == "timestral":
        assert len(y) <= model.max_context
        out = model.forecast(
            y,
            prediction_length=H,
            past_covariates=None if past is None else past[None],
            clip_nonnegative=False,
        )
        raw = out.quantiles.cpu().numpy().reshape(H, -1)
        q = np.stack([np.interp(LEVELS, out.quantile_levels, row) for row in raw])
    else:
        assert len(y) <= model.model_context_length
        task = {"target": y}
        if cols:
            task["past_covariates"] = dict(zip(cols, past, strict=True))
        pred = model.predict(
            [task],
            prediction_length=H,
            batch_size=len(cols) + 1,
            cross_learning=False,
            trend_differencing=False,
            symmetric_averaging=True,
            context_upsampling=True,
            clip_nonnegative=True,
            snap_integers=True,
        )
        levels = [model.quantiles.index(float(level)) for level in LEVELS]
        q = pred[0][0].transpose(0, 1).cpu().numpy()[:, levels]
    return q, q[:, 4]


def main():
    parser = fit_parser(__doc__)
    parser.add_argument("--model", choices=MODELS, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable. Use --device cpu for a smoke test.")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    model = None
    for visible, path, meta in fit_units(args, args.model):
        cols, x = observed_features(visible)
        y = visible.outcome.to_numpy(dtype=np.float32)
        if args.model in REFERENCES:
            if model is None:
                model = load_foundation(args.model, args.device)
            q, mean = forecast_foundation(model, args.model, y, cols, x)
        else:
            q, mean = native(y, x, args.model, args.device, args.smoke)
        save_forecast(
            path,
            q=np.sort(np.maximum(q, 0), axis=1),
            mean=np.maximum(mean, 0),
            features=len(cols),
            **meta,
        )


if __name__ == "__main__":
    main()
