"""Native PyTorch Forecasting models; training-only normalization and inputs."""

import numpy as np
import pandas as pd
import torch
from pytorch_forecasting import DeepAR, TemporalFusionTransformer, TimeSeriesDataSet
from pytorch_forecasting.data import TorchNormalizer
from pytorch_forecasting.metrics import NormalDistributionLoss, QuantileLoss

LEVELS = np.arange(1, 10) / 10


def build(train, name, family, H, device):
    assert family == "gaussian"
    frame = pd.DataFrame(
        dict(
            time_idx=np.arange(len(train)),
            series="series",
            target=train.astype(np.float32),
        )
    )
    ds = TimeSeriesDataSet(
        frame,
        time_idx="time_idx",
        target="target",
        group_ids=["series"],
        min_encoder_length=30,
        max_encoder_length=30,
        min_prediction_length=H,
        max_prediction_length=H,
        time_varying_unknown_reals=["target"],
        add_relative_time_idx=name == "tft",
        target_normalizer=TorchNormalizer(method="standard", center=True),
        randomize_length=False,
    )
    assert len(ds) == len(train) - 30 - H + 1
    if name == "deepar":
        m = DeepAR.from_dataset(
            ds,
            hidden_size=10,
            rnn_layers=2,
            dropout=0.1,
            loss=NormalDistributionLoss(),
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


def batch(ds, history, H, device):
    past = np.asarray(history[-30:], dtype=np.float32)
    frame = pd.DataFrame(
        dict(
            time_idx=np.arange(len(history) - 30, len(history) + H),
            series="series",
            target=np.r_[past, np.zeros(H, dtype=np.float32)],
        )
    )
    ds1 = TimeSeriesDataSet.from_dataset(
        ds,
        frame,
        predict=True,
        stop_randomization=True,
        min_prediction_length=H,
        max_prediction_length=H,
    )
    x, _ = next(iter(ds1.to_dataloader(train=False, batch_size=1, num_workers=0)))
    return tree(x, device)
