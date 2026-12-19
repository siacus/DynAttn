"""Frozen foundation models on the full observed prefix at each origin."""

from functools import lru_cache
import json
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
Q = np.arange(1, 10) / 10
REVISION = "2e83f1493447bff4ff28c9e810298afca3d52273"
OPTIONS = dict(
    prediction_length=1,
    cross_learning=False,
    trend_differencing=False,
    symmetric_averaging=True,
    context_upsampling=True,
    clip_nonnegative=True,
    snap_integers=True,
)


def open_pipeline(device):
    from chronos import Chronos3Pipeline
    from huggingface_hub import snapshot_download

    checkpoint = snapshot_download(
        "amazon/chronos-3-tiny",
        revision=REVISION,
        allow_patterns=["*.json", "*.safetensors"],
    )

    if device == "mps":
        # Run the upstream operations that require unsupported MPS dtypes on CPU.
        from chronos.chronos3 import model, text_layers

        scale_features = text_layers.context_scale_features
        first_position = model._first_observed_position

        def cpu_scale_features(context, scale):
            return scale_features(context.cpu(), scale.cpu()).to(context.device)

        def cpu_first_position(mask, positions, group_ids, skip_unobserved=False):
            return first_position(
                mask.cpu(), positions.cpu(), group_ids.cpu(), skip_unobserved
            ).to(mask.device)

        text_layers.context_scale_features = cpu_scale_features
        model._first_observed_position = cpu_first_position
    return Chronos3Pipeline.from_pretrained(
        checkpoint, device_map=device, dtype=torch.float32, local_files_only=True
    )


def chronos_deciles(histories, device, batch_size):
    pipeline = open_pipeline(device)
    q = pipeline.predict(
        histories, batch_size=batch_size, **(OPTIONS | {"prediction_length": 30})
    )
    deciles = torch.cat(q, dim=0).transpose(1, 2).cpu().numpy().astype(float)
    return deciles[..., [pipeline.quantiles.index(float(level)) for level in Q]]


@lru_cache(maxsize=2)
def load_foundation(model_name, device):
    from huggingface_hub import snapshot_download

    info = json.loads((ROOT / "models.json").read_text())[model_name]
    path = snapshot_download(
        repo_id=info["repo"],
        revision=info["revision"],
        allow_patterns=["*.json", "*.safetensors"],
    )
    if model_name == "timesfm":
        from timesfm3 import TimesFM3Forecaster

        model = TimesFM3Forecaster.from_pretrained(path, device=device)
    else:
        from timestral import TimestralForecaster

        model = TimestralForecaster.from_pretrained(path, device=device)
    assert next(model.model.parameters()).device.type == device
    return model


def forecast_foundation(y, args):
    model = load_foundation(args.model, args.device)
    if args.model == "timesfm":
        result = model.predict(
            context=y, horizon=30, return_quantiles=True, make_positive=False
        )
        q = np.asarray(result.quantiles).reshape(30, 9)
    else:
        result = model.forecast(
            y[None, None, :], prediction_length=30, clip_nonnegative=False
        )
        raw = (
            result.quantiles.detach().cpu().numpy()
            if torch.is_tensor(result.quantiles)
            else np.asarray(result.quantiles)
        )
        q = np.stack(
            [
                np.interp(Q, np.asarray(result.quantile_levels), r)
                for r in raw.reshape(30, -1)
            ]
        )
    return q, sum(p.numel() for p in model.model.parameters())
