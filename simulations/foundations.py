"""Frozen checkpoints common to the stationary and Promotions experiments."""

from pathlib import Path

import numpy as np
import torch
from scipy.integrate import trapezoid

from scoring import LEVELS, score_quantiles

REVISIONS = {
    "timesfm": ("google/timesfm-3.0-pytorch", "43046b85ec22d584a13f8098c2ed39c889e129c2"),
    "timestral": ("mistralai/Timestral-209M", "9874d252ab0aae16f7f7c999f98f98d6ad7d8365"),
    "chronos3": ("amazon/chronos-3-tiny", "2e83f1493447bff4ff28c9e810298afca3d52273"),
}


def load_foundation(name, device, batch=16, max_context=None):
    """Use the pinned revision in the Hugging Face cache or download it on demand."""
    from huggingface_hub import snapshot_download

    repo, revision = REVISIONS[name]
    source = snapshot_download(
        repo_id=repo, revision=revision, allow_patterns=["*.json", "*.safetensors"]
    )
    if name == "timesfm":
        from timesfm3 import TimesFM3Forecaster

        return TimesFM3Forecaster.from_pretrained(source, device=device, per_core_batch_size=batch)
    if name == "timestral":
        from timestral import TimestralForecaster

        kwargs = {} if max_context is None else dict(max_context=max_context)
        return TimestralForecaster.from_pretrained(Path(source), device=device, **kwargs)
    return open_pipeline(source, device)


OPTIONS = dict(
    prediction_length=1,
    cross_learning=False,
    trend_differencing=False,
    symmetric_averaging=True,
    context_upsampling=True,
    clip_nonnegative=True,
    snap_integers=True,
)


def open_pipeline(checkpoint, device):
    from chronos import Chronos3Pipeline

    if device == "mps":
        # Run the upstream operations that require unsupported MPS dtypes on CPU.
        from chronos.chronos3 import model, text_layers

        scale_features = text_layers.context_scale_features
        first_position = model._first_observed_position

        def cpu_scale_features(context, scale):
            return scale_features(context.cpu(), scale.cpu()).to(context.device)

        def cpu_first_position(mask, positions, group_ids, skip_unobserved=False):
            return first_position(mask.cpu(), positions.cpu(), group_ids.cpu(), skip_unobserved).to(
                mask.device
            )

        text_layers.context_scale_features = cpu_scale_features
        model._first_observed_position = cpu_first_position
    return Chronos3Pipeline.from_pretrained(
        checkpoint, device_map=device, dtype=torch.float32, local_files_only=True
    )


def predict(pipeline, inputs, horizon, batch):
    options = OPTIONS | {"prediction_length": horizon}
    q = pipeline.predict(inputs, batch_size=batch, **options)
    quantiles = torch.cat(q, dim=0).transpose(1, 2).cpu().numpy().astype(float)
    expected = (len(inputs), horizon, len(pipeline.quantiles))
    if quantiles.shape != expected or not np.isfinite(quantiles).all():
        raise ValueError(f"Expected quantiles of shape {expected}, got {quantiles.shape}")
    return quantiles


def evaluate(pipeline, q, observed):
    probabilities = np.asarray(pipeline.quantiles)
    deciles = q[..., [pipeline.quantiles.index(float(level)) for level in LEVELS]]
    ordered = np.sort(q, axis=-1)
    mean = trapezoid(ordered, probabilities, axis=-1)
    mean += probabilities[0] * ordered[..., 0] + (1 - probabilities[-1]) * ordered[..., -1]
    median = deciles[..., 4]
    crps, crossing = score_quantiles(observed.reshape(-1), deciles.reshape(-1, len(LEVELS)))
    return (
        dict(
            n=observed.size,
            mse_median=np.mean((median - observed) ** 2),
            mae_median=np.mean(np.abs(median - observed)),
            mse_mean=np.mean((mean - observed) ** 2),
            mae_mean=np.mean(np.abs(mean - observed)),
            crps=crps.mean(),
            crossings=crossing.sum(),
        ),
        mean,
        deciles,
    )
