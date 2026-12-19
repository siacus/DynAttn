"""Persistent fitting and simulation for NB (births) and ZINB (deaths)."""

import json
import os
from pathlib import Path
import random
import numpy as np
import pandas as pd
import torch
import DynAttn as core
from dynattn_head_options import DynAttnHead
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent
Q = np.arange(1, 10) / 10


def write_json(path, value):
    path = Path(path)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False))
    tmp.replace(path)


def checkpoint(path, state):
    tmp = path.with_suffix(".pt.tmp")
    with tmp.open("wb") as f:
        torch.save(state, f)
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)


def rng_state(device):
    return dict(
        python=random.getstate(),
        numpy=np.random.get_state(),
        torch=torch.get_rng_state(),
        device=torch.cuda.get_rng_state_all()
        if device == "cuda"
        else torch.mps.get_rng_state()
        if device == "mps"
        else None,
    )


def restore_rng(state, device):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if device == "cuda":
        torch.cuda.set_rng_state_all(state["device"])
    if device == "mps":
        torch.mps.set_rng_state(state["device"])


class IncrementHead(DynAttnHead):
    """The mixture mean uses the mean of the ten raw increments in the window."""

    def forward(self, packed, *args, **kwargs):
        return super().forward(
            packed[:, :, :1],
            *args,
            reference_mean=packed[:, :, 1].mean(dim=1),
            **kwargs,
        )


def inputs(raw, center, scale, family):
    normalized = (raw - center) / scale
    if family == "nb":
        return normalized[..., None].astype(np.float32)
    return np.stack((normalized, raw), axis=-1).astype(np.float32)


def fit_dynattn(y, cfg, args, dest):
    # Keep training in FP32 on all devices. Limit this policy to one fit.
    policy = core.AmpPolicy
    with patch.object(
        core,
        "AmpPolicy",
        lambda **kwargs: policy(device="cpu", deterministic=False, allow_tf32=False),
    ):
        return _fit(y, cfg, args, dest)


def _fit(y, cfg, args, dest):
    device = args.device
    H = cfg["H"]
    S = cfg["context"]
    direct = args.model == "dynattn_direct"
    fitH = H if direct else 1
    family = cfg["family"]
    core.set_global_seed(args.seed, device)
    a = core.Args(
        family=family,
        y_transform="none",
        lr=args.lr,
        rolling_epochs=args.epochs,
        batch_size=args.batch_size,
        seq_len=S,
        seed=args.seed,
        max_windows_per_anchor=args.max_windows,
    )
    a.wmse_alpha = (
        3.0 if family == "nb" else (0.0 if np.mean(y == 0) >= 0.975 else 1000.0)
    )
    model = (core.MultiNowcastZINB if direct else core.NowcastZINB)(
        1, family=family, input_layer_norm=False
    ).to(device)
    assert not any(n.startswith("input_norm.") for n, _ in model.named_parameters())
    if family == "zinb":
        model = IncrementHead(model, family)
    model._opt = torch.optim.AdamW(
        model.parameters(), lr=a.lr, weight_decay=a.weight_decay
    )
    opt = model._opt
    path = dest / "checkpoint.pt"
    completed = 0
    telemetry = []
    if path.exists():
        saved = torch.load(path, map_location="cpu", weights_only=False)
        model.load_state_dict(saved["model"])
        opt.load_state_dict(saved["optimizer"])
        restore_rng(saved["rng"], device)
        completed = saved["completed"]
        telemetry = saved["telemetry"]
        a.wmse_alpha = saved["wmse_alpha"]
        print("Resumed", completed, "training updates", flush=True)
    ends_to_fit = list(range(S + fitH, len(y) + 1))
    if args.smoke:
        ends_to_fit = ends_to_fit[:2]
    for k, end in enumerate(ends_to_fit):
        if k < completed:
            continue
        # Standardization uses only the observed prefix at this update.
        past = y[:end]
        center = float(past.mean())
        scale = max(float(past.std()), 1e-6)
        anchors = np.arange(S - 1, end - fitH)[-args.max_windows :]
        assert anchors[-1] + fitH < end
        x = inputs(past[anchors[:, None] + np.arange(1 - S, 1)], center, scale, family)
        labels = np.stack([past[t + 1 : t + fitH + 1] for t in anchors]).astype(
            np.float32
        )
        xx = torch.tensor(x, device=device)
        yy = torch.tensor(labels, device=device)
        w = None
        if direct:
            scales = core.compute_horizon_scales(labels, list(range(len(labels))))
            scales = np.where(scales > 0, scales, 1.0)
            w = core.make_horizon_weights(
                H, a.horizon_gamma, scales, True, torch.device(device)
            )
        model.train()
        core.train_one_shot(
            model,
            xx,
            yy if direct else {"y": yy.reshape(-1, 1, 1)},
            a,
            device,
            epochs=1 if args.smoke else args.epochs,
            multi=direct,
            w_h=w,
        )
        assert model._opt is opt, "Optimizer must persist across updates"
        if family == "zinb":
            # Original nested last 5 / last 10 activity rule. No future activity.
            long = past[:-1][-10:]
            short = long[-5:]
            if len(long) == 10 and np.mean(short > 0) > np.mean(long > 0):
                a.wmse_alpha = (
                    0.1 if a.wmse_alpha <= 0 else min(1000.0, a.wmse_alpha * 1.1)
                )
            else:
                a.wmse_alpha *= 0.85
        telemetry.append(
            dict(observed_end=end, windows=len(anchors), wmse_alpha=a.wmse_alpha)
        )
        checkpoint(
            path,
            dict(
                model=model.state_dict(),
                optimizer=opt.state_dict(),
                rng=rng_state(device),
                completed=k + 1,
                telemetry=telemetry,
                wmse_alpha=a.wmse_alpha,
            ),
        )
        pd.DataFrame(telemetry).to_csv(dest / "training.csv", index=False)
        write_json(
            dest / "status.json",
            dict(
                phase="training",
                completed_updates=k + 1,
                total_updates=len(ends_to_fit),
            ),
        )
        print(
            "update", k + 1, "/", len(ends_to_fit), "windows", len(anchors), flush=True
        )
    return model


def predict_dynattn(model, y, raw_train, cfg, args, dest, origin_seed):
    device = args.device
    H = cfg["H"]
    S = cfg["context"]
    direct = args.model == "dynattn_direct"
    family = cfg["family"]
    model.eval()
    rng = np.random.default_rng(origin_seed)
    paths = 8 if args.smoke else args.paths
    center = float(y.mean())
    scale = max(float(y.std()), 1e-6)

    def sample(out, shape):
        mu = out["mu"].detach().cpu().numpy().reshape(shape)
        theta = out["theta"].detach().cpu().numpy()
        if theta.size == 1:
            theta = float(theta.ravel()[0])
        else:
            theta = theta.reshape(shape)
        pi = (
            torch.sigmoid(out["zi"]).detach().cpu().numpy().reshape(shape)
            if family == "zinb"
            else 0.0
        )
        mu = np.maximum(mu, 1e-8)
        theta = np.maximum(theta, 1e-8)
        draw = rng.negative_binomial(
            theta, theta / (theta + mu), size=(paths, H) if direct else shape
        ).astype(float)
        draw[rng.random(draw.shape) < pi] = 0.0
        return draw

    with torch.no_grad():
        if direct:
            out = model(
                torch.tensor(
                    inputs(y[None, -S:], center, scale, family),
                    device=device,
                    dtype=torch.float32,
                ),
                H=H,
            )
            samples = sample(out, (1, H))
            np.savez(
                dest / f"distribution_parameters_{origin_seed - args.seed}.npz",
                **{k: v.detach().cpu().numpy() for k, v in out.items() if k != "gates"},
            )
        else:
            samples = np.empty((paths, H))
            for start in range(0, paths, 64):
                n = min(64, paths - start)
                state = np.broadcast_to(y[-S:], (n, S)).copy()
                for h in range(H):
                    out = model(
                        torch.tensor(
                            inputs(state, center, scale, family),
                            device=device,
                            dtype=torch.float32,
                        )
                    )
                    draw = sample(out, (n,))
                    samples[start : start + n, h] = draw
                    state = np.concatenate([state[:, 1:], draw[:, None]], axis=1)
                print("Forecast paths", start + n, "/", paths, flush=True)
    if family == "zinb":
        samples = float(raw_train[-1]) + np.cumsum(samples, axis=1)
    return np.quantile(samples, Q, axis=0).T, sum(p.numel() for p in model.parameters())


def births_tft(y, cfg, args, dest):
    from pytorch_forecasting import TimeSeriesDataSet, TemporalFusionTransformer
    from pytorch_forecasting.data import TorchNormalizer
    from pytorch_forecasting.metrics import QuantileLoss

    core.set_global_seed(args.seed, args.device)
    S = cfg["context"]
    H = cfg["H"]
    data = pd.DataFrame(dict(time_idx=np.arange(len(y)), series="target", target=y))
    ds = TimeSeriesDataSet(
        data,
        time_idx="time_idx",
        target="target",
        group_ids=["series"],
        max_encoder_length=S,
        min_encoder_length=S,
        max_prediction_length=H,
        min_prediction_length=H,
        time_varying_unknown_reals=["target"],
        add_relative_time_idx=True,
        target_normalizer=TorchNormalizer(method="standard"),
    )
    model = TemporalFusionTransformer.from_dataset(
        ds,
        hidden_size=64,
        hidden_continuous_size=16,
        attention_head_size=4,
        lstm_layers=1,
        dropout=0.1,
        output_size=9,
        loss=QuantileLoss(quantiles=Q.tolist()),
        learning_rate=args.tft_lr,
        log_interval=-1,
    ).to(args.device)
    assert set(model.decoder_variables) == {"relative_time_idx"}
    opt = torch.optim.AdamW(model.parameters(), lr=args.tft_lr, weight_decay=0.01)
    path = dest / "checkpoint.pt"
    start = 0
    if path.exists():
        saved = torch.load(path, map_location="cpu", weights_only=False)
        model.load_state_dict(saved["model"])
        opt.load_state_dict(saved["optimizer"])
        restore_rng(saved["rng"], args.device)
        start = saved["epoch"]

    def move(x):
        if torch.is_tensor(x):
            return x.to(args.device)
        if isinstance(x, dict):
            return {k: move(v) for k, v in x.items()}
        if isinstance(x, (tuple, list)):
            return type(x)(move(v) for v in x)
        return x

    qlevels = torch.tensor(Q, device=args.device, dtype=torch.float32)
    scale = max(float(y.std()), 1e-6)
    epochs = 1 if args.smoke else args.tft_epochs
    for epoch in range(start, epochs):
        model.train()
        losses = []
        for xb, yb in ds.to_dataloader(
            train=False, batch_size=16, num_workers=0, shuffle=False
        ):
            xb, yb = move(xb), move(yb)
            pred = model(xb)["prediction"]
            e = yb[0].unsqueeze(-1) - pred
            loss = torch.maximum(qlevels * e, (qlevels - 1) * e).mean() / scale
            assert torch.isfinite(loss)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            losses.append(float(loss.detach()))
            if args.smoke:
                break
        checkpoint(
            path,
            dict(
                model=model.state_dict(),
                optimizer=opt.state_dict(),
                rng=rng_state(args.device),
                epoch=epoch + 1,
            ),
        )
        write_json(
            dest / "status.json",
            dict(
                phase="training",
                epoch=epoch + 1,
                epochs=epochs,
                pinball=float(np.mean(losses)),
            ),
        )
        print("TFT epoch", epoch + 1, "/", epochs, flush=True)
    future = pd.DataFrame(
        dict(
            time_idx=np.arange(len(y), len(y) + H),
            series="target",
            target=np.zeros(H, dtype=np.float32),
        )
    )
    safe = pd.concat([data.iloc[-S:], future], ignore_index=True)
    ds_pred = TimeSeriesDataSet.from_dataset(
        ds, safe, predict=True, stop_randomization=True
    )
    xb, _ = next(iter(ds_pred.to_dataloader(train=False, batch_size=1, num_workers=0)))
    xb = move(xb)
    model.eval()
    with torch.no_grad():
        prediction = model(xb)["prediction"]
        changed = {k: v.clone() if torch.is_tensor(v) else v for k, v in xb.items()}
        changed["decoder_cont"][:, :, model.hparams.x_reals.index("target")] = 12345.0
        torch.testing.assert_close(
            prediction, model(changed)["prediction"], rtol=0, atol=0
        )
    write_json(
        dest / "leakage_check.json", dict(future_target_perturbation_invariant=True)
    )
    return np.sort(prediction[0].cpu().numpy(), axis=-1), sum(
        p.numel() for p in model.parameters()
    )
