"""Run the count applications on the original evaluation dates."""

from argparse import ArgumentParser
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd
import torch

import counts
from foundation import chronos_deciles, forecast_foundation

ROOT = Path(__file__).resolve().parent
MODELS = (
    "dynattn_direct",
    "dynattn_recursive",
    "tft",
    "deepar",
    "timesfm",
    "timestral",
    "chronos",
)


def settings(dataset=None):
    cli = ArgumentParser(description=__doc__)
    if dataset is None:
        cli.add_argument("dataset", choices=("usbirths", "covid"))
    else:
        cli.set_defaults(dataset=dataset)
    cli.add_argument("--model", choices=MODELS, required=True)
    cli.add_argument("--device", choices=("cuda", "mps", "cpu"), default="cpu")
    cli.add_argument(
        "--smoke", action="store_true", help="Short CPU-friendly pipeline check"
    )
    cli.add_argument("--task", type=int, default=0, help="Zero-based COVID shard")
    cli.add_argument("--shards", type=int, default=1)
    if dataset == "usbirths":
        cli.add_argument("--transform", choices=["levels"], default="levels")
        cli.add_argument("--max-windows", type=int, choices=[64], default=64)
    args = cli.parse_args()
    if not 0 <= args.task < args.shards <= 266:
        cli.error("Invalid assignment of series to shards")
    if args.shards != 1 and (args.dataset == "usbirths" or args.model == "chronos"):
        cli.error("Use a single task for this experiment")
    args.lr, args.epochs, args.batch_size, args.seed = 0.0001, 10, 64, 123
    args.tft_epochs, args.tft_lr = 3, 0.0003
    args.paths = 1000
    args.max_windows = 64 if args.dataset == "usbirths" else 512
    torch.set_num_threads(1)
    if args.device == "cuda":
        assert torch.cuda.is_available()
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    if args.device == "mps":
        assert torch.backends.mps.is_available()
    return args


def inputs(dataset):
    frame = pd.read_csv(ROOT / "data" / f"{dataset}.csv", index_col="date")
    if dataset == "usbirths":
        assert frame.shape == (7305, 1) and frame.index[7175] == "1988-08-24"
        return frame, list(range(7176, 7276))
    assert frame.shape == (212, 266) and frame.index[180] == "2020-07-20"
    return frame, [181]


def forecast(args, folder, series, origins, dates):
    """Fit on the initial prefix, then advance only the observation window."""
    folder.mkdir(parents=True, exist_ok=True)
    config_path = folder / "config.json"
    cfg = dict(
        device=args.device,
        model=args.model,
        seed=args.seed,
        smoke=args.smoke,
        input_hash=hashlib.sha256(series.tobytes()).hexdigest(),
        origins=origins,
    )
    if config_path.exists() and json.loads(config_path.read_text()) != cfg:
        raise ValueError(
            f"Different configuration for {folder}. Use a fresh results directory."
        )
    counts.write_json(config_path, cfg)
    path = folder / "predictions.csv"
    if path.exists():
        return
    births = args.dataset == "usbirths"
    dyn = args.model.startswith("dynattn")
    model_cfg = dict(
        context=150 if births else 10, H=30, family="nb" if births else "zinb"
    )
    first = origins[0]
    train = series[:first]
    if dyn:
        y = train if births else np.maximum(0, np.diff(train, prepend=train[0]))
        model = counts.fit_dynattn(y, model_cfg, args, folder)
    if (args.model == "deepar") or (args.model == "tft" and not births):
        import native_models as native

        context = 150 if births else None
        ds, model = native.fit(
            train,
            args.model,
            30,
            args.device,
            folder,
            smoke=args.smoke,
            context=context,
        )
    rows = []
    for origin in origins:
        history = series[:origin]
        if dyn:
            q, _ = counts.predict_dynattn(
                model,
                history if births else y,
                history,
                model_cfg,
                args,
                folder,
                origin_seed=args.seed + origin if births else args.seed,
            )
        elif args.model == "tft" and births:
            checkpoint = folder / f"origin_{origin}"
            checkpoint.mkdir(exist_ok=True)
            q, _ = counts.births_tft(history, model_cfg, args, checkpoint)
        elif args.model in ("deepar", "tft"):
            q, _ = native.predict(
                ds,
                model,
                history,
                30,
                args.device,
                args.model,
                paths=16 if args.smoke else 1000,
                prediction_seed=9123 + origin - first,
                context=context,
                check=origin == first,
            )
        else:
            q, _ = forecast_foundation(history, args)
        rows.append(result_row(q, series, dates, origin))
    tmp = path.with_suffix(".tmp")
    pd.concat(rows, ignore_index=True).to_csv(tmp, index=False)
    tmp.replace(path)


def result_row(q, series, dates, origin):
    assert q.shape == (30, 9) and np.isfinite(q).all()
    return pd.DataFrame(
        dict(
            origin=origin,
            h=np.arange(1, 31),
            date=dates[origin : origin + 30],
            actual=series[origin : origin + 30],
            **{f"q{k * 10}": q[:, k - 1] for k in range(1, 10)},
        )
    )


def main(dataset=None):
    args = settings(dataset)
    frame, origins = inputs(args.dataset)
    out = ROOT / ("smoke_results" if args.smoke else "results") / args.dataset
    columns = list(frame.columns)[args.task :: args.shards]
    if args.smoke:
        columns, origins = columns[:1], origins[:1]
    if args.model == "chronos":
        series = [frame[c].to_numpy(dtype=np.float32) for c in columns]
        histories = [s[:t] for s in series for t in origins]
        q = chronos_deciles(
            histories, args.device, 32 if args.dataset == "usbirths" else 64
        )
        assert q.shape == (len(series) * len(origins), 30, 9)
        for i, (name, s) in enumerate(zip(columns, series)):
            dest = out / name / args.model
            dest.mkdir(parents=True, exist_ok=True)
            results = [
                result_row(q[i * len(origins) + j], s, frame.index, t)
                for j, t in enumerate(origins)
            ]
            pd.concat(results, ignore_index=True).to_csv(
                dest / "predictions.csv", index=False
            )
    else:
        for name in columns:
            forecast(
                args,
                out / name / args.model,
                frame[name].to_numpy(dtype=np.float32),
                origins,
                frame.index,
            )
            print(name, args.model, flush=True)


if __name__ == "__main__":
    main()
