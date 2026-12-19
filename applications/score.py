"""Reproduce the 30-day score tables from matched dates and raw predictive deciles."""

from argparse import ArgumentParser
from pathlib import Path
import numpy as np
import pandas as pd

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
LEVELS = np.arange(1, 10) / 10
EXTENDED = np.r_[0, LEVELS, 1]
COLUMNS = [f"q{k * 10}" for k in range(1, 10)]


def score(y, q):
    # The supplied median is retained for MSE and MAE even if quantiles cross.
    assert q.shape == (*y.shape, 9) and np.isfinite(q).all()
    error = q[..., 4] - y
    crossing = np.any(np.diff(q, axis=-1) < 0, axis=-1)
    ordered = np.sort(q, axis=-1)
    extended = np.concatenate([ordered[..., :1], ordered, ordered[..., -1:]], axis=-1)
    errors = y[..., None] - extended
    loss = np.maximum(EXTENDED * errors, (EXTENDED - 1) * errors)
    crps = np.sum((loss[..., 1:] + loss[..., :-1]) * np.diff(EXTENDED), axis=-1)
    return dict(
        MSE=(error**2).mean(),
        MAE=np.abs(error).mean(),
        CRPS=crps.mean(),
        crossings=crossing.sum(),
    )


def summarize(dataset, baseline_only=False):
    frame = pd.read_csv(ROOT / "data" / f"{dataset}.csv", index_col="date")
    births = dataset == "usbirths"
    out = ROOT / "results" / dataset
    out.mkdir(exist_ok=True, parents=True)
    rows = []
    origins = np.arange(7176, 7276) if births else np.array([181])
    leads = np.arange(30)
    targets = origins[:, None] + leads
    dates = frame.index.to_numpy()[targets].ravel()
    for name in frame:
        y = frame[name].to_numpy(dtype=float)
        actual = y[targets]
        # All group labels and deterministic forecasts depend on training only.
        if births:
            zeros = None
            naive = {"weekly": y[origins[:, None] - 7 + leads % 7]}
        else:
            train = y[:181]
            increments = np.maximum(0, np.diff(train))
            zeros = int(np.sum(increments == 0))
            naive = dict(
                flat=np.full_like(actual, train[-1]),
                mean10=train[-1] + increments[-10:].mean() * (leads[None, :] + 1),
                weekly=train[-1] + np.cumsum(increments[-7:][leads % 7])[None, :],
            )
        for model, point in naive.items():
            val = score(actual, np.repeat(point[..., None], 9, axis=-1))
            np.testing.assert_allclose(val["MAE"], val["CRPS"])
            rows.append(dict(model=model, series=name, zeros=zeros, **val))
        if baseline_only:
            continue
        for model in MODELS:
            pred = pd.read_csv(out / name / model / "predictions.csv")
            np.testing.assert_array_equal(pred.origin, np.repeat(origins, 30))
            np.testing.assert_array_equal(pred.h, np.tile(leads + 1, len(origins)))
            np.testing.assert_array_equal(pred.date, dates)
            np.testing.assert_array_equal(pred.actual, actual.ravel())
            q = pred[COLUMNS].to_numpy().reshape(len(origins), 30, 9)
            rows.append(dict(model=model, series=name, zeros=zeros, **score(actual, q)))
    results = pd.DataFrame(rows)
    prefix = "baselines_" if baseline_only else ""
    results.to_csv(out / f"{prefix}by_series.csv", index=False)
    cols = ["MSE", "MAE", "CRPS"]
    if births:
        table = results.set_index("model")[cols].sort_values("MSE")
        table.to_csv(out / f"{prefix}usbirths.csv")
        print(table.round(2))
    else:
        differences = np.diff(frame.iloc[:181].to_numpy(dtype=float), axis=0)
        inc = np.maximum(differences, 0)
        print("Negative differences", (differences < 0).sum())
        print("Zero fraction after clipping", (inc == 0).mean())
        print(
            "Quartiles of zero shares (%)",
            np.quantile(100 * (inc == 0).mean(axis=0), [0.25, 0.5, 0.75]),
        )
        print(
            "Series with variance above mean",
            (inc.var(axis=0, ddof=0) > inc.mean(axis=0)).sum(),
        )
        z = results.zeros
        groups = {
            "all": z >= 0,
            "0–50%": z <= 90,
            "(50%,90%)": (z > 90) & (z < 162),
            "[90%,100%)": (z >= 162) & (z < 180),
            "100%": z == 180,
        }
        assert [results.loc[m, "series"].nunique() for m in groups.values()] == [
            266,
            61,
            72,
            97,
            36,
        ]
        weekly = results[results.model == "weekly"]
        print(
            "Weekly SSE share in [0,50%]",
            weekly.loc[weekly.zeros <= 90, "MSE"].sum() / weekly.MSE.sum(),
        )
        for metric in cols:
            table = pd.DataFrame(
                {
                    label: results[mask].groupby("model")[metric].mean()
                    for label, mask in groups.items()
                }
            ).sort_values("all")
            table.to_csv(out / f"{prefix}{metric}.csv")
            print(metric, table.round(2), sep="\n")
        print("Crossed rows", results.groupby("model").crossings.sum())
        sub = results[(results.model == "dynattn_recursive") & groups["[90%,100%)"]]
        if len(sub):
            print(
                "T233 share of recursive SSE in [90%,100%)",
                sub.loc[sub.series == "T233", "MSE"].item() / sub.MSE.sum(),
            )


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("dataset", choices=["usbirths", "covid"])
    cli.add_argument("--baseline-only", action="store_true")
    args = cli.parse_args()
    summarize(args.dataset, args.baseline_only)
