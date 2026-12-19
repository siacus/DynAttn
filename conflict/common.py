"""Common I/O and alignment for the Fast Forward country forecasts."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

CUTOFF = 535
H = 12
LEVELS = np.arange(1, 10) / 10
MONTHS = np.arange(121, 548)
EXCLUDE = {
    "date",
    "month_id",
    "gleditsch_ward",
    "gledish_ward",
    "ged_sb",
    "ged_ns",
    "ged_os",
    "outcome",
}
PANEL_HASH = "4a27ce7ebe1193381442be791256403c2b0adec631574f40e9ba33f2574836eb"


def load_panel(work):
    """Read the fixed panel. Last occurrence resolves transition-month ties."""
    ids = np.sort(pd.read_csv(work / "identifiers.csv").country_id.to_numpy(dtype="<i8"))
    y = np.full((len(ids), len(MONTHS)), np.nan, dtype="<f4")
    for i, cid in enumerate(ids):
        df = pd.read_csv(country_file(work, cid), usecols=["month_id", "outcome"])
        counts = df.drop_duplicates("month_id", keep="last").set_index("month_id").outcome
        y[i] = counts.reindex(MONTHS)
    digest = hashlib.sha256(ids.tobytes() + MONTHS.astype("<i8").tobytes() + y.tobytes())
    if digest.hexdigest() != PANEL_HASH:
        raise ValueError("Unexpected country IDs, months or outcomes. Check the source vintage.")
    return ids, y


def country_file(work, cid):
    return work / "countries" / f"country_{cid:03d}.csv"


def visible_history(work, cid, counts):
    frame = pd.read_csv(country_file(work, cid))
    visible, _ = prepare_visible(frame, MONTHS, counts, CUTOFF)
    split = pd.util.hash_pandas_object(visible, index=False).to_numpy().tobytes()
    return visible, hashlib.sha256(split).hexdigest()


def features(visible):
    return [
        name
        for name in visible.select_dtypes(include="number")
        if name not in EXCLUDE and not name.startswith(("cas", "pr"))
    ]


def prepare_visible(frame, months, observed, cutoff):
    """Build one row per observed training month and recalculate calendar leads."""
    mask = (months <= cutoff) & np.isfinite(observed)
    history = pd.Series(observed[mask], index=months[mask], name="counts")
    expected_months = np.arange(history.index[0], cutoff + 1)
    np.testing.assert_array_equal(history.index.to_numpy(), expected_months)
    visible = frame.loc[frame.month_id.isin(history.index)].copy()
    source_rows = len(visible)
    actual = visible.month_id.map(history)
    # Preserve the record that matches the observed count where available.
    # With ties, keep the last record in the source ordering for those covariates.
    visible["_matches_counts"] = visible.outcome.eq(actual)
    visible = (
        visible.sort_values(["month_id", "_matches_counts"], kind="stable")
        .drop_duplicates(subset="month_id", keep="last")
        .drop(columns="_matches_counts")
        .reset_index(drop=True)
    )
    np.testing.assert_array_equal(visible.month_id.to_numpy(), expected_months)
    visible["outcome"] = history.to_numpy()
    visible = visible.assign(**{f"cas{h}": visible.outcome.shift(-h) for h in range(1, 13)})
    np.testing.assert_array_equal(
        visible.loc[visible.month_id.eq(cutoff - 12), [f"cas{h}" for h in range(1, 13)]]
        .to_numpy()
        .ravel(),
        history.to_numpy()[-12:],
    )
    # The window builder requires a finite placeholder at inference.
    # The training anchor rules exclude this row.
    visible.loc[visible.month_id.eq(cutoff), [f"cas{h}" for h in range(1, 13)]] = 0.0
    return visible, source_rows - len(visible)


def fit_parser(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--work", type=Path, default=Path("work"))
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--task", type=int, default=0, help="Zero-based country block index")
    parser.add_argument("--block", type=int, default=191, help="Countries per block")
    parser.add_argument("--smoke", action="store_true", help="Short CPU or GPU pipeline check")
    return parser


def fit_units(args, name):
    """Yield the same country sample to each model. Resume completed units."""
    ids, y = load_panel(args.work)
    if args.task < 0 or args.block < 1 or args.task * args.block >= len(ids):
        raise ValueError("Invalid country block.")
    start = args.task * args.block
    indices = [148] if args.smoke else range(start, min(start + args.block, len(ids)))
    root = args.work / ("smoke" if args.smoke else "results") / name
    root.mkdir(exist_ok=True, parents=True)
    for i in indices:
        path = root / f"{i:05d}.npz"
        if path.exists():
            continue
        visible, split = visible_history(args.work, ids[i], y[i])
        yield (
            visible,
            path,
            dict(
                id=ids[i],
                n=len(visible),
                train_end=CUTOFF,
                test_months=MONTHS[-H:],
                split_hash=split,
            ),
        )


def save_forecast(path, q, mean, **arrays):
    if (
        q.shape != (H, 9)
        or mean.shape != (H,)
        or not np.isfinite(q).all()
        or not np.isfinite(mean).all()
        or np.any(np.diff(q, axis=1) < 0)
    ):
        raise ValueError(f"Invalid forecast for {path.name}")
    temp = path.with_suffix(".tmp.npz")
    np.savez_compressed(temp, q=q, mean=mean, **arrays)
    temp.replace(path)
    print(f"{path.parent.name} country={arrays['id']} training months={arrays['n']}", flush=True)
