"""Score all twelve methods on exactly the same 100 paths per H."""

from pathlib import Path
import hashlib
import sys

import numpy as np
import pandas as pd
from scipy.special import ndtri

OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT.parent / "simulations"))
from scoring import score_quantiles, LEVELS

Z = ndtri(LEVELS)
FOUNDATION = {
    "chronos": "Chronos-3 Tiny",
    "timesfm": "TimesFM 3.0",
    "timestral": "Timestral 209M",
}
LOCAL = {"tft": "TFT", "deepar": "DeepAR"}
DYN = {"direct": ("DynAttn-D", 50), "recursive": ("DynAttn-R", 79)}
METHODS = [(m, 0) for m in FOUNDATION.values()] + [("AR(1)", 0)]
METHODS += [(m, b) for m in LOCAL.values() for b in (64, 8)] + [
    (m, 64) for m, _ in DYN.values()
]

METHODS += [(m, 8) for m, _ in DYN.values()]
assert len(set(METHODS)) == 12


def autoregressive(history):
    """OLS with intercept, 109 consecutive pairs, unrestricted Gaussian AR(1)."""
    design = np.column_stack((np.ones(109), history[:-1]))
    a, phi = np.linalg.lstsq(design, history[1:], rcond=None)[0]
    sd = np.sqrt(np.mean((history[1:] - design @ [a, phi]) ** 2))
    t = np.arange(30)
    mu = a * np.cumsum(phi**t) + history[-1] * phi ** (t + 1)
    sigma = sd * np.sqrt(np.cumsum(phi ** (2 * t)))
    return mu[:, None] + sigma[:, None] * Z, mu


def forecasts(root, j, train):
    tag = f"h{j}"
    checks = [hashlib.sha256(row.tobytes()).hexdigest() for row in train]
    for i, row in enumerate(train, 1):
        q, mean = autoregressive(row)
        yield "AR(1)", 0, i, q, mean

    for short, label in FOUNDATION.items():
        path = root / "foundation" / tag / (short + ".npz")
        if not path.exists():
            continue
        with np.load(path, allow_pickle=False) as data:
            np.testing.assert_array_equal(data["context"], train.astype(np.float32))
            q = data["q"]
            assert q.shape == (100, 30, 9), path
            for i, item in enumerate(q, 1):
                yield label, 0, i, item, None

    for short, label in LOCAL.items():
        for b in (64, 8):
            folder = root / "local" / tag / f"{short}{b}"
            for path in sorted(folder.glob("[0-9][0-9][0-9].npz")):
                i = int(path.stem)
                assert 1 <= i <= 100, path
                with np.load(path, allow_pickle=False) as data:
                    assert data["sha256"] == checks[i - 1] and data["series"] == i, path
                    assert data["batch"] == b and data["H"] == j / 10, path
                    assert data["windows"] == 51 and data["training"] == 110, path
                    assert data["updates"] == 30 * ((51 + b - 1) // b), path
                    yield (
                        label,
                        b,
                        i,
                        data["q"],
                        data["mu"] if short == "deepar" else None,
                    )

    for b in (64, 8):
        folder = root / "dynattn" / tag / f"b{b}" / "lag1" / "results"
        for mode, (label, windows) in DYN.items():
            for path in sorted(folder.glob(f"gbm_[0-9][0-9][0-9]_{mode}.npz")):
                i = int(path.stem.split("_")[1])
                assert 1 <= i <= 100, path
                with np.load(path, allow_pickle=False) as data:
                    assert (
                        data["sha256"] == checks[i - 1] and data["train_size"] == 110
                    ), path
                    assert (
                        data["batch"] == b
                        and data["extra_lags"] == 1
                        and data["H"] == j / 10
                    ), path
                    assert data["epochs"] == 30 and data["n_windows"] == windows, path
                    assert data["updates"] == 30 * ((windows + b - 1) // b), path
                    assert (
                        data["center"] == train[i - 1].mean()
                        and data["scale"] == train[i - 1].std()
                    )
                    assert data["lambda_mse"] == 1
                    mu = data["mu"]
                    if mode == "recursive":
                        draws = data["draws"]
                        assert draws.shape == (30, 512) and np.isfinite(draws).all(), (
                            path
                        )
                        q = np.quantile(draws, LEVELS, axis=1).T
                    else:
                        sd = data["sd"]
                        assert sd.shape == (30,) and (sd > 0).all(), path
                        q = mu[:, None] + sd[:, None] * Z
                    yield label, b, i, q, mu


def score(j, root=OUT):
    train = np.load(root / "data" / f"h{j}" / "prefix.npy")
    test = np.load(root / "data" / f"h{j}" / "test.npy")
    assert train.shape == (100, 110) and test.shape == (100, 30)
    assert np.isfinite(train).all() and np.isfinite(test).all()
    ids = {key: set() for key in METHODS}
    rows = []
    for model, batch, series, q, mean in forecasts(root, j, train):
        seen = ids[model, batch]
        assert series not in seen and 1 <= series <= 100
        seen.add(series)
        y = test[series - 1]
        q = np.asarray(q, dtype=float)
        assert q.shape == (30, 9) and np.isfinite(q).all()
        # As in the original comparison, sort deciles for CRPS only.
        error = q[:, 4] - y
        crps, crossing = score_quantiles(y, q)
        mse_mean = np.nan
        if mean is not None:
            assert mean.shape == (30,) and np.isfinite(mean).all()
            mse_mean = np.mean((mean - y) ** 2)
        rows.append(
            dict(
                H=j / 10,
                model=model,
                batch=batch,
                series=series,
                mse=np.mean(error**2),
                mae=np.mean(abs(error)),
                crps=crps.mean(),
                mse_mean=mse_mean,
                crossings=int(crossing.sum()),
                mae1=abs(error[0]),
            )
        )
    paths = pd.DataFrame(rows)

    missing = {k: 100 - len(v) for k, v in ids.items() if len(v) != 100}
    if missing:
        raise ValueError(f"H={j / 10} has missing predictions: {missing}")
    return paths


def main():
    df = pd.concat([score(j) for j in (5, 7, 9)], ignore_index=True)
    df.to_csv(OUT / "per_path.csv", index=False)
    ranks = (
        df.groupby(["H", "model", "batch"])[["mse", "mae", "crps"]].mean().reset_index()
    )
    ranks["mse"] /= 1000
    ranks = ranks.rename(columns={"mse": "mse_thousands"}).sort_values(
        ["H", "mse_thousands"]
    )
    ranks.to_csv(OUT / "ranks.csv", index=False)
    print(ranks.round(2).to_string(index=False))
    print(
        "First-day MAE",
        df[df.model.isin(LOCAL.values())].groupby(["model", "batch"]).mae1.mean(),
    )
    idx = np.random.default_rng(20261218).integers(0, 100, (10000, 100))
    stats = []
    for h in (0.5, 0.7, 0.9):
        a = df[df.H == h].pivot(
            index="series", columns=["model", "batch"], values="mse"
        )
        for b in (64, 8):
            rec = a["DynAttn-R", b]
            peers = [("DynAttn-D", b)]
            if h == 0.9 and b == 8:
                direct = a["DynAttn-D", b]
                print(
                    "Largest path contribution to direct SSE (%)",
                    100 * direct.max() / direct.sum(),
                )
                peers.extend([(v, 0) for v in FOUNDATION.values()] + [("AR(1)", 0)])
            for peer in peers:
                diff = (rec - a[peer]).values / 1000
                lo, hi = np.quantile(diff[idx].mean(axis=1), [0.025, 0.975])
                stats.append([h, b, peer[0], int(sum(diff < 0)), diff.mean(), lo, hi])
    frame = pd.DataFrame(
        stats, columns=["H", "batch", "peer", "wins", "diff", "lo", "hi"]
    )
    frame.to_csv(OUT / "bootstrap.csv", index=False)
    print(frame.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
