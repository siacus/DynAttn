"""Unit-level Jackknife+: paired California / control refits with 37 donors."""

from contextlib import redirect_stdout
from pathlib import Path
import hashlib
import io
import json
import time

import numpy as np
import pandas as pd
import torch

import run
from fifty_seeds import SEEDS

ORIGIN = 1988
COV = {"lnincome": 1980, "age15to24": 1980, "retprice": 1980, "beer": 1984}
CA = "California"


def design(sales, raw, target):
    # Build channel-wise scaling before deleting the second held-out state.
    donors = [s for s in sales if s != target]
    assert len(donors) == 38 and (CA in donors) == (target != CA)
    growth = np.log(sales).diff().iloc[1:]
    years = growth.index.to_numpy()[4:]
    pre = years <= ORIGIN
    dg = growth[donors]
    c = dg.loc[:ORIGIN].mean().to_numpy()
    sd = np.maximum(dg.loc[:ORIGIN].std(ddof=0).to_numpy(), 1e-6)
    a = (dg.to_numpy() - c) / sd
    windows = np.stack([a[i - 4 : i + 1] for i in range(4, len(a))])

    # Only the target state's own four profiles. Freeze at the cutoff.
    profile = raw[raw.state == target].set_index("year").sort_index()
    cov = []
    for name, first in COV.items():
        s = profile[name]
        vals = [
            s.loc[first : min(int(y) - 1, ORIGIN)].mean() if y > first else np.nan
            for y in years
        ]
        cov.append(vals)
    z = np.array(cov).T
    n = np.isfinite(z[pre]).sum(0)
    center = np.divide(np.nansum(z[pre], axis=0), n, out=np.zeros(len(n)), where=n > 0)
    scale = np.sqrt(
        np.divide(
            np.nansum((z[pre] - center) ** 2, axis=0),
            n,
            out=np.zeros(len(n)),
            where=n > 0,
        )
    )
    nz = np.zeros_like(z)
    np.divide(z - center, scale, out=nz, where=np.isfinite(z) & (scale > 1e-10))
    x = np.concatenate(
        [windows, np.broadcast_to(nz[:, None, :], (len(years), 5, 4))], axis=2
    )
    y = growth.loc[years[pre], target].to_numpy()
    assert x.shape == (26, 5, 42) and len(y) == 14 and np.isfinite(x).all()
    assert np.all(nz[~pre] == nz[~pre][0])
    return years, x, y, donors


OUT = run.ROOT / "jackknife" / "dynattn"


def paired_inputs(sales, raw):
    # Each input channel has its own training-only scaling. Remove the other
    # held-out state's channel *before* training either 41-feature network.
    full = {state: design(sales, raw, state) for state in sales}
    pairs = {}
    for j in sales:
        if j == CA:
            continue
        donors = [s for s in sales if s not in (CA, j)]
        pair = []
        for target, other in ((CA, j), (j, CA)):
            years, x, y, channels = full[target]
            assert [s for s in channels if s != other] == donors
            features = np.delete(x, channels.index(other), axis=2)
            assert features.shape == (26, 5, 41) and len(donors) == 37
            pair.append((features, y))
        np.testing.assert_array_equal(pair[0][0][:, :, :37], pair[1][0][:, :, :37])
        pairs[j] = (donors, pair)
    np.testing.assert_array_equal(years, np.arange(1975, 2001))
    assert len(pairs) == 38
    return pairs


def predict(features, target, seed):
    with redirect_stdout(io.StringIO()):
        model, tc, ts, _ = run.fit_windows(
            features[:14], target, ORIGIN, run.DEVICE, seed
        )
    with torch.inference_mode():
        out, _ = model(torch.tensor(features, dtype=torch.float32, device=run.DEVICE))
        params = np.array(
            [
                tc + ts * out["mu"].flatten().cpu().numpy().astype(float),
                ts * out["sigma"].flatten().cpu().numpy().astype(float),
            ]
        )
    assert (
        params.shape == (2, 26) and np.isfinite(params).all() and (params[1] > 0).all()
    )
    return params


def main():
    torch.set_num_threads(1)
    assert len(set(SEEDS)) == 50
    raw = pd.read_stata(run.ROOT / "smoking.dta")
    raw["year"] = raw.year.astype(int)
    pairs = paired_inputs(run.load_data(), raw)
    OUT.mkdir(parents=True, exist_ok=True)
    files = [
        Path(__file__),
        run.ROOT / "smoking.dta",
        run.ROOT / "run.py",
        Path(run.core.__file__),
    ]
    manifest = dict(
        seeds=list(SEEDS),
        states=list(pairs),
        profiles=COV,
        origin=ORIGIN,
        donors={j: d for j, (d, _) in pairs.items()},
        device=run.DEVICE,
        torch=str(torch.__version__),
        array_axes=["held_out", "CA_or_control", "mu_or_sigma", "year"],
        years=list(range(1975, 2001)),
        sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
    )
    design_path = OUT / "design.json"
    if design_path.exists():
        assert json.loads(design_path.read_text()) == manifest
    else:
        design_path.write_text(json.dumps(manifest, indent=2))
    start = time.monotonic()
    for i, seed in enumerate(SEEDS):
        dest = OUT / f"seed_{seed}.npy"
        if dest.exists():
            assert np.load(dest).shape == (38, 2, 2, 26)
            continue
        results = []
        for j, (_, (ca, ctrl)) in pairs.items():
            california = predict(*ca, seed)
            control = predict(*ctrl, seed)
            results.append([california, control])
        data = np.array(results)
        assert (
            data.shape == (38, 2, 2, 26)
            and np.isfinite(data).all()
            and (data[:, :, 1] > 0).all()
        )
        tmp = OUT / f"tmp_{seed}.npy"
        np.save(tmp, data)
        tmp.replace(dest)
        print(
            f"Seed {i + 1}/50 complete for all 38 pairs in {time.monotonic() - start:.1f} s",
            flush=True,
        )


if __name__ == "__main__":
    main()
