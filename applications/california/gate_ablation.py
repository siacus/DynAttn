"""Frozen donor-conditioned DynAttn with pre-only demographic profiles."""

import numpy as np
import pandas as pd
import torch
import run
from fifty_seeds import SEEDS

ROOT = run.ROOT / "donors"
CA = "California"
COV = {"lnincome": 1980, "age15to24": 1980, "retprice": 1980, "beer": 1984}


def fit(sales, raw, target, origin, seed):
    dest = ROOT / f"fits/{origin}/{target.replace(' ', '_')}/{seed}.csv"
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        return pd.read_csv(dest)
    donors = [s for s in sales if s not in {target, CA}]
    growth = np.log(sales).diff().iloc[1:]
    years = growth.index.to_numpy()[4:]
    dg = growth[donors]
    c = dg.loc[:origin].mean().to_numpy()
    sd = np.maximum(dg.loc[:origin].std(ddof=0).to_numpy(), 1e-6)
    a = (dg.to_numpy() - c) / sd
    windows = np.stack([a[i - 4 : i + 1] for i in range(4, len(a))])
    # Historical predictor averages; each window uses the profile available at t-1.
    # All post profiles frozen at the fitting origin.
    cov = []
    names = []
    for name, first in COV.items():
        s = raw[raw.state == target].set_index("year")[name].sort_index()
        vals = [
            s.loc[first : min(int(y) - 1, origin)].mean()
            if min(int(y) - 1, origin) >= first
            else np.nan
            for y in years
        ]
        cov.append(vals)
        names.append(target + ":" + name)
    z = np.array(cov).T
    mask = years <= origin
    observed = np.isfinite(z[mask])
    n = observed.sum(0)
    center = np.divide(np.nansum(z[mask], axis=0), n, out=np.zeros(len(n)), where=n > 0)
    scale = np.sqrt(
        np.divide(
            np.nansum((z[mask] - center) ** 2, axis=0),
            n,
            out=np.zeros(len(n)),
            where=n > 0,
        )
    )
    nz = np.zeros_like(z)
    np.divide(z - center, scale, out=nz, where=np.isfinite(z) & (scale > 1e-10))
    x = np.concatenate(
        [windows, np.broadcast_to(nz[:, None, :], (len(years), 5, nz.shape[1]))], axis=2
    )
    model, tc, ts, _ = run.fit_windows(
        x[mask], growth.loc[years[mask], target].to_numpy(), origin, run.DEVICE, seed
    )
    with torch.inference_mode():
        out, _ = model(torch.tensor(x, dtype=torch.float32, device=run.DEVICE))
        mu = tc + ts * out["mu"].flatten().cpu().numpy().astype(float)
        sigma = ts * out["sigma"].flatten().cpu().numpy().astype(float)
    assert np.isfinite(mu).all() and np.isfinite(sigma).all() and (sigma > 0).all()
    frame = pd.DataFrame(
        dict(
            year=years,
            mu=mu,
            sigma=sigma,
            actual_growth=growth.loc[years, target].to_numpy(),
            seed=seed,
            target=target,
            origin=origin,
        )
    )
    frame.to_csv(dest, index=False)
    if target == CA:
        p = ROOT / f"models/{origin}/{seed}"
        p.mkdir(parents=True, exist_ok=True)
        torch.save(
            dict(
                state_dict=model.state_dict(),
                donors=donors,
                covariate_names=names,
                input_center=c,
                input_scale=sd,
                covariate_center=center,
                covariate_scale=scale,
                target_center=tc,
                target_scale=ts,
            ),
            p / "model.pt",
        )
        pd.DataFrame(
            dict(feature=donors + names, gate=model.gates().detach().cpu().numpy())
        ).to_csv(p / "gates.csv", index=False)
    return frame


if __name__ == "__main__":
    torch.set_num_threads(1)
    sales = run.load_data()
    raw = pd.read_stata(run.ROOT / "smoking.dta")
    raw["year"] = raw.year.astype(int)
    for origin, seeds in [(1988, SEEDS), (1984, SEEDS[:10])]:
        for seed in seeds:
            fit(sales, raw, CA, origin, seed)
