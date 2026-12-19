"""Jackknife+ for California's 1989–2000 average effect (Liu & Xu, 2026)."""

from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "jackknife"
FULL_FIT = ROOT / "donors"
CA = "California"
N = 39
POST = np.arange(1989, 2001)


def sales_panel():
    raw = pd.read_stata(ROOT / "smoking.dta")
    raw.year = raw.year.astype(int)
    sales = raw.pivot(index="year", columns="state", values="cigsale").astype(float)
    assert sales.shape == (31, N) and np.isfinite(sales).all().all()
    return sales


def full_estimates(sales):
    dyn = pd.read_csv(FULL_FIT / "effects_independent.csv").set_index("year")
    synth = pd.read_csv(FULL_FIT / "scm_1988_California.csv").set_index("year")
    estimates = {}
    for label, frame, key in [
        ("DynAttn", dyn, "counterfactual"),
        ("SCM", synth, "mean"),
    ]:
        np.testing.assert_allclose(sales.loc[POST, CA], frame.loc[POST, "actual"])
        estimates[label] = float((sales.loc[POST, CA] - frame.loc[POST, key]).mean())
    return estimates


def dyn_folds(folder, sales, nseeds=50, save=True):
    info = json.loads((folder / "design.json").read_text())
    states = info["states"]
    assert len(states) == 38 and set(states) == set(sales) - {CA}
    assert len(info["seeds"]) == len(set(info["seeds"])) == 50
    assert info["years"] == list(range(1975, 2001))
    assert info["origin"] == 1988
    for state in states:
        assert set(info["donors"][state]) == set(sales) - {CA, state}
    a = np.stack([np.load(folder / f"seed_{s}.npy") for s in info["seeds"][:nseeds]])
    assert a.shape == (nseeds, 38, 2, 2, 26)
    assert np.isfinite(a).all() and (a[:, :, :, 1, :] > 0).all()
    # Calculate the expected path *within* each trained model, then average
    # over seeds. Each path starts at its own state's actual 1988 level.
    log_increment = a[:, :, :, 0, 14:] + 0.5 * a[:, :, :, 1, 14:] ** 2
    ids = np.array([[CA, s] for s in states]).reshape(-1)
    anchors = sales.loc[1988, list(ids)].to_numpy().reshape(38, 2)
    paths = anchors[None, :, :, None] * np.exp(np.cumsum(log_increment, axis=-1))
    fitted = paths.mean(axis=0)
    actual = sales.loc[POST, list(ids)].to_numpy().T.reshape(38, 2, 12)
    signed = actual - fitted
    assert np.isfinite(signed).all()
    if save:
        assert nseeds == 50
        pd.DataFrame(
            dict(
                held_out=np.repeat(states, 24),
                target=np.repeat(ids, 12),
                year=np.tile(POST, 76),
                actual=actual.ravel(),
                prediction=fitted.ravel(),
                gap=signed.ravel(),
            )
        ).to_csv(folder / "annual.csv", index=False)
    return pd.DataFrame(
        dict(
            held_out=states,
            ca_gap=signed[:, 0, :].mean(axis=1),
            control_gap=signed[:, 1, :].mean(axis=1),
        )
    )


def scm_folds(sales):
    folder = OUT / "scm"
    frame = pd.read_csv(folder / "folds.csv").set_index("held_out")
    weights = pd.read_csv(folder / "weights.csv")
    assert len(frame) == 38 and set(frame.index) == set(sales) - {CA}
    for state in frame.index:
        for target, col in [(CA, "ca_gap"), (state, "control_gap")]:
            w = weights[(weights.held_out == state) & (weights.target == target)]
            assert len(w) == 37 and set(w.donor) == set(sales) - {state, CA}
            pred = sales.loc[POST, w.donor] @ w.weight.to_numpy()
            gap = (sales.loc[POST, target] - pred).mean()
            np.testing.assert_allclose(gap, frame.loc[state, col], atol=1e-8)
    return frame.reset_index()


def endpoints(frame, level):
    # Integer percentage levels, q = largest integer with (2q-1)_+ <= alpha*N.
    q = ((100 - level) * N + 100) // 200
    assert 1 <= q <= N - 1
    lo = frame.sort_values("lower").iloc[q - 1]
    hi = frame.sort_values("upper", ascending=False).iloc[q - 1]
    return dict(
        q=q,
        lower=lo.lower,
        upper=hi.upper,
        left_state=lo.held_out,
        right_state=hi.held_out,
        coverage_bound=1 - (2 * q - 1) / N,
    )


def dual_pvalue(frame, null=0.0):
    # Strict comparisons retain the interval endpoints (SM A28–A30).
    m = max(int((frame.upper < null).sum()), int((frame.lower > null).sum()))
    return min(1.0, (2 * (N - m) - 1) / N)


def evaluate(folds, label):
    f = folds.copy()
    assert len(f) == f.held_out.nunique() == N - 1
    assert np.isfinite(f[["ca_gap", "control_gap"]]).all().all()
    # The modulus must follow the time average, not precede it.
    f["radius"] = f.control_gap.abs()
    f["lower"] = f.ca_gap - f.radius
    f["upper"] = f.ca_gap + f.radius
    p = dual_pvalue(f)
    result = dict(
        method=label,
        ca_min=f.ca_gap.min(),
        ca_min_state=f.loc[f.ca_gap.idxmin(), "held_out"],
        ca_max=f.ca_gap.max(),
        ca_max_state=f.loc[f.ca_gap.idxmax(), "held_out"],
        negative_ca=int((f.ca_gap < 0).sum()),
        median_radius=f.radius.median(),
        below_zero=int((f.upper < 0).sum()),
        above_zero=int((f.lower > 0).sum()),
        include_zero=int(((f.lower <= 0) & (f.upper >= 0)).sum()),
        p_zero=p,
    )
    for level in (90, 95):
        stats = endpoints(f, level)
        result.update({f"{key}_{level}": value for key, value in stats.items()})
        for x in (
            0.0,
            stats["lower"],
            stats["upper"],
            stats["lower"] - 1e-6,
            stats["upper"] + 1e-6,
        ):
            contains = stats["lower"] <= x <= stats["upper"]
            assert contains == (dual_pvalue(f, x) > (100 - level) / 100)
    return result, f.assign(method=label)


def main():
    sales = sales_panel()
    full = full_estimates(sales)
    rows = []
    frames = []
    for label, folds in [
        ("DynAttn", dyn_folds(OUT / "dynattn", sales)),
        ("SCM", scm_folds(sales)),
    ]:
        row, data = evaluate(folds, label)
        row["full_pool_estimate"] = full[label]
        rows.append(row)
        frames.append(data)
    summary = pd.DataFrame(rows).set_index("method")
    summary.to_csv(OUT / "summary.csv")
    pd.concat(frames).to_csv(OUT / "paired_results.csv", index=False)
    print(summary.T.to_string())
    if not (OUT / "channel_check").is_dir():
        print(
            "Run jackknife_order_check.py then rerun this script for the CPU ordering check."
        )
        return
    cpu = []
    for order in ("alphabetical", "pre_sales"):
        folder = OUT / "channel_check" / order
        f = dyn_folds(folder, sales)
        row, data = evaluate(f, order)
        data.to_csv(folder / "paired_results.csv", index=False)
        cpu.append(row)
    checks = pd.DataFrame(cpu).set_index("method")
    checks.to_csv(OUT / "channel_check" / "summary.csv")
    print(checks.T.to_string())


if __name__ == "__main__":
    main()
