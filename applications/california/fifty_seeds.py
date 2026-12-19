"""Fit section 6.1 and generate the validation, feedback and scenario summaries."""

import json
import numpy as np
import pandas as pd
import torch

import run
from run import DEVICE
import covariates_study as study

SEEDS = (123, 456, 789, 101, 202, 303, 404, 505, 606, 707, *range(1001, 1041))
OUT = run.ROOT / "scenarios"
SCENARIOS = {
    "Baseline (no shift)": 0.0,
    "1 pre-period SD": 1.0,
    "1.5 pre-period SD": 1.5,
}
BASELINE = next(iter(SCENARIOS))


def prediction_profile(panel, origin, normalized):
    if normalized is None:
        return None
    return normalized[origin - panel.index[0], panel.columns.get_loc(study.CALIFORNIA)]


def fitted_path(panel, fit, normalized, seed, arm):
    california = panel[study.CALIFORNIA]
    result = []
    for year in range(panel.index[0] + run.CONTEXT + 1, run.ORIGIN + 1):
        history = california.loc[: year - 1].to_numpy()
        growth = np.diff(np.log(history))[None, :]
        profile = prediction_profile(panel, year - 1, normalized)
        profile = None if profile is None else profile[None, :]
        mu, sigma = run.parameters(*fit[:3], growth, DEVICE, profile)
        result.append(
            dict(
                seed=seed,
                model=arm,
                year=year,
                mean=history[-1] * np.exp(mu[0] + sigma[0] ** 2 / 2),
            )
        )
    return result


def scenario_fit(panel, profiles, history, seed, shocks, delta):
    fit, norm, _ = study.fit_covariates(panel, profiles, run.ORIGIN, seed)
    profile = prediction_profile(panel, run.ORIGIN, norm)
    fitted = fitted_path(panel, fit, norm, seed, "DynAttn")
    draws = {
        ("DynAttn", name): run.rollout(
            *fit[:3], history, shocks, delta * a, DEVICE, features=profile
        )
        for name, a in SCENARIOS.items()
    }
    with torch.inference_mode():
        g = fit[0].gates().cpu().numpy()
    gates = [
        dict(seed=seed, feature=name, gate=val, relative_to_sales=val / g[0])
        for name, val in zip(("log sales growth", *study.COVARIATES), g, strict=True)
    ]
    return draws, fitted, gates


def summarize_validation(predictions):
    frame = predictions.groupby(
        ["origin", "model", "protocol", "year", "state"], as_index=False
    )[["mean", "actual"]].mean()
    return pd.concat(
        [
            study.errors(
                frame.loc[frame.state.eq(study.CALIFORNIA)],
                ["origin", "model", "protocol"],
            ).assign(sample="California"),
            study.errors(
                frame.loc[frame.protocol.eq("rolling one-step")],
                ["origin", "model", "protocol"],
            ).assign(sample="39-state panel"),
        ],
        ignore_index=True,
    )


def summarize_post(draws, stats, control):
    panels, terminal, comparisons = [], [], []
    years = np.arange(run.ORIGIN + 1, 2001)
    for (arm, scenario), parts in draws.items():
        assert len(parts) == len(SEEDS)
        pooled = run.summaries(np.concatenate(parts), years)
        grouped = stats.loc[stats.model.eq(arm) & stats.scenario.eq(scenario)]
        ranges = grouped.groupby("year").prob_ever_below.agg(
            p_min="min", p_max="max", p_sd="std"
        )
        means_sd = grouped.groupby("year")["mean"].std()
        terminal.append(
            dict(
                model=arm,
                scenario=scenario,
                mean_2000=pooled["mean"].iloc[-1],
                sd_mean_2000=means_sd.iloc[-1],
                prob_ever=pooled.prob_ever_below.iloc[-1],
                sd_prob=ranges.p_sd.iloc[-1],
                min_prob=ranges.p_min.iloc[-1],
                max_prob=ranges.p_max.iloc[-1],
            )
        )
        panels.append(
            pooled.merge(ranges, left_on="year", right_index=True).assign(
                model=arm, scenario=scenario
            )
        )
        if scenario == BASELINE:
            discrepancy = (
                pooled["mean"].to_numpy() - control.loc[years, "synthetic"].to_numpy()
            )
            comparisons.append(
                dict(
                    model=arm,
                    mae=float(np.abs(discrepancy).mean()),
                    rmse=float(np.sqrt((discrepancy**2).mean())),
                    gap_2000=discrepancy[-1],
                )
            )
    return (
        pd.concat(panels, ignore_index=True),
        pd.DataFrame(terminal),
        pd.DataFrame(comparisons),
    )


def main():

    torch.set_num_threads(1)
    OUT.mkdir(exist_ok=True)
    panel = run.load_data()
    profiles = study.historical_profiles(panel)
    control = run.original_control(panel)
    control.to_csv(run.ROOT / "synthetic_control.csv", index_label="year")
    print(
        "Pre-intervention RMSE", np.sqrt(np.mean(control.loc[: run.ORIGIN, "gap"] ** 2))
    )
    print("Post-intervention mean gap", control.loc[run.ORIGIN + 1 :, "gap"].mean())
    history = panel[study.CALIFORNIA].loc[: run.ORIGIN].to_numpy()
    delta = -float(np.std(np.diff(np.log(history)), ddof=1))
    rng = np.random.default_rng(run.DRAW_SEED)
    rng.standard_normal((run.DRAWS, run.ORIGIN - run.VALIDATE_ORIGIN))
    shocks = rng.standard_normal((run.DRAWS, 12))
    validation = []
    by_model, fitted, gates, post_by_seed = {}, [], [], []
    years = np.arange(run.ORIGIN + 1, 2001)
    for seed in SEEDS:
        print(f"Seed {seed} ({SEEDS.index(seed) + 1}/{len(SEEDS)})", flush=True)
        validation.append(study.validation(panel, profiles, seed))
        paths, fitted_rows, gate_rows = scenario_fit(
            panel, profiles, history, seed, shocks, delta
        )
        fitted.extend(fitted_rows)
        gates.extend(gate_rows)
        for key, path in paths.items():
            model, scenario = key
            by_model.setdefault(key, []).append(path)
            post_by_seed.append(
                run.summaries(path, years).assign(
                    model=model, scenario=scenario, seed=seed
                )
            )
    summary = pd.concat(post_by_seed, ignore_index=True)
    forecasts = pd.concat(validation, ignore_index=True)
    assert forecasts.seed.nunique() == len(SEEDS)
    by_year, endpoint, distances = summarize_post(by_model, summary, control)
    tables = {
        "by_year": by_year,
        "by_seed": summary,
        "endpoints": endpoint,
        "distances": distances,
        "validation_by_seed": forecasts,
        "validation": summarize_validation(forecasts),
        "fitted": pd.DataFrame(fitted),
        "gates": pd.DataFrame(gates),
    }
    for name, df in tables.items():
        df.to_csv(OUT / f"{name}.csv", index=False)
    (OUT / "DONE.json").write_text(
        json.dumps(
            dict(
                seeds=list(SEEDS),
                draws=run.DRAWS,
                delta=delta,
                backend=DEVICE,
                projection_origin=run.ORIGIN,
                scenarios=SCENARIOS,
            ),
            indent=2,
        )
        + "\n"
    )
    # Without feedback, the same innovations and unshifted head are used at each step.
    base = by_year[by_year.scenario.eq(BASELINE)].copy()
    fixed = pd.DataFrame(
        {
            "year": years,
            **{
                name: base["mean"].to_numpy() * np.exp((years - run.ORIGIN) * delta * a)
                for name, a in SCENARIOS.items()
            },
        }
    )
    fixed.to_csv(OUT / "without_feedback.csv", index=False)
    print("No feedback", fixed.iloc[-1])
    print("Relative gates", tables["gates"].groupby("feature").relative_to_sales.mean())
    for frame in (endpoint, distances, tables["validation"]):
        print(frame.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
