# Forecasts, scenarios and counterfactual predictions

These scripts cover USbirths, COVID-19 deaths and the two California
applications. The conflict risk analysis has its own directory.

## Inputs

Follow the [quick start](../README.md#quick-start) first. The main uv
environment includes `pyarrow` for COVID-19 preparation. The two synthetic-control fits
require R with `foreign` and `Synth` (version 1.1.10 in the study). Start in the repository root.

```sh
cd applications
uv run --locked python prepare.py usbirths
uv run --locked python prepare.py covid
uv run --locked python prepare.py california
```

Each command downloads a public file and verifies its SHA-256 digest.
For offline preparation add `--source /path/to/original-file`, using the
original ZIP, Arrow or Stata file as appropriate.

- [US Births, version 2](https://doi.org/10.5281/zenodo.4656049) supplies
  7,305 daily counts. The script reads `us_births_dataset.tsf` in the ZIP.
- [COVID-19 Deaths](https://doi.org/10.5281/zenodo.4656009) comes from the
  [GIFT-Eval distribution](https://huggingface.co/datasets/Salesforce/GiftEval/tree/30841734ac5cfddbd0c3bad6d09d2b6b32becbb0/covid_deaths).
  The script retains the original series identifiers T1 through T266.
- [The Synth example panel](https://github.com/j-hai/synth-stata/blob/main/s/smoking.dta)
  supplies annual cigarette sales and state predictors for 1970–2000.

## Daily count forecasts

The two baseline commands require only the prepared CSV files. The smoke
commands run a short fit on the first series and origin, writing to
`smoke_results/` separately from the reported experiments.

```sh
uv run --locked python score.py usbirths --baseline-only
uv run --locked python score.py covid --baseline-only
uv run --locked python applications.py usbirths --model dynattn_direct --smoke
uv run --locked python applications.py covid --model dynattn_recursive --smoke
```

Run each complete experiment once per method. The CPU default is portable
but full sequential training is expensive. Set `device=cuda` for a supported
CUDA environment. The Chronos commands use the separate project in
`environments/chronos` and write to the same results directory. The first
foundation-model run fetches the pinned Hugging Face weights identified in
`models.json` and `foundation.py`. The models use frozen weights.

```sh
set -e
device=cpu
for model in dynattn_direct dynattn_recursive tft deepar timesfm timestral
do
  uv run --locked python run_experiment.py --transform levels --max-windows 64 --model "$model" --device "$device"
  uv run --locked python applications.py covid --model "$model" --device "$device"
done
uv run --locked --project ../environments/chronos python run_experiment.py --transform levels --max-windows 64 --model chronos --device "$device"
uv run --locked --project ../environments/chronos python applications.py covid --model chronos --device "$device"
uv run --locked python score.py usbirths
uv run --locked python score.py covid
```

For parallel COVID runs other than Chronos, supply `--shards N --task i`
for **each** zero-based task from 0 to N−1. For example, with 32 tasks,
`--shards 32 --task 0` runs T1, T33 and every 32nd series thereafter.
Train each model on one device type throughout. Completed forecasts and
local checkpoints are reused. Start in a fresh output directory if changing
the configuration or code. Only load checkpoints produced by your own runs.

- **USbirths.** The initial 7,176 days end on 24 August 1988. At each
  of 100 origins we evaluate 30 daily levels. The NB models use a 150-day
  context, at most 64 windows per training update, and no mean correction.
  DynAttn and DeepAR freeze their weights after the initial fit. TFT refits
  at each origin. The weekly benchmark repeats the last seven daily levels.
- **COVID-19.** Each series uses 181 training observations and 30 targets
  from 21 July to 19 August 2020. The final available day is excluded.
  DynAttn models nonnegative daily increments with a ZINB head and a
  ten-day reference mean. Simulated increments are accumulated before
  computing deciles. Other models use cumulative counts. The zero shares
  use only the 180 clipped training differences. The four groups have
  61, 72, 97 and 36 series. The deterministic forecasts hold the last
  count fixed, extend the ten-day mean increment, or repeat the last seven
  increments.

`score.py` checks the origins, dates, leads and target values in every
`results/<dataset>/<series>/<model>/predictions.csv`. MSE and MAE use the
supplied median. CRPS uses nine sorted deciles, constant tails and trapezoidal
integration. For a point mass it equals absolute error. The output includes
`by_series.csv`, `usbirths.csv` for births and separate `MSE.csv`, `MAE.csv`
and `CRPS.csv` tables for COVID-19. Baseline-only files have a separate prefix.

## California cigarette sales

Continue from `applications/`. The Gaussian models default to CPU.
Set `DYNATTN_DEVICE=mps` to use Apple Silicon for the main fits. As with
the count applications, numerical results may vary with the hardware
and library versions.

### What-if scenarios

```sh
cd california
uv run --locked python fifty_seeds.py
uv run --locked python plot_scenarios.py
```

The pooled model uses pre-intervention covariates and annual log growth.
The 50 fits use the same shock draws across each set of scenarios, with
4,096 paths per fit. See `scenarios/` for the validation results, gate
summaries, scenario paths, endpoint probabilities and comparison without
feedback. The published synthetic-control weights used here are distinct
from the refitted control below.

### Donor-conditioned forecasts

```sh
uv run --locked python gate_ablation.py
Rscript causal_scm.R
uv run --locked python causal_report.py
uv run --locked python plot_diagnostics.py
uv run --locked python plot_tobacco_literature.py
```

The script name follows the supplementary index. The retained specification
uses all 38 donor sales series and **only California's** historical
covariate profiles. The 1988 fit uses 50 seeds and the 1984 holdout uses
the first ten. The R script refits synthetic control for each cutoff.
The report writes fitted parameters, conditional contrasts, validation
and serial-dependence sensitivity to `donors/`. The literature plot uses
the published estimates transcribed in its source.

### Unit-level Jackknife+

Run after the donor reports. Each of the 38 pairs omits California and
one control from the donor pool and predicts both using the same 37
remaining controls. The main DynAttn run requires 3,800 fits. The
additional channel-order check runs two sets of 3,800 fits on CPU.

```sh
uv run --locked python jackknife_dynattn.py
Rscript jackknife_scm.R
uv run --locked python jackknife_order_check.py
uv run --locked python jackknife_report.py
uv run --locked python jackknife_figures.py
```

The seed files allow the Python fits to resume. For the main results alone,
omit the channel-order check. Rerun the report after completing that check
to add the sensitivity analysis. See `jackknife/summary.csv`,
`jackknife/paired_results.csv` and `jackknife/channel_check/summary.csv`.
