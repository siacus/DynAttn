# Simulation studies

This directory reproduces Promotions, the training-window study and parameter recovery, the stationary one-step benchmark, and the ablation in Section 4 and its supplement. The non-stationary simulations have separate [instructions](../nonstationary/).

Follow the [quick start](../README.md#quick-start) first. Run these commands in Bash from the repository root. Stay in the simulations directory for the remaining commands.

```bash
cd simulations
uv run --locked python -m unittest -v test_simulations
uv run --locked python simulations.py grid --task 0 --device cpu --smoke
uv run --locked python benchmark.py --task 0 --device cpu --smoke
```

The tests cover all eight likelihoods, the direct Gaussian decoder, the NB diagnostic, pairing of Gaussian innovations, the count process, calendar alignment and point-mass CRPS. The smoke commands select the first series or a short Promotions example and write to `smoke/`. To test the native implementations as well, run `uv run --locked python baselines.py deepar --smoke --device cpu` and `uv run --locked python baselines.py tft --smoke --device cpu`.

## Data and dependencies

All series are generated locally. `paired_data.py` contains the data seeds, sampling laws and paired innovations. `promotion_data.py` reproduces the synthetic TimesFM Promotions example with seed 42. The first 2,048 observations are training data.

DynAttn uses PyTorch, NumPy, pandas, SciPy and mpmath. Plotting uses Matplotlib. The native DeepAR and TFT runners require PyTorch Forecasting. The main uv environment includes these packages, TimesFM, Timestral and Hugging Face Hub. Chronos uses its own uv project and shares the same results directory. `foundations.py` pins the revisions of `google/timesfm-3.0-pytorch`, `mistralai/Timestral-209M` and `amazon/chronos-3-tiny`. The first call downloads the specified checkpoints into the Hugging Face cache. For systems with a populated cache, set `HF_HUB_OFFLINE=1`.

To reproduce the parameter counts, run

```bash
uv run --locked python parameter_counts.py local
uv run --locked python parameter_counts.py timesfm
uv run --locked python parameter_counts.py timestral
uv run --locked --project ../environments/chronos python parameter_counts.py chronos3
```

Each shared tensor is counted once. The command for the fitted models includes the direct Gaussian model with one additional lag used in the non-stationary experiments.

## Promotions

The 80 DynAttn tasks cover ten fitting seeds, four heads and two calendar settings. Each task fits the fixed period of 40π and a period estimated from the training data. The fixed-origin point paths feed conditional medians back into the context. The predictive quantiles use 1,000 simulated paths. The rolling forecasts use the observed past.

```bash
for task in {0..79}; do
    uv run --locked python benchmark.py --task "$task"
done
for task in {0..19}; do
    uv run --locked python promotion_baselines.py deepar --task "$task"
    uv run --locked python promotion_baselines.py tft --task "$task"
done
for model in timesfm timestral; do
    uv run --locked python promotion_baselines.py "$model"
done
uv run --locked --project ../environments/chronos python promotion_baselines.py chronos3
uv run --locked python report.py promotions
```

DeepAR uses one fit for both protocols. TFT fits each horizon separately. The pretrained models run once per setting. The report writes `promotions.csv`, `promotions_by_seed.csv`, the complete trajectory, the score panels and the seed-123 forecast panels.

## Window study, recovery and ablation

Supplementary Section S17 lists `simulations_grid.py grid` for the i.i.d. runs and `simulations.py grid` for the state-dependent runs. Here both use `simulations.py grid`. Tasks 0–7 are i.i.d. and 8–15 are state-dependent. Within each set, the order is Gaussian, Student, VG, NIG, Beta, Poisson, NB and ZINB. The two ablation commands in S17, `simulations.py ablation` and `replay.py`, are likewise combined in `simulations.py ablation`.

```bash
for task in {0..15}; do
    uv run --locked python simulations.py grid --task "$task"
    uv run --locked python simulations.py ablation --task "$task"
done
uv run --locked python report.py grid
uv run --locked python report.py ablation
```

The grid uses 32, 64, 128 and 256 overlapping training windows. Each ablation uses 256 windows. Use the same software and device type for both experiments. The ablation report checks that the fitted means with the gate and mean correction active at λ = 1 reproduce those in the grid. All comparisons use targets 763 through 3,256 inclusive.

- `grid.csv` gives predictive-mean MSE and MAE, forward KL and nine-decile CRPS. KL is analytical for Gaussian, Beta and Poisson. Other families use the average observed log ratio.
- `recovery.csv` gives pooled parameter RMSE. The Gaussian and NB diagnostics hold the fitted mean fixed when changing the scale or size. The NB comparison sums over the count support.
- `ablation.csv` and `ablation_paired.csv` give the MSE levels, within-design contrasts and between-design interactions. The mean-correction comparison is at λ = 10. The gate comparison is at λ = 0.
- The reports also draw the window curves, the relative RMSE figure and the ablation panels.

## Stationary one-step benchmark

Each group of five consecutive tasks covers one family in the order above. Each task evaluates ten trajectories. The first ten per family reuse the first 1,500 observations of the state-dependent window series. The last 300 observations are the common rolling targets.

```bash
for task in {0..39}; do
    uv run --locked python simulations.py benchmark --task "$task"
    for model in deepar tft timesfm timestral; do
        uv run --locked python baselines.py "$model" --task "$task"
    done
    uv run --locked --project ../environments/chronos python baselines.py chronos3 --task "$task"
done
uv run --locked python report.py benchmark
```

`benchmark.csv` and `benchmark_paired.csv` report scores and paired differences, competitor minus DynAttn. MAE uses each reported median. Quantile sorting applies to CRPS. Mean MSE uses the predictive mean for DynAttn and DeepAR and an integral of 103 quantiles for Chronos. The benchmark KL column uses observed log ratios. The extra analytical comparison is for Gaussian forecasts. The benchmark and grid reports each generate the corresponding AR(1) and oracle comparisons. CSV files retain the original units, including for Beta.

## Execution

The loops are serial examples. Distinct task indices can run independently. Keep the same result root when switching environments. Full runs write under `results/` and `report.py` writes CSV, PDF and PNG files in `results/report/`. Use `--output PATH` on fit commands and `--root PATH` on reports to change this directory. Completed fits are skipped on restart. Run each report after all its inputs are present. The ablation report also reads the 256-window grid fits.

By default, the stationary runs use CUDA except for Chronos on Apple MPS. Promotions uses CUDA for DynAttn, MPS for Chronos and CPU for the other forecasters. Use `--device cpu` on `simulations.py`, `benchmark.py` or `baselines.py`, and `--chronos-device cpu` on `promotion_baselines.py` to run on CPU. Changing the device or package versions can change the numerical results.
