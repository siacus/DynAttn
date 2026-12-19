# Non-stationary levels

Sections 4.4 and S10 compare 30-day forecasts on 100 paths for each Hurst exponent (0.5, 0.7 and 0.9). All methods see the same 110 levels at the same forecast origin.

## Generate and check the histories

Set up the two Python environments in the [quick start](../README.md#quick-start). From the repository root, run

```bash
cd nonstationary
uv run --locked python generate.py
uv run --locked python prepare.py
uv run --locked python dynattn/fit.py --validate
```

The initial levels are independent positive draws from a normal distribution with mean 100 and variance 1. For each replication we share the start and the underlying Gaussian draws across the three values of H. Circulant embedding generates 5,330 increments on a grid with spacing 1/2520. The level is `S0 * exp(0.58 * t + B_H(t))`, with volatility 1. Every tenth point gives the daily path, including day zero.

The program stores days 394–503 in `data/h{5,7,9}/prefix.npy` and days 504–533 in `test.npy`. Standardisation uses only the 110 retained training observations. The validation command checks the 50 direct and 79 one-step training windows on every path. The additional lag in DynAttn makes a 30-pair context span 31 levels. The reference mean uses three levels.

## Fit and forecast

These optional checks run on CPU without saving predictions.

```bash
uv run --locked python dynattn/fit.py --smoke --device cpu
uv run --locked python dynattn/batch8.py --smoke --device cpu
uv run --locked python local110.py --smoke --workers 2
```

For the full comparison run the following in the same directory. Replace `mps` with `cpu` or `cuda` if needed.

```bash
uv run --locked python dynattn/fit.py --device mps
uv run --locked python dynattn/batch8.py --device mps
uv run --locked python local110.py --workers 4
uv run --locked python foundation/predict.py timesfm
uv run --locked python foundation/predict.py timestral
uv run --locked --project ../environments/chronos python foundation/predict.py chronos
uv run --locked python score.py
```

The first two commands fit direct and recursive Gaussian DynAttn for 30 epochs at batch sizes 64 and 8. The direct decoder supplies marginal deciles. The recursive method simulates 512 paths in antithetic pairs. TFT and DeepAR use the same two batch sizes with 51 windows per fit. DeepAR simulates 4,096 paths. The three pretrained models run on CPU with frozen weights. The scoring script also fits the unrestricted AR(1) with an intercept to all 109 adjacent pairs by least squares.

## Results

The scorer checks the histories and requires all 12 forecasts per path. The three output files are

- `per_path.csv` with one row per method and path, including first-day absolute error. MSE and MAE use the median. An additional mean-based MSE is included where the mean is available.
- `ranks.csv` with average MSE in thousands, MAE and nine-decile CRPS for each H, ordered by average MSE.
- `bootstrap.csv` with paired MSE differences in thousands, win counts and 95% percentile intervals from 10,000 resamples of the 100 paths (seed 20261218).

The console also reports first-day MAE for TFT and DeepAR and the share of total squared error attributable to the largest direct DynAttn error at H = 0.9 and batch size 8.
