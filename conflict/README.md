# Monthly conflict exceedance probabilities

These scripts reproduce the country experiments in Section 6.3 and
Supplementary Sections S16–S17. The forecast origin is July 2024. The
evaluation covers August 2024 through July 2025, with a common set of
191 countries and twelve observations per country.

Follow the [quick start](../README.md#quick-start), then run the following
from the repository root. Run all remaining commands from inside `conflict/`.
Generated files go under the selected work directory, which defaults to `work/`.

```bash
cd conflict
```

## Inputs

Obtain the **updated country-month release through July 2025** from the
[Fast Forward Emerging Threats competition](https://www.canada.ca/en/department-national-defence/programs/defence-ideas/element/contests/challenge/fast-foward-emerging-threats.html)
or the [VIEWS competition team](https://viewsforecasting.org/research/fast-forward-forecasting-global-emerging-threats/).
The participant release is an external input. If you do not have the archive,
request it from the organizers. The scripts use the following paths under
the extracted data root.

- `cm_level_data/updated_cm_data/updated_cm*.parquet` contains 36 annual files
  from 1990 through July 2025.
- `identifier_data/MatchingTable_VIEWS_Country_IDs.csv` maps historical identifiers.
- `identifier_data/cshapes_0.6/cshapes.shp` and its companion files supply
  the map boundaries. The plots use the 2016 boundaries from CShapes 0.6.

Use R with `arrow`, `data.table`, `sf`, `ggplot2`, `patchwork` and `jsonlite`.
The main uv project includes the Python dependencies for preparation,
local training, TimesFM, Timestral and scoring. Run Chronos in the separate
uv project as shown below. Both projects pin pandas 2.3.3 for consistent
split hashes.

The three frozen model checkpoints are fetched on first use and cached by
Hugging Face Hub. The repository IDs and pinned revisions are recorded in
`REFERENCES` in `covariate_models.py`. Set `HF_HOME` to select the cache.

## Prepare and check the sample

```bash
export DATA_ROOT=/path/to/extracted/data
Rscript prepare.R "$DATA_ROOT" work
uv run --locked python aligned_dynattn.py --smoke --device cpu
uv run --locked python family_aligned.py --family nb --smoke --device cpu
uv run --locked python family_aligned.py --family poisson --smoke --device cpu
```

The R step harmonizes country identifiers, sums the three fatality
categories, and creates the monthly records. For transition months we
retain the last occurrence in the harmonized panel. The Python step
checks the country, month and count arrays against their SHA-256 digest.
Training targets are reconstructed after truncation to July 2024.
Every forecast carries the hash of the input frame for that country.

The smoke runs use one country, the final two updates and one epoch.
They write to `work/smoke/`, which the scoring code ignores.

## Fit all eight models

The full fits default to CUDA. The same commands accept `--device cpu`.
Full CPU runs can be very slow. Use `--block 10 --task 0` for the
first ten countries, then tasks 1 through 19 for the remaining blocks.
Each model skips completed country files on restart. Use a fresh work
directory when changing code or the software environment.

```bash
uv run --locked python aligned_dynattn.py
uv run --locked python family_aligned.py --family nb
uv run --locked python family_aligned.py --family poisson
for model in tft deepar timesfm timestral; do
    uv run --locked python covariate_models.py --model "$model"
done
uv run --locked --project ../environments/chronos python covariate_models.py --model chronos
```

`compact_aligned.py` contains the country-specific DynAttn trunk and
the expanding-window training loop shared by the three count heads.
This application uses post-gate layer normalization, no recent-mean
correction and a single NB size per country. Each fit starts from seed
1337. At each update it uses 30 epochs and keeps the optimizer state.
Dropout remains active at the forecast origin. The intermediate forward
calls in the training loop preserve the dropout sequence used by the
original fitting scripts. Numerical results may vary with hardware,
mixed precision and software versions.

TFT and the three frozen models receive historical covariates.
DeepAR receives covariates lagged by twelve months so that all decoder
inputs are observed at the origin.

## Score and plot

```bash
uv run --locked python score.py
Rscript plot_country_nb_severity.R "$DATA_ROOT" work
Rscript plot_country_nb_expected_months.R "$DATA_ROOT" work
```

Scoring requires the 191 forecasts for each model and checks their
country, origin, test months and training hashes. Outputs in `work/report/` include

- `country_scores.csv` for the main table and `brier_models.csv` for the
  supplementary Brier and skill comparisons.
- `crps.csv` for decile CRPS by horizon and `summary.json` for the
  fixed-mean dispersion check, exceedance frequencies and map statistics.
- `country_nb_severity_maps.pdf` and `country_nb_expected_observed_months.pdf`
  for the two figures.

For each country the event threshold is one above the floor of its
last 36 training months' mean. The map cohort contains the 119 countries
with any positive count during training. Positive annualized totals in
the final 36 training months determine the quartile boundaries. The grey
display mask has no effect on the scores.
