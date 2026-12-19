# DynAttn

Replication code for **Beyond Attention: A Probabilistic Transformer Architecture for Time-series Analysis**

Stefano M. Iacus, Haodong Qi, Marcello Carammia and Thomas Juneau

Dynamic Attention (DynAttn) learns how the parameters of a chosen predictive distribution depend on observed history. This repository contains the experiments, statistical analyses and figure scripts for the article and its Supplementary Material.

## Find an experiment

Follow the linked instructions for the data, fit commands, evaluation and plots. Each guide starts at the repository root unless it specifies a working directory.

- [Simulation studies](simulations/README.md) · Sections 4.1–4.3 and 4.5, S7–S9 and S11. Promotions, the training-window study, parameter recovery, the stationary benchmark and ablation.
- [Non-stationary levels](nonstationary/README.md) · Sections 4.4 and S10. Fixed-origin forecasts of geometric Brownian and fractional Brownian paths.
- [Count forecasts and California](applications/README.md) · Sections 5, 6.1–6.2 and S12–S15. US births, COVID-19 deaths, cigarette sales scenarios, donor-conditioned forecasts, synthetic control and unit-level Jackknife+.
- [Conflict exceedance probabilities](conflict/README.md) · Sections 6.3 and S16. Country forecasts, historical benchmarks, monthly Brier scores and maps.

[DynAttn.py](DynAttn.py) and [dynattn_head_options.py](dynattn_head_options.py) contain shared model components. The experiment directories implement their distributional heads, training schedules and evaluation protocols. Section S17 lists the specifications. The simulation guide maps the original task names to the combined commands in this release.

## Set up

Use Python 3.11 and Git. From the repository root, create the main environment and run the short simulation tests.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
(cd simulations && python -m unittest -v test_simulations)
```

Chronos-3 requires a newer NumPy version. Create a second environment from the repository root and use its Python executable for the commands labelled `chronos` or `chronos3`.

```bash
python3.11 -m venv .venv-chronos
export CHRONOS_PYTHON="$PWD/.venv-chronos/bin/python"
"$CHRONOS_PYTHON" -m pip install -r requirements-chronos.txt
```

Set `PYTHONPATH` and `CHRONOS_PYTHON` as above in each new shell before changing directories. Keep the same working directory when switching interpreters. Run scoring in the main environment. The R scripts for California require `foreign` and `Synth`. The conflict scripts require `arrow`, `data.table`, `sf`, `ggplot2`, `patchwork` and `jsonlite`.

## Reproduction notes

The simulations generate their inputs locally. The applications guide links the public data and gives instructions for offline preparation. The country study requires the Fast Forward participant data from the organisers. Pretrained weights are downloaded on demand at the revisions specified in the code.

Use the short checks in the guides before running full experiments. A complete run includes thousands of separate fits. Some scripts default to CUDA or Apple MPS. Device choice, floating-point precision and package versions can affect numerical results. Use the same environment for paired runs. The scripts write results locally. Use the PDF outputs for manuscript figures.
