# DynAttn

Replication code for **[Beyond Attention: A Probabilistic Transformer Architecture for Time-series Analysis](https://arxiv.org/abs/2512.21435)**

Stefano M. Iacus, Haodong Qi, Marcello Carammia and Thomas Juneau

Dynamic Attention (DynAttn) learns how the parameters of a chosen predictive distribution depend on observed history. This repository contains the experiments, statistical analyses and figure scripts for the article and its Supplementary Material.

[Install uv and run the quick checks](#quick-start) · [Cite the paper](#citation)

## Find an experiment

Follow the linked instructions for the data, fit commands, evaluation and plots. Each guide starts at the repository root unless it specifies a working directory.

- [Simulation studies](simulations/README.md) · Sections 4.1–4.3 and 4.5, S7–S9 and S11. Promotions, the training-window study, parameter recovery, the stationary benchmark and ablation.
- [Non-stationary levels](nonstationary/README.md) · Sections 4.4 and S10. Fixed-origin forecasts of geometric Brownian and fractional Brownian paths.
- [Count forecasts and California](applications/README.md) · Sections 5, 6.1–6.2 and S12–S15. US births, COVID-19 deaths, cigarette sales scenarios, donor-conditioned forecasts, synthetic control and unit-level Jackknife+.
- [Conflict exceedance probabilities](conflict/README.md) · Sections 6.3 and S16. Country forecasts, historical benchmarks, monthly Brier scores and maps.

[DynAttn.py](DynAttn.py) and [dynattn_head_options.py](dynattn_head_options.py) contain shared model components. The experiment directories implement their distributional heads, training schedules and evaluation protocols. Section S17 lists the specifications. The simulation guide maps the original task names to the combined commands in this release.

## Quick start

### 1. Install uv

Install [Git](https://git-scm.com/downloads) and [uv](https://docs.astral.sh/uv/getting-started/installation/). The commands below install uv. Choose the one for your system.

**macOS or Linux** — run this in a terminal.

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

On macOS with Homebrew, you can use `brew install uv` instead.

**Windows** — run this in PowerShell with WinGet.

```powershell
winget install --id=astral-sh.uv -e
```

Reopen the terminal so it picks up the new commands. Check the installation and let uv install Python 3.11 if you do not already have it.

```sh
git --version
uv --version
uv python install 3.11
```

For manual downloads, other operating systems and PATH troubleshooting, see the [official uv installation guide](https://docs.astral.sh/uv/getting-started/installation/). The loops in the experiment guides use Bash syntax. On Windows, use Git Bash for those examples.

### 2. Get the code and run the CPU checks

```sh
git clone https://github.com/siacus/DynAttn.git
cd DynAttn
uv sync --locked
uv run --locked python -m unittest discover -s simulations -v
```

The last command runs seven tests on generated data. It requires no model weights, external datasets or GPU. A successful run ends with `OK`. To try one small training task, run

```sh
uv run --locked --directory simulations python simulations.py grid --task 0 --device cpu --smoke
```

### 3. Set up Chronos-3 if needed

The main environment uses NumPy 1.26.4. Chronos-3 requires NumPy 2 and a different version of Hugging Face Hub. To run this comparator, create its environment from the repository root and check the imports.

```sh
uv sync --locked --project environments/chronos
uv run --locked --project environments/chronos python -c "from chronos import Chronos3Pipeline; import DynAttn"
```

Both environments install the shared DynAttn modules from this checkout. Run commands with `uv run --locked` from the directory indicated in each guide. No manual activation or `PYTHONPATH` setting is needed. The Chronos commands use `--project` to select the second environment while keeping the experiment's working directory. Run all scoring commands in the main environment.

### Additional R dependencies

The California synthetic-control scripts require R with `foreign` and `Synth`. The conflict scripts require R with `arrow`, `data.table`, `sf`, `ggplot2`, `patchwork` and `jsonlite`. Install these separately if running the corresponding analyses.

## Reproduction notes

The simulations generate their inputs locally. The applications guide links the public data and gives instructions for offline preparation. The country study requires the Fast Forward participant data from the organisers. Pretrained weights are downloaded on demand at the revisions specified in the code.

Use the short checks in the guides before running full experiments. A complete run includes thousands of separate fits. Some scripts default to CUDA or Apple MPS. Device choice, floating-point precision and package versions can affect numerical results. Use the same environment for paired runs. The scripts write results locally. Use the PDF outputs for manuscript figures.

## Citation

If you use DynAttn or the replication code in your research, please cite the following paper.

```bibtex
@article{iacus2026beyond,
  author  = {Iacus, Stefano M. and Qi, Haodong and Carammia, Marcello and Juneau, Thomas},
  title   = {{Beyond Attention: A Probabilistic Transformer Architecture for Time-series Analysis}},
  journal = {arXiv preprint arXiv:2512.21435},
  year    = {2026},
  doi     = {10.48550/arXiv.2512.21435},
  url     = {https://arxiv.org/abs/2512.21435}
}
```
