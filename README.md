# KATRIN data analysis

This repository contains the Python and Stan code used for the KATRIN KNM5
analysis with three probabilistic models. The workflow has three stages:

1. **Build the interpolation grid** from the experimental JSON inputs.
2. **Fit one of the three Stan models** using CmdStanPy. The posterior samples
   and MAP solution are written to `Probabilistic_Model/Results/`.
3. **Create diagnostic and posterior plots** from those results.

## Repository structure

```text
GitHub/
├── Grid/
│   ├── Inputs/
│   │   ├── KATRIN_data_KNM1-5.json
│   │   └── KATRIN_inputs_KNM1-5.json
│   └── Interpolation_grid_maker.py
├── Probabilistic_Model/
│   ├── Model_1.stan
│   ├── Model_2.stan
│   ├── Model_3.stan
│   ├── run_models.py
│   └── Results/
└── Results/
│       ├── fit_Model_1.pkl
│       ├── MAP_Model_1.csv
│       ├── fit_Model_2.pkl
│       ├── MAP_Model_2.csv
│       ├── fit_Model_3.pkl
│       └── MAP_Model_3.csv
└── Plot_Maker/
    └── plot_maker.py
```

Generated files (interpolation grids, caches, chains, and plots)
are created locally when the workflow is run. They are not included in the
source archive.

## Execution order

Run commands from the repository root (the scripts also resolve their paths
relative to their own locations, so they can be launched from another working
directory).

### 1. Build the interpolation grid

```bash
python Grid/Interpolation_grid_maker.py
```

This reads the two JSON files in `Grid/Inputs/` and creates
`Grid/data_interpolation_grid.json`, which is required by the Stan fitting
script. The grid-generation step is computationally and memory intensive.
It also writes intermediate numerical matrices and a cache in `Grid/`.

### 2. Run a probabilistic model

Open `Probabilistic_Model/run_models.py` and set:

```python
MODEL_NUMBER = 1  # choose 1, 2 or 3
```

Then run:

```bash
python Probabilistic_Model/run_models.py
```

The script compiles the selected Stan file, runs MCMC and multiple MAP
optimizations, and writes:

- `Probabilistic_Model/Results/fit_Model_<n>.pkl`
- `Probabilistic_Model/Results/MAP_Model_<n>.csv`

It also writes CmdStan chain output under
`Probabilistic_Model/chains_Model_<n>/`.

**Important:** The `Probabilistic_Model/Results/` directory already contains the posterior samples 
and MAP results obtained in our analysis. These files are included in the repository as reference 
results and can be used directly to generate the plots without running the models again.

If `run_models.py` is executed for a model whose results are already present, the existing files 
with the same names will be overwritten by the newly generated results. Make a backup of the original 
files if you want to preserve them.

### 3. Generate plots

Open `Plot_Maker/plot_maker.py`, set the same `MODEL_NUMBER`, and run:

```bash
python Plot_Maker/plot_maker.py
```

Plots are saved under `Plot_Maker/Plots/Model <n>/`.

## Results format and model-specific FSD

The posterior is stored as a pandas DataFrame pickle. MAP optimization results
are stored as a CSV with one row per converged optimization start, sorted by
descending `lp__`. The plot script reads the best row.


- **Model 1:** infers `m2_nu`; the FSD component means are represented by the
  fixed first mean and scalar parameters `mu_c2`, `mu_c3`, `mu_c4`. The
  component widths and weights are vectors.
- **Model 2:** infers `m_nu` and uses the same four-component FSD parameter
  structure as Model 1.
- **Model 3:** infers `m_nu` and `sig_c1`; the other FSD means, widths and
  weights are fixed. Its posterior FSD plot uses `sig_c1` for the first
  component width.

The three models are intentionally not forced to have identical inferred
parameters. Their saved posterior/MAP formats are made compatible with the
plotting code where the underlying parameters are shared.

## Dependencies

The scripts use Python packages including NumPy, pandas, SciPy, Matplotlib,
joblib, psutil, tqdm and CmdStanPy. CmdStan itself must also be installed and
available to CmdStanPy. Install the Python dependencies in the environment
used for the analysis; exact package versions are not pinned in this archive.

## Notes

- The generated `Grid/data_interpolation_grid.json` is not present in the
  supplied source archive; it must be generated before running the models.
- The `Probabilistic_Model/Results/` directory contains reference results 
- from our analysis and is not initially empty.
- `MODEL_NUMBER` must match between `run_models.py` and `plot_maker.py`.
- Do not commit large generated caches, matrices, chain CSVs or result files
  unless they are intentionally part of the reproducibility package.
