# Probabilistic models

This directory contains three Stan models and the Python driver that fits them.

## Files

- `Model_1.stan` — model parameterized directly by squared neutrino mass
  `m2_nu`.
- `Model_2.stan` — model parameterized by neutrino mass `m_nu`.
- `Model_3.stan` — model parameterized by `m_nu`, with fixed FSD component
  means/weights and widths except for `sig_c1`.
- `run_models.py` — selects, compiles and runs one model using CmdStanPy.

## Prerequisite

Generate `Grid/data_interpolation_grid.json` first by running
`Grid/Interpolation_grid_maker.py` from the repository root.

Python dependencies include NumPy, pandas and CmdStanPy. A working CmdStan
installation is required. The Stan models use `reduce_sum`, so the driver
enables Stan threading.

## Run

Set `MODEL_NUMBER` near the top of `run_models.py` to `1`, `2` or `3`, then:

```bash
python Probabilistic_Model/run_models.py
```

The script resolves the grid, Stan source, chain and results paths relative to
its own location. It saves:

- `Results/fit_Model_<n>.pkl` — posterior draws as a pandas DataFrame.
- `Results/MAP_Model_<n>.csv` — converged MAP solutions, sorted by `lp__`.
- `chains_Model_<n>/` — CmdStan chain output.

**Important:** The `Results/` directory already contains the posterior samples 
and MAP solutions obtained in our analysis. These files can be used directly to 
generate the plots without running the fitting script again.

Running the script for a model whose results are already present will overwrite the 
corresponding .pkl and .csv files. Back up the existing results before running the 
script if you want to preserve them.

The initial values are model-aware: Model 1 receives `m2_nu`; Models 2 and 3
receive `m_nu`; Model 3 additionally receives `sig_c1`.

## FSD parameterization

Models 1 and 2 infer four component weights and intrinsic widths, while
component 1's mean is fixed at 1.7 eV and the other means are scalar parameters.
Model 3 fixes the four means, weights and the last three widths, inferring only
the first width `sig_c1`. The plotting script handles this distinction.
