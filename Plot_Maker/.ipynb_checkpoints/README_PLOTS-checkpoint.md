# Plot Maker

`plot_maker.py` loads posterior draws and the best MAP solution for one of the
three models, then generates posterior, parameter and FSD plots.

## Prerequisites

1. Run `Grid/Interpolation_grid_maker.py` to create the interpolation grid.
2. Run `Probabilistic_Model/run_models.py` for the model to be plotted, or ensure that the corresponding result files are already available in `Probabilistic_Model/Results/`.
4. Ensure the selected `MODEL_NUMBER` matches the model used for fitting.

## Run

Set `MODEL_NUMBER` near the top of `plot_maker.py` to `1`, `2` or `3`, then:

```bash
python Plot_Maker/plot_maker.py
```

The script reads:

- `Probabilistic_Model/Results/fit_Model_<n>.pkl`
- `Probabilistic_Model/Results/MAP_Model_<n>.csv`
- `Grid/Inputs/KATRIN_inputs_KNM1-5.json`

It writes figures to `Plots/Model <n>/` under this directory. Paths are based
on the script location, not the current working directory.

## Result-column compatibility

The posterior DataFrames and MAP CSV files use a unified bracket notation
for Stan vector parameters (for example, `pesos_campanas[1]` and
`sigma_intrinseco[1]`). This consistent naming convention allows
plot_maker.py to process results from all three models using the same
column-selection and plotting routines.


The FSD posterior is model-dependent:

- Models 1 and 2 use posterior samples of the four means, widths and weights.
- Model 3 uses the fixed FSD component values and the posterior `sig_c1`
  samples for the first component width.

The script raises an informative error if the expected MAP FSD vectors are
missing or incomplete.
