# Grid

`Interpolation_grid_maker.py` prepares the numerical interpolation data used
by the three Stan models.

## Inputs

The script reads, relative to this directory:

- `Inputs/KATRIN_inputs_KNM1-5.json`
- `Inputs/KATRIN_data_KNM1-5.json`

Both source JSON files are included in this repository.

## Run

From the repository root:

```bash
python Grid/Interpolation_grid_maker.py
```

The script can also be launched from another working directory because input
and output paths are resolved from `__file__`.

## Outputs

The main output is:

- `data_interpolation_grid.json` — input data passed to CmdStanPy.

The script also creates intermediate FSD, physical-matrix, Hermite-coefficient
and interpolator-cache files in this directory. These are generated artifacts
and are not included in the source archive. The grid generation is
computationally and memory intensive.

Run this script successfully before fitting any probabilistic model.
