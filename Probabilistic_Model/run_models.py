"""Run one of the three KATRIN probabilistic models with CmdStanPy.

Run from any working directory:
    python run_models.py
Edit MODEL_NUMBER below to select the model.
"""

import os
import json
import numpy as np
import pandas as pd
import pickle
from pathlib import Path
from cmdstanpy import CmdStanModel

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT_DIR = SCRIPT_DIR.parent
RESULTS_DIR = SCRIPT_DIR / "Results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# Select the model to run: 1, 2, or 3
MODEL_NUMBER = 1
if MODEL_NUMBER not in (1, 2, 3):
    raise ValueError("MODEL_NUMBER must be 1, 2, or 3.")
    
# Sampling and optimization settings.
N_CHAINS = 4
N_WARMUP = 2000
N_SAMPLES = 3000
N_THREADS = 7
N_SEEDS = 17


# ------------------------------------------------------------
# Load the precomputed interpolation grid.
# ------------------------------------------------------------
with (ROOT_DIR / "Grid" / "data_interpolation_grid.json").open("r", encoding="utf-8") as f:
    data_interp = json.load(f)

P_patches = data_interp["P"]


# ------------------------------------------------------------
# Optional data selection used for Model 3.
# Uncomment this block only when this selection is intended.
# ------------------------------------------------------------
# if MODEL_NUMBER == 3:
#     # Keep setpoints from index 11 onwards.
#     first_setpoint = 11
#     keys_to_filter = [
#         "qU_eff",
#         "counts",
#         "time_med",
#         "relative_eff",
#         "coefs_table",
#     ]
#     for key in keys_to_filter:
#         data_interp[key] = data_interp[key][first_setpoint:]
#     data_interp["N"] = len(data_interp["qU_eff"])
#     print("Remaining setpoints:", data_interp["N"])

# ------------------------------------------------------------
# Select and compile the Stan model.
# ------------------------------------------------------------
stan_file = SCRIPT_DIR / f"Model_{MODEL_NUMBER}.stan"

for key in ["STAN_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"]:
    os.environ.pop(key, None)

print("Compilating model in Stan (C++)...")
model = CmdStanModel(
    stan_file=stan_file, 
    cpp_options={"STAN_THREADS": True} #required for reduce_sum
)
print("Compilation successful!")


# ------------------------------------------------------------
# Define the initial values for each chain.
# ------------------------------------------------------------
def generate_inits(chain_id):
    np.random.seed(12345 + chain_id)

    inits = {
        "E0_offset": np.random.normal(0.0, 1e-3),
        "A_raw": abs(np.random.normal(0.315, 0.01)),
        "B_bg": abs(np.random.normal(0.009, 1e-4, size=P_patches)).tolist(),
    }

    if MODEL_NUMBER == 1:
        inits["m2_nu"] = np.random.uniform(0.00001, 0.0001)
    else:
        inits["m_nu"] = np.random.uniform(0.00001, 0.0001)

    if MODEL_NUMBER != 3:
        inits.update({
            "pesos_campanas": [0.70, 0.13, 0.12, 0.05],
            "sigma_intrinseco": [0.45, 1.73, 2.30, 4.50],
        })
    else:
        inits["sig_c1"] = np.random.uniform(0.40, 0.50)
        
    return inits

init_values = [generate_inits(i) for i in range(N_CHAINS)]
print(f"Initial values generated for {N_CHAINS} chains.")


# ------------------------------------------------------------
# Run MCMC sampling.
# ------------------------------------------------------------
output_dir = SCRIPT_DIR / f"chains_Model_{MODEL_NUMBER}"
os.makedirs(output_dir, exist_ok=True)

fit = model.sample(
    data=data_interp,
    inits=init_values,
    seed=12345,
    chains=N_CHAINS,
    parallel_chains=N_CHAINS,
    threads_per_chain=N_THREADS,
    iter_warmup=N_WARMUP,
    iter_sampling=N_SAMPLES,
    adapt_delta=0.97,
    max_treedepth=12,
    output_dir=output_dir,
    show_progress=True,
)

# Save posterior samples as a pandas DataFrame.
df_fit = fit.draws_pd()
df_fit.to_pickle(RESULTS_DIR / f"fit_Model_{MODEL_NUMBER}.pkl")
print("Posterior samples saved.")

# ------------------------------------------------------------
# Run MAP optimization from multiple randomized initial values.
# ------------------------------------------------------------
init_values = [generate_inits(i) for i in range(N_SEEDS)]
solutions = []

for seed in range(1, N_SEEDS + 1):
    print("Optimizing start", seed)
    try:
        opt = model.optimize(
            data=data_interp,
            seed=seed,
            inits=init_values[seed - 1],
            algorithm="LBFGS",
            jacobian=False,
            iter=10_000,
            show_console=True,
            refresh=100,
            require_converged=True,
        )
        solutions.append({"seed": seed, **opt.optimized_params_dict})
    except RuntimeError as exc:
        print(f"Start {seed} failed: {exc}")

if not solutions:
    raise RuntimeError("No optimization run converged.")

# Sort all converged solutions by their log posterior density.
df_MAP = pd.DataFrame(solutions)
df_MAP = df_MAP.sort_values("lp__", ascending=False).reset_index(drop=True)
df_MAP.to_csv(RESULTS_DIR / f"MAP_Model_{MODEL_NUMBER}.csv", index=False)

display(df_MAP)
print("Best log posterior:", df_MAP.loc[0, "lp__"])
print(f"MAP results saved to MAP_Model_{MODEL_NUMBER}.csv")

