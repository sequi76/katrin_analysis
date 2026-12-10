from __future__ import annotations

import hashlib
import json
import os
import pickle
import signal
import threading
import time
import warnings
import gc
from pathlib import Path

import numpy as np
import pandas as pd
import psutil
from joblib import Parallel, delayed
from numpy.polynomial.legendre import leggauss
from scipy.integrate import IntegrationWarning, cumulative_trapezoid, quad
from scipy.interpolate import interp1d
from scipy.signal import fftconvolve
from scipy.special import gammainc, ndtr
from tqdm.auto import tqdm

# =============================================================================
# RAM usage monitor
# =============================================================================

def monitor_ram_gb(limit_gb) -> None:
    """Interrupt the process if total RAM usage exceeds the configured limit."""
    process = psutil.Process(os.getpid())

    while True:
        try:
            total_memory = process.memory_info().rss
            for child in process.children(recursive=True):
                total_memory += child.memory_info().rss

            memory_gb = total_memory / (1024**3)

            if memory_gb > limit_gb:
                print(
                    f"\n[WARNING] Memory usage is {memory_gb:.2f} GB. "
                    f"Configured limit: {limit_gb:.2f} GB."
                )
                os.kill(os.getpid(), signal.SIGINT)
                return

        except (psutil.NoSuchProcess, psutil.AccessDenied):
            # A child process may terminate while its memory is being checked.
            pass

        time.sleep(0.01)


RAM_LIMIT_GB = 55.0
print(f"Starting RAM monitor (limit: {RAM_LIMIT_GB:.1f} GB).")
ram_monitor_thread = threading.Thread(
    target=monitor_ram_gb,
    args=(RAM_LIMIT_GB,),
    daemon=True,
)
ram_monitor_thread.start()

# =============================================================================
# General configuration
# =============================================================================

warnings.filterwarnings("ignore", category=IntegrationWarning)

# Resolve every input/output relative to this script, not the launch directory.
GRID_DIR = Path(__file__).resolve().parent
INPUTS_PATH = GRID_DIR / "Inputs" / "KATRIN_inputs_KNM1-5.json"
DATA_PATH = GRID_DIR / "Inputs" / "KATRIN_data_KNM1-5.json"

# Experimental and physical parameters.
E_REF = 18574.0  # Reference energy [eV]
T_KNM5 = 78.85   # Temperature used for Doppler broadening [K]
M_E = 510998.95  # Electron mass [eV/c²]
Z = 2
ALPHA_FS = 1 / 137.036
THETA_MAX_RAD = np.radians(50.8)

# Output files.
FSD_OUTPUT_PATH = GRID_DIR / "FSD_KNM5.json"
INTERPOLATOR_CACHE_PREFIX = str(GRID_DIR / "interpolators_knm5_AlphaPhenomenological")
PHYSICAL_MATRIX_PATH = GRID_DIR / "physical_matrix_base_Morphing_Alpha.npy"
HERMITE_COEFFICIENTS_PATH = GRID_DIR / "coefficient_matrix_C1_Hermite_Morphing_Alpha.npy"
INTERPOLATION_DATA_PATH = GRID_DIR / "data_interpolation_grid.json"


# =============================================================================
# Load and prepare experimental data
# =============================================================================

with open(INPUTS_PATH, "r", encoding="utf-8") as file:
    inputs = json.load(file)

with open(DATA_PATH, "r", encoding="utf-8") as file:
    data = json.load(file)

campaign_data = data["Campaigns"]["KNM5"]
df_knm5 = (
    pd.DataFrame(campaign_data)
    .sort_values("Retarding_voltage", ascending=True)
    .reset_index(drop=True)
)

counts_matrix = np.vstack(df_knm5["Event_counts"].values)
relative_eff_matrix = np.vstack(df_knm5["Relative_efficiency"].values)
qU_nominal = df_knm5["Retarding_voltage"].to_numpy(dtype=float)

# Live times may be stored either per patch or once per retarding-voltage step.
live_time = df_knm5["Live_time"].iloc[0]
if isinstance(live_time, list):
    time_matrix = np.vstack(df_knm5["Live_time"].values)
else:
    n_patches_from_data = counts_matrix.shape[1]
    time_matrix = np.tile(
        df_knm5["Live_time"].to_numpy(dtype=float),
        (n_patches_from_data, 1),
    ).T

# Read retarding-voltage offsets associated with KNM5.
offset_info = inputs["ElectromagneticFields"]["RetardingVoltageOffset"]
patch_names = [
    name for name in offset_info["Elements"] if "knm5" in name
]
voltage_offsets = np.asarray(
    [
        value
        for name, value in zip(
            offset_info["Elements"],
            offset_info["Value"],
        )
        if "knm5" in name
    ],
    dtype=float,
)

# Read analyzing magnetic fields associated with KNM5.
analyzer_info = inputs["ElectromagneticFields"]["MagneticFieldAna"]
analyzer_fields = np.asarray(
    [
        value
        for name, value in zip(
            analyzer_info["Elements"],
            analyzer_info["Value"],
        )
        if "knm5" in name
    ],
    dtype=float,
)

if len(patch_names) != counts_matrix.shape[1]:
    raise ValueError(
        "The number of patches in the voltage offsets does not match "
        "the number of columns in counts_matrix."
    )

if len(analyzer_fields) != len(patch_names):
    raise ValueError(
        "The number of analyzing fields does not match "
        "the number of patches."
    )

# Store effective voltages, counts, and live times for each patch.
df_final = pd.DataFrame({"qU_nominal": qU_nominal})

for patch_index, patch_name in enumerate(patch_names):
    patch_label = (
        patch_name.replace("knm5-", "")
        .replace("patch", "patch_")
    )

    df_final[f"qU_eff_{patch_label}"] = (
        df_final["qU_nominal"] + voltage_offsets[patch_index]
    )
    df_final[f"counts_{patch_label}"] = counts_matrix[:, patch_index]
    df_final[f"time_{patch_label}"] = time_matrix[:, patch_index]

effective_voltage_columns = [
    column
    for column in df_final.columns
    if column.startswith("qU_eff_")
]
qU_eff_matrix = df_final[effective_voltage_columns].to_numpy(dtype=float)

N_STEPS = len(df_final)
N_PATCHES = len(patch_names)


# =============================================================================
# Final-state distribution (FSD)
# =============================================================================

# FSD excitation-energy grid configuration.
USE_UNIFORM_FSD_GRID = True
POINTS_PER_PEAK = [40, 20, 20, 20]
N_UNIFORM_FSD_POINTS = 100

# Doppler broadening [eV].
sigma_doppler = 0.094 * np.sqrt(T_KNM5 / 30.0)
print(f"Doppler broadening: sigma = {sigma_doppler:.4f} eV")

# FSD components: (mean [eV], intrinsic sigma [eV], weight).
fsd_peaks = [
    (1.7, 0.45, 0.70),
    (28.0, 1.73, 0.13),
    (36.0, 2.30, 0.12),
    (68.0, 4.50, 0.05),
]

if USE_UNIFORM_FSD_GRID:
    sigma_first = np.sqrt(fsd_peaks[0][1] ** 2 + sigma_doppler**2)
    sigma_last = np.sqrt(fsd_peaks[-1][1] ** 2 + sigma_doppler**2)

    v_min = max(0.0, fsd_peaks[0][0] - 4.0 * sigma_first)
    v_max = fsd_peaks[-1][0] + 4.0 * sigma_last

    V_f = np.linspace(v_min, v_max, N_UNIFORM_FSD_POINTS)
    print("FSD mode: global uniform grid.")
else:
    if len(POINTS_PER_PEAK) != len(fsd_peaks):
        raise ValueError(
            "POINTS_PER_PEAK must contain one value for each FSD peak."
        )

    fsd_grids = []
    for (mean, sigma, _weight), n_points in zip(
        fsd_peaks,
        POINTS_PER_PEAK,
    ):
        sigma_effective = np.sqrt(sigma**2 + sigma_doppler**2)
        local_min = max(0.0, mean - 4.0 * sigma_effective)
        local_max = mean + 4.0 * sigma_effective
        fsd_grids.append(np.linspace(local_min, local_max, n_points))

    V_f = np.unique(np.round(np.concatenate(fsd_grids), decimals=4))
    print("FSD mode: dynamic grid around each peak.")

# Build the discrete probability associated with each grid node.
P_f = np.zeros_like(V_f, dtype=float)

for mean, sigma, weight in fsd_peaks:
    sigma_effective = np.sqrt(sigma**2 + sigma_doppler**2)
    gaussian = np.exp(-0.5 * ((V_f - mean) / sigma_effective) ** 2)
    P_f += weight * gaussian / np.sum(gaussian)


P_f /= np.sum(P_f)

# Dirichlet prior concentration parameters.
DIRICHLET_TOTAL_CONCENTRATION = 1000.0
alpha_fsd = DIRICHLET_TOTAL_CONCENTRATION * P_f

print("=" * 60)
print(f"FSD grid nodes: {len(V_f)}")
print(f"V_f range: {V_f.min():.4f}–{V_f.max():.4f} eV")
print(f"Sum of P_f: {P_f.sum():.12f}")
print("=" * 60)

fsd_payload = {
    "N_fsd": len(V_f),
    "V_f": V_f.tolist(),
    "P_f": P_f.tolist(),
    "alpha_fsd": alpha_fsd.tolist(),
}

with open(FSD_OUTPUT_PATH, "w", encoding="utf-8") as file:
    json.dump(fsd_payload, file, indent=4)

N_FSD = len(V_f)


# =============================================================================
# Angular dependence coefficients of the detector efficiency
# =============================================================================

angular_efficiency_info = inputs["AngDepDetEff"]
angular_efficiency_coefficients = dict(
    zip(
        angular_efficiency_info["Elements"],
        angular_efficiency_info["Value"],
    )
)

c0_knm345 = angular_efficiency_coefficients["knm345-2234-c0"]
c1_knm345 = angular_efficiency_coefficients["knm345-2234-c1"]
c2_knm345 = angular_efficiency_coefficients["knm345-2234-c2"]


# =============================================================================
# Parameter grids for m_nu² and E0
# =============================================================================

N_M2_POINTS = 100
N_E0_POINTS = 100

# Non-uniform grid for m_nu².
n_m2_negative = int(N_M2_POINTS * 0.12)
n_m2_positive = int(N_M2_POINTS * 0.16)
n_m2_central = N_M2_POINTS - n_m2_negative - n_m2_positive

m2_negative_tail = np.linspace(
    -5.0, -1.0, n_m2_negative, endpoint=False
)
m2_central = np.linspace(
    -1.0, 1.5, n_m2_central, endpoint=False
)
m2_positive_tail = np.linspace(1.5, 15.0, n_m2_positive)
m_nu_sq_grid = np.concatenate(
    [m2_negative_tail, m2_central, m2_positive_tail]
)

# Non-uniform grid for E0.
E0_NOMINAL = 18574.0
n_E0_low = int(N_E0_POINTS * 0.15)
n_E0_high = int(N_E0_POINTS * 0.20)
n_E0_central = N_E0_POINTS - n_E0_low - n_E0_high

E0_low_tail = np.linspace(
    18450.0, E0_NOMINAL - 4.0, n_E0_low, endpoint=False
)
E0_central = np.linspace(
    E0_NOMINAL - 4.0,
    E0_NOMINAL + 4.0,
    n_E0_central,
    endpoint=False,
)
E0_high_tail = np.linspace(
    E0_NOMINAL + 4.0, 18585.0, n_E0_high
)
E0_grid = np.concatenate([E0_low_tail, E0_central, E0_high_tail])


# =============================================================================
# Energy-loss and scattering parameters
# =============================================================================

# Nominal optical depth.
gas_density_index = inputs["GasDensity"]["Elements"].index("knm5")
rho_d_knm5 = float(inputs["GasDensity"]["Value"][gas_density_index])

SIGMA_INELASTIC = 3.456e-22
lambda_nominal = rho_d_knm5 * SIGMA_INELASTIC

B_S = float(
    inputs["ElectromagneticFields"]["MagneticFieldSource"]["Value"]
)

energy_loss_info = inputs["EnergyLoss"]
energy_loss_parameters = dict(
    zip(energy_loss_info["Elements"], energy_loss_info["Value"])
)

# Initial Gaussian parameters, ordered as:
# means, widths, and amplitudes.
amplitudes_0 = np.asarray(
    [energy_loss_parameters[f"amp{i}"] for i in (1, 2, 3)],
    dtype=float,
)
means_0 = np.asarray(
    [energy_loss_parameters[f"pos{i}"] for i in (1, 2, 3)],
    dtype=float,
)
widths_0 = np.asarray(
    [energy_loss_parameters[f"sig{i}"] for i in (1, 2, 3)],
    dtype=float,
)
p0 = np.concatenate([means_0, widths_0, amplitudes_0])


# =============================================================================
# BED model and energy-loss distribution
# =============================================================================

T_BED = 18600.0
ME_C2_BED = 510998.95
E_ION = 15.486
B_BIND_BED = E_ION
N_ORBITAL_BED = 2.0

DIPOLE_COEFFICIENTS = np.asarray(
    [1.1262, 6.3982, -7.8055, 2.1440],
    dtype=float,
)
DIPOLE_POWERS = np.asarray([3, 4, 5, 6], dtype=int)

NI_BED = np.sum(
    DIPOLE_COEFFICIENTS / (DIPOLE_POWERS - 1)
)
RATIO_NI_N = NI_BED / N_ORBITAL_BED

t_bed = T_BED / B_BIND_BED
tp_bed = T_BED / ME_C2_BED
bp_bed = B_BIND_BED / ME_C2_BED

beta_t_sq_bed = tp_bed * (2.0 + tp_bed) / (1.0 + tp_bed) ** 2
exchange_factor_bed = (
    (1.0 + 2.0 * tp_bed) / (1.0 + tp_bed / 2.0) ** 2
)
rel_constant_bed = (
    bp_bed**2 / (1.0 + tp_bed / 2.0) ** 2
)
dipole_log_bed = (
    np.log(beta_t_sq_bed)
    - np.log1p(-beta_t_sq_bed)
    - beta_t_sq_bed
    - np.log(2.0 * bp_bed)
)

# Preserve the upper limit used in the original model.
EPS_MAX_BED = 0.5 * (T_BED + B_BIND_BED)


def validate_loss_parameters(parameters: np.ndarray) -> np.ndarray:
    """Validate the parameter vector for the Gaussian energy-loss model."""
    parameters = np.asarray(parameters, dtype=float)

    if parameters.shape != (9,):
        raise ValueError("Exactly nine parameters are required.")
    if not np.all(np.isfinite(parameters)):
        raise ValueError("Scattering parameters must be finite.")
    if np.any(parameters[3:6] <= 0):
        raise ValueError("Gaussian widths must be positive.")
    if np.any(parameters[6:9] < 0):
        raise ValueError("Gaussian amplitudes cannot be negative.")

    return parameters


p0 = validate_loss_parameters(p0)


def gaussian_sum_parametric(
    epsilon: np.ndarray | float,
    parameters: np.ndarray,
) -> np.ndarray:
    """Evaluate the sum of three parameterized Gaussian components."""
    parameters = validate_loss_parameters(parameters)
    means = parameters[:3]
    widths = parameters[3:6]
    amplitudes = parameters[6:9]
    epsilon = np.asarray(epsilon, dtype=float)

    return np.sum(
        amplitudes
        * np.exp(
            -0.5 * ((epsilon[..., None] - means) / widths) ** 2
        ),
        axis=-1,
    )


def bed_shape(epsilon: np.ndarray | float) -> np.ndarray:
    """Evaluate the BED spectral shape used for the energy-loss tail."""
    epsilon = np.asarray(epsilon, dtype=float)

    w = (epsilon - B_BIND_BED) / B_BIND_BED
    wp1 = 1.0 + w
    tmw = t_bed - w
    y = 1.0 / wp1

    dipole_distribution = np.sum(
        DIPOLE_COEFFICIENTS * y[..., None] ** DIPOLE_POWERS,
        axis=-1,
    )

    interference = (
        (RATIO_NI_N - 2.0)
        / (t_bed + 1.0)
        * (1.0 / wp1 + 1.0 / tmw)
        * exchange_factor_bed
    )
    binary = (
        (2.0 - RATIO_NI_N)
        * (1.0 / wp1**2 + 1.0 / tmw**2 + rel_constant_bed)
    )
    dipole = (
        dipole_distribution
        / (N_ORBITAL_BED * wp1)
        * dipole_log_bed
    )

    return interference + binary + dipole


H_AT_ION = float(bed_shape(E_ION))
if not np.isfinite(H_AT_ION) or H_AT_ION <= 0:
    raise ValueError("The BED value at the join point is invalid.")


# =============================================================================
# Phenomenological deformation through alpha
# =============================================================================

ALPHA_MODEL_MIN = -2.0
ALPHA_MODEL_MAX = 2.0

ALPHA_MEAN_SHIFTS = np.asarray([0.08, 0.12, 0.16])
ALPHA_WIDTH_RATES = np.asarray([0.25, 0.30, 0.35])
ALPHA_STRENGTH_RATES = np.asarray([0.20, -0.10, 0.25])
ALPHA_TAIL_RATE = 0.8
ALPHA_TAIL_SCALE = 1.2


def validate_alpha(alpha: float) -> float:
    """Validate and convert the deformation parameter alpha."""
    alpha = float(alpha)

    if not np.isfinite(alpha):
        raise ValueError("alpha must be finite.")
    if not ALPHA_MODEL_MIN <= alpha <= ALPHA_MODEL_MAX:
        raise ValueError(
            f"alpha must be in [{ALPHA_MODEL_MIN}, {ALPHA_MODEL_MAX}]."
        )

    return alpha


def loss_parameters_alpha(alpha: float) -> np.ndarray:
    """Build the Gaussian parameters for a given alpha layer."""
    alpha = validate_alpha(alpha)

    means = means_0 + alpha * ALPHA_MEAN_SHIFTS
    width_factors = np.exp(alpha * ALPHA_WIDTH_RATES)
    widths = widths_0 * width_factors
    amplitudes = (
        amplitudes_0
        / width_factors
        * np.exp(alpha * ALPHA_STRENGTH_RATES)
    )

    return validate_loss_parameters(
        np.concatenate([means, widths, amplitudes])
    )


def tail_modifier(epsilon: np.ndarray | float, alpha: float) -> np.ndarray:
    """Tail deformation factor; it equals 1 at epsilon = E_ION."""
    alpha = validate_alpha(alpha)
    epsilon = np.asarray(epsilon, dtype=float)

    return np.exp(
        ALPHA_TAIL_RATE
        * alpha
        * np.tanh(
            np.log(epsilon / E_ION) / ALPHA_TAIL_SCALE
        )
    )


def gaussian_integral(parameters: np.ndarray) -> float:
    """Analytical integral of the Gaussian components over [0, E_ION]."""
    parameters = validate_loss_parameters(parameters)
    means = parameters[:3]
    widths = parameters[3:6]
    amplitudes = parameters[6:9]

    probability = (
        ndtr((E_ION - means) / widths)
        - ndtr(-means / widths)
    )

    return float(
        np.sum(
            amplitudes
            * widths
            * np.sqrt(2.0 * np.pi)
            * probability
        )
    )


def relative_tail_integral(alpha: float) -> tuple[float, float]:
    """Integrate the deformed BED tail for a given value of alpha."""
    alpha = validate_alpha(alpha)

    def integrand_log(log_epsilon: float) -> float:
        epsilon = np.clip(
            E_ION * np.exp(log_epsilon),
            E_ION,
            EPS_MAX_BED,
        )
        return float(
            bed_shape(epsilon)
            / H_AT_ION
            * tail_modifier(epsilon, alpha)
            * epsilon
        )

    integral, error = quad(
        integrand_log,
        0.0,
        np.log(EPS_MAX_BED / E_ION),
        epsabs=1e-10,
        epsrel=1e-10,
        limit=300,
    )

    if not np.isfinite(integral) or integral <= 0:
        raise ValueError("The BED tail integral is invalid.")

    return float(integral), float(error)


# Precompute the alpha layers once.
N_ALPHA = 11
alpha_grid = np.linspace(-1, 1, N_ALPHA)
num_alpha = len(alpha_grid)

p_alpha_grid = np.asarray(
    [loss_parameters_alpha(alpha) for alpha in alpha_grid]
)
tail_integrals = np.asarray(
    [relative_tail_integral(alpha)[0] for alpha in alpha_grid]
)
gaussian_areas = np.asarray(
    [gaussian_integral(parameters) for parameters in p_alpha_grid]
)
join_amplitudes = np.asarray(
    [
        float(gaussian_sum_parametric(E_ION, parameters))
        for parameters in p_alpha_grid
    ]
)
loss_normalizations = (
    gaussian_areas + join_amplitudes * tail_integrals
)

if (
    np.any(~np.isfinite(loss_normalizations))
    or np.any(loss_normalizations <= 0)
):
    raise ValueError("Scattering normalizations are invalid.")


def density_normalized_layer(
    epsilon: np.ndarray | float,
    alpha_index: int,
) -> np.ndarray | float:
    """Evaluate the normalized energy-loss density for an alpha layer."""
    if not 0 <= alpha_index < num_alpha:
        raise IndexError("alpha index is out of range.")

    original = np.asarray(epsilon, dtype=float)
    if not np.all(np.isfinite(original)):
        raise ValueError("Energies must be finite.")

    flat = original.reshape(-1)
    result = np.zeros_like(flat)

    alpha = alpha_grid[alpha_index]
    parameters = p_alpha_grid[alpha_index]

    gaussian_mask = (flat >= 0.0) & (flat <= E_ION)
    bed_mask = (flat > E_ION) & (flat <= EPS_MAX_BED)

    result[gaussian_mask] = gaussian_sum_parametric(
        flat[gaussian_mask],
        parameters,
    )
    result[bed_mask] = (
        join_amplitudes[alpha_index]
        * bed_shape(flat[bed_mask])
        / H_AT_ION
        * tail_modifier(flat[bed_mask], alpha)
    )

    result /= loss_normalizations[alpha_index]
    result = result.reshape(original.shape)

    return result.item() if original.ndim == 0 else result


nominal_alpha_index = int(np.argmin(np.abs(alpha_grid)))
if not np.isclose(alpha_grid[nominal_alpha_index], 0.0):
    raise ValueError("The alpha grid must include alpha = 0.")

print(
    "Nominal normalization: "
    f"{loss_normalizations[nominal_alpha_index]:.10f}"
)
print(f"  Gaussian region: {gaussian_areas[nominal_alpha_index]:.10f}")
print(
    "  BED tail: "
    f"{join_amplitudes[nominal_alpha_index] * tail_integrals[nominal_alpha_index]:.10f}"
)
print(f"  BED upper limit: {EPS_MAX_BED:.6f} eV")
print(f"  Alpha grid: {alpha_grid}\n")


# =============================================================================
# Angular scattering
# =============================================================================

if not np.isfinite(lambda_nominal) or lambda_nominal < 0:
    raise ValueError("Optical depth must be finite and non-negative.")
if not 0.0 < THETA_MAX_RAD < np.pi / 2:
    raise ValueError("THETA_MAX_RAD must be between 0 and pi/2.")
if not np.isfinite(B_S) or B_S <= 0:
    raise ValueError("B_S must be positive and finite.")


def scattering_probability(
    order: int,
    theta: np.ndarray,
    optical_depth: float,
) -> np.ndarray:
    """Calculate the scattering probability for each angle."""
    theta = np.asarray(theta, dtype=float)
    tau = optical_depth / np.cos(theta)

    probability = np.divide(
        gammainc(order + 1, tau),
        tau,
        out=np.zeros_like(tau, dtype=float),
        where=tau > 0,
    )

    return np.where(
        tau == 0,
        1.0 if order == 0 else 0.0,
        probability,
    )


# Choose the maximum scattering order so the residual probability is below
# the specified tolerance.
SCATTERING_TAIL_TOLERANCE = 1e-10
s_max = 4

while (
    gammainc(
        s_max + 1,
        lambda_nominal / np.cos(THETA_MAX_RAD),
    )
    > SCATTERING_TAIL_TOLERANCE
):
    s_max += 1


# =============================================================================
# CDFs of the energy-loss convolutions
# =============================================================================

EPS_LOCAL_MAX = 90.0
DE_SCATTER_TARGET = 0.01

n_scattering_intervals = int(
    np.ceil(EPS_LOCAL_MAX / DE_SCATTER_TARGET)
)
eps_scattering = np.linspace(
    0.0,
    EPS_LOCAL_MAX,
    n_scattering_intervals + 1,
)
de_scattering = eps_scattering[1] - eps_scattering[0]


def clean_fft_roundoff(
    values: np.ndarray,
    tolerance: float,
    scattering_order: int,
) -> np.ndarray:
    """Remove negative values consistent with FFT numerical roundoff."""
    values = np.asarray(values, dtype=float)

    if np.min(values) < -tolerance:
        raise ValueError(
            f"Excessive negative values in FFT output (s={scattering_order})."
        )

    return np.maximum(values, 0.0)


# cdf_scattering[alpha_index][s] stores the CDF for scattering order s.
cdf_scattering: dict[int, dict[int, np.ndarray]] = {
    alpha_index: {}
    for alpha_index in range(num_alpha)
}

for alpha_index in range(num_alpha):
    single_loss = density_normalized_layer(
        eps_scattering,
        alpha_index,
    )
    current_loss = single_loss.copy()

    for scattering_order in range(1, s_max + 1):
        if scattering_order > 1:
            scale_bound = min(
                np.sum(np.abs(current_loss))
                * np.max(np.abs(single_loss)),
                np.sum(np.abs(single_loss))
                * np.max(np.abs(current_loss)),
            ) * de_scattering

            fft_tolerance = (
                128.0
                * np.finfo(float).eps
                * max(
                    1.0,
                    np.log2(
                        len(current_loss) + len(single_loss) - 1
                    ),
                )
                * scale_bound
            )

            full_convolution = (
                fftconvolve(current_loss, single_loss, mode="full")
                * de_scattering
            )
            current_loss = clean_fft_roundoff(
                full_convolution,
                tolerance=fft_tolerance,
                scattering_order=scattering_order,
            )[: len(eps_scattering)]

        cdf_scattering[alpha_index][scattering_order] = (
            cumulative_trapezoid(
                current_loss,
                x=eps_scattering,
                initial=0.0,
            )
        )


# =============================================================================
# Angular integration and detector response
# =============================================================================

theta_grid = np.linspace(
    0.0,
    THETA_MAX_RAD * 0.999999,
    2000,
)

sin2_theta = np.sin(theta_grid) ** 2
cos_theta = np.cos(theta_grid)

angular_efficiency = (
    c0_knm345
    + c1_knm345 * cos_theta
    + c2_knm345 * cos_theta**2
)
angular_weights = np.sin(theta_grid) * angular_efficiency
angular_norm = np.trapezoid(angular_weights, theta_grid)

if np.any(~np.isfinite(angular_weights)) or np.any(angular_weights < 0):
    raise ValueError("Angular weights are invalid.")
if not np.isfinite(angular_norm) or angular_norm <= 0:
    raise ValueError("Angular normalization is invalid.")

E_loss_sync = (
    0.085
    * sin2_theta
    / np.sin(THETA_MAX_RAD) ** 2
    * np.cos(THETA_MAX_RAD)
    / cos_theta
)

prob_scattering_theta = np.stack(
    [
        scattering_probability(s, theta_grid, lambda_nominal)
        for s in range(s_max + 1)
    ],
    axis=0,
)

missing_scattering_probability = (
    1.0 - np.sum(prob_scattering_theta, axis=0)
)

print(f"Maximum scattering order: {s_max}")
print(
    "Maximum probability omitted by truncation: "
    f"{np.max(missing_scattering_probability):.3e}"
)

eps_full_grid = np.linspace(-5.0, 90.0, 2000)
if EPS_LOCAL_MAX < np.max(eps_full_grid):
    raise ValueError(
        "The local energy-loss grid does not cover the response window."
    )


def response_from_available_loss(
    available_loss: np.ndarray,
    alpha_index: int,
) -> float:
    """Integrate the response over angle using the precomputed CDFs."""
    values_theta = (
        prob_scattering_theta[0] * (available_loss >= 0.0)
    )

    for scattering_order in range(1, s_max + 1):
        transmitted_fraction = np.interp(
            available_loss,
            eps_scattering,
            cdf_scattering[alpha_index][scattering_order],
            left=0.0,
            right=cdf_scattering[alpha_index][scattering_order][-1],
        )
        values_theta += (
            prob_scattering_theta[scattering_order]
            * transmitted_fraction
        )

    return float(
        np.trapezoid(
            values_theta * angular_weights,
            theta_grid,
        )
        / angular_norm
    )


def response_full_vectorized(
    epsilon: float,
    analyzer_field: float,
    alpha_index: int,
) -> np.ndarray:
    """Calculate the detector response for one point and alpha layer."""
    epsilon = float(epsilon)
    analyzer_field = float(analyzer_field)

    if not np.isfinite(epsilon):
        raise ValueError("epsilon must be finite.")
    if not np.isfinite(analyzer_field) or analyzer_field <= 0:
        raise ValueError("The analyzing field must be positive and finite.")
    if not 0 <= alpha_index < num_alpha:
        raise IndexError("alpha index is out of range.")

    available_loss = (
        epsilon
        - E_loss_sync
        - E_REF * analyzer_field / B_S * sin2_theta
    )

    if np.max(available_loss) > eps_scattering[-1]:
        raise ValueError(
            "The response requires energy losses outside the grid."
        )

    return np.asarray(
        [response_from_available_loss(available_loss, alpha_index)],
        dtype=float,
    )


# =============================================================================
# Per-patch response interpolators
# =============================================================================

def build_patch_interpolator(
    patch_index: int,
    analyzer_field: float,
) -> tuple[str, list[interp1d]]:
    """Build response interpolators for a single detector patch."""
    analyzer_field = float(analyzer_field)
    if not np.isfinite(analyzer_field) or analyzer_field <= 0:
        raise ValueError("The analyzing field must be positive and finite.")

    patch_name = (
        patch_names[patch_index]
        .replace("knm5-", "")
        .replace("patch", "patch_")
    )

    # The offset depends on the patch, but not on epsilon or alpha.
    response_offset = (
        E_loss_sync
        + E_REF * analyzer_field / B_S * sin2_theta
    )

    response_grid = np.empty(
        (len(eps_full_grid), num_alpha),
        dtype=float,
    )

    for energy_index, epsilon in enumerate(eps_full_grid):
        available_loss = epsilon - response_offset

        if np.max(available_loss) > eps_scattering[-1]:
            raise ValueError(
                "The response requires energy losses outside the grid."
            )

        for alpha_index in range(num_alpha):
            response_grid[energy_index, alpha_index] = (
                response_from_available_loss(
                    available_loss,
                    alpha_index,
                )
            )

    interpolators = [
        interp1d(
            eps_full_grid,
            response_grid[:, alpha_index],
            kind="linear",
            bounds_error=True,
        )
        for alpha_index in range(num_alpha)
    ]

    return patch_name, interpolators


# Configuration signature used to invalidate the cache when parameters change.
cache_config = {
    "implementation_version": "phenomenological_alpha_cdf_v1",
    "scattering": {
        "p0": p0.tolist(),
        "alpha_grid": alpha_grid.tolist(),
        "alpha_mean_shifts": ALPHA_MEAN_SHIFTS.tolist(),
        "alpha_width_rates": ALPHA_WIDTH_RATES.tolist(),
        "alpha_strength_rates": ALPHA_STRENGTH_RATES.tolist(),
        "alpha_tail_rate": ALPHA_TAIL_RATE,
        "alpha_tail_scale": ALPHA_TAIL_SCALE,
        "normalizations": loss_normalizations.tolist(),
        "T_BED": T_BED,
        "ME_C2_BED": ME_C2_BED,
        "E_ION": E_ION,
        "N_ORBITAL_BED": N_ORBITAL_BED,
        "EPS_MAX_BED": EPS_MAX_BED,
        "dipole_coefficients": DIPOLE_COEFFICIENTS.tolist(),
        "dipole_powers": DIPOLE_POWERS.tolist(),
        "lambda_nominal": float(lambda_nominal),
        "s_max": int(s_max),
        "eps_scattering": eps_scattering.tolist(),
    },
    "angular_response": {
        "theta_grid": theta_grid.tolist(),
        "weights": angular_weights.tolist(),
        "E_loss_sync": E_loss_sync.tolist(),
    },
    "B_S": B_S,
    "E_REF": E_REF,
    "response_grid_eV": eps_full_grid.tolist(),
    "analyzer_fields_T": analyzer_fields.tolist(),
    "patch_names": [str(name) for name in patch_names],
}

cache_signature = hashlib.sha256(
    json.dumps(cache_config, sort_keys=True).encode("utf-8")
).hexdigest()[:16]

interpolator_cache_path = (
    f"{INTERPOLATOR_CACHE_PREFIX}_{cache_signature}.pkl"
)

if os.path.exists(interpolator_cache_path):
    with open(interpolator_cache_path, "rb") as file:
        interpolators_by_patch = pickle.load(file)

    print("Loaded interpolators from cache.")
else:
    tasks = [
        delayed(build_patch_interpolator)(patch_index, analyzer_field)
        for patch_index, analyzer_field in enumerate(analyzer_fields)
    ]

    interpolation_results = []
    with tqdm(
        total=len(tasks),
        desc="Building response interpolators",
        unit="patch",
        dynamic_ncols=True,
    ) as progress:
        results = Parallel(
            n_jobs=min(N_PATCHES, 30),
            backend="loky",
            return_as="generator_unordered",
        )(tasks)

        for result in results:
            interpolation_results.append(result)
            progress.update(1)

    interpolators_by_patch = dict(interpolation_results)

    with open(interpolator_cache_path, "wb") as file:
        pickle.dump(interpolators_by_patch, file)


def response_knm5_morphing(
    epsilon: np.ndarray | float,
    patch_name: str,
    alpha: float,
) -> np.ndarray | float:
    """Linearly interpolate between the precomputed alpha layers."""
    alpha = float(alpha)
    if not np.isfinite(alpha):
        raise ValueError("alpha must be finite.")
    if not alpha_grid[0] <= alpha <= alpha_grid[-1]:
        raise ValueError(
            f"alpha must be in [{alpha_grid[0]}, {alpha_grid[-1]}]."
        )

    epsilon_array = np.asarray(epsilon, dtype=float)
    if not np.all(np.isfinite(epsilon_array)):
        raise ValueError("Energies must be finite.")

    templates = interpolators_by_patch[patch_name]

    lower_index = int(
        np.searchsorted(alpha_grid, alpha, side="right") - 1
    )
    lower_index = min(max(lower_index, 0), num_alpha - 2)

    fraction = (
        (alpha - alpha_grid[lower_index])
        / (alpha_grid[lower_index + 1] - alpha_grid[lower_index])
    )

    lower = np.asarray(
        templates[lower_index](epsilon_array),
        dtype=float,
    )
    upper = np.asarray(
        templates[lower_index + 1](epsilon_array),
        dtype=float,
    )

    result = (1.0 - fraction) * lower + fraction * upper
    return result.item() if result.ndim == 0 else result


# =============================================================================
# Gauss-Legendre quadrature and beta integral
# =============================================================================

DEG_QUAD = 80
x_nodes, w_nodes = leggauss(DEG_QUAD)


def fermi_function_vectorized(energy: np.ndarray) -> np.ndarray:
    """Evaluate the Fermi function for an array of energies."""
    total_energy = energy + M_E
    momentum_squared = np.maximum(total_energy**2 - M_E**2, 0.0)
    momentum = np.sqrt(momentum_squared)

    eta = ALPHA_FS * Z * (
        total_energy / np.maximum(momentum, 1e-30)
    )
    x = 2.0 * np.pi * eta

    return np.where(x > 700.0, x, x / (1.0 - np.exp(-x)))

def calculate_physical_block(
    step_index: int,
    patch_index: int,
    alpha_index: int,
    qU_value: float,
) -> tuple[int, int, int, np.ndarray]:
    """
    Calculate one physical-matrix block.

    For m2 >= 0:
        upper limit = E0 - sqrt(m2)
        neutrino factor = delta * sqrt(delta**2 - m2)

    For m2 < 0:
        mu = 0.72 * sqrt(-m2)
        upper limit = E0 + mu
        neutrino factor =
            (delta + mu * exp(-delta/mu - 1))
            * sqrt(delta**2 - m2)

    The negative-m2 contribution is zero for delta < -mu.
    Here E0_mesh represents the effective endpoint, before the FSD sum.
    """
    E0_mesh, m2_mesh = np.meshgrid(
        E0_grid,
        m_nu_sq_grid,
        indexing="ij",
    )

    negative_mass = m2_mesh < 0.0

    # mu is only nonzero in the negative-m2 branch.
    mu_mesh = 0.72 * np.sqrt(np.maximum(-m2_mesh, 0.0))

    # Physical branch: Emax = effective endpoint - sqrt(m2).
    # Negative-m2 extension: Emax = effective endpoint + mu.
    upper_limit = np.where(
        negative_mass,
        E0_mesh + mu_mesh,
        E0_mesh - np.sqrt(np.maximum(m2_mesh, 0.0)),
    )

    valid_mask = (upper_limit - qU_value) > 1e-4

    block = np.zeros_like(E0_mesh)

    if not np.any(valid_mask):
        return step_index, patch_index, alpha_index, block

    upper_bounds = upper_limit[valid_mask]

    half_width = (upper_bounds - qU_value) / 2.0
    midpoint = (upper_bounds + qU_value) / 2.0

    energy_eval = (
        half_width[:, None] * x_nodes[None, :]
        + midpoint[:, None]
    )

    E0_valid = E0_mesh[valid_mask][:, None]
    m2_valid = m2_mesh[valid_mask][:, None]

    delta = E0_valid - energy_eval

    # The square-root term is unchanged.
    neutrino_root = np.sqrt(
        np.maximum(delta**2 - m2_valid, 0.0)
    )

    # Start with the physical expression.
    neutrino_prefactor = delta.copy()

    negative_rows = m2_valid[:, 0] < 0.0

    if np.any(negative_rows):
        mu = (
            0.72 * np.sqrt(-m2_valid[negative_rows, 0])
        )[:, None]

        delta_negative = delta[negative_rows]

        # q >= 0 corresponds to delta >= -mu.
        #
        # Algebraically:
        # delta + mu*exp(-delta/mu - 1)
        # = mu * (q + exp(-q) - 1)
        # = mu * (q + expm1(-q)).
        #
        # This form avoids cancellation of delta and the exponential term
        # near the extended endpoint.
        q = np.maximum(
            (delta_negative + mu) / mu,
            0.0,
        )

        shape = q + np.expm1(-q)

        # Taylor expansion for better numerical accuracy when q is small:
        # q + exp(-q) - 1 = q²/2 - q³/6 + q⁴/24 - ...
        small_q = q < 1e-3
        qs = q[small_q]

        shape[small_q] = qs**2 * (
            0.5
            + qs * (
                -1.0 / 6.0
                + qs * (
                    1.0 / 24.0
                    + qs * (
                        -1.0 / 120.0
                        + qs / 720.0
                    )
                )
            )
        )

        extended_prefactor = mu * shape

        neutrino_prefactor[negative_rows] = np.where(
            delta_negative >= -mu,
            extended_prefactor,
            0.0,
        )

    neutrino_phase_space = (
        neutrino_prefactor * neutrino_root
    )

    total_energy = energy_eval + M_E

    momentum = np.sqrt(
        np.maximum(total_energy**2 - M_E**2, 0.0)
    )

    electron_phase_space = momentum * total_energy
    fermi_factor = fermi_function_vectorized(energy_eval)

    excess_energy = np.clip(
        energy_eval - qU_value,
        -5.0,
        90.0,
    )

    patch_name = (
        patch_names[patch_index]
        .replace("knm5-", "")
        .replace("patch", "patch_")
    )

    transmission = (
        interpolators_by_patch[patch_name][alpha_index](
            excess_energy
        )
    )

    integrand = (
        fermi_factor
        * electron_phase_space
        * neutrino_phase_space
        * transmission
    )

    integral_values = half_width * np.sum(
        integrand * w_nodes[None, :],
        axis=1,
    )

    if (
        np.any(~np.isfinite(integral_values))
        or np.any(integral_values < 0.0)
    ):
        raise ValueError(
            "Invalid physical integral in block "
            f"(step={step_index}, patch={patch_index}, "
            f"alpha={alpha_index})."
        )

    block[valid_mask] = integral_values

    return step_index, patch_index, alpha_index, block

# =============================================================================
# Generate or load the physical matrix
# =============================================================================

if os.path.exists(PHYSICAL_MATRIX_PATH):
    print(f"Loading physical matrix: {PHYSICAL_MATRIX_PATH}")
    matriz_fisica = np.load(PHYSICAL_MATRIX_PATH)
    print(f"Matrix dimensions: {matriz_fisica.shape}")
else:
    tasks = [
        (
            step_index,
            patch_index,
            alpha_index,
            qU_eff_matrix[step_index, patch_index],
        )
        for step_index in range(N_STEPS)
        for patch_index in range(N_PATCHES)
        for alpha_index in range(num_alpha)
    ]

    expected_shape = (
        N_STEPS,
        N_PATCHES,
        num_alpha,
        len(E0_grid),
        len(m_nu_sq_grid),
    )
    matriz_fisica = np.zeros(expected_shape, dtype=np.float64)

    print("Calculating the physical matrix...")
    with tqdm(
        total=len(tasks),
        desc="Physical-matrix blocks",
        unit="block",
        dynamic_ncols=True,
    ) as progress:
        results = Parallel(
            n_jobs=min(len(tasks), 31),
            backend="loky",
            return_as="generator_unordered",
        )(
            delayed(calculate_physical_block)(*task)
            for task in tasks
        )

        for step_index, patch_index, alpha_index, block in results:
            matriz_fisica[step_index, patch_index, alpha_index] = block
            progress.update(1)

    np.save(PHYSICAL_MATRIX_PATH, matriz_fisica)


# =============================================================================
# Bicubic Hermite interpolation coefficients
# =============================================================================

N_ST, N_PA, N_ALPHA, N_E0, N_M2 = matriz_fisica.shape
I_all = np.array(matriz_fisica, dtype=np.float64, copy=True)

if not np.all(np.isfinite(I_all)):
    raise ValueError(
        "matriz_fisica contains NaN or Inf; interpolation cannot proceed."
    )

# Remove only negative values consistent with numerical roundoff.
scale = max(float(np.max(np.abs(I_all))), 1.0)
negative_tolerance = 1e-14 * scale
small_negative_mask = (
    (I_all < 0.0) & (I_all > -negative_tolerance)
)
I_all[small_negative_mask] = 0.0

x_grid = np.asarray(E0_grid, dtype=np.float64)
y_grid = np.asarray(m_nu_sq_grid, dtype=np.float64)

dx = np.diff(x_grid)
dy = np.diff(y_grid)

if np.any(dx <= 0) or np.any(dy <= 0):
    raise ValueError("The E0 and m_nu² grids must be strictly increasing.")

# Derivatives on the non-uniform grid.
I_x = np.gradient(I_all, x_grid, axis=3, edge_order=2)
I_y = np.gradient(I_all, y_grid, axis=4, edge_order=2)
I_xy = np.gradient(I_x, y_grid, axis=4, edge_order=2)

# Transformation matrix from nodal data to Hermite coefficients.
hermite_transform = np.asarray(
    [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [-3.0, 3.0, -2.0, -1.0],
        [2.0, -2.0, 1.0, 1.0],
    ],
    dtype=np.float64,
)

hermite_coefficients = np.empty(
    (
        N_ST,
        N_PA,
        N_ALPHA,
        N_E0 - 1,
        N_M2 - 1,
        16,
    ),
    dtype=np.float64,
)

dx_broadcast = dx.reshape(1, 1, -1, 1)
dy_broadcast = dy.reshape(1, 1, 1, -1)

for step_index in tqdm(
    range(N_ST),
    desc="Hermite coefficients",
):
    values = I_all[step_index]
    derivative_x = I_x[step_index]
    derivative_y = I_y[step_index]
    derivative_xy = I_xy[step_index]

    node_data = np.zeros(
        (
            N_PA,
            N_ALPHA,
            N_E0 - 1,
            N_M2 - 1,
            4,
            4,
        ),
        dtype=np.float64,
    )

    # Function values at the four corners of each cell.
    node_data[..., 0, 0] = values[..., :-1, :-1]
    node_data[..., 0, 1] = values[..., :-1, 1:]
    node_data[..., 1, 0] = values[..., 1:, :-1]
    node_data[..., 1, 1] = values[..., 1:, 1:]

    # Derivatives with respect to m_nu², scaled by the cell width.
    node_data[..., 0, 2] = derivative_y[..., :-1, :-1] * dy_broadcast
    node_data[..., 0, 3] = derivative_y[..., :-1, 1:] * dy_broadcast
    node_data[..., 1, 2] = derivative_y[..., 1:, :-1] * dy_broadcast
    node_data[..., 1, 3] = derivative_y[..., 1:, 1:] * dy_broadcast

    # Derivatives with respect to E0, scaled by the cell width.
    node_data[..., 2, 0] = derivative_x[..., :-1, :-1] * dx_broadcast
    node_data[..., 2, 1] = derivative_x[..., :-1, 1:] * dx_broadcast
    node_data[..., 3, 0] = derivative_x[..., 1:, :-1] * dx_broadcast
    node_data[..., 3, 1] = derivative_x[..., 1:, 1:] * dx_broadcast

    # Mixed derivatives, scaled by both cell widths.
    node_data[..., 2, 2] = (
        derivative_xy[..., :-1, :-1] * dx_broadcast * dy_broadcast
    )
    node_data[..., 2, 3] = (
        derivative_xy[..., :-1, 1:] * dx_broadcast * dy_broadcast
    )
    node_data[..., 3, 2] = (
        derivative_xy[..., 1:, :-1] * dx_broadcast * dy_broadcast
    )
    node_data[..., 3, 3] = (
        derivative_xy[..., 1:, 1:] * dx_broadcast * dy_broadcast
    )

    coefficients = np.einsum(
        "ab,...bc,cd->...ad",
        hermite_transform,
        node_data,
        hermite_transform.T,
        optimize=True,
    )

    hermite_coefficients[step_index] = coefficients.reshape(
        N_PA,
        N_ALPHA,
        N_E0 - 1,
        N_M2 - 1,
        16,
    )

np.save(HERMITE_COEFFICIENTS_PATH, hermite_coefficients)
print(f"Hermite coefficients saved to: {HERMITE_COEFFICIENTS_PATH}")


# =============================================================================
# Data and dimension validation
# =============================================================================

if not np.all(np.isfinite(counts_matrix)):
    raise ValueError("counts_matrix contiene NaN o Inf.")
if np.any(counts_matrix < 0):
    raise ValueError("counts_matrix contiene conteos negativos.")
if np.any(counts_matrix != np.floor(counts_matrix)):
    raise ValueError("counts_matrix contiene valores no enteros.")

counts_matrix_int = counts_matrix.astype(np.int64)

N_E0 = len(E0_grid)
N_M2 = len(m_nu_sq_grid)
num_alpha = len(alpha_grid)

expected_coefficients_shape = (
    N_STEPS,
    N_PATCHES,
    num_alpha,
    N_E0 - 1,
    N_M2 - 1,
    16,
)
if hermite_coefficients.shape != expected_coefficients_shape:
    raise ValueError(
        f"Shape de hermite_coefficients: {hermite_coefficients.shape}; "
        f"esperado: {expected_coefficients_shape}."
    )

expected_observation_shape = (N_STEPS, N_PATCHES)
for name, array in (
    ("qU_eff_matrix", qU_eff_matrix),
    ("counts_matrix_int", counts_matrix_int),
    ("time_matrix", time_matrix),
    ("relative_eff_matrix", relative_eff_matrix),
):
    if array.shape != expected_observation_shape:
        raise ValueError(
            f"Shape de {name}: {array.shape}; "
            f"esperado: {expected_observation_shape}."
        )

# =============================================================================
# Build and save the dictionary for Stan
# =============================================================================

interpolation_data = {
    "N": int(N_STEPS),
    "P": int(N_PATCHES),
    "qU_eff": qU_eff_matrix.tolist(),
    "counts": counts_matrix_int.tolist(),
    "time_med": time_matrix.tolist(),
    "relative_eff": relative_eff_matrix.tolist(),

    "NE0": N_E0,
    "Nm2": N_M2,
    "N_alpha": num_alpha,

    "E0_grid": E0_grid.tolist(),
    "m2_grid": m_nu_sq_grid.tolist(),
    "alpha_grid": alpha_grid.tolist(),

    "coefs_table": np.round(hermite_coefficients, decimals=8).tolist(),

    "N_fsd": int(N_FSD),
    "V_f": V_f.tolist(),
    "sigma_doppler": float(sigma_doppler),
    "alpha_fsd": alpha_fsd.tolist(),
}

with open(INTERPOLATION_DATA_PATH, "w", encoding="utf-8") as file:
    json.dump(interpolation_data, file, allow_nan=False)

print(f"Data exported to: {INTERPOLATION_DATA_PATH}")
print(f"Alpha grid ({num_alpha} nodes): {alpha_grid}")