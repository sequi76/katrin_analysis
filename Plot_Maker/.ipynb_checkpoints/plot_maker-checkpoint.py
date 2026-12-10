"""Generate posterior and FSD diagnostic plots for a selected KATRIN model.

Run from any working directory:
    python plot_maker.py
Set MODEL_NUMBER below to 1, 2 or 3.
"""

import json
import math
from functools import lru_cache
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1.inset_locator import inset_axes, mark_inset
from scipy.integrate import trapezoid
from scipy.signal import fftconvolve
from scipy.stats import truncnorm
from scipy.stats import gaussian_kde
from scipy.stats import norm
import os

#===== Create the directories for the plots ====
SCRIPT_DIR = Path(__file__).resolve().parent
ROOT_DIR = SCRIPT_DIR.parent
# Select the model to plot.
MODEL_NUMBER = 3

if MODEL_NUMBER not in (1, 2, 3):
    raise ValueError("MODEL_NUMBER must be 1, 2, or 3.")

# Save all figures in a folder corresponding to the selected model.
DIR_PLOTS = SCRIPT_DIR / "Plots" / f"Model {MODEL_NUMBER}"
DIR_PLOTS.mkdir(parents=True, exist_ok=True)

DIR_RESULTS = ROOT_DIR / "Probabilistic_Model" / "Results"

fit_file_name = f"fit_Model_{MODEL_NUMBER}.pkl"
file = DIR_RESULTS / fit_file_name
df_fit = pd.read_pickle(file)

file_MAP_name = f"MAP_Model_{MODEL_NUMBER}.csv"
file_MAP = DIR_RESULTS / file_MAP_name
df_MAP = pd.read_csv(file_MAP)

def stan_vector_columns(columns, variable):
    """Return CmdStan vector columns in numerical index order.

    CmdStanPy may expose vector columns as ``name.1`` while CSV/MAP files
    use ``name[1]``. Accept both representations.
    """
    import re
    found = []
    for column in columns:
        match = re.fullmatch(rf"{re.escape(variable)}(?:\.|\[)(\d+)\]?", str(column))
        if match:
            found.append((int(match.group(1)), column))
    return [column for _, column in sorted(found)]


df_MAP = df_MAP.iloc[0]
cols_mu_FSD = stan_vector_columns(df_MAP.index, "mu_campanas")
cols_sig_FSD = stan_vector_columns(df_MAP.index, "sigma_intrinseco")
cols_weight_FSD = stan_vector_columns(df_MAP.index, "pesos_campanas")
cols_alpha = [c for c in df_MAP.index if str(c).startswith("alpha")]

if not (len(cols_mu_FSD) == len(cols_sig_FSD) == len(cols_weight_FSD) == 4):
    raise ValueError(
        "MAP FSD columns are incomplete. Expected four entries for "
        "mu_campanas, sigma_intrinseco and pesos_campanas. "
        f"Found {len(cols_mu_FSD)}, {len(cols_sig_FSD)}, {len(cols_weight_FSD)}."
    )

mu_MAP = df_MAP[cols_mu_FSD].to_numpy(dtype=float)
sigma_MAP = df_MAP[cols_sig_FSD].to_numpy(dtype=float)
weight_MAP = df_MAP[cols_weight_FSD].to_numpy(dtype=float)
alpha_MAP = df_MAP[cols_alpha].to_numpy(dtype=float)
fsd_MAP = np.column_stack((mu_MAP, sigma_MAP, weight_MAP))

#========== Input configuration ==========

INPUTS_DIR = ROOT_DIR / "Grid" / "Inputs"
INPUTS_FILENAME = "KATRIN_inputs_KNM1-5.json"
INPUTS_PATH = INPUTS_DIR / INPUTS_FILENAME


if not INPUTS_PATH.exists():
    raise FileNotFoundError(
        f"Could not find {INPUTS_FILENAME}. Set INPUTS_PATH to its location."
    )

with INPUTS_PATH.open("r", encoding="utf-8") as file:
    inputs = json.load(file)

# Magnetic fields and angular detector-efficiency coefficients.
B_source = inputs["ElectromagneticFields"]["MagneticFieldSource"]["Value"]

magnetic_field_ana = inputs["ElectromagneticFields"]["MagneticFieldAna"]
patch_names = [name for name in magnetic_field_ana["Elements"] if "knm5" in name]

patch_fields = np.array([
    value
    for name, value in zip(magnetic_field_ana["Elements"], magnetic_field_ana["Value"])
    if "knm5" in name
])

B_ana_patch = patch_fields[0]

angular_efficiency = inputs["AngDepDetEff"]
angular_coefficients = dict(zip(angular_efficiency["Elements"], angular_efficiency["Value"]))

c0 = angular_coefficients["knm345-2234-c0"]
c1 = angular_coefficients["knm345-2234-c1"]
c2 = angular_coefficients["knm345-2234-c2"]

gas_density = inputs["GasDensity"]
knm5_index = gas_density["Elements"].index("knm5")
column_density = gas_density["Value"][knm5_index]

#========== Fixed experimental and physical constants ==========

m_e = 510998.95                  # Electron rest energy [eV]
Z = 2
fine_structure_constant = 1 / 137.036
E_reference = 18574.0            # Reference energy [eV]
theta_max = np.radians(50.8)     # Maximum accepted polar angle [rad]
T_KNM5 = 78.85                   # Source temperature [K]

sigma_inelastic = 3.456e-22
lambda_nominal = column_density * sigma_inelastic

#========== Final-state distribution (FSD) ==========

V_f = np.concatenate((
    np.arange(0.0, 4.0, 0.1),
    np.arange(4.0, 81.0, 1.0),
))

sigma_doppler = 0.094 * np.sqrt(T_KNM5 / 30.0)

theta_grid = np.linspace(0.0, theta_max * 0.999999, 2000)

cos_theta = np.cos(theta_grid)
sin_theta = np.sin(theta_grid)

angular_efficiency = c0 + c1 * cos_theta + c2 * cos_theta**2
angular_weights = sin_theta * angular_efficiency
angular_norm = trapezoid(angular_weights, theta_grid)

maximum_synchrotron_loss = 0.085  # [eV]
synchrotron_loss = (
    maximum_synchrotron_loss
    * (sin_theta**2 / np.sin(theta_max)**2)
    * (np.cos(theta_max) / cos_theta)
)

# Energy threshold corresponding to x = sin(theta)^2 in the MAC-E filter.
threshold_energy = (E_reference * B_ana_patch / B_source * sin_theta**2)


def scattering_probabilities(theta):
    """Return the original P_s(theta) weights for s = 0,...,4."""
    mu_theta = lambda_nominal / np.maximum(np.cos(theta), 1e-5)
    exp_term = np.exp(-mu_theta)

    probabilities = np.empty((5, theta.size), dtype=float)
    for scattering_order in range(5):
        poisson_sum = np.zeros_like(mu_theta)
        for k in range(scattering_order + 1):
            poisson_sum += mu_theta**k / math.factorial(k)
        probabilities[scattering_order] = (
            1.0 - exp_term * poisson_sum
        ) / mu_theta

    return probabilities

probabilities = scattering_probabilities(theta_grid)
P_s_angular = {}
for s in range(1, 5):
    P_s_angular[s] = (np.trapezoid(probabilities[s] * angular_weights, theta_grid) / angular_norm)


#================================================================================================
def build_energy_loss_functions(mu=1.3832, grid_step_eV=0.02):
    """
    Build normalized KATRIN-like energy-loss probability densities.

    Returns
    -------
    one_scattering : callable
        one_scattering(E), with E in eV.
        Probability density conditional on exactly one inelastic scattering.

    info : dict
        Normalization checks and fixed model settings.

    Notes
    -----
    * Implements the three-Gaussian + BED-tail model.
    * The incident electron energy is fixed at 18.6 keV.
    * All returned densities have units eV^-1.
    * Elastic scattering and instrumental broadening are not included.
    * The same single-collision loss distribution is used for each collision,
      as in the convolution approximation used near the KATRIN endpoint.
    * Normalization uses the full loss range, not only the plotted range.
    """

    if not np.isfinite(mu) or mu <= 0:
        raise ValueError("mu must be finite and strictly positive.")

    if not np.isfinite(grid_step_eV) or grid_step_eV <= 0:
        raise ValueError("grid_step_eV must be finite and strictly positive.")

    
    # 1. Fixed physical and fitted parameters
    T = 18600.0             # Incident electron kinetic energy [eV]
    B = 15.486              # T2 ionization threshold [eV]
    mc2 = 510998.95         # Electron rest energy [eV]

    amplitudes = np.array([0.0328, 0.29570, 0.07575])  # [eV^-1]
    means = np.array([11.9189, 12.8046, 14.9677])      # [eV]
    widths = np.array([0.1836, 0.4677, 0.907])        # [eV]

    # Hydrogen-molecule oscillator-strength coefficients used for
    # the BED tail, with the T2 threshold.
    osc_coeff = np.array([1.1262, 6.3982, -7.8055, 2.1440])
    Ni = np.sum(osc_coeff / np.array([2.0, 3.0, 4.0, 5.0]))

    t = T / B
    tau = T / mc2
    b = B / mc2

    beta2 = 1.0 - 1.0 / (1.0 + tau)**2
    denominator = (1.0 + tau / 2.0)**2

    A = (1.0 + 2.0 * tau) / denominator
    C = b**2 / denominator
    L = (
        np.log(beta2 / (1.0 - beta2))
        - beta2
        - np.log(2.0 * b)
    )

    # Follow the normalization cutoff stated in the 2021 KATRIN paper.
    # The energy-loss kinematic bound obtained from E = W + B is
    # instead (T + B)/2. This distinction is irrelevant to the displayed
    # low-loss region, but we specify the convention explicitly.
    Ecut = (T - B) / 2.0

    
    # 2. Unnormalized single-scattering model
    def gaussian_part(E):
        E = np.asarray(E, dtype=float)
        result = np.zeros_like(E)

        for amplitude, mean, width in zip(amplitudes, means, widths):
            result += amplitude * np.exp(-0.5 * ((E - mean) / width)**2)

        return result

    def bed_shape(E):
        # Only evaluated for E >= B; there is no singularity at E = 0.
        E = np.asarray(E, dtype=float)

        u = E / B
        v = (T + B - E) / B

        Q = (
            osc_coeff[0] / u**3
            + osc_coeff[1] / u**4
            + osc_coeff[2] / u**5
            + osc_coeff[3] / u**6
        )

        binary_term = (2.0 - Ni / 2.0) * (
            1.0 / u**2
            + 1.0 / v**2
            + C
            - A / (t + 1.0) * (1.0 / u + 1.0 / v)
        )

        dipole_term = L * Q / (2.0 * u)

        return binary_term + dipole_term

    join_amplitude = float(gaussian_part(B))
    join_bed = float(bed_shape(B))

    # Choose a uniform grid that includes both 0 and Ecut.
    number_of_intervals = int(np.ceil(Ecut / grid_step_eV))
    dx = Ecut / number_of_intervals
    energy1 = dx * np.arange(number_of_intervals + 1)

    raw1 = np.empty_like(energy1)

    excitation_mask = energy1 <= B
    ionization_mask = ~excitation_mask

    raw1[excitation_mask] = gaussian_part(energy1[excitation_mask])
    raw1[ionization_mask] = (
        join_amplitude
        * bed_shape(energy1[ionization_mask])
        / join_bed
    )

    
    # 3. Numerical normalization
    def normalize(values):
        area = float(trapezoid(values, dx=dx))

        if not np.isfinite(area) or area <= 0:
            raise RuntimeError("Invalid probability-density normalization.")

        return values / area, area

    if np.any(raw1 < 0):
        raise RuntimeError("The single-scattering model became negative.")

    density1, raw_single_integral = normalize(raw1)

    
    # 4. Public functions: each takes only E
    def interpolate_density(E, grid, density):
        E_array = np.asarray(E, dtype=float)

        result = np.interp(
            E_array.ravel(),
            grid,
            density,
            left=0.0,
            right=0.0,
        ).reshape(E_array.shape)

        return result.item() if result.ndim == 0 else result

    def one_scattering(E):
        """Normalized one-scattering energy-loss PDF [eV^-1]."""
        return interpolate_density(E, energy1, density1)

    info = {
        "incident_energy_eV": T,
        "ionization_threshold_eV": B,
        "single_scattering_cutoff_eV": Ecut,
        "multiple_scattering_cutoff_eV": 3.0 * Ecut,
        "actual_grid_step_eV": dx,
        "mu": mu,
        "raw_single_integral": raw_single_integral,
        "one_scattering_integral": float(trapezoid(density1, dx=dx)),
    }

    return one_scattering, info

def build_broad_energy_loss_model(nominal_pdf, nominal_info):
    B = float(nominal_info["ionization_threshold_eV"])
    Ecut = float(nominal_info["single_scattering_cutoff_eV"])
    nominal_dx = float(nominal_info["actual_grid_step_eV"])

    # Resolve even the narrower peaks at negative alpha.
    requested_dx = min(nominal_dx, 0.01)
    n = int(np.ceil(Ecut / requested_dx))
    energy = np.linspace(0.0, Ecut, n + 1)
    dx = energy[1] - energy[0]

    excitation_mask = energy <= B
    tail_mask = ~excitation_mask

    nominal_values = np.asarray(nominal_pdf(energy), dtype=float)

    means0 = np.array([11.9189, 12.8046, 14.9677])
    widths0 = np.array([0.1836, 0.4677, 0.907])
    amplitudes0 = np.array([0.0328, 0.29570, 0.07575])

    def gaussian_sum(E, means, widths, amplitudes):
        E = np.asarray(E, dtype=float)
        result = np.zeros_like(E)
        for mean, width, amplitude in zip(means, widths, amplitudes):
            result += amplitude * np.exp(-0.5 * ((E - mean) / width)**2)
        return result

    # Construct a nominal analytic-Gaussian + numerical-tail representation.
    # Matching the tail at B ensures continuity of the reconstructed model.
    nominal_join = float(nominal_pdf(B))
    if nominal_join <= 0:
        raise ValueError("The nominal density must be positive at B.")

    tail_shape = nominal_values[tail_mask] / nominal_join
    nominal_gaussian_join = float(gaussian_sum(B, means0, widths0, amplitudes0))

    baseline_raw = np.empty_like(energy)
    baseline_raw[excitation_mask] = gaussian_sum(energy[excitation_mask], means0, widths0, amplitudes0)
    baseline_raw[tail_mask] = nominal_gaussian_join * tail_shape

    baseline_normalization = trapezoid(baseline_raw, dx=dx)
    baseline_raw /= baseline_normalization

    # Preserve the previous nominal PDF at alpha=0, up to grid normalization,
    # while applying deformations relative to the continuous representation.
    nominal_values /= trapezoid(nominal_values, dx=dx)

    energy_three = dx * np.arange(3 * n + 1)

    def validate_alpha(alpha):
        alpha = float(alpha)
        if not np.isfinite(alpha) or not -2.0 <= alpha <= 2.0:
            raise ValueError("alpha must be finite and lie in [-2, 2].")
        return alpha

    def interpolate(E, grid, values):
        E = np.asarray(E, dtype=float)
        result = np.interp(
            E.ravel(), grid, values, left=0.0, right=0.0
        ).reshape(E.shape)
        return result.item() if result.ndim == 0 else result

    @lru_cache(maxsize=3)
    def single_density_grid(alpha):
        if alpha == 0.0:
            return nominal_values.copy()

        # Assumed peak-centroid shifts per unit alpha [eV].
        # The ionization threshold B itself remains fixed.
        means = means0 + alpha * np.array([0.08, 0.12, 0.16])

        # Assumed width factors: approximately 1.28--1.42 at alpha=+1.
        width_factors = np.exp(alpha * np.array([0.25, 0.30, 0.35]))
        widths = widths0 * width_factors

        # The inverse width factor initially preserves each Gaussian's area.
        # Additional factors change relative excitation strengths.
        amplitudes = (
            amplitudes0
            / width_factors
            * np.exp(alpha * np.array([0.20, -0.10, 0.25]))
        )

        candidate_raw = np.empty_like(energy)

        candidate_raw[excitation_mask] = gaussian_sum(
            energy[excitation_mask], means, widths, amplitudes
        )

        join = float(gaussian_sum(B, means, widths, amplitudes))

        # Bounded, smooth tail modification:
        #   factor = 1 exactly at B, preserving continuity;
        #   factor approaches exp(0.8*alpha) at large losses.
        #
        # For alpha=+/-2 the asymptotic multiplier is about 4.95 or 0.20,
        # before overall normalization. Bounding it avoids an artificial
        # arbitrarily large enhancement near the high-energy cutoff.
        tail_coordinate = np.log(energy[tail_mask] / B)
        tail_modifier = np.exp(
            0.8 * alpha * np.tanh(tail_coordinate / 1.2)
        )

        candidate_raw[tail_mask] = join * tail_shape * tail_modifier
        candidate_raw /= baseline_normalization

        # Apply the candidate/nominal shape ratio where numerically safe.
        # This retains the earlier nominal implementation at alpha=0.
        density = candidate_raw.copy()
        safe = baseline_raw > 1e-250
        density[safe] *= nominal_values[safe] / baseline_raw[safe]

        density = np.maximum(density, 0.0)
        area = trapezoid(density, dx=dx)

        if not np.isfinite(area) or area <= 0:
            raise RuntimeError("Invalid energy-loss density.")

        return density / area

    def broad_one_scattering(E, alpha=0.0):
        """
        Normalized single-inelastic-scattering PDF [eV^-1].

        E     : energy loss in eV, scalar or array
        alpha : exploratory discrepancy parameter in [-2, 2]
        """
        alpha = validate_alpha(alpha)
        return interpolate(E, energy, single_density_grid(alpha))

    return broad_one_scattering


one_scattering, loss_info = build_energy_loss_functions(mu=lambda_nominal, grid_step_eV=0.02,)
broad_one_scattering = build_broad_energy_loss_model(one_scattering, loss_info)

energy_losses = np.linspace(0.0, 80.0, 1000)
d_energy_loss = energy_losses[1] - energy_losses[0]
n_loss = energy_losses.size

#f1,...,f4 as arrays with shape (number of alpha values, loss grid).
f1 = np.asarray(broad_one_scattering(energy_losses, 0.0), dtype=float)
f2 = np.maximum(fftconvolve(f1, f1, mode="full")[:n_loss] * d_energy_loss, 0.0)
f3 = np.maximum(fftconvolve(f2, f1, mode="full")[:n_loss] * d_energy_loss, 0.0)
f4 = np.maximum(fftconvolve(f3, f1, mode="full")[:n_loss] * d_energy_loss, 0.0)

scattering_prior = P_s_angular[1] * f1 + P_s_angular[2] * f2 + P_s_angular[3] * f3 + P_s_angular[4] * f4


def FSD_distribution(components):
    
    means_fsd = components[:, 0]
    widths_fsd = np.sqrt(components[:, 1]**2 + sigma_doppler**2)
    component_weights = components[:, 2]
    
    # Evaluate and normalize all Gaussian components simultaneously.
    gaussians = np.exp(-0.5 * ((V_f[None, :] - means_fsd[:, None]) / widths_fsd[:, None])**2)
    gaussians /= gaussians.sum(axis=1, keepdims=True)
    
    Pf = np.sum(component_weights[:, None] * gaussians, axis=0)
    Pf /= Pf.sum()

    return Pf
    
# (mean excitation energy [eV], intrinsic width [eV], probability)
fsd_prior = np.array([
    [1.7,  0.45, 0.70],
    [28.0, 1.73, 0.13],
    [36.0, 2.30, 0.12],
    [68.0, 4.50, 0.05],
])

P_f_prior = FSD_distribution(fsd_prior)

#========== Plot functions ==========

def credible(samples,mass):
    x = np.sort(np.asarray(samples))
    n = x.size
    if n == 0:
        raise ValueError("Empty sample")
    k = int(np.floor(mass*n))
    if k < 1:
        raise ValueError("Not enough samples for reqquested mass")
    widths = x[k:] - x[:-k]
    i = np.argmin(widths)
    return (x[i], x[i+k])


def hist_plot(DF, parameter, xlabel, unitis, bins, size, color):
    
    plt.figure(figsize=size)

    plt.hist(DF[parameter], bins = bins, density = True, color = color, alpha = 0.6)
    
    plt.xticks(fontsize=11)
    plt.xlabel(xlabel, fontsize=14)
    
    plt.yticks(fontsize=11)
    plt.ylabel("Density", fontsize=14)
    plt.grid(alpha=0.3)
    plt.tight_layout()



def FSD_posterior(DF, size, n_samples,model):
    if model != 3:    
        cols_mu = stan_vector_columns(DF.columns, "mu_campanas")
        cols_sig = stan_vector_columns(DF.columns, "sigma_intrinseco")
        cols_weight = stan_vector_columns(DF.columns, "pesos_campanas")
        if not (len(cols_mu) == len(cols_sig) == len(cols_weight) == 4):
            raise ValueError("Posterior FSD vectors must each contain four components.")
    
        mu_post = np.array([row[cols_mu].to_numpy() for _, row in DF.iterrows()]) 
        sigma_post = np.array([row[cols_sig].to_numpy() for _, row in DF.iterrows()])
        weight_post = np.array([row[cols_weight].to_numpy() for _, row in DF.iterrows()])
    
        fsd_samples = np.array([
            [
                [mu_post[i][j], sigma_post[i][j], weight_post[i][j]]
                for j in range(4)
            ]
            for i in range(n_samples)
        ])
    else:
                    
        sigma_1 = DF["sig_c1"].to_numpy()
        
        fsd_samples = np.array([
            [
                [1.70, sigma_1[i], 0.70],
                [28.0, 1.73, 0.13],
                [36.0, 2.30, 0.12],
                [68.0, 4.50, 0.05]
            ]
            for i in range(n_samples)
        ])

    #==========================================================
    plt.figure(figsize=size)
    
    for i in range(n_samples):
        P_samp = FSD_distribution(fsd_samples[i])    
        plt.plot(V_f, P_samp, '-', linewidth=0.3, color='grey', alpha=0.2)
    
    plt.plot(0, 0, '-', linewidth=1, color='grey', alpha=1, label=r'Posterior sampled curves')
    
    FSD_prior = FSD_distribution(fsd_prior)
    plt.plot(V_f, FSD_prior, '-', linewidth=2, color='C3', label=r'Prior central curve')
    
  
    plt.xlabel('Excitation energy $V_f$ [eV]', fontsize=14)
    plt.ylabel('Probability', fontsize=14)

    #===============
    def x_transform(x):
        x = np.asarray(x)
        return np.select(
            [x < 4, (x >= 4) & (x < 20), (x >= 20) & (x <= 45), x > 45],
            [
                30 * x / 4,
                30 + 10 * (x - 4) / 16,
                40 + 30 * (x - 20) / 25,
                70 + 30 * (x - 45) / 35
            ]
        )
    
    def x_inverse(y):
        y = np.asarray(y)
        return np.select(
            [y < 30, (y >= 30) & (y < 40), (y >= 40) & (y <= 70), y > 70],
            [
                4 * y / 30,
                4 + 16 * (y - 30) / 10,
                20 + 25 * (y - 40) / 30,
                45 + 35 * (y - 70) / 30
            ]
        )
    
    plt.xscale('function', functions=(x_transform, x_inverse))
    plt.xlim(0, 80)
    
    plt.xticks([0,1,2,3,4,20,30,40,50,60,70,80],fontsize=11)
    plt.yticks(fontsize=11)
    
    plt.grid(alpha=0.3)
    plt.tight_layout()


def HDI_plot(DF, parameter, HDI_min, HDI_max, xlabel,color,label):
    lows = []
    highs = []
    for c in np.arange(HDI_min,HDI_max+0.01,0.01):
        low, high = credible(DF[parameter],c)
        lows.append(low)
        highs.append(high)
    
    
    plt.fill_between(np.arange(HDI_min,HDI_max+0.01,0.01),highs,lows,color=color,alpha=0.5,label=label)
    
    plt.xlabel("HDI",fontsize=14)
    plt.ylabel(xlabel,fontsize=14)
    plt.grid(alpha=0.3)
    plt.tight_layout()



def sctr_posterior(DF,ALPHA, size, N):

    alpha_samples = np.array(DF[ALPHA].tail(N))
    scattering_pdfs = np.empty((len(alpha_samples), 4, n_loss), dtype=float)
    
    for alpha_index, alpha_value in enumerate(alpha_samples):
        f1 = np.asarray(broad_one_scattering(energy_losses, alpha_value), dtype=float)
        f2 = np.maximum(fftconvolve(f1, f1, mode="full")[:n_loss] * d_energy_loss, 0.0)
        f3 = np.maximum(fftconvolve(f2, f1, mode="full")[:n_loss] * d_energy_loss, 0.0)
        f4 = np.maximum(fftconvolve(f3, f1, mode="full")[:n_loss] * d_energy_loss, 0.0)
    
        scattering_pdfs[alpha_index] = np.stack((P_s_angular[1] * f1,
                                                 P_s_angular[2] * f2,
                                                 P_s_angular[3] * f3,
                                                 P_s_angular[4] * f4))
    
    scattering_samples = np.sum(scattering_pdfs, axis=1)
    
    
    plt.figure(figsize=size)
    
    for i in range(len(alpha_samples)):
        plt.plot(energy_losses, scattering_samples[i], '-', linewidth=0.3, color='grey', alpha=0.1)
    plt.plot(0, 0, '-', linewidth=1, color='grey', alpha=1, label=r'Posterior sampled curves')
    
    plt.plot(energy_losses, scattering_prior, '-', linewidth=2, color='C3', label=r'Prior central curve')

    
    plt.xlabel('Energy loss ε [eV]', fontsize=14)
    plt.ylabel('Probability density [eV⁻¹]', fontsize=14)
    
    def x_transform(x):
        x = np.asarray(x)
        return np.select(
            [x < 10, (x >= 10) & (x <= 30), x > 30],
            [
                4 * x / 10,
                4 + 24 * (x - 10) / 20,
                28 + 12 * (x - 30) / 50
            ]
        )
    
    def x_inverse(y):
        y = np.asarray(y)
        return np.select(
            [y < 4, (y >= 4) & (y <= 28), y > 28],
            [
                2.5 * y,
                10 + (y - 4) * 20 / 24,
                30 + (y - 28) * 50 / 12
            ]
        )
    
    plt.xscale('function', functions=(x_transform, x_inverse))
    plt.xlim(0, 80)
    plt.xticks([0,10,15,20,25,30,40,50,60,70,80], fontsize=11)
    
    plt.yticks(fontsize=11)
    
    plt.grid(alpha=0.3)
    plt.tight_layout()

def hist_plot_FSD(DF, parameter, model, mu, xlabel, unitis, bins, size):
    """Plot FSD posterior parameters using CmdStanPy's column naming."""
    plt.figure(figsize=size)

    if mu:
        # The first component mean is fixed at 1.7 eV in all models.
        columns = [f"mu_c{i}" for i in (2, 3, 4)]
        for i, column in enumerate(columns, start=1):
            if column in DF.columns:
                plt.hist(DF[column], bins=bins, density=True,
                         color=f"C{i}", alpha=0.6, label=f"C{i+1}")
        plt.axvline(1.7, lw=2, color="C0", label="C1 fixed")
    else:
        columns = stan_vector_columns(DF.columns, parameter)
        if len(columns) != 4:
            raise ValueError(
                f"Expected four posterior columns for {parameter}; found {columns}."
            )
        for i, column in enumerate(columns):
            plt.hist(DF[column], bins=bins, density=True,
                     color=f"C{i}", alpha=0.6, label=f"C{i+1}")

    plt.xticks(fontsize=11)
    plt.xlabel(xlabel, fontsize=14)
    plt.yticks(fontsize=11)
    plt.ylabel("Density", fontsize=14)
    plt.grid(alpha=0.3)
    plt.legend(frameon=False)
    plt.tight_layout()


bins = 40

if MODEL_NUMBER == 1:

    hist_plot(df_fit, 'm2_nu', r"$m_{\nu}^2$ [eV$^2$]", "eV", bins, (5,3.5), 'C0')
    plt.axvspan(-0.19-0.21, -0.19+0.19, color='tab:red', alpha=0.15, linewidth=0, label=r'KATRIN $1\sigma$')
    x_min, x_max = credible(df_fit['m2_nu'],0.68)
    plt.axvline(x_min,linestyle='--',color='k')
    plt.axvline(x_max,linestyle='--',color='k',label=r'68% HDI')
    plt.legend(frameon=False, fontsize='small', loc='upper right')
    plt.savefig( DIR_PLOTS / "hist_m2nu.png", dpi=300, bbox_inches='tight')
    plt.close()

    # =======================================================================================
    plt.figure(figsize=(5,3.5)) 
    HDI_plot(df_fit, "m2_nu", 0.1, 0.9,  r"$m_{\nu}^2$ [eV$^2$]",'k','')
    plt.savefig( DIR_PLOTS / "HDI_m2nu.png", dpi=300, bbox_inches='tight')
    plt.close()

    # =======================================================================================
    hist_plot(df_fit, 'E0_offset', r"$E_0$ offset [eV]", "eV", bins, (5,3.5), 'C0')
    plt.axvspan((18573.66-0.01) - 18574, (18573.66+0.01) - 18574, color='tab:red', alpha=0.15, linewidth=0, label=r'KATRIN $1\sigma$')
    x_min, x_max = credible(df_fit['E0_offset'],0.68)
    plt.axvline(x_min,linestyle='--',color='k')
    plt.axvline(x_max,linestyle='--',color='k',label=r'68% HDI')
    plt.legend(frameon=False, fontsize='small', loc='upper right')
    plt.savefig( DIR_PLOTS / "hist_E0.png", dpi=300, bbox_inches='tight')
    plt.close()

    # ======================================================================================= 
    

else:
    hist_plot(df_fit, 'm_nu', r"$m_{\nu}$ [eV]", "eV", bins, (5,3.5), 'C0')
    plt.axvspan(0, 0.45, color='tab:red', alpha=0.15, linewidth=0, label=r'KATRIN upper limit')
    x_min, x_max = credible(df_fit['m_nu'],0.9)
    plt.axvline(x_min,linestyle='--',color='k')
    plt.axvline(x_max,linestyle='--',color='k',label=r'90% HDI')
    plt.legend(frameon=False, fontsize='small', loc='upper right')
    plt.savefig( DIR_PLOTS / "hist_mnu.png", dpi=300, bbox_inches='tight')
    plt.close()
    
    # =======================================================================================
    plt.figure(figsize=(5,3.5)) 
    HDI_plot(df_fit, "m_nu", 0.1, 0.9,  r"$m_{\nu}$ [eV]",'k','')
    plt.savefig( DIR_PLOTS / "HDI_mnu.png", dpi=300, bbox_inches='tight')
    plt.close()

    # =======================================================================================
    hist_plot(df_fit, 'E0_offset', r"$E_0$ offset [eV]", "eV", bins, (5,3.5), 'C0')
    plt.axvspan((18573.66-0.01) - 18574, (18573.66+0.01) - 18574, color='tab:red', alpha=0.15, linewidth=0, label=r'KATRIN $1\sigma$')
    x_min, x_max = credible(df_fit['E0_offset'],0.68)
    plt.axvline(x_min,linestyle='--',color='k')
    plt.axvline(x_max,linestyle='--',color='k',label=r'68% HDI')
    plt.legend(frameon=False, fontsize='small', loc='upper right')
    plt.xticks(np.arange(-0.38,-0.22,0.03))
    plt.savefig( DIR_PLOTS / "hist_E0.png", dpi=300, bbox_inches='tight')
    plt.close()

if MODEL_NUMBER != 3:
    # =======================================================================================
    hist_plot(df_fit, 'alpha', r"$\alpha$", "eV", bins, (5,3.5), 'C0')
    x_min, x_max = credible(df_fit['alpha'],0.68)
    plt.axvline(x_min,linestyle='--',color='k')
    plt.axvline(x_max,linestyle='--',color='k',label=r'68% HDI')
    a, b = -1, 1
    mu, sigma = 0, 1
    alpha, beta = (a - mu) / sigma, (b - mu) / sigma
    x = np.linspace(a, b, 500)
    y = truncnorm.pdf(x, alpha, beta, loc=mu, scale=sigma)
    plt.plot(x,y,'--',color='C3',label='Prior') 
    plt.legend(frameon=False, fontsize='small', loc='upper right')
    plt.xlim(-1,0.2)
    plt.savefig( DIR_PLOTS / "hist_alpha.png", dpi=300, bbox_inches='tight')
    plt.close()

   
   
    # =======================================================================================
    sctr_posterior(df_fit,"alpha",(10, 3.5),4000)
    f1 = np.asarray(broad_one_scattering(energy_losses, alpha_MAP[0]), dtype=float)
    f2 = np.maximum(fftconvolve(f1, f1, mode="full")[:n_loss] * d_energy_loss, 0.0)
    f3 = np.maximum(fftconvolve(f2, f1, mode="full")[:n_loss] * d_energy_loss, 0.0)
    f4 = np.maximum(fftconvolve(f3, f1, mode="full")[:n_loss] * d_energy_loss, 0.0)
    scattering_MAP = P_s_angular[1] * f1 + P_s_angular[2] * f2 + P_s_angular[3] * f3 + P_s_angular[4] * f4
    plt.plot(energy_losses, scattering_MAP, '--', linewidth=1.7, color='k', label=r'MAP curve')
    plt.legend()
    plt.savefig( DIR_PLOTS / "scattering_loss_function.png", dpi=300, bbox_inches='tight')
    plt.close()
   

    hist_plot_FSD(df_fit, 'pesos_campanas',MODEL_NUMBER,False, r"Component weight", "", bins, (5,3.5))
    alpha_p = 2500 * np.array([0.70, 0.13, 0.12, 0.05])
    N = 100_000
    prior_samples = np.random.dirichlet(alpha_p, size=N)
    for i in range(4):
        kde = gaussian_kde(prior_samples[:, i])
        x = np.linspace(0, 0.75, 500)
        plt.plot(x, kde(x), '--')
    plt.plot(0,0,'--',color='C0',label='Prior')    
    def forward(x):
        return np.where(x < 0.2, x, np.where(x < 0.65, 0.2 + (x-0.2)*0.1, 0.24 + (x-0.65)))
    def inverse(x):
        return np.where(x < 0.2, x, np.where(x < 0.24, 0.2 + (x-0.2)/0.1, 0.65 + (x-0.24)))
    plt.gca().set_xscale('function', functions=(forward, inverse))
    plt.xlim(0, 0.75)
    plt.xticks([0,0.1,0.2,0.6,0.7],fontsize=11)
    plt.yticks(fontsize=11)
    plt.legend()
    plt.savefig( DIR_PLOTS / "FSD_weight.png", dpi=300, bbox_inches='tight')
    plt.close()

    # =======================================================================================
    hist_plot_FSD(df_fit, 'sigma_intrinseco',MODEL_NUMBER,False, r"Component sigma [eV]", "eV", bins, (5,3.5))
    x = np.linspace(0,6,500)
    y1 = norm.pdf(x, 0.45, 0.05) 
    y2 = norm.pdf(x, 1.73, 0.15) 
    y3 = norm.pdf(x, 2.30, 0.20) 
    y4 = norm.pdf(x, 4.50, 0.40) 
    plt.plot(x,y1,'--',color='C0')
    plt.plot(x,y2,'--',color='C1')
    plt.plot(x,y3,'--',color='C2')
    plt.plot(x,y4,'--',color='C3')
    plt.plot(0,0,'--',color='C0',label='Prior')
    plt.legend()
    plt.savefig( DIR_PLOTS / "FSD_sigma.png", dpi=300, bbox_inches='tight')
    plt.close()

    # =======================================================================================
    hist_plot_FSD(df_fit, 'mu_c',MODEL_NUMBER,True, r"Component energy [eV]", "eV", bins, (5,3.5))
    x = np.linspace(0,80,1000)
    y2 = norm.pdf(x, 28.0, 1/3) 
    y3 = norm.pdf(x, 36.0, 1/3) 
    y4 = norm.pdf(x, 68.0, 1/3) 
    plt.plot(x,y2,'--',color='C1')
    plt.plot(x,y3,'--',color='C2')
    plt.plot(x,y4,'--',color='C3')
    plt.plot(30,0,'--',color='C1',label='Prior')
    def forward(x):
        return np.interp(x, [1, 2, 25, 40, 65, 70, 80], [0, 0.5, 1, 3.2, 3.4, 4.4, 4.5])
    def inverse(x):
        return np.interp(x, [0, 0.5, 1.5, 1.7, 3.2, 3.4, 4.4, 4.5], [0, 1, 2, 25, 40, 65, 70, 80])
    plt.gca().set_xscale('function', functions=(forward, inverse))
    plt.xlim(1, 80)
    plt.xticks([1,2,20,30,60,70], fontsize=11)
    plt.legend()
    plt.savefig( DIR_PLOTS / "FSD_mu.png", dpi=300, bbox_inches='tight')
    plt.close()

# =======================================================================================
plt.figure(figsize=(6, 4))
if MODEL_NUMBER == 1:
    x_data = df_fit['m2_nu']
    x_label = r"$m_\nu^2$ [eV$^2$]"
    filename = "E0_m2nu_alpha.png"
    use_alpha = True
    plt.xticks(np.arange(-1,1.5,0.5))
elif MODEL_NUMBER == 2:
    x_data = df_fit['m_nu']
    x_label = r"$m_\nu$ [eV]"
    filename = "E0_mnu_alpha.png"
    use_alpha = True
else:
    x_data = df_fit['m_nu']
    x_label = r"$m_\nu$ [eV]"
    filename = "E0_mnu.png"
    use_alpha = False
if use_alpha:
    scatter = plt.scatter(x_data, df_fit['E0_offset'], c=df_fit['alpha'], marker='.', s=20, alpha=1, cmap='jet', vmin=-1, vmax=0)
    cbar = plt.colorbar(scatter)
    cbar.set_label(r'$\alpha$', fontsize=14, rotation=0, labelpad=15)
else:
    plt.scatter(x_data, df_fit['E0_offset'], c='C0', marker='.', s=20, alpha=1)
plt.ylabel(r"$E_0$ offset [eV]", fontsize=14)
plt.xlabel(x_label, fontsize=14)
plt.tight_layout()
plt.savefig(DIR_PLOTS / filename, dpi=300, bbox_inches='tight')
plt.close()

# =======================================================================================
FSD_posterior(df_fit,(10, 3.5), 500,MODEL_NUMBER)
Pf_MAP = FSD_distribution(fsd_MAP)
plt.plot(V_f, Pf_MAP, '--', linewidth=1.7, color='k', label=r'MAP curve')
plt.legend()
plt.savefig( DIR_PLOTS / "FSD.png", dpi=300, bbox_inches='tight')
plt.close()


