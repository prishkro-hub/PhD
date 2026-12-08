import sys
import time
from pathlib import Path

import emcee
import numpy as np
import pandas as pd
from schwimmbad import MPIPool
from scipy.interpolate import RegularGridInterpolator

# =====================================
# 1. DIRECTORY & CONFIGURATION
# =====================================
# Inject the root 'Scripts' directory into Python's path and import the config
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from project_config import get_fitted_stage_params, get_paths, snapshot_config

# Fetch paths for the currently active route
cfg = get_paths()

DATA_DIR = cfg["data_dir"]
FIT_DIR = cfg["fit_dir"]
SPATIAL_MODE = cfg["spatial_mode"]

GRID_FILE = cfg["tau_grid"]

# Outputs
BACKEND_FILE = cfg["tau_backend"]
CSV_CHAIN_FILE = cfg["tau_chain"]

bg_fit = get_fitted_stage_params("tan_tau0_results")
LOG_TAN_BG_MED = float(bg_fit["log10_tan_bg"])
LOG_TAN_BG_SIG_M = float(bg_fit["tan_bg_sig_m"])
LOG_TAN_BG_SIG_P = float(bg_fit["tan_bg_sig_p"])

tau_cfg = cfg["tau"]
USE_LEGACY_GAUSSIAN_PRIORS = tau_cfg["use_gamma1_prior"]

# MCMC Hyperparameters
N_DIM = 4
N_WALKERS = tau_cfg["n_walkers"]
N_STEPS = tau_cfg["n_steps"]
N_BATCH = tau_cfg["n_batch"]

# =====================================
# 2. LOAD PRECOMPUTED GRID & SPLINE
# =====================================
grid_data = np.load(GRID_FILE)
p_grid = grid_data["p_grid"]
log_p_grid = np.log10(p_grid)
g_grid = grid_data["g_grid"]
loss_grid_full = grid_data["loss_grid"]

loss_data_full = grid_data["loss_data"]
nu_full = grid_data["nu"]
drive_full = grid_data["drive"]
n_ph_full = grid_data["n_ph"]
dE_dt_full = grid_data["dE_dt"]

# Dynamic MCMC mask
nu_cut = tau_cfg.get("nu_cut", np.inf)
sweep_cut = tau_cfg.get("sweep_cut_VHz", np.inf)    # optional V_bias * nu_cutoff
pwr_min = tau_cfg.get("pwr_min", -np.inf)
pwr_max = tau_cfg.get("pwr_max", np.inf)
v_bias = float(cfg["V_bias"])

fit_mask = (
    (nu_full <= nu_cut)
    & ((v_bias * nu_full) <= sweep_cut)
    & (drive_full >= pwr_min)
    & (drive_full <= pwr_max)
)

if not np.any(fit_mask):
    raise ValueError("fit_mask selected 0 points; check nu_cut, sweep_cut_VHz, and power bounds.")

loss_grid = loss_grid_full[:, :, fit_mask]  # shape: (N_p, N_g, N_active)
loss_data = loss_data_full[fit_mask]
nu_data = nu_full[fit_mask]
drive_data = drive_full[fit_mask]
n_ph_data = n_ph_full[fit_mask]
dE_dt_data = dE_dt_full[fit_mask]

# Dynamic sigma (std of point-to-point diff along n_ph)
SIGMA_DATA = np.zeros_like(loss_data)
for nu in np.unique(nu_data):
    mask = (nu_data == nu)
    order = np.argsort(n_ph_data[mask])
    y_sorted = loss_data[mask][order]
    if len(y_sorted) > 2:
        local_sigma = max(np.std(np.diff(y_sorted, n=2)) / np.sqrt(6.0), tau_cfg["sigma_min_floor"])
    else:
        local_sigma = tau_cfg["sigma_single_fallback"]
    SIGMA_DATA[mask] = local_sigma

# Cubic spline over uniform(log10(p), log10(Gamma_1)) axes
LOSS_SPLINE = RegularGridInterpolator(
    (log_p_grid, g_grid),
    loss_grid,
    method="cubic",
    bounds_error=False,
    fill_value=None # type: ignore
)

P_MIN, P_MAX = float(p_grid[0]), float(p_grid[-1])
G_MIN, G_MAX = float(g_grid[0]), float(g_grid[-1])

# =====================================
# 3. MCMC LOG PROBABILITY
# =====================================
def log_prior_split(x, med, sig_minus, sig_plus):
    """Continuous asymmetric Gaussian log-prior."""
    sigma = sig_minus if x < med else sig_plus
    if sigma <= 0:
        return 0.0
    return -0.5 * ((x - med) / sigma) ** 2

def log_probability(theta):
    p_val, log_k1_MHz, log_tan0, log_tan_bg = theta
    
    if not(P_MIN <= p_val <= P_MAX
           and G_MIN < log_k1_MHz < G_MAX
           and -6.0 < log_tan0 < -4.0
           and -7.0 < log_tan_bg < -5.0):
        return -np.inf

    tan0 = 10.0 ** log_tan0
    tan_bg = 10.0 ** log_tan_bg
    log_p = np.log10(p_val)

    unit_loss = LOSS_SPLINE(np.array([[log_p, log_k1_MHz]]))[0]
    model = tan_bg +  tan0 * unit_loss

    chi2 = np.sum(((loss_data - model) / SIGMA_DATA) ** 2)
    if np.isnan(chi2) or not np.isfinite(chi2):
        return -np.inf

    log_prob = -0.5 * chi2
    
    # Jeffreys Prior
    log_prob -= np.log(p_val)

    # Asymmetric tan_bg prior
    log_prob += log_prior_split(
        log_tan_bg, LOG_TAN_BG_MED, LOG_TAN_BG_SIG_M, LOG_TAN_BG_SIG_P
    )

    if USE_LEGACY_GAUSSIAN_PRIORS:
        log_prob += -0.5 * ((log_k1_MHz - 0.7) / 0.5) ** 2
        
    return log_prob
        
# =====================================
# 4. MPI EXECUTION
# =====================================
if __name__ == "__main__":
    with MPIPool() as pool:
        if not pool.is_master():
            pool.wait()
            sys.exit(0)

        print(
            f"[MCMC MASK] Active points: {np.sum(fit_mask)}/{len(loss_data_full)} "
            f"(nu <= {nu_cut:g} Hz, V*nu <= {sweep_cut:g} V*Hz, power in [{pwr_min}, {pwr_max}] dBm)",
            flush=True,
        )

        # Snapshot exact startup configs before any long MCMC run starts
        snapshot_config(FIT_DIR, tag="tau_fit")  # use tag="tau_fit" in tau_fit.py

        print(
            f"--- STARTING BG + TAU-LOSS MCMC ({SPATIAL_MODE}), "
            # f"Powers [{PWR_MIN:.0f}, {PWR_MAX:.0f}] dBm, "
            f"N={len(loss_data)} ---",
            flush=True
        )
        # print(f"--- STARTING SPLINE_ACCELERATED LOSS MCMC ({SPATIAL_MODE}) ---", flush=True)

        backend = emcee.backends.HDFBackend(str(BACKEND_FILE))
        backend.reset(N_WALKERS, N_DIM)

        p0_center = np.array([15.0, 0.2, -5.05, LOG_TAN_BG_MED])
        jitter = np.array([1.5, 0.15, 0.05, 0.05])

        max_attempts = 10000
        p0 = []
        for w in range(N_WALKERS):
            for _ in range(max_attempts):
                pos = p0_center + jitter * np.random.randn(N_DIM)
                if np.isfinite(log_probability(pos)):
                    p0.append(pos)
                    break
            else:
                raise RuntimeError(f"Failed to initialize walker {w} after {max_attempts} attempts.")

        sampler = emcee.EnsembleSampler(
            N_WALKERS, N_DIM, log_probability,
            moves=[
                (emcee.moves.StretchMove(a=3.5), 0.7),
                (emcee.moves.DEMove(), 0.2),
                (emcee.moves.DESnookerMove(), 0.1)
            ],
            pool=pool,
            backend=backend
        )

        state, start_time = p0, time.time()
        prev_accepted = np.zeros(N_WALKERS)  # Track rolling acceptance

        for batch_start in range(0, N_STEPS, N_BATCH):
            state, prob, rstate = sampler.run_mcmc(
                state,
                N_BATCH,
                progress=False,
                skip_initial_state_check=(batch_start > 0)
            ) # type: ignore

            # Calculate this batch's rolling acceptance rate
            current_accepted = sampler.backend.accepted
            batch_accepted = current_accepted - prev_accepted
            rolling_acc = np.mean(batch_accepted) / N_BATCH
            
            # Update for the next iteration
            prev_accepted = current_accepted.copy()

            elapsed = (time.time() - start_time) / 60
            print(
                f"Completed {batch_start + N_BATCH}/{N_STEPS} steps | "
                f"Rolling Acc: {rolling_acc:.3f} | "
                f"Cumulative Acc: {np.mean(sampler.acceptance_fraction):.3f} | "
                f"Time: {elapsed:.2f} mins",
                flush=True
            )

        # Export post-burnin chain to CSV for compatibility with existing scripts
        burn_in = N_STEPS // 4
        flat_chain = sampler.get_chain(discard=burn_in, flat=True)
        flat_probs = sampler.get_log_prob(discard=burn_in, flat=True)

        df_out = pd.DataFrame({
            "p_val": flat_chain[:, 0], # type: ignore
            "log_k1_MHz": flat_chain[:, 1], # type: ignore
            "log_tan0": flat_chain[:, 2], # type: ignore
            "log_tan_bg": flat_chain[:, 3], # type: ignore
            "log_prob": flat_probs
        })
        df_out.to_csv(CSV_CHAIN_FILE, index=False)
        print(f"--- LOSS FIT COMPLETE | Saved HDF5 & CSV to {FIT_DIR} ---", flush=True)
