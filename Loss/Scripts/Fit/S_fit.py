import os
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
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from project_config import get_paths, snapshot_config

cfg = get_paths()
IS_JOINT = cfg["is_joint"]
TARGET_VOLTAGES = cfg["voltages"]
FIT_DIR = cfg["fit_dir"]
SPATIAL_MODE = cfg["spatial_mode"]

GRID_FILE = cfg["s_grid"]
BACKEND_FILE = cfg["s_backend"]
CSV_CHAIN_FILE = cfg["s_chain"]

s_cfg = cfg["s_tls"]
PWR_MIN = s_cfg["pwr_min"]
PWR_MAX = s_cfg["pwr_max"]
SWEEP_MIN_VHZ = s_cfg.get("sweep_min_VHz", 0.0)

FIT_NORMALIZED_RATIO = s_cfg["fit_normalized_ratio"]
USE_P_PRIOR = s_cfg["use_p_prior"]
PRIOR_P_MEAN = s_cfg["prior_p_mean"]
PRIOR_P_STD = s_cfg["prior_p_std"]
USE_GAMMA1_PRIOR = False #s_cfg["use_gamma1_prior"]
PRIOR_LOG_K1_MEAN = s_cfg["prior_log_k1_mean"]
PRIOR_LOG_K1_STD = s_cfg["prior_log_k1_std"]

# Optional per-voltage A nuisance factor (default 0 -> shared A_val, N_DIM = 3)
PER_VOLTAGE_A = IS_JOINT and (os.environ.get("PER_VOLTAGE_A", "0").strip() == "1")

N_WALKERS = s_cfg["n_walkers"]
N_STEPS = s_cfg["n_steps"]
N_BATCH = s_cfg["n_batch"]

# =====================================
# 2. LOAD PRECOMPUTED GRID, MASK & SPLINE
# =====================================
grid_archive = np.load(GRID_FILE, allow_pickle=True)
P_GRID = grid_archive["p_grid"]
LOG_P_GRID = np.log10(P_GRID)
G_GRID = grid_archive["g_grid"]

PWR_FULL = grid_archive["power"]
NU_FULL = grid_archive["nu"]
LOSS_GRID_FULL = grid_archive["loss_grid"]
LOSS_FULL = grid_archive["loss_data"]
TAN_S0_FULL = grid_archive["tan0_data"]
NPH_FULL = grid_archive["n_ph"]
VOLT_FULL = (
    grid_archive["voltage"].astype(str)
    if "voltage" in grid_archive
    else np.full(len(LOSS_FULL), TARGET_VOLTAGES[0], dtype=str)
)
VBIAS_FULL = (
    grid_archive["V_bias"].astype(np.float64)
    if "V_bias" in grid_archive
    else np.full(len(LOSS_FULL), float(cfg["V_bias"]), dtype=np.float64)
)

fit_mask = (
    (PWR_FULL >= PWR_MIN)
    & (PWR_FULL <= PWR_MAX)
    & ((VBIAS_FULL * NU_FULL) >= SWEEP_MIN_VHZ)
)
if not np.any(fit_mask):
    raise ValueError(
        f"S_fit mask selected 0 points; check pwr=[{PWR_MIN}, {PWR_MAX}] and sweep_min_VHz={SWEEP_MIN_VHZ}."
    )

LOSS_GRID = LOSS_GRID_FULL[:, :, fit_mask]
LOSS_DATA = LOSS_FULL[fit_mask]
TAN_S0_DATA = TAN_S0_FULL[fit_mask]
NORM_LOSS_DATA = LOSS_DATA / TAN_S0_DATA
NU_DATA = NU_FULL[fit_mask]
NPH_DATA = NPH_FULL[fit_mask]
VOLT_DATA = VOLT_FULL[fit_mask]

ACTIVE_VOLTS = sorted(np.unique(VOLT_DATA), key=lambda v: float(v.upper().replace("V", "")))
VOLT_MASKS = [VOLT_DATA == v for v in ACTIVE_VOLTS]
N_DIM = (2 + len(ACTIVE_VOLTS)) if PER_VOLTAGE_A else 3

# Dynamic sigma computed strictly within each (voltage, bias_frequency) slice
SIGMA_RAW = np.zeros_like(LOSS_DATA)
for v_tag in ACTIVE_VOLTS:
    v_mask = (VOLT_DATA == v_tag)
    for nu in np.unique(NU_DATA[v_mask]):
        m = v_mask & (NU_DATA == nu)
        order = np.argsort(NPH_DATA[m])
        y_sorted = LOSS_DATA[m][order]
        if len(y_sorted) > 2:
            local_sigma = max(
                float(np.std(np.diff(y_sorted, n=2)) / np.sqrt(6.0)),
                s_cfg["sigma_min_floor"],
            )
        elif len(y_sorted) == 2:
            local_sigma = max(
                float(abs(y_sorted[1] - y_sorted[0]) / np.sqrt(2.0)),
                s_cfg["sigma_min_floor"],
            )
        else:
            local_sigma = s_cfg.get("sigma_single_fallback", 2.5e-7)
        SIGMA_RAW[m] = local_sigma

SIGMA_NORM = SIGMA_RAW / np.maximum(TAN_S0_DATA, 1e-12)

LOSS_SPLINE = RegularGridInterpolator(
    (LOG_P_GRID, G_GRID),
    LOSS_GRID,
    method="cubic",
    bounds_error=False,
    fill_value=None,  # type: ignore
)

P_MIN, P_MAX = float(P_GRID[0]), float(P_GRID[-1])
G_MIN, G_MAX = float(G_GRID[0]), min(float(G_GRID[-1]), 3.75)

# =====================================
# 3. MCMC LOG PROBABILITY
# =====================================
def log_probability(theta):
    p_val, log_k1_MHz = theta[0], theta[1]
    a_vals = theta[2:]

    if not (P_MIN <= p_val <= P_MAX and G_MIN < log_k1_MHz < G_MAX):
        return -np.inf
    if np.any((a_vals <= 0.8) | (a_vals >= 1.2)):
        return -np.inf

    unit_loss = LOSS_SPLINE(np.array([[np.log10(p_val), log_k1_MHz]]))[0]

    if PER_VOLTAGE_A:
        a_vec = np.empty_like(unit_loss)
        for idx, vm in enumerate(VOLT_MASKS):
            a_vec[vm] = a_vals[idx]
    else:
        a_vec = a_vals[0]

    if FIT_NORMALIZED_RATIO:
        model = a_vec * unit_loss
        chi2 = np.sum(((NORM_LOSS_DATA - model) / SIGMA_NORM) ** 2)
    else:
        model = a_vec * TAN_S0_DATA * unit_loss
        chi2 = np.sum(((LOSS_DATA - model) / SIGMA_RAW) ** 2)

    if not np.isfinite(chi2):
        return -np.inf

    log_prob = -0.5 * chi2
    log_prob += -0.5 * np.sum(((a_vals - 1.0) / 0.05) ** 2)

    if USE_P_PRIOR:
        log_prob += -0.5 * ((p_val - PRIOR_P_MEAN) / PRIOR_P_STD) ** 2
    if USE_GAMMA1_PRIOR:
        log_prob += -0.5 * ((log_k1_MHz - PRIOR_LOG_K1_MEAN) / PRIOR_LOG_K1_STD) ** 2

    return log_prob


# =====================================
# 4. MPI EXECUTION
# =====================================
if __name__ == "__main__":
    with MPIPool() as pool:
        if not pool.is_master():
            pool.wait()
            sys.exit(0)

        snapshot_config(FIT_DIR, tag="S_fit")

        mode_label = f"JOINT ({', '.join(ACTIVE_VOLTS)})" if IS_JOINT else f"SINGLE ({ACTIVE_VOLTS[0]})"
        print(
            f"--- STARTING HIGH-POWER S-LOSS MCMC [{mode_label}] ({SPATIAL_MODE}), "
            f"Powers [{PWR_MIN:.0f}, {PWR_MAX:.0f}] dBm, N={len(LOSS_DATA)}/{len(LOSS_FULL)} ---",
            flush=True,
        )

        backend = emcee.backends.HDFBackend(str(BACKEND_FILE))
        backend.reset(N_WALKERS, N_DIM)

        p_init = float(np.clip(80.0, P_MIN * 1.1, P_MAX * 0.9))
        g_init = float(np.clip(3.0, G_MIN + 0.1, G_MAX - 0.1))
        p0_center = np.array([p_init, g_init] + [1.0] * (N_DIM - 2))
        jitter = np.array([2.0, 0.03] + [0.005] * (N_DIM - 2))

        max_attempts = 10_000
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
                (emcee.moves.StretchMove(a=3.0), 0.5),
                (emcee.moves.DEMove(), 0.3),
                (emcee.moves.DESnookerMove(), 0.2),
            ],
            pool=pool,
            backend=backend,
        )

        state, start_time = p0, time.time()
        prev_accepted = np.zeros(N_WALKERS)

        for batch_start in range(0, N_STEPS, N_BATCH):
            state, prob, rstate = sampler.run_mcmc(
                state, N_BATCH, progress=False, skip_initial_state_check=(batch_start > 0)
            ) # type: ignore
            current_accepted = sampler.backend.accepted
            rolling_acc = np.mean(current_accepted - prev_accepted) / N_BATCH
            prev_accepted = current_accepted.copy()

            print(
                f"Completed {batch_start + N_BATCH}/{N_STEPS} steps | "
                f"Rolling Acc: {rolling_acc:.3f} | "
                f"Cumulative Acc: {np.mean(sampler.acceptance_fraction):.3f} | "
                f"Time: {(time.time() - start_time) / 60:.2f} mins",
                flush=True,
            )

        burn_in = N_STEPS // 4
        flat_chain = sampler.get_chain(discard=burn_in, flat=True)
        flat_probs = sampler.get_log_prob(discard=burn_in, flat=True)

        out_cols = {
            "p_val": flat_chain[:, 0], # type: ignore
            "log_k1_MHz": flat_chain[:, 1], # type: ignore
        }
        if PER_VOLTAGE_A:
            for idx, v_tag in enumerate(ACTIVE_VOLTS):
                out_cols[f"A_val_{v_tag}"] = flat_chain[:, 2 + idx] # type: ignore
        else:
            out_cols["A_val"] = flat_chain[:, 2] # type: ignore
        out_cols["log_prob"] = flat_probs

        pd.DataFrame(out_cols).to_csv(CSV_CHAIN_FILE, index=False)
        print(f"--- S-LOSS FIT COMPLETE | Saved HDF5 & CSV to {FIT_DIR} ---", flush=True)
