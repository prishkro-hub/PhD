import os
import sys
import time
from pathlib import Path

import emcee
import numpy as np
import pandas as pd
from schwimmbad import MPIPool
from scipy.interpolate import RegularGridInterpolator
from scipy.special import exp1

# =====================================
# 1. DIRECTORY & CONFIGURATION
# =====================================
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from project_config import get_fitted_stage_params, get_paths, snapshot_config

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
USE_GAMMA1_PRIOR = s_cfg["use_gamma1_prior"]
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
def _calc_tan_s0_env(Eb_array, A, B, C, D):
    out = np.zeros_like(Eb_array, dtype=np.float64)
    pos = Eb_array > 0.0
    if np.any(pos):
        u0 = D / Eb_array[pos]
        u1 = u0 * np.exp(2.0 * C)
        out[pos] = A * np.exp(B * 0.5 * (exp1(u0) - exp1(u1)))
    return out


# Sync 1D y_S, y_tau_mem, dE_dt, and tan_S0 from the active pass (keeps shared s_grid.npz read-only)
PROC_CSV = Path(cfg["processed_csv"])
if PROC_CSV.exists():
    df_proc = pd.read_csv(PROC_CSV)
    df_proc.columns = df_proc.columns.str.strip()
    df_v = (
        df_proc["voltage"].astype(str).to_numpy()
        if "voltage" in df_proc.columns
        else np.full(len(df_proc), TARGET_VOLTAGES[0], dtype=str)
    )
    df_p = df_proc["power"].to_numpy(dtype=np.float64)
    df_nu = df_proc["bias_frequency"].to_numpy(dtype=np.float64)
    df_yS = df_proc["y_S"].to_numpy(dtype=np.float64)
    df_eb = df_proc["dE_dt"].to_numpy(dtype=np.float64)
    df_mem = (
        df_proc["y_tau_mem"].to_numpy(dtype=np.float64)
        if "y_tau_mem" in df_proc.columns
        else np.zeros(len(df_proc), dtype=np.float64)
    )

    LOSS_FULL = np.empty(len(PWR_FULL), dtype=np.float64)
    Y_MEM_FULL = np.empty(len(PWR_FULL), dtype=np.float64)
    EB_FULL = np.empty(len(PWR_FULL), dtype=np.float64)
    for k in range(len(PWR_FULL)):
        f_nu = float(NU_FULL[k])
        hits = np.where(
            (df_v == VOLT_FULL[k])
            & (np.abs(df_p - PWR_FULL[k]) <= 0.25)
            & (np.abs(df_nu - f_nu) <= max(0.05 * f_nu, 1e-6))
        )[0]
        if len(hits) == 0:
            raise ValueError(
                f"[{cfg['pass_tag']}] Missing ({VOLT_FULL[k]}, P={PWR_FULL[k]}, nu={f_nu}) in {PROC_CSV}"
            )
        LOSS_FULL[k] = float(np.median(df_yS[hits]))
        Y_MEM_FULL[k] = float(np.median(df_mem[hits]))
        EB_FULL[k] = float(np.median(df_eb[hits]))

    s0_fit = get_fitted_stage_params("tan_s0_results")
    TAN_S0_FULL = np.zeros(len(EB_FULL), dtype=np.float64)
    for v_tag in np.unique(VOLT_FULL):
        m = VOLT_FULL == v_tag
        suffix = f"_{v_tag}" if f"log10_A_param_{v_tag}" in s0_fit else ""
        TAN_S0_FULL[m] = _calc_tan_s0_env(
            EB_FULL[m],
            10.0 ** float(s0_fit[f"log10_A_param{suffix}"]),
            float(s0_fit[f"B_param{suffix}"]),
            float(s0_fit[f"C_param{suffix}"]),
            10.0 ** float(s0_fit[f"log10_D_param{suffix}"]),
        )
    HAS_Y_MEM = bool(np.any(Y_MEM_FULL > 0.0))
elif cfg["pass_num"] > 1:
    raise FileNotFoundError(
        f"[{cfg['pass_tag']}] Expected active-pass processed_compute.csv at {PROC_CSV}; "
        "run tau_compute.py for this pass before S_fit.py."
    )
else:
    Y_MEM_FULL = (
        grid_archive["y_tau_mem"].astype(np.float64)
        if "y_tau_mem" in grid_archive
        else np.zeros_like(LOSS_FULL)
    )
    HAS_Y_MEM = ("y_tau_mem" in grid_archive) and bool(np.any(Y_MEM_FULL > 0.0))

# Empirical per-(voltage, nu) unsaturated baseline from low-power points (eliminates tan_S0 envelope tilt)
USE_EMPIRICAL_TAN_S0 = s_cfg.get("use_empirical_tan_s0", True)
LOW_PWR_CUT = float(s_cfg.get("low_pwr_norm_max", -60.0))
MEM_FRAC_MAX = float(s_cfg.get("mem_frac_max", 0.15))
S_DOM_FRAC_MIN = float(s_cfg.get("s_dom_frac_min", 0.30))
MEM_SYS_WEIGHT = float(s_cfg.get("mem_sys_weight", 0.5))

TAN_S0_REF_FULL = TAN_S0_FULL.copy()
if USE_EMPIRICAL_TAN_S0:
    for v_tag in np.unique(VOLT_FULL):
        mv = VOLT_FULL == v_tag
        for f_nu in np.unique(NU_FULL[mv]):
            mf = mv & np.isclose(NU_FULL, f_nu)
            m_low = mf & (PWR_FULL <= LOW_PWR_CUT)
            if np.any(m_low):
                med = float(np.median(LOSS_FULL[m_low]))
                if med > 0.0:
                    TAN_S0_REF_FULL[mf] = med

TAN0_TAU = 0.0
if S_DOM_FRAC_MIN > 0.0:
    tau_fit_ref = get_fitted_stage_params("tau_results")
    TAN0_TAU = 10.0 ** float(tau_fit_ref["log10_tan0"])

MEM_FRAC_FULL = Y_MEM_FULL / np.maximum(TAN_S0_REF_FULL, 1e-12)

fit_mask = (
    (PWR_FULL >= PWR_MIN)
    & (PWR_FULL <= PWR_MAX)
    & ((VBIAS_FULL * NU_FULL) >= SWEEP_MIN_VHZ)
    & (TAN_S0_REF_FULL > 0.0)
    & (TAN_S0_REF_FULL >= S_DOM_FRAC_MIN * TAN0_TAU)
)
if HAS_Y_MEM and MEM_FRAC_MAX > 0.0:
    fit_mask &= MEM_FRAC_FULL <= MEM_FRAC_MAX

if not np.any(fit_mask):
    raise ValueError(
        f"S_fit mask selected 0 points; check pwr=[{PWR_MIN}, {PWR_MAX}], "
        f"sweep_min_VHz={SWEEP_MIN_VHZ}, mem_frac_max={MEM_FRAC_MAX}, s_dom_frac_min={S_DOM_FRAC_MIN}."
    )

LOSS_GRID = LOSS_GRID_FULL[:, :, fit_mask]
LOSS_DATA = LOSS_FULL[fit_mask]
TAN_S0_DATA = TAN_S0_REF_FULL[fit_mask]
Y_MEM_DATA = Y_MEM_FULL[fit_mask]
NORM_LOSS_DATA = LOSS_DATA / TAN_S0_DATA
NU_DATA = NU_FULL[fit_mask]
PWR_DATA = PWR_FULL[fit_mask]
NPH_DATA = NPH_FULL[fit_mask]
VOLT_DATA = VOLT_FULL[fit_mask]

ACTIVE_VOLTS = sorted(np.unique(VOLT_DATA), key=lambda v: float(v.upper().replace("V", "")))
VOLT_MASKS = [VOLT_DATA == v for v in ACTIVE_VOLTS]
N_DIM = (2 + len(ACTIVE_VOLTS)) if PER_VOLTAGE_A else 3

# Dynamic sigma computed strictly within each (voltage, bias_frequency) slice
SIGMA_RAW = np.zeros_like(LOSS_DATA)
for v_tag in ACTIVE_VOLTS:
    v_mask = VOLT_DATA == v_tag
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

SIGMA_TOT = np.sqrt(SIGMA_RAW ** 2 + (MEM_SYS_WEIGHT * Y_MEM_DATA) ** 2)
SIGMA_NORM = SIGMA_TOT / np.maximum(TAN_S0_DATA, 1e-12)

LOSS_SPLINE = RegularGridInterpolator(
    (LOG_P_GRID, G_GRID),
    LOSS_GRID,
    method="cubic",
    bounds_error=False,
    fill_value=None,  # type: ignore
)

P_MIN, P_MAX = float(P_GRID[0]), float(P_GRID[-1])
G_MIN, G_MAX = float(G_GRID[0]), float(G_GRID[-1])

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
        chi2 = np.sum(((LOSS_DATA - model) / SIGMA_TOT) ** 2)

    if not np.isfinite(chi2):
        return -np.inf

    log_prob = -0.5 * chi2
    log_prob += -0.5 * np.sum(((a_vals - 1.0) / 0.015) ** 2)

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
            f"--- STARTING HIGH-POWER S-LOSS MCMC [{mode_label} | {cfg["pass_tag"]}] ({SPATIAL_MODE}), "
            f"Powers [{PWR_MIN:.0f}, {PWR_MAX:.0f}] dBm, N={len(LOSS_DATA)}/{len(LOSS_FULL)} ---",
            flush=True,
        )

        print(
            f"  Selection: sweep_min_VHz={SWEEP_MIN_VHZ:g} | empirical_tan_s0={USE_EMPIRICAL_TAN_S0} | "
            f"has_y_mem={HAS_Y_MEM} (mem<= {MEM_FRAC_MAX:g}, sys_w={MEM_SYS_WEIGHT:g}, s_dom>={S_DOM_FRAC_MIN:g}*tan0)",
            flush=True,
        )
        for v_tag in ACTIVE_VOLTS:
            for f_nu in np.unique(NU_DATA[VOLT_DATA == v_tag]):
                ms = (VOLT_DATA == v_tag) & np.isclose(NU_DATA, f_nu)
                p_rng = (float(np.min(PWR_DATA[ms])), float(np.max(PWR_DATA[ms])))
                max_mf = float(np.max(Y_MEM_DATA[ms] / np.maximum(TAN_S0_DATA[ms], 1e-12)))
                print(
                    f"    [{v_tag}] nu={f_nu*1e-3:6.1f} kHz | N={np.sum(ms):2d} | "
                    f"P=[{p_rng[0]:.0f}..{p_rng[1]:.0f}] dBm | max mem/tanS0={max_mf:.3f}",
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
