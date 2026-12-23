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
from project_config import get_fitted_stage_params, get_paths, snapshot_config

cfg = get_paths()
IS_JOINT = cfg["is_joint"]
TARGET_VOLTAGES = cfg["voltages"]
SPATIAL_MODE = cfg["spatial_mode"]
FIT_DIR = cfg["fit_dir"]
BACKEND_FILE = cfg["tau_backend"]
CSV_CHAIN_FILE = cfg["tau_chain"]
tau_cfg = cfg["tau"]

# Set PER_VOLTAGE_BG=1 to give each voltage its own nuisance log_tan_bg (N_DIM = 3 + N_V).
# Default (0 / False) shares log_tan_bg (N_DIM = 4), keeping full CSV compatibility with 4D analysis scripts.
PER_VOLTAGE_BG = IS_JOINT and (os.environ.get("PER_VOLTAGE_BG", "0").strip() == "1")
PASS_NUM = cfg["pass_num"]
SUBTRACT_PREV_S = (
    (PASS_NUM > 1)
    and (os.environ.get("PASS2_SUBTRACT_S", "1").strip() != "0")
)
PREV_FINAL_CSV = Path(get_paths(pass_num=PASS_NUM - 1)["final_csv"]) if SUBTRACT_PREV_S else None
USE_LEGACY_GAUSSIAN_PRIORS = tau_cfg["use_gamma1_prior"]

# MCMC Hyperparameters
N_VOLT = len(TARGET_VOLTAGES)
N_DIM = (3 + N_VOLT) if PER_VOLTAGE_BG else 4
N_WALKERS = tau_cfg["n_walkers"]
N_STEPS = tau_cfg["n_steps"]
N_BATCH = tau_cfg["n_batch"]

# =====================================
# 2. LOAD PRECOMPUTED GRID(S) & SPLINE(S)
# =====================================
def load_pass1_s_model(final_csv_path, volt_str, drive_arr, nu_arr):
    if not final_csv_path.exists():
        raise FileNotFoundError(
            f"PASS2_SUBTRACT_S=1 requested, but Pass-1 S_compute output not found: {final_csv_path}"
        )
    df_s = pd.read_csv(final_csv_path)
    df_s.columns = df_s.columns.str.strip()
    if "voltage" in df_s.columns:
        df_s = df_s[df_s["voltage"].astype(str) == volt_str]
    if df_s.empty:
        raise ValueError(f"No rows found for voltage='{volt_str}' in {final_csv_path}")

    s_pwr = df_s["power"].to_numpy(dtype=np.float64)
    s_nu = df_s["bias_frequency"].to_numpy(dtype=np.float64)
    s_yS = df_s["y_S"].to_numpy(dtype=np.float64)

    yS_matched = np.zeros_like(drive_arr, dtype=np.float64)
    for k in range(len(drive_arr)):
        f_nu = float(nu_arr[k])
        if f_nu <= 0.0:
            yS_matched[k] = 0.0
            continue
        mp = np.abs(s_pwr - drive_arr[k]) <= 0.25
        mf = np.abs(s_nu - f_nu) <= max(0.05 * f_nu, 1e-6)
        hits = np.where(mp & mf)[0]
        if len(hits) == 0:
            raise ValueError(
                f"[{volt_str}] Pass-2 S-subtraction could not match "
                f"(power={drive_arr[k]:.2f} dBm, nu={f_nu:g} Hz) in {final_csv_path}"
            )
        yS_matched[k] = float(np.median(s_yS[hits]))
    return yS_matched

def load_voltage_dataset(volt_str):
    v_cfg = get_paths(volt=volt_str)
    v_tau = v_cfg["tau"]
    v_bias = float(v_cfg["V_bias"])

    bg_fit = get_fitted_stage_params("tan_tau0_results", volt=volt_str)
    bg_med = float(bg_fit["log10_tan_bg"])
    bg_sig_m = float(bg_fit["tan_bg_sig_m"])
    bg_sig_p = float(bg_fit["tan_bg_sig_p"])

    grid_data = np.load(v_cfg["tau_grid"])
    p_grid = grid_data["p_grid"]
    log_p_grid = np.log10(p_grid)
    g_grid = grid_data["g_grid"]
    loss_grid_full = grid_data["loss_grid"]

    loss_data_full = grid_data["loss_data"]
    nu_full = grid_data["nu"]
    drive_full = grid_data["drive"]
    n_ph_full = grid_data["n_ph"]

    nu_cut = v_tau.get("nu_cut", np.inf)
    sweep_cut = v_tau.get("sweep_cut_VHz", np.inf)
    pwr_min = v_tau.get("pwr_min", -np.inf)
    pwr_max = v_tau.get("pwr_max", np.inf)

    fit_mask = (
        (nu_full <= nu_cut)
        & ((v_bias * nu_full) <= sweep_cut)
        & (drive_full >= pwr_min)
        & (drive_full <= pwr_max)
    )
    if not np.any(fit_mask):
        raise ValueError(
            f"[{volt_str}] fit_mask selected 0 points; "
            f"check nu_cut={nu_cut}, sweep_cut_VHz={sweep_cut}, power=[{pwr_min}, {pwr_max}]."
        )

    loss_grid = loss_grid_full[:, :, fit_mask]
    loss_data = loss_data_full[fit_mask]
    nu_data = nu_full[fit_mask]
    n_ph_data = n_ph_full[fit_mask]
    drive_data = drive_full[fit_mask]

    ys_sub_stats = None
    if SUBTRACT_PREV_S and PREV_FINAL_CSV is not None:
        yS_sub = load_pass1_s_model(PREV_FINAL_CSV, volt_str, drive_data, nu_data)
        loss_data = loss_data - yS_sub
        ys_sub_stats = (float(np.median(yS_sub)) * 1e6, float(np.max(yS_sub)) * 1e6)

    # Dynamic sigma computed strictly WITHIN this voltage's unique nu curves
    sigma_data = np.zeros_like(loss_data)
    for nu in np.unique(nu_data):
        mask = (nu_data == nu)
        order = np.argsort(n_ph_data[mask])
        y_sorted = loss_data[mask][order]
        if len(y_sorted) > 2:
            local_sigma = max(
                np.std(np.diff(y_sorted, n=2)) / np.sqrt(6.0),
                v_tau["sigma_min_floor"],
            )
        else:
            local_sigma = v_tau["sigma_single_fallback"]
        sigma_data[mask] = local_sigma

    spline = RegularGridInterpolator(
        (log_p_grid, g_grid),
        loss_grid,
        method="cubic",
        bounds_error=False,
        fill_value=None,  # type: ignore
    )

    return {
        "volt": volt_str,
        "v_bias": v_bias,
        "n_active": int(np.sum(fit_mask)),
        "n_total": len(loss_data_full),
        "nu_cut": nu_cut,
        "sweep_cut": sweep_cut,
        "pwr_min": pwr_min,
        "pwr_max": pwr_max,
        "p_min": float(p_grid[0]),
        "p_max": float(p_grid[-1]),
        "g_min": float(g_grid[0]),
        "g_max": float(g_grid[-1]),
        "loss_data": loss_data,
        "ys_sub_stats": ys_sub_stats,
        "sigma_data": sigma_data,
        "spline": spline,
        "bg_med": bg_med,
        "bg_sig_m": bg_sig_m,
        "bg_sig_p": bg_sig_p,
    }


DATASETS = [load_voltage_dataset(v) for v in TARGET_VOLTAGES]

# Intersect grid bounds across all loaded voltages so interpolation never extrapolates
P_MIN = max(d["p_min"] for d in DATASETS)
P_MAX = min(d["p_max"] for d in DATASETS)
G_MIN = max(d["g_min"] for d in DATASETS)
G_MAX = min(d["g_max"] for d in DATASETS)

if P_MIN >= P_MAX or G_MIN >= G_MAX:
    raise ValueError(f"Non-overlapping grid bounds across {TARGET_VOLTAGES}: p=[{P_MIN},{P_MAX}], g=[{G_MIN},{G_MAX}]")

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
    p_val = theta[0]
    log_k1_MHz = theta[1]
    log_tan0 = theta[2]

    if not (P_MIN <= p_val <= P_MAX and G_MIN < log_k1_MHz < G_MAX and -6.0 < log_tan0 < -4.0):
        return -np.inf

    if PER_VOLTAGE_BG:
        log_tan_bgs = theta[3:]
        if np.any((log_tan_bgs <= -7.0) | (log_tan_bgs >= -4.0)):
            return -np.inf
    else:
        log_tan_bg = theta[3]
        if not (-7.0 < log_tan_bg < -4.0):
            return -np.inf

    tan0 = 10.0 ** log_tan0
    query_pt = np.array([[np.log10(p_val), log_k1_MHz]])

    total_chi2 = 0.0
    bg_prior_sum = 0.0

    for idx, ds in enumerate(DATASETS):
        ltbg = theta[3 + idx] if PER_VOLTAGE_BG else theta[3]
        tan_bg = 10.0 ** ltbg

        unit_loss = ds["spline"](query_pt)[0]
        model = tan_bg + tan0 * unit_loss
        chi2 = np.sum(((ds["loss_data"] - model) / ds["sigma_data"]) ** 2)
        if not np.isfinite(chi2):
            return -np.inf
        total_chi2 += chi2

        lp_bg = log_prior_split(ltbg, ds["bg_med"], ds["bg_sig_m"], ds["bg_sig_p"])
        # Weight by 1/N_VOLT when sharing a single tan_bg so the prior is not double-counted
        bg_prior_sum += lp_bg if PER_VOLTAGE_BG else (lp_bg / N_VOLT)

    log_prob = -0.5 * total_chi2
    log_prob -= np.log(p_val)  # Jeffreys prior on p_tau
    log_prob += bg_prior_sum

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

        total_pts = sum(d["n_active"] for d in DATASETS)
        route_prefix = "HYBRID" if cfg["is_hybrid"] else ("JOINT" if IS_JOINT else "SINGLE")
        mode_label = f"{route_prefix} ({', '.join(TARGET_VOLTAGES)})"

        print(f"--- STARTING BG + TAU-LOSS MCMC [{mode_label} | {cfg['pass_tag']}] ({SPATIAL_MODE}) ---", flush=True)
        for ds in DATASETS:
            print(
                f"  [{ds['volt']}] Active: {ds['n_active']}/{ds['n_total']} "
                f"(nu <= {ds['nu_cut']:g} Hz, V*nu <= {ds['sweep_cut']:g} V*Hz, "
                f"power in [{ds['pwr_min']}, {ds['pwr_max']}] dBm)",
                flush=True,
            )
            if ds["ys_sub_stats"] is not None and PREV_FINAL_CSV is not None:
                med_s, max_s = ds["ys_sub_stats"]
                src_label = f"{PREV_FINAL_CSV.parents[1].name}/{PREV_FINAL_CSV.name}"
                print(
                    f"       [PASS-{PASS_NUM} S-SUB] Subtracted y_S from {src_label} "
                    f"(med={med_s:.3f}, max={max_s:.3f} ppm)",
                    flush=True,
                )
        print(
            f"  Total active points: {total_pts} | N_DIM={N_DIM} "
            f"({'per-voltage tan_bg' if PER_VOLTAGE_BG else 'shared tan_bg'}) | "
            f"Grid overlap: p=[{P_MIN:g}, {P_MAX:g}] D, g=[{G_MIN:g}, {G_MAX:g}]",
            flush=True,
        )

        snapshot_config(FIT_DIR, tag="tau_fit")

        backend = emcee.backends.HDFBackend(str(BACKEND_FILE))
        backend.reset(N_WALKERS, N_DIM)

        # Safe starting center clipped inside the grid overlap
        p_init = float(np.clip(25.0, P_MIN * 1.1, P_MAX * 0.9))
        g_init = float(np.clip(-0.1, G_MIN + 0.1, G_MAX - 0.1))

        if PER_VOLTAGE_BG:
            p0_center = np.array([p_init, g_init, -5.05] + [d["bg_med"] for d in DATASETS])
            jitter = np.array([1.5, 0.15, 0.05] + [0.05] * N_VOLT)
        else:
            avg_bg_med = float(np.mean([d["bg_med"] for d in DATASETS]))
            p0_center = np.array([p_init, g_init, -5.05, avg_bg_med])
            jitter = np.array([1.5, 0.15, 0.05, 0.05])

        max_attempts = 10_000
        p0 = []
        for w in range(N_WALKERS):
            for _ in range(max_attempts):
                pos = p0_center + jitter * np.random.randn(N_DIM)
                if np.isfinite(log_probability(pos)):
                    p0.append(pos)
                    break
            else:
                raise RuntimeError(
                    f"Failed to initialize walker {w} after {max_attempts} attempts "
                    f"(p0_center={p0_center})."
                )

        sampler = emcee.EnsembleSampler(
            N_WALKERS, N_DIM, log_probability,
            moves=[
                (emcee.moves.StretchMove(a=3.5), 0.7),
                (emcee.moves.DEMove(), 0.2),
                (emcee.moves.DESnookerMove(), 0.1),
            ],
            pool=pool,
            backend=backend,
        )

        state, start_time = p0, time.time()
        prev_accepted = np.zeros(N_WALKERS)

        for batch_start in range(0, N_STEPS, N_BATCH):
            state, prob, rstate = sampler.run_mcmc(
                state,
                N_BATCH,
                progress=False,
                skip_initial_state_check=(batch_start > 0),
            )  # type: ignore

            current_accepted = sampler.backend.accepted
            rolling_acc = np.mean(current_accepted - prev_accepted) / N_BATCH
            prev_accepted = current_accepted.copy()

            elapsed = (time.time() - start_time) / 60
            print(
                f"Completed {batch_start + N_BATCH}/{N_STEPS} steps | "
                f"Rolling Acc: {rolling_acc:.3f} | "
                f"Cumulative Acc: {np.mean(sampler.acceptance_fraction):.3f} | "
                f"Time: {elapsed:.2f} mins",
                flush=True,
            )

        burn_in = N_STEPS // 4
        flat_chain = sampler.get_chain(discard=burn_in, flat=True)
        flat_probs = sampler.get_log_prob(discard=burn_in, flat=True)

        out_cols = {
            "p_val": flat_chain[:, 0],       # type: ignore
            "log_k1_MHz": flat_chain[:, 1],  # type: ignore
            "log_tan0": flat_chain[:, 2],    # type: ignore
        }
        if PER_VOLTAGE_BG:
            for idx, ds in enumerate(DATASETS):
                out_cols[f"log_tan_bg_{ds['volt']}"] = flat_chain[:, 3 + idx]  # type: ignore
        else:
            out_cols["log_tan_bg"] = flat_chain[:, 3]  # type: ignore
        out_cols["log_prob"] = flat_probs

        pd.DataFrame(out_cols).to_csv(CSV_CHAIN_FILE, index=False)
        print(f"--- LOSS FIT COMPLETE | Saved HDF5 & CSV to {FIT_DIR} ---", flush=True)
