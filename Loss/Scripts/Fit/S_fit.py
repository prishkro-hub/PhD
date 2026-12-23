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
IS_HYBRID = cfg["is_hybrid"]
TARGET_VOLTAGES = cfg["voltages"]
FIT_DIR = cfg["fit_dir"]
SPATIAL_MODE = cfg["spatial_mode"]

s_cfg = cfg["s_tls"]
PWR_MIN = float(s_cfg["pwr_min"])
PWR_MAX = float(s_cfg["pwr_max"])
SWEEP_MIN_VHZ = float(s_cfg.get("sweep_min_VHz", 0.0))

FIT_NORMALIZED_RATIO = bool(s_cfg["fit_normalized_ratio"])
USE_EMPIRICAL_TAN_S0 = bool(s_cfg.get("use_empirical_tan_s0", True))
LOW_PWR_CUT = float(s_cfg.get("low_pwr_norm_max", -60.0))
MEM_FRAC_MAX = float(s_cfg.get("mem_frac_max", 0.15))
S_DOM_FRAC_MIN = float(s_cfg.get("s_dom_frac_min", 0.30))
MEM_SYS_WEIGHT = float(s_cfg.get("mem_sys_weight", 0.5))

USE_P_PRIOR = bool(s_cfg["use_p_prior"])
PRIOR_P_MEAN = float(s_cfg["prior_p_mean"])
PRIOR_P_STD = float(s_cfg["prior_p_std"])
USE_GAMMA1_PRIOR = bool(s_cfg["use_gamma1_prior"])
PRIOR_LOG_K1_MEAN = float(s_cfg["prior_log_k1_mean"])
PRIOR_LOG_K1_STD = float(s_cfg["prior_log_k1_std"])

# Optional per-voltage A nuisance factor in Joint mode (Hybrid fits each voltage separately -> N_DIM = 3)
PER_VOLTAGE_A = IS_JOINT and (not IS_HYBRID) and (os.environ.get("PER_VOLTAGE_A", "0").strip() == "1")

N_WALKERS = int(s_cfg["n_walkers"])
N_STEPS = int(s_cfg["n_steps"])
N_BATCH = int(s_cfg["n_batch"])


# =====================================
# 2. LOAD PRECOMPUTED GRID(S), MASK & SPLINE(S)
# =====================================
def _calc_tan_s0_env(Eb_array, A, B, C, D):
    out = np.zeros_like(Eb_array, dtype=np.float64)
    pos = Eb_array > 0.0
    if np.any(pos):
        u0 = D / Eb_array[pos]
        u1 = u0 * np.exp(2.0 * C)
        out[pos] = A * np.exp(B * 0.5 * (exp1(u0) - exp1(u1)))
    return out


def _resolve_grid_and_slice(target_volt=None):
    """
    Loads the precomputed 3D S-TLS Bloch grid without rebuilding.
    In Hybrid mode (target_volt='3V' or '5V'), prefers the individual voltage s_grid if present,
    otherwise automatically slices target_volt out of the shared Joint s_grid.
    """
    if target_volt is not None:
        indiv_grid = Path(cfg["s_grids"][target_volt])
        joint_grid = Path(cfg["s_grid"])
        if indiv_grid.exists():
            grid_path = indiv_grid
            slice_from_joint = False
        elif joint_grid.exists():
            grid_path = joint_grid
            slice_from_joint = True
        else:
            raise FileNotFoundError(
                f"[Hybrid | {target_volt}] Neither individual s_grid ({indiv_grid}) "
                f"nor shared Joint s_grid ({joint_grid}) exists."
            )
    else:
        grid_path = Path(cfg["s_grid"])
        if not grid_path.exists():
            raise FileNotFoundError(f"S-TLS loss grid not found: {grid_path}")
        slice_from_joint = False

    with np.load(grid_path, allow_pickle=True) as z:
        p_grid = z["p_grid"].astype(np.float64)
        g_grid = z["g_grid"].astype(np.float64)
        pwr = z["power"].astype(np.float64)
        nu = z["nu"].astype(np.float64)
        loss_grid = z["loss_grid"].astype(np.float64)
        loss_data = z["loss_data"].astype(np.float64)
        tan_s0 = z["tan0_data"].astype(np.float64)
        n_ph = z["n_ph"].astype(np.float64)
        default_v = target_volt if target_volt is not None else TARGET_VOLTAGES[0]
        volt = (
            z["voltage"].astype(str)
            if "voltage" in z
            else np.full(len(loss_data), default_v, dtype=str)
        )
        default_vb = (
            float(default_v.upper().replace("V", ""))
            if cfg["V_bias"] is None
            else float(cfg["V_bias"])
        )
        v_bias = (
            z["V_bias"].astype(np.float64)
            if "V_bias" in z
            else np.full(len(loss_data), default_vb, dtype=np.float64)
        )
        y_mem = (
            z["y_tau_mem"].astype(np.float64)
            if "y_tau_mem" in z
            else np.zeros_like(loss_data)
        )
        has_grid_mem = "y_tau_mem" in z

    if slice_from_joint and target_volt is not None:
        m_v = volt == target_volt
        if not np.any(m_v):
            raise ValueError(f"Voltage '{target_volt}' not found inside shared grid {grid_path}.")
        loss_grid = loss_grid[:, :, m_v]
        pwr = pwr[m_v]
        nu = nu[m_v]
        loss_data = loss_data[m_v]
        tan_s0 = tan_s0[m_v]
        n_ph = n_ph[m_v]
        volt = volt[m_v]
        v_bias = v_bias[m_v]
        y_mem = y_mem[m_v]

    return {
        "grid_path": grid_path,
        "sliced_from_joint": slice_from_joint,
        "p_grid": p_grid,
        "g_grid": g_grid,
        "pwr": pwr,
        "nu": nu,
        "loss_grid": loss_grid,
        "loss_data": loss_data,
        "tan_s0": tan_s0,
        "n_ph": n_ph,
        "volt": volt,
        "v_bias": v_bias,
        "y_mem": y_mem,
        "has_grid_mem": has_grid_mem,
    }


def load_s_dataset(target_volt=None):
    """Builds a self-contained S-TLS dataset + cubic spline for either one voltage or a joint set."""
    g = _resolve_grid_and_slice(target_volt=target_volt)
    p_grid = g["p_grid"]
    log_p_grid = np.log10(p_grid)
    g_grid = g["g_grid"]
    pwr_full = g["pwr"]
    nu_full = g["nu"]
    loss_grid_full = g["loss_grid"]
    loss_full = g["loss_data"]
    tan_s0_full = g["tan_s0"]
    nph_full = g["n_ph"]
    volt_full = g["volt"]
    vbias_full = g["v_bias"]

    # Sync 1D y_S, y_tau_mem, dE_dt, and tan_S0 from the active pass (keeps shared s_grid.npz read-only)
    if target_volt is not None and Path(cfg["processed_csvs"][target_volt]).exists():
        proc_csv = Path(cfg["processed_csvs"][target_volt])
    else:
        proc_csv = Path(cfg["processed_csv"])

    if proc_csv.exists():
        df_proc = pd.read_csv(proc_csv)
        df_proc.columns = df_proc.columns.str.strip()
        default_v = target_volt if target_volt is not None else TARGET_VOLTAGES[0]
        df_v = (
            df_proc["voltage"].astype(str).to_numpy()
            if "voltage" in df_proc.columns
            else np.full(len(df_proc), default_v, dtype=str)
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

        loss_full = np.empty(len(pwr_full), dtype=np.float64)
        y_mem_full = np.empty(len(pwr_full), dtype=np.float64)
        eb_full = np.empty(len(pwr_full), dtype=np.float64)
        for k in range(len(pwr_full)):
            f_nu = float(nu_full[k])
            hits = np.where(
                (df_v == volt_full[k])
                & (np.abs(df_p - pwr_full[k]) <= 0.25)
                & (np.abs(df_nu - f_nu) <= max(0.05 * f_nu, 1e-6))
            )[0]
            if len(hits) == 0:
                raise ValueError(
                    f"[{cfg['pass_tag']}] Missing ({volt_full[k]}, P={pwr_full[k]}, nu={f_nu}) in {proc_csv}"
                )
            loss_full[k] = float(np.median(df_yS[hits]))
            y_mem_full[k] = float(np.median(df_mem[hits]))
            eb_full[k] = float(np.median(df_eb[hits]))

        s0_fit = get_fitted_stage_params("tan_s0_results")
        tan_s0_full = np.zeros(len(eb_full), dtype=np.float64)
        for v_tag in np.unique(volt_full):
            m = volt_full == v_tag
            suffix = f"_{v_tag}" if f"log10_A_param_{v_tag}" in s0_fit else ""
            tan_s0_full[m] = _calc_tan_s0_env(
                eb_full[m],
                10.0 ** float(s0_fit[f"log10_A_param{suffix}"]),
                float(s0_fit[f"B_param{suffix}"]),
                float(s0_fit[f"C_param{suffix}"]),
                10.0 ** float(s0_fit[f"log10_D_param{suffix}"]),
            )
        has_y_mem = bool(np.any(y_mem_full > 0.0))
    elif cfg["pass_num"] > 1:
        raise FileNotFoundError(
            f"[{cfg['pass_tag']}] Expected active-pass processed_compute CSV at {proc_csv}; "
            "run tau_compute.py for this pass before S_fit.py."
        )
    else:
        y_mem_full = g["y_mem"]
        has_y_mem = g["has_grid_mem"] and bool(np.any(y_mem_full > 0.0))

    if MEM_FRAC_MAX > 0.0 and SWEEP_MIN_VHZ <= 0.0 and not has_y_mem:
        raise RuntimeError(
            f"[{cfg['volt_tag']} | {cfg['pass_tag']}] S_fit aborted: mem_frac_max > 0 with "
            "sweep_min_VHz = 0, but y_tau_mem is missing or all-zero. Re-run tau_compute.py first."
        )

    tan_s0_ref_full = tan_s0_full.copy()
    if USE_EMPIRICAL_TAN_S0:
        for v_tag in np.unique(volt_full):
            mv = volt_full == v_tag
            for f_nu in np.unique(nu_full[mv]):
                mf = mv & np.isclose(nu_full, f_nu)
                m_low = mf & (pwr_full <= LOW_PWR_CUT)
                if np.any(m_low):
                    med = float(np.median(loss_full[m_low]))
                    if med > 0.0:
                        tan_s0_ref_full[mf] = med

    tan0_tau = 0.0
    if S_DOM_FRAC_MIN > 0.0:
        tau_fit_ref = get_fitted_stage_params("tau_results")
        tan0_tau = 10.0 ** float(tau_fit_ref["log10_tan0"])

    mem_frac_full = y_mem_full / np.maximum(tan_s0_ref_full, 1e-12)

    fit_mask = (
        (pwr_full >= PWR_MIN)
        & (pwr_full <= PWR_MAX)
        & ((vbias_full * nu_full) >= SWEEP_MIN_VHZ)
        & (tan_s0_ref_full > 0.0)
        & (tan_s0_ref_full >= S_DOM_FRAC_MIN * tan0_tau)
    )
    if has_y_mem and MEM_FRAC_MAX > 0.0:
        fit_mask &= mem_frac_full <= MEM_FRAC_MAX

    if not np.any(fit_mask):
        lbl = target_volt if target_volt is not None else cfg["volt_tag"]
        raise ValueError(
            f"[{lbl}] S_fit mask selected 0 points; check pwr=[{PWR_MIN}, {PWR_MAX}], "
            f"sweep_min_VHz={SWEEP_MIN_VHZ}, mem_frac_max={MEM_FRAC_MAX}, s_dom_frac_min={S_DOM_FRAC_MIN}."
        )

    loss_grid = loss_grid_full[:, :, fit_mask]
    loss_data = loss_full[fit_mask]
    tan_s0_data = tan_s0_ref_full[fit_mask]
    y_mem_data = y_mem_full[fit_mask]
    norm_loss_data = loss_data / tan_s0_data
    nu_data = nu_full[fit_mask]
    pwr_data = pwr_full[fit_mask]
    nph_data = nph_full[fit_mask]
    volt_data = volt_full[fit_mask]

    active_volts = sorted(np.unique(volt_data), key=lambda v: float(v.upper().replace("V", "")))
    volt_masks = [volt_data == v for v in active_volts]
    per_v_a = PER_VOLTAGE_A and (target_volt is None)
    n_dim = (2 + len(active_volts)) if per_v_a else 3

    sigma_raw = np.zeros_like(loss_data)
    for v_tag in active_volts:
        v_mask = volt_data == v_tag
        for f_nu in np.unique(nu_data[v_mask]):
            m = v_mask & (nu_data == f_nu)
            order = np.argsort(nph_data[m])
            y_sorted = loss_data[m][order]
            if len(y_sorted) > 2:
                local_sigma = max(
                    float(np.std(np.diff(y_sorted, n=2)) / np.sqrt(6.0)),
                    float(s_cfg["sigma_min_floor"]),
                )
            elif len(y_sorted) == 2:
                local_sigma = max(
                    float(abs(y_sorted[1] - y_sorted[0]) / np.sqrt(2.0)),
                    float(s_cfg["sigma_min_floor"]),
                )
            else:
                local_sigma = float(s_cfg.get("sigma_single_fallback", 2.5e-7))
            sigma_raw[m] = local_sigma

    sigma_tot = np.sqrt(sigma_raw ** 2 + (MEM_SYS_WEIGHT * y_mem_data) ** 2)
    sigma_norm = sigma_tot / np.maximum(tan_s0_data, 1e-12)

    spline = RegularGridInterpolator(
        (log_p_grid, g_grid),
        loss_grid,
        method="cubic",
        bounds_error=False,
        fill_value=None,  # type: ignore
    )

    return {
        "target_volt": target_volt,
        "grid_path": g["grid_path"],
        "sliced_from_joint": g["sliced_from_joint"],
        "proc_csv": proc_csv,
        "n_total": len(loss_full),
        "n_active": len(loss_data),
        "has_y_mem": has_y_mem,
        "active_volts": active_volts,
        "volt_masks": volt_masks,
        "per_v_a": per_v_a,
        "n_dim": n_dim,
        "p_min": float(p_grid[0]),
        "p_max": float(p_grid[-1]),
        "g_min": float(g_grid[0]),
        "g_max": float(g_grid[-1]),
        "loss_data": loss_data,
        "tan_s0_data": tan_s0_data,
        "y_mem_data": y_mem_data,
        "norm_loss_data": norm_loss_data,
        "nu_data": nu_data,
        "pwr_data": pwr_data,
        "volt_data": volt_data,
        "sigma_tot": sigma_tot,
        "sigma_norm": sigma_norm,
        "spline": spline,
    }


# Preload datasets on ALL MPI ranks once at import time (avoids pickling 3D splines per step)
if IS_HYBRID:
    S_DATASETS = {v_str: load_s_dataset(target_volt=v_str) for v_str in TARGET_VOLTAGES}
else:
    S_DATASETS = {"__ALL__": load_s_dataset(target_volt=None)}


# =====================================
# 3. MCMC LOG PROBABILITY
# =====================================
def log_probability(theta, ds_key="__ALL__"):
    ds = S_DATASETS[ds_key]
    p_val, log_k1_MHz = theta[0], theta[1]
    a_vals = theta[2:]

    if not (ds["p_min"] <= p_val <= ds["p_max"] and ds["g_min"] < log_k1_MHz < ds["g_max"]):
        return -np.inf
    if np.any((a_vals <= 0.8) | (a_vals >= 1.2)):
        return -np.inf

    unit_loss = ds["spline"](np.array([[np.log10(p_val), log_k1_MHz]]))[0]

    if ds["per_v_a"]:
        a_vec = np.empty_like(unit_loss)
        for idx, vm in enumerate(ds["volt_masks"]):
            a_vec[vm] = a_vals[idx]
    else:
        a_vec = a_vals[0]

    if FIT_NORMALIZED_RATIO:
        model = a_vec * unit_loss
        chi2 = np.sum(((ds["norm_loss_data"] - model) / ds["sigma_norm"]) ** 2)
    else:
        model = a_vec * ds["tan_s0_data"] * unit_loss
        chi2 = np.sum(((ds["loss_data"] - model) / ds["sigma_tot"]) ** 2)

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
def run_s_mcmc(pool, ds_key, ds, backend_file, csv_chain_file):
    active_volts = ds["active_volts"]
    n_dim = ds["n_dim"]
    if IS_HYBRID:
        mode_label = f"HYBRID -> {ds_key}"
    elif IS_JOINT:
        mode_label = f"JOINT ({', '.join(active_volts)})"
    else:
        mode_label = f"SINGLE ({active_volts[0]})"

    grid_note = f"{ds['grid_path'].name} (sliced)" if ds["sliced_from_joint"] else ds["grid_path"].name
    print(
        f"\n--- STARTING HIGH-POWER S-LOSS MCMC [{mode_label} | {cfg['pass_tag']}] ({SPATIAL_MODE}), "
        f"Powers [{PWR_MIN:.0f}, {PWR_MAX:.0f}] dBm, N={ds['n_active']}/{ds['n_total']} ---",
        flush=True,
    )
    print(
        f"  Grid: {grid_note} | Data CSV: {ds['proc_csv'].name}",
        flush=True,
    )
    print(
        f"  Selection: sweep_min_VHz={SWEEP_MIN_VHZ:g} | empirical_tan_s0={USE_EMPIRICAL_TAN_S0} | "
        f"has_y_mem={ds['has_y_mem']} (mem<= {MEM_FRAC_MAX:g}, sys_w={MEM_SYS_WEIGHT:g}, s_dom>={S_DOM_FRAC_MIN:g}*tan0)",
        flush=True,
    )
    for v_tag in active_volts:
        for f_nu in np.unique(ds["nu_data"][ds["volt_data"] == v_tag]):
            ms = (ds["volt_data"] == v_tag) & np.isclose(ds["nu_data"], f_nu)
            p_rng = (float(np.min(ds["pwr_data"][ms])), float(np.max(ds["pwr_data"][ms])))
            max_mf = float(np.max(ds["y_mem_data"][ms] / np.maximum(ds["tan_s0_data"][ms], 1e-12)))
            print(
                f"    [{v_tag}] nu={f_nu*1e-3:6.1f} kHz | N={np.sum(ms):2d} | "
                f"P=[{p_rng[0]:.0f}..{p_rng[1]:.0f}] dBm | max mem/tanS0={max_mf:.3f}",
                flush=True,
            )

    backend = emcee.backends.HDFBackend(str(backend_file))
    backend.reset(N_WALKERS, n_dim)

    p_init = float(np.clip(80.0, ds["p_min"] * 1.1, ds["p_max"] * 0.9))
    g_init = float(np.clip(3.0, ds["g_min"] + 0.1, ds["g_max"] - 0.1))
    p0_center = np.array([p_init, g_init] + [1.0] * (n_dim - 2))
    jitter = np.array([2.0, 0.03] + [0.005] * (n_dim - 2))

    max_attempts = 10_000
    p0 = []
    for w in range(N_WALKERS):
        for _ in range(max_attempts):
            pos = p0_center + jitter * np.random.randn(n_dim)
            if np.isfinite(log_probability(pos, ds_key)):
                p0.append(pos)
                break
        else:
            raise RuntimeError(f"[{mode_label}] Failed to initialize walker {w} after {max_attempts} attempts.")

    sampler = emcee.EnsembleSampler(
        N_WALKERS,
        n_dim,
        log_probability,
        args=(ds_key,),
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
        )  # type: ignore
        current_accepted = sampler.backend.accepted
        rolling_acc = np.mean(current_accepted - prev_accepted) / N_BATCH
        prev_accepted = current_accepted.copy()

        print(
            f"[{mode_label}] Completed {batch_start + N_BATCH}/{N_STEPS} steps | "
            f"Rolling Acc: {rolling_acc:.3f} | "
            f"Cumulative Acc: {np.mean(sampler.acceptance_fraction):.3f} | "
            f"Time: {(time.time() - start_time) / 60:.2f} mins",
            flush=True,
        )

    burn_in = N_STEPS // 4
    flat_chain = sampler.get_chain(discard=burn_in, flat=True)
    flat_probs = sampler.get_log_prob(discard=burn_in, flat=True)

    out_cols = {
        "p_val": flat_chain[:, 0],       # type: ignore
        "log_k1_MHz": flat_chain[:, 1],  # type: ignore
    }
    if ds["per_v_a"]:
        for idx, v_tag in enumerate(active_volts):
            out_cols[f"A_val_{v_tag}"] = flat_chain[:, 2 + idx]  # type: ignore
    else:
        out_cols["A_val"] = flat_chain[:, 2]  # type: ignore
    out_cols["log_prob"] = flat_probs

    pd.DataFrame(out_cols).to_csv(csv_chain_file, index=False)
    print(f"--- [{mode_label}] S-LOSS FIT COMPLETE | Saved {csv_chain_file.name} to {FIT_DIR} ---", flush=True)


if __name__ == "__main__":
    with MPIPool() as pool:
        if not pool.is_master():
            pool.wait()
            sys.exit(0)

        snapshot_config(FIT_DIR, tag="S_fit")

        if IS_HYBRID:
            for v_str in TARGET_VOLTAGES:
                run_s_mcmc(
                    pool,
                    ds_key=v_str,
                    ds=S_DATASETS[v_str],
                    backend_file=cfg["s_backends"][v_str],
                    csv_chain_file=cfg["s_chains"][v_str],
                )
        else:
            run_s_mcmc(
                pool,
                ds_key="__ALL__",
                ds=S_DATASETS["__ALL__"],
                backend_file=cfg["s_backend"],
                csv_chain_file=cfg["s_chain"],
            )
