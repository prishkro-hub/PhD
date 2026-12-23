import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from schwimmbad import MPIPool
from scipy.special import exp1

# =====================================
# 1. DIRECTORY & MODE CONFIGURATION
# =====================================
SCRIPTS_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPTS_DIR))

from bloch_solver import (
    build_quadrature,
    compute_unit_loss_curve,
    load_spatial_nodes,
    resolve_f0_ghz,
)
from project_config import get_fitted_stage_params, get_paths, snapshot_config

cfg = get_paths()
IS_JOINT = cfg["is_joint"]
DATA_DIR = cfg["data_dir"]
FIT_DIR = cfg["fit_dir"]
COMP_DIR = cfg["comp_dir"]
SNAP_DIR = DATA_DIR

INPUT_FILE = cfg["processed_csv"]
OUTPUT_FILE = cfg["s_grid"]
SPATIAL_MODE = cfg["spatial_mode"]

# Specific S-TLS Parameters
s_cfg = cfg["s_tls"]
P_MIN, P_MAX = s_cfg["p_min"], s_cfg["p_max"]
G_MIN, G_MAX = s_cfg["g_min"], s_cfg["g_max"]

# Specific solver config
slv_cfg = cfg["solver"]
N_GRID = int(slv_cfg["n_grid"])
NN = float(slv_cfg["nn_cutoff"])
N_QUAD = int(slv_cfg["n_quad"])
N_GRAZ = int(slv_cfg.get("n_graz", 16))

F0_GHZ = resolve_f0_ghz(cfg)
E0_RAD_NS = 2.0 * np.pi * F0_GHZ

# Get TAN_S0_PARAMS from the toml
s0_fit = get_fitted_stage_params("tan_s0_results")

# =====================================
# 2. QUADRATURE & SPATIAL FIELD NODES
# =====================================
QUAD = build_quadrature(N_QUAD, n_graz=N_GRAZ)
SPATIAL = load_spatial_nodes(cfg)
E_mean = SPATIAL["E_mean"]
E_vac = SPATIAL["E_vac"]


# =====================================
# 3. LOAD S-TLS DATA & TAN_S0 ENVELOPE
# =====================================
def get_tan_s0_abcd(s0_fit_dict, volt_str=None):
    """Fetches per-voltage (A, B, C, D) in joint mode, or standard keys in single mode."""
    suffix = f"_{volt_str}" if (volt_str and f"log10_A_param_{volt_str}" in s0_fit_dict) else ""
    return (
        10.0 ** float(s0_fit_dict[f"log10_A_param{suffix}"]),
        float(s0_fit_dict[f"B_param{suffix}"]),
        float(s0_fit_dict[f"C_param{suffix}"]),
        10.0 ** float(s0_fit_dict[f"log10_D_param{suffix}"]),
    )


def calc_tan_s0(Eb_array, A, B, C, D):
    u0 = D / Eb_array
    u1 = u0 * np.exp(2.0 * C)
    return A * np.exp(B * 0.5 * (exp1(u0) - exp1(u1)))


def load_loss_data(filepath):
    df = pd.read_csv(filepath)
    df.columns = df.columns.str.strip()

    pwr_data = df["power"].values.astype(np.float64)
    n_data = df["n_ph"].values.astype(np.float64)
    loss_data = df["y_S"].values.astype(np.float64)
    dE_dt = df["dE_dt"].values.astype(np.float64)
    nu = df["bias_frequency"].values.astype(np.float64)
    volt = (
        df["voltage"].astype(str).values
        if "voltage" in df.columns
        else np.full(len(df), cfg["volt_tag"], dtype=object)
    )
    v_bias = (
        df["V_bias"].values.astype(np.float64)
        if "V_bias" in df.columns
        else np.full(len(df), float(cfg["V_bias"]), dtype=np.float64)
    )
    y_mem_data = (
        df["y_tau_mem"].values.astype(np.float64)
        if "y_tau_mem" in df.columns
        else np.zeros(len(df), dtype=np.float64)
    )

    # Keep all valid positive-sweep points; apply power/nu masks dynamically in S_fit.py
    valid_mask = (
        np.isfinite(n_data)
        & np.isfinite(loss_data)
        & np.isfinite(dE_dt)
        & (n_data > 0) # type: ignore
        & (dE_dt > 0) # type: ignore
    )

    pwr_v = pwr_data[valid_mask]
    eb_v = dE_dt[valid_mask]
    loss_v = loss_data[valid_mask]
    n_v = n_data[valid_mask]
    nu_v = nu[valid_mask]
    volt_v = np.asarray(volt[valid_mask], dtype=str)
    vbias_v = v_bias[valid_mask]
    y_mem_v = y_mem_data[valid_mask]
    eac_v = E_vac * np.sqrt(n_v)

    # Evaluate tan_S0 per voltage so 3V and 5V each use their own unsaturated envelope
    tan_s0_v = np.zeros_like(eb_v)
    for v_tag in np.unique(volt_v):
        m = volt_v == v_tag
        A, B, C, D = get_tan_s0_abcd(s0_fit, v_tag)
        tan_s0_v[m] = calc_tan_s0(eb_v[m], A, B, C, D)

    return pwr_v, eb_v, loss_v, eac_v, n_v, nu_v, tan_s0_v, volt_v, vbias_v, y_mem_v


(
    GLOBAL_PWR,
    GLOBAL_EB,
    GLOBAL_LOSS,
    GLOBAL_E_AC,
    GLOBAL_NPH,
    GLOBAL_NU,
    GLOBAL_TAN_S0,
    GLOBAL_VOLT,
    GLOBAL_VBIAS,
    GLOBAL_Y_MEM,
) = load_loss_data(INPUT_FILE)


def compute_grid_point(task):
    i, p_val, j, g_val = task
    # g_val is log10(Gamma_1 in MHz) -> convert to GHz for solver
    k1_ghz = (10.0 ** g_val) * 1e-3

    unit_loss = compute_unit_loss_curve(
        p_val,
        k1_ghz,
        E0_RAD_NS,
        GLOBAL_EB,
        GLOBAL_E_AC,
        QUAD,
        SPATIAL,
        nn_val=NN,
    )
    return (i, j, unit_loss)


# =====================================
# 4. MPI EXECUTION & ATOMIC CHECKPOINTS
# =====================================
if __name__ == "__main__":
    if "--refresh-data" in sys.argv:
        out_path = Path(OUTPUT_FILE)
        if not out_path.exists():
            raise FileNotFoundError(f"--refresh-data requested, but grid does not exist: {out_path}")

        with np.load(out_path, allow_pickle=True) as old:
            old_eb = old["dE_dt"].astype(np.float64)
            old_eac = old["E_ac"].astype(np.float64)
            old_volt = np.asarray(old["voltage"], dtype=str)
            if (
                len(old_eb) != len(GLOBAL_EB)
                or not np.allclose(old_eb, GLOBAL_EB, rtol=1e-6, atol=1e-12)
                or not np.allclose(old_eac, GLOBAL_E_AC, rtol=1e-6, atol=1e-12)
                or not np.array_equal(old_volt, GLOBAL_VOLT)
            ):
                raise ValueError(
                    "Coordinate mismatch between existing s_grid and processed_compute.csv; "
                    "run a full S_loss_grid.py build instead of --refresh-data."
                )
            preserved = {k: old[k] for k in old.files}

        preserved["loss_data"] = GLOBAL_LOSS
        preserved["tan0_data"] = GLOBAL_TAN_S0
        preserved["y_tau_mem"] = GLOBAL_Y_MEM

        tmp_path = out_path.with_name(f"{out_path.stem}.refresh_{os.getpid()}.npz")
        np.savez(tmp_path, **preserved)
        os.replace(tmp_path, out_path)
        print(
            f"[REFRESH OK] Updated loss_data, tan0_data, y_tau_mem in {out_path} "
            f"(N={len(GLOBAL_LOSS)}, 3D loss_grid preserved untouched).",
            flush=True,
        )
        sys.exit(0)

    with MPIPool() as pool:
        if not pool.is_master():
            pool.wait()
            sys.exit(0)

        snapshot_config(SNAP_DIR, tag="S_grid")

        print(
            f"--- STARTING S-TLS LOSS GRID BUILDER ({SPATIAL_MODE} | Domain-Split DblHyp CN) ---",
            flush=True,
        )
        print(
            f"ACTIVE S-TLS points: {len(GLOBAL_LOSS)} | "
            f"Powers: {np.unique(GLOBAL_PWR)} dBm | "
            f"Frequencies: {np.unique(GLOBAL_NU)} Hz",
            flush=True,
        )
        print(
            f"f0={F0_GHZ:.6f} GHz | Spatial nodes={len(SPATIAL['r_ac'])} | "
            f"N_quad={N_QUAD} (+{N_GRAZ} grazing) | Grid={N_GRID}x{N_GRID}",
            flush=True,
        )

        p_grid = np.geomspace(P_MIN, P_MAX, N_GRID)
        g_grid = np.linspace(G_MIN, G_MAX, N_GRID)

        loss_grid_matrix = np.zeros((len(p_grid), len(g_grid), len(GLOBAL_LOSS)), dtype=np.float64)

        tasks = [
            (i, p_grid[i], j, g_grid[j])
            for i in range(len(p_grid))
            for j in range(len(g_grid))
        ]
        total_evals = len(tasks)
        batch_size = 64
        start_time = time.time()
        completed = 0

        out_path = Path(OUTPUT_FILE)
        tmp_path = out_path.with_name(f"{out_path.stem}.tmp_{os.getpid()}.npz")

        for b_start in range(0, total_evals, batch_size):
            batch_tasks = tasks[b_start : b_start + batch_size]
            batch_results = list(pool.map(compute_grid_point, batch_tasks)) # type: ignore

            for i, j, unit_curve in batch_results: # type: ignore
                loss_grid_matrix[i, j, :] = unit_curve

            completed += len(batch_results)
            elapsed_min = (time.time() - start_time) / 60.0
            est_total_min = (elapsed_min / completed) * total_evals
            rem_min = est_total_min - elapsed_min

            print(
                f" Completed {completed}/{total_evals} ({100.0 * completed / total_evals:.2f}%) | "
                f"Elapsed: {elapsed_min:.2f} min | ETA: {rem_min:.2f} min",
                flush=True,
            )

            np.savez(
                tmp_path,
                p_grid=p_grid,
                g_grid=g_grid,
                loss_grid=loss_grid_matrix,
                power=GLOBAL_PWR,
                dE_dt=GLOBAL_EB,
                loss_data=GLOBAL_LOSS,
                tan0_data=GLOBAL_TAN_S0,
                y_tau_mem=GLOBAL_Y_MEM,
                E_ac=GLOBAL_E_AC,
                n_ph=GLOBAL_NPH,
                nu=GLOBAL_NU,
                voltage=GLOBAL_VOLT,
                V_bias=GLOBAL_VBIAS,
                spatial_mode=SPATIAL_MODE,
                solver_mode="domain_split_double_hyp_cn",
                f0_ghz=F0_GHZ,
                n_quad=N_QUAD,
                n_graz=N_GRAZ,
            )
            os.replace(tmp_path, out_path)

        elapsed_total = (time.time() - start_time) / 60.0
        print(f"\nLoss Tangent Spline Table saved to: {OUTPUT_FILE}", flush=True)
        print(f"Total Computation Time: {elapsed_total:.2f} minutes.", flush=True)
