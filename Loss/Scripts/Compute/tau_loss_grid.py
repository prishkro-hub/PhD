import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from schwimmbad import MPIPool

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
from project_config import get_paths, snapshot_config

cfg = get_paths()

DATA_DIR = cfg["data_dir"]
SPATIAL_MODE = cfg["spatial_mode"]
INPUT_FILE = cfg["clean_csv"]
OUTPUT_FILE = cfg["tau_grid"]
V_BIAS = float(cfg["V_bias"])

# Specific tau-TLS config (Cutoffs are left to the MCMC for universality and adjustability)
tau_cfg = cfg["tau"]
P_MIN = tau_cfg["p_min"]
P_MAX = tau_cfg["p_max"]
G_MIN = tau_cfg["g_min"]
G_MAX = tau_cfg["g_max"]

# Specific solver config
slv_cfg = cfg["solver"]
N_GRID = int(slv_cfg["n_grid"])
NN = float(slv_cfg["nn_cutoff"])
N_QUAD = int(slv_cfg["n_quad"])
N_GRAZ = int(slv_cfg.get("n_graz", 12))

F0_GHZ = resolve_f0_ghz(cfg)
E0_RAD_NS = 2.0 * np.pi * F0_GHZ

# =====================================
# 2. QUADRATURE & SPATIAL FIELD NODES
# =====================================
QUAD = build_quadrature(N_QUAD, n_graz=N_GRAZ)
SPATIAL = load_spatial_nodes(cfg)
E_mean = SPATIAL["E_mean"]
E_vac = SPATIAL["E_vac"]


# =====================================
# 3. LOAD EXPERIMENTAL DATA & MPI WORKER
# =====================================
def load_loss_data(filepath):
    df = pd.read_csv(filepath)
    df.columns = df.columns.str.strip()

    valid_mask = (
        np.isfinite(df["photon_number"])
        & np.isfinite(df["loss_tangent"])
        & np.isfinite(df["bias_frequency"])
        & (df["photon_number"] > 0)
        & (df["bias_frequency"] >= 0)
    )

    df_active = df[valid_mask].copy()

    n_data = df_active["photon_number"].values.astype(np.float64)
    loss_data = df_active["loss_tangent"].values.astype(np.float64)
    nu_data = df_active["bias_frequency"].values.astype(np.float64)
    drive_data = df_active["drive_power"].values.astype(np.float64)

    Eb_data = 2.0 * V_BIAS * nu_data * E_mean
    Eac_data = E_vac * np.sqrt(n_data)

    return drive_data, n_data, loss_data, nu_data, Eac_data, Eb_data


GLOBAL_DRIVE, GLOBAL_NPH, GLOBAL_LOSS, GLOBAL_NU, GLOBAL_E_AC, GLOBAL_EB = load_loss_data(INPUT_FILE)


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
    with MPIPool() as pool:
        if not pool.is_master():
            pool.wait()
            sys.exit(0)

        snapshot_config(DATA_DIR, tag="tau_grid")

        print(
            f"--- STARTING MPI TAU-TLS LOSS GRID BUILDER ({SPATIAL_MODE} | Domain-Split DblHyp CN) ---",
            flush=True,
        )
        print(
            f"Loaded ALL {len(GLOBAL_LOSS)} valid data points "
            f"(nu in [{GLOBAL_NU.min():.3g}, {GLOBAL_NU.max():.3g}] Hz; no cutoff applied).",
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
            batch_results = list(pool.map(compute_grid_point, batch_tasks))

            for i, j, unit_curve in batch_results:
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

            np.savez_compressed(
                tmp_path,
                p_grid=p_grid,
                g_grid=g_grid,
                loss_grid=loss_grid_matrix,
                dE_dt=GLOBAL_EB,
                loss_data=GLOBAL_LOSS,
                E_ac=GLOBAL_E_AC,
                n_ph=GLOBAL_NPH,
                nu=GLOBAL_NU,
                drive=GLOBAL_DRIVE,
                V_bias=V_BIAS,
                E_mean=E_mean,
                E_vac=E_vac,
                spatial_mode=SPATIAL_MODE,
                cutoff_applied=False,
                solver_mode="domain_split_double_hyp_cn",
                f0_ghz=F0_GHZ,
                n_quad=N_QUAD,
                n_graz=N_GRAZ,
            )
            os.replace(tmp_path, out_path)

        elapsed_total = (time.time() - start_time) / 60.0
        print(f"\nLoss Tangent Spline Table saved to: {OUTPUT_FILE}", flush=True)
        print(f"Total Computation Time: {elapsed_total:.2f} minutes.", flush=True)
