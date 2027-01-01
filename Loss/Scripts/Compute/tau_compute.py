import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

# =====================================
# 1. DIRECTORY & CONFIGURATION
# =====================================
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bloch_solver import (
    RABI_COEFF,
    V_COEFF,
    build_quadrature,
    compute_unit_loss_curve,
    eval_unit_loss_curve_mode,
    load_spatial_nodes,
    resolve_f0_ghz,
)
from project_config import get_fitted_stage_params, get_paths, snapshot_config


def _parse_bool(val, default=False):
    if val is None:
        return bool(default)
    if isinstance(val, bool):
        return val
    return str(val).strip().lower() in ("1", "true", "yes", "on")


cfg = get_paths()

IS_JOINT = cfg["is_joint"]
TARGET_VOLTAGES = cfg["voltages"]
COMP_DIR = cfg["comp_dir"]
OUTPUT_FILE = cfg["processed_csv"]
SPATIAL_MODE = cfg["spatial_mode"]

# Solver config (config.toml [solver] defaults with optional qsub -v env overrides)
slv_cfg = cfg["solver"]
NN = float(slv_cfg["nn_cutoff"])
N_QUAD = int(slv_cfg["n_quad"])
N_GRAZ = int(slv_cfg.get("n_graz", 16))
N_POS = int(slv_cfg.get("n_pos", 16))

TAU_PERIODIC = _parse_bool(
    os.environ.get("TAU_PERIODIC", slv_cfg.get("tau_periodic", True)),
    default=True,
)
TAU_GAMMA_ENV_MHZ = float(
    os.environ.get("TAU_GAMMA_ENV_MHZ", slv_cfg.get("tau_gamma_env_MHz", 0.30))
)
TAU_ENV_OUTER_ONLY = _parse_bool(
    os.environ.get("TAU_ENV_OUTER_ONLY", slv_cfg.get("tau_env_outer_only", True)),
    default=True,
)

F0_GHZ = resolve_f0_ghz(cfg)
E0_RAD_NS = 2.0 * np.pi * F0_GHZ

# =====================================
# 2. QUADRATURE, SPATIAL NODES & FITTED PARAMS
# =====================================
QUAD = build_quadrature(N_QUAD, n_graz=N_GRAZ, n_pos=N_POS)
SPATIAL = load_spatial_nodes(cfg)
E_mean = SPATIAL["E_mean"]
E_vac = SPATIAL["E_vac"]

# Pulls [<res>.<route>.<Pass_p>.tau] from Params/<Material>.toml
tau_fit = get_fitted_stage_params("tau_results")
P_TAU_D = float(tau_fit["p_tau_D"])
G1_GHZ = 10.0 ** (float(tau_fit["log10_G1_MHz"]) - 3.0)
TAN0 = 10.0 ** float(tau_fit["log10_tan0"])


def get_tan_bg(volt_str):
    """Supports per-voltage tan_bg (PER_VOLTAGE_BG=1), shared tan_bg, or stage-1 fallback."""
    per_v_key = f"log10_tan_bg_{volt_str}"
    if per_v_key in tau_fit:
        return 10.0 ** float(tau_fit[per_v_key])
    if "log10_tan_bg" in tau_fit:
        return 10.0 ** float(tau_fit["log10_tan_bg"])
    bg_fit = get_fitted_stage_params("tan_tau0_results", volt=volt_str)
    return 10.0 ** float(bg_fit["log10_tan_bg"])


# =====================================
# 3. LOAD EXPERIMENTAL DATA & EXECUTE
# =====================================
def load_loss_data(filepath, v_bias):
    df = pd.read_csv(filepath)
    df.columns = df.columns.str.strip()

    n_data = df["photon_number"].values.astype(np.float64)
    loss_data = df["loss_tangent"].values.astype(np.float64)
    nu = df["bias_frequency"].values.astype(np.float64)
    power = df["drive_power"].values.astype(np.float64)

    valid_mask = (
        np.isfinite(n_data)
        & np.isfinite(loss_data)
        & np.isfinite(nu)
        & (n_data > 0)
        & (nu >= 0)
    )

    n_data = n_data[valid_mask]
    loss_data = loss_data[valid_mask]
    nu = nu[valid_mask]
    power = power[valid_mask]

    dE_dt = 2.0 * v_bias * nu * E_mean
    E_ac = E_vac * np.sqrt(n_data)
    return dE_dt, loss_data, E_ac, n_data, nu, power


if __name__ == "__main__":
    start_time = time.time()
    snapshot_config(COMP_DIR, tag="tau_compute")

    route_prefix = "HYBRID" if cfg["is_hybrid"] else ("JOINT" if IS_JOINT else "SINGLE")
    mode_label = f"{route_prefix} ({', '.join(TARGET_VOLTAGES)}) | {cfg['pass_tag']}"
    if TAU_PERIODIC:
        scope_str = "Outer-Only" if TAU_ENV_OUTER_ONLY else "Full-Cycle"
        solver_label = f"Periodic CN [{scope_str}, g_env={TAU_GAMMA_ENV_MHZ:g} MHz]"
    else:
        solver_label = "Domain-Split DblHyp CN"

    print(
        f"--- STARTING TAU COMPUTE [{mode_label}] ({SPATIAL_MODE} | {solver_label}) ---",
        flush=True,
    )
    print(
        f"Parameters: p_tau={P_TAU_D:.4f} D, G1={G1_GHZ*1e3:.4f} MHz, tan0={TAN0:.4e} | "
        f"f0={F0_GHZ:.6f} GHz | N_quad={N_QUAD} (+{N_GRAZ} grazing, +{N_POS} pos)",
        flush=True,
    )

    dfs_out = []
    for v_str in TARGET_VOLTAGES:
        t_v0 = time.time()
        v_cfg = get_paths(volt=v_str)
        v_bias = float(v_cfg["V_bias"])
        tan_bg_v = get_tan_bg(v_str)

        eb_v, loss_v, eac_v, nph_v, nu_v, drive_v = load_loss_data(v_cfg["clean_csv"], v_bias)

        # Reference single-ramp DblHyp curve (always computed; anchors intra-valley y_tau_mem cleanly)
        unit_loss_dbl = compute_unit_loss_curve(
            P_TAU_D,
            G1_GHZ,
            E0_RAD_NS,
            eb_v,
            eac_v,
            QUAD,
            SPATIAL,
            nn_val=NN,
        )

        if TAU_PERIODIC:
            unit_loss = compute_unit_loss_curve(
                P_TAU_D,
                G1_GHZ,
                E0_RAD_NS,
                eb_v,
                eac_v,
                QUAD,
                SPATIAL,
                nn_val=NN,
                periodic=True,
                nu_arr=nu_v,
                gamma_env_ghz=TAU_GAMMA_ENV_MHZ * 1e-3,
                env_outer_only=TAU_ENV_OUTER_ONLY,
            )
        else:
            unit_loss = unit_loss_dbl

        unit_loss_pure = eval_unit_loss_curve_mode(
            1,
            float(P_TAU_D),
            float(G1_GHZ),
            float(E0_RAD_NS),
            eb_v,
            eac_v,
            QUAD["x_u_base"],
            QUAD["w_u_base"],
            QUAD["x_g_base"],
            QUAD["w_g_base"],
            QUAD["u_w"],
            QUAD["y_w"],
            QUAD["y_n"],
            QUAD["sin_u"],
            QUAD["cos_u"],
            QUAD["sin2_u"],
            float(NN),
            float(np.sqrt(NN)),
            RABI_COEFF,
            V_COEFF,
            SPATIAL["r_ac"],
            SPATIAL["r_dc"],
            SPATIAL["w_r"],
            1.0,
        )

        tau_loss = TAN0 * unit_loss
        tau_loss_dbl = TAN0 * unit_loss_dbl
        tau_loss_pure = TAN0 * unit_loss_pure

        # Keep y_tau_mem anchored to intra-valley memory (|PureCN - DblHyp|) so S_fit's
        # mem_frac_max filter masks the Mid valley trough without rejecting high-nu periodic points.
        y_tau_mem = np.abs(tau_loss_pure - tau_loss_dbl)
        y_tau_per_shift = np.abs(tau_loss_dbl - tau_loss)
        s_loss = loss_v - (tan_bg_v + tau_loss)

        df_v = pd.DataFrame({
            "power": drive_v,
            "bias_frequency": nu_v,
            "n_ph": nph_v,
            "dE_dt": eb_v,
            "y_exp": loss_v,
            "y_tau": tau_loss,
            "y_tau_dbl": tau_loss_dbl,
            "y_tau_pure": tau_loss_pure,
            "y_tau_mem": y_tau_mem,
            "y_tau_per_shift": y_tau_per_shift,
            "y_S": s_loss,
            "V_bias": np.full(len(loss_v), v_bias, dtype=np.float64),
            "voltage": v_str,
        })
        dfs_out.append(df_v)

        if IS_JOINT:
            per_v_path = COMP_DIR / f"processed_compute_{v_str}.csv"
            df_v.to_csv(per_v_path, index=False)
            print(
                f"  [{v_str}] N={len(df_v)} | tan_bg={tan_bg_v:.4e} | "
                f"max_per_shift={float(np.max(y_tau_per_shift))*1e6:.3f} ppm | "
                f"{time.time() - t_v0:.2f} s | Saved slice to {per_v_path.name}",
                flush=True,
            )
        else:
            print(
                f"  [{v_str}] N={len(df_v)} | tan_bg={tan_bg_v:.4e} | "
                f"max_per_shift={float(np.max(y_tau_per_shift))*1e6:.3f} ppm | "
                f"{time.time() - t_v0:.2f} s",
                flush=True,
            )

    df_combined = pd.concat(dfs_out, ignore_index=True)
    df_combined.to_csv(OUTPUT_FILE, index=False)

    elapsed = time.time() - start_time
    print(f"--- COMPUTATION COMPLETE IN {elapsed:.2f} SECONDS! ---", flush=True)
    print(f"--- CURVES SAVED TO {OUTPUT_FILE} (Total N={len(df_combined)}) ---", flush=True)
