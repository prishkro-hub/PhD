import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import exp1

# =====================================
# 1. DIRECTORY & CONFIGURATION
# =====================================
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bloch_solver import (
    build_quadrature,
    compute_unit_loss_curve,
    load_spatial_nodes,
    resolve_f0_ghz,
)
from project_config import get_fitted_stage_params, get_paths, snapshot_config

cfg = get_paths()
IS_JOINT = cfg["is_joint"]
IS_HYBRID = cfg["is_hybrid"]
TARGET_VOLTAGES = cfg["voltages"]
COMP_DIR = cfg["comp_dir"]
INPUT_FILE = cfg["processed_csv"]
OUTPUT_FILE = cfg["final_csv"]
SPATIAL_MODE = cfg["spatial_mode"]

# Solver config
slv_cfg = cfg["solver"]
NN = float(slv_cfg["nn_cutoff"])
N_QUAD = int(slv_cfg["n_quad"])
N_GRAZ = int(slv_cfg.get("n_graz", 16))

F0_GHZ = resolve_f0_ghz(cfg)
E0_RAD_NS = 2.0 * np.pi * F0_GHZ

# Load fitted S-TLS and tan_S0 parameters from Params/<Material>.toml
S0_FIT = get_fitted_stage_params("tan_s0_results")
S_FIT = get_fitted_stage_params("s_tls_results")

# =====================================
# 2. QUADRATURE & SPATIAL FIELD NODES
# =====================================
QUAD = build_quadrature(N_QUAD, n_graz=N_GRAZ)
SPATIAL = load_spatial_nodes(cfg)
E_vac = SPATIAL["E_vac"]


# =====================================
# 3. PARAMETER HELPERS & EXECUTION
# =====================================
def get_tan_s0_abcd(s0_fit_dict, volt_str=None):
    suffix = f"_{volt_str}" if (volt_str and f"log10_A_param_{volt_str}" in s0_fit_dict) else ""
    return (
        10.0 ** float(s0_fit_dict[f"log10_A_param{suffix}"]),
        float(s0_fit_dict[f"B_param{suffix}"]),
        float(s0_fit_dict[f"C_param{suffix}"]),
        10.0 ** float(s0_fit_dict[f"log10_D_param{suffix}"]),
    )


def get_s_params(s_fit_dict, volt_str=None):
    """
    Returns (p_S_D, k1_GHz, A_val) for volt_str.
    Uses per-voltage keys (p_s_D_3V, log10_GS_MHz_3V, A_val_3V) in Hybrid mode,
    and falls back cleanly to shared keys (p_s_D, log10_GS_MHz, A_val) in Single/Joint mode.
    """
    suffix = f"_{volt_str}" if (volt_str and f"p_s_D_{volt_str}" in s_fit_dict) else ""
    p_val = float(s_fit_dict[f"p_s_D{suffix}"])
    g_key = f"log10_GS_MHz{suffix}"
    if g_key not in s_fit_dict and f"log_10_GS_MHz{suffix}" in s_fit_dict:
        g_key = f"log_10_GS_MHz{suffix}"
    k1_ghz = 10.0 ** (float(s_fit_dict[g_key]) - 3.0)  # MHz -> GHz
    a_val = float(
        s_fit_dict.get(
            f"A_val_{volt_str}",
            s_fit_dict.get(f"A_val{suffix}", s_fit_dict.get("A_val", 1.0)),
        )
    )
    return p_val, k1_ghz, a_val


def calc_tan_s0(Eb_array, A, B, C, D):
    out = np.zeros_like(Eb_array, dtype=np.float64)
    pos = Eb_array > 0.0
    if np.any(pos):
        u0 = D / Eb_array[pos]
        u1 = u0 * np.exp(2.0 * C)
        out[pos] = A * np.exp(B * 0.5 * (exp1(u0) - exp1(u1)))
    return out


if __name__ == "__main__":
    start_time = time.time()
    snapshot_config(COMP_DIR, tag="S_compute")

    route_prefix = "HYBRID" if IS_HYBRID else ("JOINT" if IS_JOINT else "SINGLE")
    mode_label = f"{route_prefix} ({', '.join(TARGET_VOLTAGES)}) | {cfg['pass_tag']}"
    print(
        f"--- STARTING S COMPUTE [{mode_label}] ({SPATIAL_MODE} | Domain-Split DblHyp CN) ---",
        flush=True,
    )
    print(
        f"f0={F0_GHZ:.6f} GHz | N_quad={N_QUAD} (+{N_GRAZ} grazing)",
        flush=True,
    )

    df = pd.read_csv(INPUT_FILE)
    df.columns = df.columns.str.strip()

    n_data = df["n_ph"].values.astype(np.float64)
    exp_data = df["y_exp"].values.astype(np.float64)
    tau_data = df["y_tau"].values.astype(np.float64)
    eb_data = df["dE_dt"].values.astype(np.float64)
    nu_data = df["bias_frequency"].values.astype(np.float64)
    pwr_data = df["power"].values.astype(np.float64)
    volt_data = (
        df["voltage"].astype(str).values
        if "voltage" in df.columns
        else np.full(len(df), TARGET_VOLTAGES[0], dtype=str)
    )
    vbias_data = (
        df["V_bias"].values.astype(np.float64)
        if "V_bias" in df.columns
        else np.full(len(df), float(cfg["V_bias"]), dtype=np.float64)
    )

    valid_mask = (
        np.isfinite(n_data)
        & np.isfinite(exp_data)
        & np.isfinite(tau_data)
        & (n_data > 0)
    )

    n_v = n_data[valid_mask]
    exp_v = exp_data[valid_mask]
    tau_v = tau_data[valid_mask]
    eb_v = eb_data[valid_mask]
    nu_v = nu_data[valid_mask]
    pwr_v = pwr_data[valid_mask]
    volt_v = volt_data[valid_mask]
    vbias_v = vbias_data[valid_mask]
    eac_v = E_vac * np.sqrt(n_v)

    unit_loss = np.zeros_like(eb_v)
    tan_s0_v = np.zeros_like(eb_v)
    a_scale_v = np.ones_like(eb_v)

    for v_tag in TARGET_VOLTAGES:
        m = volt_v == v_tag
        if not np.any(m):
            continue
        p_best_v, k1_best_v, a_val_v = get_s_params(S_FIT, v_tag)
        A, B, C, D = get_tan_s0_abcd(S0_FIT, v_tag)
        print(
            f"  [{v_tag}] N={int(np.sum(m))} | p_S={p_best_v:.4f} D, "
            f"G_S={k1_best_v*1e3:.2f} MHz, A={a_val_v:.4f}",
            flush=True,
        )
        unit_loss[m] = compute_unit_loss_curve(
            p_best_v,
            k1_best_v,
            E0_RAD_NS,
            eb_v[m],
            eac_v[m],
            QUAD,
            SPATIAL,
            nn_val=NN,
        )
        tan_s0_v[m] = calc_tan_s0(eb_v[m], A, B, C, D)
        a_scale_v[m] = a_val_v

    s_loss = a_scale_v * tan_s0_v * unit_loss

    df_out = pd.DataFrame({
        "power": pwr_v,
        "bias_frequency": nu_v,
        "n_ph": n_v,
        "dE_dt": eb_v,
        "y_exp": exp_v,
        "y_tau": tau_v,
        "y_S": s_loss,
        "V_bias": vbias_v,
        "voltage": volt_v,
    })

    df_out.to_csv(OUTPUT_FILE, index=False)
    if IS_JOINT:
        for v_tag in TARGET_VOLTAGES:
            df_out[df_out["voltage"] == v_tag].to_csv(
                COMP_DIR / f"final_results_{v_tag}.csv", index=False
            )

    print(f"--- S COMPUTATION COMPLETE IN {time.time() - start_time:.2f} s ---", flush=True)
    print(f"--- CURVES SAVED TO {OUTPUT_FILE} (N={len(df_out)}) ---", flush=True)
