import sys
import time
from pathlib import Path

import numpy as np
import numpy.polynomial.legendre as leg
import pandas as pd
from numba import njit, prange

# =====================================
# 1. DIRECTORY & CONFIGURATION
# =====================================
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from project_config import get_fitted_stage_params, get_paths, snapshot_config

cfg = get_paths()

IS_JOINT = cfg["is_joint"]
TARGET_VOLTAGES = cfg["voltages"]
COMP_DIR = cfg["comp_dir"]
OUTPUT_FILE = cfg["processed_csv"]

SPATIAL_MODE = cfg["spatial_mode"]
SPATIAL_FILE = cfg["spatial_npz"]
N_SPATIAL = cfg["solver"]["n_spatial"]

# =====================================
# 2. CONSTANTS, SPATIAL NODES & FITTED PARAMS
# =====================================
DEBYE = 3.33564e-30
HBAR = 1.054571817e-34

RABI_COEFF = (DEBYE / HBAR) * 1e-9          # Converts (p [D] * E_ac [V/m]) to GHz
V_COEFF = (2.0 * DEBYE / HBAR) * 1e-18      # Converts (2 * p [D] * dE_dt [V/(m*s)]) to GHz^2

NN = cfg["solver"]["nn_cutoff"]
SQRT_NN = np.sqrt(NN)
N_QUAD = cfg["solver"]["n_quad"]
x_leg, w_leg = leg.leggauss(N_QUAD)

U_N = (np.pi / 4.0) * x_leg + (np.pi / 4.0)
U_W = (np.pi / 4.0) * w_leg
Y_N = 0.5 * x_leg + 0.5
Y_W = 0.5 * w_leg

SIN_U = np.sin(U_N)
COS_U = np.cos(U_N)
SIN2_U = SIN_U ** 2

# Load HFSS spatial field data
spatial_data = np.load(SPATIAL_FILE)
E_k = spatial_data["E_k"]
W_k = spatial_data["W_k"]
E_mean = float(spatial_data["E_mean"])
E_vac = float(spatial_data["E_vac"])

r_abs = np.abs(E_k) / E_mean
R_MAX = float(np.max(r_abs))

if SPATIAL_MODE in ("burin_log_pdf", "burin_ac_only"):
    R_MIN = R_MAX / (2.0 * R_MAX - 1.0)
    x_u, w_u = leg.leggauss(N_SPATIAL)
    u_min, u_max = np.log(R_MIN), np.log(R_MAX)
    u_nodes = 0.5 * (u_max - u_min) * x_u + 0.5 * (u_max - u_min)
    R_AC_NODES = np.exp(u_nodes)
    R_DC_NODES = R_AC_NODES.copy() if SPATIAL_MODE == "burin_log_pdf" else np.ones_like(R_AC_NODES)
    W_R_NODES = 0.5 * w_u
elif SPATIAL_MODE in ("hfss_histogram", "hfss_ac_only"):
    mask = r_abs > 1e-6
    R_AC_NODES = r_abs[mask]
    R_DC_NODES = R_AC_NODES.copy() if SPATIAL_MODE == "hfss_histogram" else np.ones_like(R_AC_NODES)
    W_R_NODES = W_k[mask] / np.sum(W_k[mask])
    R_MIN = float(np.min(R_AC_NODES))
elif SPATIAL_MODE == "uniform":
    R_AC_NODES = np.array([1.0], dtype=np.float64)
    R_DC_NODES = np.array([1.0], dtype=np.float64)
    W_R_NODES = np.array([1.0], dtype=np.float64)
    R_MIN = 1.0
else:
    raise ValueError(f"Unknown SPATIAL_MODE: {SPATIAL_MODE}")

# Pulls [tau_results.<mat>.<res>.Joint_3V_5V] in joint mode or [....5V] in single mode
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
# 3. CRACK-NICOLSON & HYBRID LOSS ENGINE
# =====================================
@njit(fastmath=True, inline="always")
def cn_step(y1, y2, y3, y4, t, dt, Om, k1, k2, v):
    vt_old = v * t
    dy1_old = -k2 * y1 + vt_old * y2
    dy2_old = -vt_old * y1 - k2 * y2 + Om * y3
    dy3_old = -Om * y2 - k1 * y3

    dt2 = 0.5 * dt
    V1 = y1 + dy1_old * dt2
    V2 = y2 + dy2_old * dt2
    V3 = y3 + dy3_old * dt2 + k1 * dt

    t_new = t + dt
    vt_new = v * t_new

    a = 1.0 + k2 * dt2
    b = vt_new * dt2
    c = Om * dt2
    d = 1.0 + k1 * dt2

    det = d * (a**2 + b**2) + a * (c**2)
    inv_det = 1.0 / det

    y1_new = ((a * d + c**2) * V1 + b * d * V2 + b * c * V3) * inv_det
    y2_new = (-b * d * V1 + a * d * V2 + a * c * V3) * inv_det
    y3_new = (b * c * V1 - a * c * V2 + (a**2 + b**2) * V3) * inv_det
    y4_new = y4 - k1 * dt2 * (y3 + y3_new) + k1 * dt

    return y1_new, y2_new, y3_new, y4_new, t_new

@njit(fastmath=True)
def LTI_cn(Om, k1, v, NN_val):
    k2 = k1 / 2.0
    sq_v = np.sqrt(v)
    inv_sq_v = 1.0 / sq_v

    t_min = -NN_val * inv_sq_v
    t_max = NN_val * inv_sq_v + np.log(NN_val) / k1
    kk_n = k1 * inv_sq_v
    Om_n = Om * inv_sq_v

    tt_n_min_sq = NN_val**2
    kk_n_sq = kk_n**2
    Om_n_sq = Om_n**2

    D = kk_n_sq + 2.0 * Om_n_sq + 4.0 * tt_n_min_sq
    sqrt_val = np.sqrt(kk_n_sq + 2.0 * Om_n_sq)

    y04 = -(kk_n * Om_n_sq * np.arctan(2.0 * NN_val / sqrt_val)) / sqrt_val
    y1 = (-4.0 * Om_n * NN_val) / D
    y2 = (2.0 * kk_n * Om_n) / D
    y3 = (kk_n_sq + 4.0 * tt_n_min_sq) / D
    y4 = y04

    t = t_min
    dt_base = 0.02 * inv_sq_v
    dt_relax = 0.1 / k1

    while t < t_max:
        dist = abs(t * sq_v)
        scale_base = min(1.0 + 0.8 * dist, 25.0)
        scale_relax = min(1.0 + 0.133 * dist, 5.0)
        dt = min(dt_base * scale_base, dt_relax * scale_relax)
        if t + dt > t_max:
            dt = t_max - t
        y1, y2, y3, y4, t = cn_step(y1, y2, y3, y4, t, dt, Om, k1, k2, v)

    tt_n_max = sq_v * t_max
    y04_max = (kk_n * Om_n_sq * np.arctan(2.0 * tt_n_max / sqrt_val)) / sqrt_val
    missing_tails = (np.pi * kk_n * Om_n_sq) / sqrt_val - y04_max

    return y4 + missing_tails

@njit(fastmath=True, parallel=True)
def compute_unit_loss_curve(
    p_val, k1_ghz, Eb_arr, E_ac,
    u_w, y_w, y_n, sin_u, cos_u, sin2_u,
    nn_val, sqrt_nn, rabi_c, v_c,
    r_ac_nodes, r_dc_nodes, w_r_nodes
):
    """
    Computes the normalized spatial AC/DC loss curve L_i(p, k1) in [0, 1]
    for all experimental data points i.
    """
    n_points = len(Eb_arr)
    total_loss = np.zeros(n_points)
    n_quad_u = len(u_w)
    n_quad_y = len(y_w)
    n_radii = len(r_ac_nodes)
    inv_nn_val = 1.0 / nn_val

    for i in prange(n_points):
        Om_base = rabi_c * p_val * E_ac[i]
        if Om_base <= 0.0:
            continue
        v_base = v_c * p_val * Eb_arr[i]

        point_loss = 0.0
        active_w_sum = 0.0

        # Spatial quadrature loop over r = |E_local| / E_mean
        for r_idx in range(n_radii):
            Om_local = Om_base * r_ac_nodes[r_idx]
            v_local = v_base * r_dc_nodes[r_idx]
            w_r = w_r_nodes[r_idx]

            if Om_local <= 0.0:
                continue

            local_sum = 0.0

            # Internal tunneling angle u: sin(u) = Delta_0 / E_0
            for ui in range(n_quad_u):
                s_u = sin_u[ui]
                c_u = cos_u[ui]
                s2_u = sin2_u[ui]

                Om_ui = Om_local * s_u
                v_ui = v_local * c_u
                k1_l = k1_ghz * s2_u

                v_ui_cond1 = v_ui < 0.01 * Om_ui * k1_l
                if not v_ui_cond1:
                    adiab_coeff = np.pi * (Om_ui**2) / (2.0 * v_ui)
                    k1_l_cond3 = k1_l < 0.3 * v_ui / (Om_ui * sqrt_nn)
                else:
                    adiab_coeff = 0.0
                    k1_l_cond3 = False

                inv_k1_l_sq_2 = 2.0 / (k1_l**2)
                cond2_thresh = k1_l / (3.0 * sqrt_nn)

                int_y = 0.0

                # Dipole orientation projection y = |cos(theta)|
                for yi in range(n_quad_y):
                    y_val = y_n[yi]
                    Om_l = Om_ui * y_val
                    v_l = v_ui * y_val
                    Om_l_sq = Om_l**2

                    if v_ui_cond1:
                        denom = np.sqrt(1.0 + Om_l_sq * inv_k1_l_sq_2)
                        val = np.pi * Om_l_sq / denom
                    elif (Om_l_sq < v_l * inv_nn_val) or (Om_l < cond2_thresh):
                        val = np.pi * Om_l_sq
                    elif k1_l_cond3:
                        val = 2.0 * v_l * (1.0 - np.exp(-adiab_coeff * y_val))
                    else:
                        val = LTI_cn(Om_l, k1_l, v_l, nn_val) * v_l

                    int_y += val * y_w[yi]

                local_sum += (int_y / s_u) * u_w[ui]

            # Normalized loss factor at spatial node r_idx, weighted by energy fraction w_r
            norm_local_loss = 3.0 * local_sum / max(np.pi * (Om_local**2), 1e-100)
            point_loss += w_r * norm_local_loss
            active_w_sum += w_r

        if active_w_sum > 0.0:
            total_loss[i] = point_loss / active_w_sum

    return total_loss


# =====================================
# 4. LOAD EXPERIMENTAL DATA & EXECUTE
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
        & (n_data > 0) # type: ignore
        & (nu >= 0) # type: ignore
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

    mode_label = f"JOINT ({', '.join(TARGET_VOLTAGES)})" if IS_JOINT else f"SINGLE ({TARGET_VOLTAGES[0]})"
    print(f"--- STARTING TAU COMPUTE [{mode_label}] ({SPATIAL_MODE}) ---", flush=True)
    print(f"Parameters: p_tau={P_TAU_D:.4f} D, G1={G1_GHZ*1e3:.4f} MHz, tan0={TAN0:.4e}", flush=True)

    dfs_out = []
    for v_str in TARGET_VOLTAGES:
        v_cfg = get_paths(volt=v_str)
        v_bias = float(v_cfg["V_bias"])
        tan_bg_v = get_tan_bg(v_str)

        eb_v, loss_v, eac_v, nph_v, nu_v, drive_v = load_loss_data(v_cfg["clean_csv"], v_bias)

        unit_loss = compute_unit_loss_curve(
            P_TAU_D, G1_GHZ, eb_v, eac_v,
            U_W, Y_W, Y_N, SIN_U, COS_U, SIN2_U,
            NN, SQRT_NN, RABI_COEFF, V_COEFF,
            R_AC_NODES, R_DC_NODES, W_R_NODES
        )

        tau_loss = TAN0 * unit_loss
        s_loss = loss_v - (tan_bg_v + tau_loss)

        df_v = pd.DataFrame({
            "power": drive_v,
            "bias_frequency": nu_v,
            "n_ph": nph_v,
            "dE_dt": eb_v,
            "y_exp": loss_v,
            "y_tau": tau_loss,
            "y_S": s_loss,
            "V_bias": np.full(len(loss_v), v_bias, dtype=np.float64),
            "voltage": v_str,
        })
        dfs_out.append(df_v)

        # In joint mode, also write per-voltage slices inside Joint/3V_5V/Compute/
        # without touching the standalone 3V/ or 5V/ folders
        if IS_JOINT:
            per_v_path = COMP_DIR / f"processed_compute_{v_str}.csv"
            df_v.to_csv(per_v_path, index=False)
            print(
                f"  [{v_str}] N={len(df_v)} | tan_bg={tan_bg_v:.4e} | Saved slice to {per_v_path.name}",
                flush=True,
            )

    df_combined = pd.concat(dfs_out, ignore_index=True)
    df_combined.to_csv(OUTPUT_FILE, index=False)

    elapsed = time.time() - start_time
    print(f"--- COMPUTATION COMPLETE IN {elapsed:.2f} SECONDS! ---", flush=True)
    print(f"--- CURVES SAVED TO {OUTPUT_FILE} (Total N={len(df_combined)}) ---", flush=True)
