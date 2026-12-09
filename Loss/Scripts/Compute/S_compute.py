import sys
import time
from pathlib import Path

import numpy as np
import numpy.polynomial.legendre as leg
import pandas as pd
from numba import njit, prange
from schwimmbad import MPIPool
from scipy.special import exp1

# =====================================
# 1. DIRECTORY & CONFIGURATION
# =====================================
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from project_config import get_fitted_stage_params, get_paths, snapshot_config

cfg = get_paths()
IS_JOINT = cfg["is_joint"]
TARGET_VOLTAGES = cfg["voltages"]
COMP_DIR = cfg["comp_dir"]
INPUT_FILE = cfg["processed_csv"]
OUTPUT_FILE = cfg["final_csv"]

SPATIAL_MODE = cfg["spatial_mode"]
SPATIAL_FILE = cfg["spatial_npz"]
N_SPATIAL = cfg["solver"]["n_spatial"]

# Load fitted S-TLS and tan_S0 parameters from fitted_params.toml
S0_FIT = get_fitted_stage_params("tan_s0_results")
S_FIT = get_fitted_stage_params("s_tls_results")

# Adjust key names here if your S_fit analysis script uses different TOML keys
P_BEST = float(S_FIT["p_s_D"])
K1_BEST = 10.0 ** (float(S_FIT["log10_GS_MHz"]) - 3.0)  # MHz -> GHz

# =====================================
# 2. CONSTANTS & QUADRATURE ARRAYS
# =====================================
V_BIAS = cfg["V_bias"]
DEBYE = 3.33564e-30
HBAR = 1.054571817e-34

RABI_COEFF = (DEBYE / HBAR) * 1e-9          # Converts (p [D] * E_ac [v/m]) to GHz
V_COEFF = (2.0 * DEBYE / HBAR) * 1e-18      # Converts (2 * p [D] * dE_dt [V/(m*s)]) to GHz^2

NN = cfg["solver"]["nn_cutoff"]  # Stable cutoff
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
    u_nodes = 0.5 * (u_max - u_min) * x_u + 0.5 * (u_max + u_min)
    R_AC_NODES = np.exp(u_nodes)
    if SPATIAL_MODE == "burin_log_pdf":
        R_DC_NODES = R_AC_NODES.copy()
    else:
        R_DC_NODES = np.ones_like(R_AC_NODES)
    W_R_NODES = 0.5 * w_u
elif SPATIAL_MODE in ("hfss_histogram", "hfss_ac_only"):
    mask = r_abs > 1e-6
    R_AC_NODES = r_abs[mask]
    if SPATIAL_MODE == "hfss_histogram":
        R_DC_NODES = R_AC_NODES.copy()
    else:
        R_DC_NODES = np.ones_like(R_AC_NODES)
    W_R_NODES = W_k[mask] / np.sum(W_k[mask])
    R_MIN = float(np.min(R_AC_NODES))
elif SPATIAL_MODE == "uniform":
    R_AC_NODES = np.array([1.0], dtype=np.float64)
    R_DC_NODES = np.array([1.0], dtype=np.float64)
    W_R_NODES = np.array([1.0], dtype=np.float64)
    R_MIN = 1.0
else:
    raise ValueError(f"Unknown SPATIAL_MODE: {SPATIAL_MODE}")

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
# 4. TAN_S0 ENVELOPE & EXECUTION
# =====================================
def get_tan_s0_abcd(s0_fit, volt_str=None):
    suffix = f"_{volt_str}" if (volt_str and f"log10_A_param_{volt_str}" in s0_fit) else ""
    return (
        10.0 ** float(s0_fit[f"log10_A_param{suffix}"]),
        float(s0_fit[f"B_param{suffix}"]),
        float(s0_fit[f"C_param{suffix}"]),
        10.0 ** float(s0_fit[f"log10_D_param{suffix}"]),
    )


def get_a_scale(s_fit, volt_str=None):
    if volt_str and f"A_val_{volt_str}" in s_fit:
        return float(s_fit[f"A_val_{volt_str}"])
    return float(s_fit.get("A_val", 1.0))


def calc_tan_s0(Eb_array, A, B, C, D):
    u0 = D / Eb_array
    u1 = u0 * np.exp(2.0 * C)
    return A * np.exp(B * 0.5 * (exp1(u0) - exp1(u1)))


if __name__ == "__main__":
    start_time = time.time()
    snapshot_config(COMP_DIR, tag="S_compute")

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

    valid_mask = np.isfinite(n_data) & np.isfinite(exp_data) & np.isfinite(tau_data) & (n_data > 0) # type: ignore

    n_v = n_data[valid_mask]
    exp_v = exp_data[valid_mask]
    tau_v = tau_data[valid_mask]
    eb_v = eb_data[valid_mask]
    nu_v = nu_data[valid_mask]
    pwr_v = pwr_data[valid_mask]
    volt_v = volt_data[valid_mask]
    vbias_v = vbias_data[valid_mask]
    eac_v = E_vac * np.sqrt(n_v)

    unit_loss = compute_unit_loss_curve(
        P_BEST, K1_BEST, eb_v, eac_v,
        U_W, Y_W, Y_N, SIN_U, COS_U, SIN2_U,
        NN, SQRT_NN, RABI_COEFF, V_COEFF,
        R_AC_NODES, R_DC_NODES, W_R_NODES,
    )

    tan_s0_v = np.zeros_like(eb_v)
    a_scale_v = np.ones_like(eb_v)
    for v_tag in np.unique(volt_v): # type: ignore
        m = (volt_v == v_tag)
        A, B, C, D = get_tan_s0_abcd(S0_FIT, v_tag)
        tan_s0_v[m] = calc_tan_s0(eb_v[m], A, B, C, D)
        a_scale_v[m] = get_a_scale(S_FIT, v_tag)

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
