import argparse
import re
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import numpy.polynomial.legendre as leg
import pandas as pd
from numba import njit, prange

# =====================================
# 1. PATHS & CLI CONFIGURATION
# =====================================
SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "Scripts"
if not SCRIPTS_DIR.exists():
    SCRIPTS_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPTS_DIR))

from project_config import get_fitted_stage_params, get_paths

DEBYE = 3.33564e-30
HBAR = 1.054571817e-34
RABI_COEFF = (DEBYE / HBAR) * 1e-9          # (p [D] * E_ac [V/m]) -> rad/ns
V_COEFF = (2.0 * DEBYE / HBAR) * 1e-18      # (2 * p [D] * dE_dt [V/(m*s)]) -> (rad/ns)^2


def parse_args():
    p = argparse.ArgumentParser(description="Benchmark Hybrid vs Pure-CN vs Double-Crossing Hyperbolic CN.")
    p.add_argument("--volt", default=None, help="Target single voltage dataset to evaluate (e.g. 5V or 3V).")
    p.add_argument(
        "--params-from",
        default=None,
        help="Voltage tag in fitted_params.toml to pull [tau_results] from (e.g. Joint_3V_5V). Defaults to --volt.",
    )
    p.add_argument("--f0-ghz", type=float, default=None, help="Resonator center frequency in GHz (auto-detected if omitted).")
    return p.parse_args()


def resolve_f0_ghz(cfg, override_ghz=None):
    if override_ghz is not None:
        return float(override_ghz)
    spec = cfg.get("spec", {})
    for key, scale in [("f0_GHz", 1.0), ("f_res_GHz", 1.0), ("f0_Hz", 1e-9), ("f_res_Hz", 1e-9), ("f0_MHz", 1e-3)]:
        if key in spec:
            return float(spec[key]) * scale
    m = re.search(r"([0-9]+(?:\.[0-9]+)?)\s*_?MHz", cfg["resonator"], re.IGNORECASE)
    if m:
        return float(m.group(1)) * 1e-3
    raise ValueError("Could not infer f0 in GHz from config/resonator name; pass --f0-ghz explicitly.")


# =====================================
# 2. SOLVER 1 & 2: LINEAR CRANK-NICOLSON
# =====================================
@njit(fastmath=True, inline="always")
def cn_step_lin(y1, y2, y3, y4, t, dt, Om, k1, k2, v):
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

    det = d * (a * a + b * b) + a * (c * c)
    inv_det = 1.0 / det

    y1_new = ((a * d + c * c) * V1 + b * d * V2 + b * c * V3) * inv_det
    y2_new = (-b * d * V1 + a * d * V2 + a * c * V3) * inv_det
    y3_new = (b * c * V1 - a * c * V2 + (a * a + b * b) * V3) * inv_det
    y4_new = y4 - k1 * dt2 * (y3 + y3_new) + k1 * dt
    return y1_new, y2_new, y3_new, y4_new, t_new


@njit(fastmath=True)
def LTI_cn(Om, k1, v, NN_val, include_rem):
    k2 = 0.5 * k1
    sq_v = np.sqrt(v)
    inv_sq_v = 1.0 / sq_v

    t_min = -NN_val * inv_sq_v
    t_max = NN_val * inv_sq_v + np.log(NN_val) / k1
    kk_n = k1 * inv_sq_v
    Om_n = Om * inv_sq_v

    kk_n_sq = kk_n * kk_n
    Om_n_sq = Om_n * Om_n
    D = kk_n_sq + 2.0 * Om_n_sq + 4.0 * NN_val * NN_val
    sqrt_val = np.sqrt(kk_n_sq + 2.0 * Om_n_sq)

    y04 = -(kk_n * Om_n_sq * np.arctan(2.0 * NN_val / sqrt_val)) / sqrt_val
    y1 = (-4.0 * Om_n * NN_val) / D
    y2 = (2.0 * kk_n * Om_n) / D
    y3 = (kk_n_sq + 4.0 * NN_val * NN_val) / D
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
        y1, y2, y3, y4, t = cn_step_lin(y1, y2, y3, y4, t, dt, Om, k1, k2, v)

    tt_n_max = sq_v * t_max
    y04_max = (kk_n * Om_n_sq * np.arctan(2.0 * tt_n_max / sqrt_val)) / sqrt_val
    missing_tails = (np.pi * kk_n * Om_n_sq) / sqrt_val - y04_max

    if include_rem:
        return y4 + missing_tails + (1.0 - y3)
    return y4 + missing_tails


# =====================================
# 3. SOLVER 3: HYPERBOLIC DOUBLE-CROSSING CN
# =====================================
@njit(fastmath=True, inline="always")
def cn_step_hyp(y1, y2, y3, y4, det_old, Om_old, k1_old, det_new, Om_new, k1_new, dt):
    k2_old = 0.5 * k1_old
    k2_new = 0.5 * k1_new

    dy1_old = -k2_old * y1 + det_old * y2
    dy2_old = -det_old * y1 - k2_old * y2 + Om_old * y3
    dy3_old = -Om_old * y2 - k1_old * (y3 - 1.0)

    dt2 = 0.5 * dt
    V1 = y1 + dy1_old * dt2
    V2 = y2 + dy2_old * dt2
    V3 = y3 + dy3_old * dt2 + k1_new * dt2

    a = 1.0 + k2_new * dt2
    b = det_new * dt2
    c = Om_new * dt2
    d = 1.0 + k1_new * dt2

    det_m = d * (a * a + b * b) + a * (c * c)
    inv_det = 1.0 / det_m

    y1_new = ((a * d + c * c) * V1 + b * d * V2 + b * c * V3) * inv_det
    y2_new = (-b * d * V1 + a * d * V2 + a * c * V3) * inv_det
    y3_new = (b * c * V1 - a * c * V2 + (a * a + b * b) * V3) * inv_det
    y4_new = y4 + dt2 * (k1_old * (1.0 - y3) + k1_new * (1.0 - y3_new))
    return y1_new, y2_new, y3_new, y4_new


@njit(fastmath=True, inline="always")
def antideriv_E(Delta, Delta_0):
    E_val = np.sqrt(Delta * Delta + Delta_0 * Delta_0)
    return 0.5 * (Delta * E_val + (Delta_0 * Delta_0) * np.log((Delta + E_val) / max(Delta_0, 1e-30)))


@njit(fastmath=True)
def integrate_hyp_segment_cn(
    t_start, t_end, t_res_abs, Om_l, k1_l, v_eff, v_l, E0, Delta_0, y3_in, resolve_valley
):
    E_cur = np.sqrt((v_eff * t_start) ** 2 + Delta_0 * Delta_0)
    det_cur = E_cur - E0
    Om_cur = Om_l * (E0 / E_cur)
    k1_cur = k1_l * (E_cur / E0)
    k2_cur = 0.5 * k1_cur

    # Power-broadened steady-state initialization (strictly inside Bloch sphere)
    denom_ss = det_cur * det_cur + k2_cur * k2_cur + 0.5 * (Om_cur * Om_cur)
    inv_denom = 1.0 / max(denom_ss, 1e-30)
    y1 = (det_cur * Om_cur * y3_in) * inv_denom
    y2 = (k2_cur * Om_cur * y3_in) * inv_denom
    y3 = y3_in
    y4 = 0.0

    sq_vl = np.sqrt(max(v_l, 1e-30))
    E_w = max(sq_vl, Om_l, 0.5 * k1_l)
    t_w = E_w / max(v_l, 1e-30)
    t_span = t_end - t_start
    dt_core = min(0.02 * t_w, 0.02 * t_span)
    dt_relax = 0.1 / max(k1_l, 1e-30)

    t = t_start
    while t < t_end:
        dist_t = min(abs(t + t_res_abs), abs(t - t_res_abs))
        dt_geom = dt_core + 0.04 * dist_t
        dt_rel = dt_relax * min(1.0 + 0.15 * (dist_t / max(t_w, 1e-30)), 5.0)
        dt = min(dt_geom, dt_rel)
        if resolve_valley and abs(t) < t_res_abs:
            dt = min(dt, 0.12 / max(abs(det_cur), E_w))
        if t + dt > t_end:
            dt = t_end - t

        t_next = t + dt
        E_next = np.sqrt((v_eff * t_next) ** 2 + Delta_0 * Delta_0)
        det_next = E_next - E0
        Om_next = Om_l * (E0 / E_next)
        k1_next = k1_l * (E_next / E0)

        y1, y2, y3, y4 = cn_step_hyp(
            y1, y2, y3, y4,
            det_cur, Om_cur, k1_cur,
            det_next, Om_next, k1_next,
            dt,
        )
        t = t_next
        det_cur, Om_cur, k1_cur = det_next, Om_next, k1_next

    # Exact Sz dissipation identity: int Om_R*y2 dt = (y3_in - y3_out) + int k1*(1 - y3) dt
    return (y3_in - y3) + y4, y3


@njit(fastmath=True)
def double_crossing_hyp_cn(Om_l, k1_l, v_eff, v_l, E0, Delta_0, NN_val):
    sq_vl = np.sqrt(max(v_l, 1e-30))
    scale = max(Om_l, sq_vl, 0.5 * k1_l)
    W_high = NN_val * scale

    t_res_abs = np.sqrt(max(E0 * E0 - Delta_0 * Delta_0, 1e-24)) / v_eff
    E_high = E0 + W_high
    De_high = np.sqrt(max(E_high * E_high - Delta_0 * Delta_0, 1e-24))

    sqrt_w = np.sqrt(k1_l * k1_l + 2.0 * Om_l * Om_l)
    wing_single = (k1_l * Om_l * Om_l / (v_l * max(sqrt_w, 1e-30))) * (
        np.pi - 2.0 * np.arctan(2.0 * W_high / max(sqrt_w, 1e-30))
    )

    gap_below = E0 - Delta_0
    if gap_below > 6.0 * scale:
        # Separated crossings with exact analytical valley T1 relaxation
        W_low = min(W_high, 0.90 * gap_below)
        E_low = E0 - W_low
        De_low = np.sqrt(max(E_low * E_low - Delta_0 * Delta_0, 1e-24))

        I1, y3_post1 = integrate_hyp_segment_cn(
            -De_high / v_eff, -De_low / v_eff, t_res_abs,
            Om_l, k1_l, v_eff, v_l, E0, Delta_0, 1.0, False,
        )
        F_low = antideriv_E(De_low, Delta_0)
        decay_exp = (2.0 * k1_l / (E0 * v_eff)) * F_low
        y3_pre2 = 1.0 + (y3_post1 - 1.0) * np.exp(-decay_exp)

        I2, _ = integrate_hyp_segment_cn(
            De_low / v_eff, De_high / v_eff, t_res_abs,
            Om_l, k1_l, v_eff, v_l, E0, Delta_0, y3_pre2, False,
        )
        return (0.5 * (I1 + I2) + wing_single) * v_l

    # Grazing-tangent hyperbola (Delta_0 ~ E0): integrate continuously across t = 0
    resolve_v = (k1_l * t_res_abs < 2.0) and (sq_vl > 0.5 * Om_l)
    I_tot, _ = integrate_hyp_segment_cn(
        -De_high / v_eff, De_high / v_eff, t_res_abs,
        Om_l, k1_l, v_eff, v_l, E0, Delta_0, 1.0, resolve_v,
    )
    return (0.5 * I_tot + wing_single) * v_l


# =====================================
# 4. PARALLEL CURVE EVALUATORS (3 MODES)
# =====================================
@njit(fastmath=True, parallel=True)
def eval_unit_loss_curve(
    mode, p_val, k1_ghz, E0_rad_ns, Eb_arr, E_ac,
    u_w, y_w, y_n, sin_u, cos_u, sin2_u,
    nn_val, sqrt_nn, rabi_c, v_c,
    r_ac_nodes, r_dc_nodes, w_r_nodes,
):
    """
    mode = 0 -> Current Hybrid (tau_loss_grid.py)
    mode = 1 -> Single-Pass Pure CN (+ (1 - y3) tail fix, ultra-tight static guard only)
    mode = 2 -> Hyperbolic Double-Crossing CN (Sz identity + analytical valley decay)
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

        for r_idx in range(n_radii):
            Om_local = Om_base * r_ac_nodes[r_idx]
            v_local = v_base * r_dc_nodes[r_idx]
            w_r = w_r_nodes[r_idx]
            if Om_local <= 0.0:
                continue

            local_sum = 0.0
            for ui in range(n_quad_u):
                s_u = sin_u[ui]
                c_u = cos_u[ui]
                s2_u = sin2_u[ui]

                Om_ui = Om_local * s_u
                v_ui = v_local * c_u
                k1_l = k1_ghz * s2_u
                Delta_0 = E0_rad_ns * s_u
                inv_k1_l_sq_2 = 2.0 / (k1_l * k1_l)

                v_ui_cond1 = v_ui < 0.01 * Om_ui * k1_l
                if not v_ui_cond1:
                    adiab_coeff = np.pi * (Om_ui * Om_ui) / (2.0 * v_ui)
                    k1_l_cond3 = k1_l < 0.3 * v_ui / (Om_ui * sqrt_nn)
                else:
                    adiab_coeff = 0.0
                    k1_l_cond3 = False
                cond2_thresh = k1_l / (3.0 * sqrt_nn)

                int_y = 0.0
                for yi in range(n_quad_y):
                    y_val = y_n[yi]
                    Om_l = Om_ui * y_val
                    v_l = v_ui * y_val
                    v_eff = v_local * y_val
                    Om_l_sq = Om_l * Om_l

                    if mode == 0:
                        if v_ui_cond1:
                            val = np.pi * Om_l_sq / np.sqrt(1.0 + Om_l_sq * inv_k1_l_sq_2)
                        elif (Om_l_sq < v_l * inv_nn_val) or (Om_l < cond2_thresh):
                            val = np.pi * Om_l_sq
                        elif k1_l_cond3:
                            val = 2.0 * v_l * (1.0 - np.exp(-adiab_coeff * y_val))
                        else:
                            val = LTI_cn(Om_l, k1_l, v_l, nn_val, False) * v_l
                    elif mode == 1:
                        if v_l < 1e-4 * Om_l * k1_l:
                            val = np.pi * Om_l_sq / np.sqrt(1.0 + Om_l_sq * inv_k1_l_sq_2)
                        else:
                            val = LTI_cn(Om_l, k1_l, v_l, nn_val, True) * v_l
                    else:
                        if v_l < 1e-4 * Om_l * k1_l:
                            val = np.pi * Om_l_sq / np.sqrt(1.0 + Om_l_sq * inv_k1_l_sq_2)
                        else:
                            val = double_crossing_hyp_cn(Om_l, k1_l, v_eff, v_l, E0_rad_ns, Delta_0, nn_val)

                    int_y += val * y_w[yi]

                local_sum += (int_y / s_u) * u_w[ui]

            norm_local_loss = 3.0 * local_sum / max(np.pi * (Om_local * Om_local), 1e-100)
            point_loss += w_r * norm_local_loss
            active_w_sum += w_r

        if active_w_sum > 0.0:
            total_loss[i] = point_loss / active_w_sum

    return total_loss


# =====================================
# 5. MAIN BENCHMARK & PLOTTING
# =====================================
def main():
    args = parse_args()
    cfg = get_paths(volt=args.volt) if args.volt else get_paths()
    if cfg["is_joint"]:
        raise ValueError("Pass a single dataset voltage via --volt 5V (or ACTIVE_VOLTAGE=5V); use --params-from Joint_3V_5V to load joint fit parameters.")

    volt_tag = cfg["volt_tag"]
    param_source = args.params_from or volt_tag
    v_bias = float(cfg["V_bias"])
    f0_ghz = resolve_f0_ghz(cfg, args.f0_ghz)
    E0_rad_ns = 2.0 * np.pi * f0_ghz

    tau_fit = get_fitted_stage_params("tau_results", volt=param_source)
    p_tau_D = float(tau_fit["p_tau_D"])
    g1_ghz = 10.0 ** (float(tau_fit["log10_G1_MHz"]) - 3.0)
    tan0 = 10.0 ** float(tau_fit["log10_tan0"])
    tan_bg = 10.0 ** float(
        tau_fit.get(f"log10_tan_bg_{volt_tag}", tau_fit["log10_tan_bg"])
    )

    spatial_mode = cfg["spatial_mode"]
    nn_val = float(cfg["solver"]["nn_cutoff"])
    sqrt_nn = np.sqrt(nn_val)
    n_quad = int(cfg["solver"]["n_quad"])
    n_spatial = int(cfg["solver"]["n_spatial"])

    x_leg, w_leg = leg.leggauss(n_quad)
    u_n = (np.pi / 4.0) * x_leg + (np.pi / 4.0)
    u_w = (np.pi / 4.0) * w_leg
    y_n = 0.5 * x_leg + 0.5
    y_w = 0.5 * w_leg
    sin_u, cos_u = np.sin(u_n), np.cos(u_n)
    sin2_u = sin_u ** 2

    sp = np.load(cfg["spatial_npz"])
    E_k, W_k = sp["E_k"], sp["W_k"]
    E_mean, E_vac = float(sp["E_mean"]), float(sp["E_vac"])
    r_abs = np.abs(E_k) / E_mean

    if spatial_mode in ("burin_log_pdf", "burin_ac_only"):
        r_max = float(np.max(r_abs))
        r_min = r_max / (2.0 * r_max - 1.0)
        x_u, w_u = leg.leggauss(n_spatial)
        r_ac = np.exp(0.5 * (np.log(r_max) - np.log(r_min)) * x_u + 0.5 * (np.log(r_max) + np.log(r_min)))
        r_dc = r_ac.copy() if spatial_mode == "burin_log_pdf" else np.ones_like(r_ac)
        w_r = 0.5 * w_u
    elif spatial_mode in ("hfss_histogram", "hfss_ac_only"):
        m = r_abs > 1e-6
        r_ac = r_abs[m]
        r_dc = r_ac.copy() if spatial_mode == "hfss_histogram" else np.ones_like(r_ac)
        w_r = W_k[m] / np.sum(W_k[m])
    else:
        r_ac = np.array([1.0], dtype=np.float64)
        r_dc = np.array([1.0], dtype=np.float64)
        w_r = np.array([1.0], dtype=np.float64)

    df = pd.read_csv(cfg["clean_csv"])
    df.columns = df.columns.str.strip()
    valid = (
        np.isfinite(df["photon_number"])
        & np.isfinite(df["loss_tangent"])
        & np.isfinite(df["bias_frequency"])
        & (df["photon_number"] > 0)
        & (df["bias_frequency"] > 0)
    )
    df = df[valid].copy()

    n_ph = df["photon_number"].values.astype(np.float64)
    y_exp = df["loss_tangent"].values.astype(np.float64)
    nu = df["bias_frequency"].values.astype(np.float64)
    power = df["drive_power"].values.astype(np.float64)
    Eb = 2.0 * v_bias * nu * E_mean
    E_ac = E_vac * np.sqrt(n_ph)

    print(f"=== BLOCH SOLVER BENCHMARK: {cfg['material']} / {cfg['resonator']} / {volt_tag} ({spatial_mode}) ===")
    print(f"Params [{param_source}]: p_tau={p_tau_D:.3f} D, G1={g1_ghz*1e3:.4f} MHz, tan0={tan0*1e6:.3f} ppm, tan_bg={tan_bg*1e6:.3f} ppm")
    print(f"Dataset: N={len(n_ph)} pts | f0={f0_ghz:.6f} GHz | Spatial nodes={len(r_ac)} | N_quad={n_quad}")

    # 1-point JIT warm-up for all 3 modes
    for m_id in (0, 1, 2):
        _ = eval_unit_loss_curve(
            m_id, p_tau_D, g1_ghz, E0_rad_ns, Eb[:1], E_ac[:1],
            u_w, y_w, y_n, sin_u, cos_u, sin2_u,
            nn_val, sqrt_nn, RABI_COEFF, V_COEFF, r_ac, r_dc, w_r,
        )

    names = {0: "Hybrid (current)", 1: "Pure-CN (+tail)", 2: "Double-Hyp CN"}
    results, times = {}, {}

    for m_id in (0, 1, 2):
        t0 = time.perf_counter()
        unit_L = eval_unit_loss_curve(
            m_id, p_tau_D, g1_ghz, E0_rad_ns, Eb, E_ac,
            u_w, y_w, y_n, sin_u, cos_u, sin2_u,
            nn_val, sqrt_nn, RABI_COEFF, V_COEFF, r_ac, r_dc, w_r,
        )
        times[m_id] = time.perf_counter() - t0
        results[m_id] = tan0 * unit_L

    y_hyb, y_pure, y_hyp = results[0], results[1], results[2]
    yS_hyb = y_exp - tan_bg - y_hyb
    yS_pure = y_exp - tan_bg - y_pure
    yS_hyp = y_exp - tan_bg - y_hyp

    # Summary statistics split into tau-fit window vs high-nu S-TLS subtraction window
    sweep_cut = float(cfg["tau"].get("sweep_cut_VHz", 1650.0))
    low_mask = (v_bias * nu) <= sweep_cut
    high_mask = (nu >= 1e4) & (power >= -25.0)

    print("\n--- RUNTIME (1 full curve evaluation, post-JIT) ---")
    for m_id in (0, 1, 2):
        ratio = times[m_id] / max(times[0], 1e-9)
        print(f"  {names[m_id]:<18s}: {times[m_id]:7.3f} s  ({ratio:5.2f}x vs Hybrid)")

    def report_region(label, mask):
        if not np.any(mask):
            return
        d_pure = (y_pure[mask] - y_hyb[mask]) * 1e6
        d_hyp = (y_hyp[mask] - y_hyb[mask]) * 1e6
        d_mem = (y_hyp[mask] - y_pure[mask]) * 1e6
        rel_pure = 100.0 * (y_pure[mask] - y_hyb[mask]) / np.maximum(y_hyb[mask], 1e-9)
        rel_hyp = 100.0 * (y_hyp[mask] - y_hyb[mask]) / np.maximum(y_hyb[mask], 1e-9)
        print(f"\n--- {label} (N={np.sum(mask)}) ---")
        print(f"  Pure-CN  - Hybrid : RMS={np.sqrt(np.mean(d_pure**2)):.4f} ppm | Max |d|={np.max(np.abs(d_pure)):.4f} ppm | Max |rel|={np.max(np.abs(rel_pure)):.2f}%")
        print(f"  Dbl-Hyp  - Hybrid : RMS={np.sqrt(np.mean(d_hyp**2)):.4f} ppm | Max |d|={np.max(np.abs(d_hyp)):.4f} ppm | Max |rel|={np.max(np.abs(rel_hyp)):.2f}%")
        print(f"  Dbl-Hyp  - PureCN : Min={np.min(d_mem):+.4f} ppm | Max={np.max(d_mem):+.4f} ppm  (negative = double-crossing memory lowers y_tau -> lifts y_S)")

    report_region(f"TAU-FIT REGIME (V*nu <= {sweep_cut:g} V*Hz)", low_mask)
    report_region("HIGH-NU HIGH-POWER S-SUBTRACTION (nu >= 10 kHz, P >= -25 dBm)", high_mask)

    # Save CSV
    comp_dir = cfg["comp_dir"]
    plots_dir = comp_dir / "Plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    csv_out = comp_dir / f"Solver_Benchmark_{volt_tag}.csv"
    pd.DataFrame({
        "power": power, "bias_frequency": nu, "n_ph": n_ph, "dE_dt": Eb, "y_exp": y_exp,
        "y_tau_hybrid": y_hyb, "y_tau_pure_cn": y_pure, "y_tau_dbl_hyp": y_hyp,
        "y_S_hybrid": yS_hyb, "y_S_pure_cn": yS_pure, "y_S_dbl_hyp": yS_hyp,
    }).to_csv(csv_out, index=False)

    # 3-Panel Diagnostic Plot
    fig, axes = plt.subplots(1, 3, figsize=(19, 5.8))

    # Panel 1: Low-nu residuals vs (V*nu)/n_ph
    ax = axes[0]
    xi_low = (v_bias * nu[low_mask]) / n_ph[low_mask]
    ax.scatter(xi_low, (y_pure[low_mask] - y_hyb[low_mask]) * 1e6, s=16, alpha=0.75, label="Pure-CN − Hybrid")
    ax.scatter(xi_low, (y_hyp[low_mask] - y_hyb[low_mask]) * 1e6, s=16, alpha=0.75, marker="^", label="Dbl-Hyp − Hybrid")
    ax.axhline(0.0, color="k", lw=1.0, ls="--")
    ax.set_xscale("log")
    ax.set_xlabel(r"$(V_{\mathrm{bias}}\cdot\nu)/n_{\mathrm{ph}}$ [V$\cdot$Hz/photon]", fontsize=12)
    ax.set_ylabel(r"$\Delta y_\tau$ ($\times 10^6$)", fontsize=12)
    ax.set_title(rf"$\tau$-Fit Regime ($V\cdot\nu \leq {sweep_cut:g}$ V$\cdot$Hz)", fontsize=13)
    ax.legend(fontsize=10)
    ax.grid(True, which="both", alpha=0.25)

    # Pick 3 representative high drive powers for Panels 2 & 3
    uniq_p = np.sort(np.unique(power))
    target_pwrs = [-25.0, -15.0, float(uniq_p[-1])]
    chosen_pwrs = sorted({float(uniq_p[np.argmin(np.abs(uniq_p - tp))]) for tp in target_pwrs})
    colors = plt.cm.plasma(np.linspace(0.2, 0.88, len(chosen_pwrs)))

    # Panel 2: High-power y_tau comparison vs E_dot
    ax = axes[1]
    for c, p_sel in zip(colors, chosen_pwrs):
        m = np.isclose(power, p_sel)
        ord_i = np.argsort(Eb[m])
        x_edot = Eb[m][ord_i] * 1e-6
        ax.plot(x_edot, y_hyb[m][ord_i] * 1e6, "--", color=c, lw=1.4, label=f"{p_sel:.0f} dBm (Hyb)")
        ax.plot(x_edot, y_pure[m][ord_i] * 1e6, ":", color=c, lw=1.6)
        ax.plot(x_edot, y_hyp[m][ord_i] * 1e6, "-", color=c, lw=2.0, label=f"{p_sel:.0f} dBm (DblHyp)")
    ax.set_xscale("log")
    ax.set_xlabel(r"$\dot{E}_{\mathrm{DC}}$ [V/($\mu$m$\cdot$s)]", fontsize=12)
    ax.set_ylabel(r"$y_\tau$ ($\times 10^6$)", fontsize=12)
    ax.set_title(r"High-Power $y_\tau$: Hybrid (--) vs Pure (:) vs DblHyp (-)", fontsize=12)
    ax.legend(fontsize=8.5, ncol=2, loc="upper left")
    ax.grid(True, which="both", alpha=0.25)

    # Panel 3: Resulting y_S lift at those same high powers
    ax = axes[2]
    for c, p_sel in zip(colors, chosen_pwrs):
        m = np.isclose(power, p_sel)
        ord_i = np.argsort(Eb[m])
        x_edot = Eb[m][ord_i] * 1e-6
        ax.plot(x_edot, yS_hyb[m][ord_i] * 1e6, "--", color=c, lw=1.4, label=f"{p_sel:.0f} dBm (Hyb)")
        ax.plot(x_edot, yS_hyp[m][ord_i] * 1e6, "-", color=c, lw=2.0, label=f"{p_sel:.0f} dBm (DblHyp)")
    ax.axhline(0.0, color="k", lw=0.8, ls=":")
    ax.set_xscale("log")
    ax.set_xlabel(r"$\dot{E}_{\mathrm{DC}}$ [V/($\mu$m$\cdot$s)]", fontsize=12)
    ax.set_ylabel(r"Recovered $y_S$ ($\times 10^6$)", fontsize=12)
    ax.set_title(r"Effect on $S$-TLS Subtraction ($y_S = y_{\mathrm{exp}} - y_{\mathrm{bg}} - y_\tau$)", fontsize=12)
    ax.legend(fontsize=8.5, ncol=2, loc="upper left")
    ax.grid(True, which="both", alpha=0.25)

    fig.suptitle(
        f"Bloch Loss Solver Benchmark — {cfg['resonator']} {volt_tag} "
        f"(p={p_tau_D:.2f} D, log10 G1={np.log10(g1_ghz*1e3):.3f})",
        fontsize=14,
        fontweight="bold",
    )
    plt.tight_layout()
    plot_out = plots_dir / f"Solver_Benchmark_{volt_tag}.png"
    plt.savefig(plot_out, dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(f"\nSaved benchmark CSV : {csv_out}")
    print(f"Saved benchmark plot: {plot_out}")


if __name__ == "__main__":
    main()
