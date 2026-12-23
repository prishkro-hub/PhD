import argparse
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from numba import njit, prange
from scipy.interpolate import RegularGridInterpolator

# =====================================
# 1. PATHS & IMPORTS
# =====================================
SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "Scripts"
if not (SCRIPTS_DIR / "project_config.py").exists():
    SCRIPTS_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPTS_DIR))

from bloch_solver import (
    RABI_COEFF,
    V_COEFF,
    build_quadrature,
    load_spatial_nodes,
    resolve_f0_ghz,
)
from project_config import get_paths


def parse_args():
    p = argparse.ArgumentParser(
        description="Diagnose S-TLS high-nu saturation: uniform E_DC (r_dc=1) vs pure dephasing (Gamma_2 > Gamma_1/2)."
    )
    p.add_argument("--powers", type=float, nargs="+", default=[-25.0, -21.0, -15.0, -11.0],
                   help="Target high drive powers in dBm (snapped to nearest measured powers).")
    p.add_argument("--nu-min", type=float, default=1e3, help="Minimum bias frequency (Hz) to inspect (default: 1000).")
    p.add_argument("--p-phys", type=float, default=150.0, help="Physical Two-TLS dipole p_S [D] for Base & Hyp 1 (default: 150).")
    p.add_argument("--g1-phys", type=float, default=300.0, help="Physical Two-TLS Gamma_1^S [MHz] (default: 300).")
    p.add_argument("--p-deph", type=float, default=250.0, help="Dipole p_S [D] for Hyp 2 pure-dephasing curve (default: 250).")
    p.add_argument("--k-phi", type=float, default=1500.0,
                   help="Longitudinal pure dephasing rate Gamma_phi [MHz] at |Delta/E|=1 (default: 1500).")
    p.add_argument("--k2-ratio", type=float, default=0.5,
                   help="Multiplicative Gamma_2 / Gamma_1 ratio for Hyp 2 (default: 0.5 -> T2=2T1 plus additive k_phi).")
    p.add_argument("--p-combo", type=float, default=150.0, help="Dipole p_S [D] for Combined Hyp 1+2 curve (default: 150).")
    p.add_argument("--n-quad", type=int, default=24, help="Fast diagnostic quadrature order (default: 24).")
    return p.parse_args()


# =====================================
# 2. GENERALIZED-GAMMA2 HYPERBOLIC CN
# =====================================
@njit(fastmath=True, inline="always")
def cn_step_hyp_k2(y1, y2, y3, y4, det_old, Om_old, k1_old, k2_old, det_new, Om_new, k1_new, k2_new, dt):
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
def integrate_seg_k2(
    t_start, t_end, t_res_abs, Om_l, k1_l, k_phi_ghz, k2_ratio, v_eff, v_l, E0, Delta_0, y3_in, resolve_valley
):
    De_cur = v_eff * t_start
    E_cur = np.sqrt(De_cur * De_cur + Delta_0 * Delta_0)
    det_cur = E_cur - E0
    Om_cur = Om_l * (E0 / E_cur)
    k1_cur = k1_l * (E_cur / E0)
    k2_cur = k2_ratio * k1_cur + k_phi_ghz * (abs(De_cur) / E_cur)

    denom_ss = det_cur * det_cur + k2_cur * k2_cur + (k2_cur / max(k1_cur, 1e-30)) * (Om_cur * Om_cur)
    inv_denom = 1.0 / max(denom_ss, 1e-30)
    y1 = (det_cur * Om_cur * y3_in) * inv_denom
    y2 = (k2_cur * Om_cur * y3_in) * inv_denom
    y3 = y3_in
    y4 = 0.0

    k2_res = k2_ratio * k1_l + k_phi_ghz * np.sqrt(max(1.0 - (Delta_0 / E0) ** 2, 0.0))
    W_eff = np.sqrt(k2_res * k2_res + (k2_res / max(k1_l, 1e-30)) * (Om_l * Om_l))
    sq_vl = np.sqrt(max(v_l, 1e-30))
    E_w = max(sq_vl, Om_l, k2_res)
    t_w = min(E_w, W_eff) / max(v_l, 1e-30)
    t_span = t_end - t_start
    dt_core = min(0.025 * t_w, 0.025 * t_span)

    t = t_start
    while t < t_end:
        dist_t = min(abs(t + t_res_abs), abs(t - t_res_abs))
        dt = dt_core + 0.05 * dist_t
        if resolve_valley and abs(t) < t_res_abs:
            dt = min(dt, 0.12 / max(abs(det_cur), E_w))
        if t + dt > t_end:
            dt = t_end - t

        t_next = t + dt
        De_next = v_eff * t_next
        E_next = np.sqrt(De_next * De_next + Delta_0 * Delta_0)
        det_next = E_next - E0
        Om_next = Om_l * (E0 / E_next)
        k1_next = k1_l * (E_next / E0)
        k2_next = k2_ratio * k1_next + k_phi_ghz * (abs(De_next) / E_next)

        y1, y2, y3, y4 = cn_step_hyp_k2(
            y1, y2, y3, y4,
            det_cur, Om_cur, k1_cur, k2_cur,
            det_next, Om_next, k1_next, k2_next,
            dt,
        )
        t = t_next
        det_cur, Om_cur, k1_cur, k2_cur = det_next, Om_next, k1_next, k2_next

    return (y3_in - y3) + y4, y3


@njit(fastmath=True)
def eval_sep_k2(u, Om_y, k1_ghz, k_phi_ghz, k2_ratio, v_eff, E0, nn_val):
    s_u = np.sin(u)
    c_u = np.cos(u)
    Om_l = Om_y * s_u
    v_l = v_eff * c_u
    k1_l = k1_ghz * s_u * s_u
    Delta_0 = E0 * s_u
    k2_l = k2_ratio * k1_l + k_phi_ghz * c_u
    W_eff = np.sqrt(k2_l * k2_l + (k2_l / max(k1_l, 1e-30)) * (Om_l * Om_l))

    # Generalized static limit: exact for arbitrary k2 >= 0.5*k1
    if v_l <= 1e-3 * k1_l * W_eff:
        return np.pi * (Om_l * Om_l) / np.sqrt(1.0 + (Om_l * Om_l) / max(k1_l * k2_l, 1e-30))

    sq_vl = np.sqrt(max(v_l, 1e-30))
    scale = max(Om_l, sq_vl, W_eff)
    W_high = nn_val * scale
    gap_below = E0 - Delta_0

    t_res_abs = np.sqrt(max(E0 * E0 - Delta_0 * Delta_0, 1e-24)) / v_eff
    De_high = np.sqrt(max((E0 + W_high) ** 2 - Delta_0 * Delta_0, 1e-24))

    wing_high = (k2_l * Om_l * Om_l / (v_l * max(W_eff, 1e-30))) * (
        0.5 * np.pi - np.arctan(W_high / max(W_eff, 1e-30))
    )

    if gap_below > 3.0 * scale:
        W_low = min(W_high, 0.90 * gap_below)
        De_low = np.sqrt(max((E0 - W_low) ** 2 - Delta_0 * Delta_0, 1e-24))

        I1, y3_post1 = integrate_seg_k2(
            -De_high / v_eff, -De_low / v_eff, t_res_abs,
            Om_l, k1_l, k_phi_ghz, k2_ratio, v_eff, v_l, E0, Delta_0, 1.0, False,
        )
        F_low = antideriv_E(De_low, Delta_0)
        y3_pre2 = 1.0 + (y3_post1 - 1.0) * np.exp(-(2.0 * k1_l / (E0 * v_eff)) * F_low)

        I2, _ = integrate_seg_k2(
            De_low / v_eff, De_high / v_eff, t_res_abs,
            Om_l, k1_l, k_phi_ghz, k2_ratio, v_eff, v_l, E0, Delta_0, y3_pre2, False,
        )
        wing_low = (k2_l * Om_l * Om_l / (v_l * max(W_eff, 1e-30))) * (
            0.5 * np.pi - np.arctan(W_low / max(W_eff, 1e-30))
        )
        return (0.5 * (I1 + I2) + wing_high + wing_low) * v_l

    resolve_v = (k2_l * t_res_abs < 3.0) and (sq_vl > 0.5 * Om_l)
    I_tot, _ = integrate_seg_k2(
        -De_high / v_eff, De_high / v_eff, t_res_abs,
        Om_l, k1_l, k_phi_ghz, k2_ratio, v_eff, v_l, E0, Delta_0, 1.0, resolve_v,
    )
    return (0.5 * I_tot + wing_high) * v_l


@njit(fastmath=True, parallel=True)
def eval_unit_loss_k2(
    p_val, k1_ghz, k_phi_ghz, k2_ratio, E0_rad_ns, Eb_arr, E_ac,
    x_u_base, w_u_base, y_n, y_w, nn_val, r_ac_nodes, r_dc_nodes, w_r_nodes
):
    n_points = len(Eb_arr)
    out = np.zeros(n_points)
    n_u = len(x_u_base)
    n_y = len(y_n)
    n_r = len(r_ac_nodes)
    half_u = 0.25 * np.pi

    for i in prange(n_points):
        Om_base = RABI_COEFF * p_val * E_ac[i]
        if Om_base <= 0.0:
            continue
        v_base = V_COEFF * p_val * Eb_arr[i]

        pt_loss = 0.0
        w_sum = 0.0
        for r_idx in range(n_r):
            Om_loc = Om_base * r_ac_nodes[r_idx]
            v_loc = v_base * r_dc_nodes[r_idx]
            w_r = w_r_nodes[r_idx]
            if Om_loc <= 0.0:
                continue

            loc_sum = 0.0
            for yi in range(n_y):
                yv = y_n[yi]
                Om_y = Om_loc * yv
                v_eff = v_loc * yv

                int_u = 0.0
                for ui in range(n_u):
                    u = half_u * (x_u_base[ui] + 1.0)
                    val = eval_sep_k2(u, Om_y, k1_ghz, k_phi_ghz, k2_ratio, v_eff, E0_rad_ns, nn_val)
                    int_u += (val / np.sin(u)) * (half_u * w_u_base[ui])
                loc_sum += int_u * y_w[yi]

            pt_loss += w_r * (3.0 * loc_sum / max(np.pi * Om_loc * Om_loc, 1e-100))
            w_sum += w_r

        if w_sum > 0.0:
            out[i] = pt_loss / w_sum

    return out


# =====================================
# 3. MAIN DIAGNOSTIC EXECUTION
# =====================================
def main():
    args = parse_args()
    cfg = get_paths()
    volt_tag = cfg["volt_tag"]
    f0_ghz = resolve_f0_ghz(cfg)
    E0_rad_ns = 2.0 * np.pi * f0_ghz
    nn_val = float(cfg["solver"]["nn_cutoff"])

    s_grid_path = Path(cfg["s_grid"])
    if not s_grid_path.exists():
        raise FileNotFoundError(f"S grid not found: {s_grid_path}")

    with np.load(s_grid_path, allow_pickle=True) as z:
        p_grid = z["p_grid"].astype(np.float64)
        g_grid = z["g_grid"].astype(np.float64)
        loss_grid = z["loss_grid"].astype(np.float64)
        power = z["power"].astype(np.float64)
        nu = z["nu"].astype(np.float64)
        eb = z["dE_dt"].astype(np.float64)
        e_ac = z["E_ac"].astype(np.float64)
        y_S = z["loss_data"].astype(np.float64)
        tan_s0 = z["tan0_data"].astype(np.float64)
        volt = (
            np.asarray(z["voltage"], dtype=str)
            if "voltage" in z.files
            else np.full(len(y_S), cfg["voltages"][0], dtype=str)
        )
        v_bias = (
            z["V_bias"].astype(np.float64)
            if "V_bias" in z.files
            else np.full(len(y_S), float(cfg["V_bias"]), dtype=np.float64)
        )

    # Sync active-pass y_S from processed_compute.csv so Pass 2 & Hybrid reflect latest subtraction
    proc_csv = Path(cfg["processed_csv"])
    if proc_csv.exists():
        df_p = pd.read_csv(proc_csv)
        df_p.columns = df_p.columns.str.strip()
        df_v = df_p["voltage"].astype(str).to_numpy() if "voltage" in df_p.columns else np.full(len(df_p), cfg["voltages"][0], dtype=str)
        df_pwr = df_p["power"].to_numpy(dtype=np.float64)
        df_nu = df_p["bias_frequency"].to_numpy(dtype=np.float64)
        df_yS = df_p["y_S"].to_numpy(dtype=np.float64)
        for k in range(len(power)):
            hits = np.where(
                (df_v == volt[k])
                & (np.abs(df_pwr - power[k]) <= 0.25)
                & (np.abs(df_nu - nu[k]) <= max(0.05 * nu[k], 1e-6))
            )[0]
            if len(hits) > 0:
                y_S[k] = float(np.median(df_yS[hits]))

    norm_yS = y_S / np.maximum(tan_s0, 1e-12)
    s_cfg = cfg["s_tls"]

    # 1. Inspect current S-grid chi2 landscape inside S_fit's mask
    fit_mask = (
        (power >= s_cfg["pwr_min"])
        & (power <= s_cfg["pwr_max"])
        & ((v_bias * nu) >= s_cfg.get("sweep_min_VHz", 0.0))
    )
    resid_grid = loss_grid[:, :, fit_mask] - norm_yS[None, None, fit_mask]
    rmse_grid = np.sqrt(np.mean(resid_grid ** 2, axis=2))
    bi, bj = np.unravel_index(np.argmin(rmse_grid), rmse_grid.shape)

    print(f"=== S-TLS REGIME DIAGNOSTIC: {cfg['material']} / {cfg['resonator']} / {volt_tag} ({cfg['pass_tag']}) ===", flush=True)
    print(f"Loaded S-grid: p in [{p_grid[0]:.1f}, {p_grid[-1]:.1f}] D, log10(G1/MHz) in [{g_grid[0]:.2f}, {g_grid[-1]:.2f}]", flush=True)
    print(f"Grid unweighted RMSE minimum on S_fit mask (N={np.sum(fit_mask)}): "
          f"p_S={p_grid[bi]:.1f} D, G_S={10**g_grid[bj]:.1f} MHz (log10={g_grid[bj]:.2f}), RMSE={rmse_grid[bi, bj]:.4f}",
          flush=True)

    # 2. Snap requested high drive powers and select subset (nu >= nu_min)
    uniq_pwrs = np.sort(np.unique(power))
    sel_pwrs = sorted({float(uniq_pwrs[np.argmin(np.abs(uniq_pwrs - p))]) for p in args.powers})
    sel_mask = np.isin(power, sel_pwrs) & (nu >= args.nu_min)
    sel_idx = np.where(sel_mask)[0]
    active_volts = sorted(np.unique(volt[sel_idx]), key=lambda v: float(v.upper().replace("V", "")))

    print(f"Selected {len(sel_idx)} pts across voltages {active_volts}, powers {sel_pwrs} dBm, nu >= {args.nu_min:g} Hz", flush=True)

    # 3. Evaluate slices on the existing grid via spline
    spline = RegularGridInterpolator(
        (np.log10(p_grid), g_grid), loss_grid[:, :, sel_idx], method="linear", bounds_error=False, fill_value=None # type: ignore
    )
    p_phys_clip = float(np.clip(args.p_phys, p_grid[0], p_grid[-1]))
    g_phys_clip = float(np.clip(np.log10(args.g1_phys), g_grid[0], g_grid[-1]))
    pred_base = spline(np.array([[np.log10(p_phys_clip), g_phys_clip]]))[0]
    pred_wall = loss_grid[-1, -1, sel_idx]

    # 4. Evaluate Hypothesis 1 (r_dc = 1), Hypothesis 2 (pure dephasing), and Combined on the selected subset
    quad = build_quadrature(args.n_quad, n_graz=8)
    spatial = load_spatial_nodes(cfg)
    r_ac = spatial["r_ac"]
    r_dc_hist = spatial["r_dc"]
    r_dc_unif = np.ones_like(r_ac)
    w_r = spatial["w_r"]

    eb_s = eb[sel_idx]
    eac_s = e_ac[sel_idx]
    g1_ghz = args.g1_phys * 1e-3
    kphi_ghz = args.k_phi * 1e-3

    # Warm-up JIT on 1 point
    _ = eval_unit_loss_k2(
        args.p_phys, g1_ghz, 0.0, 0.5, E0_rad_ns, eb_s[:1], eac_s[:1],
        quad["x_u_base"], quad["w_u_base"], quad["y_n"], quad["y_w"], nn_val, r_ac, r_dc_unif, w_r
    )

    t0 = time.perf_counter()
    pred_h1 = eval_unit_loss_k2(
        args.p_phys, g1_ghz, 0.0, 0.5, E0_rad_ns, eb_s, eac_s,
        quad["x_u_base"], quad["w_u_base"], quad["y_n"], quad["y_w"], nn_val, r_ac, r_dc_unif, w_r
    )
    t1 = time.perf_counter()
    pred_h2 = eval_unit_loss_k2(
        args.p_deph, g1_ghz, kphi_ghz, args.k2_ratio, E0_rad_ns, eb_s, eac_s,
        quad["x_u_base"], quad["w_u_base"], quad["y_n"], quad["y_w"], nn_val, r_ac, r_dc_hist, w_r
    )
    t2 = time.perf_counter()
    pred_combo = eval_unit_loss_k2(
        args.p_combo, g1_ghz, kphi_ghz, args.k2_ratio, E0_rad_ns, eb_s, eac_s,
        quad["x_u_base"], quad["w_u_base"], quad["y_n"], quad["y_w"], nn_val, r_ac, r_dc_unif, w_r
    )
    t3 = time.perf_counter()
    print(f"Evaluated H1 ({t1-t0:.1f}s), H2 ({t2-t1:.1f}s), Combo ({t3-t2:.1f}s) | Total: {t3-t0:.1f}s", flush=True)

    # 5a. Quantitative summary table (measured vs all models at nu >= 10 kHz)
    data_s = norm_yS[sel_idx]
    nu_s = nu[sel_idx]
    pwr_s = power[sel_idx]
    volt_s = volt[sel_idx]
    hi_nu = nu_s >= 1e4

    models = [
        (f"Grid Phys ({p_phys_clip:.0f}D, {10**g_phys_clip:.0f}M)", pred_base),
        (f"Grid Wall ({p_grid[-1]:.0f}D, {10**g_grid[-1]:.0f}M)", pred_wall),
        (f"H1 r_dc=1 ({args.p_phys:.0f}D, {args.g1_phys:.0f}M)", pred_h1),
        (f"H2 Deph ({args.p_deph:.0f}D, kphi={args.k_phi:.0f}M)", pred_h2),
        (f"Combo H1+H2 ({args.p_combo:.0f}D)", pred_combo),
    ]

    print("\n=== NORMALIZED y_S / tan_S0 RMSE (nu >= 10 kHz, selected high powers) ===", flush=True)
    for name, pred in models:
        rmse_all = float(np.sqrt(np.mean((pred[hi_nu] - data_s[hi_nu]) ** 2)))
        per_v = " | ".join(
            f"{v}: {np.sqrt(np.mean((pred[hi_nu & (volt_s == v)] - data_s[hi_nu & (volt_s == v)]) ** 2)):.4f}"
            for v in active_volts
        )
        print(f"  {name:<34s} -> Overall RMSE={rmse_all:.4f}  ({per_v})", flush=True)

    print("\n=== MEASURED y_S / tan_S0 SLOPE CHECK (10 kHz -> 100 kHz -> 1 MHz) ===", flush=True)
    for v in active_volts:
        print(f"  [{v}]", flush=True)
        for p_sel in sel_pwrs:
            m = (volt_s == v) & np.isclose(pwr_s, p_sel)
            if not np.any(m):
                continue
            vals = []
            for target_nu in (1e4, 1e5, 1e6):
                j = np.argmin(np.abs(nu_s[m] - target_nu))
                vals.append(f"{nu_s[m][j]*1e-3:5.0f}k: {data_s[m][j]:.3f}")
            print(f"    {p_sel:5.0f} dBm | " + " | ".join(vals), flush=True)

    # 5b. Compare Pure-CN vs Clamped DblHyp vs Full DblHyp from Solver_Benchmark_<volt>.csv
    print("\n=== BENCHMARK y_S / tan_S0 COMPARISON (PureCN vs Clamp vs DblHyp) ===", flush=True)
    target_nus = (6579.0, 15199.0, 81113.0, 432876.0, 1000000.0)
    for v_raw in active_volts:
        v_str = str(v_raw)
        bench_csv = Path(get_paths(volt=v_str)["comp_dir"]) / f"Solver_Benchmark_{v_str}.csv"
        if not bench_csv.exists():
            print(f"  [{v_str}] Skipped (benchmark CSV not found: {bench_csv})", flush=True)
            continue

        df_b = pd.read_csv(bench_csv)
        df_b.columns = df_b.columns.str.strip()
        mode_cols = [
            (col, tag)
            for col, tag in (
                ("y_S_pure_cn", "PureCN"),
                ("y_S_dbl_hyp_clamp", "Clamp "),
                ("y_S_dbl_hyp_1x", "DblHyp"),
            )
            if col in df_b.columns
        ]

        mg = volt == v_str
        uniq_nu_g = np.unique(nu[mg])
        tan0_by_nu = np.array(
            [float(np.median(tan_s0[mg & np.isclose(nu, n)])) for n in uniq_nu_g],
            dtype=np.float64,
        )

        print(f"  [{v_str}] ({bench_csv.name})", flush=True)
        for p_sel in sel_pwrs:
            sub = df_b[np.isclose(df_b["power"], p_sel)]
            if sub.empty:
                continue
            for col, tag in mode_cols:
                vals = []
                for tnu in target_nus:
                    j = (sub["bias_frequency"] - tnu).abs().idxmin()
                    nu_v = float(sub.loc[j, "bias_frequency"]) # type: ignore
                    if abs(nu_v - tnu) / tnu > 0.25:
                        vals.append(f"{tnu*1e-3:4.0f}k:  n/a")
                        continue
                    k_g = int(np.argmin(np.abs(uniq_nu_g - nu_v)))
                    t0 = tan0_by_nu[k_g] if abs(uniq_nu_g[k_g] - nu_v) / max(nu_v, 1.0) < 0.05 else np.nan
                    vals.append(f"{nu_v*1e-3:4.0f}k:{float(sub.loc[j, col]) / t0:+.2f}") # type: ignore
                print(f"    {p_sel:5.0f} dBm [{tag}] | " + " | ".join(vals), flush=True)

    # 6. 2-row (per voltage) x 4-column diagnostic plot
    n_rows = len(active_volts)
    fig, axes = plt.subplots(n_rows, 4, figsize=(22, 4.8 * n_rows), sharex=True, sharey=True)
    if n_rows == 1:
        axes = axes[None, :]

    col_specs = [
        (f"Current Grid (r_dc=r_ac, T2=2T1)\nsolid: {p_phys_clip:.0f}D/{10**g_phys_clip:.0f}M | dash: Wall", pred_base, pred_wall),
        (f"Hyp 1: Uniform E_DC (r_dc=1, T2=2T1)\nsolid: {args.p_phys:.0f}D/{args.g1_phys:.0f}M | dash: r_dc=r_ac", pred_h1, pred_base),
        (f"Hyp 2: Pure Dephasing (k_phi={args.k_phi:.0f}M)\nsolid: {args.p_deph:.0f}D/{args.g1_phys:.0f}M | dash: T2=2T1", pred_h2, pred_base),
        (f"Combined: r_dc=1 + k_phi={args.k_phi:.0f}M\nsolid: {args.p_combo:.0f}D/{args.g1_phys:.0f}M | dash: Wall", pred_combo, pred_wall),
    ]
    colors = plt.cm.plasma(np.linspace(0.15, 0.85, len(sel_pwrs)))

    for r_i, v in enumerate(active_volts):
        for c_i, (title, pred_main, pred_ref) in enumerate(col_specs):
            ax = axes[r_i, c_i]
            for col, p_sel in zip(colors, sel_pwrs):
                m = (volt_s == v) & np.isclose(pwr_s, p_sel)
                if not np.any(m):
                    continue
                ord_i = np.argsort(nu_s[m])
                x_nu = nu_s[m][ord_i]
                ax.plot(x_nu, data_s[m][ord_i], "o", color=col, ms=5, alpha=0.85)
                ax.plot(x_nu, pred_main[m][ord_i], "-", color=col, lw=2.0, label=f"{p_sel:.0f} dBm")
                ax.plot(x_nu, pred_ref[m][ord_i], "--", color=col, lw=1.1, alpha=0.65)

            ax.set_xscale("log")
            ax.set_ylim(-0.05, 1.15)
            ax.axhline(1.0, color="k", lw=0.8, ls=":")
            ax.grid(True, which="both", alpha=0.25)
            if r_i == 0:
                ax.set_title(title, fontsize=11, fontweight="bold")
            if c_i == 0:
                ax.set_ylabel(f"{v}\n" + r"$y_S / \tan_{S0}$", fontsize=12, fontweight="bold")
                ax.legend(fontsize=8.5, loc="lower right", title="Dots=Data", title_fontsize=8)
            if r_i == n_rows - 1:
                ax.set_xlabel(r"Bias Frequency $\nu$ [Hz]", fontsize=11)

    fig.suptitle(
        f"S-TLS High-Frequency Saturation Diagnostic — {cfg['resonator']} {volt_tag} (G1_S = {args.g1_phys:.0f} MHz)",
        fontsize=14,
        fontweight="bold",
        y=0.995,
    )
    plt.tight_layout()
    plots_dir = Path(cfg["comp_dir"]) / "Plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    out_png = plots_dir / f"S_Regime_Diagnostic_{volt_tag}.png"
    plt.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved diagnostic plot: {out_png}", flush=True)


if __name__ == "__main__":
    main()
