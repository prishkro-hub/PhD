import re

import numpy as np
import numpy.polynomial.legendre as leg
from numba import njit, prange

# =====================================
# 1. PHYSICAL CONSTANTS
# =====================================
DEBYE = 3.33564e-30
HBAR = 1.054571817e-34

RABI_COEFF = (DEBYE / HBAR) * 1e-9          # (p [D] * E_ac [V/m]) -> rad/ns
V_COEFF = (2.0 * DEBYE / HBAR) * 1e-18      # (2 * p [D] * dE_dt [V/(m*s)]) -> (rad/ns)^2


# =====================================
# 2. CONFIG, QUADRATURE & SPATIAL HELPERS
# =====================================
def resolve_f0_ghz(cfg, override_ghz=None):
    """Resolves resonator center frequency f0 in GHz from override, config spec, or resonator name."""
    if override_ghz is not None:
        return float(override_ghz)
    spec = cfg.get("spec", {})
    for key, scale in [
        ("f0_GHz", 1.0),
        ("f_res_GHz", 1.0),
        ("f0_Hz", 1e-9),
        ("f_res_Hz", 1e-9),
        ("f0_MHz", 1e-3),
    ]:
        if key in spec:
            return float(spec[key]) * scale
    m = re.search(r"([0-9]+(?:\.[0-9]+)?)\s*_?MHz", str(cfg["resonator"]), re.IGNORECASE)
    if m:
        return float(m.group(1)) * 1e-3
    raise ValueError("Could not infer f0 in GHz from config/resonator name; pass override_ghz explicitly.")


def build_quadrature(n_quad, n_graz=16):
    """
    Precomputes Gauss-Legendre nodes/weights on [-1, 1] and mapped [0, pi/2] / [0, 1] arrays.
    Returns a dict ready to pass into compute_unit_loss_curve / eval_unit_loss_curve_mode.
    """
    x_leg, w_leg = leg.leggauss(int(n_quad))
    x_graz, w_graz = leg.leggauss(int(n_graz))

    u_n = (np.pi / 4.0) * x_leg + (np.pi / 4.0)
    u_w = (np.pi / 4.0) * w_leg
    y_n = 0.5 * x_leg + 0.5
    y_w = 0.5 * w_leg

    sin_u = np.sin(u_n)
    cos_u = np.cos(u_n)
    sin2_u = sin_u * sin_u

    return {
        "x_u_base": np.ascontiguousarray(x_leg, dtype=np.float64),
        "w_u_base": np.ascontiguousarray(w_leg, dtype=np.float64),
        "x_g_base": np.ascontiguousarray(x_graz, dtype=np.float64),
        "w_g_base": np.ascontiguousarray(w_graz, dtype=np.float64),
        "u_n": np.ascontiguousarray(u_n, dtype=np.float64),
        "u_w": np.ascontiguousarray(u_w, dtype=np.float64),
        "y_n": np.ascontiguousarray(y_n, dtype=np.float64),
        "y_w": np.ascontiguousarray(y_w, dtype=np.float64),
        "sin_u": np.ascontiguousarray(sin_u, dtype=np.float64),
        "cos_u": np.ascontiguousarray(cos_u, dtype=np.float64),
        "sin2_u": np.ascontiguousarray(sin2_u, dtype=np.float64),
    }


def load_spatial_nodes(cfg):
    """Loads HFSS field histogram and builds (r_ac, r_dc, w_r, E_mean, E_vac, r_min, r_max)."""
    spatial_mode = cfg["spatial_mode"]
    n_spatial = int(cfg["solver"]["n_spatial"])

    sp = np.load(cfg["spatial_npz"])
    E_k = sp["E_k"]
    W_k = sp["W_k"]
    E_mean = float(sp["E_mean"])
    E_vac = float(sp["E_vac"])

    r_abs = np.abs(E_k) / E_mean
    r_max = float(np.max(r_abs))

    if spatial_mode in ("burin_log_pdf", "burin_ac_only"):
        r_min = r_max / (2.0 * r_max - 1.0)
        x_u, w_u = leg.leggauss(n_spatial)
        u_min, u_max = np.log(r_min), np.log(r_max)
        r_ac = np.exp(0.5 * (u_max - u_min) * x_u + 0.5 * (u_max + u_min))
        r_dc = r_ac.copy() if spatial_mode == "burin_log_pdf" else np.ones_like(r_ac)
        w_r = 0.5 * w_u
    elif spatial_mode in ("hfss_histogram", "hfss_ac_only"):
        mask = r_abs > 1e-6
        r_ac = r_abs[mask]
        r_dc = r_ac.copy() if spatial_mode == "hfss_histogram" else np.ones_like(r_ac)
        w_r = W_k[mask] / np.sum(W_k[mask])
        r_min = float(np.min(r_ac))
    elif spatial_mode == "uniform":
        r_ac = np.array([1.0], dtype=np.float64)
        r_dc = np.array([1.0], dtype=np.float64)
        w_r = np.array([1.0], dtype=np.float64)
        r_min = 1.0
    else:
        raise ValueError(f"Unknown SPATIAL_MODE: {spatial_mode}")

    return {
        "r_ac": np.ascontiguousarray(r_ac, dtype=np.float64),
        "r_dc": np.ascontiguousarray(r_dc, dtype=np.float64),
        "w_r": np.ascontiguousarray(w_r, dtype=np.float64),
        "E_mean": E_mean,
        "E_vac": E_vac,
        "r_min": r_min,
        "r_max": r_max,
    }


# =====================================
# 3. LINEAR CRANK-NICOLSON (MODES 0 & 1)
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
def LTI_cn_hybrid_legacy(Om, k1, v, NN_val):
    """Legacy tau_loss_grid.py LTI_cn (benchmark Mode 0 reference only)."""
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
    return y4 + missing_tails


@njit(fastmath=True)
def LTI_cn_geom(Om, k1, v, NN_val, step_scale):
    """Single-pass linear CN using geometric stepping and the exact Sz dissipation identity."""
    k2 = 0.5 * k1
    sq_v = np.sqrt(v)
    scale = max(sq_v, Om, k2)
    W = NN_val * scale
    t_win = W / v

    D = k1 * k1 + 2.0 * Om * Om + 4.0 * W * W
    inv_D = 1.0 / max(D, 1e-30)
    y1 = (-4.0 * Om * W) * inv_D
    y2 = (2.0 * k1 * Om) * inv_D
    y3 = (k1 * k1 + 4.0 * W * W) * inv_D
    y4 = 0.0

    sqrt_val = np.sqrt(k1 * k1 + 2.0 * Om * Om)
    wings = (k1 * Om * Om / (v * max(sqrt_val, 1e-30))) * (
        np.pi - 2.0 * np.arctan(2.0 * W / max(sqrt_val, 1e-30))
    )

    t_w = scale / v
    dt_core = 0.02 * t_w * step_scale
    growth = 0.04 * step_scale

    t = -t_win
    while t < t_win:
        dt = dt_core + growth * abs(t)
        if t + dt > t_win:
            dt = t_win - t
        y1, y2, y3, y4, t = cn_step_lin(y1, y2, y3, y4, t, dt, Om, k1, k2, v)

    return ((1.0 - y3) + y4 + wings) * v


# =====================================
# 4. DOMAIN-SPLIT DOUBLE-HYP CN (MODES 2 & 3)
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
    t_start, t_end, t_res_abs, Om_l, k1_l, v_eff, v_l, E0, Delta_0, y3_in, resolve_valley, step_scale
):
    E_cur = np.sqrt((v_eff * t_start) ** 2 + Delta_0 * Delta_0)
    det_cur = E_cur - E0
    Om_cur = Om_l * (E0 / E_cur)
    k1_cur = k1_l * (E_cur / E0)
    k2_cur = 0.5 * k1_cur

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
    dt_core = min(0.02 * t_w, 0.02 * t_span) * step_scale
    growth = 0.04 * step_scale

    t = t_start
    while t < t_end:
        dist_t = min(abs(t + t_res_abs), abs(t - t_res_abs))
        dt = dt_core + growth * dist_t
        if resolve_valley and abs(t) < t_res_abs:
            dt = min(dt, (0.10 / max(abs(det_cur), E_w)) * step_scale)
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

    return (y3_in - y3) + y4, y3


@njit(fastmath=True)
def eval_sep_pair_cn(u, Om_y, k1_ghz, v_eff, E0, NN_val, step_scale, clamp_valley=False):
    """
    Evaluates a separated hyperbolic double crossing for u in [0, u_split].
    Returns (0.5 * I_pair + wings) * v_l (same units as linear pi * Om_l^2).
    """
    s_u = np.sin(u)
    c_u = np.cos(u)
    Om_l = Om_y * s_u
    v_l = v_eff * c_u
    k1_l = k1_ghz * s_u * s_u
    Delta_0 = E0 * s_u

    # Exact static guard (<0.002% error): covers both strong-drive (v << Om*k1) and linear (v << k1^2) static limits
    if v_l <= 1e-3 * max(Om_l, k1_l) * k1_l:
        return np.pi * (Om_l * Om_l) / np.sqrt(1.0 + 2.0 * (Om_l / max(k1_l, 1e-30)) ** 2)

    sq_vl = np.sqrt(max(v_l, 1e-30))
    scale = max(Om_l, sq_vl, 0.5 * k1_l)
    W_high = NN_val * scale
    gap_below = E0 - Delta_0

    t_res_abs = np.sqrt(max(E0 * E0 - Delta_0 * Delta_0, 1e-24)) / v_eff
    De_high = np.sqrt(max((E0 + W_high) ** 2 - Delta_0 * Delta_0, 1e-24))

    sqrt_w = np.sqrt(k1_l * k1_l + 2.0 * Om_l * Om_l)
    wing_high = (k1_l * Om_l * Om_l / (v_l * max(sqrt_w, 1e-30))) * (
        0.5 * np.pi - np.arctan(2.0 * W_high / max(sqrt_w, 1e-30))
    )

    if gap_below > 3.0 * scale:
        W_low = min(W_high, 0.90 * gap_below)
        De_low = np.sqrt(max((E0 - W_low) ** 2 - Delta_0 * Delta_0, 1e-24))

        I1, y3_post1 = integrate_hyp_segment_cn(
            -De_high / v_eff, -De_low / v_eff, t_res_abs,
            Om_l, k1_l, v_eff, v_l, E0, Delta_0, 1.0, False, step_scale,
        )
        if clamp_valley and y3_post1 < 0.0:
            y3_post1 = 0.0

        F_low = antideriv_E(De_low, Delta_0)
        y3_pre2 = 1.0 + (y3_post1 - 1.0) * np.exp(-(2.0 * k1_l / (E0 * v_eff)) * F_low)

        I2, _ = integrate_hyp_segment_cn(
            De_low / v_eff, De_high / v_eff, t_res_abs,
            Om_l, k1_l, v_eff, v_l, E0, Delta_0, y3_pre2, False, step_scale,
        )

        wing_low = (k1_l * Om_l * Om_l / (v_l * max(sqrt_w, 1e-30))) * (
            0.5 * np.pi - np.arctan(2.0 * W_low / max(sqrt_w, 1e-30))
        )
        return (0.5 * (I1 + I2) + wing_high + wing_low) * v_l

    # Broad-drive or near-grazing overlap inside Region 1: single continuous pass across t = 0
    resolve_v = (k1_l * t_res_abs) < 3.0 and (sq_vl > 0.5 * Om_l)
    I_tot, _ = integrate_hyp_segment_cn(
        -De_high / v_eff, De_high / v_eff, t_res_abs,
        Om_l, k1_l, v_eff, v_l, E0, Delta_0, 1.0, resolve_v, step_scale,
    )
    return (0.5 * I_tot + wing_high) * v_l


@njit(fastmath=True)
def eval_grazing_static(Delta_0, Om_y, k1_ghz, E0, x_st, w_st):
    """Exact static (v -> 0) hyperbolic absorption integral over Delta in [0, +inf)."""
    Om_0 = Om_y * (Delta_0 / E0)
    k1_0 = k1_ghz * ((Delta_0 / E0) ** 2)
    W_line = np.sqrt(0.25 * k1_0 * k1_0 + 0.5 * Om_0 * Om_0)
    De_res = np.sqrt(max(E0 * E0 - Delta_0 * Delta_0, 0.0))
    w_de = max(np.sqrt(2.0 * E0 * W_line), W_line, 1e-6)

    th_min = np.arctan(-De_res / w_de)
    th_max = 0.5 * np.pi - 1e-4
    half_th = 0.5 * (th_max - th_min)
    mid_th = 0.5 * (th_max + th_min)

    acc = 0.0
    for i in range(len(x_st)):
        th = mid_th + half_th * x_st[i]
        c_th = np.cos(th)
        De = De_res + w_de * np.tan(th)
        E = np.sqrt(De * De + Delta_0 * Delta_0)
        det = E - E0
        Om_e = Om_y * (Delta_0 / E)
        k1_e = k1_0 * (E / E0)
        val = (0.5 * k1_e * Om_e * Om_e) / (det * det + 0.25 * k1_e * k1_e + 0.5 * Om_e * Om_e)
        acc += val * (w_de / (c_th * c_th)) * (half_th * w_st[i])
    return acc


@njit(fastmath=True)
def eval_grazing_cn(Delta_0, Om_y, k1_ghz, v_eff, E0, NN_val, step_scale, x_st, w_st):
    """
    Continuous hyperbolic CN pass for Delta_0 in the grazing/broad-line Region 2
    [E0 - 4*w_graz, E0 + min(8*w_graz, 0.8*E0)] (including Delta_0 > E0 off-resonant TLSs).
    Returns 0.5 * I_tot * v_eff + 0.5 * wing_pair so integration weight is (val / Delta_0) dDelta_0.
    """
    Om_0 = Om_y * (Delta_0 / E0)
    k1_0 = k1_ghz * ((Delta_0 / E0) ** 2)
    W_line = np.sqrt(0.25 * k1_0 * k1_0 + 0.5 * Om_0 * Om_0)
    w_de = max(np.sqrt(2.0 * E0 * W_line), W_line)

    # Exact static guard for broad-line / low-sweep nodes inside Region 2
    if v_eff <= 1e-3 * k1_0 * w_de:
        return eval_grazing_static(Delta_0, Om_y, k1_ghz, E0, x_st, w_st)

    dE_airy = (v_eff * v_eff / (2.0 * E0)) ** (1.0 / 3.0)
    scale = max(dE_airy, Om_0, 0.5 * k1_0)
    gap = abs(E0 - Delta_0)

    E_high = max(E0, Delta_0) + NN_val * max(scale, 0.25 * gap)
    De_high = np.sqrt(max(E_high * E_high - Delta_0 * Delta_0, 1e-24))
    t_end = De_high / v_eff
    t_start = -t_end
    t_res_abs = np.sqrt(max(E0 * E0 - Delta_0 * Delta_0, 0.0)) / v_eff

    t_w_graz = np.sqrt(2.0 * E0 * scale) / v_eff
    if Delta_0 < E0:
        v_loc = v_eff * np.sqrt(max(1.0 - (Delta_0 / E0) ** 2, 1e-24))
        t_w_cross = max(np.sqrt(v_loc), Om_0, 0.5 * k1_0) / v_loc
        t_w = min(t_w_graz, t_w_cross)
    else:
        t_w = t_w_graz

    dt_core = min(0.02 * t_w, 0.02 * (2.0 * t_end)) * step_scale
    growth = 0.04 * step_scale

    E_cur = E_high
    det_cur = E_cur - E0
    Om_cur = Om_y * (Delta_0 / E_cur)
    k1_cur = k1_0 * (E_cur / E0)
    k2_cur = 0.5 * k1_cur

    denom_ss = det_cur * det_cur + k2_cur * k2_cur + 0.5 * (Om_cur * Om_cur)
    inv_denom = 1.0 / max(denom_ss, 1e-30)
    y1 = (det_cur * Om_cur) * inv_denom
    y2 = (k2_cur * Om_cur) * inv_denom
    y3 = 1.0
    y4 = 0.0

    resolve_v = (k1_0 * t_res_abs) < 3.0 and (dE_airy > 0.5 * Om_0)

    t = t_start
    while t < t_end:
        dist_t = min(abs(t + t_res_abs), abs(t - t_res_abs))
        dt = dt_core + growth * dist_t
        if resolve_v and abs(t) < t_res_abs:
            dt = min(dt, (0.10 / max(abs(det_cur), scale)) * step_scale)
        if t + dt > t_end:
            dt = t_end - t

        t_next = t + dt
        E_next = np.sqrt((v_eff * t_next) ** 2 + Delta_0 * Delta_0)
        det_next = E_next - E0
        Om_next = Om_y * (Delta_0 / E_next)
        k1_next = k1_0 * (E_next / E0)

        y1, y2, y3, y4 = cn_step_hyp(
            y1, y2, y3, y4,
            det_cur, Om_cur, k1_cur,
            det_next, Om_next, k1_next,
            dt,
        )
        t = t_next
        det_cur, Om_cur, k1_cur = det_next, Om_next, k1_next

    sqrt_w = np.sqrt(k1_0 * k1_0 + 2.0 * Om_0 * Om_0)
    wing_pair = (k1_0 * Om_0 * Om_0 / max(sqrt_w, 1e-30)) * (
        np.pi - 2.0 * np.arctan(2.0 * (E_high - E0) / max(sqrt_w, 1e-30))
    )
    return 0.5 * ((1.0 - y3) + y4) * v_eff + 0.5 * wing_pair


# =====================================
# 5. PARALLEL CURVE EVALUATORS
# =====================================
@njit(fastmath=True, parallel=True)
def eval_unit_loss_curve_mode(
    mode, p_val, k1_ghz, E0_rad_ns, Eb_arr, E_ac,
    x_u_base, w_u_base, x_g_base, w_g_base,
    u_w, y_w, y_n, sin_u, cos_u, sin2_u,
    nn_val, sqrt_nn, rabi_c, v_c,
    r_ac_nodes, r_dc_nodes, w_r_nodes,
    step_scale=1.0,
):
    """
    Computes normalized spatial AC/DC unit loss curve L_i(p, k1) in [0, 1].
      mode = 0 -> Legacy Hybrid (tau_loss_grid.py)
      mode = 1 -> Single-Pass Pure CN (geometric stepping + Sz identity)
      mode = 2 -> Domain-Split Double-Hyp CN (production default; includes Delta_0 > E0 grazing tail)
      mode = 3 -> Domain-Split Double-Hyp CN with non-inverting valley clamp (y3_post1 >= 0)
    """
    n_points = len(Eb_arr)
    total_loss = np.zeros(n_points)
    n_quad_u = len(x_u_base)
    n_graz = len(x_g_base)
    n_quad_y = len(y_w)
    n_radii = len(r_ac_nodes)
    inv_nn_val = 1.0 / nn_val
    clamp_valley = (mode == 3)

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

            if mode == 2 or mode == 3:
                # Outer loop over dipole projection y = |cos(theta)| so domain split u_split(y) is exact
                for yi in range(n_quad_y):
                    y_val = y_n[yi]
                    Om_y = Om_local * y_val
                    v_eff = v_local * y_val

                    if v_eff > 0.0:
                        dE_airy = (v_eff * v_eff / (2.0 * E0_rad_ns)) ** (1.0 / 3.0)
                    else:
                        dE_airy = 0.0

                    w_line = np.sqrt(0.25 * k1_ghz * k1_ghz + 0.5 * Om_y * Om_y)
                    w_graz = max(dE_airy, w_line)

                    if (dE_airy > 0.05 * k1_ghz) or (w_line > 0.001 * E0_rad_ns):
                        gap_split = min(4.0 * w_graz, 0.4 * E0_rad_ns)
                        D0_split = E0_rad_ns - gap_split
                        u_split = np.arcsin(D0_split / E0_rad_ns)
                        do_grazing = True
                    else:
                        u_split = 0.5 * np.pi
                        D0_split = E0_rad_ns
                        do_grazing = False

                    # Region 1: u in [0, u_split] (separated crossings)
                    int_u = 0.0
                    half_u = 0.5 * u_split
                    for ui in range(n_quad_u):
                        u = half_u * (x_u_base[ui] + 1.0)
                        val = eval_sep_pair_cn(
                            u, Om_y, k1_ghz, v_eff, E0_rad_ns, nn_val, step_scale, clamp_valley
                        )
                        int_u += (val / np.sin(u)) * (half_u * w_u_base[ui])

                    # Region 2: Delta_0 in [D0_split, E0 + min(8*w_graz, 0.8*E0)] (Airy + broad-line tail)
                    if do_grazing:
                        D0_hi = E0_rad_ns + min(8.0 * w_graz, 0.8 * E0_rad_ns)
                        half_d = 0.5 * (D0_hi - D0_split)
                        mid_d = 0.5 * (D0_hi + D0_split)
                        for gi in range(n_graz):
                            D0 = mid_d + half_d * x_g_base[gi]
                            val_eff = eval_grazing_cn(
                                D0, Om_y, k1_ghz, v_eff, E0_rad_ns, nn_val, step_scale, x_g_base, w_g_base
                            )
                            int_u += (val_eff / D0) * (half_d * w_g_base[gi])

                    local_sum += int_u * y_w[yi]

            else:
                # Modes 0 (Legacy Hybrid) and 1 (Pure-CN)
                for ui in range(n_quad_u):
                    s_u = sin_u[ui]
                    c_u = cos_u[ui]
                    s2_u = sin2_u[ui]

                    Om_ui = Om_local * s_u
                    v_ui = v_local * c_u
                    k1_l = k1_ghz * s2_u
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
                        Om_l_sq = Om_l * Om_l

                        if mode == 0:
                            if v_ui_cond1:
                                val = np.pi * Om_l_sq / np.sqrt(1.0 + Om_l_sq * inv_k1_l_sq_2)
                            elif (Om_l_sq < v_l * inv_nn_val) or (Om_l < cond2_thresh):
                                val = np.pi * Om_l_sq
                            elif k1_l_cond3:
                                val = 2.0 * v_l * (1.0 - np.exp(-adiab_coeff * y_val))
                            else:
                                val = LTI_cn_hybrid_legacy(Om_l, k1_l, v_l, nn_val) * v_l
                        else:
                            if v_l <= 1e-3 * max(Om_l, k1_l) * k1_l:
                                val = np.pi * Om_l_sq / np.sqrt(1.0 + Om_l_sq * inv_k1_l_sq_2)
                            else:
                                val = LTI_cn_geom(Om_l, k1_l, v_l, nn_val, step_scale)

                        int_y += val * y_w[yi]

                    local_sum += (int_y / s_u) * u_w[ui]

            norm_local_loss = 3.0 * local_sum / max(np.pi * (Om_local * Om_local), 1e-100)
            point_loss += w_r * norm_local_loss
            active_w_sum += w_r

        if active_w_sum > 0.0:
            total_loss[i] = point_loss / active_w_sum

    return total_loss


def compute_unit_loss_curve(
    p_val, k1_ghz, E0_rad_ns, Eb_arr, E_ac, quad, spatial, nn_val=20.0, step_scale=1.0, clamp_valley=False
):
    """Production entry point for all grid and compute scripts (Domain-Split Double-Hyp CN)."""
    mode = 3 if clamp_valley else 2
    return eval_unit_loss_curve_mode(
        mode,
        float(p_val),
        float(k1_ghz),
        float(E0_rad_ns),
        Eb_arr,
        E_ac,
        quad["x_u_base"],
        quad["w_u_base"],
        quad["x_g_base"],
        quad["w_g_base"],
        quad["u_w"],
        quad["y_w"],
        quad["y_n"],
        quad["sin_u"],
        quad["cos_u"],
        quad["sin2_u"],
        float(nn_val),
        float(np.sqrt(nn_val)),
        RABI_COEFF,
        V_COEFF,
        spatial["r_ac"],
        spatial["r_dc"],
        spatial["w_r"],
        float(step_scale),
    )
