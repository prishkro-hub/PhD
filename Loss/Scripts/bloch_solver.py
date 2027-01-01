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
# 2. CONFIG, QUADRATURE, SPATIAL & DYNAMIC-GAP HELPERS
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


def build_quadrature(n_quad, n_graz=16, n_pos=16):
    """
    Precomputes Gauss-Legendre nodes/weights on [-1, 1] and mapped [0, pi/2] / [0, 1] arrays.
    Returns a dict ready to pass into compute_unit_loss_curve / compute_unit_loss_curve_periodic.
    """
    x_leg, w_leg = leg.leggauss(int(n_quad))
    x_graz, w_graz = leg.leggauss(int(n_graz))
    x_pos, w_pos = leg.leggauss(int(n_pos))

    u_n = (np.pi / 4.0) * x_leg + (np.pi / 4.0)
    u_w = (np.pi / 4.0) * w_leg
    y_n = 0.5 * x_leg + 0.5
    y_w = 0.5 * w_leg
    f_n = 0.5 * x_pos + 0.5
    f_w = 0.5 * w_pos

    sin_u = np.sin(u_n)
    cos_u = np.cos(u_n)
    sin2_u = sin_u * sin_u

    return {
        "x_u_base": np.ascontiguousarray(x_leg, dtype=np.float64),
        "w_u_base": np.ascontiguousarray(w_leg, dtype=np.float64),
        "x_g_base": np.ascontiguousarray(x_graz, dtype=np.float64),
        "w_g_base": np.ascontiguousarray(w_graz, dtype=np.float64),
        "f_n": np.ascontiguousarray(f_n, dtype=np.float64),
        "f_w": np.ascontiguousarray(f_w, dtype=np.float64),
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


def compute_empirical_f_gap(
    nu,
    power,
    y_S_ref,
    tan_s0_max=None,
    nu_ref_khz=432.876,
    f_gap_ref_fallback=0.60,
    p_low_cut=-60.0,
):
    """
    Computes the low-power (P <= p_low_cut) dynamic Efros-Shklovskii soft-gap factor
      f_gap(nu) = tan_S0(nu) / tan_S0_max in [0, 1]
    strictly decoupled from S_fit dipoles (p_S).

    If tan_s0_max is None (e.g. Pass 1 before tan_S0_fit), anchors tan_s0_max_eff
    so that f_gap(nu_ref_khz) = f_gap_ref_fallback (default 0.60, matching Al-Sapp 0.585-0.635).
    Returns (f_gap_arr, meta_dict).
    """
    nu_arr = np.asarray(nu, dtype=np.float64)
    pwr_arr = np.asarray(power, dtype=np.float64)
    ys_arr = np.asarray(y_S_ref, dtype=np.float64)

    uniq_pos = np.sort(np.unique(nu_arr[nu_arr > 0.0]))
    raw_tan_s0 = {}
    meas_nus, meas_vals = [], []
    for fnu in uniq_pos:
        ff = float(fnu)
        m_lo = np.isclose(nu_arr, ff) & (pwr_arr <= p_low_cut)
        if np.any(m_lo):
            val = max(float(np.median(ys_arr[m_lo])), 0.0)
            raw_tan_s0[ff] = val
            meas_nus.append(ff)
            meas_vals.append(val)

    tan_s0_emp = {}
    if len(meas_nus) >= 2:
        log_m_nu = np.log10(np.asarray(meas_nus, dtype=np.float64))
        m_vals = np.asarray(meas_vals, dtype=np.float64)
        for fnu in uniq_pos:
            ff = float(fnu)
            if ff in raw_tan_s0:
                tan_s0_emp[ff] = raw_tan_s0[ff]
            else:
                tan_s0_emp[ff] = max(float(np.interp(np.log10(ff), log_m_nu, m_vals)), 0.0)
    elif len(meas_nus) == 1:
        for fnu in uniq_pos:
            tan_s0_emp[float(fnu)] = meas_vals[0]
    else:
        for fnu in uniq_pos:
            tan_s0_emp[float(fnu)] = 0.0

    fnu_ref = None
    if tan_s0_max is not None and float(tan_s0_max) > 1e-12:
        denom = float(tan_s0_max)
        norm_mode = "tan_S0_max"
    elif len(uniq_pos) > 0:
        nu_ref_target = float(nu_ref_khz) * 1e3
        fnu_ref = float(uniq_pos[np.argmin(np.abs(uniq_pos - nu_ref_target))])
        t0_ref = tan_s0_emp.get(fnu_ref, 0.0)
        if t0_ref > 1e-12 and f_gap_ref_fallback > 0.0:
            denom = t0_ref / float(f_gap_ref_fallback)
            norm_mode = f"anchor_fallback({fnu_ref*1e-3:.1f}kHz->{f_gap_ref_fallback:g})"
        else:
            denom = 0.0
            norm_mode = "unity_fallback"
    else:
        denom = 0.0
        norm_mode = "unity_fallback"

    f_gap_by_nu = {}
    if denom > 1e-12:
        for fnu in uniq_pos:
            ff = float(fnu)
            f_gap_by_nu[ff] = float(np.clip(tan_s0_emp[ff] / denom, 0.0, 1.0))
    else:
        for fnu in uniq_pos:
            f_gap_by_nu[float(fnu)] = 1.0

    f_gap_arr = np.zeros(len(nu_arr), dtype=np.float64)
    for fnu in uniq_pos:
        ff = float(fnu)
        f_gap_arr[np.isclose(nu_arr, ff)] = f_gap_by_nu[ff]

    meta = {
        "mode": norm_mode,
        "tan_s0_max_used": denom,
        "fnu_ref": fnu_ref,
        "tan_s0_emp": tan_s0_emp,
        "f_gap_by_nu": f_gap_by_nu,
    }
    return np.ascontiguousarray(f_gap_arr, dtype=np.float64), meta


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
# 4. DOMAIN-SPLIT DOUBLE-HYP CN (MODES 2, 3 & 4)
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
def cn_step_hyp_affine(
    p1, p2, p3, p4, h1, h2, h3, h4,
    det_old, Om_old, k1_old, det_new, Om_new, k1_new, dt,
):
    """
    Simultaneously advances particular (y_in=0, with +k1 drive) and homogeneous
    (y_in=1, zero drive) Bloch vectors using the shared 3x3 Crank-Nicolson inverse.
    """
    k2_old = 0.5 * k1_old
    k2_new = 0.5 * k1_new
    dt2 = 0.5 * dt

    a = 1.0 + k2_new * dt2
    b = det_new * dt2
    c = Om_new * dt2
    d = 1.0 + k1_new * dt2
    inv_det = 1.0 / (d * (a * a + b * b) + a * (c * c))

    m11 = (a * d + c * c) * inv_det
    m12 = (b * d) * inv_det
    m13 = (b * c) * inv_det
    m22 = (a * d) * inv_det
    m23 = (a * c) * inv_det
    m33 = (a * a + b * b) * inv_det

    # Particular branch (starts from 0, carries inhomogeneous k1 drive)
    Vp1 = p1 + (-k2_old * p1 + det_old * p2) * dt2
    Vp2 = p2 + (-det_old * p1 - k2_old * p2 + Om_old * p3) * dt2
    Vp3 = p3 + (-Om_old * p2 - k1_old * (p3 - 1.0)) * dt2 + k1_new * dt2

    p1_n = m11 * Vp1 + m12 * Vp2 + m13 * Vp3
    p2_n = -m12 * Vp1 + m22 * Vp2 + m23 * Vp3
    p3_n = m13 * Vp1 - m23 * Vp2 + m33 * Vp3
    p4_n = p4 + dt2 * (k1_old * (1.0 - p3) + k1_new * (1.0 - p3_n))

    # Homogeneous branch (starts from unit steady-state vector, zero drive)
    Vh1 = h1 + (-k2_old * h1 + det_old * h2) * dt2
    Vh2 = h2 + (-det_old * h1 - k2_old * h2 + Om_old * h3) * dt2
    Vh3 = h3 + (-Om_old * h2 - k1_old * h3) * dt2

    h1_n = m11 * Vh1 + m12 * Vh2 + m13 * Vh3
    h2_n = -m12 * Vh1 + m22 * Vh2 + m23 * Vh3
    h3_n = m13 * Vh1 - m23 * Vh2 + m33 * Vh3
    h4_n = h4 - dt2 * (k1_old * h3 + k1_new * h3_n)

    return p1_n, p2_n, p3_n, p4_n, h1_n, h2_n, h3_n, h4_n


@njit(fastmath=True, inline="always")
def antideriv_E(Delta, Delta_0):
    E_val = np.sqrt(Delta * Delta + Delta_0 * Delta_0)
    return 0.5 * (Delta * E_val + (Delta_0 * Delta_0) * np.log((Delta + E_val) / max(Delta_0, 1e-30)))


@njit(fastmath=True, inline="always")
def L0_antideriv(x):
    """
    Exact, cancellation-free antiderivative of sqrt(x) / (x^2 + 1)^(3/4):
      artanh(z) - arctan(z) = ln(r) + ln(1 + z) + 0.5*ln(1 + z^2) - arctan(z),
    where r = sqrt(x^2 + 1) and z = sqrt(x / r). Accurate to ~1e-15 for all x >= 0.
    """
    if x <= 0.0:
        return 0.0
    if x > 1e7:
        return np.log(x) + 0.2543226074424696  # 1.5*ln(2) - pi/4
    r = np.sqrt(x * x + 1.0)
    z = np.sqrt(x / r)
    return np.log(r) + np.log(1.0 + z) + 0.5 * np.log(1.0 + z * z) - np.arctan(z)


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
def integrate_hyp_segment_cn_affine(
    t_start, t_end, t_res_abs, Om_l, k1_l, v_eff, v_l, E0, Delta_0, resolve_valley, step_scale
):
    """
    Exact affine-CN map for a hyperbolic crossing segment:
      I(y_in)     = I0 + sI * y_in
      y_out(y_in) = y0 + sy * y_in
    Returns (I0, sI, y0, sy) in a single ODE pass.
    """
    E_cur = np.sqrt((v_eff * t_start) ** 2 + Delta_0 * Delta_0)
    det_cur = E_cur - E0
    Om_cur = Om_l * (E0 / E_cur)
    k1_cur = k1_l * (E_cur / E0)
    k2_cur = 0.5 * k1_cur

    denom_ss = det_cur * det_cur + k2_cur * k2_cur + 0.5 * (Om_cur * Om_cur)
    inv_denom = 1.0 / max(denom_ss, 1e-30)

    p1 = 0.0
    p2 = 0.0
    p3 = 0.0
    p4 = 0.0
    h1 = (det_cur * Om_cur) * inv_denom
    h2 = (k2_cur * Om_cur) * inv_denom
    h3 = 1.0
    h4 = 0.0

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

        p1, p2, p3, p4, h1, h2, h3, h4 = cn_step_hyp_affine(
            p1, p2, p3, p4, h1, h2, h3, h4,
            det_cur, Om_cur, k1_cur,
            det_next, Om_next, k1_next,
            dt,
        )
        t = t_next
        det_cur, Om_cur, k1_cur = det_next, Om_next, k1_next

    I0 = -p3 + p4
    sI = (1.0 - h3) + h4
    return I0, sI, p3, h3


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

    resolve_v = (k1_l * t_res_abs) < 3.0 and (sq_vl > 0.5 * Om_l)
    I_tot, _ = integrate_hyp_segment_cn(
        -De_high / v_eff, De_high / v_eff, t_res_abs,
        Om_l, k1_l, v_eff, v_l, E0, Delta_0, 1.0, resolve_v, step_scale,
    )
    return (0.5 * I_tot + wing_high) * v_l


@njit(fastmath=True)
def eval_sep_pair_periodic_cn(
    u, Om_y, k1_ghz, v_eff, E0, T_half_ns, gamma_env_ghz, NN_val, step_scale, f_n, f_w,
    env_outer_only=False, alpha_eff=0.0,
):
    """
    Exact affine-CN periodic steady-state evaluator for a periodic triangle-wave bias sweep
    with half-period T_half_ns = 1e9 / (2 * nu) [ns].

    Supports two outer-excursion (E > E0) relaxation channels on top of exact STM 1-phonon decay:
      1. Phenomenological constant rate gamma_env_ghz [ns^-1] (outer-only if env_outer_only=True)
      2. Microscopic 3D swept-bath tau -> S cross-relaxation (alpha_eff = alpha_cross * f_gap(nu)):
           R_out^swept = alpha_eff * (Delta_0 / sqrt(v_eff)) * [L0(De_max/Delta_0) - L0(De_res/Delta_0)]
         strictly restricted to the high-energy outer excursion (E > E0).

    Reduces identically to eval_sep_pair_cn (DblHyp, mode 2) as T_half_ns -> inf with
    gamma_env_ghz = 0 and alpha_eff = 0.
    """
    s_u = np.sin(u)
    c_u = np.cos(u)
    Om_l = Om_y * s_u
    v_l = v_eff * c_u
    k1_l = k1_ghz * s_u * s_u
    Delta_0 = E0 * s_u

    if v_l <= 1e-3 * max(Om_l, k1_l) * k1_l:
        return np.pi * (Om_l * Om_l) / np.sqrt(1.0 + 2.0 * (Om_l / max(k1_l, 1e-30)) ** 2)

    sq_vl = np.sqrt(max(v_l, 1e-30))
    scale = max(Om_l, sq_vl, 0.5 * k1_l)
    W_high = NN_val * scale
    gap_below = E0 - Delta_0

    De_res = np.sqrt(max(E0 * E0 - Delta_0 * Delta_0, 1e-24))
    t_res_abs = De_res / v_eff
    De_high = np.sqrt(max((E0 + W_high) ** 2 - Delta_0 * Delta_0, 1e-24))

    sqrt_w = np.sqrt(k1_l * k1_l + 2.0 * Om_l * Om_l)
    wing_high = (k1_l * Om_l * Om_l / (v_l * max(sqrt_w, 1e-30))) * (
        0.5 * np.pi - np.arctan(2.0 * W_high / max(sqrt_w, 1e-30))
    )

    is_infinite_sweep = (T_half_ns <= 0.0) or (T_half_ns >= 1e18)
    dDelta = 0.0 if is_infinite_sweep else (v_eff * T_half_ns)
    inv_v = 1.0 / max(v_eff, 1e-30)
    pref_k1 = (2.0 * k1_l) / (E0 * max(v_eff, 1e-30))
    F_high = antideriv_E(De_high, Delta_0)

    # Microscopic 3D swept-bath outer-excursion prefactor (dimensionless in rad/ns units)
    pref_swept = (alpha_eff * Delta_0 / np.sqrt(max(v_eff, 1e-30))) if alpha_eff > 0.0 else 0.0
    inv_D0 = 1.0 / max(Delta_0, 1e-30)
    L0_res = L0_antideriv(De_res * inv_D0) if pref_swept > 0.0 else 0.0

    if gap_below > 3.0 * scale:
        W_low = min(W_high, 0.90 * gap_below)
        De_low = np.sqrt(max((E0 - W_low) ** 2 - Delta_0 * Delta_0, 1e-24))
        wing_low = (k1_l * Om_l * Om_l / (v_l * max(sqrt_w, 1e-30))) * (
            0.5 * np.pi - np.arctan(2.0 * W_low / max(sqrt_w, 1e-30))
        )

        # Exact affine maps for Crossing 1 (descending) and Crossing 2 (ascending)
        I0_d, sI_d, y0_d, sy_d = integrate_hyp_segment_cn_affine(
            -De_high / v_eff, -De_low / v_eff, t_res_abs,
            Om_l, k1_l, v_eff, v_l, E0, Delta_0, False, step_scale,
        )
        I0_a, sI_a, y0_a, sy_a = integrate_hyp_segment_cn_affine(
            De_low / v_eff, De_high / v_eff, t_res_abs,
            Om_l, k1_l, v_eff, v_l, E0, Delta_0, False, step_scale,
        )

        # Valley relaxation across [-De_low, +De_low] (STM; cross-relaxation is strictly outer E > E0)
        gamma_val_ghz = 0.0 if env_outer_only else gamma_env_ghz
        F_low = antideriv_E(De_low, Delta_0)
        R_val = pref_k1 * F_low + gamma_val_ghz * (2.0 * De_res * inv_v)
        ev = np.exp(-min(R_val, 50.0))

        # Single-ramp composite map (Crossing 1 -> Valley -> Crossing 2)
        b_b = (1.0 - ev) + ev * y0_d
        m_b = ev * sy_d
        b_ramp = y0_a + sy_a * b_b
        m_ramp = sy_a * m_b
        J0 = I0_d + I0_a + sI_a * b_b
        sJ = sI_d + sI_a * m_b

        if is_infinite_sweep:
            I_avg = 0.5 * (J0 + sJ)
            return (I_avg + wing_high + wing_low) * v_l

        n_f = len(f_n)
        if dDelta > 2.0 * De_res:
            frac_4 = (dDelta - 2.0 * De_res) / dDelta
            frac_2 = 1.0 - frac_4

            # 4-crossing bulk TLSs: center x_c in [De_res, dDelta - De_res]
            span4 = dDelta - 2.0 * De_res
            acc4 = 0.0
            y_out4_avg = 0.0
            for fi in range(n_f):
                x_c = De_res + f_n[fi] * span4
                De_L = x_c
                De_R = dDelta - x_c

                R_L = gamma_env_ghz * (2.0 * max(De_L - De_res, 0.0) * inv_v)
                if De_L > De_high:
                    R_L += pref_k1 * max(antideriv_E(De_L, Delta_0) - F_high, 0.0)
                if pref_swept > 0.0 and De_L > De_res:
                    R_L += pref_swept * max(L0_antideriv(De_L * inv_D0) - L0_res, 0.0)

                R_R = gamma_env_ghz * (2.0 * max(De_R - De_res, 0.0) * inv_v)
                if De_R > De_high:
                    R_R += pref_k1 * max(antideriv_E(De_R, Delta_0) - F_high, 0.0)
                if pref_swept > 0.0 and De_R > De_res:
                    R_R += pref_swept * max(L0_antideriv(De_R * inv_D0) - L0_res, 0.0)

                eL = np.exp(-min(R_L, 50.0))
                eR = np.exp(-min(R_R, 50.0))

                cR = (1.0 - eR) + eR * b_ramp
                kR = eR * m_ramp
                cL = (1.0 - eL) + eL * b_ramp
                kL = eL * m_ramp

                y_a = (cL + kL * cR) / max(1.0 - kL * kR, 1e-12)
                y_c = cR + kR * y_a
                y_mid = 0.5 * (y_a + y_c)
                acc4 += (0.5 * (J0 + sJ * y_mid)) * f_w[fi]
                y_out4_avg += y_mid * f_w[fi]

            # 2-crossing edge TLSs
            acc2 = 0.0
            y_out2_avg = 0.0
            for fi in range(n_f):
                d_left = f_n[fi] * (2.0 * De_res)
                d_right = dDelta - d_left
                De_min_l = De_res - d_left
                De_max_r = De_res + d_right

                R_in = gamma_val_ghz * (2.0 * d_left * inv_v)
                if De_min_l < De_low:
                    R_in += pref_k1 * max(F_low - antideriv_E(De_min_l, Delta_0), 0.0)
                R_out = gamma_env_ghz * (2.0 * d_right * inv_v)
                if De_max_r > De_high:
                    R_out += pref_k1 * max(antideriv_E(De_max_r, Delta_0) - F_high, 0.0)
                if pref_swept > 0.0 and De_max_r > De_res:
                    R_out += pref_swept * max(L0_antideriv(De_max_r * inv_D0) - L0_res, 0.0)

                ein = np.exp(-min(R_in, 50.0))
                eout = np.exp(-min(R_out, 50.0))

                bo = (1.0 - eout) + eout * y0_a
                mo = eout * sy_a
                bi = (1.0 - ein) + ein * (y0_d + sy_d * bo)
                mi = ein * sy_d * mo

                y_in2 = bi / max(1.0 - mi, 1e-12)
                y_pre_d = bo + mo * y_in2
                acc2 += 0.5 * ((I0_a + sI_a * y_in2) + (I0_d + sI_d * y_pre_d)) * f_w[fi]
                y_out2_avg += y_pre_d * f_w[fi]

            I_avg = frac_4 * acc4 + frac_2 * acc2
            y_wing = max(frac_4 * y_out4_avg + frac_2 * y_out2_avg, 0.0)
            return (I_avg + y_wing * (wing_high + wing_low)) * v_l

        # Narrow sweep (dDelta <= 2 * De_res): every resonant TLS crosses only 2x per period
        acc2 = 0.0
        y_out2_avg = 0.0
        for fi in range(n_f):
            d_left = f_n[fi] * dDelta
            d_right = dDelta - d_left
            De_min_l = De_res - d_left
            De_max_r = De_res + d_right

            R_in = gamma_val_ghz * (2.0 * d_left * inv_v)
            if De_min_l < De_low:
                R_in += pref_k1 * max(F_low - antideriv_E(De_min_l, Delta_0), 0.0)
            R_out = gamma_env_ghz * (2.0 * d_right * inv_v)
            if De_max_r > De_high:
                R_out += pref_k1 * max(antideriv_E(De_max_r, Delta_0) - F_high, 0.0)
            if pref_swept > 0.0 and De_max_r > De_res:
                R_out += pref_swept * max(L0_antideriv(De_max_r * inv_D0) - L0_res, 0.0)

            ein = np.exp(-min(R_in, 50.0))
            eout = np.exp(-min(R_out, 50.0))

            bo = (1.0 - eout) + eout * y0_a
            mo = eout * sy_a
            bi = (1.0 - ein) + ein * (y0_d + sy_d * bo)
            mi = ein * sy_d * mo

            y_in2 = bi / max(1.0 - mi, 1e-12)
            y_pre_d = bo + mo * y_in2
            acc2 += 0.5 * ((I0_a + sI_a * y_in2) + (I0_d + sI_d * y_pre_d)) * f_w[fi]
            y_out2_avg += y_pre_d * f_w[fi]

        return (acc2 + max(y_out2_avg, 0.0) * (wing_high + wing_low)) * v_l

    # Broad-drive or near-grazing overlap inside Region 1: single continuous pass across t = 0
    resolve_v = (k1_l * t_res_abs) < 3.0 and (sq_vl > 0.5 * Om_l)
    J0, sJ, b_ramp, m_ramp = integrate_hyp_segment_cn_affine(
        -De_high / v_eff, De_high / v_eff, t_res_abs,
        Om_l, k1_l, v_eff, v_l, E0, Delta_0, resolve_v, step_scale,
    )
    if is_infinite_sweep:
        return (0.5 * (J0 + sJ) + wing_high) * v_l

    n_f = len(f_n)
    acc = 0.0
    y_w_avg = 0.0
    for fi in range(n_f):
        De_L = f_n[fi] * dDelta
        De_R = dDelta - De_L

        R_L = gamma_env_ghz * (2.0 * De_L * inv_v)
        if De_L > De_high:
            R_L += pref_k1 * max(antideriv_E(De_L, Delta_0) - F_high, 0.0)
        if pref_swept > 0.0 and De_L > De_res:
            R_L += pref_swept * max(L0_antideriv(De_L * inv_D0) - L0_res, 0.0)

        R_R = gamma_env_ghz * (2.0 * De_R * inv_v)
        if De_R > De_high:
            R_R += pref_k1 * max(antideriv_E(De_R, Delta_0) - F_high, 0.0)
        if pref_swept > 0.0 and De_R > De_res:
            R_R += pref_swept * max(L0_antideriv(De_R * inv_D0) - L0_res, 0.0)

        eL = np.exp(-min(R_L, 50.0))
        eR = np.exp(-min(R_R, 50.0))

        cR = (1.0 - eR) + eR * b_ramp
        kR = eR * m_ramp
        cL = (1.0 - eL) + eL * b_ramp
        kL = eL * m_ramp

        y_a = (cL + kL * cR) / max(1.0 - kL * kR, 1e-12)
        y_c = cR + kR * y_a
        y_mid = 0.5 * (y_a + y_c)
        acc += (0.5 * (J0 + sJ * y_mid)) * f_w[fi]
        y_w_avg += y_mid * f_w[fi]

    return (acc + max(y_w_avg, 0.0) * wing_high) * v_l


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


@njit(fastmath=True)
def eval_grazing_periodic_cn(
    Delta_0, Om_y, k1_ghz, v_eff, E0, T_half_ns, gamma_env_ghz, NN_val, step_scale, x_st, w_st, f_n, f_w,
    alpha_eff=0.0,
):
    """Exact affine-CN periodic steady-state extension of eval_grazing_cn for Region 2."""
    Om_0 = Om_y * (Delta_0 / E0)
    k1_0 = k1_ghz * ((Delta_0 / E0) ** 2)
    W_line = np.sqrt(0.25 * k1_0 * k1_0 + 0.5 * Om_0 * Om_0)
    w_de = max(np.sqrt(2.0 * E0 * W_line), W_line)

    if v_eff <= 1e-3 * k1_0 * w_de:
        return eval_grazing_static(Delta_0, Om_y, k1_ghz, E0, x_st, w_st)

    dE_airy = (v_eff * v_eff / (2.0 * E0)) ** (1.0 / 3.0)
    scale = max(dE_airy, Om_0, 0.5 * k1_0)
    gap = abs(E0 - Delta_0)

    E_high = max(E0, Delta_0) + NN_val * max(scale, 0.25 * gap)
    De_high = np.sqrt(max(E_high * E_high - Delta_0 * Delta_0, 1e-24))
    t_end = De_high / v_eff
    t_start = -t_end
    De_res = np.sqrt(max(E0 * E0 - Delta_0 * Delta_0, 0.0))
    t_res_abs = De_res / v_eff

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

    p1 = 0.0
    p2 = 0.0
    p3 = 0.0
    p4 = 0.0
    h1 = (det_cur * Om_cur) * inv_denom
    h2 = (k2_cur * Om_cur) * inv_denom
    h3 = 1.0
    h4 = 0.0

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

        p1, p2, p3, p4, h1, h2, h3, h4 = cn_step_hyp_affine(
            p1, p2, p3, p4, h1, h2, h3, h4,
            det_cur, Om_cur, k1_cur,
            det_next, Om_next, k1_next,
            dt,
        )
        t = t_next
        det_cur, Om_cur, k1_cur = det_next, Om_next, k1_next

    J0 = -p3 + p4
    sJ = (1.0 - h3) + h4
    b_ramp = p3
    m_ramp = h3

    sqrt_w = np.sqrt(k1_0 * k1_0 + 2.0 * Om_0 * Om_0)
    wing_pair = (k1_0 * Om_0 * Om_0 / max(sqrt_w, 1e-30)) * (
        np.pi - 2.0 * np.arctan(2.0 * (E_high - E0) / max(sqrt_w, 1e-30))
    )

    is_infinite_sweep = (T_half_ns <= 0.0) or (T_half_ns >= 1e18)
    if is_infinite_sweep:
        return 0.5 * (J0 + sJ) * v_eff + 0.5 * wing_pair

    dDelta = v_eff * T_half_ns
    inv_v = 1.0 / max(v_eff, 1e-30)
    pref_k1 = (2.0 * k1_0) / (E0 * max(v_eff, 1e-30))
    F_high = antideriv_E(De_high, Delta_0)

    pref_swept = (alpha_eff * Delta_0 / np.sqrt(max(v_eff, 1e-30))) if alpha_eff > 0.0 else 0.0
    inv_D0 = 1.0 / max(Delta_0, 1e-30)
    L0_res = L0_antideriv(De_res * inv_D0) if pref_swept > 0.0 else 0.0

    acc = 0.0
    y_w_avg = 0.0
    n_f = len(f_n)
    for fi in range(n_f):
        De_L = f_n[fi] * dDelta
        De_R = dDelta - De_L

        R_L = gamma_env_ghz * (2.0 * De_L * inv_v)
        if De_L > De_high:
            R_L += pref_k1 * max(antideriv_E(De_L, Delta_0) - F_high, 0.0)
        if pref_swept > 0.0 and De_L > De_res:
            R_L += pref_swept * max(L0_antideriv(De_L * inv_D0) - L0_res, 0.0)

        R_R = gamma_env_ghz * (2.0 * De_R * inv_v)
        if De_R > De_high:
            R_R += pref_k1 * max(antideriv_E(De_R, Delta_0) - F_high, 0.0)
        if pref_swept > 0.0 and De_R > De_res:
            R_R += pref_swept * max(L0_antideriv(De_R * inv_D0) - L0_res, 0.0)

        eL = np.exp(-min(R_L, 50.0))
        eR = np.exp(-min(R_R, 50.0))

        cR = (1.0 - eR) + eR * b_ramp
        kR = eR * m_ramp
        cL = (1.0 - eL) + eL * b_ramp
        kL = eL * m_ramp

        y_a = (cL + kL * cR) / max(1.0 - kL * kR, 1e-12)
        y_c = cR + kR * y_a
        y_mid = 0.5 * (y_a + y_c)
        acc += (0.5 * (J0 + sJ * y_mid)) * f_w[fi]
        y_w_avg += y_mid * f_w[fi]

    return acc * v_eff + 0.5 * max(y_w_avg, 0.0) * wing_pair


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
    For mode = 4 (Exact Affine-CN Periodic Oscillating-Sweep), call eval_unit_loss_curve_periodic().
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

                    int_u = 0.0
                    half_u = 0.5 * u_split
                    for ui in range(n_quad_u):
                        u = half_u * (x_u_base[ui] + 1.0)
                        val = eval_sep_pair_cn(
                            u, Om_y, k1_ghz, v_eff, E0_rad_ns, nn_val, step_scale, clamp_valley
                        )
                        int_u += (val / np.sin(u)) * (half_u * w_u_base[ui])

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


@njit(fastmath=True, parallel=True)
def _eval_unit_loss_curve_periodic_kernel(
    p_val, k1_ghz, E0_rad_ns, Eb_arr, E_ac, nu_arr,
    x_u_base, w_u_base, x_g_base, w_g_base, f_n, f_w,
    y_w, y_n, nn_val, rabi_c, v_c,
    r_ac_nodes, r_dc_nodes, w_r_nodes,
    gamma_env_ghz, step_scale, env_outer_only, alpha_eff_arr,
):
    """Numba parallel Mode 4 kernel with concrete float64[:] alpha_eff_arr (single JIT signature)."""
    n_points = len(Eb_arr)
    total_loss = np.zeros(n_points)
    n_quad_u = len(x_u_base)
    n_graz = len(x_g_base)
    n_quad_y = len(y_w)
    n_radii = len(r_ac_nodes)

    for i in prange(n_points):
        Om_base = rabi_c * p_val * E_ac[i]
        if Om_base <= 0.0:
            continue
        v_base = v_c * p_val * Eb_arr[i]
        nu_i = nu_arr[i]
        T_half_ns = (0.5e9 / nu_i) if (nu_i > 0.0) else 1e30
        alpha_eff_i = alpha_eff_arr[i]

        point_loss = 0.0
        active_w_sum = 0.0

        for r_idx in range(n_radii):
            Om_local = Om_base * r_ac_nodes[r_idx]
            v_local = v_base * r_dc_nodes[r_idx]
            w_r = w_r_nodes[r_idx]
            if Om_local <= 0.0:
                continue

            local_sum = 0.0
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

                int_u = 0.0
                half_u = 0.5 * u_split
                for ui in range(n_quad_u):
                    u = half_u * (x_u_base[ui] + 1.0)
                    val = eval_sep_pair_periodic_cn(
                        u, Om_y, k1_ghz, v_eff, E0_rad_ns,
                        T_half_ns, gamma_env_ghz, nn_val, step_scale, f_n, f_w,
                        env_outer_only, alpha_eff_i,
                    )
                    int_u += (val / np.sin(u)) * (half_u * w_u_base[ui])

                if do_grazing:
                    D0_hi = E0_rad_ns + min(8.0 * w_graz, 0.8 * E0_rad_ns)
                    half_d = 0.5 * (D0_hi - D0_split)
                    mid_d = 0.5 * (D0_hi + D0_split)
                    for gi in range(n_graz):
                        D0 = mid_d + half_d * x_g_base[gi]
                        val_eff = eval_grazing_periodic_cn(
                            D0, Om_y, k1_ghz, v_eff, E0_rad_ns,
                            T_half_ns, gamma_env_ghz, nn_val, step_scale,
                            x_g_base, w_g_base, f_n, f_w, alpha_eff_i,
                        )
                        int_u += (val_eff / D0) * (half_d * w_g_base[gi])

                local_sum += int_u * y_w[yi]

            norm_local_loss = 3.0 * local_sum / max(np.pi * (Om_local * Om_local), 1e-100)
            point_loss += w_r * norm_local_loss
            active_w_sum += w_r

        if active_w_sum > 0.0:
            total_loss[i] = point_loss / active_w_sum

    return total_loss


def eval_unit_loss_curve_periodic(
    p_val, k1_ghz, E0_rad_ns, Eb_arr, E_ac, nu_arr,
    x_u_base, w_u_base, x_g_base, w_g_base, f_n, f_w,
    y_w, y_n, nn_val, rabi_c, v_c,
    r_ac_nodes, r_dc_nodes, w_r_nodes,
    gamma_env_ghz=0.0, step_scale=1.0, env_outer_only=False,
    alpha_cross=0.0, f_gap_arr=None,
):
    """
    Mode 4: Exact Affine-CN Periodic Oscillating-Sweep Steady State.
    Models a periodic triangle wave of frequency nu_arr[i] (half-period T_half = 1 / (2*nu))
    with exact intra-valley and outer-excursion STM relaxation plus optional:
      - gamma_env_ghz [GHz = ns^-1]: phenomenological constant reset rate
      - alpha_cross (dimensionless) + f_gap_arr [N]: microscopic 3D swept-bath tau -> S
        outer-excursion cross-relaxation R_out^swept = alpha_cross * f_gap(nu) * (Delta_0 / sqrt(v_eff)) * L0.
    """
    n_points = len(Eb_arr)
    ac = float(alpha_cross)
    if ac > 0.0:
        if f_gap_arr is None:
            alpha_eff_arr = np.full(n_points, ac, dtype=np.float64)
        else:
            fg = np.asarray(f_gap_arr, dtype=np.float64)
            if len(fg) != n_points:
                raise ValueError(f"f_gap_arr length ({len(fg)}) must match Eb_arr ({n_points}).")
            alpha_eff_arr = np.ascontiguousarray(ac * fg, dtype=np.float64)
    else:
        alpha_eff_arr = np.zeros(n_points, dtype=np.float64)

    return _eval_unit_loss_curve_periodic_kernel(
        float(p_val), float(k1_ghz), float(E0_rad_ns),
        np.ascontiguousarray(Eb_arr, dtype=np.float64),
        np.ascontiguousarray(E_ac, dtype=np.float64),
        np.ascontiguousarray(nu_arr, dtype=np.float64),
        x_u_base, w_u_base, x_g_base, w_g_base, f_n, f_w,
        y_w, y_n, float(nn_val), float(rabi_c), float(v_c),
        r_ac_nodes, r_dc_nodes, w_r_nodes,
        float(gamma_env_ghz), float(step_scale), bool(env_outer_only),
        alpha_eff_arr,
    )


def compute_unit_loss_curve_periodic(
    p_val, k1_ghz, E0_rad_ns, Eb_arr, E_ac, nu_arr, quad, spatial,
    nn_val=100.0, gamma_env_ghz=0.0, step_scale=1.0, env_outer_only=False,
    alpha_cross=0.0, f_gap_arr=None,
):
    """High-level entry point for Mode 4 (Exact Affine-CN Periodic Oscillating-Sweep)."""
    return eval_unit_loss_curve_periodic(
        float(p_val),
        float(k1_ghz),
        float(E0_rad_ns),
        np.ascontiguousarray(Eb_arr, dtype=np.float64),
        np.ascontiguousarray(E_ac, dtype=np.float64),
        np.ascontiguousarray(nu_arr, dtype=np.float64),
        quad["x_u_base"],
        quad["w_u_base"],
        quad["x_g_base"],
        quad["w_g_base"],
        quad["f_n"],
        quad["f_w"],
        quad["y_w"],
        quad["y_n"],
        float(nn_val),
        RABI_COEFF,
        V_COEFF,
        spatial["r_ac"],
        spatial["r_dc"],
        spatial["w_r"],
        gamma_env_ghz=float(gamma_env_ghz),
        step_scale=float(step_scale),
        env_outer_only=bool(env_outer_only),
        alpha_cross=float(alpha_cross),
        f_gap_arr=f_gap_arr,
    )


def compute_unit_loss_curve(
    p_val, k1_ghz, E0_rad_ns, Eb_arr, E_ac, quad, spatial,
    nn_val=20.0, step_scale=1.0, clamp_valley=False,
    periodic=False, nu_arr=None, gamma_env_ghz=0.0, env_outer_only=False,
    alpha_cross=0.0, f_gap_arr=None,
):
    """
    Production entry point for all grid and compute scripts.
      - Default (periodic=False): Domain-Split Double-Hyp CN (mode 2, or mode 3 if clamp_valley=True).
      - periodic=True: Exact Affine-CN Periodic Oscillating-Sweep Steady State (mode 4; requires nu_arr).
    """
    if periodic:
        if nu_arr is None:
            raise ValueError("nu_arr (bias frequency in Hz) is required when periodic=True.")
        return compute_unit_loss_curve_periodic(
            p_val, k1_ghz, E0_rad_ns, Eb_arr, E_ac, nu_arr, quad, spatial,
            nn_val=nn_val, gamma_env_ghz=gamma_env_ghz, step_scale=step_scale,
            env_outer_only=env_outer_only, alpha_cross=alpha_cross, f_gap_arr=f_gap_arr,
        )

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
