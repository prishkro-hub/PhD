import argparse
import sys
from pathlib import Path

import numpy as np

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "Scripts"
sys.path.insert(0, str(SCRIPTS_DIR))
from project_config import get_paths

HBAR = 1.054571817e-34
EPS0 = 8.854187812e-12
EPS_SUB = 11.0
EPS_OX_MA = 10.0
EPS_SA_TEST = 3.5  # Test permittivity for a lower-eps SA surface layer

trapezoid = np.trapezoid if hasattr(np, "trapezoid") else np.trapz


def load_fld_full(path):
    if not path.exists():
        raise FileNotFoundError(f"Missing HFSS field file: {path}")
    arr = np.loadtxt(path, skiprows=2)
    return arr[:, 0], arr[:, 1], arr[:, 2], arr[:, 3]


def split_contiguous_segments(x, val, gap_thresh_m=1e-7):
    order = np.argsort(x)
    x_s, v_s = x[order], val[order]
    splits = np.where(np.diff(x_s) > gap_thresh_m)[0] + 1
    return list(zip(np.split(x_s, splits), np.split(v_s, splits)))


def run_fld_diagnostics(mat=None, res=None):
    kwargs = {}
    if mat is not None:
        kwargs["mat"] = mat
    if res is not None:
        kwargs["res"] = res

    cfg = get_paths(**kwargs)
    spec = cfg["spec"]
    res_dir = cfg["data_dir"].parent

    f0_hz = float(spec["f0_GHz"]) * 1e9
    ls_um = float(spec["LS_um"])
    lw_um = float(spec["LW_um"])
    prefix = spec.get("hfss_prefix", f"LS{ls_um:g}LW{lw_um:g}_")
    length_m = float(spec["hfss_length_m"])
    edc_energy_2d = float(spec["hfss_edc_energy_2d"])

    # Load all 5 .fld files (full x, y, z, scalar)
    x_ms, y_ms, _, E_ms_raw = load_fld_full(res_dir / f"{prefix}MS.fld")
    x_mat, y_mat, _, E_mat_raw = load_fld_full(res_dir / f"{prefix}MAt.fld")
    x_mas, y_mas, _, E_mas_raw = load_fld_full(res_dir / f"{prefix}MAs.fld")
    x_sap, y_sap, _, E_sa_perp = load_fld_full(res_dir / f"{prefix}SA_perp.fld")
    x_sal, y_sal, _, E_sa_para = load_fld_full(res_dir / f"{prefix}SA_para.fld")

    print("=" * 72)
    print(f"HFSS DIAGNOSTICS | {res_dir.name} | prefix={prefix} | f0={f0_hz*1e-9:.4f} GHz")
    print("=" * 72)

    # ------------------------------------------------------------------
    # CHECK 1: Integrate SA_para across each gap -> actual HFSS Delta_V
    # ------------------------------------------------------------------
    print("\n[1] GAP VOLTAGE INTEGRAL (SA_para.fld -> checks HFSS Delta_V_sim)")
    v_gaps = []
    for idx, (xs, exs) in enumerate(split_contiguous_segments(x_sal, E_sa_para)):
        v_int = trapezoid(exs, xs)
        v_gaps.append(abs(v_int))
        print(
            f"  Gap {idx+1}: x = [{xs[0]*1e6:+.3f}, {xs[-1]*1e6:+.3f}] um "
            f"(width={(xs[-1]-xs[0])*1e6:.3f} um, N={len(xs)}) "
            f"| int(Ex dx) = {v_int:+.4f} V  (|V| = {abs(v_int):.4f} V)"
        )
    v_sim_est = float(np.mean(v_gaps)) if v_gaps else np.nan
    print(f"  --> Implied HFSS |Delta_V_sim| ≈ {v_sim_est:.4f} V  (code assumes 1.0000 V)")

    # ------------------------------------------------------------------
    # CHECK 2: 2D Capacitance, Total C, Implied L, and V_1_ph
    # ------------------------------------------------------------------
    print("\n[2] CAPACITANCE, INDUCTANCE & V_1_PH SANITY CHECK")
    c_2d_code = 2.0 * edc_energy_2d  # F/m assuming Delta_V = 1 V
    c_tot_code = c_2d_code * length_m
    v_1_ph = np.sqrt(HBAR * 2.0 * np.pi * f0_hz * 2.0 / c_tot_code)
    l_implied_nh = (1.0 / (((2.0 * np.pi * f0_hz) ** 2) * c_tot_code)) * 1e9

    print(f"  edc_energy_2d  : {edc_energy_2d:.4e} J/m")
    print(f"  c_2d (code)    : {c_2d_code*1e12:.2f} pF/m  (if Delta_V={v_sim_est:.2f}V -> true c_2d = {c_2d_code/v_sim_est**2*1e12:.2f} pF/m)")
    print(f"  length_m       : {length_m*1e3:.4f} mm")
    print(f"  C_total (code) : {c_tot_code*1e12:.4f} pF  --> implies L = {l_implied_nh:.3f} nH at f0")
    print(f"  V_1_ph (code)  : {v_1_ph*1e6:.4f} uV")

    # Conformal-map reference for periodic IDC (valid when LS == LW; approximate otherwise)
    eps_eff = 0.5 * (1.0 + EPS_SUB)
    try:
        from scipy.special import ellipk
        eta = lw_um / (lw_um + ls_um)
        k = np.cos(0.5 * np.pi * (1.0 - eta))
        kp = np.sqrt(1.0 - k**2)
        c_1gap_ref = EPS0 * eps_eff * (ellipk(kp**2) / ellipk(k**2))
    except ImportError:
        c_1gap_ref = EPS0 * eps_eff  # exact for LS == LW
    print(f"  Analytic IDC ref (eps_sub={EPS_SUB:g}): 1 gap = {c_1gap_ref*1e12:.2f} pF/m | 2 gaps = {2*c_1gap_ref*1e12:.2f} pF/m")

    # ------------------------------------------------------------------
    # CHECK 3: Interface Breakdown & Spatial Field Weighting
    # ------------------------------------------------------------------
    print("\n[3] INTERFACE-BY-INTERFACE FIELD & ENERGY BREAKDOWN")
    E_ms = np.abs(E_ms_raw[E_ms_raw != 0])
    E_mat = np.abs(E_mat_raw[E_mat_raw != 0]) / EPS_OX_MA
    E_mas = np.abs(E_mas_raw[E_mas_raw != 0]) / EPS_OX_MA

    E_sa_mag = np.sqrt(E_sa_para**2 + E_sa_perp**2)
    sa_mask = E_sa_mag != 0
    E_sa = E_sa_mag[sa_mask]

    # Test SA with lower-eps surface oxide (D_perp continuous -> E_perp scaled by EPS_SUB / EPS_SA_TEST)
    E_sa_ox = np.sqrt(E_sa_para[sa_mask]**2 + ((EPS_SUB / EPS_SA_TEST) * E_sa_perp[sa_mask])**2)

    U_ms = 0.5 * EPS_SUB * EPS0 * E_ms**2
    U_mat = 0.5 * EPS_OX_MA * EPS0 * E_mat**2
    U_mas = 0.5 * EPS_OX_MA * EPS0 * E_mas**2
    U_sa = 0.5 * EPS_SUB * EPS0 * E_sa**2
    U_sa_ox = 0.5 * EPS_SA_TEST * EPS0 * E_sa_ox**2

    U_tot = np.sum(U_ms) + np.sum(U_mat) + np.sum(U_mas) + np.sum(U_sa)
    E_all = np.concatenate((E_ms, E_mat, E_mas, E_sa))
    U_all = np.concatenate((U_ms, U_mat, U_mas, U_sa))

    def summarize(name, E_arr, U_arr, y_arr, ref_U):
        e_mean_unw = np.mean(E_arr)
        e_mean_w = np.sum(U_arr * E_arr) / np.sum(U_arr)
        frac = np.sum(U_arr) / ref_U
        y_str = f"[{np.min(y_arr)*1e9:.1f}, {np.max(y_arr)*1e9:.1f}] nm" if y_arr is not None else "mixed"
        print(
            f"  {name:14s} | N={len(E_arr):6d} | y={y_str:16s} | "
            f"U_frac={frac*100:5.1f}% | <E>_unw={e_mean_unw:.3e} | "
            f"<E>_W={e_mean_w:.3e} | max={np.max(E_arr):.3e}"
        )
        return e_mean_w

    summarize("MS", E_ms, U_ms, y_ms, U_tot)
    summarize("MAt (/10)", E_mat, U_mat, y_mat, U_tot)
    summarize("MAs (/10)", E_mas, U_mas, y_mas, U_tot)
    e_w_sa = summarize("SA (raw)", E_sa, U_sa, y_sal, U_tot)
    e_w_all = summarize("ALL (current)", E_all, U_all, None, U_tot)
    e_w_sa_ox = summarize(f"SA (eps={EPS_SA_TEST:g})", E_sa_ox, U_sa_ox, y_sal, np.sum(U_sa_ox))

    print(f"\n  Current unweighted E_mean : {np.mean(E_all):.4e} V/m  (E_vac = {v_1_ph*np.mean(E_all):.4e} V/m)")
    print(f"  Current <E>_W / E_mean    : {e_w_all / np.mean(E_all):.2f}x")
    print(f"  SA-only boost vs ALL      : {e_w_sa / e_w_all:.2f}x")
    print(f"  SA(eps={EPS_SA_TEST:g}) boost vs ALL  : {e_w_sa_ox / e_w_all:.2f}x")

    # ------------------------------------------------------------------
    # CHECK 4: MAt (raw) vs MS ratio at matching x coordinates
    # ------------------------------------------------------------------
    print("\n[4] MAt (RAW, BEFORE /10) vs MS COMPARISON AT MATCHING X")
    x_common, idx_mat, idx_ms = np.intersect1d(
        np.round(x_mat, 12), np.round(x_ms, 12), return_indices=True
    )
    if len(x_common) > 0:
        r_raw = np.abs(E_mat_raw[idx_mat]) / np.maximum(np.abs(E_ms_raw[idx_ms]), 1e-30)
        for label, j in [("Leftmost x", 0), ("Median x", len(x_common) // 2), ("Rightmost x", -1)]:
            print(
                f"  {label:12s} (x={x_common[j]*1e6:+.3f} um): "
                f"MAt_raw={E_mat_raw[idx_mat[j]]:+.3e}, MS={E_ms_raw[idx_ms[j]]:+.3e}, "
                f"|MAt_raw/MS|={r_raw[j]:.2f}x"
            )
        print(f"  Median |MAt_raw / MS| across {len(x_common)} matched points: {np.median(r_raw):.2f}x")
    else:
        print("  No exact matching x coordinates between MAt.fld and MS.fld.")

    # ------------------------------------------------------------------
    # CHECK 5: Linear vs Log-Spaced Histogram Binning
    # ------------------------------------------------------------------
    print("\n[5] LINEAR vs LOG-SPACED HISTOGRAM (100 BINS)")
    c_lin, e_lin = np.histogram(E_all, bins=100, weights=U_all)
    w_lin = c_lin / np.sum(c_lin)
    ek_lin = 0.5 * (e_lin[:-1] + e_lin[1:])

    bins_log = np.geomspace(np.min(E_all), np.max(E_all), 101)
    c_log, e_log = np.histogram(E_all, bins=bins_log, weights=U_all)
    w_log = c_log / np.sum(c_log)
    ek_log = np.sqrt(e_log[:-1] * e_log[1:])

    print(f"  Linear 100-bin : active={np.sum(w_lin > 0):3d}/100 | bottom-5 bins energy={np.sum(w_lin[:5])*100:5.1f}% | <E>_W={np.sum(w_lin*ek_lin):.4e}")
    print(f"  Log    100-bin : active={np.sum(w_log > 0):3d}/100 | bottom-5 bins energy={np.sum(w_log[:5])*100:5.1f}% | <E>_W={np.sum(w_log*ek_log):.4e}")
    print(f"  Exact unbinned : <E>_W={e_w_all:.4e}")
    print("=" * 72)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Diagnose HFSS .fld files and field normalizations")
    parser.add_argument("--mat", type=str, default=None)
    parser.add_argument("--res", type=str, default=None)
    args = parser.parse_args()
    run_fld_diagnostics(mat=args.mat, res=args.res)
