import argparse
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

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
    eval_unit_loss_curve_mode,
    load_spatial_nodes,
    resolve_f0_ghz,
)
from project_config import get_fitted_stage_params, get_paths


def parse_args():
    p = argparse.ArgumentParser(
        description="Benchmark centralized bloch_solver.py across full tau-TLS drive power tiers."
    )
    p.add_argument("--volt", default=None, help="Target single voltage dataset to evaluate (e.g. 5V or 3V).")
    p.add_argument(
        "--params-from",
        default=None,
        help="Route tag in Params/<Mat>.toml to pull [tau] from (e.g. Joint_3V_5V or Hybrid_3V_5V). Defaults to --volt.",
    )
    p.add_argument("--pass-num", type=int, default=None, help="Pass number override for loading tau params (defaults to ACTIVE_PASS).")
    p.add_argument("--f0-ghz", type=float, default=None, help="Resonator center frequency in GHz (auto-detected if omitted).")
    p.add_argument("--chunks", type=int, default=10, help="Number of progress chunks per solver mode (default: 10).")
    p.add_argument("--p-min", type=float, default=-75.0, help="Minimum drive power (dBm) for tiered analysis (default: -75).")
    p.add_argument("--p-max", type=float, default=-11.0, help="Maximum drive power (dBm) for tiered analysis (default: -11).")
    p.add_argument("--p-step", type=float, default=5.0, help="Drive power increment (dBm) for curve selection (default: 5).")
    p.add_argument(
        "--skip-clamp",
        action="store_true",
        help="Skip the non-inverting valley-clamp (mode=3) check when computing fresh.",
    )
    p.add_argument(
        "--from-csv",
        action="store_true",
        help="Load existing Solver_Benchmark_<volt>.csv and regenerate power-tiered tables and plots immediately.",
    )
    return p.parse_args()


# =====================================
# 2. POWER-TIER SELECTION & REPORTING
# =====================================
def build_power_tiers(uniq_powers, p_min=-75.0, p_max=-11.0, p_step=5.0):
    in_range = uniq_powers[(uniq_powers >= p_min - 1e-6) & (uniq_powers <= p_max + 1e-6)]
    if len(in_range) == 0:
        raise ValueError(f"No measured drive powers found in [{p_min}, {p_max}] dBm.")

    if np.isclose(p_min, -75.0) and np.isclose(p_max, -11.0):
        edges = [(-75.0, -55.0, True), (-55.0, -35.0, False), (-35.0, -11.0, False)]
    else:
        b1 = p_min + (p_max - p_min) / 3.0
        b2 = p_min + 2.0 * (p_max - p_min) / 3.0
        edges = [(p_min, b1, True), (b1, b2, False), (b2, p_max, False)]

    tier_names = ["Low Power", "Intermediate Power", "High Power"]
    targets_all = list(np.arange(p_min, p_max + 1e-6, p_step))
    if abs(targets_all[-1] - p_max) > 0.5:
        targets_all.append(p_max)

    tiers = []
    used = set()
    for name, (lo, hi, inc_lo) in zip(tier_names, edges):
        if inc_lo:
            tier_pool = in_range[(in_range >= lo - 1e-6) & (in_range <= hi + 1e-6)]
            tier_targets = [t for t in targets_all if (lo - 1e-6) <= t <= (hi + 1e-6)]
        else:
            tier_pool = in_range[(in_range > lo + 1e-6) & (in_range <= hi + 1e-6)]
            tier_targets = [t for t in targets_all if (lo + 1e-6) < t <= (hi + 1e-6)]

        snapped = []
        for t in tier_targets:
            if len(tier_pool) == 0:
                continue
            cand = float(tier_pool[np.argmin(np.abs(tier_pool - t))])
            if cand not in used:
                snapped.append(cand)
                used.add(cand)

        tiers.append({
            "name": name,
            "lo": lo,
            "hi": hi,
            "inc_lo": inc_lo,
            "all_powers": tier_pool,
            "snapped_powers": sorted(snapped),
        })
    return tiers


def make_tier_mask(power_arr, tier):
    if tier["inc_lo"]:
        return (power_arr >= tier["lo"] - 1e-6) & (power_arr <= tier["hi"] + 1e-6)
    return (power_arr > tier["lo"] + 1e-6) & (power_arr <= tier["hi"] + 1e-6)


def compute_metrics(arr_a, arr_b, mask):
    if not np.any(mask):
        return None
    diff_ppm = (arr_a[mask] - arr_b[mask]) * 1e6
    rms = float(np.sqrt(np.mean(diff_ppm ** 2)))
    max_abs = float(np.max(np.abs(diff_ppm)))
    signed_min = float(np.min(diff_ppm))
    signed_max = float(np.max(diff_ppm))
    sig = np.abs(arr_b[mask]) > 2e-7
    pt_rel = (
        float(np.max(np.abs(arr_a[mask][sig] - arr_b[mask][sig]) / np.abs(arr_b[mask][sig])) * 100.0)
        if np.any(sig)
        else 0.0
    )
    return {
        "n": int(np.sum(mask)),
        "rms": rms,
        "max_abs": max_abs,
        "min": signed_min,
        "max": signed_max,
        "pt_rel": pt_rel,
    }


def print_power_tables(df_res, tiers, v_bias, sweep_cut, has_clamp):
    power = df_res["power"].to_numpy()
    nu = df_res["bias_frequency"].to_numpy()
    n_ph = df_res["n_ph"].to_numpy()
    y_hyb = df_res["y_tau_hybrid"].to_numpy()
    y_pure = df_res["y_tau_pure_cn"].to_numpy()
    y_hyp1 = df_res["y_tau_dbl_hyp_1x"].to_numpy()
    y_clamp = df_res["y_tau_dbl_hyp_clamp"].to_numpy() if has_clamp else None

    tau_mask = (v_bias * nu) <= sweep_cut
    high_nu_mask = nu >= 1e4

    print("\n=== 3-TIER DRIVE POWER SUMMARY ===", flush=True)
    header = (
        f"{'Tier':<22s} | {'Window':<8s} | {'N':>4s} | "
        f"{'Pure-Hyb RMS/Max':<18s} | {'Hyp-Hyb RMS/Max':<18s} | {'Hyp-Hyb Min..Max (ppm)':<22s} | {'MaxRel%'}"
    )
    print(header, flush=True)
    print("-" * len(header), flush=True)

    for tier in tiers:
        t_mask = make_tier_mask(power, tier)
        lo_br = "[" if tier["inc_lo"] else "("
        t_label = f"{tier['name'].split()[0]} {lo_br}{tier['lo']:.0f},{tier['hi']:.0f}]"
        for w_name, w_mask in [("ALL nu", t_mask), ("TAU cut", t_mask & tau_mask), ("nu>=10k", t_mask & high_nu_mask)]:
            mp = compute_metrics(y_pure, y_hyb, w_mask)
            mh = compute_metrics(y_hyp1, y_hyb, w_mask)
            if mp is None or mh is None:
                continue
            print(
                f"{t_label:<22s} | {w_name:<8s} | {mh['n']:>4d} | "
                f"{mp['rms']:.4f} / {mp['max_abs']:.4f}   | "
                f"{mh['rms']:.4f} / {mh['max_abs']:.4f}   | "
                f"{mh['min']:+8.4f} .. {mh['max']:+8.4f}   | {mh['pt_rel']:6.2f}%",
                flush=True,
            )
        if has_clamp and y_clamp is not None:
            for w_name, w_mask in [("ALL nu", t_mask), ("TAU cut", t_mask & tau_mask)]:
                mc = compute_metrics(y_clamp, y_hyp1, w_mask)
                if mc is not None:
                    print(
                        f"{'  [clamp-1x]':<22s} | {w_name:<8s} | {mc['n']:>4d} | "
                        f"{'--':<18s} | {mc['rms']:.4f} / {mc['max_abs']:.4f}   | "
                        f"{mc['min']:+8.4f} .. {mc['max']:+8.4f}   | {mc['pt_rel']:6.2f}%",
                        flush=True,
                    )
        print("-" * len(header), flush=True)

    print("\n=== PER-POWER BREAKDOWN (~5 dBm STEPS) ===", flush=True)
    p_hdr = (
        f"{'P (dBm)':>8s} | {'Tier':<5s} | {'med n_ph':>9s} | "
        f"{'TAU Hyp-Hyb RMS/Max':<20s} | {'ALL Hyp-Hyb RMS/Max':<20s} | "
        f"{'ALL Hyp-Pure Min..Max':<22s} | {'MaxRel%'}"
    )
    print(p_hdr, flush=True)
    print("-" * len(p_hdr), flush=True)

    for tier in tiers:
        short_t = tier["name"].split()[0][:4]
        for p_sel in tier["snapped_powers"]:
            pm = np.isclose(power, p_sel)
            med_n = float(np.median(n_ph[pm])) if np.any(pm) else np.nan
            mt = compute_metrics(y_hyp1, y_hyb, pm & tau_mask)
            ma = compute_metrics(y_hyp1, y_hyb, pm)
            mm = compute_metrics(y_hyp1, y_pure, pm)
            tau_str = f"{mt['rms']:.4f} / {mt['max_abs']:.4f}" if mt else "--"
            all_str = f"{ma['rms']:.4f} / {ma['max_abs']:.4f}" if ma else "--"
            mem_str = f"{mm['min']:+8.4f} .. {mm['max']:+8.4f}" if mm else "--"
            rel_str = f"{ma['pt_rel']:6.2f}%" if ma else "--"
            print(
                f"{p_sel:8.1f} | {short_t:<5s} | {med_n:9.2e} | "
                f"{tau_str:<20s} | {all_str:<20s} | {mem_str:<22s} | {rel_str}",
                flush=True,
            )


def generate_tiered_plots(df_res, tiers, cfg, volt_tag, param_label, v_bias, E_mean, sweep_cut, plots_dir):
    power = df_res["power"].to_numpy()
    nu = df_res["bias_frequency"].to_numpy()
    n_ph = df_res["n_ph"].to_numpy()
    Eb = df_res["dE_dt"].to_numpy()
    y_hyb = df_res["y_tau_hybrid"].to_numpy()
    y_pure = df_res["y_tau_pure_cn"].to_numpy()
    y_hyp = df_res["y_tau_dbl_hyp_1x"].to_numpy()
    yS_hyb = df_res["y_S_hybrid"].to_numpy()
    yS_hyp = df_res["y_S_dbl_hyp_1x"].to_numpy()

    has_clamp = "y_tau_dbl_hyp_clamp" in df_res.columns
    y_clamp = df_res["y_tau_dbl_hyp_clamp"].to_numpy() if has_clamp else None
    yS_clamp = df_res["y_S_dbl_hyp_clamp"].to_numpy() if has_clamp else None

    edot_cut_v_um_s = 2.0 * sweep_cut * E_mean * 1e-6

    # FIGURE 1: 3x3 Power-Tiered Curves
    fig, axes = plt.subplots(3, 3, figsize=(20, 14), sharex="col")
    for row_idx, tier in enumerate(tiers):
        ax_tau, ax_diff, ax_s = axes[row_idx]
        sel_pwrs = tier["snapped_powers"]
        colors = plt.cm.plasma(np.linspace(0.12, 0.88, max(len(sel_pwrs), 2)))[: len(sel_pwrs)]

        lo_br = "[" if tier["inc_lo"] else "("
        tier_tag = f"{tier['name']} {lo_br}{tier['lo']:.0f}, {tier['hi']:.0f}] dBm"

        for c, p_sel in zip(colors, sel_pwrs):
            m = np.isclose(power, p_sel)
            if not np.any(m):
                continue
            ord_i = np.argsort(Eb[m])
            x_edot = Eb[m][ord_i] * 1e-6

            ax_tau.plot(x_edot, y_hyb[m][ord_i] * 1e6, "--", color=c, lw=1.2, alpha=0.8)
            ax_tau.plot(x_edot, y_hyp[m][ord_i] * 1e6, "-", color=c, lw=2.0, label=f"{p_sel:.0f} dBm")

            ax_diff.plot(x_edot, (y_pure[m][ord_i] - y_hyb[m][ord_i]) * 1e6, ":", color=c, lw=1.2, alpha=0.8)
            ax_diff.plot(x_edot, (y_hyp[m][ord_i] - y_hyb[m][ord_i]) * 1e6, "-", color=c, lw=2.0, label=f"{p_sel:.0f} dBm")

            ax_s.plot(x_edot, yS_hyb[m][ord_i] * 1e6, "--", color=c, lw=1.2, alpha=0.8)
            ax_s.plot(x_edot, yS_hyp[m][ord_i] * 1e6, "-", color=c, lw=2.0, label=f"{p_sel:.0f} dBm")

            if has_clamp and y_clamp is not None and yS_clamp is not None:
                ax_tau.plot(x_edot, y_clamp[m][ord_i] * 1e6, ":", color=c, lw=1.6, alpha=0.9)
                ax_diff.plot(x_edot, (y_clamp[m][ord_i] - y_hyb[m][ord_i]) * 1e6, "-.", color=c, lw=1.4, alpha=0.9)
                ax_s.plot(x_edot, yS_clamp[m][ord_i] * 1e6, ":", color=c, lw=1.6, alpha=0.9)

        for ax in (ax_tau, ax_diff, ax_s):
            ax.set_xscale("log")
            ax.axvline(edot_cut_v_um_s, color="dimgray", lw=1.1, ls="-.", alpha=0.75)
            ax.grid(True, which="both", alpha=0.25)

        ax_diff.axhline(0.0, color="k", lw=0.9, ls="--", alpha=0.7)
        ax_s.axhline(0.0, color="k", lw=0.9, ls="--", alpha=0.7)

        ax_tau.set_ylabel(f"{tier_tag}\n" + r"$y_\tau$ ($\times 10^6$)", fontsize=11, fontweight="bold")
        ax_diff.set_ylabel(r"$\Delta y_\tau$ ($\times 10^6$)", fontsize=11)
        ax_s.set_ylabel(r"Recovered $y_S$ ($\times 10^6$)", fontsize=11)

        tau_leg = "DblHyp (-) | Hyb (--) | Clamp (:)" if has_clamp else "DblHyp (-) | Hyb (--)"
        diff_leg = "Hyp (-) | Pure (:) | Clamp (-.)" if has_clamp else "Hyp-Hyb (-) | Pure-Hyb (:)"
        s_leg = "DblHyp (-) | Hyb (--) | Clamp (:)" if has_clamp else "DblHyp (-) | Hyb (--)"
        ax_tau.legend(fontsize=8.5, ncol=2, loc="best", title=tau_leg, title_fontsize=8)
        ax_diff.legend(fontsize=8.5, ncol=2, loc="best", title=diff_leg, title_fontsize=8)
        ax_s.legend(fontsize=8.5, ncol=2, loc="upper left", title=s_leg, title_fontsize=8)

    fig.suptitle(
        f"Power-Tiered Bloch Solver Benchmark (Domain-Split DblHyp) — {cfg['resonator']} {volt_tag} ({param_label})",
        fontsize=15,
        fontweight="bold",
        y=0.995,
    )
    plt.tight_layout()
    tiers_plot = plots_dir / f"Solver_Benchmark_PowerTiers_{volt_tag}.png"
    plt.savefig(tiers_plot, dpi=300, bbox_inches="tight")
    plt.close(fig)

    # FIGURE 2: Bird's-Eye Power Profile & Tiered Tau Residuals
    fig2, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 5.8))
    tau_mask = (v_bias * nu) <= sweep_cut
    tier_colors = ["#1f77b4", "#ff7f0e", "#d62728"]

    for tier, tc in zip(tiers, tier_colors):
        m = make_tier_mask(power, tier) & tau_mask
        if not np.any(m):
            continue
        xi = (v_bias * nu[m]) / n_ph[m]
        lo_br = "[" if tier["inc_lo"] else "("
        lbl = f"{tier['name']} {lo_br}{tier['lo']:.0f},{tier['hi']:.0f}] dBm"
        ax1.scatter(xi, (y_hyp[m] - y_hyb[m]) * 1e6, s=22, alpha=0.8, color=tc, label=lbl)
    ax1.axhline(0.0, color="k", lw=1.0, ls="--")
    ax1.set_xscale("log")
    ax1.set_xlabel(r"$(V_{\mathrm{bias}}\cdot\nu)/n_{\mathrm{ph}}$ [V$\cdot$Hz/photon]", fontsize=12)
    ax1.set_ylabel(r"$y_\tau^{\mathrm{DblHyp}} - y_\tau^{\mathrm{Hybrid}}$ ($\times 10^6$)", fontsize=12)
    ax1.set_title(rf"$\tau$-Fit Regime Difference by Drive Tier ($V\cdot\nu \leq {sweep_cut:g}$ V$\cdot$Hz)", fontsize=13)
    ax1.legend(fontsize=9.5)
    ax1.grid(True, which="both", alpha=0.25)

    all_tier_pwrs = np.sort(np.concatenate([t["all_powers"] for t in tiers]))
    rms_all, max_all, rms_tau, max_tau, rms_pure = [], [], [], [], []
    for p_val in all_tier_pwrs:
        pm = np.isclose(power, p_val)
        ma = compute_metrics(y_hyp, y_hyb, pm)
        mt = compute_metrics(y_hyp, y_hyb, pm & tau_mask)
        mp = compute_metrics(y_pure, y_hyb, pm)
        rms_all.append(ma["rms"] if ma else np.nan)
        max_all.append(ma["max_abs"] if ma else np.nan)
        rms_tau.append(mt["rms"] if mt else np.nan)
        max_tau.append(mt["max_abs"] if mt else np.nan)
        rms_pure.append(mp["rms"] if mp else np.nan)

    for tier, tc in zip(tiers, tier_colors):
        ax2.axvspan(tier["lo"], tier["hi"], color=tc, alpha=0.07)

    ax2.plot(all_tier_pwrs, max_all, "-o", color="#d62728", lw=2.0, ms=4, label="DblHyp - Hyb: Max |d| (ALL nu)")
    ax2.plot(all_tier_pwrs, rms_all, "--s", color="#d62728", lw=1.6, ms=4, alpha=0.85, label="DblHyp - Hyb: RMS (ALL nu)")
    ax2.plot(all_tier_pwrs, max_tau, "-^", color="#1f77b4", lw=2.0, ms=4, label="DblHyp - Hyb: Max |d| (TAU cut)")
    ax2.plot(all_tier_pwrs, rms_tau, "--v", color="#1f77b4", lw=1.6, ms=4, alpha=0.85, label="DblHyp - Hyb: RMS (TAU cut)")
    ax2.plot(all_tier_pwrs, rms_pure, ":d", color="dimgray", lw=1.6, ms=3.5, label="PureCN - Hyb: RMS (ALL nu)")

    ax2.set_yscale("log")
    ax2.set_xlabel("Drive Power (dBm)", fontsize=12)
    ax2.set_ylabel(r"$|\Delta y_\tau|$ ($\times 10^6$)", fontsize=12)
    ax2.set_title("Solver Discrepancy Across Full Drive-Power Gamut", fontsize=13)
    ax2.legend(fontsize=8.8, loc="upper left")
    ax2.grid(True, which="both", alpha=0.25)

    fig2.suptitle(
        f"Drive-Power Discrepancy Profile (Domain-Split DblHyp) — {cfg['resonator']} {volt_tag} ({param_label})",
        fontsize=14,
        fontweight="bold",
    )
    plt.tight_layout()
    profile_plot = plots_dir / f"Solver_Benchmark_PowerProfile_{volt_tag}.png"
    plt.savefig(profile_plot, dpi=300, bbox_inches="tight")
    plt.close(fig2)

    return tiers_plot, profile_plot


# =====================================
# 3. MAIN EXECUTION
# =====================================
def main():
    args = parse_args()
    gp_kwargs = {}
    if args.volt:
        gp_kwargs["volt"] = args.volt
    if args.pass_num is not None:
        gp_kwargs["pass_num"] = args.pass_num
    cfg = get_paths(**gp_kwargs)
    if cfg["is_joint"]:
        raise ValueError(
            "Pass a single dataset voltage via --volt 5V (or ACTIVE_VOLTAGE=5V); "
            "use --params-from Joint_3V_5V to load joint fit parameters."
        )

    volt_tag = cfg["volt_tag"]
    param_source = args.params_from or volt_tag
    v_bias = float(cfg["V_bias"])
    f0_ghz = resolve_f0_ghz(cfg, args.f0_ghz)
    E0_rad_ns = 2.0 * np.pi * f0_ghz

    tau_fit = get_fitted_stage_params("tau_results", volt=param_source, pass_num=cfg["pass_num"])
    p_tau_D = float(tau_fit["p_tau_D"])
    g1_ghz = 10.0 ** (float(tau_fit["log10_G1_MHz"]) - 3.0)
    tan0 = 10.0 ** float(tau_fit["log10_tan0"])
    tan_bg = 10.0 ** float(tau_fit.get(f"log10_tan_bg_{volt_tag}", tau_fit["log10_tan_bg"]))
    param_label = f"p={p_tau_D:.2f} D, log10 G1={np.log10(g1_ghz * 1e3):.3f}"

    spatial = load_spatial_nodes(cfg)
    E_mean = spatial["E_mean"]
    E_vac = spatial["E_vac"]
    sweep_cut = float(cfg["tau"].get("sweep_cut_VHz", 1650.0))

    comp_dir = cfg["comp_dir"]
    plots_dir = comp_dir / "Plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    csv_out = comp_dir / f"Solver_Benchmark_{volt_tag}.csv"

    print(f"=== BLOCH SOLVER BENCHMARK: {cfg['material']} / {cfg['resonator']} / {volt_tag} ({cfg['spatial_mode']}) ===", flush=True)
    print(
        f"Params [{param_source}]: p_tau={p_tau_D:.3f} D, G1={g1_ghz*1e3:.4f} MHz, "
        f"tan0={tan0*1e6:.3f} ppm, tan_bg={tan_bg*1e6:.3f} ppm",
        flush=True,
    )

    if args.from_csv:
        if not csv_out.exists():
            raise FileNotFoundError(f"--from-csv requested, but {csv_out} does not exist.")
        df_res = pd.read_csv(csv_out)
        df_res.columns = df_res.columns.str.strip()
        has_clamp = "y_tau_dbl_hyp_clamp" in df_res.columns
        print(f"Loaded cached benchmark results from: {csv_out} (N={len(df_res)} pts, has_clamp={has_clamp})", flush=True)
    else:
        nn_val = float(cfg["solver"]["nn_cutoff"])
        sqrt_nn = float(np.sqrt(nn_val))
        n_quad = int(cfg["solver"]["n_quad"])
        quad = build_quadrature(n_quad, n_graz=12)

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
        Eb = 2.0 * v_bias * nu * E_mean # type: ignore
        E_ac = E_vac * np.sqrt(n_ph)
        n_pts = len(n_ph)

        print(
            f"Dataset: N={n_pts} pts | f0={f0_ghz:.6f} GHz | Spatial nodes={len(spatial['r_ac'])} | "
            f"N_quad={n_quad} (+12 grazing) | Chunks={args.chunks}",
            flush=True,
        )

        runs = [
            ("hybrid", 0, 1.0, "Hybrid (legacy)"),
            ("pure_cn", 1, 1.0, "Pure-CN (geom + Sz)"),
            ("dbl_hyp_1x", 2, 1.0, "Domain-Split DblHyp (1x)"),
        ]
        if not args.skip_clamp:
            runs.append(("dbl_hyp_clamp", 3, 1.0, "Domain-Split DblHyp (clamp)"))

        def run_slice(m_id, sc, eb_s, eac_s):
            return eval_unit_loss_curve_mode(
                m_id, p_tau_D, g1_ghz, E0_rad_ns, eb_s, eac_s,
                quad["x_u_base"], quad["w_u_base"], quad["x_g_base"], quad["w_g_base"],
                quad["u_w"], quad["y_w"], quad["y_n"], quad["sin_u"], quad["cos_u"], quad["sin2_u"],
                nn_val, sqrt_nn, RABI_COEFF, V_COEFF,
                spatial["r_ac"], spatial["r_dc"], spatial["w_r"],
                step_scale=sc,
            )

        print("\n--- JIT WARM-UP (1 point per mode) ---", flush=True)
        for _, m_id, sc, label in runs:
            t_w0 = time.perf_counter()
            _ = run_slice(m_id, sc, Eb[:1], E_ac[:1])
            print(f"  [JIT OK] {label:<28s}: {time.perf_counter() - t_w0:.2f} s", flush=True)

        n_chunks = max(1, min(args.chunks, n_pts))
        chunk_edges = np.linspace(0, n_pts, n_chunks + 1, dtype=int)

        unit_curves, times = {}, {}

        print("\n--- RUNNING FULL-DATASET BENCHMARK ---", flush=True)
        for key, m_id, sc, label in runs:
            print(f"\n[START] {label} ({n_pts} pts in {n_chunks} chunks)...", flush=True)
            out_arr = np.empty(n_pts, dtype=np.float64)
            t0 = time.perf_counter()

            for c_idx in range(n_chunks):
                a, b = int(chunk_edges[c_idx]), int(chunk_edges[c_idx + 1])
                if a == b:
                    continue
                out_arr[a:b] = run_slice(m_id, sc, Eb[a:b], E_ac[a:b])
                elapsed = time.perf_counter() - t0
                eta = elapsed * (n_pts - b) / max(b, 1)
                print(
                    f"  Chunk {c_idx + 1:2d}/{n_chunks} | {b:4d}/{n_pts} pts ({100.0 * b / n_pts:5.1f}%) | "
                    f"Elapsed: {elapsed:6.1f} s | ETA: {eta:6.1f} s",
                    flush=True,
                )

            dt_run = time.perf_counter() - t0
            times[key] = dt_run
            unit_curves[key] = out_arr
            print(f"[DONE ] {label}: {dt_run:.2f} s ({dt_run / 60.0:.2f} min)", flush=True)

        print("\n--- PER-MODE RUNTIME SUMMARY (post-JIT) ---", flush=True)
        base_t = max(times["hybrid"], 1e-9)
        for key, _, _, label in runs:
            print(f"  {label:<28s}: {times[key]:8.2f} s  ({times[key] / base_t:6.2f}x vs Hybrid)", flush=True)
        if "dbl_hyp_clamp" in times:
            print(
                f"  Clamp overhead (clamp/1x)   : {times['dbl_hyp_clamp'] / max(times['dbl_hyp_1x'], 1e-9):.2f}x",
                flush=True,
            )

        y_hyb = tan0 * unit_curves["hybrid"]
        y_pure = tan0 * unit_curves["pure_cn"]
        y_hyp1 = tan0 * unit_curves["dbl_hyp_1x"]

        out_cols = {
            "power": power,
            "bias_frequency": nu,
            "n_ph": n_ph,
            "dE_dt": Eb,
            "y_exp": y_exp,
            "y_tau_hybrid": y_hyb,
            "y_tau_pure_cn": y_pure,
            "y_tau_dbl_hyp_1x": y_hyp1,
            "y_S_hybrid": y_exp - tan_bg - y_hyb,
            "y_S_pure_cn": y_exp - tan_bg - y_pure,
            "y_S_dbl_hyp_1x": y_exp - tan_bg - y_hyp1,
        }
        has_clamp = "dbl_hyp_clamp" in unit_curves
        if has_clamp:
            y_clamp = tan0 * unit_curves["dbl_hyp_clamp"]
            out_cols["y_tau_dbl_hyp_clamp"] = y_clamp
            out_cols["y_S_dbl_hyp_clamp"] = y_exp - tan_bg - y_clamp

        df_res = pd.DataFrame(out_cols)
        df_res.to_csv(csv_out, index=False)
        print(f"\nSaved benchmark CSV : {csv_out}", flush=True)

    uniq_powers = np.sort(df_res["power"].unique())
    tiers = build_power_tiers(uniq_powers, p_min=args.p_min, p_max=args.p_max, p_step=args.p_step)

    print(f"\nSelected ~{args.p_step:g} dBm curves across [{args.p_min:g}, {args.p_max:g}] dBm:", flush=True)
    for t in tiers:
        p_list = ", ".join(f"{p:.0f}" for p in t["snapped_powers"])
        print(f"  {t['name']:<19s}: [{p_list}] dBm", flush=True)

    print_power_tables(df_res, tiers, v_bias, sweep_cut, has_clamp)

    tiers_plot, profile_plot = generate_tiered_plots(
        df_res, tiers, cfg, volt_tag, param_label, v_bias, E_mean, sweep_cut, plots_dir
    )
    print(f"\nSaved 3-tier curves plot : {tiers_plot}", flush=True)
    print(f"Saved power profile plot : {profile_plot}", flush=True)


if __name__ == "__main__":
    main()
