import argparse
import re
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
    compute_empirical_f_gap,
    eval_unit_loss_curve_mode,
    eval_unit_loss_curve_periodic,
    load_spatial_nodes,
    resolve_f0_ghz,
)
from project_config import get_fitted_stage_params, get_paths


# =====================================
# 2. SCALING-LAW MODELS & CLI PARSING
# =====================================
# Effective outer-excursion reset rate Gamma_eff(nu) anchored at nu_ref:
#   R_out_env(nu) ~ Gamma_eff(nu) * T_half(nu) ~ Gamma_eff(nu) / nu
#   - const         : Gamma_eff(nu) = g_ref                                         => R_out ~ nu^{-1}
#   - swept3d       : Gamma_eff(nu) = g_ref * (nu/nu_ref)^(1/2) * gap_ratio(nu)     => R_out ~ nu^{-1/2} * f_gap(nu)
#   - swept2d       : Gamma_eff(nu) = g_ref * (nu/nu_ref)^(2/3) * gap_ratio(nu)     => R_out ~ nu^{-1/3} * f_gap(nu)
#   - swept3d_nogap : Gamma_eff(nu) = g_ref * (nu/nu_ref)^(1/2)                     => R_out ~ nu^{-1/2}
#   - swept2d_nogap : Gamma_eff(nu) = g_ref * (nu/nu_ref)^(2/3)                     => R_out ~ nu^{-1/3}
ENV_MODEL_DEFS = {
    "const":         {"nu_exp": 0.0,       "use_gap": False, "order": 0, "short": "Per",   "outer_short": "PerOut", "desc": "const (nu^-1)"},
    "swept3d":       {"nu_exp": 0.5,       "use_gap": True,  "order": 1, "short": "3D",    "outer_short": "3D",     "desc": "3D swept+gap (nu^-1/2)"},
    "swept2d":       {"nu_exp": 2.0 / 3.0, "use_gap": True,  "order": 2, "short": "2D",    "outer_short": "2D",     "desc": "2D swept+gap (nu^-1/3)"},
    "swept3d_nogap": {"nu_exp": 0.5,       "use_gap": False, "order": 3, "short": "3Dng",  "outer_short": "3Dng",   "desc": "3D swept no-gap (nu^-1/2)"},
    "swept2d_nogap": {"nu_exp": 2.0 / 3.0, "use_gap": False, "order": 4, "short": "2Dng",  "outer_short": "2Dng",   "desc": "2D swept no-gap (nu^-1/3)"},
    "micro3d":       {"nu_exp": 0.5,       "use_gap": True,  "order": 5, "short": "u3D",   "outer_short": "u3D",    "desc": "Micro-3D swept+gap"},
}

ENV_MODEL_ALIASES = {
    "const": "const",
    "constant": "const",
    "3d": "swept3d",
    "swept3d": "swept3d",
    "swept_3d": "swept3d",
    "2d": "swept2d",
    "swept2d": "swept2d",
    "swept_2d": "swept2d",
    "3d_nogap": "swept3d_nogap",
    "swept3d_nogap": "swept3d_nogap",
    "2d_nogap": "swept2d_nogap",
    "swept2d_nogap": "swept2d_nogap",
}


def format_gamma_key(g_mhz: float) -> str:
    """Deterministic CSV column suffix for gamma_env [MHz], e.g. 0.0 -> 'g0', 0.15 -> 'g0p15'."""
    if abs(g_mhz) < 1e-12:
        return "g0"
    s = f"{g_mhz:g}".replace(".", "p").replace("-", "m")
    return f"g{s}"


def parse_gamma_list(raw_items):
    """Parses CLI --gamma-env tokens (supports spaces, commas, '+', or ':')."""
    out = []
    for item in raw_items:
        for tok in re.split(r"[,+:\s]+", str(item).strip()):
            if tok:
                val = float(tok)
                if val < 0.0:
                    raise ValueError(f"gamma_env must be >= 0 MHz, got {val}")
                out.append(val)
    return sorted({round(v, 8) for v in out})


def format_alpha_key(a_val: float) -> str:
    """Deterministic CSV column suffix for alpha_cross, e.g. 0.0038 -> 'a0p0038'."""
    s = f"{a_val:.6g}".replace(".", "p").replace("-", "m")
    return f"a{s}"


def parse_alpha_list(raw_items):
    """Parses CLI --alpha-cross tokens (supports spaces, commas, '+', or ':')."""
    out = []
    for item in raw_items:
        for tok in re.split(r"[,+:\s]+", str(item).strip()):
            if tok:
                val = float(tok)
                if val <= 0.0:
                    raise ValueError(f"alpha_cross must be > 0, got {val}")
                out.append(val)
    return sorted({round(v, 10) for v in out})


def parse_env_models(raw_items, no_gap_mod: bool = False):
    """Parses CLI --env-models tokens (supports spaces, commas, '+', or ':')."""
    models = []
    for item in raw_items:
        for tok in re.split(r"[,+:\s]+", str(item).strip()):
            if not tok:
                continue
            key = ENV_MODEL_ALIASES.get(tok.lower())
            if key is None:
                valid = ", ".join(ENV_MODEL_DEFS.keys())
                raise ValueError(f"Unknown --env-models token '{tok}'. Valid models: {valid}")
            if no_gap_mod and key in ("swept3d", "swept2d"):
                key = f"{key}_nogap"
            if key not in models:
                models.append(key)
    return models if models else ["const"]


def resolve_file_suffix(env_models, outer_only: bool, tag: str | None, has_micro: bool = False) -> str:
    """Determines CSV/plot filename suffix without clobbering existing _outer benchmarks."""
    if tag:
        clean = re.sub(r"[^A-Za-z0-9_\-]+", "_", tag.strip()).strip("_")
        return f"_{clean}" if clean else ""
    if has_micro:
        return "_micro3d"
    has_scaling = any(m != "const" for m in env_models)
    if has_scaling:
        return "_scaling_outer" if outer_only else "_scaling"
    return "_outer" if outer_only else ""


def parse_args():
    p = argparse.ArgumentParser(
        description=(
            "Benchmark centralized bloch_solver.py (Modes 0-4), including constant Gamma_env "
            "and swept-bath outer-excursion scaling laws (3D nu^-1/2, quasi-2D nu^-1/3 + dynamic soft gap)."
        )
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
        "--gamma-env",
        type=str,
        nargs="+",
        default=["0.0", "0.15", "0.30"],
        help=(
            "Reference outer-excursion reset rates Gamma_ref [MHz] anchored at --nu-ref-khz "
            "for Mode 4 periodic runs (default: 0.0 0.15 0.30)."
        ),
    )
    p.add_argument(
        "--env-models",
        type=str,
        nargs="+",
        default=["const"],
        help=(
            "Periodic outer-excursion scaling models to compare (default: const). "
            "Choices: const, swept3d, swept2d, swept3d_nogap, swept2d_nogap "
            "(supports spaces, commas, or '+' for qsub -v, e.g. const+swept3d+swept2d)."
        ),
    )
    p.add_argument(
        "--nu-ref-khz",
        type=float,
        default=432.876,
        help="Anchor bias frequency nu_ref [kHz] where Gamma_eff(nu_ref) = Gamma_ref (default: 432.876).",
    )
    p.add_argument(
        "--no-gap-mod",
        action="store_true",
        help="Disable dynamic soft-gap modulation f_gap(nu)/f_gap(nu_ref) on swept3d/swept2d models.",
    )
    p.add_argument(
        "--alpha-cross",
        type=str,
        nargs="+",
        default=[],
        help=(
            "Dimensionless microscopic 3D swept-bath prefactors alpha_cross to evaluate directly "
            "inside bloch_solver.py Mode 4 (e.g. 0.0019+0.0038+0.0057)."
        ),
    )
    p.add_argument(
        "--tan-s0-max-ppm",
        type=float,
        default=None,
        help=(
            "Optional plateau tan_S0_max [ppm] for normalizing f_gap(nu) = tan_S0(nu)/tan_S0_max "
            "in --alpha-cross runs (auto-loads tan_S0_results from Params/<Mat>.toml or anchors 432.9 kHz -> 0.60)."
        ),
    )
    p.add_argument(
        "--skip-clamp",
        action="store_true",
        help="Skip the non-inverting valley-clamp (mode=3) check when computing fresh.",
    )
    p.add_argument(
        "--outer-only",
        action="store_true",
        help=(
            "Restrict constant Gamma_env strictly to the high-energy outer excursion (E > E0), "
            "keeping low-energy valley relaxation (E < E0) purely STM. "
            "(Swept-bath models are always outer-only.)"
        ),
    )
    p.add_argument(
        "--skip-periodic",
        action="store_true",
        help="Skip Mode 4 (Periodic Oscillating-Sweep) runs when computing fresh.",
    )
    p.add_argument(
        "--reuse-baselines",
        action="store_true",
        help=(
            "Reuse cached Hybrid, PureCN, DblHyp (and g=0 periodic) columns from an existing "
            "Solver_Benchmark_<volt>[_outer].csv if row-aligned, saving ~50-60%% runtime."
        ),
    )
    p.add_argument(
        "--tag",
        default=None,
        help="Optional custom output filename suffix (e.g. --tag scaling_test -> Solver_Benchmark_<volt>_scaling_test.csv).",
    )
    p.add_argument(
        "--from-csv",
        action="store_true",
        help="Load existing Solver_Benchmark_<volt>[suffix].csv and regenerate tables and plots immediately.",
    )
    return p.parse_args()


# =====================================
# 3. EMPIRICAL DYNAMIC GAP SCHEDULE
# =====================================
def compute_empirical_gap_schedule(nu, power, y_S_ref, nu_ref_khz: float):
    """Computes low-power (P <= -60 dBm) empirical tan_S0(nu) and normalized f_gap(nu)/f_gap(nu_ref)."""
    uniq_nu = np.sort(np.unique(nu))
    raw_tan_s0 = {}
    measured_nus, measured_vals = [], []
    for fnu in uniq_nu:
        m_lo = np.isclose(nu, fnu) & (power <= -60.0)
        if np.any(m_lo):
            val = max(float(np.median(y_S_ref[m_lo])), 0.0)
            raw_tan_s0[float(fnu)] = val
            measured_nus.append(float(fnu))
            measured_vals.append(val)

    tan_s0_emp = {}
    if len(measured_nus) >= 2:
        log_m_nu = np.log10(np.asarray(measured_nus, dtype=np.float64))
        m_vals = np.asarray(measured_vals, dtype=np.float64)
        for fnu in uniq_nu:
            ff = float(fnu)
            if ff in raw_tan_s0:
                tan_s0_emp[ff] = raw_tan_s0[ff]
            else:
                tan_s0_emp[ff] = float(np.interp(np.log10(ff), log_m_nu, m_vals))
    elif len(measured_nus) == 1:
        for fnu in uniq_nu:
            tan_s0_emp[float(fnu)] = measured_vals[0]
    else:
        for fnu in uniq_nu:
            tan_s0_emp[float(fnu)] = 0.0

    nu_ref_target = float(nu_ref_khz) * 1e3
    fnu_ref = float(uniq_nu[np.argmin(np.abs(uniq_nu - nu_ref_target))])
    if abs(fnu_ref - nu_ref_target) / max(nu_ref_target, 1.0) > 0.15:
        print(
            f"[WARN] Requested --nu-ref-khz={nu_ref_khz:.3f} kHz is >15% from nearest measured "
            f"nu={fnu_ref*1e-3:.3f} kHz; anchoring dynamic gap ratio at {fnu_ref*1e-3:.3f} kHz.",
            flush=True,
        )

    t0_ref = tan_s0_emp.get(fnu_ref, 0.0)
    gap_ratio = {}
    if t0_ref <= 1e-12:
        print(
            f"[WARN] Empirical low-power tan_S0 at nu_ref={fnu_ref*1e-3:.1f} kHz is <= 0; "
            "falling back to gap_ratio(nu) = 1.0.",
            flush=True,
        )
        for fnu in uniq_nu:
            gap_ratio[float(fnu)] = 1.0
    else:
        for fnu in uniq_nu:
            ff = float(fnu)
            gap_ratio[ff] = max(tan_s0_emp[ff] / t0_ref, 0.0)

    return uniq_nu, fnu_ref, tan_s0_emp, gap_ratio


def eval_effective_gamma_mhz(model_name: str, g_ref_mhz: float, fnu_hz: float, nu_ref_hz: float, gap_ratio_val: float) -> float:
    """Computes effective outer-excursion reset rate Gamma_eff(nu) [MHz] for a given scaling model."""
    if g_ref_mhz <= 0.0:
        return 0.0
    mdef = ENV_MODEL_DEFS[model_name]
    g_eff = g_ref_mhz * ((fnu_hz / nu_ref_hz) ** mdef["nu_exp"])
    if mdef["use_gap"]:
        g_eff *= gap_ratio_val
    return float(max(g_eff, 0.0))


def print_gap_and_rate_schedule(uniq_nu, fnu_ref, tan_s0_emp, gap_ratio, env_models, gamma_list):
    """Prints the effective Gamma_eff(nu) [MHz] and outer reset R_env ~ Gamma_eff * T_half schedule."""
    nz_gammas = [g for g in gamma_list if g > 0.0]
    if not nz_gammas or not any(m != "const" for m in env_models):
        return
    g_show = nz_gammas[0]
    print(
        f"\n=== EFFECTIVE GAMMA_ENV(nu) SCHEDULE (anchored at nu_ref={fnu_ref*1e-3:.1f} kHz, "
        f"shown for Gamma_ref={g_show:g} MHz) ===",
        flush=True,
    )
    m_hdrs = " | ".join(f"{(ENV_MODEL_DEFS[m]['outer_short'] + ' G/R'):>11s}" for m in env_models)
    hdr = f"  {'nu (kHz)':>9s} | {'tan_S0(ppm)':>11s} | {'gap_ratio':>9s} | {m_hdrs}"
    print(hdr, flush=True)
    print("  " + "-" * (len(hdr) - 2), flush=True)
    for fnu in uniq_nu:
        ff = float(fnu)
        t_half_us = 0.5e6 / ff
        gr = gap_ratio[ff]
        cells = []
        for m in env_models:
            g_eff = eval_effective_gamma_mhz(m, g_show, ff, fnu_ref, gr)
            r_eff = g_eff * t_half_us
            cells.append(f"{g_eff:5.3f}/{r_eff:5.2f}")
        print(f"  {ff*1e-3:9.2f} | {tan_s0_emp[ff]*1e6:11.3f} | {gr:9.3f} | " + " | ".join(cells), flush=True)


# =====================================
# 4. POWER-TIER SELECTION & REPORTING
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


def make_periodic_run_key(model: str, g_mhz: float, is_outer: bool) -> str:
    """Builds canonical CSV column suffix after 'y_tau_periodic_'."""
    gtag = format_gamma_key(g_mhz)
    if model == "const":
        return f"out_{gtag}" if is_outer else gtag
    return f"out_{model}_{gtag}" if is_outer else f"{model}_{gtag}"


def detect_periodic_columns(df_res):
    """Discovers periodic columns (const full/outer + swept scaling laws) in Solver_Benchmark CSV."""
    specs = []
    model_names_sorted = sorted([m for m in ENV_MODEL_DEFS if m != "const"], key=len, reverse=True)

    for col in df_res.columns:
        if not col.startswith("y_tau_periodic_"):
            continue
        rest = col[len("y_tau_periodic_"):]
        is_outer = rest.startswith("out_")
        rem = rest[4:] if is_outer else rest

        model = "const"
        for mname in model_names_sorted:
            if rem.startswith(f"{mname}_"):
                model = mname
                rem = rem[len(mname) + 1:]
                break

        is_alpha = rem.startswith("a")
        val_str = rem[1:].replace("p", ".").replace("m", "-") if (rem.startswith("g") or is_alpha) else rem
        try:
            g_mhz = float(val_str)
        except ValueError:
            g_mhz = 0.0

        mdef = ENV_MODEL_DEFS[model]
        pfx = mdef["outer_short"] if is_outer else mdef["short"]

        if model == "micro3d" or is_alpha:
            short_label = f"{pfx}({g_mhz:.4g})"
            plot_label = rf"Micro-3D ($\alpha_{{\mathrm{{cross}}}}={g_mhz:.4g}$)"
            table_tag = f"  [u3D a={g_mhz:.3g}-Dbl]"
        elif model == "const":
            short_label = f"{pfx}({g_mhz:g}M)"
            scope_lbl = " outer" if (is_outer and g_mhz > 0.0) else ""
            plot_label = rf"Per{scope_lbl} ($\Gamma_{{\mathrm{{env}}}}={g_mhz:g}$ MHz)"
            table_tag = f"  [pOut g={g_mhz:g}-Dbl]" if is_outer else f"  [per g={g_mhz:g}-Dbl]"
        else:
            short_label = f"{pfx}({g_mhz:g}M)"
            plot_label = rf"{mdef['desc']} ($\Gamma_{{\mathrm{{ref}}}}={g_mhz:g}$ MHz)"
            table_tag = f"  [{pfx} g={g_mhz:g}-Dbl]"

        specs.append({
            "g_mhz": g_mhz,
            "model": model,
            "order": mdef["order"],
            "is_outer": is_outer,
            "key": rest,
            "col_tau": col,
            "col_s": f"y_S_periodic_{rest}",
            "short_label": short_label,
            "plot_label": plot_label,
            "table_tag": table_tag,
        })

    return sorted(specs, key=lambda x: (1 if x["model"] == "micro3d" else 0, x["g_mhz"], x["order"], x["is_outer"]))


def print_power_tables(df_res, tiers, v_bias, sweep_cut, has_clamp, periodic_specs):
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
        for sp in periodic_specs:
            y_per = df_res[sp["col_tau"]].to_numpy()
            tag = sp["table_tag"]
            for w_name, w_mask in [("ALL nu", t_mask), ("TAU cut", t_mask & tau_mask), ("nu>=10k", t_mask & high_nu_mask)]:
                mp_d = compute_metrics(y_per, y_hyp1, w_mask)
                if mp_d is not None:
                    print(
                        f"{tag:<22s} | {w_name:<8s} | {mp_d['n']:>4d} | "
                        f"{'--':<18s} | {mp_d['rms']:.4f} / {mp_d['max_abs']:.4f}   | "
                        f"{mp_d['min']:+8.4f} .. {mp_d['max']:+8.4f}   | {mp_d['pt_rel']:6.2f}%",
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


def print_periodic_diagnostics(df_res, tan_bg, periodic_specs):
    """Prints model-free -11 dBm y_tau bounds, violation scorecard, and high-nu y_S / tan_S0 tables."""
    if not periodic_specs:
        return

    power = df_res["power"].to_numpy()
    nu = df_res["bias_frequency"].to_numpy()
    y_exp = df_res["y_exp"].to_numpy()
    y_pure = df_res["y_tau_pure_cn"].to_numpy()
    y_dbl = df_res["y_tau_dbl_hyp_1x"].to_numpy()
    yS_dbl = df_res["y_S_dbl_hyp_1x"].to_numpy()

    uniq_nu = np.sort(np.unique(nu))
    tan_s0_emp = {}
    for fnu in uniq_nu:
        m_lo = np.isclose(nu, fnu) & (power <= -60.0)
        if np.any(m_lo):
            tan_s0_emp[float(fnu)] = max(float(np.median(yS_dbl[m_lo])), 0.0)

    col_w = max(11, max(len(sp["short_label"]) for sp in periodic_specs))

    hi_pwrs = np.unique(power[(power >= -15.5) & (power <= -10.5)])
    if len(hi_pwrs) > 0:
        p_hi = float(hi_pwrs[-1])
        m_hi = np.isclose(power, p_hi)
        per_hdrs = " | ".join(f"{sp['short_label']:>{col_w}s}" for sp in periodic_specs)
        print(f"\n=== PERIODIC MODEL-FREE BOUNDS AT P = {p_hi:.1f} dBm [ppm] ===", flush=True)
        print(
            f"  {'nu (Hz)':>9s} | {'y_exp-bg':>8s} | {'Allowed y_tau':>15s} | "
            f"{'PureCN':>6s} | {'DblHyp':>6s} | {per_hdrs} | Flag",
            flush=True,
        )
        print("  " + "-" * (68 + (col_w + 3) * len(periodic_specs)), flush=True)

        stats = {
            sp["short_label"]: {"n_hi": 0, "n_lo": 0, "max_hi_exc": 0.0, "max_lo_def": 0.0}
            for sp in periodic_specs
        }
        dbl_stats = {"n_hi": 0, "n_lo": 0, "max_hi_exc": 0.0, "max_lo_def": 0.0}

        for fnu in uniq_nu:
            m = m_hi & np.isclose(nu, fnu)
            if not np.any(m):
                continue
            idx = int(np.where(m)[0][0])
            tot_exc = (y_exp[idx] - tan_bg) * 1e6
            t0_ppm = tan_s0_emp.get(float(fnu), 0.0) * 1e6
            lo_b = max(tot_exc - t0_ppm, 0.0)
            hi_b = max(tot_exc, 0.0)
            lp = y_pure[idx] * 1e6
            ld = y_dbl[idx] * 1e6

            if ld > hi_b:
                dbl_stats["max_hi_exc"] = max(dbl_stats["max_hi_exc"], ld - hi_b)
                if ld > hi_b + 0.05:
                    dbl_stats["n_hi"] += 1
            if ld < lo_b:
                dbl_stats["max_lo_def"] = max(dbl_stats["max_lo_def"], lo_b - ld)
                if ld < lo_b - 0.05:
                    dbl_stats["n_lo"] += 1

            pvals = [df_res[sp["col_tau"]].to_numpy()[idx] * 1e6 for sp in periodic_specs]
            p_str = " | ".join(f"{v:{col_w}.2f}" for v in pvals)

            flags = []
            if ld > hi_b + 0.05:
                flags.append("Dbl>MAX")
            for sp, pv in zip(periodic_specs, pvals):
                st = stats[sp["short_label"]]
                if pv > hi_b:
                    st["max_hi_exc"] = max(st["max_hi_exc"], pv - hi_b)
                    if pv > hi_b + 0.05:
                        st["n_hi"] += 1
                if pv < lo_b:
                    st["max_lo_def"] = max(st["max_lo_def"], lo_b - pv)
                    if pv < lo_b - 0.05:
                        st["n_lo"] += 1
            if pvals[0] < lo_b - 0.05:
                flags.append(f"{periodic_specs[0]['short_label']}<MIN")

            print(
                f"  {fnu:9.1f} | {tot_exc:8.2f} | [{lo_b:5.2f}, {hi_b:5.2f}] | "
                f"{lp:6.2f} | {ld:6.2f} | {p_str} | {' '.join(flags)}",
                flush=True,
            )

        print(f"\n=== SCALING-LAW BOUND SCORECARD AT P = {p_hi:.1f} dBm (tol = 0.05 ppm) ===", flush=True)
        print(f"  {'Model':<18s} | {'Viol >MAX':>9s} | {'Max >MAX (ppm)':>14s} | {'Viol <MIN':>9s} | {'Max <MIN (ppm)':>14s}", flush=True)
        print("  " + "-" * 74, flush=True)
        print(
            f"  {'DblHyp':<18s} | {dbl_stats['n_hi']:9d} | {dbl_stats['max_hi_exc']:14.3f} | "
            f"{dbl_stats['n_lo']:9d} | {dbl_stats['max_lo_def']:14.3f}",
            flush=True,
        )
        for sp in periodic_specs:
            lbl = sp["short_label"]
            st = stats[lbl]
            print(
                f"  {lbl:<18s} | {st['n_hi']:9d} | {st['max_hi_exc']:14.3f} | "
                f"{st['n_lo']:9d} | {st['max_lo_def']:14.3f}",
                flush=True,
            )

    target_nus = [187382.0, 432876.0, 1000000.0]
    target_pwrs = [-35.0, -27.0, -21.0, -15.0, -11.0]
    per_hdrs = " | ".join(f"{sp['short_label']:>{col_w}s}" for sp in periodic_specs)
    print("\n=== HIGH-FREQUENCY RECOVERED y_S / tan_S0_emp ACROSS SOLVER MODES ===", flush=True)
    for tnu in target_nus:
        fnu = float(uniq_nu[np.argmin(np.abs(uniq_nu - tnu))])
        if abs(fnu - tnu) / tnu > 0.15:
            continue
        t0 = tan_s0_emp.get(fnu, 0.0)
        if t0 <= 1e-9:
            continue
        print(f"  [nu = {fnu*1e-3:6.1f} kHz | empirical tan_S0 = {t0*1e6:.2f} ppm]", flush=True)
        print(f"    {'P (dBm)':>7s} | {'n_ph':>9s} | {'PureCN':>7s} | {'DblHyp':>7s} | {per_hdrs}", flush=True)
        series_by_spec = {sp["short_label"]: [] for sp in periodic_specs}
        for tp in target_pwrs:
            m = np.isclose(nu, fnu) & np.isclose(power, tp, atol=0.5)
            if not np.any(m):
                continue
            idx = int(np.where(m)[0][0])
            nph_v = float(df_res["n_ph"].to_numpy()[idx])
            r_pure = float(df_res["y_S_pure_cn"].to_numpy()[idx]) / t0
            r_dbl = float(df_res["y_S_dbl_hyp_1x"].to_numpy()[idx]) / t0
            r_pers = [float(df_res[sp["col_s"]].to_numpy()[idx]) / t0 for sp in periodic_specs]
            for sp, rv in zip(periodic_specs, r_pers):
                series_by_spec[sp["short_label"]].append(rv)
            p_str = " | ".join(f"{rv:{col_w}.3f}" for rv in r_pers)
            print(f"    {power[idx]:7.1f} | {nph_v:9.2e} | {r_pure:7.3f} | {r_dbl:7.3f} | {p_str}", flush=True)

        upsteps = []
        for sp in periodic_specs:
            arr = np.asarray(series_by_spec[sp["short_label"]], dtype=np.float64)
            max_up = float(np.max(np.diff(arr))) if len(arr) >= 2 else 0.0
            upsteps.append(f"{max(max_up, 0.0):{col_w}.3f}")
        print(f"    {'max_up':>7s} | {'(shelf)':>9s} | {'--':>7s} | {'--':>7s} | " + " | ".join(upsteps), flush=True)


def generate_tiered_plots(
    df_res, tiers, cfg, volt_tag, param_label, v_bias, E_mean, sweep_cut, tan_bg, periodic_specs, plots_dir,
    file_suffix="",
):
    power = df_res["power"].to_numpy()
    nu = df_res["bias_frequency"].to_numpy()
    n_ph = df_res["n_ph"].to_numpy()
    Eb = df_res["dE_dt"].to_numpy()
    y_exp = df_res["y_exp"].to_numpy()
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
    tiers_plot = plots_dir / f"Solver_Benchmark_PowerTiers_{volt_tag}{file_suffix}.png"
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
    rms_per0 = []
    per0_spec = periodic_specs[0] if periodic_specs else None
    y_per0 = df_res[per0_spec["col_tau"]].to_numpy() if per0_spec else None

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
        if y_per0 is not None:
            mper = compute_metrics(y_per0, y_hyp, pm)
            rms_per0.append(mper["rms"] if mper else np.nan)

    for tier, tc in zip(tiers, tier_colors):
        ax2.axvspan(tier["lo"], tier["hi"], color=tc, alpha=0.07)

    ax2.plot(all_tier_pwrs, max_all, "-o", color="#d62728", lw=2.0, ms=4, label="DblHyp - Hyb: Max |d| (ALL nu)")
    ax2.plot(all_tier_pwrs, rms_all, "--s", color="#d62728", lw=1.6, ms=4, alpha=0.85, label="DblHyp - Hyb: RMS (ALL nu)")
    ax2.plot(all_tier_pwrs, max_tau, "-^", color="#1f77b4", lw=2.0, ms=4, label="DblHyp - Hyb: Max |d| (TAU cut)")
    ax2.plot(all_tier_pwrs, rms_tau, "--v", color="#1f77b4", lw=1.6, ms=4, alpha=0.85, label="DblHyp - Hyb: RMS (TAU cut)")
    ax2.plot(all_tier_pwrs, rms_pure, ":d", color="dimgray", lw=1.6, ms=3.5, label="PureCN - Hyb: RMS (ALL nu)")
    if y_per0 is not None and per0_spec is not None:
        ax2.plot(all_tier_pwrs, rms_per0, "-p", color="#2ca02c", lw=2.0, ms=4.5, label=f"{per0_spec['short_label']} - DblHyp: RMS (ALL)")

    ax2.set_yscale("log")
    ax2.set_xlabel("Drive Power (dBm)", fontsize=12)
    ax2.set_ylabel(r"$|\Delta y_\tau|$ ($\times 10^6$)", fontsize=12)
    ax2.set_title("Solver Discrepancy Across Full Drive-Power Gamut", fontsize=13)
    ax2.legend(fontsize=8.5, loc="upper left")
    ax2.grid(True, which="both", alpha=0.25)

    fig2.suptitle(
        f"Drive-Power Discrepancy Profile — {cfg['resonator']} {volt_tag} ({param_label})",
        fontsize=14,
        fontweight="bold",
    )
    plt.tight_layout()
    profile_plot = plots_dir / f"Solver_Benchmark_PowerProfile_{volt_tag}{file_suffix}.png"
    plt.savefig(profile_plot, dpi=300, bbox_inches="tight")
    plt.close(fig2)

    # FIGURE 3: Periodic Oscillating-Sweep & Scaling-Law Diagnostic
    periodic_plot = None
    if periodic_specs:
        uniq_nu = np.sort(np.unique(nu))
        tan_s0_emp = {}
        for fnu in uniq_nu:
            m_lo = np.isclose(nu, fnu) & (power <= -60.0)
            if np.any(m_lo):
                tan_s0_emp[float(fnu)] = max(float(np.median(yS_hyp[m_lo])), 0.0)

        has_scaling = any(sp["model"] != "const" for sp in periodic_specs)
        f_1m = float(uniq_nu[np.argmin(np.abs(uniq_nu - 1.0e6))])
        has_1m = abs(f_1m - 1.0e6) / 1.0e6 < 0.15 and tan_s0_emp.get(f_1m, 0.0) > 1e-9

        if has_scaling and has_1m:
            fig3, (ax_b, ax_s1, ax_s2) = plt.subplots(1, 3, figsize=(21, 6.2))
            s_panels = [(ax_s1, 432876.0), (ax_s2, 1.0e6)]
        else:
            fig3, (ax_b, ax_s1) = plt.subplots(1, 2, figsize=(16, 6.2))
            s_panels = [(ax_s1, 432876.0)]

        hi_pwrs = np.unique(power[(power >= -15.5) & (power <= -10.5)])
        p_hi = float(hi_pwrs[-1]) if len(hi_pwrs) > 0 else float(np.max(power))
        m_hi = np.isclose(power, p_hi)
        ord_hi = np.argsort(nu[m_hi])
        nu_hi = nu[m_hi][ord_hi]
        tot_exc = (y_exp[m_hi][ord_hi] - tan_bg) * 1e6
        t0_arr = np.array([tan_s0_emp.get(float(fn), 0.0) * 1e6 for fn in nu_hi])
        lo_b = np.maximum(tot_exc - t0_arr, 0.0)
        hi_b = np.maximum(tot_exc, 0.0)

        ax_b.fill_between(
            nu_hi * 1e-3, lo_b, hi_b, color="#d9ead3", alpha=0.75,
            label=r"Allowed $y_\tau$ band [$y_{\mathrm{exp}}-\tan_{\mathrm{bg}}-\tan_{S0}$, $y_{\mathrm{exp}}-\tan_{\mathrm{bg}}$]",
        )
        ax_b.plot(nu_hi * 1e-3, hi_b, "k-", lw=1.6, alpha=0.85, label=r"Upper bound ($y_S = 0$)")
        ax_b.plot(nu_hi * 1e-3, lo_b, "k:", lw=1.1, alpha=0.7)
        ax_b.plot(nu_hi * 1e-3, y_pure[m_hi][ord_hi] * 1e6, "--^", color="#7f7f7f", lw=1.4, ms=4, label="PureCN (single crossing)")
        ax_b.plot(nu_hi * 1e-3, y_hyp[m_hi][ord_hi] * 1e6, "-o", color="#d62728", lw=2.0, ms=4.8, label="DblHyp (1 ramp)")

        per_palette = ["#1f77b4", "#ff7f0e", "#2ca02c", "#9467bd", "#8c564b", "#17becf", "#e377c2"]
        model_ls = {
            "const": "-",
            "swept3d": "--",
            "swept2d": "-.",
            "swept3d_nogap": ":",
            "swept2d_nogap": (0, (3, 1, 1, 1)),
            "micro3d": "-",
        }
        model_mk = {
            "const": "D",
            "swept3d": "s",
            "swept2d": "P",
            "swept3d_nogap": "v",
            "swept2d_nogap": "*",
            "micro3d": "h",
        }

        for idx, sp in enumerate(periodic_specs):
            c = per_palette[idx % len(per_palette)]
            ls = model_ls.get(sp["model"], "-")
            mk = model_mk.get(sp["model"], "o")
            y_p = df_res[sp["col_tau"]].to_numpy()[m_hi][ord_hi] * 1e6
            ax_b.plot(nu_hi * 1e-3, y_p, linestyle=ls, marker=mk, color=c, lw=1.9, ms=4.6, label=sp["plot_label"])

        ax_b.set_xscale("log")
        ax_b.set_xlabel(r"Bias Frequency $\nu$ (kHz)", fontsize=12)
        ax_b.set_ylabel(r"$\tau$-TLS Loss $y_\tau$ (ppm)", fontsize=12)
        ax_b.set_title(f"{volt_tag} at P = {p_hi:.0f} dBm: Models vs. Model-Free Data Bounds", fontsize=12.5, fontweight="bold")
        ax_b.grid(True, which="both", alpha=0.25)
        ax_b.legend(fontsize=7.6, loc="upper left", framealpha=0.92)

        for ax_s, target_nu in s_panels:
            f_ref = float(uniq_nu[np.argmin(np.abs(uniq_nu - target_nu))])
            t0_ref = tan_s0_emp.get(f_ref, 0.0)
            m_f = np.isclose(nu, f_ref) & (power >= -35.5) & (power <= -10.5)
            if t0_ref > 1e-9 and np.any(m_f):
                ord_p = np.argsort(power[m_f])
                p_x = power[m_f][ord_p]
                ax_s.plot(p_x, df_res["y_S_pure_cn"].to_numpy()[m_f][ord_p] / t0_ref, "--^", color="#7f7f7f", lw=1.4, ms=4.2, label="PureCN")
                ax_s.plot(p_x, yS_hyp[m_f][ord_p] / t0_ref, "-o", color="#d62728", lw=2.0, ms=4.8, label="DblHyp (1 ramp)")
                for idx, sp in enumerate(periodic_specs):
                    c = per_palette[idx % len(per_palette)]
                    ls = model_ls.get(sp["model"], "-")
                    mk = model_mk.get(sp["model"], "o")
                    r_p = df_res[sp["col_s"]].to_numpy()[m_f][ord_p] / t0_ref
                    ax_s.plot(p_x, r_p, linestyle=ls, marker=mk, color=c, lw=1.9, ms=4.6, label=sp["plot_label"])

                ax_s.axhline(1.0, color="k", ls=":", lw=1.0, alpha=0.6)
                ax_s.axhline(0.0, color="k", ls="--", lw=0.9, alpha=0.5)
                ax_s.set_xlabel("Drive Power $P$ (dBm)", fontsize=12)
                ax_s.set_ylabel(r"Recovered $y_S / \tan_{S0,\mathrm{emp}}$", fontsize=12)
                ax_s.set_title(
                    rf"{volt_tag} at $\nu = {f_ref*1e-3:.1f}$ kHz ($\tan_{{S0}} = {t0_ref*1e6:.2f}$ ppm)",
                    fontsize=12.5,
                    fontweight="bold",
                )
                ax_s.set_ylim(-0.05, 1.12)
                ax_s.grid(True, alpha=0.25)
                ax_s.legend(fontsize=7.8, loc="lower left", framealpha=0.92)

        if has_scaling:
            scope_tag = " [Scaling-Law Comparison: const vs 3D vs 2D]"
        elif any(sp["is_outer"] for sp in periodic_specs):
            scope_tag = " [Outer-Only Gamma_env]"
        else:
            scope_tag = ""
        fig3.suptitle(
            f"Periodic Oscillating-Sweep Check (Mode 4{scope_tag}) — {cfg['resonator']} {volt_tag} ({param_label})",
            fontsize=14,
            fontweight="bold",
            y=0.99,
        )
        plt.tight_layout()
        periodic_plot = plots_dir / f"Solver_Benchmark_Periodic_{volt_tag}{file_suffix}.png"
        plt.savefig(periodic_plot, dpi=300, bbox_inches="tight")
        plt.close(fig3)

    return tiers_plot, profile_plot, periodic_plot


# =====================================
# 5. BASELINE CACHE HELPER
# =====================================
def try_load_cached_baselines(comp_dir: Path, volt_tag: str, power, nu, n_ph, tan0: float):
    """Loads row-aligned baseline unit curves (hybrid, pure_cn, dbl_hyp_1x, clamp, g=0) if available."""
    candidates = [
        comp_dir / f"Solver_Benchmark_{volt_tag}_outer.csv",
        comp_dir / f"Solver_Benchmark_{volt_tag}.csv",
    ]
    for path in candidates:
        if not path.exists():
            continue
        try:
            dfc = pd.read_csv(path)
            dfc.columns = dfc.columns.str.strip()
        except Exception:
            continue
        if len(dfc) != len(power):
            continue
        if not (
            np.allclose(dfc["power"].to_numpy(), power, rtol=1e-6, atol=1e-9)
            and np.allclose(dfc["bias_frequency"].to_numpy(), nu, rtol=1e-6, atol=1e-9)
            and np.allclose(dfc["n_ph"].to_numpy(), n_ph, rtol=1e-5, atol=1e-12)
        ):
            continue
        cached = {}
        for col in dfc.columns:
            if col.startswith("y_tau_"):
                key = col[len("y_tau_"):]
                cached[key] = dfc[col].to_numpy(dtype=np.float64) / tan0
        if all(k in cached for k in ("hybrid", "pure_cn", "dbl_hyp_1x")):
            return path, cached
    return None, {}


# =====================================
# 6. MAIN EXECUTION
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
            "use --params-from Joint_3V_5V (or Hybrid_3V_5V) to load multi-voltage fit parameters."
        )

    volt_tag = cfg["volt_tag"]
    param_source = args.params_from or volt_tag
    v_bias = float(cfg["V_bias"])
    f0_ghz = resolve_f0_ghz(cfg, args.f0_ghz)
    E0_rad_ns = 2.0 * np.pi * f0_ghz

    env_models = parse_env_models(args.env_models, no_gap_mod=args.no_gap_mod)
    alpha_list = [] if args.skip_periodic else parse_alpha_list(args.alpha_cross)
    file_suffix = resolve_file_suffix(env_models, args.outer_only, args.tag, has_micro=len(alpha_list) > 0)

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

    comp_dir = Path(cfg["comp_dir"])
    plots_dir = comp_dir / "Plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    csv_out = comp_dir / f"Solver_Benchmark_{volt_tag}{file_suffix}.csv"

    print(
        f"=== BLOCH SOLVER BENCHMARK: {cfg['material']} / {cfg['resonator']} / {volt_tag} "
        f"({cfg['pass_tag']} | {cfg['spatial_mode']}) ===",
        flush=True,
    )
    print(
        f"Params [{param_source} | {cfg['pass_tag']}]: p_tau={p_tau_D:.3f} D, G1={g1_ghz*1e3:.4f} MHz, "
        f"tan0={tan0*1e6:.3f} ppm, tan_bg={tan_bg*1e6:.3f} ppm",
        flush=True,
    )

    if args.from_csv:
        if not csv_out.exists():
            raise FileNotFoundError(f"--from-csv requested, but {csv_out} does not exist.")
        df_res = pd.read_csv(csv_out)
        df_res.columns = df_res.columns.str.strip()
        has_clamp = "y_tau_dbl_hyp_clamp" in df_res.columns
        periodic_specs = detect_periodic_columns(df_res)
        print(
            f"Loaded cached benchmark results from: {csv_out} "
            f"(N={len(df_res)} pts, has_clamp={has_clamp}, periodic_modes={len(periodic_specs)})",
            flush=True,
        )
    else:
        nn_val = float(cfg["solver"]["nn_cutoff"])
        sqrt_nn = float(np.sqrt(nn_val))
        n_quad = int(cfg["solver"]["n_quad"])
        n_graz = int(cfg["solver"].get("n_graz", 16))
        quad = build_quadrature(n_quad, n_graz=n_graz, n_pos=16)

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
        n_pts = len(n_ph)

        gamma_list = [] if args.skip_periodic else parse_gamma_list(args.gamma_env)

        print(
            f"Dataset: N={n_pts} pts | f0={f0_ghz:.6f} GHz | Spatial nodes={len(spatial['r_ac'])} | "
            f"N_quad={n_quad} (+{n_graz} grazing, +16 pos) | Chunks={args.chunks} | "
            f"Periodic models={env_models} | gamma_ref={gamma_list} MHz @ {args.nu_ref_khz:g} kHz "
            f"(outer_only={args.outer_only})",
            flush=True,
        )

        cached_curves = {}
        if args.reuse_baselines:
            cpath, cached_curves = try_load_cached_baselines(comp_dir, volt_tag, power, nu, n_ph, tan0)
            if cpath is not None:
                print(
                    f"[CACHE] Reusing row-aligned baselines from {cpath.name}: {sorted(cached_curves.keys())}",
                    flush=True,
                )
            else:
                print("[CACHE] No row-aligned baseline CSV found; computing all baselines fresh.", flush=True)

        # Stage A: Baseline single-pass / DblHyp runs (Modes 0-3)
        baseline_runs = [
            ("hybrid", 0, 1.0, "Hybrid (legacy)"),
            ("pure_cn", 1, 1.0, "Pure-CN (geom + Sz)"),
            ("dbl_hyp_1x", 2, 1.0, "Domain-Split DblHyp (1x)"),
        ]
        if not args.skip_clamp:
            baseline_runs.append(("dbl_hyp_clamp", 3, 1.0, "Domain-Split DblHyp (clamp)"))

        # Stage B: Periodic runs (Mode 4: constant + swept-bath scaling models)
        # Note: g_mhz == 0.0 is identical across all scaling models -> run at most once!
        periodic_runs = []
        has_zero_g = any(abs(g) < 1e-12 for g in gamma_list)
        if has_zero_g:
            is_out_0 = args.outer_only or any(m != "const" for m in env_models)
            rk0 = make_periodic_run_key("const", 0.0, is_out_0)
            scope0 = "Outer" if is_out_0 else "Full"
            periodic_runs.append((f"periodic_{rk0}", "const", 0.0, is_out_0, f"Periodic CN [{scope0}] (g_env=0 MHz)"))

        for g_mhz in [g for g in gamma_list if g > 0.0]:
            for model in env_models:
                # Swept-bath cross-relaxation is strictly an outer-excursion (E > E0) mechanism
                is_out = True if model != "const" else args.outer_only
                rk = make_periodic_run_key(model, g_mhz, is_out)
                if model == "const":
                    scope = "Outer" if is_out else "Full"
                    lbl = f"Periodic CN [{scope}] (g_env={g_mhz:g} MHz)"
                else:
                    lbl = f"Periodic CN [{ENV_MODEL_DEFS[model]['desc']}] (g_ref={g_mhz:g} MHz)"
                periodic_runs.append((f"periodic_{rk}", model, g_mhz, is_out, lbl))

        for a_val in alpha_list:
            atag = format_alpha_key(a_val)
            lbl = f"Periodic CN [Micro-3D swept+gap] (alpha={a_val:.5g})"
            periodic_runs.append((f"periodic_out_micro3d_{atag}", "micro3d", a_val, True, lbl))

        def run_mode03_slice(m_id, sc, eb_s, eac_s):
            return eval_unit_loss_curve_mode(
                m_id, p_tau_D, g1_ghz, E0_rad_ns, eb_s, eac_s,
                quad["x_u_base"], quad["w_u_base"], quad["x_g_base"], quad["w_g_base"],
                quad["u_w"], quad["y_w"], quad["y_n"], quad["sin_u"], quad["cos_u"], quad["sin2_u"],
                nn_val, sqrt_nn, RABI_COEFF, V_COEFF,
                spatial["r_ac"], spatial["r_dc"], spatial["w_r"],
                step_scale=sc,
            )

        def run_mode4_slice(g_env_mhz, is_out, eb_s, eac_s, nu_s, alpha_c=0.0, f_gap_s=None):
            return eval_unit_loss_curve_periodic(
                p_tau_D, g1_ghz, E0_rad_ns, eb_s, eac_s, nu_s,
                quad["x_u_base"], quad["w_u_base"], quad["x_g_base"], quad["w_g_base"],
                quad["f_n"], quad["f_w"], quad["y_w"], quad["y_n"],
                nn_val, RABI_COEFF, V_COEFF,
                spatial["r_ac"], spatial["r_dc"], spatial["w_r"],
                gamma_env_ghz=float(g_env_mhz) * 1e-3,
                step_scale=1.0,
                env_outer_only=is_out,
                alpha_cross=float(alpha_c),
                f_gap_arr=f_gap_s,
            )

        print("\n--- JIT WARM-UP (1 point per unique kernel) ---", flush=True)
        warmed_modes = set()
        for key, m_id, sc, label in baseline_runs:
            if key in cached_curves or m_id in warmed_modes:
                continue
            t_w0 = time.perf_counter()
            _ = run_mode03_slice(m_id, sc, Eb[:1], E_ac[:1])
            warmed_modes.add(m_id)
            print(f"  [JIT OK] {label:<44s}: {time.perf_counter() - t_w0:.2f} s", flush=True)
        if any(key not in cached_curves for key, _, _, _, _ in periodic_runs):
            t_w0 = time.perf_counter()
            _ = run_mode4_slice(0.0, True, Eb[:1], E_ac[:1], nu[:1])
            print(f"  [JIT OK] {'Periodic CN (Mode 4 kernel)':<44s}: {time.perf_counter() - t_w0:.2f} s", flush=True)

        n_chunks = max(1, min(args.chunks, n_pts))
        chunk_edges = np.linspace(0, n_pts, n_chunks + 1, dtype=int)

        unit_curves, times = {}, {}

        print("\n--- RUNNING BASELINE SOLVERS (MODES 0-3) ---", flush=True)
        for key, m_id, sc, label in baseline_runs:
            if key in cached_curves:
                unit_curves[key] = cached_curves[key]
                times[key] = 0.0
                print(f"[CACHE] {label:<44s}: reused from CSV", flush=True)
                continue
            print(f"\n[START] {label} ({n_pts} pts in {n_chunks} chunks)...", flush=True)
            out_arr = np.empty(n_pts, dtype=np.float64)
            t0 = time.perf_counter()
            for c_idx in range(n_chunks):
                a, b = int(chunk_edges[c_idx]), int(chunk_edges[c_idx + 1])
                if a == b:
                    continue
                out_arr[a:b] = run_mode03_slice(m_id, sc, Eb[a:b], E_ac[a:b])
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

        # Compute empirical low-power dynamic gap schedule from DblHyp (exact at P <= -60 dBm)
        y_S_dbl_for_gap = y_exp - tan_bg - tan0 * unit_curves["dbl_hyp_1x"]
        uniq_nu, fnu_ref, tan_s0_emp, gap_ratio = compute_empirical_gap_schedule(
            nu, power, y_S_dbl_for_gap, args.nu_ref_khz
        )
        print_gap_and_rate_schedule(uniq_nu, fnu_ref, tan_s0_emp, gap_ratio, env_models, gamma_list)

        # Build physical f_gap(nu) = tan_S0(nu) / tan_S0_max in [0, 1] for microscopic alpha_cross runs
        f_gap_micro = None
        if alpha_list:
            tan_s0_max_use = (args.tan_s0_max_ppm * 1e-6) if args.tan_s0_max_ppm is not None else None
            if tan_s0_max_use is None:
                cur_p = int(cfg["pass_num"])
                for p_try in [cur_p] + ([cur_p - 1] if cur_p > 1 else []):
                    try:
                        ts_fit = get_fitted_stage_params("tan_S0_results", volt=volt_tag, pass_num=p_try)
                    except Exception:
                        continue
                    for k in ("log10_tan_S0_max", "log10_A"):
                        if k in ts_fit and np.isfinite(float(ts_fit[k])):
                            tan_s0_max_use = 10.0 ** float(ts_fit[k])
                            break
                    if tan_s0_max_use is None:
                        for k in ("tan_S0_max", "A"):
                            if k in ts_fit and float(ts_fit[k]) > 0.0:
                                vv = float(ts_fit[k])
                                tan_s0_max_use = vv if vv < 1e-2 else (vv * 1e-6)
                                break
                    if tan_s0_max_use is not None:
                        break
            if args.no_gap_mod:
                f_gap_micro = np.ones(n_pts, dtype=np.float64)
                print("\n[MICRO-3D] Using flat f_gap(nu) = 1.0 (--no-gap-mod).", flush=True)
            else:
                f_gap_micro, micro_meta = compute_empirical_f_gap(
                    nu, power, y_S_dbl_for_gap,
                    tan_s0_max=tan_s0_max_use, nu_ref_khz=args.nu_ref_khz,
                )
                print(
                    f"\n[MICRO-3D] f_gap mode={micro_meta['mode']} | "
                    f"tan_S0_max={micro_meta['tan_s0_max_used']*1e6:.2f} ppm | "
                    f"f_gap range=[{float(np.min(f_gap_micro)):.3f}, {float(np.max(f_gap_micro)):.3f}]",
                    flush=True,
                )

        if periodic_runs:
            print("\n--- RUNNING PERIODIC SOLVERS (MODE 4) ---", flush=True)
            for key, model, g_mhz, is_out, label in periodic_runs:
                if key in cached_curves:
                    unit_curves[key] = cached_curves[key]
                    times[key] = 0.0
                    print(f"[CACHE] {label:<44s}: reused from CSV", flush=True)
                    continue

                out_arr = np.empty(n_pts, dtype=np.float64)
                t0 = time.perf_counter()

                if model == "const":
                    print(f"\n[START] {label} ({n_pts} pts in {n_chunks} chunks)...", flush=True)
                    for c_idx in range(n_chunks):
                        a, b = int(chunk_edges[c_idx]), int(chunk_edges[c_idx + 1])
                        if a == b:
                            continue
                        out_arr[a:b] = run_mode4_slice(g_mhz, is_out, Eb[a:b], E_ac[a:b], nu[a:b])
                        elapsed = time.perf_counter() - t0
                        eta = elapsed * (n_pts - b) / max(b, 1)
                        print(
                            f"  Chunk {c_idx + 1:2d}/{n_chunks} | {b:4d}/{n_pts} pts ({100.0 * b / n_pts:5.1f}%) | "
                            f"Elapsed: {elapsed:6.1f} s | ETA: {eta:6.1f} s",
                            flush=True,
                        )
                elif model == "micro3d":
                    print(f"\n[START] {label} ({n_pts} pts in {n_chunks} chunks)...", flush=True)
                    for c_idx in range(n_chunks):
                        a, b = int(chunk_edges[c_idx]), int(chunk_edges[c_idx + 1])
                        if a == b:
                            continue
                        out_arr[a:b] = run_mode4_slice(
                            0.0, True, Eb[a:b], E_ac[a:b], nu[a:b],
                            alpha_c=g_mhz, f_gap_s=f_gap_micro[a:b],
                        )
                        elapsed = time.perf_counter() - t0
                        eta = elapsed * (n_pts - b) / max(b, 1)
                        print(
                            f"  Chunk {c_idx + 1:2d}/{n_chunks} | {b:4d}/{n_pts} pts ({100.0 * b / n_pts:5.1f}%) | "
                            f"Elapsed: {elapsed:6.1f} s | ETA: {eta:6.1f} s",
                            flush=True,
                        )
                else:
                    # Group by unique bias frequency so each Numba prange call gets full power slice
                    # with its exact frequency- & dynamic-gap-modulated Gamma_eff(nu).
                    print(f"\n[START] {label} ({n_pts} pts across {len(uniq_nu)} bias frequencies)...", flush=True)
                    done_pts = 0
                    for f_idx, fnu in enumerate(uniq_nu, 1):
                        ff = float(fnu)
                        mask_f = np.isclose(nu, ff)
                        n_f = int(np.sum(mask_f))
                        if n_f == 0:
                            continue
                        g_eff_mhz = eval_effective_gamma_mhz(model, g_mhz, ff, fnu_ref, gap_ratio[ff])
                        out_arr[mask_f] = run_mode4_slice(g_eff_mhz, is_out, Eb[mask_f], E_ac[mask_f], nu[mask_f])
                        done_pts += n_f
                        elapsed = time.perf_counter() - t0
                        eta = elapsed * (n_pts - done_pts) / max(done_pts, 1)
                        print(
                            f"  nu {f_idx:2d}/{len(uniq_nu)} ({ff*1e-3:7.2f} kHz) | g_eff={g_eff_mhz:6.3f} MHz | "
                            f"{done_pts:4d}/{n_pts} pts ({100.0 * done_pts / n_pts:5.1f}%) | "
                            f"Elapsed: {elapsed:6.1f} s | ETA: {eta:6.1f} s",
                            flush=True,
                        )

                dt_run = time.perf_counter() - t0
                times[key] = dt_run
                unit_curves[key] = out_arr
                print(f"[DONE ] {label}: {dt_run:.2f} s ({dt_run / 60.0:.2f} min)", flush=True)

        print("\n--- PER-MODE RUNTIME SUMMARY (post-JIT) ---", flush=True)
        hyb_t = times.get("hybrid", 0.0)
        dbl_t = times.get("dbl_hyp_1x", 0.0)
        for key, _, _, label in baseline_runs:
            t_v = times[key]
            if t_v == 0.0 and key in cached_curves:
                rel_s = "(cached)"
            elif hyb_t > 1e-6:
                rel_s = f"({t_v / hyb_t:6.2f}x vs Hybrid)"
            else:
                rel_s = "(fresh)"
            print(f"  {label:<52s}: {t_v:8.2f} s  {rel_s}", flush=True)
        for key, _, _, _, label in periodic_runs:
            t_v = times[key]
            if t_v == 0.0 and key in cached_curves:
                rel_s = "(cached)"
            elif dbl_t > 1e-6:
                rel_s = f"({t_v / dbl_t:6.2f}x vs DblHyp)"
            else:
                rel_s = "(fresh)"
            print(f"  {label:<52s}: {t_v:8.2f} s  {rel_s}", flush=True)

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

        for key, _, _, _, _ in periodic_runs:
            y_per = tan0 * unit_curves[key]
            out_cols[f"y_tau_{key}"] = y_per
            out_cols[f"y_S_{key}"] = y_exp - tan_bg - y_per

        df_res = pd.DataFrame(out_cols)
        df_res.to_csv(csv_out, index=False)
        periodic_specs = detect_periodic_columns(df_res)
        print(f"\nSaved benchmark CSV : {csv_out}", flush=True)

    uniq_powers = np.sort(df_res["power"].unique())
    tiers = build_power_tiers(uniq_powers, p_min=args.p_min, p_max=args.p_max, p_step=args.p_step)

    print(f"\nSelected ~{args.p_step:g} dBm curves across [{args.p_min:g}, {args.p_max:g}] dBm:", flush=True)
    for t in tiers:
        p_list = ", ".join(f"{p:.0f}" for p in t["snapped_powers"])
        print(f"  {t['name']:<19s}: [{p_list}] dBm", flush=True)

    print_power_tables(df_res, tiers, v_bias, sweep_cut, has_clamp, periodic_specs)
    print_periodic_diagnostics(df_res, tan_bg, periodic_specs)

    tiers_plot, profile_plot, periodic_plot = generate_tiered_plots(
        df_res, tiers, cfg, volt_tag, param_label, v_bias, E_mean, sweep_cut, tan_bg, periodic_specs, plots_dir,
        file_suffix=file_suffix,
    )
    print(f"\nSaved 3-tier curves plot : {tiers_plot}", flush=True)
    print(f"Saved power profile plot : {profile_plot}", flush=True)
    if periodic_plot is not None:
        print(f"Saved periodic diag plot : {periodic_plot}", flush=True)


if __name__ == "__main__":
    main()
