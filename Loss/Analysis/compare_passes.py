import sys
from pathlib import Path

import numpy as np
import pandas as pd

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "Scripts"
if not (SCRIPTS_DIR / "project_config.py").exists():
    SCRIPTS_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPTS_DIR))
from project_config import get_fitted_stage_params, get_paths


def summarize_chain(csv_path, param_cols):
    """Extracts max(log_prob) and posterior median +/- 1-sigma for each parameter."""
    if not Path(csv_path).exists():
        return None
    df = pd.read_csv(csv_path)
    df.columns = df.columns.str.strip()
    out = {
        "n_samples": len(df),
        "max_log_prob": float(df["log_prob"].max()) if "log_prob" in df.columns else np.nan,
        "params": {},
    }
    for col in param_cols:
        if col not in df.columns:
            continue
        q16, q50, q84 = np.percentile(df[col].to_numpy(dtype=np.float64), [16, 50, 84])
        out["params"][col] = (float(q50), float(q50 - q16), float(q84 - q50))
    return out


def get_tan_bg(tau_fit, volt_str, pass_num):
    per_v_key = f"log10_tan_bg_{volt_str}"
    if per_v_key in tau_fit:
        return 10.0 ** float(tau_fit[per_v_key])
    if "log10_tan_bg" in tau_fit:
        return 10.0 ** float(tau_fit["log10_tan_bg"])
    bg_fit = get_fitted_stage_params("tan_tau0_results", volt=volt_str, pass_num=pass_num)
    return 10.0 ** float(bg_fit["log10_tan_bg"])


def summarize_residuals(cfg, pass_num, pwr_min=-75.0, pwr_max=-11.0):
    """Computes ALL, TAU_cut, Mid, and High_nu RMS (ppm) from final_results.csv."""
    final_csv = Path(cfg["final_csv"])
    if not final_csv.exists():
        return None
    df = pd.read_csv(final_csv)
    df.columns = df.columns.str.strip()
    tau_fit = get_fitted_stage_params("tau_results", pass_num=pass_num)
    sweep_cut = float(cfg["tau"].get("sweep_cut_VHz", 1650.0))

    volt_col = (
        df["voltage"].astype(str).to_numpy()
        if "voltage" in df.columns
        else np.full(len(df), cfg["voltages"][0], dtype=str)
    )
    vb_col = (
        df["V_bias"].to_numpy(dtype=np.float64)
        if "V_bias" in df.columns
        else np.full(len(df), float(cfg["V_bias"]), dtype=np.float64)
    )
    y_bg = np.zeros(len(df), dtype=np.float64)
    for vt in np.unique(volt_col):
        y_bg[volt_col == vt] = get_tan_bg(tau_fit, vt, pass_num)

    resid_ppm = (
        df["y_exp"].to_numpy(dtype=np.float64)
        - (y_bg + df["y_tau"].to_numpy(dtype=np.float64) + df["y_S"].to_numpy(dtype=np.float64))
    ) * 1e6
    pwr = df["power"].to_numpy(dtype=np.float64)
    v_nu = vb_col * df["bias_frequency"].to_numpy(dtype=np.float64)
    m_pwr = (
        (pwr >= pwr_min - 1e-6)
        & (pwr <= pwr_max + 1e-6)
        & (df["dE_dt"].to_numpy(dtype=np.float64) > 0.0)
    )

    rows = []
    for vt in cfg["voltages"]:
        mv = m_pwr & (volt_col == vt)
        windows = [
            ("ALL", mv),
            ("TAU_cut", mv & (v_nu <= sweep_cut)),
            ("Mid", mv & (v_nu > sweep_cut) & (v_nu < 1.2e6)),
            ("High_nu", mv & (v_nu >= 1.2e6)),
        ]
        rec = {"voltage": vt}
        for w_name, wm in windows:
            rec[f"rms_{w_name}_ppm"] = float(np.sqrt(np.mean(resid_ppm[wm] ** 2))) if np.any(wm) else np.nan
            rec[f"max_{w_name}_ppm"] = float(np.max(np.abs(resid_ppm[wm]))) if np.any(wm) else np.nan
        rows.append(rec)
    return pd.DataFrame(rows)


def compare_passes(p1=1, p2=2):
    cfg1 = get_paths(pass_num=p1)
    cfg2 = get_paths(pass_num=p2)
    tag = f"{cfg1['material']} / {cfg1['resonator']} / {cfg1['volt_tag']}"
    print("\n" + "=" * 92)
    print(f"PASS {p1} vs PASS {p2} CONVERGENCE AUDIT: {tag}")
    print("=" * 92)

    stage_specs = [
        ("tau_fit", cfg1["tau_chain"], cfg2["tau_chain"], ["p_val", "log_k1_MHz", "log_tan0", "log_tan_bg"]),
    ]
    if cfg1.get("is_hybrid", False):
        for v_str in cfg1["voltages"]:
            stage_specs.append(
                (f"S_fit_{v_str}", cfg1["s_chains"][v_str], cfg2["s_chains"][v_str], ["p_val", "log_k1_MHz", "A_val"])
            )
    else:
        stage_specs.append(
            ("S_fit", cfg1["s_chain"], cfg2["s_chain"], ["p_val", "log_k1_MHz", "A_val"])
        )

    audit_rows = []
    for stage, chain1, chain2, cols in stage_specs:
        s1 = summarize_chain(chain1, cols)
        s2 = summarize_chain(chain2, cols)
        if s1 is None or s2 is None:
            print(f"\n[{stage}] Missing chain CSV (Pass {p1}: {s1 is not None}, Pass {p2}: {s2 is not None})")
            continue

        d_lp = s2["max_log_prob"] - s1["max_log_prob"]
        print(
            f"\n[{stage}] max(log_prob): Pass {p1} = {s1['max_log_prob']:.3f} -> "
            f"Pass {p2} = {s2['max_log_prob']:.3f} | delta_logP = {d_lp:+.3f} (delta_chi2 = {-2.0*d_lp:+.2f})"
        )
        print(f"  {'Param':<14s} | {'Pass ' + str(p1):<24s} | {'Pass ' + str(p2):<24s} | {'Shift':>9s} | {'Delta/sig':>9s}")
        print("  " + "-" * 88)
        for col in cols:
            if col not in s1["params"] or col not in s2["params"]:
                continue
            m1, e1m, e1p = s1["params"][col]
            m2, e2m, e2p = s2["params"][col]
            diff = m2 - m1
            sig_ref = 0.5 * (e2m + e2p)
            d_sig = diff / sig_ref if sig_ref > 0 else np.nan
            print(
                f"  {col:<14s} | {m1:>8.4f} (-{e1m:.4f}/+{e1p:.4f}) | "
                f"{m2:>8.4f} (-{e2m:.4f}/+{e2p:.4f}) | {diff:>+9.4f} | {d_sig:>+8.2f}s"
            )
            audit_rows.append({
                "stage": stage, "param": col,
                f"pass_{p1}_med": m1, f"pass_{p1}_err": 0.5 * (e1m + e1p),
                f"pass_{p2}_med": m2, f"pass_{p2}_err": sig_ref,
                "delta": diff, "delta_sigma": d_sig, "delta_logP": d_lp,
            })

    r1 = summarize_residuals(cfg1, p1)
    r2 = summarize_residuals(cfg2, p2)
    out_dir = Path(cfg1["comparison_root"])
    out_dir.mkdir(parents=True, exist_ok=True)

    if r1 is not None and r2 is not None:
        print("\n[RESIDUAL RMS COMPARISON (ppm)]")
        merged = r1.merge(r2, on="voltage", suffixes=(f"_P{p1}", f"_P{p2}"))
        print(
            f"  {'Volt':<6s} | {'ALL (P1 -> P2)':<18s} | {'TAU_cut (P1 -> P2)':<20s} | "
            f"{'Mid (P1 -> P2)':<18s} | {'High_nu (P1 -> P2)':<18s}"
        )
        print("  " + "-" * 88)
        for _, row in merged.iterrows():
            print(
                f"  {row['voltage']:<6s} | "
                f"{row[f'rms_ALL_ppm_P{p1}']:.3f} -> {row[f'rms_ALL_ppm_P{p2}']:.3f}      | "
                f"{row[f'rms_TAU_cut_ppm_P{p1}']:.3f} -> {row[f'rms_TAU_cut_ppm_P{p2}']:.3f}        | "
                f"{row[f'rms_Mid_ppm_P{p1}']:.3f} -> {row[f'rms_Mid_ppm_P{p2}']:.3f}      | "
                f"{row[f'rms_High_nu_ppm_P{p1}']:.3f} -> {row[f'rms_High_nu_ppm_P{p2}']:.3f}"
            )
        merged.to_csv(out_dir / f"{cfg1['volt_tag']}_Pass{p1}_vs_Pass{p2}_RMSE.csv", index=False)

    if audit_rows:
        pd.DataFrame(audit_rows).to_csv(
            out_dir / f"{cfg1['volt_tag']}_Pass{p1}_vs_Pass{p2}_Params.csv", index=False
        )
        print(f"\n[SAVED] Pass audit CSVs written to: {out_dir}")


if __name__ == "__main__":
    p1 = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    p2 = int(sys.argv[2]) if len(sys.argv) > 2 else 2
    compare_passes(p1, p2)
