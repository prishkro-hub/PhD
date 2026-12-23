import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "Scripts"
if not (SCRIPTS_DIR / "project_config.py").exists():
    SCRIPTS_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPTS_DIR))
from project_config import get_paths

PALETTE = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e"]
MARKERS = ["o", "s", "^", "D", "v"]


def binned_tau_curve(df, sweep_cutoff_vhz, n_bins=35):
    sub = df[df["V_nu"] <= sweep_cutoff_vhz]
    log_x = np.log10(sub["x_lz"].to_numpy())
    y = sub["loss_tangent"].to_numpy() * 1e6
    edges = np.linspace(log_x.min(), log_x.max(), n_bins + 1)
    bx, by = [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (log_x >= lo) & (log_x < hi)
        if np.sum(m) >= 2:
            bx.append(np.median(log_x[m]))
            by.append(np.median(y[m]))
    return np.array(bx), np.array(by)


def main():
    p = argparse.ArgumentParser(description="Check multi-voltage tau-TLS & S-TLS collapse vs V_bias*nu.")
    p.add_argument("--mat", type=str, default=None, help="Material override (defaults to active config).")
    p.add_argument("--res", type=str, default=None, help="Resonator override (defaults to active config).")
    p.add_argument("--voltages", type=str, nargs="+", default=["3V", "5V"], help="Voltages to overlay (e.g. 3V 5V 10V).")
    p.add_argument("--cutoff", type=float, default=None, help="V_bias*nu cutoff in V*Hz (defaults to config sweep_cut_VHz).")
    p.add_argument("--low-nph-max", type=float, default=10.0, help="Photon ceiling for unsaturated S-TLS panel.")
    p.add_argument("--show", action="store_true", help="Display interactive window in addition to saving PNG.")
    args = p.parse_args()

    kwargs = {}
    if args.mat is not None:
        kwargs["mat"] = args.mat
    if args.res is not None:
        kwargs["res"] = args.res

    base_cfg = get_paths(**kwargs)
    mat_name = base_cfg["material"]
    res_name = base_cfg["resonator"]
    sweep_cut = float(args.cutoff) if args.cutoff is not None else float(base_cfg["tau"].get("sweep_cut_VHz", 1650.0))
    if not np.isfinite(sweep_cut):
        sweep_cut = 1650.0

    dfs = {}
    print("=" * 74)
    print(f"{mat_name} / {res_name} MULTI-VOLTAGE COLLAPSE CHECK (cut={sweep_cut:g} V*Hz)")
    print("=" * 74)

    for v_str in args.voltages:
        v_cfg = get_paths(volt=v_str, **kwargs)
        v_bias = float(v_cfg["V_bias"])
        clean_p = Path(v_cfg["clean_csv"])
        raw_p = Path(v_cfg["raw_csv"])
        path = clean_p if clean_p.exists() else raw_p
        if not path.exists():
            print(f"  [SKIP] Missing CSV for {v_str}: {path}")
            continue

        df = pd.read_csv(path)
        df.columns = df.columns.str.strip()
        mask = (
            np.isfinite(df["photon_number"])
            & np.isfinite(df["loss_tangent"])
            & np.isfinite(df["bias_frequency"])
            & (df["photon_number"] > 0)
            & (df["bias_frequency"] > 0)
        )
        df = df.loc[mask].copy()
        df["V_nu"] = v_bias * df["bias_frequency"]
        df["x_lz"] = df["V_nu"] / df["photon_number"]
        dfs[v_bias] = df

        sub = df[df["V_nu"] <= sweep_cut]
        print(
            f"  {v_bias:4.1f} V | N={len(df):4d} (tau-cut: {len(sub):4d}) | "
            f"nu=[{df['bias_frequency'].min():.3g}, {df['bias_frequency'].max():.3g}] Hz | "
            f"tan_d=[{df['loss_tangent'].min()*1e6:.2f}, {df['loss_tangent'].max()*1e6:.2f}] ppm"
        )

    if len(dfs) < 2:
        raise RuntimeError(f"Need at least 2 valid voltage datasets to compare; found {len(dfs)}.")

    ref_v = 5.0 if 5.0 in dfs else sorted(dfs.keys())[-1]
    print(f"\n[HORIZONTAL COLLAPSE vs {ref_v:g} V REFERENCE ON TAU-BRANCH]")
    x_ref, y_ref = binned_tau_curve(dfs[ref_v], sweep_cut)
    y_lo = y_ref.min() + 0.15 * (y_ref.max() - y_ref.min())
    y_hi = y_ref.min() + 0.85 * (y_ref.max() - y_ref.min())

    for v_bias, df in sorted(dfs.items()):
        if v_bias == ref_v:
            continue
        x_cur, y_cur = binned_tau_curve(df, sweep_cut)
        trans = (y_cur >= y_lo) & (y_cur <= y_hi)
        if np.sum(trans) < 3:
            print(f"  {v_bias:4.1f} V: insufficient overlap in transition region.")
            continue

        def loss_shift(log_alpha):
            x_shifted = x_cur[trans] + log_alpha
            in_bounds = (x_shifted >= x_ref.min()) & (x_shifted <= x_ref.max())
            if np.sum(in_bounds) < 3:
                return 1e9
            y_interp = np.interp(x_shifted[in_bounds], x_ref, y_ref)
            return float(np.mean((y_cur[trans][in_bounds] - y_interp) ** 2))

        res = minimize_scalar(loss_shift, bounds=(-1.0, 1.0), method="bounded")
        alpha = 10.0 ** res.x
        rmse = np.sqrt(res.fun)
        print(
            f"  {v_bias:4.1f} V vs {ref_v:g} V: optimal horizontal scale = {alpha:.3f}x "
            f"(RMSE = {rmse:.3f} ppm)  [1.000x = linear V_bias scaling]"
        )

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.8))

    ax = axes[0]
    for idx, (v_bias, df) in enumerate(sorted(dfs.items())):
        c = PALETTE[idx % len(PALETTE)]
        mk = MARKERS[idx % len(MARKERS)]
        tau_mask = df["V_nu"] <= sweep_cut
        ax.scatter(df.loc[~tau_mask, "x_lz"], df.loc[~tau_mask, "loss_tangent"] * 1e6,
                   color=c, marker=mk, s=10, alpha=0.12, linewidths=0)
        ax.scatter(df.loc[tau_mask, "x_lz"], df.loc[tau_mask, "loss_tangent"] * 1e6,
                   color=c, marker=mk, s=22, alpha=0.75, edgecolors="none",
                   label=f"{v_bias:g} V (V*nu <= {sweep_cut:g})")

    ax.set_xscale("log")
    ax.set_xlabel(r"$(V_{\mathrm{bias}} \cdot \nu) / n_{\mathrm{ph}}$  [V$\cdot$Hz / photon]", fontsize=12)
    ax.set_ylabel(r"$\tan\delta \times 10^6$", fontsize=12)
    ax.set_title(rf"{res_name} $\tau$-TLS Collapse Check", fontsize=13)
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(fontsize=9, loc="upper left")

    ax = axes[1]
    for idx, (v_bias, df) in enumerate(sorted(dfs.items())):
        c = PALETTE[idx % len(PALETTE)]
        mk = MARKERS[idx % len(MARKERS)]
        low_p = df[df["photon_number"] <= args.low_nph_max]
        if low_p.empty:
            p_cut = np.sort(df["drive_power"].unique())[:5].max()
            low_p = df[df["drive_power"] <= p_cut]

        grouped = low_p.groupby("bias_frequency", as_index=False).agg(
            V_nu=("V_nu", "first"),
            tan_med=("loss_tangent", "median"),
            tan_iqr=("loss_tangent", lambda s: np.percentile(s, 75) - np.percentile(s, 25)),
        )
        ax.errorbar(
            grouped["V_nu"],
            grouped["tan_med"] * 1e6,
            yerr=0.5 * grouped["tan_iqr"] * 1e6,
            fmt=f"{mk}-", color=c, capsize=3, markersize=5, lw=1.5,
            label=f"{v_bias:g} V (n_ph <= {args.low_nph_max:g})",
        )

    ax.axvline(sweep_cut, color="k", ls="--", lw=1.2, label=f"Cutoff = {sweep_cut:g} V*Hz")
    ax.set_xscale("log")
    ax.set_xlabel(r"$V_{\mathrm{bias}} \cdot \nu$  [V$\cdot$Hz]", fontsize=12)
    ax.set_ylabel(r"Unsaturated $\tan\delta \times 10^6$", fontsize=12)
    ax.set_title(rf"{res_name} $S$-TLS Turn-On & Cutoff Check", fontsize=13)
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(fontsize=9, loc="upper left")

    plt.tight_layout()
    out_dir = Path(base_cfg["comparison_root"])
    out_dir.mkdir(parents=True, exist_ok=True)
    v_slug = "_".join(f"{v:g}V" for v in sorted(dfs.keys()))
    out_png = out_dir / f"{res_name}_voltage_collapse_{v_slug}.png"
    plt.savefig(out_png, dpi=200)
    print(f"\nSaved voltage collapse plot to: {out_png}")
    if args.show:
        plt.show()
    else:
        plt.close(fig)


if __name__ == "__main__":
    main()
