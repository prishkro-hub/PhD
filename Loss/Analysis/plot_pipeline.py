import argparse
import os
import sys
from pathlib import Path

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import cm

# =====================================
# 1. DIRECTORY & CONFIGURATION
# =====================================
SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "Scripts"
if not (SCRIPTS_DIR / "project_config.py").exists():
    SCRIPTS_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPTS_DIR))
from project_config import get_fitted_stage_params, get_paths

# --- High-Power Spike Filter Defaults (Used in --mode data) ---
APPLY_FILTER = True
SHOW_EXCISED_POINTS = True   # Marks dropped spikes with red 'x' on xi_Plot.png
PLOT_DATA_VS_XI = True       # True: nu / n_ph; False: bias_frequency (Hz)

ANCHOR_MIN_PWR = -35.0       # dBm
ANCHOR_MAX_PWR = -27.0       # Powers <= -27 dBm form the clean upper ceiling
EPS_PPM = 0.25               # VNA jitter tolerance (ppm)
MIN_SLOPE_FRAC = 0.20        # Min fractional rise vs. anchor during steep S-TLS climb
MAX_SLOPE_FRAC = 1.20        # Max fractional rise vs. anchor over any frequency step

# --- Final Fit Plot Defaults (Used in --mode fit) ---
FIT_PWR_MIN = -75.0
FIT_PWR_MAX = -11.0
FIT_POWER_STRIDE = 2         # 1 = all powers; 2 = every 2nd power (~4 dBm) on Data/Fit overlay
FIT_SHOW_TAU_CUT = True


# =====================================
# 2. 2D PHYSICAL MONOTONICITY FILTER
# =====================================
def filter_raw_dataframe(df):
    """
    Flags VNA circle-fit spikes, flares, and Duffing plunges at P > ANCHOR_MAX_PWR
    using the clean [-35, -27] dBm curves as a physical monotonicity reference.
    Returns (df_clean, df_dropped).
    """
    piv = (
        df.pivot(index="drive_power", columns="bias_frequency", values="loss_tangent")
        .sort_index(axis=0)
        .sort_index(axis=1)
    )
    powers = piv.index.to_numpy()
    y_mat = piv.to_numpy() * 1e6

    n_p, n_f = y_mat.shape
    is_clean = np.isfinite(y_mat)

    anchor_rows = np.where((powers >= ANCHOR_MIN_PWR) & (powers <= ANCHOR_MAX_PWR))[0]
    if len(anchor_rows) == 0:
        return df.copy(), df.iloc[0:0].copy()

    y_ceil = np.nanmin(y_mat[anchor_rows, :], axis=0)
    y_anchor_curve = y_mat[anchor_rows[-1], :]
    running_ceil = y_ceil.copy()

    for i in range(n_p):
        if powers[i] <= ANCHOR_MAX_PWR:
            continue

        y_curve = y_mat[i, :]

        for k in range(n_f):
            if is_clean[i, k] and (y_curve[k] > y_ceil[k] + EPS_PPM):
                is_clean[i, k] = False

        valid_ks = np.where(is_clean[i, :])[0]
        if len(valid_ks) == 0:
            continue
        last_valid_k = valid_ks[0]

        for k in range(last_valid_k + 1, n_f):
            if not is_clean[i, k]:
                continue
            y_prev = y_curve[last_valid_k]
            ref_dy = y_anchor_curve[k] - y_anchor_curve[last_valid_k]

            future_candidates = [
                m for m in range(k + 1, n_f)
                if is_clean[i, m] and (y_curve[m] >= y_prev - EPS_PPM)
            ]
            if any(y_curve[k] > y_curve[m] + EPS_PPM for m in future_candidates):
                is_clean[i, k] = False
                continue

            min_dy = MIN_SLOPE_FRAC * max(ref_dy - 0.5, 0.0)
            if (y_curve[k] - y_prev) < min_dy - EPS_PPM:
                is_clean[i, k] = False
                continue

            if (y_curve[k] - y_prev) > max(MAX_SLOPE_FRAC * ref_dy, ref_dy + 0.5):
                is_clean[i, k] = False
                continue

            last_valid_k = k

        for k in range(n_f):
            if not is_clean[i, k]:
                continue
            if y_curve[k] > running_ceil[k] + EPS_PPM:
                is_clean[i, k] = False
            else:
                if k == 0 or is_clean[i, k - 1]:
                    running_ceil[k] = min(running_ceil[k], y_curve[k])

    clean_lookup = pd.DataFrame(is_clean, index=piv.index, columns=piv.columns)
    mask = np.array(
        [clean_lookup.loc[p, nu] for p, nu in zip(df["drive_power"], df["bias_frequency"])],
        dtype=bool,
    )
    return df[mask].copy(), df[~mask].copy()


# =====================================
# 3. RAW DATA PLOTTER & CLEAN EXPORTER
# =====================================
def plot_raw_data(input_file, save_path, out_data_dir, title_tag="", apply_filter=APPLY_FILTER, vs_xi=PLOT_DATA_VS_XI):
    df = pd.read_csv(input_file)
    df.columns = df.columns.str.strip()

    clean_csv_out = Path(out_data_dir) / "resonator_data_clean.csv"
    excised_csv_out = Path(out_data_dir) / "resonator_data_excised.csv"

    if apply_filter:
        df_plot, df_dropped = filter_raw_dataframe(df)
        df_plot.to_csv(clean_csv_out, index=False)
        df_dropped.sort_values(by=["drive_power", "bias_frequency"]).to_csv(excised_csv_out, index=False)

        n_total_freqs = df["bias_frequency"].nunique()
        in_window = (df_dropped["drive_power"] >= -35.0) & (df_dropped["drive_power"] <= -11.0)
        n_drop_window = int(in_window.sum())
        n_drop_high = int((~in_window).sum())

        print(f"\n[{title_tag}] Saved cleaned dataset to: {clean_csv_out}")
        print(f"[{title_tag}] Saved excised audit log to: {excised_csv_out}")
        print(
            f"Total Excised Points: {len(df_dropped)} "
            f"({n_drop_window} in [-35, -11] dBm fit window | {n_drop_high} at P > -11 dBm)"
        )

        if not df_dropped.empty:
            print("\n=== EXCISED POINTS BY DRIVE POWER ===")
            print(f"{'Power (dBm)':<13} | {'Window':<13} | {'Count':<8} | {'Excised (Freq [Hz] : Loss [ppm])'}")
            print("-" * 88)
            for pwr, grp in df_dropped.sort_values("bias_frequency").groupby("drive_power"):
                win_tag = "FIT [-35,-11]" if (-35.0 <= float(pwr) <= -11.0) else "HIGH (>-11)"
                cnt_str = f"{len(grp)}/{n_total_freqs}"
                pts_str = ", ".join(
                    f"{row['bias_frequency']:.0f} Hz ({row['loss_tangent']*1e6:.2f} ppm)"
                    for _, row in grp.iterrows()
                )
                print(f"{float(pwr):>7.1f} dBm   | {win_tag:<13} | {cnt_str:<8} | {pts_str}")
            print("-" * 88 + "\n")
    else:
        df_plot, df_dropped = df.copy(), df.iloc[0:0].copy()

    df_sorted = df_plot.sort_values(by="bias_frequency")
    unique_powers = np.sort(df["drive_power"].unique())

    cmap = cm.plasma
    norm = mcolors.Normalize(vmin=unique_powers.min(), vmax=unique_powers.max())
    sm = cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])

    fig, ax = plt.subplots(figsize=[12, 9])

    for P in unique_powers:
        if 11 >= P >= -135:
            subset = df_sorted[df_sorted["drive_power"] == P]
            color = cmap(norm(P))
            x_vals = subset["bias_frequency"] / subset["photon_number"] if vs_xi else subset["bias_frequency"]
            ax.plot(x_vals, subset["loss_tangent"] * 1e6, color=color, marker="o", markersize=4, linewidth=1.5)

            if apply_filter and SHOW_EXCISED_POINTS and not df_dropped.empty:
                drop_sub = df_dropped[df_dropped["drive_power"] == P]
                if not drop_sub.empty:
                    x_drop = drop_sub["bias_frequency"] / drop_sub["photon_number"] if vs_xi else drop_sub["bias_frequency"]
                    ax.scatter(
                        x_drop,
                        drop_sub["loss_tangent"] * 1e6,
                        color="crimson",
                        marker="x",
                        s=55,
                        linewidths=1.5,
                        zorder=5,
                    )

    if apply_filter and SHOW_EXCISED_POINTS and not df_dropped.empty:
        ax.scatter([], [], color="crimson", marker="x", s=55, label="Excised Spike/Plunge")
        ax.legend(loc="upper left", fontsize=14)

    ax.set_xscale("log")
    ax.set_xlabel(
        r"$\nu / n_{\mathrm{ph}}$ (Hz / photon)" if vs_xi else r"Bias Voltage Frequency $\nu$ (Hz)",
        fontsize=20,
    )
    ax.set_ylabel(r"Raw $\tan\delta$ ($\times 10^6$)", fontsize=20)
    suffix = f" [{title_tag}]" if title_tag else ""
    ax.set_title(f"Raw TLS Loss Tangent{suffix}", fontsize=24, fontweight="bold")
    ax.tick_params(labelsize=16)

    cbar = fig.colorbar(sm, ax=ax, aspect=30, pad=0.03)
    cbar.set_label("Drive Power (dBm)", fontsize=20)
    cbar.ax.tick_params(labelsize=16)

    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=300)
    plt.close(fig)
    print(f"Raw data plot saved to: {save_path}")


# =====================================
# 4. PROCESSED / COMPONENT PLOTTER
# =====================================
def _draw_comp_row(ax1, ax2, df_volt, cmap, norm, row_label=None):
    df_sorted = df_volt.sort_values(by="dE_dt")
    for P in np.sort(df_sorted["power"].unique()):
        if 7 >= P > -110:
            subset = df_sorted[df_sorted["power"] == P]
            color = cmap(norm(P))
            ax1.plot(subset["dE_dt"] * 1e-6, subset["y_tau"] * 1e6, color=color, marker="s", markersize=4, linewidth=1.0)
            ax2.plot(subset["dE_dt"] * 1e-6, subset["y_S"] * 1e6, color=color, marker="o", markersize=4, linewidth=1.0)

    ax1.set_xscale("log")
    ax2.set_xscale("log")
    ax1.tick_params(labelsize=15)
    ax2.tick_params(labelsize=15)
    if row_label:
        ax1.set_ylabel(f"{row_label}\n" + r"$\tan\delta$ ($\times 10^6$)", fontsize=18)


def plot_processed_data(df, save_path, title_tag=""):
    unique_powers = np.sort(df["power"].unique())
    cmap = cm.plasma
    norm = mcolors.Normalize(vmin=unique_powers.min(), vmax=unique_powers.max())
    sm = cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])

    fig, (ax1, ax2) = plt.subplots(1, 2, sharex=True, sharey=True, figsize=[16, 9])
    suffix = f" [{title_tag}]" if title_tag else ""
    fig.suptitle(f"Separated TLS Components vs Bias Sweep Rate{suffix}", fontsize=22, fontweight="bold")
    fig.supxlabel(r"$\dot{E}_{DC}$ ($V/(\mu m\cdot s)$)", fontsize=20)
    fig.supylabel(r"$\tan\delta$ ($\times 10^6$)", fontsize=20)

    _draw_comp_row(ax1, ax2, df, cmap, norm)
    ax1.set_title(r"$\tau$-TLS Component", fontsize=20)
    ax2.set_title("Subtracted S-TLS Component", fontsize=20)

    cbar = fig.colorbar(sm, ax=ax2, aspect=30, pad=0.03)
    cbar.set_label("Drive Power (dBm)", fontsize=20)
    cbar.ax.tick_params(labelsize=16)

    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=300)
    plt.close(fig)
    print(f"Processed data plot saved to: {save_path}")


def plot_processed_multi(df_by_volt, save_path, route_label="Joint"):
    n_v = len(df_by_volt)
    all_powers = np.concatenate([d["power"].unique() for d in df_by_volt.values()])
    cmap = cm.plasma
    norm = mcolors.Normalize(vmin=all_powers.min(), vmax=all_powers.max())
    sm = cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])

    fig, axes = plt.subplots(n_v, 2, sharex=True, sharey=True, figsize=[16, 6.2 * n_v], squeeze=False)
    volt_title = " + ".join(df_by_volt.keys())
    fig.suptitle(f"{route_label} Separated TLS Components ({volt_title})", fontsize=23, fontweight="bold")
    fig.supxlabel(r"$\dot{E}_{DC}$ ($V/(\mu m\cdot s)$)", fontsize=20)

    for row_idx, (v_str, df_v) in enumerate(df_by_volt.items()):
        ax1, ax2 = axes[row_idx]
        _draw_comp_row(ax1, ax2, df_v, cmap, norm, row_label=v_str)
        if row_idx == 0:
            ax1.set_title(r"$\tau$-TLS Component", fontsize=20)
            ax2.set_title("Subtracted S-TLS Component", fontsize=20)

    fig.subplots_adjust(right=0.90, top=0.92, hspace=0.10, wspace=0.06)
    cbar_ax = fig.add_axes([0.92, 0.12, 0.018, 0.78])
    cbar = fig.colorbar(sm, cax=cbar_ax)
    cbar.set_label("Drive Power (dBm)", fontsize=20)
    cbar.ax.tick_params(labelsize=16)

    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Multi-voltage processed plot saved to: {save_path}")


# =====================================
# 5. FINAL GLOBAL FIT & RESIDUAL PLOTTER
# =====================================
def get_tan_bg(tau_fit, volt_str):
    per_v_key = f"log10_tan_bg_{volt_str}"
    if per_v_key in tau_fit:
        return 10.0 ** float(tau_fit[per_v_key])
    if "log10_tan_bg" in tau_fit:
        return 10.0 ** float(tau_fit["log10_tan_bg"])
    bg_fit = get_fitted_stage_params("tan_tau0_results", volt=volt_str)
    return 10.0 ** float(bg_fit["log10_tan_bg"])


def _extract_s_triplet(s_fit, volt_str=None):
    """Reads (p_S, G_S_MHz, A_val) cleanly for Single, Joint, or Hybrid per-voltage TOML tables."""
    suffix = f"_{volt_str}" if (volt_str and f"p_s_D_{volt_str}" in s_fit) else ""
    p_key = f"p_s_D{suffix}"
    if p_key not in s_fit:
        return None
    g_key = f"log10_GS_MHz{suffix}"
    if g_key not in s_fit and f"log_10_GS_MHz{suffix}" in s_fit:
        g_key = f"log_10_GS_MHz{suffix}"
    a_val = float(s_fit.get(f"A_val_{volt_str}", s_fit.get(f"A_val{suffix}", s_fit.get("A_val", 1.0))))
    return float(s_fit[p_key]), 10.0 ** float(s_fit[g_key]), a_val


def build_fit_param_subtitle(tau_fit, s_fit, volt_str=None, voltages=None):
    """Formats concise parameter banner supporting Single, Joint, and Hybrid (per-voltage S) tables."""
    parts = []
    if tau_fit:
        p_t = float(tau_fit["p_tau_D"])
        g_t = 10.0 ** float(tau_fit["log10_G1_MHz"])
        g_t_str = f"{g_t*1e3:.1f} kHz" if g_t < 0.1 else f"{g_t:.2f} MHz"
        parts.append(rf"$p_	au={p_t:.1f}$ D, $\Gamma_1^	au={g_t_str}$")

    if s_fit:
        if volt_str is not None:
            trip = _extract_s_triplet(s_fit, volt_str=volt_str)
            if trip is not None:
                p_s, g_s, a_v = trip
                parts.append(rf"$p_S={p_s:.1f}$ D, $\Gamma_1^S={g_s*1e-3:.2f}$ GHz, $A={a_v:.3f}$")
        elif "p_s_D" in s_fit:
            trip = _extract_s_triplet(s_fit, volt_str=None)
            if trip is not None:
                p_s, g_s, a_v = trip
                parts.append(rf"$p_S={p_s:.1f}$ D, $\Gamma_1^S={g_s*1e-3:.2f}$ GHz, $A={a_v:.3f}$")
        elif voltages:
            for v in voltages:
                trip = _extract_s_triplet(s_fit, volt_str=v)
                if trip is not None:
                    p_s, g_s, a_v = trip
                    parts.append(rf"{v}: $p_S={p_s:.0f}$ D, $\Gamma_1^S={g_s*1e-3:.2f}$ GHz")

    return "  |  ".join(parts)


def prepare_fit_df(df_raw, tan_bg):
    df = df_raw.copy()
    df.columns = df.columns.str.strip()
    df["y_bg"] = float(tan_bg)
    df["y_model"] = df["y_bg"] + df["y_tau"] + df["y_S"]
    df["resid"] = df["y_exp"] - df["y_model"]
    return df


def print_fit_residual_summary(df_by_volt, sweep_cut, pwr_min, pwr_max):
    print("\n=== FINAL FULL-MODEL RESIDUAL SUMMARY (y_exp - [y_bg + y_tau + y_S]) ===")
    hdr = (
        f"{'Voltage':<8s} | {'Window':<18s} | {'N':>4s} | "
        f"{'RMS (ppm)':>10s} | {'Max|r| (ppm)':>12s} | {'Med Bias (ppm)':>14s}"
    )
    print(hdr)
    print("-" * len(hdr))
    for v_str, df_v in df_by_volt.items():
        m_pwr = (df_v["power"] >= pwr_min - 1e-6) & (df_v["power"] <= pwr_max + 1e-6)
        v_nu = df_v["V_bias"].to_numpy(dtype=np.float64) * df_v["bias_frequency"].to_numpy(dtype=np.float64)
        res_ppm = df_v["resid"].to_numpy(dtype=np.float64) * 1e6
        windows = [
            ("ALL sweeps", m_pwr),
            (f"TAU (V*nu<={sweep_cut:g})", m_pwr & (v_nu <= sweep_cut)),
            ("Mid (cut..1.2M)", m_pwr & (v_nu > sweep_cut) & (v_nu < 1.2e6)),
            ("High (V*nu>=1.2M)", m_pwr & (v_nu >= 1.2e6)),
        ]
        for w_name, wm in windows:
            if not np.any(wm):
                continue
            r = res_ppm[wm]
            print(
                f"{v_str:<8s} | {w_name:<18s} | {len(r):>4d} | "
                f"{np.sqrt(np.mean(r ** 2)):>10.4f} | {np.max(np.abs(r)):>12.4f} | {np.median(r):>+14.4f}"
            )
        print("-" * len(hdr))


def _draw_fit_row(ax_fit, ax_res, df_volt, cmap, norm, sweep_cut, pwr_min, pwr_max, stride, row_label=None):
    df_pos = df_volt[
        (df_volt["dE_dt"] > 0.0)
        & (df_volt["power"] >= pwr_min - 1e-6)
        & (df_volt["power"] <= pwr_max + 1e-6)
    ].sort_values(by="dE_dt")

    uniq_p = np.sort(df_pos["power"].unique())
    stride = max(1, int(stride))
    overlay_p = set(uniq_p[::stride])
    if len(uniq_p) > 0:
        overlay_p.add(uniq_p[-1])

    for P in uniq_p:
        subset = df_pos[df_pos["power"] == P]
        x_edot = subset["dE_dt"].to_numpy() * 1e-6
        color = cmap(norm(P))

        if P in overlay_p:
            ax_fit.plot(x_edot, subset["y_exp"].to_numpy() * 1e6, ls="None", marker="o", ms=4.2, color=color, alpha=0.85)
            ax_fit.plot(x_edot, subset["y_model"].to_numpy() * 1e6, ls="-", lw=1.5, color=color, alpha=0.95)

        ax_res.plot(x_edot, subset["resid"].to_numpy() * 1e6, ls="-", marker="o", ms=3.2, lw=1.0, color=color, alpha=0.85)

    tan_bg_ppm = float(df_pos["y_bg"].iloc[0]) * 1e6 if not df_pos.empty else np.nan
    if np.isfinite(tan_bg_ppm):
        ax_fit.axhline(tan_bg_ppm, color="dimgray", ls=":", lw=1.2, alpha=0.85)

    if FIT_SHOW_TAU_CUT and not df_pos.empty and np.isfinite(sweep_cut):
        v_nu_pos = df_pos["V_bias"].to_numpy() * df_pos["bias_frequency"].to_numpy()
        valid_r = v_nu_pos > 0.0
        if np.any(valid_r):
            scale_edot = float(np.median(df_pos["dE_dt"].to_numpy()[valid_r] / v_nu_pos[valid_r]))
            edot_cut = sweep_cut * scale_edot * 1e-6
            ax_fit.axvline(edot_cut, color="dimgray", ls="-.", lw=1.1, alpha=0.75)
            ax_res.axvline(edot_cut, color="dimgray", ls="-.", lw=1.1, alpha=0.75)

    ax_res.axhline(0.0, color="k", ls="--", lw=1.0, alpha=0.75)

    if not df_pos.empty:
        r_all = df_pos["resid"].to_numpy() * 1e6
        v_nu = df_pos["V_bias"].to_numpy() * df_pos["bias_frequency"].to_numpy()
        m_tau = v_nu <= sweep_cut
        m_hi = v_nu >= 1.2e6
        lines = [f"All RMS: {np.sqrt(np.mean(r_all ** 2)):.3f} ppm"]
        if np.any(m_tau):
            lines.append(rf"$\tau$-cut RMS: {np.sqrt(np.mean(r_all[m_tau] ** 2)):.3f} ppm")
        if np.any(m_hi):
            lines.append(rf"High-$\nu$ RMS: {np.sqrt(np.mean(r_all[m_hi] ** 2)):.3f} ppm")
        ax_res.text(
            0.02, 0.96, "\n".join(lines),
            transform=ax_res.transAxes, va="top", ha="left", fontsize=11.5,
            bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="0.75", alpha=0.88),
        )

    for ax in (ax_fit, ax_res):
        ax.set_xscale("log")
        ax.grid(True, which="both", alpha=0.25)
        ax.tick_params(labelsize=15)

    if row_label:
        ax_fit.set_ylabel(f"{row_label}\n" + r"$\tan\delta$ ($\times 10^6$)", fontsize=18, fontweight="bold")
        ax_res.set_ylabel(r"$\Delta\tan\delta$ ($\times 10^6$)", fontsize=16)


def plot_final_fit_single(df, save_path, sweep_cut, pwr_min, pwr_max, stride, title_tag="", subtitle=""):
    p_vals = df["power"][(df["power"] >= pwr_min - 1e-6) & (df["power"] <= pwr_max + 1e-6)].unique()
    cmap = cm.plasma
    norm = mcolors.Normalize(vmin=float(np.min(p_vals)), vmax=float(np.max(p_vals)))
    sm = cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])

    fig, (ax_fit, ax_res) = plt.subplots(1, 2, sharex=True, figsize=[18, 8.2])
    _draw_fit_row(ax_fit, ax_res, df, cmap, norm, sweep_cut, pwr_min, pwr_max, stride)

    ax_fit.plot([], [], "ko", ms=5, label="Experiment")
    ax_fit.plot([], [], "k-", lw=1.6, label=r"Model ($\tan_{\mathrm{bg}} + y_\tau + y_S$)")
    ax_fit.plot([], [], color="dimgray", ls=":", lw=1.3, label=r"$\tan_{\mathrm{bg}}$")
    if FIT_SHOW_TAU_CUT:
        ax_fit.plot([], [], color="dimgray", ls="-.", lw=1.2, label=rf"$\tau$-fit cut ($V\nu={sweep_cut:g}$)")
    ax_fit.legend(loc="upper left", fontsize=11.5, framealpha=0.9)

    ax_fit.set_title("Total Loss Tangent: Data vs. Two-TLS Model", fontsize=18, fontweight="bold")
    ax_res.set_title(r"Residuals ($y_{\mathrm{exp}} - y_{\mathrm{model}}$)", fontsize=18, fontweight="bold")
    ax_fit.set_ylabel(r"$\tan\delta$ ($\times 10^6$)", fontsize=18)
    ax_res.set_ylabel(r"$\Delta\tan\delta$ ($\times 10^6$)", fontsize=18)
    fig.supxlabel(r"$\dot{E}_{\mathrm{DC}}$ [V/($\mu$m$\cdot$s)]", fontsize=19)

    suffix = f" [{title_tag}]" if title_tag else ""
    main_title = f"Two-TLS Global Fit Verification{suffix}"
    if subtitle:
        main_title = f"{main_title}\n{subtitle}"
    fig.suptitle(main_title, fontsize=19, fontweight="bold", y=0.99)

    fig.subplots_adjust(right=0.90, top=0.87, wspace=0.18)
    cbar_ax = fig.add_axes([0.92, 0.12, 0.018, 0.74])
    cbar = fig.colorbar(sm, cax=cbar_ax)
    cbar.set_label("Drive Power (dBm)", fontsize=18)
    cbar.ax.tick_params(labelsize=15)

    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Final fit plot saved to: {save_path}")


def plot_final_fit_multi(df_by_volt, save_path, sweep_cut, pwr_min, pwr_max, stride, route_label="Joint", title_tag="", subtitle=""):
    n_v = len(df_by_volt)
    all_p = np.concatenate([
        d["power"][(d["power"] >= pwr_min - 1e-6) & (d["power"] <= pwr_max + 1e-6)].unique()
        for d in df_by_volt.values()
    ])
    cmap = cm.plasma
    norm = mcolors.Normalize(vmin=float(np.min(all_p)), vmax=float(np.max(all_p)))
    sm = cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])

    fig, axes = plt.subplots(n_v, 2, sharex=True, sharey="col", figsize=[18, 6.2 * n_v], squeeze=False)

    for row_idx, (v_str, df_v) in enumerate(df_by_volt.items()):
        ax_fit, ax_res = axes[row_idx]
        _draw_fit_row(ax_fit, ax_res, df_v, cmap, norm, sweep_cut, pwr_min, pwr_max, stride, row_label=v_str)
        if row_idx == 0:
            ax_fit.plot([], [], "ko", ms=5, label="Experiment")
            ax_fit.plot([], [], "k-", lw=1.6, label=r"Model ($\tan_{\mathrm{bg}} + y_\tau + y_S$)")
            ax_fit.plot([], [], color="dimgray", ls=":", lw=1.3, label=r"$\tan_{\mathrm{bg}}$")
            if FIT_SHOW_TAU_CUT:
                ax_fit.plot([], [], color="dimgray", ls="-.", lw=1.2, label=rf"$\tau$-fit cut ($V\nu={sweep_cut:g}$)")
            ax_fit.legend(loc="upper left", fontsize=11.5, framealpha=0.9)
            ax_fit.set_title("Total Loss Tangent: Data vs. Two-TLS Model", fontsize=18, fontweight="bold")
            ax_res.set_title(r"Residuals ($y_{\mathrm{exp}} - y_{\mathrm{model}}$)", fontsize=18, fontweight="bold")

    fig.supxlabel(r"$\dot{E}_{\mathrm{DC}}$ [V/($\mu$m$\cdot$s)]", fontsize=19)
    volt_title = " + ".join(df_by_volt.keys())
    prefix = f"{title_tag} — " if title_tag else ""
    main_title = f"{route_label} Two-TLS Fit Verification ({prefix}{volt_title})"
    if subtitle:
        main_title = f"{main_title}\n{subtitle}"
    fig.suptitle(main_title, fontsize=19, fontweight="bold", y=0.985)

    fig.subplots_adjust(right=0.90, top=0.90, hspace=0.12, wspace=0.16)
    cbar_ax = fig.add_axes([0.92, 0.11, 0.018, 0.78])
    cbar = fig.colorbar(sm, cax=cbar_ax)
    cbar.set_label("Drive Power (dBm)", fontsize=18)
    cbar.ax.tick_params(labelsize=15)

    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Multi-voltage final fit plot saved to: {save_path}")


# =====================================
# 6. CLI EXECUTION
# =====================================
def parse_args():
    p = argparse.ArgumentParser(description="Plot raw/cleaned data, separated TLS components, or final Two-TLS fits.")
    p.add_argument(
        "--mode",
        choices=["data", "comp", "fit"],
        default=os.environ.get("PLOT_MODE", "fit"),
        help="Pipeline stage to plot: 'data' (clean + spike filter), 'comp' (tau/S separation), or 'fit' (final residuals).",
    )
    p.add_argument("--no-filter", action="store_true", help="Disable high-power spike filter in --mode data.")
    p.add_argument("--vs-nu", action="store_true", help="Plot against bias frequency nu instead of nu/n_ph in --mode data.")
    p.add_argument("--stride", type=int, default=FIT_POWER_STRIDE, help="Power stride on Data/Fit overlay (default: 2).")
    p.add_argument("--pwr-min", type=float, default=None, help="Override minimum drive power (dBm) for --mode fit.")
    p.add_argument("--pwr-max", type=float, default=None, help="Override maximum drive power (dBm) for --mode fit.")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    cfg = get_paths()

    is_joint = cfg["is_joint"]
    is_hybrid = cfg.get("is_hybrid", False)
    route_label = "Hybrid" if is_hybrid else ("Joint" if is_joint else "Single")
    target_voltages = cfg["voltages"]
    comp_dir = Path(cfg["comp_dir"])
    final_dir = Path(cfg["comparison_dir"])
    volt_tag = cfg["volt_tag"]
    pass_tag = cfg["pass_tag"]

    pwr_min = args.pwr_min if args.pwr_min is not None else float(cfg["analysis"].get("plot_pwr_min", FIT_PWR_MIN))
    pwr_max = args.pwr_max if args.pwr_max is not None else float(cfg["analysis"].get("plot_pwr_max", FIT_PWR_MAX))

    if args.mode == "data":
        for v_str in target_voltages:
            v_cfg = get_paths(volt=v_str)
            raw_p = Path(v_cfg["raw_csv"])
            if not raw_p.exists():
                print(f"[SKIP] Missing raw CSV for {v_str}: {raw_p}")
                continue
            plot_raw_data(
                raw_p,
                Path(v_cfg["data_dir"]) / "Plots" / ("Raw_vs_nu_Plot.png" if args.vs_nu else "xi_Plot.png"),
                v_cfg["data_dir"],
                title_tag=f"{v_cfg['resonator']} — {v_str}",
                apply_filter=not args.no_filter,
                vs_xi=not args.vs_nu,
            )

    elif args.mode == "comp":
        plots_dir = comp_dir / "Plots"
        if is_joint:
            df_by_volt = {}
            combined_df = None
            for v_str in target_voltages:
                slice_csv = comp_dir / f"processed_compute_{v_str}.csv"
                if slice_csv.exists():
                    df_v = pd.read_csv(slice_csv)
                    df_v.columns = df_v.columns.str.strip()
                else:
                    if combined_df is None:
                        combined_df = pd.read_csv(cfg["processed_csv"])
                        combined_df.columns = combined_df.columns.str.strip()
                    df_v = combined_df[combined_df["voltage"].astype(str) == v_str].copy()

                df_by_volt[v_str] = df_v
                plot_processed_data(
                    df_v,
                    plots_dir / f"Comp_Plot_{v_str}.png",
                    title_tag=f"{volt_tag} ({pass_tag}) — {v_str}",
                )
            plot_processed_multi(
                df_by_volt,
                plots_dir / f"Comp_Plot_{route_label}.png",
                route_label=f"{route_label} ({pass_tag})",
            )
        else:
            df_single = pd.read_csv(cfg["processed_csv"])
            df_single.columns = df_single.columns.str.strip()
            plot_processed_data(df_single, plots_dir / "Comp_Plot.png", title_tag=f"{volt_tag} ({pass_tag})")

    elif args.mode == "fit":
        tau_fit = get_fitted_stage_params("tau_results")
        s_fit = get_fitted_stage_params("s_tls_results")
        sweep_cut = float(cfg["tau"].get("sweep_cut_VHz", 1650.0))
        res_tag = f"{cfg['material']} {cfg['resonator']} ({pass_tag})"
        subtitle = build_fit_param_subtitle(tau_fit, s_fit, voltages=target_voltages)

        if is_joint:
            df_by_volt = {}
            combined_df = None
            for v_str in target_voltages:
                slice_csv = comp_dir / f"final_results_{v_str}.csv"
                if slice_csv.exists():
                    df_raw = pd.read_csv(slice_csv)
                    df_raw.columns = df_raw.columns.str.strip()
                else:
                    if combined_df is None:
                        combined_df = pd.read_csv(cfg["final_csv"])
                        combined_df.columns = combined_df.columns.str.strip()
                    df_raw = combined_df[combined_df["voltage"].astype(str) == v_str].copy()

                df_v = prepare_fit_df(df_raw, get_tan_bg(tau_fit, v_str))
                df_by_volt[v_str] = df_v

                sub_v = build_fit_param_subtitle(tau_fit, s_fit, volt_str=v_str)
                plot_final_fit_single(
                    df_v,
                    final_dir / f"{volt_tag}_Plot_{v_str}.png",
                    sweep_cut,
                    pwr_min,
                    pwr_max,
                    args.stride,
                    title_tag=f"{res_tag} | {volt_tag} — {v_str}",
                    subtitle=sub_v,
                )

            print_fit_residual_summary(df_by_volt, sweep_cut, pwr_min, pwr_max)
            plot_final_fit_multi(
                df_by_volt,
                final_dir / f"{volt_tag}_Plot.png",
                sweep_cut,
                pwr_min,
                pwr_max,
                args.stride,
                route_label=route_label,
                title_tag=res_tag,
                subtitle=subtitle,
            )
        else:
            df_raw = pd.read_csv(cfg["final_csv"])
            df_raw.columns = df_raw.columns.str.strip()
            v_str = target_voltages[0]
            df_single = prepare_fit_df(df_raw, get_tan_bg(tau_fit, v_str))

            print_fit_residual_summary({v_str: df_single}, sweep_cut, pwr_min, pwr_max)
            plot_final_fit_single(
                df_single,
                final_dir / f"{volt_tag}_Plot.png",
                sweep_cut,
                pwr_min,
                pwr_max,
                args.stride,
                title_tag=f"{res_tag} — {volt_tag}",
                subtitle=subtitle,
            )
