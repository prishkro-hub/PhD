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
if not SCRIPTS_DIR.exists():
    SCRIPTS_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPTS_DIR))

from project_config import get_paths

cfg = get_paths()

IS_JOINT = cfg["is_joint"]
TARGET_VOLTAGES = cfg["voltages"]
DATA_DIR = cfg["data_dir"]
COMP_DIR = cfg["comp_dir"]
FINAL_DIR = cfg["comparison_dir"]
VOLT_TAG = cfg["volt_tag"]  # e.g., "5V" or "Joint_3V_5V"

PLOT_MODE = "comp"  # Choose from: "data", "comp", "fit"

# --- High-Power Spike Filter Settings (Used in PLOT_MODE == "data") ---
APPLY_FILTER = True
SHOW_EXCISED_POINTS = True   # Marks dropped spikes with red 'x' on Raw_Plot.png
PLOT_DATA_VS_XI = True       # True: nu / n_ph; False: bias_frequency (Hz)

ANCHOR_MIN_PWR = -35.0       # dBm
ANCHOR_MAX_PWR = -27.0       # Powers <= -27 dBm form the clean upper ceiling
EPS_PPM = 0.25               # VNA jitter tolerance (ppm)
MIN_SLOPE_FRAC = 0.20        # Min fractional rise vs. anchor during steep S-TLS climb
MAX_SLOPE_FRAC = 1.20        # Max fractional rise vs. anchor over any frequency step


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
    y_mat = piv.to_numpy() * 1e6  # Evaluate in ppm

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

        # Pass A: Cannot exceed the clean anchor ceiling (-27 dBm)
        for k in range(n_f):
            if is_clean[i, k] and (y_curve[k] > y_ceil[k] + EPS_PPM):
                is_clean[i, k] = False

        # Pass B: Along-trace frequency monotonicity, spike lookahead, and slope bounds
        valid_ks = np.where(is_clean[i, :])[0]
        if len(valid_ks) == 0:
            continue
        last_valid_k = valid_ks[0]

        for k in range(last_valid_k + 1, n_f):
            if not is_clean[i, k]:
                continue
            y_prev = y_curve[last_valid_k]
            ref_dy = y_anchor_curve[k] - y_anchor_curve[last_valid_k]

            # 1. Lookahead for interior upward spikes
            future_candidates = [
                m for m in range(k + 1, n_f)
                if is_clean[i, m] and (y_curve[m] >= y_prev - EPS_PPM)
            ]
            if any(y_curve[k] > y_curve[m] + EPS_PPM for m in future_candidates):
                is_clean[i, k] = False
                continue

            # 2. Downward plunge or high-frequency stagnation check
            min_dy = MIN_SLOPE_FRAC * max(ref_dy - 0.5, 0.0)
            if (y_curve[k] - y_prev) < min_dy - EPS_PPM:
                is_clean[i, k] = False
                continue

            # 3. Excessive upward flare check
            if (y_curve[k] - y_prev) > max(MAX_SLOPE_FRAC * ref_dy, ref_dy + 0.5):
                is_clean[i, k] = False
                continue

            last_valid_k = k

        # Pass C: Cross-power monotonicity against running ceiling from lower powers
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
def plot_raw_data(input_file, save_path, out_data_dir, title_tag=""):
    """Filters corrupted high-power points, exports clean CSV, and plots sweeps."""
    df = pd.read_csv(input_file)
    df.columns = df.columns.str.strip()

    clean_csv_out = Path(out_data_dir) / "resonator_data_clean.csv"
    excised_csv_out = Path(out_data_dir) / "resonator_data_excised.csv"

    if APPLY_FILTER:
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
                win_tag = "FIT [-35,-11]" if (-35.0 <= pwr <= -11.0) else "HIGH (>-11)"  # type: ignore
                cnt_str = f"{len(grp)}/{n_total_freqs}"
                pts_str = ", ".join(
                    f"{row['bias_frequency']:.0f} Hz ({row['loss_tangent']*1e6:.2f} ppm)"
                    for _, row in grp.iterrows()
                )
                print(f"{pwr:>7.1f} dBm   | {win_tag:<13} | {cnt_str:<8} | {pts_str}")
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
            x_vals = (
                subset["bias_frequency"] / subset["photon_number"]
                if PLOT_DATA_VS_XI
                else subset["bias_frequency"]
            )
            ax.plot(x_vals, subset["loss_tangent"] * 1e6, color=color, marker="o", markersize=4, linewidth=1.5)

            if APPLY_FILTER and SHOW_EXCISED_POINTS and not df_dropped.empty:
                drop_sub = df_dropped[df_dropped["drive_power"] == P]
                if not drop_sub.empty:
                    x_drop = (
                        drop_sub["bias_frequency"] / drop_sub["photon_number"]
                        if PLOT_DATA_VS_XI
                        else drop_sub["bias_frequency"]
                    )
                    ax.scatter(
                        x_drop,
                        drop_sub["loss_tangent"] * 1e6,
                        color="crimson",
                        marker="x",
                        s=55,
                        linewidths=1.5,
                        zorder=5,
                    )

    if APPLY_FILTER and SHOW_EXCISED_POINTS and not df_dropped.empty:
        ax.scatter([], [], color="crimson", marker="x", s=55, label="Excised Spike/Plunge")
        ax.legend(loc="upper left", fontsize=14)

    ax.set_xscale("log")
    ax.set_xlabel(
        r"$\nu / n_{\mathrm{ph}}$ (Hz / photon)" if PLOT_DATA_VS_XI else r"Bias Voltage Frequency $\nu$ (Hz)",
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
    """Plots a single voltage's tau-TLS and clamped S-TLS curves onto (ax1, ax2)."""
    df_sorted = df_volt.sort_values(by="dE_dt")
    for P in np.sort(df_sorted["power"].unique()):
        if 7 >= P > -110:
            subset = df_sorted[df_sorted["power"] == P]
            color = cmap(norm(P))
            ax1.plot(
                subset["dE_dt"] * 1e-6,
                subset["y_tau"] * 1e6,
                color=color,
                marker="s",
                markersize=4,
                linewidth=1.0,
            )
            ax2.plot(
                subset["dE_dt"] * 1e-6,
                subset["y_S"] * 1e6,
                color=color,
                marker="o",
                markersize=4,
                linewidth=1.0,
            )

    ax1.set_xscale("log")
    ax2.set_xscale("log")
    ax1.tick_params(labelsize=15)
    ax2.tick_params(labelsize=15)
    if row_label:
        ax1.set_ylabel(f"{row_label}\n" + r"$\tan\delta$ ($\times 10^6$)", fontsize=18)


def plot_processed_data(df, save_path, title_tag=""):
    """Plots separated tau-TLS and clamped S-TLS components for a single voltage dataframe."""
    unique_powers = np.sort(df["power"].unique())
    cmap = cm.plasma
    norm = mcolors.Normalize(vmin=unique_powers.min(), vmax=unique_powers.max())
    sm = cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])

    fig, (ax1, ax2) = plt.subplots(1, 2, sharex=True, sharey=True, figsize=[16, 9])
    suffix = f" [{title_tag}]" if title_tag else ""
    fig.suptitle(f"Separated TLS Components vs Bias Sweep Rate{suffix}", fontsize=24, fontweight="bold")
    fig.supxlabel(r"$\dot{E}_{DC}$ ($V/(\mu m\cdot s)$)", fontsize=20)
    fig.supylabel(r"$\tan\delta$ ($\times 10^6$)", fontsize=20)

    _draw_comp_row(ax1, ax2, df, cmap, norm)

    ax1.set_title(r"$\tau$-TLS Component", fontsize=20)
    ax2.set_title("Clamped S-TLS Component", fontsize=20)

    cbar = fig.colorbar(sm, ax=ax2, aspect=30, pad=0.03)
    cbar.set_label("Drive Power (dBm)", fontsize=20)
    cbar.ax.tick_params(labelsize=16)

    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=300)
    plt.close(fig)
    print(f"Processed data plot saved to: {save_path}")


def plot_processed_joint(df_by_volt, save_path):
    """Stacks each voltage's (tau-TLS, S-TLS) panels into one shared-axis joint comparison figure."""
    n_v = len(df_by_volt)
    all_powers = np.concatenate([d["power"].unique() for d in df_by_volt.values()])
    cmap = cm.plasma
    norm = mcolors.Normalize(vmin=all_powers.min(), vmax=all_powers.max())
    sm = cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])

    fig, axes = plt.subplots(n_v, 2, sharex=True, sharey=True, figsize=[16, 6.2 * n_v], squeeze=False)
    volt_title = " + ".join(df_by_volt.keys())
    fig.suptitle(f"Joint Separated TLS Components ({volt_title})", fontsize=24, fontweight="bold")
    fig.supxlabel(r"$\dot{E}_{DC}$ ($V/(\mu m\cdot s)$)", fontsize=20)

    for row_idx, (v_str, df_v) in enumerate(df_by_volt.items()):
        ax1, ax2 = axes[row_idx]
        _draw_comp_row(ax1, ax2, df_v, cmap, norm, row_label=v_str)
        if row_idx == 0:
            ax1.set_title(r"$\tau$-TLS Component", fontsize=20)
            ax2.set_title("Clamped S-TLS Component", fontsize=20)

    fig.subplots_adjust(right=0.90, top=0.92, hspace=0.10, wspace=0.06)
    cbar_ax = fig.add_axes([0.92, 0.12, 0.018, 0.78])
    cbar = fig.colorbar(sm, cax=cbar_ax)
    cbar.set_label("Drive Power (dBm)", fontsize=20)
    cbar.ax.tick_params(labelsize=16)

    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Joint processed plot saved to: {save_path}")


# =====================================
# 5. EXECUTION
# =====================================
if __name__ == "__main__":
    if PLOT_MODE == "data":
        for v_str in TARGET_VOLTAGES:
            v_cfg = get_paths(volt=v_str)
            plot_raw_data(
                v_cfg["raw_csv"],
                v_cfg["data_dir"] / "Plots" / "xi_Plot.png",
                v_cfg["data_dir"],
                title_tag=v_str,
            )

    elif PLOT_MODE == "comp":
        plots_dir = COMP_DIR / "Plots"
        if IS_JOINT:
            df_by_volt = {}
            combined_df = None
            for v_str in TARGET_VOLTAGES:
                slice_csv = COMP_DIR / f"processed_compute_{v_str}.csv"
                if slice_csv.exists():
                    df_v = pd.read_csv(slice_csv)
                    df_v.columns = df_v.columns.str.strip()
                else:
                    if combined_df is None:
                        combined_df = pd.read_csv(cfg["processed_csv"])
                        combined_df.columns = combined_df.columns.str.strip()
                    df_v = combined_df[combined_df["voltage"].astype(str) == v_str].copy()

                df_by_volt[v_str] = df_v
                plot_processed_data(df_v, plots_dir / f"Comp_Plot_{v_str}.png", title_tag=f"{VOLT_TAG} — {v_str}")

            plot_processed_joint(df_by_volt, plots_dir / "Comp_Plot_Joint.png")
        else:
            df_single = pd.read_csv(cfg["processed_csv"])
            df_single.columns = df_single.columns.str.strip()
            plot_processed_data(df_single, plots_dir / "Comp_Plot.png", title_tag=VOLT_TAG)

    else:
        print(f"Final plotting mode not yet configured (target: {FINAL_DIR / f'{VOLT_TAG}_Plot.png'}).")
