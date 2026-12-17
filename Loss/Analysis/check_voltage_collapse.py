from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

# ==========================================
# 1. CONFIGURATION — SET YOUR 6427 MHz CSVs
# ==========================================
data_dir = Path(__file__).resolve().parents[1] / "Data" / "Al-Sapp" / "6789_MHz"

DATASETS = {
    3.0:  data_dir / "3V" / "resonator_data_clean.csv",
    5.0:  data_dir / "5V" / "resonator_data_clean.csv",
    # 10.0: data_dir / "10V" / "resonator_data_clean.csv",
}

# Sweep-rate ceiling (V_bias * nu, in V*Hz) to isolate the tau-TLS branch
# (e.g., 5 V * 9702 Hz ≈ 4.85e4 V*Hz; lower this if S-TLS still leaks in)
SWEEP_CUTOFF_VHZ = 1600.0

# Photon-number ceiling for Panel 2 (checks S-TLS turn-on at unsaturated AC power)
LOW_NPH_MAX = 10.0

COLORS = {3.0: "#1f77b4", 5.0: "#d62728"}#, 10.0: "#2ca02c"}
MARKERS = {3.0: "o", 5.0: "s"}#, 10.0: "^"}


# ==========================================
# 2. LOAD & PREPARE DATA
# ==========================================
dfs = {}
print("=" * 74)
print("6427 MHz MULTI-VOLTAGE COLLAPSE CHECK")
print("=" * 74)

for v_bias, path in sorted(DATASETS.items()):
    df = pd.read_csv(path)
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

    sub = df[df["V_nu"] <= SWEEP_CUTOFF_VHZ]
    print(
        f"  {v_bias:4.1f} V | N={len(df):4d} (tau-cut: {len(sub):4d}) | "
        f"nu=[{df['bias_frequency'].min():.3g}, {df['bias_frequency'].max():.3g}] Hz | "
        f"tan_d=[{df['loss_tangent'].min()*1e6:.2f}, {df['loss_tangent'].max()*1e6:.2f}]e-6"
    )


# ==========================================
# 3. QUANTITATIVE HORIZONTAL COLLAPSE FIT
# ==========================================
def binned_tau_curve(df, n_bins=35):
    sub = df[df["V_nu"] <= SWEEP_CUTOFF_VHZ]
    log_x = np.log10(sub["x_lz"].values)
    y = sub["loss_tangent"].values * 1e6
    edges = np.linspace(log_x.min(), log_x.max(), n_bins + 1)
    bx, by = [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (log_x >= lo) & (log_x < hi)
        if np.sum(m) >= 2:
            bx.append(np.median(log_x[m]))
            by.append(np.median(y[m]))
    return np.array(bx), np.array(by)

print("\n[HORIZONTAL COLLAPSE vs 5.0 V REFERENCE ON TAU-BRANCH]")
if 5.0 in dfs:
    x_ref, y_ref = binned_tau_curve(dfs[5.0])
    # Focus on the rising transition region (15%–85% of tau-branch span)
    y_lo = y_ref.min() + 0.15 * (y_ref.max() - y_ref.min())
    y_hi = y_ref.min() + 0.85 * (y_ref.max() - y_ref.min())

    for v_bias, df in sorted(dfs.items()):
        if v_bias == 5.0:
            continue
        x_cur, y_cur = binned_tau_curve(df)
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
            return np.mean((y_cur[trans][in_bounds] - y_interp) ** 2)

        res = minimize_scalar(loss_shift, bounds=(-1.0, 1.0), method="bounded")
        alpha = 10.0 ** res.x
        rmse = np.sqrt(res.fun)
        print(
            f"  {v_bias:4.1f} V vs 5.0 V: optimal horizontal scale = {alpha:.3f}x "
            f"(RMSE = {rmse:.3f}e-6)  [1.000x = perfect linear V_bias scaling]"
        )


# ==========================================
# 4. OVERLAY PLOTS
# ==========================================
fig, axes = plt.subplots(1, 2, figsize=(14, 5.8))

# --- Panel 1: tau-TLS Collapse vs (V_bias * nu) / n_ph ---
ax = axes[0]
for v_bias, df in sorted(dfs.items()):
    c, mk = COLORS[v_bias], MARKERS[v_bias]
    tau_mask = df["V_nu"] <= SWEEP_CUTOFF_VHZ
    # Background: points above cutoff (S-TLS fanning)
    ax.scatter(
        df.loc[~tau_mask, "x_lz"],
        df.loc[~tau_mask, "loss_tangent"] * 1e6,
        color=c, marker=mk, s=10, alpha=0.12, linewidths=0,
    )
    # Foreground: points below cutoff (tau-TLS branch)
    ax.scatter(
        df.loc[tau_mask, "x_lz"],
        df.loc[tau_mask, "loss_tangent"] * 1e6,
        color=c, marker=mk, s=22, alpha=0.75, edgecolors="none",
        label=f"{v_bias:g} V (V·ν ≤ {SWEEP_CUTOFF_VHZ:.1e})",
    )

ax.set_xscale("log")
ax.set_xlabel(r"$(V_{\mathrm{bias}} \cdot \nu) / n_{\mathrm{ph}}$  [V·Hz / photon]", fontsize=12)
ax.set_ylabel(r"$\tan\delta \times 10^6$", fontsize=12)
ax.set_title(r"$\tau$-TLS Collapse Check", fontsize=13)
ax.grid(True, which="both", alpha=0.25)
ax.legend(fontsize=9, loc="upper left")

# --- Panel 2: S-TLS Turn-On Collapse vs (V_bias * nu) at Low Power ---
ax = axes[1]
for v_bias, df in sorted(dfs.items()):
    c, mk = COLORS[v_bias], MARKERS[v_bias]
    low_p = df[df["photon_number"] <= LOW_NPH_MAX]
    if low_p.empty:
        # Fallback to lowest 5 drive powers if n_ph never drops below LOW_NPH_MAX
        p_cut = np.sort(df["drive_power"].unique())[:5].max()
        low_p = df[df["drive_power"] <= p_cut]

    # Average across the unsaturated low-power points at each bias frequency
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
        label=f"{v_bias:g} V (n_ph ≤ {LOW_NPH_MAX:g})",
    )

ax.axvline(SWEEP_CUTOFF_VHZ, color="k", ls="--", lw=1.2, label=f"Cutoff = {SWEEP_CUTOFF_VHZ:.1e} V·Hz")
ax.set_xscale("log")
ax.set_xlabel(r"$V_{\mathrm{bias}} \cdot \nu$  [V·Hz]", fontsize=12)
ax.set_ylabel(r"Unsaturated $\tan\delta \times 10^6$", fontsize=12)
ax.set_title(r"$S$-TLS Turn-On Collapse & Cutoff Check", fontsize=13)
ax.grid(True, which="both", alpha=0.25)
ax.legend(fontsize=9, loc="upper left")

plt.tight_layout()
plt.savefig(data_dir / "6789MHz_voltage_collapse.png", dpi=200)
plt.show()
