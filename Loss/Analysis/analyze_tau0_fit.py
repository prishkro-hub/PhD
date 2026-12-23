import os
import sys

os.environ["HDF5_USE_FILE_LOCKING"] = "FALSE"
from pathlib import Path

import emcee
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

try:
    import corner
    CORNER_AVAILABLE = True
except ImportError:
    print("Warning: 'corner' module not found. Run 'pip install corner' for contour plots.")
    CORNER_AVAILABLE = False

# =====================================
# 1. DIRECTORY & CONFIGURATION
# =====================================
SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "Scripts"
if not (SCRIPTS_DIR / "project_config.py").exists():
    SCRIPTS_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPTS_DIR))
from project_config import get_paths, save_fitted_stage_params

cfg = get_paths()
N_WALKERS = 32
NDIM = 4
MANUAL_CUT = int(cfg["analysis"].get("manual_cut", 800))
MIN_BURN_IN = int(cfg["analysis"].get("min_burn_in", 500))
SAVE_TO_FITTED_TOML = True

MAX_DELTA_LOGPROB = 25.0
MAX_SIGMA = 4.0


# =====================================
# 2. WEED OUT STRAGGLERS & STUCK WALKERS
# =====================================
def detect_straggler_burnin(chain, buffer_steps=100, mad_limit=6.0):
    n_steps = chain.shape[0]
    tail_start = max(1, int(0.75 * n_steps))
    tail_samples = chain[tail_start:, :, :].reshape(-1, chain.shape[2])

    eq_med = np.median(tail_samples, axis=0)
    eq_mad = np.median(np.abs(tail_samples - eq_med), axis=0)
    eq_mad = np.where(eq_mad < 1e-12, 1.0, eq_mad)

    dev_per_step = np.max(np.abs(chain - eq_med[None, None, :]) / eq_mad[None, None, :], axis=(1, 2))
    out_of_eq = np.where(dev_per_step > mad_limit)[0]
    if len(out_of_eq) == 0:
        return 0

    last_bad_step = int(out_of_eq[-1])
    if last_bad_step < int(0.70 * n_steps):
        return min(n_steps - 100, last_bad_step + buffer_steps)
    return 0


def load_chain_data(chain_path, n_walkers=32, ndim=4):
    if not chain_path.exists():
        print(f"Error: Could not find {chain_path}. Skipping...")
        return None, None

    if chain_path.suffix in [".h5", ".hdf5"]:
        reader = emcee.backends.HDFBackend(str(chain_path), read_only=True)
        chain = reader.get_chain()
        log_probs = reader.get_log_prob()
        assert chain is not None
        print(f"Successfully loaded HDF5 backend from {chain_path.name} | Shape: {chain.shape}")
        return chain, log_probs

    df = pd.read_csv(chain_path)
    df.columns = df.columns.str.strip()
    # Match tan0_fit.py exact column order: [log_tan_bg, log_tan0, log_nc, beta]
    cols = ["log_tan_bg", "log_tan0", "log_nc", "beta"]
    if not all(c in df.columns for c in cols):
        print(f"Error: CSV missing required columns {cols}. Found: {df.columns.to_list()}")
        return None, None

    n_steps = len(df) // n_walkers
    df = df.iloc[: n_steps * n_walkers]
    chain = df[cols].values.reshape(n_steps, n_walkers, ndim)
    if "log_prob" in df.columns:
        log_probs = df["log_prob"].values.reshape(n_steps, n_walkers)
    else:
        log_probs = np.zeros((n_steps, n_walkers), dtype=np.float64)
    print(f"Successfully loaded CSV data from {chain_path.name} | Shape: {chain.shape}")
    return chain, log_probs


def prune_stuck_walkers(chain, log_probs, labels_text, max_delta_lp=25.0, param_sigma_thresh=4.0):
    half_idx = max(1, chain.shape[0] // 2)
    lp_half = log_probs[half_idx:, :]
    ch_half = chain[half_idx:, :, :]

    has_lp = bool(np.std(lp_half) > 0.0)
    if has_lp:
        walker_med_lp = np.median(lp_half, axis=0)
        ens_med_lp = np.median(walker_med_lp)
        delta_lp = ens_med_lp - walker_med_lp
        lp_mask = delta_lp <= max_delta_lp
        not_frozen = np.std(lp_half, axis=0) > 1e-8
    else:
        walker_med_lp = np.zeros(chain.shape[1])
        ens_med_lp = 0.0
        delta_lp = np.zeros(chain.shape[1])
        lp_mask = np.ones(chain.shape[1], dtype=bool)
        not_frozen = np.max(np.std(ch_half, axis=0), axis=1) > 1e-12

    walker_med_params = np.median(ch_half, axis=0)
    post_samples = ch_half.reshape(-1, ch_half.shape[2])
    post_med = np.median(post_samples, axis=0)
    post_sigma = 1.4826 * np.median(np.abs(post_samples - post_med), axis=0)
    post_sigma = np.where(post_sigma < 1e-12, 1.0, post_sigma)

    max_dev_sigma = np.max(np.abs(walker_med_params - post_med) / post_sigma, axis=1)
    param_mask = max_dev_sigma <= param_sigma_thresh

    good_mask = lp_mask & param_mask & not_frozen
    bad_indices = np.where(~good_mask)[0]

    if len(bad_indices) > 0:
        print(f"\n[PRUNING] Filtering out {len(bad_indices)} stuck walker(s): {bad_indices.tolist()}")
        for idx in bad_indices:
            reasons = []
            if not lp_mask[idx]:
                reasons.append(f"d_logP={delta_lp[idx]:.1f}")
            if not param_mask[idx]:
                reasons.append(f"max_dev={max_dev_sigma[idx]:.1f}sig")
            if not not_frozen[idx]:
                reasons.append("frozen")
            param_str = ", ".join(
                f"{lbl}={val:.3f}" for lbl, val in zip(labels_text, walker_med_params[idx])
            )
            print(
                f"   -> Walker {idx:2d} [{', '.join(reasons)}]: {param_str} "
                f"(med log_prob={walker_med_lp[idx]:.1f} vs ens={ens_med_lp:.1f})"
            )

    return chain[:, good_mask, :], log_probs[:, good_mask]


# =====================================
# 3. ANALYSIS & PLOTTING
# =====================================
def analyze_tau0_fit(v_cfg):
    fit_dir = Path(v_cfg["fit_dir"])
    plots_dir = fit_dir / "Plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    volt_tag = v_cfg["volt_tag"]
    plot_prefix = "tau_0"

    chain_file = fit_dir / "tan_0_fit.h5"
    if not chain_file.exists():
        chain_file = fit_dir / "tan_0_fit.csv"

    print(f"\n{'='*55}\nANALYZING TAN_0 BASELINE FIT [{v_cfg['resonator']} | {volt_tag}] ({chain_file.name})\n{'='*55}")

    chain, log_probs = load_chain_data(chain_file, N_WALKERS, NDIM)
    if chain is None:
        return None

    labels_text = ["log_tan_bg", "log_tan0", "log_nc", "beta"]
    units = ["", "", "", ""]
    plot_labels = [r"$\log_{10}\tan\delta_{bg}$", r"$\log_{10}\tan\delta_0$", r"$\log_{10} N_c$", r"$\beta$"]

    n_steps_total, n_walkers_loaded, _ = chain.shape

    if n_steps_total > MANUAL_CUT:
        chain = chain[MANUAL_CUT:, :, :]
        log_probs = log_probs[MANUAL_CUT:, :]
        print(f"\n[INFO] Sliced off first {MANUAL_CUT} warm-up steps ({chain.shape[0]} steps remaining).")

    chain, log_probs = prune_stuck_walkers(
        chain, log_probs, labels_text, max_delta_lp=MAX_DELTA_LOGPROB, param_sigma_thresh=MAX_SIGMA
    )

    straggler_cut = detect_straggler_burnin(chain)
    if straggler_cut > 0:
        chain = chain[straggler_cut:, :, :]
        log_probs = log_probs[straggler_cut:, :]
        manual_cut_eff = MANUAL_CUT + straggler_cut
        print(f"[AUTO-BURN] Trimmed {straggler_cut} additional straggler steps (total cut = {manual_cut_eff}).")
    else:
        manual_cut_eff = MANUAL_CUT

    n_steps, n_good_walkers, _ = chain.shape
    print(f"[INFO] Active ensemble: {n_good_walkers}/{n_walkers_loaded} walkers over {n_steps} steps.")

    try:
        tau_array = emcee.autocorr.integrated_time(chain, tol=0)
        max_tau = float(np.max(tau_array))
        print("\nAutocorrelation Times (tau):")
        for lbl, tau_val in zip(labels_text, tau_array):
            print(f"  {lbl:<12} : {tau_val:.2f} steps")
        rec_burn = int(5 * max_tau)
        rec_len = int(50 * max_tau)
        print("\nConvergence Diagnostics:")
        print(f" -> Recommended total burn-in : {rec_burn} steps")
        print(f" -> Recommended chain length  : {rec_len} steps")
        if n_steps + manual_cut_eff < rec_len:
            print(f"[WARNING] Chains shorter than 50*tau ({n_steps + manual_cut_eff} < {rec_len})")
        else:
            print(f"[SUCCESS] Chains well-converged! ({n_steps} post-cut steps)")
    except Exception as e:
        print(f"\n[WARNING] Could not calculate autocorrelation: {e}")
        max_tau = 0.0

    target_total_burn = max(MIN_BURN_IN, int(5 * max_tau))
    extra_burn = max(0, target_total_burn - manual_cut_eff)

    if n_steps <= extra_burn:
        print(f"[ERROR] Remaining chain ({n_steps}) shorter than extra burn-in ({extra_burn})")
        return None

    if extra_burn > 0:
        print(f"\nDiscarding {extra_burn} additional burn-in steps (total burn-in = {manual_cut_eff + extra_burn})...")
        chain_post = chain[extra_burn:, :, :]
        log_probs_post = log_probs[extra_burn:, :]
    else:
        print(f"\nMANUAL_CUT ({manual_cut_eff}) already exceeds recommended burn-in ({target_total_burn}). Keeping all {n_steps} post-cut steps.")
        chain_post = chain
        log_probs_post = log_probs

    flat_samples = chain_post.reshape(-1, NDIM)
    flat_log_probs = log_probs_post.flatten()

    map_idx = int(np.argmax(flat_log_probs))
    map_vals = flat_samples[map_idx]

    p16, median, p84 = np.percentile(flat_samples, [16, 50, 84], axis=0)
    lower = median - p16
    upper = p84 - median

    print(f"\n{'Parameter':<15} | {'MAP (Best Fit)':<15} | {'Median (Posterior)':<32} | Linear")
    print("-" * 82)
    summary_data = []
    for i in range(NDIM):
        if i in (0, 1):
            lin_str = f"{10.0 ** median[i] * 1e6:.3f} ppm"
        elif i == 2:
            lin_str = f"{10.0 ** median[i]:.1f} ph"
        else:
            lin_str = f"{median[i]:.4f}"
        print(
            f"{labels_text[i]:<15} | {map_vals[i]:<15.4f} | "
            f"{median[i]:.4f} (-{lower[i]:.4f} / +{upper[i]:.4f})   | {lin_str}"
        )
        summary_data.append({
            "Parameter": labels_text[i],
            "MAP (Best Fit)": f"{map_vals[i]:.4f}",
            "Median (Posterior)": f"{median[i]:.4f}",
            "Error (-)": f"{lower[i]:.4f}",
            "Error (+)": f"{upper[i]:.4f}",
            "Units": units[i],
        })

    n_post = chain_post.shape[0]
    step_axis = np.arange(manual_cut_eff + extra_burn, manual_cut_eff + extra_burn + n_post)

    fig, axes = plt.subplots(NDIM, figsize=(12, 10), sharex=True)
    for i in range(NDIM):
        ax = axes[i]
        ax.plot(step_axis, chain_post[:, :, i], "k", alpha=0.3)
        ax.axhline(median[i], color="red", linestyle="--", linewidth=1.2, label="Median" if i == 0 else None)
        ax.set_xlim(step_axis[0], step_axis[-1])
        ax.set_ylabel(plot_labels[i], fontsize=11)
        if i == 0:
            ax.legend(loc="upper right")
    axes[-1].set_xlabel("Step Number (Post-Cut)", fontsize=12)
    plt.suptitle(f"Post-Cut Walker Traces [{volt_tag}] ({n_good_walkers} Converged Walkers)", fontsize=15, y=0.99)
    plt.tight_layout()
    plt.savefig(plots_dir / f"{plot_prefix}_Traces.png", dpi=300)
    plt.close(fig)

    if CORNER_AVAILABLE:
        corner_labels = [f"{lbl}\n{med:.3g}" for lbl, med in zip(labels_text, median)]
        fig = corner.corner(
            flat_samples,
            labels=corner_labels,
            truths=map_vals,
            truth_color="red",
            quantiles=[0.16, 0.5, 0.84],
            color="darkred",
            label_kwargs={"fontsize": 10},
        )
        fig.subplots_adjust(top=0.92)
        plt.suptitle(f"Corner Plot Posteriors [{volt_tag}]", fontsize=16, fontweight="bold")
        plt.savefig(plots_dir / f"{plot_prefix}_Corner.png", dpi=300, bbox_inches="tight")
        plt.close(fig)

    fig_hist, axes_hist = plt.subplots(1, NDIM, figsize=(15, 5))
    weights_pct = np.full(len(flat_samples), 100.0 / len(flat_samples))
    for i in range(NDIM):
        ax = axes_hist[i]
        ax.hist(flat_samples[:, i], bins=80, weights=weights_pct, alpha=0.6, color="maroon")
        ax.axvline(median[i], color="k", linestyle="dashed", linewidth=2, label=f"Median: {median[i]:.3g}")
        ax.axvline(p16[i], color="red", linestyle="-", linewidth=2, alpha=0.8, label=r"1$\sigma$")
        ax.axvline(p84[i], color="red", linestyle="-", linewidth=2, alpha=0.8)
        ax.axvline(map_vals[i], color="green", linestyle="-.", linewidth=2, label=f"MAP: {map_vals[i]:.3g}")
        ax.set_title(plot_labels[i], fontsize=14)
        if i == 0:
            ax.set_ylabel("Posterior Probability (%)", fontsize=12)
        ax.legend(fontsize="small", loc="best")
    plt.suptitle(f"Baseline Posterior Distributions [{volt_tag}]", fontsize=18, y=1.02)
    plt.tight_layout()
    plt.savefig(plots_dir / f"{plot_prefix}_Hist.png", dpi=300, bbox_inches="tight")
    plt.close(fig_hist)

    df_summary = pd.DataFrame(summary_data)
    summary_path = fit_dir / f"Best_Parameters_{plot_prefix}.csv"
    df_summary.to_csv(summary_path, index=False)
    print(f"\nSaved summary to: {summary_path}")

    if SAVE_TO_FITTED_TOML:
        save_fitted_stage_params(
            "tan_tau0_results",
            {
                "log10_tan_bg": float(median[0]),
                "tan_bg_sig_m": float(lower[0]),
                "tan_bg_sig_p": float(upper[0]),
                "log10_tan0": float(median[1]),
                "log10_Nc": float(median[2]),
                "beta": float(median[3]),
            },
            volt=volt_tag,
        )
    return df_summary


if __name__ == "__main__":
    # Works for single voltage or automatically loops over each single voltage if Joint/Hybrid is set
    for v_str in cfg["voltages"]:
        analyze_tau0_fit(get_paths(volt=v_str))
