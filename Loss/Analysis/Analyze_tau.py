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
# Inject the root 'Scripts' directory into Python's path and import the config
SCRIPTS_DIR = Path(__file__).parents[1] / "Scripts"
sys.path.insert(0, str(SCRIPTS_DIR))
from project_config import get_paths, save_fitted_stage_params

# Fetch paths for the currently active route
cfg = get_paths()
FIT_DIR = cfg["fit_dir"]
PLOTS_DIR = FIT_DIR / "Plots"
SPATIAL_MODE = cfg["spatial_mode"]

CHAIN_FILE = cfg["tau_chain"]
PLOT_PREFIX = f"tau_{SPATIAL_MODE}"

N_WALKERS = cfg["tau"]["n_walkers"]
MANUAL_CUT = 800
MIN_BURN_IN = 500

# Optional saving logic to automate procedures
SAVE_TO_FITTED_TOML = True
FITTED_PARAMS_FILE = SCRIPTS_DIR / "fitted_params.toml"

# =====================================
# 2. WEED OUT STRAGGLERS
# =====================================
def detect_straggler_burnin(chain, buffer_steps=100, mad_Limit=6.0):
    """
    Scans active walkers to find the last step where any walker was still traveling
    into the final equilibrium band (defined by the last 25% of the chain).
    """
    n_steps = chain.shape[0]
    tail_start = max(1, int(0.75 * n_steps))
    tail_samples = chain[tail_start:, :, :].reshape(-1, chain.shape[2])

    eq_med = np.median(tail_samples, axis=0)
    eq_mad = np.median(np.abs(tail_samples - eq_med), axis=0)
    eq_mad = np.where(eq_mad < 1e-12, 1.0, eq_mad)

    # Max normalized deviation across all walkers and parameters at each step t
    dev_per_step = np.max(np.abs(chain - eq_med[None, None, :]) / eq_mad[None, None, :], axis=(1, 2))
    out_of_eq = np.where(dev_per_step > mad_Limit)[0]

    if len(out_of_eq) == 0:
        return 0

    last_bad_step = int(out_of_eq[-1])
    # Only auto-trim if the straggler converged within the first 70% of the remaining chain
    if last_bad_step < int(0.70 * n_steps):
        return min(n_steps - 100, last_bad_step + buffer_steps)
    return 0

# Walker pruning thresholds
MAX_DELTA_LOGPROB = 15.0        # Solid hard cutoff (15-25 for d=4)
MAX_SIGMA = 4.0       # Applied to Gaussian MAD (1.4826 * MAD)

# =====================================
# 3. LOAD CHAIN / BACKEND FOR ANALYSIS
# =====================================
def build_param_metadata(param_cols):
    """Maps CSV column names to summary labels, units, LaTeX labels, and TOML keys."""
    labels_text, units, plot_labels, toml_keys = [], [], [], []
    for col in param_cols:
        if col == "p_val":
            labels_text.append("p_tau")
            units.append("D")
            plot_labels.append(r"$p_\tau$")
            toml_keys.append("p_tau_D")
        elif col == "log_k1_MHz":
            labels_text.append("Gamma_1")
            units.append("MHz")
            plot_labels.append(r"$\Gamma_1^\tau$")
            toml_keys.append("log10_G1_MHz")
        elif col == "log_tan0":
            labels_text.append("tan_0")
            units.append("")
            plot_labels.append(r"$\tan(\delta_0)$")
            toml_keys.append("log10_tan0")
        elif col == "log_tan_bg":
            labels_text.append("tan_bg")
            units.append("")
            plot_labels.append(r"$\tan(\delta_{bg})$")
            toml_keys.append("log10_tan_bg")
        elif col.startswith("log_tan_bg_"):
            v_lbl = col.replace("log_tan_bg_", "")
            labels_text.append(f"tan_bg_{v_lbl}")
            units.append("")
            plot_labels.append(rf"$\tan(\delta_{{bg,{v_lbl}}})$")
            toml_keys.append(f"log10_tan_bg_{v_lbl}")
        else:
            labels_text.append(col)
            units.append("")
            plot_labels.append(col)
            toml_keys.append(col)
    return labels_text, units, plot_labels, toml_keys


def load_chain_data(chain_path, n_walkers=32, voltages=None):
    """Loads (chain, log_probs, param_cols) from an emcee .h5 backend or .csv file."""
    if not chain_path.exists():
        print(f"Error: Could not find {chain_path}. Skipping...")
        return None, None, None

    if chain_path.suffix in [".h5", ".hdf5"]:
        reader = emcee.backends.HDFBackend(str(chain_path), read_only=True)
        chain = reader.get_chain()
        log_probs = reader.get_log_prob()
        assert chain is not None
        ndim = chain.shape[2]
        if ndim == 4:
            param_cols = ["p_val", "log_k1_MHz", "log_tan0", "log_tan_bg"]
        elif voltages is not None and ndim == 3 + len(voltages):
            param_cols = ["p_val", "log_k1_MHz", "log_tan0"] + [f"log_tan_bg_{v}" for v in voltages]
        else:
            param_cols = ["p_val", "log_k1_MHz", "log_tan0"] + [f"log_tan_bg_{i}" for i in range(ndim - 3)]
        print(f"Successfully loaded HDF5 backend from {chain_path.name} | Shape: {chain.shape}")
        return chain, log_probs, param_cols

    df = pd.read_csv(chain_path)
    df.columns = df.columns.str.strip()
    if "log_prob" not in df.columns:
        print(f"Error: CSV missing 'log_prob'. Found: {df.columns.to_list()}")
        return None, None, None

    param_cols = [c for c in df.columns if c != "log_prob"]
    ndim = len(param_cols)
    n_steps = len(df) // n_walkers
    df = df.iloc[: n_steps * n_walkers]
    chain = df[param_cols].values.reshape(n_steps, n_walkers, ndim)
    log_probs = df["log_prob"].values.reshape(n_steps, n_walkers)  # type: ignore
    print(f"Successfully loaded CSV data from {chain_path.name} | Shape: {chain.shape}")
    return chain, log_probs, param_cols

# =====================================
# 4. PRUNE EVEN MORE STUCK WALKERS
# =====================================
def prune_stuck_walkers(chain, log_probs, max_delta_lp, param_sigma_thresh, labels_text):
    """
    Identifies and removes stranded walkers along axis=1 using:
     1. One-sided median log-prob below ensemble median.
     2. Walker-median parameter offset measured against the full posterior
        (staying O(1) instead of shrinking as 1/sqrt(N_steps)).
     3. Zero-variance check for walkers frozen at a single point.
    """
    half_idx = max(1, chain.shape[0] // 2)
    lp_half = log_probs[half_idx:, :]
    ch_half = chain[half_idx:, :, :]

    # 1. Log-probability filter (anchored to ensemble median, one-sided)
    walker_med_lp = np.median(lp_half, axis=0)
    ens_med_lp = np.median(walker_med_lp)
    delta_lp = ens_med_lp - walker_med_lp
    lp_mask = delta_lp <= max_delta_lp

    # 2. Parameter filter against FULL posterior width (Gaussian-scaled MAD)
    walker_med_params = np.median(ch_half, axis=0)              # (N_walkers, N_dim)
    post_samples = ch_half.reshape(-1, ch_half.shape[2])        # (N_steps/2 * N_walkers, N_dim)
    post_med = np.median(post_samples, axis=0)
    post_sigma = 1.4826 * np.median(np.abs(post_samples - post_med), axis=0)
    post_sigma = np.where(post_sigma < 1e-12, 1.0, post_sigma)

    max_dev_sigma = np.max(np.abs(walker_med_params - post_med) / post_sigma, axis=1)
    param_mask = max_dev_sigma <= param_sigma_thresh

    # 3. Frozen-walker check (stuck accepting 0 moves, even if near the peak)
    not_frozen = np.std(lp_half, axis=0) > 1e-8

    good_mask = lp_mask & param_mask & not_frozen
    bad_indices = np.where(~good_mask)[0]

    if len(bad_indices) > 0:
        print(f"\n[PRUNING] Fitering out {len(bad_indices)} stuck walker(s): {bad_indices.tolist()}")
        for idx in bad_indices:
            reasons = []
            if not lp_mask[idx]:
                reasons.append(f"d_logP={delta_lp[idx]:.1f}")
            if not param_mask[idx]:
                reasons.append(f"max_dev={max_dev_sigma[idx]:.1f}sig")
            if not not_frozen[idx]:
                reasons.append("frozen")
            param_str = ", ".join(
                f"{lbl}={val:.2f}" for lbl, val in zip(labels_text, walker_med_params[idx])
            )
            print(
                f"  -> Walker {idx:2d} [{', '.join(reasons)}]: {param_str} "
                f"(med log_prob={walker_med_lp[idx]:.1f} vs ens={ens_med_lp:.1f})"
            )

    return chain[:, good_mask, :], log_probs[:, good_mask]

# =====================================
# 5. RUN THE ACTUAL ANALYSIS
# =====================================
def analyze_bloch_fit(chain_file):
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    print(f"\n{'='*50}\nANALYZING STEP 3 FIT ({CHAIN_FILE})\n{'='*50}")

    chain, log_probs, param_cols = load_chain_data(chain_file, N_WALKERS, cfg["voltages"])
    if chain is None:
        return None

    ndim = chain.shape[2]

    labels_text, units, plot_labels, toml_keys = build_param_metadata(param_cols)

    n_steps_total, n_walkers_loaded, _ = chain.shape

    # 1. Apply initial manual warm-up cut
    if n_steps_total > MANUAL_CUT:
        chain = chain[MANUAL_CUT:, :, :]
        log_probs = log_probs[MANUAL_CUT:, :] # type: ignore
        print(f"\n[INFO] Sliced off first {MANUAL_CUT} warm-up steps ({chain.shape[0]} steps remaining).")

    # 2a. Filter out stuck walkers along axis=1
    chain, log_probs = prune_stuck_walkers(
        chain, log_probs, MAX_DELTA_LOGPROB, MAX_SIGMA, labels_text
    )

    # 2b. Auto-trim any late-converging straggler steps (like the jump at step ~1600)
    straggler_cut = detect_straggler_burnin(chain)
    if straggler_cut > 0:
        chain = chain[straggler_cut:, :, :]
        log_probs = log_probs[straggler_cut:, :]
        MANUAL_CUT_EFFECTIVE = MANUAL_CUT + straggler_cut
        print(f"[AUTO-BURN] Trimmed {straggler_cut} additional straggler convergence steps (total cut = {MANUAL_CUT_EFFECTIVE}).")
    else:
        MANUAL_CUT_EFFECTIVE = MANUAL_CUT

    n_steps, n_good_walkers, _ = chain.shape
    print(f"[INFO] Active ensemble: {n_good_walkers}/{n_walkers_loaded} walkers over {n_steps} steps.")

    # 3. Autocorrelation Analysis
    try:
        tau_array = emcee.autocorr.integrated_time(chain, tol=0)
        max_tau = float(np.max(tau_array))

        print("\nAutocorrelation Times (tau):")
        for lbl, tau_val in zip(labels_text, tau_array):
            print(f"  {lbl:<10} : {tau_val:.2f} steps")

        rec_burn = int(5 * max_tau)
        rec_len = int(50 * max_tau)
        print("\nConvergence Diagnostics:")
        print(f" -> Recommended total burn-in : {rec_burn} steps")
        print(f" -> Recommended chain length  : {rec_len} steps")

        if n_steps + MANUAL_CUT_EFFECTIVE < rec_len:
            print(f"[WARNING] Chains shorter than 50*tau ({n_steps + MANUAL_CUT_EFFECTIVE} < {rec_len})")
        else:
            print(f"[SUCCESS] Chains well-converged! ({n_steps} post-cut steps)")
    except Exception as e:  # noqa: BLE001
        print(f"\n[WARNING] Could not calculate autocorrelation: {e}")
        max_tau = 0.0

    # 4. Determine remaining burn-in to discard
    target_total_burn = max(MIN_BURN_IN, int(5 * max_tau))
    extra_burn = max(0, target_total_burn - MANUAL_CUT_EFFECTIVE)

    if n_steps <= extra_burn:
        print(f"[ERROR] Remaining chain ({n_steps}) shorter than extra burn-in ({extra_burn})")
        return None

    if extra_burn > 0:
        print(f"\nDiscarding {extra_burn} additional burn-in steps (total burn-in = {MANUAL_CUT_EFFECTIVE + extra_burn})...")
        chain_post = chain[extra_burn:, :, :]
        log_probs_post = log_probs[extra_burn:, :]
    else:
        print(f"\nMANUAL_CUT ({MANUAL_CUT_EFFECTIVE}) already exceeds recommended burn-in ({target_total_burn}). Keeping all {n_steps} post-cut steps.")
        chain_post = chain
        log_probs_post = log_probs

    flat_samples = chain_post.reshape(-1, ndim)
    flat_log_probs = log_probs_post.flatten() # type: ignore

    # 5. Parameter Extraction (MAP & Posterior Percentiles)
    map_idx = np.argmax(flat_log_probs)
    map_vals = flat_samples[map_idx]

    p16, median, p84 = np.percentile(flat_samples, [16, 50, 84], axis=0)
    lower = median - p16
    upper = p84 - median

    print(f"\n{'Parameter':<15} | {'MAP (Best Fit)':<15} | {'Median (Posterior)':<25}")
    print("-" * 65)
    summary_data = []
    for i in range(ndim):
        val_fmt = "{:.4f}"
        print(
            f"{labels_text[i]:<15} | {val_fmt.format(map_vals[i]):<15} | "
            f"{val_fmt.format(median[i])} (-{val_fmt.format(lower[i])} / +{val_fmt.format(upper[i])}) {units[i]}"
        )
        summary_data.append({
            "Parameter": labels_text[i],
            "MAP (Best Fit)": val_fmt.format(map_vals[i]),
            "Median (Posterior)": val_fmt.format(median[i]),
            "Error (-)": val_fmt.format(lower[i]),
            "Error (+)": val_fmt.format(upper[i]),
            "Units": units[i]
        })

    # 6. Plotting: Post-Cut Walker Traces
    n_post = chain_post.shape[0]
    step_axis = np.arange(MANUAL_CUT_EFFECTIVE + extra_burn, MANUAL_CUT_EFFECTIVE + extra_burn + n_post)

    fig, axes = plt.subplots(ndim, figsize=(12, 10), sharex=True)
    for i in range(ndim):
        ax = axes[i]
        ax.plot(step_axis, chain_post[:, :, i], "k", alpha=0.3)
        ax.axhline(median[i], color="red", linestyle="--", linewidth=1.2, label="Median" if i == 0 else None)
        ax.set_xlim(step_axis[0], step_axis[-1])
        ax.set_ylabel(plot_labels[i], fontsize=11)
        if i == 0:
            ax.legend(loc="upper right")

    axes[-1].set_xlabel("Step Number (Post-Cut)", fontsize=12)
    plt.suptitle(f"Post-Cut Walker Traces ({n_good_walkers} Converged Walkers)", fontsize=15, y=0.99)
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / f"{PLOT_PREFIX}_Traces.png", dpi=300)
    plt.close()

    # 7. Plotting: Corner Plot
    if CORNER_AVAILABLE:
        corner_labels = [f"{lbl}\n{med:.3g}" for lbl, med in zip(labels_text, median)]
        fig = corner.corner(
            flat_samples,
            labels=corner_labels,
            truths=map_vals,
            truth_color="red",
            quantiles=[0.16, 0.5, 0.84],
            color="darkred",
            label_kwargs={"fontsize": 10}
        )
        fig.subplots_adjust(top=0.92)
        plt.suptitle("Corner Plot Posteriors (Global Fit)", fontsize=16, fontweight="bold")
        plt.savefig(PLOTS_DIR / f"{PLOT_PREFIX}_Corner.png", dpi=300, bbox_inches="tight")
        plt.close()

    # 8. Plotting: 1D Posterior Histograms (Percentage of Samples per Bin)
    _fig_hist, axes_hist = plt.subplots(1, ndim, figsize=(15, 5))
    weights_pct = np.full(len(flat_samples), 100.0 / len(flat_samples))

    for i in range(ndim):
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

    plt.suptitle("Global Posterior Distributions", fontsize=18, y=1.02)
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / f"{PLOT_PREFIX}_Hist.png", dpi=300, bbox_inches="tight")
    plt.close()

    return pd.DataFrame(summary_data), median, toml_keys


# =====================================
# 6. EXECUTION BLOCK
# =====================================
if __name__ == "__main__":
    result = analyze_bloch_fit(CHAIN_FILE)

    if result is not None:
        df_summary, median_vals, toml_keys = result
        print(f"\n{'='*50}\nCOMPILING SUMMARY TABLE\n{'='*50}")
        summary_path = FIT_DIR / f"Best_Parameters_{PLOT_PREFIX}.csv"
        df_summary.to_csv(summary_path, index=False)
        print(df_summary.to_string(index=False))
        print(f"\nSaved summary to: {summary_path}")
    
    if SAVE_TO_FITTED_TOML:
        save_fitted_stage_params(
            "tau_results",
            {k: float(v) for k, v in zip(toml_keys, median_vals)},
        )
