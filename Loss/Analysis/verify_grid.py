import argparse
import math
import os
import sys
from pathlib import Path

os.environ["HDF5_USE_FILE_LOCKING"] = "FALSE"

import matplotlib.pyplot as plt
import numpy as np

# =====================================
# 1. DIRECTORY & CONFIGURATION
# =====================================
SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "Scripts"
sys.path.insert(0, str(SCRIPTS_DIR))
from project_config import get_paths


def resolve_grid_path(cfg: dict, mode: str) -> Path:
    key = "s_grid" if mode == "s" else "tau_grid"
    if key not in cfg:
        raise KeyError(f"'{key}' not found in config keys: {list(cfg.keys())}")
    return Path(cfg[key])


def run_diagnostics(mode: str = "s"):
    cfg = get_paths()
    fit_dir = Path(cfg["fit_dir"])
    plots_dir = fit_dir / "Plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    spatial_mode = cfg.get("spatial_mode", "unknown")
    grid_file = resolve_grid_path(cfg, mode)

    if not grid_file.exists():
        print(f"[ERROR] Could not find {mode}-grid file at: {grid_file}")
        sys.exit(1)

    print(f"Loading [{mode.upper()}] grid ({spatial_mode}) from: {grid_file}\n")
    data = np.load(grid_file, allow_pickle=True)
    print(f"Archive keys: {data.files}")

    p_grid = np.asarray(data["p_grid"], dtype=np.float64)
    g_grid = np.asarray(data["g_grid"], dtype=np.float64)
    loss_grid = np.asarray(data["loss_grid"], dtype=np.float64)

    print("Grid Dimensions & Boundaries:")
    print(f"  -> p_grid      : {len(p_grid)} pts [{p_grid[0]:.3g} to {p_grid[-1]:.3g}]")
    print(f"  -> g_grid      : {len(g_grid)} pts [{g_grid[0]:.3f} to {g_grid[-1]:.3f}] (log10 Gamma_1 [MHz])")
    print(f"  -> loss_grid   : shape {loss_grid.shape} -> (N_p, N_g, N_points)")
    print("-" * 65)

    if loss_grid.ndim != 3 or loss_grid.shape[:2] != (len(p_grid), len(g_grid)):
        print(
            f"[ERROR] Shape mismatch: loss_grid has {loss_grid.shape}, "
            f"expected ({len(p_grid)}, {len(g_grid)}, N_points)"
        )
        sys.exit(1)

    # Global NaN / Inf / negative check across full 3D grid
    nan_mask = np.isnan(loss_grid)
    inf_mask = np.isinf(loss_grid)
    neg_mask = np.isfinite(loss_grid) & (loss_grid < 0.0)

    has_nan = bool(nan_mask.any())
    has_inf = bool(inf_mask.any())
    has_neg = bool(neg_mask.any())
    all_clean = not (has_nan or has_inf)

    print(f"  -> Contains NaN      : {has_nan} ({int(nan_mask.sum())} entries)")
    print(f"  -> Contains Inf      : {has_inf} ({int(inf_mask.sum())} entries)")
    print(f"  -> Contains Negative : {has_neg} ({int(neg_mask.sum())} entries)")

    if has_nan:
        idx0 = tuple(int(x) for x in np.argwhere(nan_mask)[0])
        print(f"  -> FIRST NaN at (p_idx={idx0[0]}, g_idx={idx0[1]}, pt_idx={idx0[2]}): "
              f"p={p_grid[idx0[0]]:.3g}, g={g_grid[idx0[1]]:.3f}")
    if has_inf:
        idx0 = tuple(int(x) for x in np.argwhere(inf_mask)[0])
        print(f"  -> FIRST Inf at (p_idx={idx0[0]}, g_idx={idx0[1]}, pt_idx={idx0[2]}): "
              f"p={p_grid[idx0[0]]:.3g}, g={g_grid[idx0[1]]:.3f}")

    finite_vals = loss_grid[np.isfinite(loss_grid)]
    if finite_vals.size > 0:
        print(f"  -> Finite Loss Range : [{finite_vals.min():.3e}, {finite_vals.max():.3e}]")

    # Build slices to visualize: per-frequency max-dE_dt (or max-power) slices if 'nu' exists,
    # otherwise the top 6 highest-dE_dt / highest-index points.
    nu_arr = data["nu"] if "nu" in data.files else None
    dedt_arr = data["dE_dt"] if "dE_dt" in data.files else None
    pwr_arr = data["power"] if "power" in data.files else None

    slices = []  # list of (title_str, pt_index)
    if nu_arr is not None and len(nu_arr) == loss_grid.shape[2]:
        unique_nu = np.unique(nu_arr)
        for nu_val in unique_nu:
            cand = np.flatnonzero(nu_arr == nu_val)
            if dedt_arr is not None and len(dedt_arr) == loss_grid.shape[2]:
                best_local = int(np.argmax(dedt_arr[cand]))
            elif pwr_arr is not None and len(pwr_arr) == loss_grid.shape[2]:
                best_local = int(np.argmax(pwr_arr[cand]))
            else:
                best_local = len(cand) - 1
            pt_idx = int(cand[best_local])
            extra = f", P={pwr_arr[pt_idx]:.0f}dBm" if pwr_arr is not None else ""
            slices.append((f"nu={nu_val:.4g} Hz (pt {pt_idx}{extra})", pt_idx))
    else:
        n_pts = loss_grid.shape[2]
        if dedt_arr is not None and len(dedt_arr) == n_pts:
            order = np.argsort(dedt_arr)[-6:]
        else:
            order = np.unique(np.linspace(0, n_pts - 1, min(6, n_pts), dtype=int))
        for pt_idx in order:
            pt_idx = int(pt_idx)
            extra = f", dE/dt={dedt_arr[pt_idx]:.2e}" if dedt_arr is not None else ""
            slices.append((f"Point idx {pt_idx}{extra}", pt_idx))

    n_plots = len(slices)
    ncols = min(3, max(1, n_plots))
    nrows = math.ceil(n_plots / ncols)

    fig, axes = plt.subplots(nrows, ncols, figsize=(5.5 * ncols, 4.5 * nrows), squeeze=False)
    axes_flat = axes.flatten()

    # Use log scale for p if spanning more than a decade
    log_p = (p_grid[-1] / max(p_grid[0], 1e-12)) > 10.0
    p_coord = np.log10(p_grid) if log_p else p_grid
    p_label = r"$\log_{10}(p\ [\mathrm{D}])$" if log_p else "p (Debye)"

    for ax_idx, (label, pt_idx) in enumerate(slices):
        ax = axes_flat[ax_idx]
        # slice_2d has shape (N_p, N_g) -> transpose to (N_g, N_p) for pcolormesh(X=p, Y=g)
        slice_2d = loss_grid[:, :, pt_idx].T
        c = ax.pcolormesh(p_coord, g_grid, slice_2d, shading="auto", cmap="viridis")
        ax.set_title(label, fontsize=10)
        ax.set_xlabel(p_label)
        ax.set_ylabel(r"$\log_{10}(\Gamma_1\ [\mathrm{MHz}])$")
        fig.colorbar(c, ax=ax, label="Unit Loss")

    for ax_idx in range(n_plots, len(axes_flat)):
        axes_flat[ax_idx].set_visible(False)

    print("-" * 65)
    if all_clean:
        print(f"[SUCCESS] {mode.upper()}-grid is mathematically sound (no NaNs or Infs).")
    else:
        print(f"[WARNING] {mode.upper()}-grid contains NaNs or Infs. Inspect before MCMC.")

    fig.suptitle(f"{mode.upper()}-Loss Grid Landscape ({spatial_mode})", fontsize=13)
    plt.tight_layout()
    plot_path = plots_dir / f"{mode}_grid_landscape_diagnostic.png"
    plt.savefig(plot_path, dpi=200)
    plt.close(fig)
    print(f"Saved diagnostic heatmaps to: {plot_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Verify tau or S loss grid archive")
    parser.add_argument(
        "--mode",
        choices=["s", "tau"],
        default="s",
        help="Grid type to verify: 's' (S-TLS) or 'tau' (tau-TLS)",
    )
    args = parser.parse_args()
    run_diagnostics(mode=args.mode)
