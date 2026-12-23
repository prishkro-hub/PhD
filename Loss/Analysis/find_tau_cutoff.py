import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import linregress

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "Scripts"
if not (SCRIPTS_DIR / "project_config.py").exists():
    SCRIPTS_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPTS_DIR))
from project_config import get_paths, update_config_cutoff


def find_tls_cutoff(df, min_power, max_power):
    """
    Calculates the tau-TLS to S-TLS crossover frequency using
    asymptote intersection on the unsaturated low-power envelope.
    """
    window = df[(df["drive_power"] >= min_power) & (df["drive_power"] <= max_power)]
    grouped = window.groupby("bias_frequency")["loss_tangent"].mean().sort_index()
    nu = grouped.index.to_numpy()
    y_low = grouped.to_numpy() * 1e6

    if len(nu) < 8:
        print(
            f"[WARNING] Only {len(nu)} unique frequencies found (max = {nu.max():.0f} Hz). "
            f"Asymptote fit (-4:) overlaps or sits too close to baseline (:3)!"
        )

    tau_baseline = float(np.mean(y_low[:3]))
    log_nu = np.log10(nu)
    log_y = np.log10(y_low)
    slope, intercept, _, _, _ = linregress(log_nu[-4:], log_y[-4:])

    log_nu_cut = (np.log10(tau_baseline) - intercept) / slope
    nu_cut = float(10.0 ** log_nu_cut)

    return {
        "nu_cutoff_Hz": nu_cut,
        "tau_baseline_ppm": tau_baseline,
        "s_tls_slope": float(slope),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Estimate tau-TLS to S-TLS crossover frequency")
    parser.add_argument("--no-write", action="store_true", help="Print cutoff without editing config.toml")
    args = parser.parse_args()

    cfg = get_paths()
    pwr_min = cfg["tan_s0"]["pwr_min"]
    pwr_max = cfg["tan_s0"]["pwr_max"]

    for v_str in cfg["voltages"]:
        v_cfg = get_paths(volt=v_str)
        clean_p = Path(v_cfg["clean_csv"])
        raw_p = Path(v_cfg["raw_csv"])
        datafile = clean_p if clean_p.exists() else raw_p
        if not datafile.exists():
            print(f"[SKIP] No CSV found for {v_str}: {datafile}")
            continue

        df = pd.read_csv(datafile)
        df.columns = df.columns.str.strip()
        cutoffs = find_tls_cutoff(df, pwr_min, pwr_max)
        v_bias = float(v_cfg["V_bias"])
        print(
            f"\n[{v_cfg['material']} / {v_cfg['resonator']} / {v_str}] ({datafile.name})\n"
            f"  Baseline tau-TLS Loss : {cutoffs['tau_baseline_ppm']:.4f} ppm\n"
            f"  S-TLS Loss Slope      : {cutoffs['s_tls_slope']:.4f}\n"
            f"  Cutoff Frequency      : {cutoffs['nu_cutoff_Hz']:.1f} Hz "
            f"(V*nu = {v_bias * cutoffs['nu_cutoff_Hz']:.1f} V*Hz)"
        )
        if not args.no_write:
            update_config_cutoff(cutoffs["nu_cutoff_Hz"], volt=v_str)
